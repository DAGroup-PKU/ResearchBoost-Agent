"""Trusted synthetic witness. Execute only with the immutable seed on PYTHONPATH.

Inputs are validated row orders and prefix boundaries, never candidate source.
Compare two requests at the final prefill and first teacher decode frontiers.
No assertion about joint arrival timing, real weights, logits or 397B quality.
"""
from hashlib import sha256
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace as NS
from unittest.mock import patch

import torch
from bs128_primitives import Operators, Tape, MissingPrimitive, run_prefix


class Collective:
    """Deferred two-stage transport for the real fixed-size SRT DP worker.

    All ranks enqueue reduce-scatter followed by gather. Finish phase one on
    snapshots (SRT aliases destinations), then read the actual gathered views.
    """
    def __init__(self, ranks, rank, pending):
        self.ranks, self.rank, self.pending = ranks, rank, pending

    def reduce_scatter_tensor(self, output, input):
        self.pending.setdefault((0, self.ranks), {})[self.rank] = (output, input.clone())

    def all_gather_into_tensor(self, output, input):
        self.pending.setdefault((1, self.ranks), {})[self.rank] = (output, input)

    @staticmethod
    def finish(pending):
        for (phase, ranks), rows in sorted(pending.items()):
            if sorted(rows) != list(ranks):
                raise ValueError('Missing participant')
            outputs, inputs = zip(*(rows[r] for r in ranks))
            if phase == 0:
                parts = torch.stack(inputs).sum(0).chunk(len(rows))
            else:
                parts = [torch.cat(inputs)] * len(rows)
            for out, value in zip(outputs, parts, strict=True):
                out.copy_(value)
        pending.clear()


def route(graph, records, prefill):
    """Small rank-sharded output projection, real SRT DP gather and expert map.
    Unprobed lanes/requests contribute zero. CPU FP32 sum of BF16 partials is
    a controlled reduction, not a reconstruction of NCCL accumulation order.
    """
    from sglang.srt.layers import dp_attention as dp
    from sglang.srt.layers.moe.topk import fused_topk_torch_native
    from sglang.srt.layers.moe.token_dispatcher.standard import _map_topk_ids_to_local_experts
    from sglang_dp_worker import fixed_dp_worker
    orders = graph['prefill' if prefill else 'decode']
    replicas = len(orders)
    width = 16 // replicas
    rng = torch.Generator().manual_seed(397128)
    projection = torch.randn(64, 1024, generator=rng).bfloat16().float() / 32
    router = torch.randn(512, 64, generator=rng).bfloat16().float() / 8
    experts = torch.randn(512, 64, generator=rng)
    pending, workers, local = {}, [], []
    for rank, spec in enumerate(graph['mesh']):
        lane, tp, owner, count = dp.compute_dp_attention_world_info(rank, 16, replicas)
        if spec != [lane, tp, owner, count] or width != tp:
            raise ValueError('Submitted and trusted attention maps differ')
        group = tuple(range(owner*tp, (owner+1)*tp))
        p = NS(tp_rank=rank, tp_size=16, attn_tp_size=tp, attn_tp_rank=lane, attn_cp_size=1,
               attn_cp_rank=0, attn_dp_size=count, attn_dp_rank=owner,
               tp_group=Collective(tuple(range(16)), rank, pending), attn_tp_group=Collective(group, rank, pending))
        workers.append(p)
        x = torch.zeros(len(orders[owner]), 64)
        lanes = 2 // replicas
        if lane < lanes:
            for row, rid in enumerate(orders[owner]):
                if rid in records:
                    v = records[rid]['outputs'][-2 if prefill else -1].flatten().float()
                    x[row] = (projection.chunk(lanes, 1)[lane] @ v.chunk(lanes)[lane]).bfloat16().float()
        local.append(x)
    expected = torch.cat([torch.stack(local[i:i+width]).sum(0) for i in range(0, 16, width)])
    full = [torch.empty_like(expected) for _ in workers]
    out = [torch.empty_like(x) for x in local]
    batch = NS(dp_padding_mode=dp.DpPaddingMode.SUM_LEN if prefill else dp.DpPaddingMode.MAX_LEN)
    if prefill:
        # SUM_LEN uses disjoint DP slots and one all-reduce. Substitute only
        # transport and the device memcpy; preserve SRT's actual placement.
        for p, dst, src in zip(workers, full, local):
            batch.global_num_tokens_gpu = torch.tensor(list(map(len, orders)))
            batch.dp_local_start_pos = None
            with (patch.object(dp, 'get_parallel', return_value=p),
                  patch.object(dp, 'dp_gather_slot', return_value=p.attn_dp_rank),
                  patch.object(dp, 'dp_gather_width', return_value=replicas),
                  patch.object(dp, '_note_dp_gather_in_prefill_graph', lambda: None),
                  patch.object(dp, 'world_dp_gather_enabled', return_value=False),
                  patch.object(dp, 'is_dp_gatherv_active', return_value=False),
                  patch.object(dp, 'memcpy_func', dp.memcpy_cpu),
                  patch.object(dp, 'tensor_model_parallel_all_reduce', lambda x: x)):
                dp.dp_gather_partial(dst, src, batch)
        hidden = torch.stack(full).sum(0)
    else:
        api = [fixed_dp_worker(Path(dp.__file__).parents[1], p) for p in workers]
        for w, dst, src in zip(api, full, local):
            w.gather_partial(dst, src, batch)
        Collective.finish(pending)
        hidden = full[0]
        if any(not torch.equal(x, hidden) for x in full):
            raise ValueError('Replicas disagree after gather')
    torch.testing.assert_close(hidden, expected, rtol=0, atol=0)
    hidden = torch.nn.functional.normalize(hidden, dim=1) * 8
    scores = hidden @ router.T
    weights, ids = fused_topk_torch_native(hidden, scores, 10, True)
    seen = torch.zeros_like(ids)
    partial = []
    for rank in range(16):
        mapping = torch.full((512,), -1, dtype=torch.long)
        mapping[rank*32:(rank+1)*32] = torch.arange(32)
        owned = _map_topk_ids_to_local_experts(ids, mapping)
        seen += owned.ge(0)
        scale = experts.chunk(16)[rank][owned.clamp_min(0)]
        partial.append((scale * (weights * owned.ge(0)).unsqueeze(-1)).sum(1) * hidden)
    if not torch.all(seen == 1):
        raise ValueError('Expert assignment lost or duplicated')
    combined = (experts[ids] * weights.unsqueeze(-1)).sum(1) * hidden
    if prefill:
        total = torch.stack(partial).sum(0)
        for p, dest in zip(workers, out):
            batch.dp_local_start_pos = sum(map(len, orders[:p.attn_dp_rank]))
            batch.dp_local_num_tokens = len(dest)
            with (patch.object(dp, '_note_dp_gather_in_prefill_graph', lambda: None),
                  patch.object(dp, 'memcpy_func', dp.memcpy_cpu)):
                dp.dp_scatter(dest, total, batch)
    else:
        for w, dest, src in zip(api, out, partial):
            w.reduce_scatter(dest, src)
        Collective.finish(pending)
    for p, dest in zip(workers, out):
        torch.testing.assert_close(dest, combined.chunk(replicas)[p.attn_dp_rank], atol=1e-5, rtol=1e-5)
    return {rid: dict(hidden=hidden[i], logits=scores[i], experts=ids[i].sort().values,
                      combined=out[(i//len(orders[0]))*width][i % len(orders[0])])
            for i, rid in enumerate(sum(orders, [])) if rid in records}


def delta(a, b):
    if a.shape != b.shape or a.dtype != b.dtype:
        raise ValueError('Unaligned physical outputs')
    err = a.float() - b.float()
    if not torch.isfinite(err).all():
        raise ValueError('Nonfinite comparison')
    mask = err.ne(0).flatten()
    result = dict(changed=int(mask.sum()), rms=float(err.square().mean().sqrt()))
    if result['changed']:
        i = int(mask.byte().argmax())
        result.update(first_index=i, reference=float(a.flatten()[i]), candidate=float(b.flatten()[i]))
    return result


def compare(prompts, graphs, invoke):
    pair = []
    for graph in graphs:
        values = {rid: run_prefix(prompts[rid], ends, len(graph['decode']), invoke)
                  for rid, ends in enumerate(graph['ends'])}
        pair.append((values, route(graph, values, True), route(graph, values, False)))
    (a, p, d), (b, q, e) = pair
    rows = []
    for rid in a:
        x, y = a[rid], b[rid]
        n = len(prompts[rid])
        prefill = delta(x['outputs'][:n], y['outputs'][:n])
        if prefill['changed']:
            prefill['first_token'] = prefill['first_index'] // 1024
        # Never compare an intermediate stored state with an unobserved
        # internal accumulator of a longer call.
        shared = sorted(x['states'].keys() & y['states'].keys())
        states = [dict(prefix=end, **delta(x['states'][end], y['states'][end])) for end in shared]
        def stages(first, second):
            return {key: delta(first[rid][key], second[rid][key]) for key in first[rid]}
        rows.append(dict(rid=rid, prefill_output=prefill, shared_state=states,
                         first_changed_state=next((s['prefix'] for s in states if s['changed']), None),
                         teacher_output=delta(x['outputs'][n], y['outputs'][n]),
                         independent_gqa=delta(x['gqa'], y['gqa']),
                         prefill_route=stages(p, q), teacher_route=stages(d, e)))
    return rows


def header(raw):
    from bs128_frozen import IMAGE_ID, PYTHON, materialize_prompts, tree_digest
    if os.environ['BS128_IMAGE_ID'] != IMAGE_ID or tree_digest('/seed') != os.environ['BS128_SEED_SHA256']:
        raise ValueError('Expected pinned source and native image')
    from sglang.srt.layers import dp_attention
    if Path(dp_attention.__file__).resolve() != Path('/seed') / PYTHON / 'sglang/srt/layers/dp_attention.py':
        raise ValueError('Unexpected SRT import')
    # Original judge forcer is run against both real scheduler traces outside
    # this process. Bind the exact source, not an inferred forcing verdict.
    prompts = materialize_prompts(raw)
    files = [Path('/judge.py'), Path('/model/config.json'), Path(__file__),
             Path(__file__).with_name('bs128_primitives.py'), Path('/work/eval/bs128_frozen.py'),
             *(Path('/work/pkg') / (name+'.py') for name in ('gdn_reference','sglang_gdn_state',
                 'decode_page_table','paged_attention','sglang_dp_worker'))]
    return (dict(image=IMAGE_ID, seed_sha256=os.environ['BS128_SEED_SHA256'], capability=[9,0],
                 torch=str(torch.__version__), workload_sha256=sha256(raw).hexdigest(),
                 prompts_sha256=sha256(prompts).hexdigest(),
                 sources={p.name: sha256(p.read_bytes()).hexdigest() for p in files}),
            [row['input_ids'] for row in json.loads(prompts)])


def main():
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--capture', type=Path)
    parser.add_argument('--ends', type=json.loads, action='append', default=[])
    parser.add_argument('--tape', type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    meta, prompts = header(sys.stdin.buffer.read())
    if args.capture:
        if list(torch.cuda.get_device_capability()) != meta['capability'] or args.tape:
            raise ValueError('Require original SM90 for capture')
        tape = Tape({}, Operators(True))
        for rid in (0, 1):
            prompt = prompts[rid]
            n = len(prompt)
            for dp in (1, 2):
                # Exact custom cuts can be added offline for previously unseen packing.
                for ends in [[n], list(range(4096, n, 4096))+[n], *[cut[rid] for cut in args.ends]]:
                    run_prefix(prompt, ends, dp, tape)
        with args.capture.open('xb') as stream:
            torch.save(dict(meta=meta, records=tape.records), stream)
        print(json.dumps(dict(meta=meta, transitions=len(tape.records))))
        return
    graphs = json.loads(Path('/graphs.json').read_text())
    missing = 'no capture'
    if args.tape:
        value = torch.load(args.tape, map_location='cpu', weights_only=True)
        if value['meta'] != meta:
            raise ValueError('Primitive provenance mismatch')
        tape = Tape(value['records'])
        try:
            rows = compare(prompts, graphs, tape)
        except MissingPrimitive as exc:
            missing = str(exc)
        else:
            print(json.dumps(dict(mode='sm90_replay', rows=rows, inputs=tape.calls), allow_nan=False))
            return
    # Re-run both sides from zero in one arithmetic model. A miss never
    # splices an approximate result into a measured prefix.
    rows = compare(prompts, graphs, Tape({}, Operators(False)))
    print(json.dumps(dict(mode='cpu_serial_only', missing=missing, rows=rows,
                          queue_ends=[g['ends'] for g in graphs]), allow_nan=False))


if __name__ == '__main__':
    main()
