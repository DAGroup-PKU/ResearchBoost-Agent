"""Trusted one-shot stock reference and original-seed router capture in the judge image."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import shutil
import tempfile

from bs8_prompts import synthetic, timed, witness, digest, canonical
from bs8_preflight import checked_server
from verify_bs8_native import B, judge_stats, configure, complete, check_records


def audit(server):
    if server.status['status'] != 'ok':
        raise RuntimeError('Reference or seed server failed startup')
    info = server.status['info']
    if B.audit(info) or (info['tp_size'], info['ep_size']) != (8, 8):
        raise RuntimeError('Reference or seed failed native audit')


def stock(prompts, reference, logs, kl_method):
    reference.mkdir()
    with checked_server(B,B.reference_tree(), logs/'stock', '397b-reference', candidate=False) as srv:
        audit(srv)
        file, run, _ = timed(B, srv, logs/'stock', prompts)
        if B.window_problems(run) or len(run['W']) != 3:
            raise ValueError('Incomplete native reference timing')
        path = reference/'timing_visible.json'
        shutil.copyfile(file, path)
        first, meta = B.forced(srv, 'visible', path, reference/'forced_ref1')
        if not complete(meta):
            raise RuntimeError('Incomplete first stock forced replay')
    # Match bench.freeze_pair: a distinct reference process scores the tokens
    # of launch A, at A's top-K IDs (not an independently selected K=20).
    with checked_server(B, B.reference_tree(), logs/'stock-b', '397b-repeat', candidate=False) as srv:
        audit(srv)
        second, meta = B.forced(srv, 'visible', path, reference/'forced_ref2', ref_topk=first)
        if not complete(meta):
            raise RuntimeError('Incomplete second stock forced replay')
        kl = judge_stats.kl(first, second)
        check_records(kl, 'positions')
        (reference/'ref_self_kl.json').write_bytes(canonical(kl))


def capture(seed, prompts, dest, logs):
    from capture_seed_router import instrument
    import torch
    from pin_bs8_workload import pin
    dest.mkdir()
    tree = logs/'instrumented'
    shutil.copytree(seed/'qwen35moe_bs8/sglang', tree, symlinks=True)
    model = tree/'python/sglang/srt/models/qwen2_moe.py'
    model.chmod(0o644)
    model.write_text(instrument(model.read_text()))
    shutil.copyfile(Path(__file__).with_name('capture_seed_router.py'), tree/'python/capture_seed_router.py')
    env, args = B.candidate_switches(str(seed/'switches.json'))
    env.update(RBB_ROUTER_ROWS='8', RBB_ROUTER_RANKS='0,1,2,3,4,5,6,7', RBB_ROUTER_ROW_IDENTITY='1',
               RBB_DIAGNOSTIC_DIR=str(dest))
    with checked_server(B,tree, logs/'seed', '397b-router', candidate=True, cand_env=env,
                  server_args=[*args, '--disable-cuda-graph']) as srv:
        audit(srv)
        _, _, responses = timed(B, srv, logs/'seed', prompts, capture=True)
    hashes = pin(dest, [])
    steps = []
    for step, signature in enumerate(hashes):
        file = dest/f'router-step{step}-rank0.pt'
        record = torch.load(file, weights_only=True, map_location='cpu')
        if step == 0:
            # During chunked prefill some requests may have entered decode
            # before the first simultaneous batch of eight was observed.
            for rid, pos in zip(record['rids'], record['positions'].tolist(), strict=True):
                responses[rid]['start'] = pos - responses[rid]['length']
        proof = witness(record, responses, step)
        from prepare_bs8_trace_inputs import check_native_slots
        slots = [record['selected']]
        for rank in range(1, 8):
            peer_path = dest/f'router-step{step}-rank{rank}.pt'
            peer = torch.load(peer_path, weights_only=True, map_location='cpu')
            if witness(peer, responses, step) != proof:
                raise RuntimeError('Different native rank request order')
            torch.testing.assert_close(peer['scores'], record['scores'], atol=0, rtol=0)
            torch.testing.assert_close(peer['weights'], record['weights'], atol=1e-6, rtol=1e-4)
            slots.append(peer['selected'])
            peer_path.unlink()
        record['native_slots'] = torch.stack(slots)
        check_native_slots(record['native_slots'], record['scores'].argsort(dim=-1, descending=True, stable=True)[..., :10])
        # Discard activations. Only router inputs and alignment evidence belong
        # in the private package. The candidate never sees either.
        record.pop('layer_hidden', None)
        torch.save(record, file)
        steps.append(dict(input_sha256=signature, file_sha256=sha256(file.read_bytes()).hexdigest(),
                          alignment_sha256=proof))
    (dest/'responses.json').write_bytes(canonical(responses))
    (dest/'hashes.json').write_bytes(canonical(hashes))
    return dict(steps=steps, responses_sha256=digest(responses),
                diagnostic_sha256=sha256(model.read_bytes()).hexdigest())


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--seed', required=True, type=int)
    cli.add_argument('--length', required=True, type=int)
    cli.add_argument('--kl-method', required=True)
    args = cli.parse_args()
    configure()
    prompts = synthetic(args.seed, args.length)
    out = Path('/out')
    with tempfile.TemporaryDirectory() as temp:
        logs = Path(temp)
        stock(prompts, out/'reference', logs, args.kl_method)
        result = capture(Path('/submission'), prompts, out/'inputs', logs)
    result.update(prompt_rows_sha256=digest(prompts), max_new_tokens=B.WL['max_new_tokens'])
    (out/'witness.json').write_bytes(canonical(result))


if __name__ == '__main__':
    main()
