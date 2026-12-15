"""Unpriced decisions from the submitted 397B Scheduler in the isolated CPU image."""
from array import array
from hashlib import sha256
import sys
import json
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import patch

import torch
from check_bs128_prefill_forcing import consume_prefill
from sglang.srt.managers import schedule_batch, scheduler
from sglang.srt.runtime_context import (SpawnRanks, get_context, get_parallel, get_schedule,
                                       override_platform, publish)
from sglang.srt.sampling.sampling_params import SamplingParams
from sglang.srt.server_args import ServerArgs


def replay(options, replica, prompts, vocab):
    dp = options['dp']
    dp_lm_head = bool(options.get('dp_lm_head', dp > 1))
    ep = options.get('ep', 16)
    attn_cp = options.get('attn_cp', 1)
    mm_dp_enc = bool(options.get('mm_enable_dp_encoder', False))
    rank = replica * (16 // dp)
    with override_platform(is_cuda=True):
        config = ServerArgs(model_path='/model', device='cpu', tp_size=16, ep_size=ep,
                            nnodes=2, node_rank=rank // 8, dp_size=dp, attn_cp_size=attn_cp,
                            enable_dp_attention=dp > 1, enable_dp_lm_head=dp_lm_head,
                            mm_enable_dp_encoder=mm_dp_enc,
                            page_size=64, disable_radix_cache=True,
                            scheduler_recv_interval=options['interval'], chunked_prefill_size=options['chunk'],
                            mamba_ssm_dtype='bfloat16', kv_cache_dtype='fp8_e4m3')
        publish(config, role='scheduler', ranks=SpawnRanks(world_rank=rank, gpu_id=0))
    parallel = get_parallel()
    topology = [config.nnodes, parallel.tp_size, parallel.moe_ep_size, parallel.attn_dp_size]
    cfg = get_schedule()
    if not parallel.pp_max_micro_batch_size:
        get_context().override('scheduler.pp_max_micro_batch_size_default', pp_max_micro_batch_size=128)

    def noop(*args, **kwargs):
        pass

    # Device boundary: zero hits, enough KV. Keep admission and row bookkeeping in SRT.
    budget = NS(total_offset=0, has_capacity=lambda: True, reserve=noop,
                check_prefill=lambda **kw: (True, kw['chunk_limit']), can_allocate_prefill=lambda **kw: True,
                available_chunk_tokens=lambda rem: rem, fit_chunk=lambda **kw: kw['chunk_limit'])
    cache = NS(disable=False, supports_mamba=lambda: False, supports_prefix_sharing=lambda: False,
               supports_fast_match_prefix=lambda: False, buffer_pipeline=None, page_size=64,
               storage_prefetch_retries=None, lock=noop, unlock=noop, finish_storage_prefetch_admission=noop)
    allocator = NS(page_size=cfg.page_size, create_prefill_budget=lambda *a, **kw: budget,
                   request_slot_reserve=lambda **kw: 0)
    host = scheduler.Scheduler.__new__(scheduler.Scheduler)
    host.__dict__.update(
        server_args=config, scheduler_stage_metrics=None, tree_cache=cache,
        token_to_kv_pool_allocator=allocator, req_to_token_pool=NS(device='cpu', available_size=lambda: 128),
        model_config=NS(vocab_size=vocab, is_encoder_decoder=False),
        tp_worker=NS(model_runner=NS(attn_backend=None, prefill_aware_swa=False)),
        running_batch=schedule_batch.ScheduleBatch(reqs=[], device='cpu'), last_batch=None,
        waiting_queue=[], chunked_req=None, _pending_chunked_abort_req=None, processed_tokens_counter=0,
        _engine_paused=False, gracefully_exit=False, forward_ct=0, _prefill_decode_interval_remaining=0,
        prefill_decode_interval=0, chunked_prefill_size=cfg.chunked_prefill_size, page_size=cfg.page_size,
        max_prefill_tokens=cfg.max_prefill_tokens, max_running_requests=128, max_queued_requests=None,
        schedule_policy=cfg.schedule_policy, enable_priority_scheduling=False, schedule_low_priority_values_first=False,
        priority_scheduling_preemption_threshold=cfg.priority_scheduling_preemption_threshold,
        enable_overlap=True, is_hybrid_swa=False, is_mixed_chunk=False, enable_lora=False,
        enable_hicache_storage=False, enable_lmcache=False, enable_hierarchical_cache=False,
        enable_unified_cache_external_linker=False, enable_hisparse=False, require_mlp_sync=dp > 1,
        dynamic_chunk_sizer=None, hisparse_coordinator=None, min_free_slots_delayer=None, dllm_config=None,
        truncation_align_size=None, spec_algorithm=scheduler.SpeculativeAlgorithm.from_string(None),
        disaggregation_mode=scheduler.DisaggregationMode.NULL, grammar_manager=NS(has_waiting_grammars=lambda: False),
        load_inquirer=NS(_get_num_pending_tokens=lambda **kw: 0), beam_coordinator=NS(pending_member_rows=lambda _: 0),
        dp_attn_adapter=NS(maybe_prepare_mlp_sync_batch=lambda batch, **kw: batch,
                           maybe_convert_decode_to_extend=lambda batch: batch),
        ngram_embedding_manager=NS(prepare_for_forward=lambda batch, **kw: batch),
        enable_unified_memory=False, is_generation=True, _apply_war_barrier=noop,
    )
    host.init_schedule_policy()
    requests = []
    for rid in range(replica, 128, dp):
        params = SamplingParams(max_new_tokens=128, temperature=0, ignore_eos=True)
        params.normalize(None)
        req = schedule_batch.Req(str(rid), '', array('q', prompts[rid]), params, vocab_size=vocab,
                                 disagg_mode=host.disaggregation_mode)
        requests.append(req)
        host._add_request_to_queue(req)

    def slots(batch):
        rows = torch.tensor([int(r.rid) for r in batch.reqs], dtype=torch.long)
        return torch.arange(batch.extend_num_tokens), rows, rows

    plans, events = [], []
    original = host.get_next_batch_to_run
    if options.get('audit_forcing'):
        from check_bs128_prefill_forcing import SamplingInfo, processor, worker_sample
        force = processor(Path('/inputs/processor.py'))
        output = Path('/tmp') / f'forcing-{replica}'
        output.mkdir()
        params = {r.rid: dict(force=[9 + (int(r.rid)*17 + i*13) % 128 for i in range(128)],
                              tag='synthetic-'+r.rid, key='synthetic-'+r.rid, K=4, out=str(output))
                  for r in requests}

    def describe(batch):
        if batch.forward_mode.is_extend():
            rows = [(int(r.rid), r.prefix_len, r.extend_end) for r in batch.reqs]
            expected = [i for rid, start, end in rows for i in prompts[rid][start:end]]
            if batch.prefill_input_ids_cpu.tolist() != expected or len(expected) != batch.extend_num_tokens:
                raise ValueError('Prepared prefill differs from submitted workload')
            mode = 'extend'
        elif batch.forward_mode.is_decode():
            rows = [(int(r.rid), n - 1, n) for r, n in zip(batch.reqs, batch.seq_lens_cpu.tolist(), strict=True)]
            mode = 'decode'
        else:
            raise ValueError('Unexpected batch mode')
        return mode, rows

    def plan(**kwargs):
        result = original(**kwargs)
        batch = result.batch_to_run
        if batch is None:
            return result
        batch.is_extend_in_batch = batch.forward_mode.is_extend()
        mode, rows = describe(batch)
        events.append(('ready', len(plans)))
        plans.append(dict(mode=mode, rows=rows, waiting=len(host.waiting_queue)))
        return result

    def forward(batch):
        if len(plans) > 20000:
            raise ValueError('Scheduler did not converge')
        host.forward_ct += 1
        host.processed_tokens_counter += batch.extend_num_tokens if batch.forward_mode.is_extend() else len(batch.reqs)
        step = len(plans)-1
        if describe(batch) != (plans[step]['mode'], plans[step]['rows']):
            raise ValueError('Launch payload changed after admission')
        events.append(('launch', step))
        if options.get('audit_forcing'):
            # Drive the submitted TpModelWorker sampling branch on exactly the
            # rows admitted by Scheduler, including inflight middle chunks.
            rows = list(range(len(batch.reqs)))
            entry = NS(rows=rows, indices=torch.arange(len(rows)), processor=force)
            info = SamplingInfo(grammars=None, custom_params=[params[r.rid] for r in batch.reqs],
                                custom_logit_processor={0: entry})
            tokens = worker_sample(info, batch.reqs[0], vocab=256)
            plans[step]['sampled'] = tokens.tolist()
        else:
            tokens = torch.full((len(batch.reqs),), 7)
        return NS(step=step, delay_sample_func=None, tokens=tokens)

    def consume(batch, result):
        events.append(('wait', result.step))
        if [int(r.rid) for r in batch.reqs] != [r[0] for r in plans[result.step]['rows']]:
            raise ValueError('Result/request mismatch')
        if options.get('audit_forcing'):
            starts = [len(r.output_ids) for r in batch.reqs]
        if batch.forward_mode.is_extend():
            consume_prefill(batch, result.tokens)
        else:
            for req, token in zip(batch.reqs, result.tokens.tolist(), strict=True):
                req.output_ids.append(token)
                req.update_finish_state()
        if options.get('audit_forcing'):
            plans[result.step]['committed'] = [list(r.output_ids[start:])
                                                for r, start in zip(batch.reqs, starts, strict=True)]
        host.gracefully_exit = all(req.finished() for req in requests)

    def stalled():
        raise ValueError('Empty plan before completion')

    sample = host.launch_batch_sample_if_needed

    def launch_sample(result, batch):
        if result is not None:
            if batch is None or [int(r.rid) for r in batch.reqs] != [r[0] for r in plans[result.step]['rows']]:
                raise ValueError('Sample/request mismatch')
            events.append(('sample', result.step))
        return sample(result, batch)

    host._apply_war_barrier = lambda: events.append(('war', len(plans)-1))
    host.launch_batch_sample_if_needed = launch_sample
    host.ingest_requests = lambda: events.append(('poll', len(plans)))
    host.get_next_batch_to_run = plan
    host.run_batch = forward
    host.process_batch_result = consume
    host.on_idle = stalled
    miss = NS(mamba_branching_seqlen=None, cache_protected_len=None)
    sampling = NS(penalizer_orchestrator=NS(is_required=False), filter_batch=noop, merge_batch=noop)
    with (patch.object(schedule_batch, 'match_kv_cache', return_value=miss),
          patch.object(schedule_batch, 'alloc_for_extend', slots),
          patch.object(schedule_batch, 'alloc_for_decode', lambda batch, **kw: torch.arange(len(batch.reqs))),
          patch.object(schedule_batch.ScheduleBatch, 'check_decode_mem', return_value=True),
          patch.object(schedule_batch.SamplingBatchInfo, 'from_schedule_batch', return_value=sampling),
          patch.object(scheduler, 'checkpoint_kv_cache', lambda req, _: setattr(req, 'prefix_len', req.extend_end))):
        host.event_loop_overlap()
    if host.waiting_queue or host.chunked_req or host.result_queue or any(len(r.output_ids) != 128 for r in requests):
        raise ValueError('Incomplete synthetic result drain')
    if options.get('audit_forcing'):
        committed = {r.rid: [] for r in requests}
        for item in plans:
            for (rid, _, _), tokens in zip(item['rows'], item['committed'], strict=True):
                committed[str(rid)].extend(tokens)
        if any(list(r.output_ids) != committed[r.rid] for r in requests):
            raise ValueError('Request outputs changed after commitment')
    return topology, plans, events


def main():
    path = Path('/candidate/sglang/srt/managers/scheduler.py')
    if Path(scheduler.__file__).resolve() != path:
        raise ValueError('Not executing submitted scheduler')
    executed = {}

    def enter(frame, event, arg):
        if event == 'call':
            code = frame.f_code
            if code.co_filename.startswith('/candidate/sglang/srt/'):
                module = code.co_filename.removeprefix('/candidate/')
                executed.setdefault(module, set()).add(code.co_qualname)
    opts = json.loads(Path('/inputs/options.json').read_text())
    text = json.loads(Path('/model/config.json').read_text())['text_config']
    if (text['num_hidden_layers'], text['num_experts'], text['hidden_size']) != (60, 512, 4096):
        raise ValueError('Expected original 397B model config')
    data = Path('/inputs/workload.json').read_bytes()
    prompts = [row['input_ids'] for row in json.loads(data)]
    replicas, events = [], []
    sys.setprofile(enter)
    try:
        for replica in range(opts['dp']):
            topology, plans, calls = replay(opts, replica, prompts, text['vocab_size'])
            replicas.append(plans)
            events.append(calls)
    finally:
        sys.setprofile(None)
    record = dict(topology=topology, scheduler_sha256=sha256(path.read_bytes()).hexdigest(),
                  executed={k: sorted(v) for k, v in executed.items()},
                  prompts_sha256=sha256(data).hexdigest(), replicas=replicas, effects=events,
                  events=[[e for e in calls if e[0] not in ('sample', 'war')] for calls in events])
    attn_cp = opts.get('attn_cp', 1)
    if attn_cp != 1:
        record['attn_cp_size'] = attn_cp
    if opts.get('audit_forcing'):
        from sglang.srt.layers.dp_attention import compute_dp_attention_world_info
        record['attention_mesh'] = [compute_dp_attention_world_info(r, 16, opts['dp'], attn_cp) for r in range(16)]
    if opts['device']:
        from bs128_device import InvalidCandidateError, observe
        from bs128_fa3 import decode_orders
        ep = opts.get('ep', 16)
        if record['topology'] != [2, 16, ep, opts['dp']]:
            raise ValueError('Unexpected BS128 topology')
        dp_width = 16 // opts['dp']
        canonical_mesh = [[i % dp_width, dp_width, i // dp_width, opts['dp']] for i in range(16)]
        order_record = dict(record, topology=[2, 16, 16, opts['dp']], attention_mesh=canonical_mesh)
        orders = decode_orders(order_record, list(map(len, prompts)))
        # The isolated seed reconstructs the candidate's rank geometry using
        # only outer-validated integral IDs. No candidate imports or costs.
        try:
            record.update(observe(prompts, record['prompts_sha256'], opts, opts.get('orders', orders),
                                  record_executed=executed))
        except InvalidCandidateError as exc:
            print(json.dumps(dict(invalid_candidate=str(exc)), allow_nan=False))
            return
        record['executed'] = {k: sorted(v) for k, v in executed.items()}
    print(json.dumps(record, allow_nan=False))


if __name__ == '__main__':
    main()
