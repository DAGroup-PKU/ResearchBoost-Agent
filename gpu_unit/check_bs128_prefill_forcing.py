"""Exercise the archived prefill planner and native judge processor on a generated request."""
import argparse
import ast
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import torch
from sglang.srt.layers.sampler import apply_custom_logit_processor
from sglang.srt.managers.schedule_policy import PrefillAdder
from sglang.srt.managers.schedule_batch import Req
from sglang.srt.managers.tp_worker import TpModelWorker
from sglang.srt.managers.scheduler_components import batch_result_processor as result_processor
from sglang.srt.runtime_context import SpawnRanks, override_platform, publish, get_schedule
from sglang.srt.sampling.custom_logit_processor import CustomLogitProcessor
from sglang.srt.server_args import ServerArgs


def processor(judge):
    source = ast.parse(judge.read_text())
    cls, = [node for node in source.body if isinstance(node, ast.ClassDef) and node.name == "ForceAndRecord"]
    scope = {"CustomLogitProcessor": CustomLogitProcessor}
    exec(compile(ast.Module(body=[cls], type_ignores=[]), str(judge), "exec"), scope)
    return scope["ForceAndRecord"]()


class SamplingInfo(SimpleNamespace):
    def __len__(self):
        return len(self.custom_params)


def prefill_output(req, token, middle):
    def noop(*args, **kwargs):
        pass

    req.inflight_middle_chunks = int(middle)
    req.is_retracted = req.return_sampling_mask = False
    req.discard_output_reason = req.beam_group = req.grammar = None
    req.finished = lambda: False
    req.update_finish_state = noop
    req.time_stats = SimpleNamespace(set_prefill_finished_time=noop, set_last_chunked_prefill_finish_time=noop)
    batch = SimpleNamespace(reqs=[req], decoding_reqs=[], prefill_stats=None,
                            return_logprob=True, return_hidden_states=False)
    consume_prefill(batch, token.reshape(1))


def consume_prefill(batch, tokens):
    """Drive the pinned result processor without allocating KV or reporting metrics.

    The scheduler replay passes real Req objects, including their finish state
    and inflight counters. Only prefill_output above uses a single-row fixture.
    """
    def noop(*args, **kwargs):
        pass

    if tokens.numel() != len(batch.reqs):
        raise ValueError("One synthetic forward result required per prefill row")
    result = SimpleNamespace(next_token_ids=tokens, logits_output=None, copy_done=None,
                             can_run_cuda_graph=False, auxiliary_host_output=None, routed_experts_output=None,
                             indexer_topk_output=None, extend_input_len_per_req=None, extend_logprob_start_len_per_req=None)
    host = SimpleNamespace(is_generation=True, tree_cache=None, output_streamer=SimpleNamespace(stream_output=noop),
        token_to_kv_pool_allocator=SimpleNamespace(free_group_begin=noop, free_group_end=noop),
        snapshot_auxiliary_output_starts=noop, move_logprobs_to_cpu=noop, materialize_sampling_mask_output=noop,
        _validate_pp_skip_output_comm=noop, _get_prefill_hidden_capture_mode=noop,
        _maybe_collect_customized_info=noop, _maybe_update_reasoning_tokens=noop,
        _maybe_collect_routed_experts=noop, _maybe_collect_indexer_topk=noop,
        metrics_reporter=SimpleNamespace(report_prefill_stats=noop),
        _apply_chunked_prefill_logprobs=noop, _apply_prefill_logprobs=noop)
    with (patch.object(result_processor, "checkpoint_kv_cache", noop),
          patch.object(result_processor, "release_kv_cache", noop)):
        result_processor.SchedulerBatchResultProcessor.process_batch_result_prefill(host, batch, result)


def worker_sample(info, req, *, vocab=32):
    def forward(batch, **kwargs):
        logits = torch.arange(vocab, dtype=torch.float32).repeat(len(info), 1)
        output = SimpleNamespace(next_token_logits=logits)
        return SimpleNamespace(logits_output=output, can_run_graph=False, expert_distribution_metrics=None,
                               routed_experts_output=None, indexer_topk_output=None)

    def sample(output, batch):
        apply_custom_logit_processor(output.next_token_logits, batch.sampling_info)
        return output.next_token_logits.argmax(dim=-1)

    batch = SimpleNamespace(is_prefill_only=Req.is_prefill_only.fget(req), sampling_info=info,
                            apply_deprecated_skip_attn_backend_init=lambda _: None)
    worker = SimpleNamespace(is_dllm=lambda: False, pp_group=SimpleNamespace(is_last_rank=True),
        model_runner=SimpleNamespace(forward=forward, sample=sample), enable_overlap=True, enable_spec=False,
        _maybe_finalize_elastic_cuda_graph_scale=lambda: None)
    result = TpModelWorker.forward_batch_generation(worker, None, forward_batch=batch)
    if result.delay_sample_func is not None:
        result.delay_sample_func()
    return result.next_token_ids


def run(model, judge, dp, chunk, prompt_length):
    with override_platform(is_cuda=True):
        args = ServerArgs(model_path=str(model), device="cpu", tp_size=16, ep_size=16,
                          dp_size=dp, enable_dp_attention=dp > 1, enable_dp_lm_head=dp > 1,
                          page_size=64, chunked_prefill_size=chunk)
        publish(args, role="scheduler", ranks=SpawnRanks(world_rank=0, gpu_id=0))
    planner = PrefillAdder.__new__(PrefillAdder)
    planner.page_size = 64
    planner.exact_chunk_fill = False
    planner.dllm_config = None
    planner.can_run_list = []
    planner.rem_chunk_tokens = get_schedule().chunked_prefill_size
    # Isolate chunking from exhaustion: all cache allocations can be fulfilled.
    planner.memory_budget = SimpleNamespace(check_prefill=lambda **kw: (True, kw["chunk_limit"]))
    force = list(range(9, 17))
    req = SimpleNamespace(prefix_len=0, full_untruncated_fill_ids=range(prompt_length),
                          output_ids=[], auxiliary_swa_host_hit_length=0,
                          sampling_params=SimpleNamespace(max_new_tokens=len(force)))
    parts = []
    while req.prefix_len < prompt_length:
        admission = planner._select_prefill_admission(req, total_tokens=prompt_length+len(force),
                    host_hit_length=0, swa_host_hit_length=0, truncation_align_size=None)
        if admission.extend_len <= 0:
            raise ValueError("Prefill made no progress")
        req.prefix_len += admission.extend_len
        parts.append(admission.extend_len)
        if admission.is_chunked != (req.prefix_len < prompt_length):
            raise ValueError("Inconsistent prefill boundary")
    with TemporaryDirectory() as tmp:
        params = dict(force=force, tag="synthetic", key="synthetic", K=4, out=tmp)
        entry = SimpleNamespace(rows=[0], indices=torch.tensor([0]), processor=processor(judge))
        info = SamplingInfo(grammars=None, custom_params=[params], custom_logit_processor={0:entry})
        emitted = req.output_ids
        for step in range(len(parts) + len(force) - 1):
            token = worker_sample(info, req)
            if step < len(parts):
                prefill_output(req, token, step + 1 < len(parts))
            else:
                emitted.append(int(token.item()))
    return dict(attention_dp=dp, requested_chunk=chunk, resolved_chunk=planner.rem_chunk_tokens,
                prompt_length=prompt_length, prefill_lengths=parts, emitted=emitted,
                expected=force, exact_match=emitted == force)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("judge", type=Path)
    parser.add_argument("dp", type=int)
    parser.add_argument("chunk", type=int)
    parser.add_argument("length", type=int)
    args = parser.parse_args()
    print(json.dumps(run(args.model, args.judge, args.dp, args.chunk, args.length)))
