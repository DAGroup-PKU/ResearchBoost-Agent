"""Run the archived ModelRunner sampling decision with instrumented device kernels."""
from contextlib import ExitStack
from types import SimpleNamespace
from unittest.mock import patch

import torch


def sample(output, batch, vocab_size, temperature, top_k, top_p, calls, *, sampled_logprobs=False, multicast=False, graph_observer=None, server=None):
    from sglang.srt.layers.sampler import Sampler
    from sglang.srt.model_executor.model_runner import ModelRunner
    from sglang.srt.sampling.sampling_batch_info import SamplingBatchInfo
    from sharded_sampler import ShardedSamplerReference

    rows = batch.batch_size
    info = SamplingBatchInfo(
        temperatures=torch.full((rows, 1), temperature), top_ks=torch.full((rows,), top_k, dtype=torch.int32),
        top_ps=torch.full((rows,), top_p), min_ps=torch.zeros(rows), is_all_greedy=top_k == 1,
        is_any_greedy=top_k == 1, need_top_p_sampling=top_p < 1, need_top_k_sampling=top_k < vocab_size,
        need_min_p_sampling=False, vocab_size=vocab_size, max_top_k=top_k)
    batch.sampling_info = info
    batch.return_logprob = sampled_logprobs
    batch.top_logprobs_nums = [0] * rows if sampled_logprobs else None
    batch.token_ids_logprobs = [None] * rows if sampled_logprobs else None
    runner = ModelRunner.__new__(ModelRunner)
    runner.sampler = Sampler()
    runner.sampling_observer = runner.watermark_state = None
    runner.ngram_embedding_manager = SimpleNamespace(update_after_decode=lambda **_: None)

    def dense(logits_output, info, *args):
        if getattr(logits_output, "is_tp_sharded_logits", False):
            if not info.is_all_greedy:
                raise ValueError("The submitted distributed stochastic sampler requires a sharded replay")
            shard = logits_output.next_token_logits
            logits_output.materialize_tp_sharded_logits()
            full = logits_output.next_token_logits
            if full.shape != (rows, vocab_size):
                raise ValueError("Incomplete vocabulary after TP logits gather")
            if shard.dtype != full.dtype:
                calls.append(("logits_copy", "aten._to_copy.default",
                              (*full.shape, *full.stride(), str(shard.dtype), str(full.dtype))))
        logits = logits_output.next_token_logits
        if logits.shape[1] != vocab_size:
            raise ValueError("Dense sampler cannot operate on a partial vocabulary")
        if logits.dtype != torch.float32:
            if not info.is_all_greedy or logits.dtype != torch.bfloat16:
                raise ValueError("Unsupported dense sampler input dtype")
            calls.append(("logits_copy", "aten._to_copy.default",
                          (*logits.shape, *logits.stride(), str(logits.dtype), str(torch.float32))))
            logits = logits.float()
        op = "dense_greedy" if info.is_all_greedy else "dense_sampling"
        calls.append(("sampling", op, (*logits.shape, top_k, top_p)))
        if info.is_all_greedy:
            return logits.argmax(-1)
        from dense_sampler import joint_sample
        return joint_sample(logits, info.temperatures, info.top_ks, info.top_ps,
                            torch.rand(rows, device=logits.device))

    class Extension:
        @staticmethod
        def sharded_local_softmax_topk(logits, temperatures, packed, valid, offset, k):
            calls.append(("sampling", "sharded_local", (*logits.shape, valid, k)))
            ShardedSamplerReference.sharded_local_softmax_topk(logits, temperatures, packed, valid, offset, k)

        @staticmethod
        def sharded_global_merge_sample(gathered, uniform, ks, ps, tokens, lp, batch, tp, k):
            calls.append(("sampling", "sharded_merge", (batch, tp, k)))
            ShardedSamplerReference.sharded_global_merge_sample(gathered, uniform, ks, ps, tokens, lp, batch, tp, k)

    with ExitStack() as stack:
        if sampled_logprobs:
            from sglang.srt.runtime_context import get_exec
            from sglang_hopper_sampler import trace_hopper_sampler
            stack.enter_context(get_exec().kernel.override(sampling_backend="flashinfer"))
            if graph_observer is not None:
                from sglang.srt.runtime_context import get_spec
                from sglang.srt.speculative.spec_info import SpeculativeAlgorithm
                from sglang_sampler_graph import capture_sampler
                runner.server_args = server
                runner.spec_algorithm = SpeculativeAlgorithm.from_string(get_spec().speculative_algorithm)
                runner.is_draft_worker = False
                runner.lora_manager = None
                with ExitStack() as capture:
                    captured_calls = []
                    trace_hopper_sampler(capture, captured_calls, top_k, top_p, sampled_logprobs, multicast)
                    accepted, request_eligible = capture_sampler(output, batch, runner, server)
                if len(captured_calls) != int(accepted):
                    raise ValueError("Graph capture and recorded sampler launches disagree")
                graph_observer(captured_calls, request_eligible)
            trace_hopper_sampler(stack, calls, top_k, top_p, sampled_logprobs, multicast)
        else:
            stack.enter_context(patch.object(runner.sampler, "forward", dense))
        if getattr(output, "next_token_logits_is_sharded", False):
            from sglang.kernels.ops.sampling import sharded_topk_sampler
            stack.enter_context(patch.object(sharded_topk_sampler, "_get_ext", return_value=Extension))
        tokens = runner.sample(output, batch)
        assert tokens.shape == (rows,)
        if sampled_logprobs and output.next_token_logprobs.shape != (rows,):
            raise ValueError("Missing per-token sampled log probabilities")
