"""Compare packed CP8 attention outputs and Q/K/V gradients to serial PyTorch SDPA."""
try:
    import tempfile
    from pathlib import Path
    import sys

    import torch
    import torch.distributed as dist
    import torch.multiprocessing as mp
    import torch.nn.functional as F

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pkg"))
    from training_attention import zigzag_positions
    from megatron_attention import cpu_te_attention
    from megatron.core.extensions.transformer_engine import TEDotProductAttention
    from megatron.core.packed_seq_params import PackedSeqParams
    from megatron.core.transformer.enums import AttnMaskType
    from types import SimpleNamespace


    def worker(rank, store):
        size = 8
        dist.init_process_group("gloo", init_method="file://" + store, rank=rank, world_size=size)
        try:
            ends = [0, 48, 128]
            torch.manual_seed(122)
            q, k, v = [torch.randn(128, h, 16, dtype=torch.float64, requires_grad=True) for h in (32, 2, 2)]
            grad = torch.randn_like(q)
            out = []
            for left, right in zip(ends, ends[1:]):
                args = [x[left:right].transpose(0, 1) for x in (q, k, v)]
                out.append(F.scaled_dot_product_attention(*args, is_causal=True, enable_gqa=True).transpose(0, 1))
            reference = torch.cat(out)
            reference.backward(grad)
            indices = zigzag_positions(ends, rank, size)
            shards = [x[indices].detach().requires_grad_() for x in (q, k, v)]
            config = SimpleNamespace(batch_invariant_mode=False, apply_query_key_layer_scaling=False,
                                     num_query_groups=2, num_attention_heads=32, context_parallel_size=size,
                                     deterministic_mode=False, window_size=None, window_attn_skip_freq=None,
                                     kv_channels=16, softmax_type="vanilla", qk_clip=False, log_max_attention_logit=False,
                                     attention_dropout=0.0, sequence_parallel=False, tensor_model_parallel_size=1)
            cu = torch.tensor(ends, dtype=torch.int32)
            pack = PackedSeqParams(qkv_format="thd", cu_seqlens_q=cu, cu_seqlens_kv=cu, max_seqlen_q=80,
                                   max_seqlen_kv=80, cu_seqlens_q_padded=cu, cu_seqlens_kv_padded=cu)
            for communication in ("p2p", "all_gather"):
                for shard in shards:
                    shard.grad = None
                with cpu_te_attention():
                    core = TEDotProductAttention(config, 4, AttnMaskType.causal, "self",
                                                 cp_comm_type=communication, pg_collection=SimpleNamespace(tp=None, cp=dist.group.WORLD))
                    result = core(*shards, None, AttnMaskType.causal, packed_seq_params=pack).reshape_as(shards[0])
                result.backward(grad[indices])
                for actual, expected in zip([result] + [x.grad for x in shards], [reference, q.grad, k.grad, v.grad]):
                    torch.testing.assert_close(actual, expected[indices], rtol=1e-10, atol=1e-10)
        finally:
            dist.destroy_process_group()


    if __name__ == "__main__":
        torch.set_num_threads(1)
        with tempfile.TemporaryDirectory() as tmp:
            mp.start_processes(worker, args=(tmp + "/store",), nprocs=8, start_method="fork")
        print("CP8 packed causal GQA matched serial outputs and all Q/K/V gradients.")
except ModuleNotFoundError as _exc:
    if (_exc.name or "").split(".")[0] in {"sglang", "megatron", "slime_plugins", "flashinfer", "transformers"}:
        import unittest as _unittest
        raise _unittest.SkipTest(f"optional container dependency unavailable: {_exc.name}") from _exc
    raise
