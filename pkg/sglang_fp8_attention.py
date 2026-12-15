"""Bind the archived full-attention dispatcher to a shape-only FP8 KV pool."""
from contextlib import ExitStack
from types import SimpleNamespace
from unittest.mock import patch

import torch


def bind_fp8_attention(stack, layer, index, calls, lengths, table, descriptor):
    from fp8_store_dispatch import instrument_store
    from sglang.kernels.ops.attention import fused_qk_rmsnorm_rope_gate as rope
    from sglang.kernels.ops.attention import hopper_fp8_gqa4_d256_decode as split_kv
    from sglang.srt.layers.attention.flashattention_backend import FlashAttentionBackend
    from sglang.srt.model_executor import forward_context
    from sglang.srt.models import qwen3_5

    page = descriptor[0]
    slots = (1 + int(table.max())) * page
    attn = layer.attn

    def cache():
        return torch.empty(slots, attn.tp_k_head_num, attn.head_dim, device="meta", dtype=torch.float8_e4m3fn)

    buffers = cache(), cache()
    backend = object.__new__(FlashAttentionBackend)
    backend.token_to_kv_pool = SimpleNamespace(get_kv_buffer=lambda layer_id: buffers)
    backend.page_size = page
    backend.kv_cache_dtype = torch.float8_e4m3fn
    backend.kv_cache_is_mxfp8 = backend.use_mla = backend.fa_skip_kv_cache = False
    backend.use_sliding_window_kv_pool = False
    backend.kv_index_translator = SimpleNamespace(is_translating=False)
    backend._kv_shard_pool = backend.local_attn_builder = None
    seq = torch.tensor(lengths, dtype=torch.int32, device="cpu")
    backend.forward_metadata = SimpleNamespace(page_table=table, cache_seqlens_int32=seq, swa_out_cache_loc=None)
    offsets = seq.long() - 1
    expected_locs = table[torch.arange(len(seq), device="cpu"), offsets // page].long() * page + offsets % page

    def write(variant, geometry, locations):
        if not torch.equal(locations, expected_locs):
            raise ValueError("KV write does not address the last token of each request")
        calls.append(("fp8_qkv_store", index, (variant, geometry, tuple(locations.tolist()))))

    class KernelModule:
        def __getattr__(self, name):
            def launch(q, k, v, pages, lens, gate, ws_o, ws_lse, out, scale):
                if not torch.equal(pages, table) or not torch.equal(lens, seq):
                    raise ValueError("Archived attention received different requests or KV pages")
                geometry = (len(q), q.shape[1], k.shape[2], q.shape[2], lengths, descriptor, name)
                calls.append(("gated_gqa4", index, geometry))
            return launch

    original = layer.self_attention
    def invoke(*args, **kwargs):
        with ExitStack() as native:
            native.enter_context(patch.object(qwen3_5, "_is_cuda", True))
            native.enter_context(patch.object(forward_context, "get_attn_backend", return_value=backend))
            native.enter_context(patch.object(rope, "_ENABLE_PDL", True))  # SM90 transfer target
            native.enter_context(instrument_store(rope, write, emulate=True))
            native.enter_context(patch.object(split_kv, "_jit_hopper_fp8_gqa4_d256_decode_module", return_value=KernelModule()))
            native.enter_context(patch.object(torch.cuda, "current_device", return_value=0))
            return original(*args, **kwargs)
    stack.enter_context(patch.object(layer, "self_attention", invoke))
