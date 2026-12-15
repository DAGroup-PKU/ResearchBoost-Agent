"""Run Megatron's original TE wrapper over the CPU packed attention primitive."""
from contextlib import contextmanager
from unittest.mock import patch

import torch
from training_attention import packed_cp_attention


@contextmanager
def cpu_te_attention():
    from megatron.core.extensions.transformer_engine import TEDotProductAttention
    from transformer_engine.pytorch import DotProductAttention

    def init(module, *, num_attention_heads, num_gqa_groups, kv_channels, attention_dropout,
             cp_group, cp_comm_type, softmax_scale=None, **options):
        if attention_dropout or cp_comm_type not in ("p2p", "all_gather") or options.get("tp_size", 1) != 1:
            raise ValueError("Expected dropout-free TP1 context-parallel attention")
        if options.get("window_size") not in (None, (-1, -1)) or options.get("softmax_type", "vanilla") != "vanilla":
            raise ValueError("Unsupported attention window or softmax")
        torch.nn.Module.__init__(module)
        module.cp_group = cp_group
        module.cp_comm_type = cp_comm_type
        module.scale = softmax_scale
        module.head_geometry = (num_attention_heads, num_gqa_groups, kv_channels)

    def forward(module, q, k, v, mask, *, attn_mask_type, qkv_format, cu_seqlens_q, cu_seqlens_kv,
                cu_seqlens_q_padded=None, cu_seqlens_kv_padded=None, **options):
        if qkv_format != "thd" or attn_mask_type != "padding_causal" or mask is not None:
            raise ValueError("Expected packed causal self-attention")
        if (q.shape[1], k.shape[1], q.shape[2]) != module.head_geometry or options.get("core_attention_bias") is not None:
            raise ValueError("Incompatible grouped attention geometry or bias")
        for offsets in (cu_seqlens_kv, cu_seqlens_q_padded, cu_seqlens_kv_padded):
            if offsets is not None and not torch.equal(offsets, cu_seqlens_q):
                raise ValueError("Expected shared offsets without inter-sequence padding")
        out = packed_cp_attention(q, k, v, cu_seqlens_q.tolist(), module.cp_group, module.scale,
                                  communication=module.cp_comm_type)
        return out.flatten(1)

    with patch.object(TEDotProductAttention, "cp_stream", object()), \
            patch.object(DotProductAttention, "__init__", init), patch.object(DotProductAttention, "forward", forward):
        yield
