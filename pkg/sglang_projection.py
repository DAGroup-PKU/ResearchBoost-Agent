"""Preserve historical projection modules while emulating the attention kernel boundaries."""
import os
from contextlib import ExitStack
from importlib.util import find_spec
from unittest.mock import patch

import torch
import torch.nn.functional as F


def instrument_layer(stack, layer, index, calls, lengths, page_descriptor=None, page_table=None,
                     mamba_slots=None, mamba_pool_size=None):
    from sglang.srt.models import qwen3_5

    observe_dispatch = len(lengths) <= 8 and find_spec("sglang.kernels.ops.gemm.hopper_bf16_smallm_gemm") is not None

    def track(module, name):
        if observe_dispatch:
            from sglang_linear_dispatch import linear_dispatch, operand_layout
            method = module.quant_method
            original = method.apply
            def launch(mod, x, bias=None):
                out, branch = linear_dispatch(lambda: original(mod, x, bias), x, mod.weight, emulate=True)
                n, k = mod.weight.shape
                shape = (x.numel() // k, k, n, type(mod).__name__, type(method).__name__, operand_layout(mod.weight, x, bias), branch)
                calls.append(("projection", name, shape))
                return out
            if name == "router":
                # Router logits are supplied by the workload. Observe the projection they replace.
                def observe_router(mod, args):
                    launch(mod, args[0], mod.bias)
                handle = module.register_forward_pre_hook(observe_router)
                stack.callback(handle.remove)
            else:
                stack.enter_context(patch.object(method, "apply", launch))
            return

        def observe(mod, args):
            x = args[0]
            n, k = mod.weight.shape
            assert x.shape[-1] == k
            calls.append(("projection", name, (x.numel() // k, k, n)))
        handle = module.register_forward_pre_hook(observe)
        stack.callback(handle.remove)

    if observe_dispatch:
        track(layer.mlp.gate, "router")
    shared = layer.mlp.shared_expert
    track(shared.gate_up_proj, "shared_gate_up")
    track(shared.down_proj, "shared_down")
    def activate(x):
        gate, up = x.chunk(2, dim=-1)
        return F.silu(gate) * up
    stack.enter_context(patch.object(shared.act_fn, "forward", activate))

    if hasattr(layer, "linear_attn"):
        gdn = layer.linear_attn
        if observe_dispatch:
            with patch.object(qwen3_5, "_is_cuda", True):
                if os.getenv("SGLANG_OPT_QWEN35_FUSED_IN_PROJ") == "1":
                    gdn.finalize_fused_in_proj()
                if os.getenv("SGLANG_OPT_SM90_GDN_FUSED_DECODE") == "1":
                    gdn.finalize_fused_gdn_decode()
        track(gdn.in_proj_qkvz, "gdn_qkvz")
        track(gdn.in_proj_ba, "gdn_ba")
        track(gdn.out_proj, "gdn_output")
        def split(qkvz, ba, *geometry):
            if observe_dispatch:
                calls.append(("gdn_unpack", index, (len(qkvz), qkvz.shape[1], ba.shape[1],
                                                    qkvz.stride(0), ba.stride(0), str(qkvz.dtype))))
            q, k, v, z, b, a = gdn.fix_query_key_value_ordering(qkvz, ba)
            mixed = torch.cat((q, k, v.flatten(1)), dim=1)
            return mixed, z.contiguous(), b.contiguous(), a.contiguous()
        # This split is shared across layers. Install it only while this instance runs.
        def packed(x, weight, bias):
            from sglang.srt.layers.quantization import unquant
            from sglang_linear_dispatch import linear_dispatch, operand_layout
            out, branch = linear_dispatch(lambda: unquant._bf16_gemm_dispatch_impl(x, weight, bias),
                                          x, weight, emulate=True)
            n, k = weight.shape
            shape = (x.numel() // k, k, n, type(gdn).__name__, "bf16_gemm_dispatch",
                     operand_layout(weight, x, bias), branch)
            calls.append(("projection", "gdn_packed_input", shape))
            return out

        def packed_bs128(x, weight, bias):
            n, k = weight.shape
            assert x.shape[-1] == k
            calls.append(("projection", "gdn_packed_input", (x.numel() // k, k, n)))
            return F.linear(x, weight, bias)

        def invoke(module, args):
            with ExitStack() as dispatch:
                dispatch.enter_context(patch.object(qwen3_5, "fused_qkvzba_split_reshape_cat_contiguous", split))
                if observe_dispatch:
                    enabled = qwen3_5.envs.SGLANG_ENABLE_GDN_DECODE_FUSED_PROJ_CONV.get()
                    dispatch.enter_context(patch.object(qwen3_5, "_gdn_decode_fused_proj_conv", enabled))
                    if module._fused_in_proj_weight is not None:
                        dispatch.enter_context(patch.object(qwen3_5, "bf16_gemm_dispatch", packed))
                    if getattr(module, "_fused_gdn_decode_params", None) is not None:
                        from sglang_gdn_conv import bind_fused_gdn
                        bind_fused_gdn(dispatch, module, args[-1], index, calls, mamba_slots, mamba_pool_size)
                elif module._fused_in_proj_weight is not None:
                    dispatch.enter_context(patch.object(qwen3_5, "bf16_gemm_dispatch", packed_bs128))
                return type(module).forward(module, *args)
        stack.enter_context(patch.object(gdn, "forward", lambda *args: invoke(gdn, args)))
        def recurrent(batch, mixed_qkv, a, b):
            if observe_dispatch:
                from sglang_gdn_conv import archived_gdn_decode
                return archived_gdn_decode(gdn, batch, mixed_qkv, a, b, index, calls, mamba_slots, mamba_pool_size, split)
            if isinstance(mixed_qkv, tuple):
                qkvz, ba = mixed_qkv
                mixed, z, _, _ = split(qkvz, ba)
            else:
                mixed, z = mixed_qkv, None
            rows = mixed.shape[0]
            output = mixed.new_empty((rows, gdn.num_v_heads // gdn.attn_tp_size, gdn.head_v_dim))
            calls.append(("gdn", index, tuple(output.shape)))
            calls.append(("gdn_geometry", index, (rows, gdn.num_k_heads // gdn.attn_tp_size,
                                                  output.shape[1], gdn.head_k_dim, gdn.head_v_dim)))
            return output if z is None else (output, z)
        stack.enter_context(patch.object(gdn.attn, "forward", recurrent))
        def gated_norm(value, z):
            norm = gdn.norm
            if not norm.norm_before_gate or norm.group_size is not None:
                raise ValueError("Only ungrouped normalization before gating is supported")
            activation = {"swish": F.silu, "silu": F.silu, "sigmoid": torch.sigmoid}[norm.activation]
            normalized = F.rms_norm(value.float(), (value.shape[-1],), norm.weight.float(), norm.eps)
            return (normalized * activation(z.float())).to(value.dtype)
        stack.enter_context(patch.object(gdn.norm, "forward", gated_norm))
    else:
        track(layer.qkv_proj, "attention_qkv")
        track(layer.o_proj, "attention_output")
        def prepare(positions, hidden_states, forward_batch):
            def rope(qg, k, *args, has_gate, **kwargs):
                q, gate = qg.reshape(len(qg), layer.num_heads, -1).chunk(2, dim=-1)
                return q.contiguous(), k.contiguous(), gate.contiguous()
            with patch.object(qwen3_5, "fused_qk_gemma_rmsnorm_rope_gate", rope, create=True):
                return layer.forward_prepare_cuda_fused(positions, hidden_states)
        stack.enter_context(patch.object(layer, "_prepare_qkv_gate", prepare))
        def attention(q, k, v, forward_batch, *, save_kv_cache=True):
            calls.append(("attention", index, tuple(q.shape)))
            geometry = (len(q), layer.num_heads, layer.num_kv_heads, layer.head_dim, lengths)
            if page_descriptor is not None:
                geometry += (page_descriptor,)
            calls.append(("attention_geometry", index, geometry))
            return q.new_empty(q.shape, dtype=torch.bfloat16 if q.dtype == torch.float8_e4m3fn else q.dtype)
        stack.enter_context(patch.object(layer.attn, "forward", attention))
        if page_table is not None and os.environ.get("SGLANG_OPT_FUSED_FP8_QKV_STORE") == "1":
            from sglang_fp8_attention import bind_fp8_attention
            bind_fp8_attention(stack, layer, index, calls, lengths, page_table, page_descriptor)
