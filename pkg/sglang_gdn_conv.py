"""Replay one archived GDN decode backend on fixed, shape-only state slots."""
from contextlib import ExitStack
from types import SimpleNamespace
from unittest.mock import PropertyMock, patch

import torch


def conv_signature(qkvz, ba, state, weight, indices, activation, slots):
    return (len(qkvz), qkvz.shape[1], ba.shape[1], qkvz.stride(0), ba.stride(0),
            *state.shape, *state.stride(), *weight.shape, *weight.stride(),
            str(qkvz.dtype), str(indices.dtype), activation, *slots)


def gdn_cache(layer, slots, pool_size):
    weight = layer.conv_weights
    dim, width = weight.shape
    state = weight.new_empty((pool_size, dim, width - 1))
    indices = torch.tensor(slots, dtype=torch.int32, device=weight.device)
    cache = SimpleNamespace(conv=[state], temporal=weight.new_empty((pool_size, layer.num_v_heads,
                            layer.head_v_dim, layer.head_k_dim)), replayssm_d=None, replayssm_k=None, replayssm_g=None)
    return cache, indices


def bind_fused_gdn(stack, gdn, batch, index, calls, slots, pool_size):
    from sglang.kernels.ops.attention import hopper_gdn_decode_fused as fused
    from sglang.srt.model_executor import forward_context

    cache, indices = gdn_cache(gdn.attn, slots, pool_size)
    def track(*args):
        if batch.mamba_track_mask is not None:
            raise ValueError("Mamba tracking requires the native slot mapping")
    backend = SimpleNamespace(req_to_token_pool=SimpleNamespace(mamba2_layer_cache=lambda _: cache),
                              forward_metadata=SimpleNamespace(mamba_cache_indices=indices, replayssm_write_pos=None),
                              _track_mamba_state_decode=track)
    class Launch:
        def __getattr__(self, variant):
            if variant not in {"run", "run_v2", "run_v3", "run_v4", "run_v5", "run_v5_bar128", "run_v5_bar128_hk2"}:
                raise AttributeError(variant)
            def invoke(*args):
                operands = tuple((tuple(t.shape), tuple(t.stride()), str(t.dtype)) for t in args[:-1])
                calls.append(("hopper_gdn", index, (variant, operands, tuple(slots), args[-1])))
            return invoke
    stack.enter_context(patch.object(forward_context, "get_attn_backend", return_value=backend))
    stack.enter_context(patch.object(fused, "_jit_hopper_gdn_decode_fused_module", return_value=Launch()))
    stack.enter_context(patch.object(fused, "_GDN_WORKSPACE_PER_DEVICE", {}))
    stack.enter_context(patch.object(torch.cuda, "current_device", return_value=0))


def archived_gdn_decode(gdn, batch, mixed_qkv, a, b, index, calls, slots, pool_size, split):
    from sglang.kernels.ops.attention import triton_gdn_fused_proj as proj
    from sglang.srt.layers.attention.linear import gdn_backend as native

    layer = gdn.attn
    rows = batch.batch_size
    cache, indices = gdn_cache(layer, slots, pool_size)
    def decode(q, k, v, **kwargs):
        from sglang_gdn_state import meta_flashinfer, observe_decode
        out, signature = observe_decode(meta_flashinfer(), dict(q=q, k=k, v=v, **kwargs), slots, emulate=True)
        calls.append(("gdn", index, tuple(v.shape[1:])))
        calls.append(("gdn_geometry", index, (rows, k.shape[2], v.shape[2], k.shape[3], v.shape[3], signature)))
        return out
    def track(*args):
        if batch.mamba_track_mask is not None:
            raise ValueError("Mamba tracking requires the native slot mapping")
    backend = SimpleNamespace(req_to_token_pool=SimpleNamespace(mamba2_layer_cache=lambda _: cache),
                              forward_metadata=SimpleNamespace(mamba_cache_indices=indices, query_start_loc=None,
                                                               replayssm_write_pos=None, replayssm_force_flush=None),
                              kernel_dispatcher=SimpleNamespace(supports_packed_decode=False, decode=decode),
                              _track_mamba_state_decode=track)
    class Launch:
        def __getitem__(self, grid):
            def launch(out, z, b, a, qkvz, ba, state, weight, bias, indices, *args, **kwargs):
                calls.append(("gdn_fused_conv", index, conv_signature(qkvz, ba, state, weight, indices, layer.activation, slots)))
            return launch
    def separate(x, state, weight, bias, activation, *, conv_state_indices):
        calls.append(("gdn_conv", index, (rows, *weight.shape, *state.shape, *state.stride(), str(x.dtype), *slots)))
        return torch.empty_like(x)

    with ExitStack() as stack:
        stack.enter_context(patch.object(torch.Tensor, "is_cuda", new_callable=PropertyMock, return_value=True))
        for name in ("can_use_fused_qkvzba_causal_conv1d_update_contiguous", "fused_qkvzba_causal_conv1d_update_contiguous"):
            stack.enter_context(patch.object(native, name, getattr(proj, name), create=True))
        stack.enter_context(patch.object(native, "fused_qkvzba_split_reshape_cat_contiguous", split, create=True))
        stack.enter_context(patch.object(native, "causal_conv1d_update", separate))
        stack.enter_context(patch.object(proj, "_fused_qkvzba_causal_conv1d_update_contiguous_kernel", Launch()))
        return native.GDNAttnBackend.forward_decode(backend, layer, batch, mixed_qkv, a, b)
