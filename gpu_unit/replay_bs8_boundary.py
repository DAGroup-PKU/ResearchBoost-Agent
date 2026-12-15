"""Compare adjacent submitted attention/MoE handoffs for identical decoder inputs."""
from contextlib import ExitStack

import torch


def boundary_controls(model, rank):
    from sglang.kernels.ops.communication import nvls_direct_ar
    from sglang.kernels.ops.moe import hopper_bf16_moe_smallm
    from sglang.srt.layers.layer_boundary import UnreducedOutput
    from sglang.srt.model_executor.forward_batch_info import CaptureHiddenMode, ForwardBatch, ForwardMode
    from sglang.srt.runtime_context import get_parallel
    from sglang_ep8_launch import dispatch
    from sglang_nvls import bind_planes, multicast_state

    rows = 8
    def tensor(*shape):
        return torch.empty(shape, device="meta", dtype=torch.bfloat16)
    resid = tensor(rows, 4096)
    state = multicast_state(resid, rank)
    batch = ForwardBatch(forward_mode=ForwardMode.DECODE, capture_hidden_mode=CaptureHiddenMode.NULL,
                         batch_size=rows, input_ids=torch.arange(rows), req_pool_indices=torch.arange(rows),
                         seq_lens=torch.full((rows,), 8192), out_cache_loc=torch.arange(rows),
                         seq_lens_sum=rows*8192)
    group = get_parallel().tp_group
    ffn = model.layers[0].ffn_boundary
    attn = model.layers[1].attn_boundary
    observed = []
    with ExitStack() as stack:
        bind_planes(stack, state, observed.append)
        partial = nvls_direct_ar.nvls_gemm_k1024_direct_push(tensor(rows,1024), tensor(4096,1024))
        result = ffn.fusions._ffn_input_add_norm(ffn.plan, partial, resid, batch)
        if result is None or result[0].shape != resid.shape:
            raise ValueError("Original FFN boundary declined the direct projection")
        args = (resid, tensor(512,4096), tensor(64,2048,4096), tensor(64,4096,1024),
                tensor(256,4096), tensor(4096,128), tensor(4096), rank*64, (rank+1)*64)
        for push in (True, False):
            partial, entry = dispatch(hopper_bf16_moe_smallm, args,
                dict(w13_backup=tensor(21,2048,4096), w2_backup=tensor(21,4096,1024),
                     skip_cast=True, nvls_direct_push=push), state)
            observed.append((entry, "moe", rank, rows))
            out = attn.fusions._all_reduce_add_norm(attn.plan, UnreducedOutput(partial, group), resid, batch, None)
            if out is None or out[0].shape != resid.shape:
                raise ValueError("Original attention boundary declined the MoE handoff")
        # Ordinary local experts produce a real BF16 partial rather than the direct-push marker.
        out = attn.fusions._all_reduce_add_norm(attn.plan, UnreducedOutput(torch.empty_like(resid), group), resid, batch, None)
        if out is None:
            raise ValueError("Plain BF16 partial was not consumed")
    return observed
