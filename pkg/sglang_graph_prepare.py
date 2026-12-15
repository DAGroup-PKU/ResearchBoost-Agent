"""Run the archived graph preparation with shape-only kernels and communicator registration."""
from importlib import import_module
from importlib.util import find_spec
from types import SimpleNamespace
from unittest.mock import patch

import torch


def prepare(module, stack, *, nvls, world_size, register_plane):
    # Kernel compilation and device communicator registration are the device boundary.
    targets = {
        "srt.layers.quantization.mxfp4_flashinfer_trtllm_moe": ["register_fused_all_reduce_comm"],
        "kernels.ops.attention.hopper_gdn_decode_fused": ["prewarm_hopper_gdn_decode_fused"],
        "kernels.ops.attention.hopper_fp8_gqa4_d256_decode": ["prewarm_hopper_fp8_gqa4_d256_decode"],
        "kernels.ops.attention.fused_qk_rmsnorm_rope_gate": ["prewarm_hopper_qk_rmsnorm_rope_gate_fp8_kv"],
        "kernels.ops.communication.nvls_direct_ar": ["init_nvls_direct_ar", "_jit_nvls_direct_ar_module",
                                                    "_jit_nvls_direct_ar_tp8_h4096_module"],
        "kernels.ops.gemm.hopper_bf16_smallm_gemm": ["prewarm_hopper_bf16_lm_head_stats"],
    }
    for name, funcs in targets.items():
        path = "sglang." + name
        if find_spec(path) is None:
            continue
        backend = import_module(path)
        for fn in funcs:
            if fn == "register_fused_all_reduce_comm" and register_plane:
                def register(*, max_push_size, max_push_blocks, provider=backend):
                    comm = SimpleNamespace(world_size=world_size, max_push_size=max_push_size,
                                           config=SimpleNamespace(num_push_blocks=max_push_blocks))
                    stack.enter_context(patch.object(provider, "_fused_all_reduce_comm", comm))
                stack.enter_context(patch.object(backend, fn, register))
            elif hasattr(backend, fn):
                value = object() if fn == "init_nvls_direct_ar" and nvls else None
                stack.enter_context(patch.object(backend, fn, return_value=value))
    with torch.device("meta"):
        module.prepare_before_cuda_graph_capture(None)
