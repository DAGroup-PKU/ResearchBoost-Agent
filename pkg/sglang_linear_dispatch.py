"""Observe the archived BF16 linear dispatch on native and shape-only tensors."""
from contextlib import ExitStack
import os
from unittest.mock import PropertyMock, patch

import torch


def operand_layout(weight, x, bias):
    return (str(x.dtype), tuple(x.stride()), str(weight.dtype), tuple(weight.stride()),
            str(bias.dtype) if bias is not None else None)


def linear_dispatch(call, x, weight, *, emulate):
    from sglang.kernels.ops.gemm import hopper_bf16_smallm_gemm as hopper
    from sglang.srt.layers.quantization import unquant

    branches = []
    native_jit = hopper._jit_hopper_bf16_smallm_gemm_module
    native_linear = unquant.F.linear

    class Kernel:
        def __getattr__(self, name):
            def launch(*args):
                branches.append(name)
                if not emulate:
                    getattr(native_jit(), name)(*args)
            return launch

    def linear(*args):
        branches.append("aten_linear")
        return native_linear(*args)

    with ExitStack() as stack:
        if emulate:
            if x.device.type != "meta" or weight.device.type != "meta":
                raise ValueError("Expected shape-only linear operands")
            stack.enter_context(patch.object(torch.Tensor, "is_cuda", new_callable=PropertyMock, return_value=True))
            # The native allocator aligns each storage base. Its views retain their offsets.
            stack.enter_context(patch.object(torch.Tensor, "data_ptr", lambda t: t.storage_offset() * t.element_size()))
            stack.enter_context(patch.object(unquant, "_enable_hopper_bf16_smallm_gemm",
                                            os.getenv("SGLANG_OPT_SM90_BF16_SMALLM_GEMM") == "1"))
            stack.enter_context(patch.object(unquant, "use_intel_amx_backend", return_value=False))
        stack.enter_context(patch.object(hopper, "_jit_hopper_bf16_smallm_gemm_module", return_value=Kernel()))
        stack.enter_context(patch.object(unquant.F, "linear", linear))
        out = call()
    if len(branches) != 1:
        raise ValueError(f"Unobserved or composite linear implementation: {branches}")
    return out, branches[0]
