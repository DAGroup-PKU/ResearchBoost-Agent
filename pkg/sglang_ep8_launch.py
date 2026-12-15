"""Execute a submitted EP8 launch wrapper on shape tensors and retain the selected device entry point."""
from contextlib import ExitStack
from unittest.mock import patch


def dispatch(backend, args, kwargs, state):
    if args[0].device.type != "meta":
        raise ValueError("EP8 shape dispatch expects meta tensors")
    launches = []
    class Extension:
        def __getattr__(self, name):
            if name not in ("run_ep8", "run_ep8_bkp", "run_ep8_no_cast", "run_ep8_bkp_no_cast",
                            "run_ep8_nvls_push", "run_ep8_bkp_nvls_push"):
                raise ValueError(f"Unmodeled EP8 extension method {name}")
            def launch(*operands):
                launches.append(name)
            return launch
    with ExitStack() as stack:
        stack.enter_context(patch.object(backend, "_jit_hopper_bf16_full_moe_ep8_module", return_value=Extension()))
        if kwargs["nvls_direct_push"]:
            from sglang.kernels.ops.communication import nvls_direct_ar
            stack.enter_context(patch.object(nvls_direct_ar, "get_nvls_direct_ar_state", return_value=state))
        out = backend.hopper_bf16_full_moe_ep8(*args, **kwargs)
    if len(launches) != 1:
        raise ValueError("Expected one EP8 extension call")
    return out, launches[0]
