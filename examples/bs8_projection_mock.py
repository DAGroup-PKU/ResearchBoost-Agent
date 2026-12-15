"""Replay two observed BS8 projection variants using the production CPU cost lookup."""
from pathlib import Path
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pkg"))
from decode_costs import kernel_lookup
from sglang_linear_dispatch import linear_dispatch, operand_layout


def event(x, weight, module_name, method_name, branch):
    n, k = weight.shape
    return ("projection", "gdn_qkvz",
            (x.numel() // k, k, n, module_name, method_name,
             operand_layout(weight, x, None), branch))


def trace_submission_projection(module, x):
    """Live path. Caller supplies the historical SGLang module with meta weights."""
    method = module.quant_method
    out, branch = linear_dispatch(lambda: method.apply(module, x, None),
                                  x, module.weight, emulate=True)
    return out, event(x, module.weight, type(module).__name__, type(method).__name__, branch)


if __name__ == "__main__":
    # Local replay skips SGLang initialization and supplies previously observed branch names.
    x = torch.empty((8, 4096), device="meta", dtype=torch.bfloat16)
    weight = torch.empty((2560, 4096), device="meta", dtype=torch.bfloat16)
    lookup = kernel_lookup()
    for branch in ("run_auto_prefetch_v3", "aten_linear", "example_unmeasured"):
        recorded = event(x, weight, "MergedColumnParallelLinear", "UnquantizedLinearMethod", branch)
        _, us = lookup(*recorded)
        print(f"{branch}: {us:.3f} us" if us is not None else f"{branch}: uncalibrated")
