"""Time the submitted extensions at the exact operand layouts recorded by the CPU forward."""
import argparse
import json
from pathlib import Path
from statistics import median

import torch


def measure(op, signature):
    variant, layout, *extra = signature
    def dtype(name):
        return getattr(torch, name.removeprefix("torch."))

    if op == "embed_norm":
        from sglang.kernels.ops.communication.nvls_direct_ar import hopper_embed_gemma_rmsnorm

        ids, weight, gamma = [torch.empty_strided(shape, stride, dtype=dtype(kind), device="cuda")
                              for shape, stride, kind in layout]
        if variant != int(ids.dtype == torch.int32) or weight.dtype != torch.bfloat16 or len(extra) != 1:
            raise ValueError("Inconsistent embedding calibration signature")
        eps, = extra
        ids.copy_(torch.linspace(0, len(weight)-1, len(ids), device="cuda", dtype=torch.int64))
        rows = torch.arange(len(ids), device="cuda")[:, None] + 1
        cols = torch.arange(weight.shape[1], device="cuda")[None, :] % 5 - 2
        values = (rows * cols).to(weight.dtype)
        weight.index_copy_(0, ids.long(), values)
        gamma.copy_(torch.linspace(.5, 1.5, gamma.numel(), device="cuda"))
        def invoke():
            return hopper_embed_gemma_rmsnorm(ids, weight, gamma, eps)
        embedded, normalized = invoke()
        torch.testing.assert_close(embedded, values, atol=0, rtol=0)
        expected = values.float() * (values.float().square().mean(-1, keepdim=True) + eps).rsqrt() * gamma.float()
        torch.testing.assert_close(normalized.float(), expected, atol=.009, rtol=.005)
        return timed(op, signature, lambda: invoke()[1])
    if op == "lm_head_mm":
        m, k, n = layout
        x = torch.zeros((m, k), dtype=dtype(variant), device="cuda")
        w = torch.zeros((n, k), dtype=x.dtype, device="cuda")
        return timed(op, signature, lambda: torch.mm(x, w.T))
    if op == "logits_copy" and variant == "aten._to_copy.default":
        rows, cols, row_stride, col_stride, original, target = layout
        x = torch.empty_strided((rows, cols), (row_stride, col_stride), dtype=dtype(original), device="cuda").zero_()
        return timed(op, signature, lambda: x.to(dtype(target)))
    if op == "sampling" and variant == "dense_greedy":
        rows, vocab, k, _ = layout
        if k != 1:
            raise ValueError("Expected greedy decode")
        x = torch.zeros((rows, vocab), device="cuda", dtype=torch.float32)
        return timed(op, signature, lambda: x.argmax(-1))

    operands = [torch.empty_strided(shape, stride, dtype=getattr(torch, dtype.removeprefix("torch.")),
                                    device="cuda").zero_() for shape, stride, dtype in layout]
    if op == "hopper_gdn":
        from sglang.kernels.ops.attention.hopper_gdn_decode_fused import _jit_hopper_gdn_decode_fused_module
        slots, epsilon = extra
        operands[5].copy_(torch.tensor(slots, dtype=operands[5].dtype, device="cuda"))
        output = operands[-1]
        inputs = [*operands, epsilon]
        extension = _jit_hopper_gdn_decode_fused_module()
    elif op == "hopper_lm_head":
        from sglang.kernels.ops.gemm.hopper_bf16_smallm_gemm import _jit_hopper_bf16_smallm_gemm_module
        output = operands[2]
        inputs = operands
        extension = _jit_hopper_bf16_smallm_gemm_module()
    else:
        raise ValueError(f"Unsupported observed kernel {op}")
    launch = getattr(extension, variant)
    output.fill_(float("nan"))
    def invoke():
        launch(*inputs)
        return output
    return timed(op, signature, invoke)


def timed(op, signature, invoke):
    for _ in range(3):
        output = invoke()
    torch.cuda.synchronize()
    if not torch.isfinite(output).all().item():
        raise RuntimeError("Native kernel did not write finite output for the synthetic workload")
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        for _ in range(16):
            invoke()
    timings = []
    for _ in range(9):
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        graph.replay()
        end.record()
        end.synchronize()
        timings.append(start.elapsed_time(end)*1000/16)
    return dict(op=op, signature=signature, median_us=median(timings), windows_us=timings)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("traces", type=Path, nargs="+")
    parser.add_argument("--only-op")
    args = parser.parse_args()
    signatures = {json.dumps(row) for path in args.traces
                  for row in json.loads(path.read_text())["fused_signatures"]
                  if args.only_op is None or row[0] == args.only_op}
    if not signatures:
        raise ValueError("No observed fused launches")
    rows = [measure(*json.loads(key)) for key in sorted(signatures)]
    args.out.write_text(json.dumps(dict(device=torch.cuda.get_device_name(), entries=rows)))
