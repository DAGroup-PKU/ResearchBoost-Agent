"""1-GPU H200 micro-calibration for fused GDN in_proj GEMMs and DP LM-head scatter copy.

Measures inside the pinned BS128 SGLang container image using the exact 96 MiB
rotating-weight CUDA-graph methodology of decode_gemm.py / decode_projection_sm90.json:
  1. Fused GDN input projections (in_proj_qkvz + in_proj_ba -> single BF16 GEMM):
     - (64, 4096, 2576)  [dp=2, attn_tp=8]
     - (128, 4096, 2576) [dp=1, attn_cp=2, attn_tp=8]
     - (128, 4096, 1288) [dp=1, attn_cp=1, attn_tp=16]
  2. Head-to-head A/B diagnostics against separate in_proj_qkvz + in_proj_ba
     (sequential and dual-stream alt_stream, plus bf16_gemm_dispatch check).
  3. DP logits scatter copy (64, 248320) bf16 -> bf16 (dp=2, enable_dp_lm_head=False).
"""
import argparse
import json
import math
from pathlib import Path
from statistics import median
import sys

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "gpu_unit") not in sys.path:
    sys.path.insert(0, str(ROOT / "gpu_unit"))

from decode_gemm import measure as measure_gemm


@torch.inference_mode()
def measure_bf16_dispatch(m, k, n, launches=12, weight_window_bytes=96 << 20):
    """Measure SGLang's exact bf16_gemm_dispatch under CUDA graph with rotating weights."""
    from sglang.srt.layers.quantization.unquant import bf16_gemm_dispatch

    x = torch.randn(m, k, device="cuda", dtype=torch.bfloat16)
    copies = max(1, math.ceil(weight_window_bytes / (2 * n * k)))
    weights = torch.randn(copies, n, k, device="cuda", dtype=torch.bfloat16).unbind()
    launches = math.ceil(launches / copies) * copies

    # Numerical check against reference torch.mm
    ref = torch.mm(x, weights[0].T)
    got = bf16_gemm_dispatch(x, weights[0], None)
    torch.testing.assert_close(got, ref, atol=1e-2, rtol=1e-2)

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(5):
            bf16_gemm_dispatch(x, weights[0], None)
        stream.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            for i in range(launches):
                bf16_gemm_dispatch(x, weights[i % copies], None)
        graph.replay()
        times = []
        for _ in range(11):
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record(stream)
            graph.replay()
            end.record(stream)
            end.synchronize()
            times.append(start.elapsed_time(end) * 1000.0 / launches)
    return dict(
        m=m, k=k, n=n, median_us=median(times), samples_us=times,
        distinct_weights=copies, launches=launches,
    )


@torch.inference_mode()
def measure_ab_gdn_in_proj(m, k, n_qkvz, n_ba, weight_window_bytes=96 << 20):
    """Direct A/B: fused single GEMM vs separate sequential vs separate dual-stream."""
    from sglang.srt.layers.quantization.unquant import bf16_gemm_dispatch

    n_fused = n_qkvz + n_ba
    x = torch.randn(m, k, device="cuda", dtype=torch.bfloat16)
    copies = max(1, math.ceil(weight_window_bytes / (2 * n_fused * k)))
    w_fused = [torch.randn(n_fused, k, device="cuda", dtype=torch.bfloat16) for _ in range(copies)]
    w_qkvz = [w[:n_qkvz].contiguous() for w in w_fused]
    w_ba = [w[n_qkvz:].contiguous() for w in w_fused]
    launches = math.ceil(12 / copies) * copies

    # Numerical check: fused split == separate projections
    fused_out = bf16_gemm_dispatch(x, w_fused[0], None)
    qkvz_ref = bf16_gemm_dispatch(x, w_qkvz[0], None)
    ba_ref = bf16_gemm_dispatch(x, w_ba[0], None)
    torch.testing.assert_close(fused_out[:, :n_qkvz], qkvz_ref, atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(fused_out[:, n_qkvz:], ba_ref, atol=2e-2, rtol=2e-2)

    def time_graph(fn):
        main_s = torch.cuda.Stream()
        alt_s = torch.cuda.Stream()
        main_s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(main_s):
            for _ in range(5):
                fn(0, main_s, alt_s)
            main_s.synchronize()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=main_s):
                for i in range(launches):
                    fn(i % copies, main_s, alt_s)
            graph.replay()
            times = []
            for _ in range(11):
                start = torch.cuda.Event(enable_timing=True)
                end = torch.cuda.Event(enable_timing=True)
                start.record(main_s)
                graph.replay()
                end.record(main_s)
                end.synchronize()
                times.append(start.elapsed_time(end) * 1000.0 / launches)
        return dict(median_us=median(times), samples_us=times, distinct_weights=copies, launches=launches)

    def run_fused(idx, main_s, alt_s):
        out = bf16_gemm_dispatch(x, w_fused[idx], None)
        return out[:, :n_qkvz], out[:, n_qkvz:]

    def run_sep_serial(idx, main_s, alt_s):
        a = bf16_gemm_dispatch(x, w_qkvz[idx], None)
        b = bf16_gemm_dispatch(x, w_ba[idx], None)
        return a, b

    def run_sep_dual_stream(idx, main_s, alt_s):
        alt_s.wait_stream(main_s)
        a = bf16_gemm_dispatch(x, w_qkvz[idx], None)
        with torch.cuda.stream(alt_s):
            b = bf16_gemm_dispatch(x, w_ba[idx], None)
        main_s.wait_stream(alt_s)
        return a, b

    return dict(
        m=m, k=k, n_qkvz=n_qkvz, n_ba=n_ba, n_fused=n_fused,
        fused_bf16_dispatch=time_graph(run_fused),
        separate_serial=time_graph(run_sep_serial),
        separate_dual_stream=time_graph(run_sep_dual_stream),
    )


@torch.inference_mode()
def measure_dp_scatter_copy(global_rows=128, local_rows=64, vocab=248320):
    """Measure dp_scatter slice copy (64, 248320) bf16 -> bf16 matching decode_sampling_sm90."""
    evict = torch.empty(96 << 20, device="cuda", dtype=torch.uint8)
    src = torch.randn((global_rows, vocab), device="cuda", dtype=torch.bfloat16)
    dst = torch.empty((local_rows, vocab), device="cuda", dtype=torch.bfloat16)
    src_slice = src[local_rows : 2 * local_rows]

    # Warmup
    for _ in range(5):
        dst.copy_(src_slice)
    torch.cuda.synchronize()

    times = []
    for _ in range(21):
        evict.fill_(1)
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        dst.copy_(src_slice)
        end.record()
        end.synchronize()
        times.append(start.elapsed_time(end) * 1000.0)

    return dict(
        op="aten.copy_.default",
        key=[local_rows, vocab, vocab, 1, "torch.bfloat16", "torch.bfloat16"],
        median_us=median(times),
        samples_us=times,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()

    torch.cuda.set_device(0)
    torch.manual_seed(35)
    torch.set_num_threads(2)

    weight_window_bytes = 96 << 20
    fused_shapes = [
        (64, 4096, 2576),   # dp=2, attn_tp=8: 2560 + 16
        (128, 4096, 2576),  # dp=1, attn_cp=2, attn_tp=8: 2560 + 16
        (128, 4096, 1288),  # dp=1, attn_cp=1, attn_tp=16: 1280 + 8
    ]
    entries = [
        measure_bf16_dispatch(m, k, n, launches=12, weight_window_bytes=weight_window_bytes)
        for m, k, n in fused_shapes
    ]
    torch_mm_check = [
        measure_gemm(m, k, n, launches=12, weight_window_bytes=weight_window_bytes)
        for m, k, n in fused_shapes
    ]
    ab_checks = [
        measure_ab_gdn_in_proj(64, 4096, 2560, 16, weight_window_bytes=weight_window_bytes),
        measure_ab_gdn_in_proj(128, 4096, 2560, 16, weight_window_bytes=weight_window_bytes),
        measure_ab_gdn_in_proj(128, 4096, 1280, 8, weight_window_bytes=weight_window_bytes),
    ]
    logits_copies = [
        measure_dp_scatter_copy(global_rows=128, local_rows=64, vocab=248320),
    ]

    props = torch.cuda.get_device_properties(0)
    report = dict(
        device=props.name,
        capability=[props.major, props.minor],
        sm_count=props.multi_processor_count,
        memory_bytes=props.total_memory,
        torch=str(torch.__version__),
        cuda=torch.version.cuda,
        weight_window_mib=96,
        entries=entries,
        torch_mm_reference=torch_mm_check,
        ab_gdn_in_proj=ab_checks,
        logits_copies=logits_copies,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.output.with_suffix(".tmp")
    tmp.write_text(json.dumps(report, indent=2) + "\n")
    tmp.replace(args.output)
    print("GDN_FUSED_PROJ_CALIBRATION_DONE", args.output, flush=True)
    for row in entries:
        print(f"  fused_bf16_dispatch ({row['m']}, {row['k']}, {row['n']}): {row['median_us']:.3f} us", flush=True)
    for ab in ab_checks:
        print(
            f"  AB ({ab['m']}, {ab['k']}, {ab['n_qkvz']}+{ab['n_ba']}): "
            f"fused={ab['fused_bf16_dispatch']['median_us']:.3f} us, "
            f"sep_dual={ab['separate_dual_stream']['median_us']:.3f} us, "
            f"sep_serial={ab['separate_serial']['median_us']:.3f} us",
            flush=True,
        )
    for cp in logits_copies:
        print(f"  logits_copy {cp['op']} {cp['key']}: {cp['median_us']:.3f} us", flush=True)


if __name__ == "__main__":
    main()
