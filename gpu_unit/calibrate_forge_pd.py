#!/usr/bin/env python3
"""1-node 8-GPU H200 SM90 micro-calibration suite for Forge-v2 `pd_switch`.

Targets Qwen3.5-35B-A3B (TP1 per GPU) with native embedded MTP (`NEXTN`) layer
for low-latency speculative `F` mode.

Produces four SM90 calibration JSON files consumed by `eval/forge_pd_cpu_worker.py`:
  1. pd_role_switch_sm90.json   - CUDA graph capture time by batch size + KV pool reset
  2. pd_spec_verify_sm90.json   - Qwen3.5 native MTP draft + verify latency for conc in {1,2,4,8}, spec_k in {1,2,3,4}
  3. pd_kv_migrate_sm90.json    - 1..4 concurrent NVLink P2P KV transfers + decode SM contention
  4. pd_kv_pcie_offload_sm90.json - HiCache PCIe D2H/H2D pinned offload/reload + contention

Usage on a 1-node 8x H200 machine:
    torchrun --nproc_per_node=8 gpu_unit/calibrate_forge_pd.py \\
        --output-dir gpu_unit/data --reps 11

Single-GPU subset (skips multi-GPU NVLink P2P calibration):
    python3 gpu_unit/calibrate_forge_pd.py --output-dir gpu_unit/data --single-gpu
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from statistics import median
import time

import torch
import torch.distributed as dist
import torch.nn.functional as F


# Qwen3.5-35B-A3B TP1 structural dimensions
N_LAYERS = 40
MTP_LAYERS = 1
HIDDEN = 2048
FFN_ACTIVE = 4096      # effective active routed + shared FFN width per token
N_HEADS = 16
N_KV_HEADS = 4
HEAD_DIM = 128
KV_BYTES_PER_TOK = 256 * 1024
L2_FLUSH_BYTES = 96 << 20


def _device_meta() -> dict:
    props = torch.cuda.get_device_properties(torch.cuda.current_device())
    return {
        "torch": torch.__version__,
        "device": props.name,
        "capability": [int(props.major), int(props.minor)],
        "total_memory_bytes": int(props.total_memory),
        "model": "Qwen3.5-35B-A3B",
        "tp_size": 1,
    }


def _make_layer_weights(device: torch.device, dtype: torch.dtype = torch.bfloat16) -> dict[str, torch.Tensor]:
    return {
        "w_q": torch.randn((HIDDEN, N_HEADS * HEAD_DIM), dtype=dtype, device=device) * 0.02,
        "w_o": torch.randn((N_HEADS * HEAD_DIM, HIDDEN), dtype=dtype, device=device) * 0.02,
        "w_gate": torch.randn((HIDDEN, FFN_ACTIVE), dtype=dtype, device=device) * 0.02,
        "w_up": torch.randn((HIDDEN, FFN_ACTIVE), dtype=dtype, device=device) * 0.02,
        "w_down": torch.randn((FFN_ACTIVE, HIDDEN), dtype=dtype, device=device) * 0.02,
        "w_mtp_proj": torch.randn((HIDDEN, HIDDEN), dtype=dtype, device=device) * 0.02,
    }


def _decode_layer(
    x: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    w: dict[str, torch.Tensor],
    is_causal: bool,
) -> torch.Tensor:
    bsz, sq, _ = x.shape
    q = torch.matmul(x, w["w_q"]).view(bsz, sq, N_HEADS, HEAD_DIM).transpose(1, 2).contiguous()
    attn = F.scaled_dot_product_attention(
        q, k_cache, v_cache, is_causal=is_causal, enable_gqa=(N_HEADS != N_KV_HEADS)
    )
    y = x + torch.matmul(attn.transpose(1, 2).contiguous().view(bsz, sq, N_HEADS * HEAD_DIM), w["w_o"])
    mlp = torch.matmul(F.silu(torch.matmul(y, w["w_gate"])) * torch.matmul(y, w["w_up"]), w["w_down"])
    return y + mlp


def _time_cuda_fn(fn, *, warmup: int = 5, reps: int = 11, flush: torch.Tensor | None = None) -> tuple[float, list[float]]:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    samples = []
    for _ in range(reps):
        if flush is not None:
            flush.fill_(1)
        ev0 = torch.cuda.Event(enable_timing=True)
        ev1 = torch.cuda.Event(enable_timing=True)
        ev0.record()
        fn()
        ev1.record()
        ev1.synchronize()
        samples.append(float(ev0.elapsed_time(ev1) * 1000.0))
    return float(median(samples)), samples


@torch.inference_mode()
def calibrate_role_switch(device: torch.device, reps: int = 7) -> dict:
    """Measure CUDA graph capture time per batch bucket + 2 GiB KV pool reset."""
    dtype = torch.bfloat16
    w = _make_layer_weights(device, dtype)
    kv_len = 2048

    # 1. KV pool reset (2 GiB zeroing / block-table reorganization)
    kv_pool = torch.empty((2 << 30) // 2, dtype=dtype, device=device)
    flush = torch.empty(L2_FLUSH_BYTES, dtype=torch.uint8, device=device)
    reset_us, reset_samples = _time_cuda_fn(lambda: kv_pool.zero_(), warmup=3, reps=reps, flush=flush)
    del kv_pool
    torch.cuda.empty_cache()

    # 2. CUDA graph capture by batch size (D mode: 40 layers, sq=1)
    capture_by_batch: dict[str, float] = {}
    for bsz in (1, 2, 4, 8, 16, 32):
        x = torch.randn((bsz, 1, HIDDEN), dtype=dtype, device=device)
        k = torch.randn((bsz, N_KV_HEADS, kv_len, HEAD_DIM), dtype=dtype, device=device)
        v = torch.randn((bsz, N_KV_HEADS, kv_len, HEAD_DIM), dtype=dtype, device=device)

        def _step():
            h = x
            for _ in range(N_LAYERS):
                h = _decode_layer(h, k, v, w, is_causal=False)
            return h

        # Side-stream warmup required by PyTorch CUDA graphs
        s_cap = torch.cuda.Stream(device=device)
        s_cap.wait_stream(torch.cuda.current_stream(device))
        with torch.cuda.stream(s_cap):
            _step()
        torch.cuda.current_stream(device).wait_stream(s_cap)
        torch.cuda.synchronize()

        cap_samples = []
        for _ in range(max(3, reps // 2)):
            g = torch.cuda.CUDAGraph()
            t0 = time.perf_counter()
            with torch.cuda.graph(g, stream=s_cap):
                _step()
            torch.cuda.synchronize()
            cap_samples.append((time.perf_counter() - t0) * 1e6)
            del g
        capture_by_batch[str(bsz)] = float(median(cap_samples))
        del x, k, v
        torch.cuda.empty_cache()

    # 3. MTP F-mode CUDA graph capture (conc in {1, 2, 4, 8}, spec_k=3)
    mtp_capture: dict[str, float] = {}
    for bsz in (1, 2, 4, 8):
        x_dr = torch.randn((bsz, 1, HIDDEN), dtype=dtype, device=device)
        x_ver = torch.randn((bsz, 4, HIDDEN), dtype=dtype, device=device)
        k = torch.randn((bsz, N_KV_HEADS, kv_len, HEAD_DIM), dtype=dtype, device=device)
        v = torch.randn((bsz, N_KV_HEADS, kv_len, HEAD_DIM), dtype=dtype, device=device)

        def _mtp_step():
            yd = x_dr
            for _ in range(3 * MTP_LAYERS):
                yd = torch.matmul(yd, w["w_mtp_proj"])
                yd = _decode_layer(yd, k, v, w, is_causal=False)
            yv = x_ver
            for _ in range(N_LAYERS):
                yv = _decode_layer(yv, k, v, w, is_causal=True)
            return yv

        s_cap = torch.cuda.Stream(device=device)
        s_cap.wait_stream(torch.cuda.current_stream(device))
        with torch.cuda.stream(s_cap):
            _mtp_step()
        torch.cuda.current_stream(device).wait_stream(s_cap)
        torch.cuda.synchronize()

        cap_samples = []
        for _ in range(max(3, reps // 2)):
            g = torch.cuda.CUDAGraph()
            t0 = time.perf_counter()
            with torch.cuda.graph(g, stream=s_cap):
                _mtp_step()
            torch.cuda.synchronize()
            cap_samples.append((time.perf_counter() - t0) * 1e6)
            del g
        mtp_capture[str(bsz)] = float(median(cap_samples))
        del x_dr, x_ver, k, v
        torch.cuda.empty_cache()

    capture_by_batch["default"] = float(median(list(capture_by_batch.values())))
    del flush, w
    torch.cuda.empty_cache()
    return {
        **_device_meta(),
        "kv_pool_reset_us": reset_us,
        "kv_pool_reset_samples_us": reset_samples,
        "capture_by_batch_us": capture_by_batch,
        "mtp_capture_by_batch_us": mtp_capture,
    }


@torch.inference_mode()
def calibrate_spec_verify(device: torch.device, reps: int = 11) -> dict:
    """Measure Qwen3.5 native MTP (NEXTN) draft + verify compute latency."""
    dtype = torch.bfloat16
    w = _make_layer_weights(device, dtype)
    flush = torch.empty(L2_FLUSH_BYTES, dtype=torch.uint8, device=device)
    kv_len = 1024  # small fixed KV so compute portion is isolated; KV bandwidth added analytically
    entries = []

    for conc in (1, 2, 4, 8):
        k = torch.randn((conc, N_KV_HEADS, kv_len, HEAD_DIM), dtype=dtype, device=device)
        v = torch.randn((conc, N_KV_HEADS, kv_len, HEAD_DIM), dtype=dtype, device=device)
        x_dr = torch.randn((conc, 1, HIDDEN), dtype=dtype, device=device)

        for spec_k in (1, 2, 3, 4, 5, 6, 7, 8):
            x_ver = torch.randn((conc, spec_k + 1, HIDDEN), dtype=dtype, device=device)

            def _draft():
                yd = x_dr
                for _ in range(spec_k * MTP_LAYERS):
                    yd = torch.matmul(yd, w["w_mtp_proj"])
                    yd = _decode_layer(yd, k, v, w, is_causal=False)
                return yd

            def _verify():
                yv = x_ver
                for _ in range(N_LAYERS):
                    yv = _decode_layer(yv, k, v, w, is_causal=True)
                return yv

            # Capture graphs to match graphed F-mode steady state
            s_cap = torch.cuda.Stream(device=device)
            s_cap.wait_stream(torch.cuda.current_stream(device))
            with torch.cuda.stream(s_cap):
                _draft()
                _verify()
            torch.cuda.current_stream(device).wait_stream(s_cap)
            torch.cuda.synchronize()

            g_dr = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g_dr, stream=s_cap):
                _draft()
            g_ver = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g_ver, stream=s_cap):
                _verify()
            torch.cuda.synchronize()

            dr_us, _ = _time_cuda_fn(g_dr.replay, warmup=5, reps=reps, flush=flush)
            ver_us, ver_samples = _time_cuda_fn(g_ver.replay, warmup=5, reps=reps, flush=flush)
            entries.append({
                "conc": conc,
                "spec_k": spec_k,
                "kv_len_anchor": kv_len,
                "draft_us": dr_us,
                "verify_us": ver_us,
                "cycle_compute_us": dr_us + ver_us,
                "verify_samples_us": ver_samples,
            })
            del g_dr, g_ver, x_ver
        del k, v, x_dr
        torch.cuda.empty_cache()

    del flush, w
    torch.cuda.empty_cache()
    return {**_device_meta(), "entries": entries}


@torch.inference_mode()
def calibrate_kv_migrate(rank: int, world_size: int, device: torch.device, reps: int = 11) -> dict | None:
    """Measure 1..4 concurrent intra-node NVLink P2P KV transfers + decode SM contention."""
    if world_size < 2:
        return None
    dtype = torch.bfloat16
    comm_stream = torch.cuda.Stream(device=device)
    w = _make_layer_weights(device, dtype)

    # Measure isolated decode baseline on rank 0
    x_d = torch.randn((8, 1, HIDDEN), dtype=dtype, device=device)
    k_d = torch.randn((8, N_KV_HEADS, 2048, HEAD_DIM), dtype=dtype, device=device)
    v_d = torch.randn((8, N_KV_HEADS, 2048, HEAD_DIM), dtype=dtype, device=device)

    def _dec_step():
        h = x_d
        for _ in range(N_LAYERS):
            h = _decode_layer(h, k_d, v_d, w, is_causal=False)
        return h

    base_dec_us, _ = _time_cuda_fn(_dec_step, warmup=5, reps=reps)

    sizes_mib = (64, 256, 512)
    flow_results = []
    bw_samples = []
    lat_points = []
    slowdowns = []

    max_pairs = min(4, world_size // 2)
    for n_pairs in range(1, max_pairs + 1):
        for mib in sizes_mib:
            nbytes = mib << 20
            elems = nbytes // 2
            buf = torch.empty(elems, dtype=dtype, device=device)
            active = rank < 2 * n_pairs
            is_sender = active and (rank < n_pairs)
            peer = (rank + n_pairs) if is_sender else (rank - n_pairs)

            def _do_p2p():
                if active:
                    op = dist.P2POp(dist.isend if is_sender else dist.irecv, buf, peer)
                    for req in dist.batch_isend_irecv([op]):
                        req.wait()

            # Warmup + measure pure NVLink transfer
            dist.barrier()
            for _ in range(3):
                _do_p2p()
            torch.cuda.synchronize()
            dist.barrier()

            samples = []
            for _ in range(reps):
                ev0 = torch.cuda.Event(enable_timing=True)
                ev1 = torch.cuda.Event(enable_timing=True)
                dist.barrier()
                ev0.record()
                _do_p2p()
                ev1.record()
                ev1.synchronize()
                samples.append(float(ev0.elapsed_time(ev1) * 1000.0))

            med_us = float(median(samples))
            eff_gb_s = (nbytes / 1e9) / max(1e-9, med_us / 1e6)

            # Measure decode SM contention when rank 0 runs decode overlapped with NVLink P2P
            dist.barrier()
            ov_samples = []
            for _ in range(max(5, reps // 2)):
                ev0 = torch.cuda.Event(enable_timing=True)
                ev1 = torch.cuda.Event(enable_timing=True)
                dist.barrier()
                with torch.cuda.stream(comm_stream):
                    _do_p2p()
                ev0.record()
                _dec_step()
                ev1.record()
                torch.cuda.synchronize()
                ov_samples.append(float(ev0.elapsed_time(ev1) * 1000.0))
            ov_dec_us = float(median(ov_samples))
            ratio = max(1.0, ov_dec_us / max(1.0, base_dec_us))

            if rank == 0:
                flow_results.append({
                    "concurrent_pairs": n_pairs,
                    "size_mib": mib,
                    "median_us": med_us,
                    "eff_gb_s": eff_gb_s,
                    "overlap_decode_us": ov_dec_us,
                    "base_decode_us": base_dec_us,
                    "decode_slowdown_ratio": ratio,
                })
                if n_pairs == 1:
                    lat_points.append((float(nbytes), med_us))
                    if mib >= 256:
                        bw_samples.append(eff_gb_s)
                slowdowns.append((ratio - 1.0) / float(n_pairs))
            del buf
            torch.cuda.empty_cache()

    del x_d, k_d, v_d, w
    torch.cuda.empty_cache()

    if rank != 0:
        return None

    nvlink_bw = float(median(bw_samples)) if bw_samples else 143.0
    # Fit latency intercept from smallest vs largest 1-pair transfer
    if len(lat_points) >= 2:
        (b0, t0), (b1, t1) = lat_points[0], lat_points[-1]
        slope = (t1 - t0) / max(1.0, b1 - b0)
        nvlink_lat = max(5.0, float(t0 - slope * b0))
    else:
        nvlink_lat = 12.0
    sm_slow = max(0.01, min(0.30, float(median(slowdowns)) if slowdowns else 0.08))

    return {
        **_device_meta(),
        "world_size": world_size,
        "nvlink_lat_us": nvlink_lat,
        "nvlink_bw_gb_s": nvlink_bw,
        "roce_lat_us": 30.7,
        "roce_bw_gb_s": 25.0,
        "decode_sm_slowdown_per_flow": sm_slow,
        "concurrent_flows": flow_results,
    }


@torch.inference_mode()
def calibrate_pcie_offload(rank: int, world_size: int, device: torch.device, reps: int = 11) -> dict | None:
    """Measure HiCache PCIe D2H/H2D pinned offload/reload bandwidth & multi-GPU host contention."""
    dtype = torch.bfloat16
    io_stream = torch.cuda.Stream(device=device)
    sizes_mib = (128, 512, 1024)
    entries = []
    h2d_1gpu = []
    d2h_1gpu = []
    h2d_all = []

    for active_gpus in sorted(set([1, min(4, world_size), world_size])):
        for mib in sizes_mib:
            nbytes = mib << 20
            elems = nbytes // 2
            dev_buf = torch.empty(elems, dtype=dtype, device=device)
            host_buf = torch.empty(elems, dtype=dtype, pin_memory=True)
            participate = rank < active_gpus

            def _bench_dir(direction: str) -> float:
                if world_size > 1:
                    dist.barrier()
                for _ in range(2):
                    if participate:
                        with torch.cuda.stream(io_stream):
                            if direction == "d2h":
                                host_buf.copy_(dev_buf, non_blocking=True)
                            else:
                                dev_buf.copy_(host_buf, non_blocking=True)
                torch.cuda.synchronize()
                samples = []
                for _ in range(reps):
                    if world_size > 1:
                        dist.barrier()
                    ev0 = torch.cuda.Event(enable_timing=True)
                    ev1 = torch.cuda.Event(enable_timing=True)
                    with torch.cuda.stream(io_stream):
                        ev0.record(io_stream)
                        if participate:
                            if direction == "d2h":
                                host_buf.copy_(dev_buf, non_blocking=True)
                            else:
                                dev_buf.copy_(host_buf, non_blocking=True)
                        ev1.record(io_stream)
                    ev1.synchronize()
                    samples.append(float(ev0.elapsed_time(ev1) * 1000.0))
                return float(median(samples))

            d2h_us = _bench_dir("d2h")
            h2d_us = _bench_dir("h2d")
            d2h_gbs = (nbytes / 1e9) / max(1e-9, d2h_us / 1e6)
            h2d_gbs = (nbytes / 1e9) / max(1e-9, h2d_us / 1e6)

            if rank == 0:
                entries.append({
                    "active_gpus": active_gpus,
                    "size_mib": mib,
                    "d2h_us": d2h_us,
                    "h2d_us": h2d_us,
                    "d2h_gb_s": d2h_gbs,
                    "h2d_gb_s": h2d_gbs,
                })
                if active_gpus == 1 and mib >= 512:
                    h2d_1gpu.append(h2d_gbs)
                    d2h_1gpu.append(d2h_gbs)
                if active_gpus == world_size and mib >= 512:
                    h2d_all.append(h2d_gbs * float(active_gpus))

            del dev_buf, host_buf
            torch.cuda.empty_cache()

    if rank != 0:
        return None

    return {
        **_device_meta(),
        "world_size": world_size,
        "pcie_lat_us": 13.4,
        "h2d_gb_s": float(median(h2d_1gpu)) if h2d_1gpu else 54.3,
        "d2h_gb_s": float(median(d2h_1gpu)) if d2h_1gpu else 40.0,
        "host_socket_gb_s": float(median(h2d_all)) if h2d_all else 64.0,
        "entries": entries,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path(__file__).resolve().parent / "data")
    parser.add_argument("--reps", type=int, default=11)
    parser.add_argument("--single-gpu", action="store_true", help="Run single-GPU calibrations without torch.distributed")
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("calibrate_forge_pd.py requires NVIDIA CUDA GPUs (1-node 8x H200)")

    use_dist = (not args.single_gpu) and ("WORLD_SIZE" in os.environ) and int(os.environ["WORLD_SIZE"]) > 1
    if use_dist:
        dist.init_process_group("nccl")
        rank = dist.get_rank()
        world_size = dist.get_world_size()
        local_rank = int(os.environ.get("LOCAL_RANK", rank % torch.cuda.device_count()))
    else:
        rank = 0
        world_size = 1
        local_rank = 0

    torch.cuda.set_device(local_rank)
    device = torch.device(f"cuda:{local_rank}")
    args.output_dir.mkdir(parents=True, exist_ok=True)

    # Single-rank measurements (rank 0)
    if rank == 0:
        print(f"[calibrate_forge_pd] Calibrating role_switch on {torch.cuda.get_device_name(device)}...")
        role_sw = calibrate_role_switch(device, reps=args.reps)
        (args.output_dir / "pd_role_switch_sm90.json").write_text(json.dumps(role_sw, indent=2), encoding="utf-8")

        print("[calibrate_forge_pd] Calibrating Qwen3.5 native MTP spec_verify...")
        spec_ver = calibrate_spec_verify(device, reps=args.reps)
        (args.output_dir / "pd_spec_verify_sm90.json").write_text(json.dumps(spec_ver, indent=2), encoding="utf-8")

    if use_dist:
        dist.barrier()

    # Multi-GPU NVLink KV migration + SM contention
    if rank == 0:
        print(f"[calibrate_forge_pd] Calibrating NVLink KV migration (world_size={world_size})...")
    kv_mig = calibrate_kv_migrate(rank, world_size, device, reps=args.reps)
    if rank == 0 and kv_mig is not None:
        (args.output_dir / "pd_kv_migrate_sm90.json").write_text(json.dumps(kv_mig, indent=2), encoding="utf-8")

    # Multi-GPU PCIe HiCache offload/reload
    if rank == 0:
        print(f"[calibrate_forge_pd] Calibrating PCIe HiCache offload/reload (world_size={world_size})...")
    pcie_off = calibrate_pcie_offload(rank, world_size, device, reps=args.reps)
    if rank == 0 and pcie_off is not None:
        (args.output_dir / "pd_kv_pcie_offload_sm90.json").write_text(json.dumps(pcie_off, indent=2), encoding="utf-8")
        print(f"[calibrate_forge_pd] Wrote calibration tables to {args.output_dir.resolve()}")

    if use_dist:
        dist.barrier()
        dist.destroy_process_group()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
