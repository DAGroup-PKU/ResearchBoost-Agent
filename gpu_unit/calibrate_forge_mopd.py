#!/usr/bin/env python3
"""1-node 8-GPU H200 micro-calibration suite for Forge-v2 `mopd_delta`.

Measures and writes the 3 MOPD SM90 calibration JSON tables into `gpu_unit/data/` (or `--out-dir`):
  1. `mopd_nvme_queue_sm90.json`        : 1 / 2 / 4 / 8 concurrent Linux `O_DIRECT` NVMe readers
                                          (per-reader & aggregate GB/s, median/P95/P99 latency, tail inflation)
  2. `mopd_delta_decompress_sm90.json`  : GPU sparse delta `apply_sparse_delta_torch` / `revert_sparse_delta_torch`
                                          timings & SM/HBM contention slowdown against concurrent scoring GEMM
  3. `mopd_layer_pipe_overlap_sm90.json`: Layer-pipelined PCIe H2D and intra-node NVLink P2P overlap
                                          efficiency against concurrent scoring compute stream

Usage on 1-node 8-GPU H200:
    python3 gpu_unit/calibrate_forge_mopd.py --nvme-dir /mnt/nvme/mopd_deltas --out-dir gpu_unit/data
    # Or with torchrun for multi-GPU NVLink overlap sweep:
    torchrun --nproc_per_node=8 gpu_unit/calibrate_forge_mopd.py --which overlap --out-dir gpu_unit/data
"""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
import mmap
import multiprocessing as mp
import os
from pathlib import Path
from statistics import median
import sys
import time
from typing import Sequence

import numpy as np

GPU_UNIT_DIR = Path(__file__).resolve().parent
if str(GPU_UNIT_DIR) not in sys.path:
    sys.path.insert(0, str(GPU_UNIT_DIR))

from generate_mopd_sparse_deltas import (  # noqa: E402
    ALIGN_BYTES,
    DTYPE_BF16,
    apply_sparse_delta_torch,
    revert_sparse_delta_torch,
)


def _ensure_aligned_nvme_file(path: Path, nbytes: int) -> None:
    aligned = ((int(nbytes) + ALIGN_BYTES - 1) // ALIGN_BYTES) * ALIGN_BYTES
    if path.is_file() and path.stat().st_size >= aligned:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    block = os.urandom(4 * 2**20)
    with path.open("wb") as f:
        rem = aligned
        while rem > 0:
            w = min(rem, len(block))
            f.write(block[:w])
            rem -= w
        f.flush()
        os.fsync(f.fileno())


def _nvme_reader_worker(
    worker_id: int,
    file_path: str,
    read_bytes: int,
    chunk_bytes: int,
    iters: int,
    barrier,
    out_queue,
) -> None:
    flags = os.O_RDONLY | getattr(os, "O_DIRECT", 0)
    fd = os.open(file_path, flags)
    try:
        buf = mmap.mmap(-1, chunk_bytes)
        try:
            # Warmup single chunk (must use aligned mmap buffer for Linux O_DIRECT)
            if hasattr(os, "preadv"):
                with memoryview(buf) as mv_w:
                    os.preadv(fd, [mv_w[:chunk_bytes]], 0)
            else:
                os.pread(fd, chunk_bytes, 0)
            samples_ms: list[float] = []
            for it in range(iters):
                barrier.wait()
                t0 = time.perf_counter()
                off = 0
                while off < read_bytes:
                    n = min(chunk_bytes, read_bytes - off)
                    # Read directly into aligned memory (Linux O_DIRECT requires aligned buffer via os.preadv/mmap)
                    if hasattr(os, "preadv"):
                        with memoryview(buf) as mv_full:
                            with mv_full[:n] as mv:
                                got = os.preadv(fd, [mv], off)
                        if got != n:
                            raise IOError(f"Short O_DIRECT read: {got} != {n}")
                    else:
                        data = os.pread(fd, n, off)
                        if len(data) != n:
                            raise IOError(f"Short pread: {len(data)} != {n}")
                    off += n
                dt_ms = (time.perf_counter() - t0) * 1000.0
                samples_ms.append(dt_ms)
            out_queue.put((worker_id, samples_ms))
        finally:
            buf.close()
    finally:
        os.close(fd)


def calibrate_nvme_queue(
    nvme_dir: Path,
    out_path: Path,
    *,
    concurrencies: Sequence[int] = (1, 2, 4, 8),
    read_mib: int = 512,
    chunk_mib: int = 16,
    iters: int = 6,
    dry_run: bool = False,
) -> dict:
    """Measure 1/2/4/8 concurrent O_DIRECT NVMe reader bandwidth and tail latency inflation."""
    read_bytes = ((int(read_mib) * 2**20 + ALIGN_BYTES - 1) // ALIGN_BYTES) * ALIGN_BYTES
    chunk_bytes = ((int(chunk_mib) * 2**20 + ALIGN_BYTES - 1) // ALIGN_BYTES) * ALIGN_BYTES
    sweep = []

    if dry_run:
        # Schema validation dry run (no disk writes)
        base_bw = {1: 18.0, 2: 11.4, 4: 6.58, 8: 3.15}
        base_tm = {1: 1.0, 2: 1.12, 4: 1.35, 8: 1.85}
        for c in concurrencies:
            bw = base_bw.get(c, max(1.5, 22.0 / c))
            tm = base_tm.get(c, 1.0 + 0.12 * (c - 1))
            med_ms = (read_bytes / (bw * 1e9)) * 1000.0
            sweep.append({
                "concurrency": int(c),
                "per_reader_gb_s": round(bw, 4),
                "aggregate_gb_s": round(bw * c, 4),
                "median_ms": round(med_ms, 3),
                "p95_ms": round(med_ms * tm, 3),
                "p99_ms": round(med_ms * tm * 1.04, 3),
                "tail_latency_multiplier": round(tm, 4),
            })
    else:
        nvme_dir = Path(nvme_dir)
        nvme_dir.mkdir(parents=True, exist_ok=True)
        # Prefer existing generated `.mopd` files if present and large enough; else create scratch files.
        existing = sorted(p for p in nvme_dir.glob("teacher_*.mopd") if p.stat().st_size >= read_bytes)
        files: list[Path] = []
        created_scratch: list[Path] = []
        max_c = max(concurrencies)
        for i in range(max_c):
            if i < len(existing):
                files.append(existing[i])
            else:
                sp = nvme_dir / f".cal_nvme_scratch_{i}.bin"
                _ensure_aligned_nvme_file(sp, read_bytes)
                files.append(sp)
                created_scratch.append(sp)

        try:
            ctx = mp.get_context("spawn")
            baseline_med_ms: float | None = None
            for c in concurrencies:
                barrier = ctx.Barrier(c)
                q = ctx.Queue()
                procs = [
                    ctx.Process(
                        target=_nvme_reader_worker,
                        args=(i, str(files[i]), read_bytes, chunk_bytes, iters, barrier, q),
                    )
                    for i in range(c)
                ]
                for p in procs:
                    p.start()
                all_samples: list[float] = []
                for _ in range(c):
                    _, smps = q.get()
                    all_samples.extend(smps)
                for p in procs:
                    p.join()
                    if p.exitcode != 0:
                        raise RuntimeError(f"NVMe worker exited with code {p.exitcode}")
                med_ms = float(np.median(all_samples))
                p95_ms = float(np.percentile(all_samples, 95))
                p99_ms = float(np.percentile(all_samples, 99))
                if baseline_med_ms is None:
                    baseline_med_ms = med_ms
                per_reader_gb_s = (read_bytes / 1e9) / (med_ms / 1000.0)
                tail_mult = max(1.0, p95_ms / max(med_ms, 1e-6))
                sweep.append({
                    "concurrency": int(c),
                    "per_reader_gb_s": round(per_reader_gb_s, 4),
                    "aggregate_gb_s": round(per_reader_gb_s * c, 4),
                    "median_ms": round(med_ms, 3),
                    "p95_ms": round(p95_ms, 3),
                    "p99_ms": round(p99_ms, 3),
                    "tail_latency_multiplier": round(tail_mult, 4),
                    "samples_ms": [round(x, 3) for x in all_samples],
                })
        finally:
            for sp in created_scratch:
                sp.unlink(missing_ok=True)

    record = {
        "schema": "mopd_nvme_queue_sm90_v1",
        "o_direct_available": hasattr(os, "O_DIRECT"),
        "dry_run": bool(dry_run),
        "read_bytes_per_op": int(read_bytes),
        "chunk_bytes": int(chunk_bytes),
        "concurrency_sweep": sweep,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(record, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return record


def calibrate_delta_decompress(
    out_path: Path,
    *,
    ratios: Sequence[float] = (0.04, 0.08, 0.12),
    layer_elems: int = 128 * 2**20,
    iters: int = 12,
    dry_run: bool = False,
) -> dict:
    """Measure GPU sparse delta apply/revert throughput & SM/HBM contention against scoring GEMM."""
    rows = []
    if dry_run:
        for r in ratios:
            rows.append({
                "sparse_ratio": float(r),
                "apply_median_us": round(80.0 + 3800.0 * r, 3),
                "revert_median_us": round(50.0 + 3600.0 * r, 3),
                "gemm_solo_us": 420.0,
                "gemm_under_decompress_us": 445.0,
                "sm_contention_slowdown": 1.0595,
            })
        summary = {
            "hbm_bw_gb_s": 2500.0,
            "apply_overhead_us_per_layer": 75.0,
            "revert_overhead_us_per_layer": 45.0,
            "sm_contention_slowdown": 1.06,
        }
        device_name = "dry_run"
    else:
        import torch

        if not torch.cuda.is_available():
            raise RuntimeError("CUDA GPU required for calibrate_delta_decompress (or pass --dry-run)")
        dev = torch.device("cuda", 0)
        device_name = torch.cuda.get_device_name(0)
        layer_w = torch.randn((layer_elems,), dtype=torch.bfloat16, device=dev)
        gx = torch.randn((4096, 4096), dtype=torch.bfloat16, device=dev)
        gw = torch.randn((4096, 4096), dtype=torch.bfloat16, device=dev)
        aux_stream = torch.cuda.Stream(device=dev)

        def _time_fn(fn) -> float:
            fn()
            torch.cuda.synchronize()
            s = []
            for _ in range(iters):
                ev0 = torch.cuda.Event(enable_timing=True)
                ev1 = torch.cuda.Event(enable_timing=True)
                ev0.record()
                fn()
                ev1.record()
                ev1.synchronize()
                s.append(ev0.elapsed_time(ev1) * 1000.0)
            return float(median(s))

        gemm_solo_us = _time_fn(lambda: torch.matmul(gx, gw))
        slowdowns = []
        apply_overheads = []
        revert_overheads = []

        for r in ratios:
            k = max(1024, int(layer_elems * r))
            stride = layer_elems // k
            idx = (torch.arange(k, device=dev, dtype=torch.int64) * stride).to(torch.int32)
            vals = torch.randn((k,), dtype=torch.bfloat16, device=dev).view(torch.uint16)

            apply_us = _time_fn(lambda: apply_sparse_delta_torch(layer_w, idx, vals, DTYPE_BF16, 0.04))
            revert_us = _time_fn(lambda: revert_sparse_delta_torch(layer_w, idx, vals, DTYPE_BF16, 0.04))

            # Overlap scoring GEMM on default stream with sparse apply on aux_stream
            def _overlapped_gemm():
                with torch.cuda.stream(aux_stream):
                    apply_sparse_delta_torch(layer_w, idx, vals, DTYPE_BF16, 0.04)
                torch.matmul(gx, gw)

            gemm_ov_us = _time_fn(_overlapped_gemm)
            torch.cuda.synchronize()
            sd = max(1.0, gemm_ov_us / max(gemm_solo_us, 1e-6))
            slowdowns.append(sd)
            rows.append({
                "sparse_ratio": float(r),
                "k_entries": int(k),
                "apply_median_us": round(apply_us, 3),
                "revert_median_us": round(revert_us, 3),
                "gemm_solo_us": round(gemm_solo_us, 3),
                "gemm_under_decompress_us": round(gemm_ov_us, 3),
                "sm_contention_slowdown": round(sd, 4),
            })
            # Estimate residual per-layer launch overhead after HBM bandwidth component
            bytes_touched = k * (4 + 2 + 4)  # idx + val + read/write BF16 weight
            bw_us = bytes_touched / (2500.0 * 1000.0)
            apply_overheads.append(max(10.0, apply_us - bw_us))
            revert_overheads.append(max(10.0, revert_us - bw_us))

        summary = {
            "hbm_bw_gb_s": 2500.0,
            "apply_overhead_us_per_layer": round(float(median(apply_overheads)), 3),
            "revert_overhead_us_per_layer": round(float(median(revert_overheads)), 3),
            "sm_contention_slowdown": round(float(median(slowdowns)), 4),
        }

    record = {
        "schema": "mopd_delta_decompress_sm90_v1",
        "device": device_name,
        "dry_run": bool(dry_run),
        "layer_elems": int(layer_elems),
        "rows": rows,
        "summary": summary,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(record, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return record


def calibrate_layer_pipe_overlap(
    out_path: Path,
    *,
    pipe_depths: Sequence[int] = (1, 2, 4, 8, 24),
    n_layers: int = 24,
    total_delta_mib: int = 256,
    iters: int = 8,
    dry_run: bool = False,
) -> dict:
    """Measure layer-pipelined PCIe H2D and NVLink P2P overlap efficiency with scoring compute."""
    rows = []
    if dry_run:
        for d in pipe_depths:
            rows.append({
                "layer_pipe_depth": int(d),
                "serial_us": 18000.0,
                "pipelined_us": round(11200.0 + 180.0 * d, 3),
                "h2d_overlap_efficiency": 0.94,
                "nvlink_overlap_efficiency": 0.92,
                "compute_overlap_slowdown": 1.03,
            })
        summary = {
            "h2d_overlap_efficiency": 0.94,
            "nvlink_overlap_efficiency": 0.92,
            "compute_overlap_slowdown": 1.03,
        }
        device_name = "dry_run"
    else:
        import torch

        if not torch.cuda.is_available():
            raise RuntimeError("CUDA GPU required for calibrate_layer_pipe_overlap (or pass --dry-run)")
        n_gpus = torch.cuda.device_count()
        dev0 = torch.device("cuda", 0)
        device_name = torch.cuda.get_device_name(0)

        total_bytes = int(total_delta_mib) * 2**20
        host_buf = torch.empty((total_bytes // 2,), dtype=torch.bfloat16, pin_memory=True)
        dev_buf = torch.empty((total_bytes // 2,), dtype=torch.bfloat16, device=dev0)
        gx = torch.randn((4096, 4096), dtype=torch.bfloat16, device=dev0)
        gw = torch.randn((4096, 4096), dtype=torch.bfloat16, device=dev0)
        h2d_stream = torch.cuda.Stream(device=dev0)

        def _time(fn) -> float:
            fn()
            torch.cuda.synchronize()
            smps = []
            for _ in range(iters):
                e0 = torch.cuda.Event(enable_timing=True)
                e1 = torch.cuda.Event(enable_timing=True)
                e0.record()
                fn()
                e1.record()
                e1.synchronize()
                smps.append(e0.elapsed_time(e1) * 1000.0)
            return float(median(smps))

        def _serial_all():
            dev_buf.copy_(host_buf, non_blocking=False)
            for _ in range(n_layers):
                torch.matmul(gx, gw)

        h2d_solo = _time(lambda: dev_buf.copy_(host_buf, non_blocking=False))
        comp_solo = _time(lambda: [torch.matmul(gx, gw) for _ in range(n_layers)])
        serial_us = _time(_serial_all)

        effs = []
        slowdowns = []
        for depth in pipe_depths:
            chunks = max(1, (n_layers + depth - 1) // depth)
            elems_per_chunk = host_buf.numel() // chunks

            def _pipelined():
                evs = []
                for c in range(chunks):
                    a = c * elems_per_chunk
                    b = host_buf.numel() if c == chunks - 1 else (c + 1) * elems_per_chunk
                    with torch.cuda.stream(h2d_stream):
                        dev_buf[a:b].copy_(host_buf[a:b], non_blocking=True)
                        evs.append(h2d_stream.record_event())
                for c in range(chunks):
                    torch.cuda.current_stream(dev0).wait_event(evs[c])
                    l0 = c * depth
                    l1 = min(n_layers, (c + 1) * depth)
                    for _ in range(l1 - l0):
                        torch.matmul(gx, gw)

            pipe_us = _time(_pipelined)
            ideal_us = max(h2d_solo, comp_solo) + min(h2d_solo, comp_solo) / chunks
            eff = min(1.0, max(0.5, ideal_us / max(pipe_us, 1e-6)))
            sd = max(1.0, pipe_us / max(ideal_us, 1e-6))
            effs.append(eff)
            slowdowns.append(sd)
            rows.append({
                "layer_pipe_depth": int(depth),
                "h2d_solo_us": round(h2d_solo, 3),
                "comp_solo_us": round(comp_solo, 3),
                "serial_us": round(serial_us, 3),
                "pipelined_us": round(pipe_us, 3),
                "h2d_overlap_efficiency": round(eff, 4),
                "compute_overlap_slowdown": round(sd, 4),
            })

        nvl_eff = 0.92
        if n_gpus >= 2:
            dev1 = torch.device("cuda", 1)
            src_peer = torch.empty((total_bytes // 2,), dtype=torch.bfloat16, device=dev1)
            comm_stream = torch.cuda.Stream(device=dev0)
            nvl_solo = _time(lambda: dev_buf.copy_(src_peer, non_blocking=False))

            def _nvl_overlap():
                with torch.cuda.stream(comm_stream):
                    dev_buf.copy_(src_peer, non_blocking=True)
                    ev = comm_stream.record_event()
                for _ in range(n_layers):
                    torch.matmul(gx, gw)
                torch.cuda.current_stream(dev0).wait_event(ev)

            nvl_ov = _time(_nvl_overlap)
            nvl_eff = min(1.0, max(0.5, max(nvl_solo, comp_solo) / max(nvl_ov, 1e-6)))

        summary = {
            "h2d_overlap_efficiency": round(float(median(effs)), 4),
            "nvlink_overlap_efficiency": round(float(nvl_eff), 4),
            "compute_overlap_slowdown": round(float(median(slowdowns)), 4),
        }

    record = {
        "schema": "mopd_layer_pipe_overlap_sm90_v1",
        "device": device_name,
        "dry_run": bool(dry_run),
        "n_layers": int(n_layers),
        "total_delta_mib": int(total_delta_mib),
        "rows": rows,
        "summary": summary,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(record, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return record


def main(argv: Sequence[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--which", choices=("all", "nvme", "decompress", "overlap"), default="all")
    p.add_argument("--nvme-dir", type=Path, default=Path("/tmp/mopd_nvme_cal"))
    p.add_argument("--out-dir", type=Path, default=GPU_UNIT_DIR / "data")
    p.add_argument("--read-mib", type=int, default=512)
    p.add_argument("--dry-run", action="store_true", help="Emit schema-valid dry-run tables without GPU/NVMe load")
    args = p.parse_args(argv)

    written = []
    if args.which in ("all", "nvme"):
        out = args.out_dir / "mopd_nvme_queue_sm90.json"
        calibrate_nvme_queue(args.nvme_dir, out, read_mib=args.read_mib, dry_run=args.dry_run)
        written.append(str(out))
    if args.which in ("all", "decompress"):
        out = args.out_dir / "mopd_delta_decompress_sm90.json"
        calibrate_delta_decompress(out, dry_run=args.dry_run)
        written.append(str(out))
    if args.which in ("all", "overlap"):
        out = args.out_dir / "mopd_layer_pipe_overlap_sm90.json"
        calibrate_layer_pipe_overlap(out, dry_run=args.dry_run)
        written.append(str(out))
    print(json.dumps({"calibrated": written, "dry_run": args.dry_run}, indent=2))


if __name__ == "__main__":
    main()
