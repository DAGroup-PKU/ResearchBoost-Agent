#!/usr/bin/env python3
"""2-node 8/16-GPU H200 SM90 micro-calibration for Forge-v2 `rollout_eplb`.

Launch via torchrun across 2 nodes (e.g. 2x4 or 2x8 H200 GPUs):
  torchrun --nnodes=2 --nproc_per_node=4 --node_rank=$NODE_RANK \
           --master_addr=$MASTER_ADDR --master_port=29500 \
           gpu_unit/calibrate_forge_eplb.py --output-dir gpu_unit/data

Measures and writes three SM90 calibration JSON files consumed by pkg/forge_cluster_pricer.py:
  1. eplb_shuffle_a2a_sm90.json       (384 MiB/expert cross-node & intra-node asymmetric A2A)
  2. eplb_replica_p2p_overlap_sm90.json (intra-node NVLink P2P weight copy overlapped with BF16 GEMM)
  3. eplb_replica_grad_ar_sm90.json   (2..4-GPU intra-node sub-group async grad all_reduce + GEMM overlap)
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

MIB = 2**20
EXPERT_BYTES = 128 * MIB          # 128 MiB BF16 weights per expert
SHUFFLE_BYTES = 3 * EXPERT_BYTES  # 384 MiB (BF16 weights + FP32 AdamW m/v states)


def _time_cuda(fn, *, warmup: int = 5, iters: int = 20) -> float:
    """Return median GPU duration in microseconds across `iters` runs."""
    torch.cuda.synchronize()
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    samples = []
    for _ in range(iters):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        fn()
        end.record()
        torch.cuda.synchronize()
        samples.append(start.elapsed_time(end) * 1000.0)
    return float(median(samples))


def _reduce_max_us(val_us: float) -> float:
    t = torch.tensor([val_us], dtype=torch.float64, device="cuda")
    dist.all_reduce(t, op=dist.ReduceOp.MAX)
    return float(t.item())


def calibrate_shuffle_a2a(rank: int, world: int, local_size: int) -> dict:
    """Measure asymmetric cross-node and intra-node 384 MiB/expert all_to_all_single."""
    device = torch.cuda.current_device()
    node = rank // local_size
    local_rank = rank % local_size
    elem_per_expert = SHUFFLE_BYTES // 2  # bf16 = 2 bytes

    entries = []
    roce_bw_samples = []
    for pattern in ("intra_ring", "cross_rail", "cross_skew_2x"):
        for n_experts in (1, 2, 4, 8):
            send_splits = [0] * world
            recv_splits = [0] * world
            if pattern == "intra_ring":
                dst = node * local_size + (local_rank + 1) % local_size
                src = node * local_size + (local_rank - 1) % local_size
                send_splits[dst] = n_experts * elem_per_expert
                recv_splits[src] = n_experts * elem_per_expert
            elif pattern == "cross_rail":
                peer_node = 1 - node
                peer = peer_node * local_size + local_rank
                send_splits[peer] = n_experts * elem_per_expert
                recv_splits[peer] = n_experts * elem_per_expert
            else:
                # Asymmetric 2x skew across nodes: node 0 sends 2x to node 1
                peer_node = 1 - node
                peer = peer_node * local_size + local_rank
                if node == 0:
                    send_splits[peer] = n_experts * elem_per_expert
                    recv_splits[peer] = max(1, n_experts // 2) * elem_per_expert
                else:
                    send_splits[peer] = max(1, n_experts // 2) * elem_per_expert
                    recv_splits[peer] = n_experts * elem_per_expert

            send_buf = torch.empty(sum(send_splits), dtype=torch.bfloat16, device=device)
            recv_buf = torch.empty(sum(recv_splits), dtype=torch.bfloat16, device=device)

            def _run():
                dist.all_to_all_single(recv_buf, send_buf, recv_splits, send_splits)

            dist.barrier()
            us = _reduce_max_us(_time_cuda(_run, warmup=3, iters=12))
            total_bytes = n_experts * SHUFFLE_BYTES
            if pattern == "cross_rail" and n_experts >= 2:
                # Effective NIC throughput in MB/s (B/us)
                roce_bw_samples.append(total_bytes / max(us - 30.7, 1.0))
            entries.append({
                "pattern": pattern,
                "experts_moved": n_experts,
                "bytes_per_rank": total_bytes,
                "median_max_rank_us": us,
                "effective_gb_s": (total_bytes / 1e9) / (us / 1e6),
            })
            del send_buf, recv_buf
            torch.cuda.empty_cache()

    return {
        "device": torch.cuda.get_device_name(device),
        "world": world,
        "ranks_per_node": local_size,
        "shuffle_bytes_per_expert": SHUFFLE_BYTES,
        "roce_bw_mb_s": float(median(roce_bw_samples)) if roce_bw_samples else 25000.0,
        "roce_lat_us": 30.7,
        "entries": entries,
    }


def calibrate_replica_p2p_overlap(rank: int, world: int, local_size: int) -> dict:
    """Measure intra-node NVLink P2P expert weight copies standalone and overlapped with BF16 GEMM."""
    device = torch.cuda.current_device()
    node = rank // local_size
    local_rank = rank % local_size
    copy_stream = torch.cuda.Stream(device=device)

    # Reference BF16 GEMM (~3-5 ms on SM90)
    a = torch.randn(4096, 3072, dtype=torch.bfloat16, device=device)
    b = torch.randn(3072, 4096, dtype=torch.bfloat16, device=device)

    def _gemm():
        return torch.matmul(a, b)

    base_gemm_us = _time_cuda(_gemm, warmup=10, iters=30)

    p2p_curve = []
    overlap_entries = []
    for size_mib in (8, 16, 32, 64, 128, 256):
        nbytes = size_mib * MIB
        nelem = nbytes // 2
        src_buf = torch.empty(nelem, dtype=torch.bfloat16, device=device)
        dst_buf = torch.empty(nelem, dtype=torch.bfloat16, device=device)

        peer_dst = node * local_size + (local_rank + 1) % local_size
        peer_src = node * local_size + (local_rank - 1) % local_size

        def _p2p_only():
            ops = [
                dist.P2POp(dist.isend, src_buf, peer_dst),
                dist.P2POp(dist.irecv, dst_buf, peer_src),
            ]
            reqs = dist.batch_isend_irecv(ops)
            for req in reqs:
                req.wait()

        dist.barrier()
        p2p_us = _reduce_max_us(_time_cuda(_p2p_only, warmup=4, iters=15))
        p2p_curve.append([nbytes, p2p_us])

        def _overlapped():
            with torch.cuda.stream(copy_stream):
                ops = [
                    dist.P2POp(dist.isend, src_buf, peer_dst),
                    dist.P2POp(dist.irecv, dst_buf, peer_src),
                ]
                reqs = dist.batch_isend_irecv(ops)
                for req in reqs:
                    req.wait()
            _gemm()
            torch.cuda.current_stream().wait_stream(copy_stream)

        dist.barrier()
        ov_us = _reduce_max_us(_time_cuda(_overlapped, warmup=4, iters=15))
        ideal_us = max(base_gemm_us, p2p_us)
        overlap_entries.append({
            "size_bytes": nbytes,
            "p2p_only_us": p2p_us,
            "gemm_only_us": base_gemm_us,
            "overlapped_us": ov_us,
            "slowdown_ratio": ov_us / max(ideal_us, 1.0),
        })
        del src_buf, dst_buf
        torch.cuda.empty_cache()

    return {
        "device": torch.cuda.get_device_name(device),
        "world": world,
        "ranks_per_node": local_size,
        "sms": 2,
        "host_us": 12.0,
        "p2p_gpu_us": p2p_curve,
        "overlap_entries": overlap_entries,
    }


def calibrate_replica_grad_ar(rank: int, world: int, local_size: int) -> dict:
    """Measure intra-node 2..4 GPU sub-group async gradient all_reduce overlapped with backward GEMM."""
    device = torch.cuda.current_device()
    node = rank // local_size
    local_rank = rank % local_size
    comm_stream = torch.cuda.Stream(device=device)

    a = torch.randn(4096, 3072, dtype=torch.bfloat16, device=device)
    b = torch.randn(3072, 4096, dtype=torch.bfloat16, device=device)
    base_gemm_us = _time_cuda(lambda: torch.matmul(a, b), warmup=10, iters=30)

    groups_data = {}
    n_nodes = world // local_size
    for gsize in [k for k in (2, 3, 4) if k <= local_size]:
        my_pg = None
        my_members: list[int] = []
        for nd in range(n_nodes):
            members = [nd * local_size + i for i in range(gsize)]
            pg = dist.new_group(ranks=members)
            if nd == node:
                my_pg = pg
                my_members = members
        curve = []
        ov_records = []
        for size_mib in (8, 16, 32, 64, 128, 256):
            nbytes = size_mib * MIB
            buf = torch.empty(nbytes // 2, dtype=torch.bfloat16, device=device)

            dist.barrier()
            if rank in my_members:
                def _ar_only():
                    dist.all_reduce(buf, group=my_pg)
                ar_us = _time_cuda(_ar_only, warmup=4, iters=15)

                def _ar_ov():
                    with torch.cuda.stream(comm_stream):
                        dist.all_reduce(buf, group=my_pg)
                    torch.matmul(a, b)
                    torch.cuda.current_stream().wait_stream(comm_stream)
                ov_us = _time_cuda(_ar_ov, warmup=4, iters=15)
            else:
                ar_us = 0.0
                ov_us = 0.0

            ar_us_max = _reduce_max_us(ar_us)
            ov_us_max = _reduce_max_us(ov_us)
            curve.append([nbytes, ar_us_max])
            ov_records.append({
                "size_bytes": nbytes,
                "ar_only_us": ar_us_max,
                "gemm_only_us": base_gemm_us,
                "overlapped_us": ov_us_max,
                "preemption_overhead_ratio": ov_us_max / max(base_gemm_us, ar_us_max, 1.0),
            })
            del buf
            torch.cuda.empty_cache()

        groups_data[str(gsize)] = {
            "sms": 16 if gsize <= 2 else 24,
            "host_us": 24.0,
            "gpu_us": curve,
            "overlap": ov_records,
        }

    return {
        "device": torch.cuda.get_device_name(device),
        "world": world,
        "ranks_per_node": local_size,
        "groups": groups_data,
    }


def _write_atomic(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    tmp.replace(path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path(__file__).resolve().parent / "data")
    args = parser.parse_args()

    dist.init_process_group(backend="nccl")
    rank = dist.get_rank()
    world = dist.get_world_size()
    local_rank = int(os.environ.get("LOCAL_RANK", rank % torch.cuda.device_count()))
    local_size = int(os.environ.get("LOCAL_WORLD_SIZE", torch.cuda.device_count()))
    torch.cuda.set_device(local_rank)

    if world < 2 * local_size:
        raise RuntimeError(
            f"calibrate_forge_eplb.py requires 2 nodes (world={world}, local_size={local_size})"
        )

    t0 = time.monotonic()
    shuffle_cal = calibrate_shuffle_a2a(rank, world, local_size)
    p2p_cal = calibrate_replica_p2p_overlap(rank, world, local_size)
    grad_ar_cal = calibrate_replica_grad_ar(rank, world, local_size)
    dist.barrier()

    if rank == 0:
        _write_atomic(args.output_dir / "eplb_shuffle_a2a_sm90.json", shuffle_cal)
        _write_atomic(args.output_dir / "eplb_replica_p2p_overlap_sm90.json", p2p_cal)
        _write_atomic(args.output_dir / "eplb_replica_grad_ar_sm90.json", grad_ar_cal)
        print(
            json.dumps({
                "status": "calibrated",
                "elapsed_s": round(time.monotonic() - t0, 2),
                "output_dir": str(args.output_dir.resolve()),
                "files": [
                    "eplb_shuffle_a2a_sm90.json",
                    "eplb_replica_p2p_overlap_sm90.json",
                    "eplb_replica_grad_ar_sm90.json",
                ],
            }),
            flush=True,
        )

    dist.destroy_process_group()


if __name__ == "__main__":
    main()
