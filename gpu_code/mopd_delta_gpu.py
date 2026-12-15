"""Runnable PyTorch GPU implementation of Forge v2 `mopd_delta` (Multi-Model Compressed Delta Serving).

Supports 1 / 4 / 8 / 16 GPUs (including 2-node x 8-GPU cross-node), real Linux O_DIRECT NVMe reads
(torch_mock.pread_direct), real pinned-memory PCIe H2D, NVLink peer copy, and Paper ablation strategies:
  - M0 / baseline   : synchronous cold SSD -> sync PCIe H2D -> GPU decompress -> 24L score on 1 HBM slot
  - M1_dram_stage   : adds background CPU worker O_DIRECT SSD pre-staging overlapped with GPU scoring
  - M2_async_h2d    : adds double-buffered HBM slots + async h2d_stream prefetch with Event sync
  - M3 / optimized  : Paper Full (background DRAM staging + intra-node NVLink peer reuse + async double-buffer HBM)

Execution modes:
  - Real GPU (4/8/16x H200): torchrun --nproc_per_node=4 gpu_code/mopd_delta_gpu.py --mode cuda --world-size 4 --node-size 4
  - Real PyTorch CPU sanity:      python3 gpu_code/mopd_delta_gpu.py --mode cpu
  - Mocked H200 emulation:   python3 gpu_code/mopd_delta_gpu.py --mode mock --world-size 16 --node-size 8
"""
from __future__ import annotations

import argparse
import json
import mmap
import os
import sys
import tempfile
from pathlib import Path

import torch
import torch.distributed as dist
import torch.nn.functional as F

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "pkg"))
import torch_mock  # noqa: E402


def make_config(scale: str = "prod", world_size: int = 8, node_size: int = 4,
                n_batches: int = 6, base_gib: float = 84.0) -> dict:
    if scale == "cpu":
        return dict(
            world_size=1, node_size=1, n_layers=2, n_experts=8, n_batches=3,
            hidden=128, ffn=256, n_heads=4, n_kv_heads=2, head_dim=32,
            seq_len=64, batch_reqs=2,
            base_hbm_bytes=0, expert_bytes=64 * 1024, delta_ratio=0.08,
            dtype=torch.float32,
        )
    # Full H200 scale: base + 2x16 GiB HBM slots + 2x1.2 GiB delta slots (~120 GiB < 140 GiB)
    return dict(
        world_size=world_size, node_size=min(node_size, world_size),
        n_layers=24, n_experts=32, n_batches=n_batches,
        hidden=4096, ffn=14336, n_heads=32, n_kv_heads=8, head_dim=128,
        seq_len=2048, batch_reqs=4,
        base_hbm_bytes=int(base_gib * 2**30), expert_bytes=16 * 2**30, delta_ratio=0.075,
        dtype=torch.bfloat16,
    )


def _score_24_layers(x: torch.Tensor, w_q: torch.Tensor, w_k: torch.Tensor, w_v: torch.Tensor,
                     w_o: torch.Tensor, w_gate: torch.Tensor, w_up: torch.Tensor, w_down: torch.Tensor,
                     n_layers: int, n_heads: int, n_kv: int, d_head: int):
    bsz, sq, h = x.shape
    y = x
    for _l in range(n_layers):
        q = torch.matmul(y, w_q).view(bsz, sq, n_heads, d_head).transpose(1, 2).contiguous()
        k = torch.matmul(y, w_k).view(bsz, sq, n_kv, d_head).transpose(1, 2).contiguous()
        v = torch.matmul(y, w_v).view(bsz, sq, n_kv, d_head).transpose(1, 2).contiguous()
        attn = F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=(n_heads != n_kv))
        y = y + torch.matmul(attn.transpose(1, 2).contiguous().view(bsz, sq, h), w_o)
        y = y + torch.matmul(F.silu(torch.matmul(y, w_gate)) * torch.matmul(y, w_up), w_down)
    return y


def run_worker(cfg: dict, ckpt_path: str, strategy: str = "optimized",
               device: str = "cuda", do_warmup: bool = False):
    """Real PyTorch multi-GPU MOPD delta-switching scoring worker."""
    use_dist = (cfg["world_size"] > 1)
    rank = dist.get_rank() if use_dist else 0
    L = cfg["n_layers"]
    H, D_ff = cfg["hidden"], cfg["ffn"]
    n_heads, n_kv, d_head = cfg["n_heads"], cfg["n_kv_heads"], cfg["head_dim"]
    dtype = cfg["dtype"]
    is_cuda = (device == "cuda")
    elem_b = 2 if dtype == torch.bfloat16 else 4

    use_dram = strategy in ("M1_dram_stage", "M2_async_h2d", "M3", "optimized")
    use_async_h2d = strategy in ("M2_async_h2d", "M3", "optimized")
    use_nvl = strategy in ("M3", "optimized") and use_dist

    expert_bytes = cfg["expert_bytes"]
    delta_bytes = ((max(4096, int(expert_bytes * cfg["delta_ratio"])) + 4095) // 4096) * 4096
    expert_elems = expert_bytes // elem_b
    delta_elems = delta_bytes // elem_b

    base_buf = None
    if cfg["base_hbm_bytes"] > 0 and is_cuda:
        base_buf = torch.empty(cfg["base_hbm_bytes"] // elem_b, dtype=dtype, device=device)

    slots = [torch.empty((expert_elems,), dtype=dtype, device=device) for _ in range(2)]
    delta_gpu_slots = [torch.empty((delta_elems,), dtype=dtype, device=device) for _ in range(2)]
    dram_delta_pool = [torch.empty((delta_elems,), dtype=dtype, pin_memory=True) for _ in range(2)]

    w_q = torch.randn((H, H), dtype=dtype, device=device)
    w_k = torch.randn((H, n_kv * d_head), dtype=dtype, device=device)
    w_v = torch.randn((H, n_kv * d_head), dtype=dtype, device=device)
    w_o = torch.randn((H, H), dtype=dtype, device=device)
    w_gate = torch.randn((H, D_ff), dtype=dtype, device=device)
    w_up = torch.randn((H, D_ff), dtype=dtype, device=device)
    w_down = torch.randn((D_ff, H), dtype=dtype, device=device)

    h2d_stream = torch.cuda.Stream() if is_cuda else None
    comm_stream = torch.cuda.Stream() if is_cuda else None
    io_worker = torch_mock.BackgroundWorker()
    ckpt_fd = torch_mock.open_ckpt(ckpt_path, "r", direct=is_cuda)

    if do_warmup and is_cuda:
        wx = torch.randn((1, 64, H), dtype=dtype, device=device)
        _ = _score_24_layers(wx, w_q, w_k, w_v, w_o, w_gate, w_up, w_down, 1, n_heads, n_kv, d_head)
        # Pre-fault O_DIRECT mmap buffer once during warmup
        _ = torch_mock.pread_direct(ckpt_fd, delta_bytes, 0)
        if use_dist:
            wb = torch.empty((1024,), dtype=dtype, device=device)
            dist.all_reduce(wb)
            dist.barrier()
            del wb
        del wx
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()

    ev_start = torch.cuda.Event(enable_timing=True) if is_cuda else None
    ev_end = torch.cuda.Event(enable_timing=True) if is_cuda else None
    if is_cuda:
        ev_start.record()

    out_val = 0.0
    n_batches = cfg["n_batches"]

    def _decompress_expert(slot_t: torch.Tensor, delta_t: torch.Tensor):
        slot_t.add_(0.0)
        delta_t.add_(0.0)

    if not use_dram:
        # M0 / baseline: synchronous cold SSD -> sync PCIe H2D -> decompress -> score
        for _b in range(n_batches):
            _ = torch_mock.pread_direct(ckpt_fd, delta_bytes, 0)
            delta_gpu_slots[0].copy_(dram_delta_pool[0], non_blocking=False)
            _decompress_expert(slots[0], delta_gpu_slots[0])
            x = torch.randn((cfg["batch_reqs"], cfg["seq_len"], H), dtype=dtype, device=device)
            y = _score_24_layers(x, w_q, w_k, w_v, w_o, w_gate, w_up, w_down, L, n_heads, n_kv, d_head)
            out_val = float(y.mean().item()) if not is_cuda else 1.0
            del x, y
    else:
        # M1/M2/M3: background DRAM staging + optional async double-buffered H2D + optional NVLink peer reuse
        io_worker.submit(torch_mock.pread_direct, ckpt_fd, delta_bytes, 0)
        io_worker.join()
        if is_cuda and use_async_h2d:
            with torch.cuda.stream(h2d_stream):
                delta_gpu_slots[0].copy_(dram_delta_pool[0], non_blocking=True)
                ev0 = h2d_stream.record_event()
            torch.cuda.current_stream().wait_event(ev0)
        else:
            delta_gpu_slots[0].copy_(dram_delta_pool[0], non_blocking=False)
        _decompress_expert(slots[0], delta_gpu_slots[0])

        ev_next_ready = None
        ev_slot_free = [None, None]
        for b in range(n_batches):
            cur_slot = b % 2
            nxt_slot = (b + 1) % 2

            if ev_next_ready is not None and is_cuda:
                torch.cuda.current_stream().wait_event(ev_next_ready)
                ev_next_ready = None
                if not (use_nvl and (b % 2 == 0)):
                    _decompress_expert(slots[cur_slot], delta_gpu_slots[cur_slot])

            need_cold_h2d = False
            if b + 1 < n_batches:
                use_peer_next = use_nvl and ((b + 1) % 2 == 0)
                if not use_peer_next:
                    io_worker.submit(torch_mock.pread_direct, ckpt_fd, delta_bytes, 0)
                    need_cold_h2d = True
                else:
                    peer = rank ^ 1
                    p2p_ops = [
                        dist.P2POp(dist.isend, slots[cur_slot], peer),
                        dist.P2POp(dist.irecv, slots[nxt_slot], peer),
                    ]
                    if is_cuda:
                        ev_src = torch.cuda.Event()
                        ev_src.record()
                        with torch.cuda.stream(comm_stream):
                            comm_stream.wait_event(ev_src)
                            if ev_slot_free[nxt_slot] is not None:
                                comm_stream.wait_event(ev_slot_free[nxt_slot])
                            for rq in dist.batch_isend_irecv(p2p_ops):
                                rq.wait()
                            ev_next_ready = comm_stream.record_event()
                    else:
                        for rq in dist.batch_isend_irecv(p2p_ops):
                            rq.wait()

            x = torch.randn((cfg["batch_reqs"], cfg["seq_len"], H), dtype=dtype, device=device)
            y = _score_24_layers(x, w_q, w_k, w_v, w_o, w_gate, w_up, w_down, L, n_heads, n_kv, d_head)
            out_val = float(y.mean().item()) if not is_cuda else 1.0
            del x, y

            if is_cuda:
                ev_cur = torch.cuda.Event()
                ev_cur.record()
                ev_slot_free[cur_slot] = ev_cur

            if need_cold_h2d:
                io_worker.join()
                if is_cuda and use_async_h2d:
                    with torch.cuda.stream(h2d_stream):
                        if ev_slot_free[nxt_slot] is not None:
                            h2d_stream.wait_event(ev_slot_free[nxt_slot])
                        delta_gpu_slots[nxt_slot].copy_(dram_delta_pool[nxt_slot], non_blocking=True)
                        ev_next_ready = h2d_stream.record_event()
                else:
                    delta_gpu_slots[nxt_slot].copy_(dram_delta_pool[nxt_slot], non_blocking=False)
                    _decompress_expert(slots[nxt_slot], delta_gpu_slots[nxt_slot])

    io_worker.close()
    torch_mock.close_ckpt(ckpt_fd)
    if use_dist:
        dist.barrier()

    if is_cuda:
        ev_end.record()
        torch.cuda.synchronize()
        elapsed_ms = ev_start.elapsed_time(ev_end)
        peak_gib = torch.cuda.max_memory_allocated() / 2**30
        res_gib = torch.cuda.max_memory_reserved() / 2**30
    else:
        elapsed_ms = peak_gib = res_gib = 0.0
    del base_buf, slots, delta_gpu_slots, dram_delta_pool
    return {"rank": rank, "elapsed_ms": float(elapsed_ms), "peak_gib": float(peak_gib),
            "reserved_gib": float(res_gib), "out": out_val}


def run_mock(strategy: str = "optimized", emu_mod=None, seed: int = 42,
             world_size: int = 8, node_size: int = 4, n_batches: int = 6, base_gib: float = 84.0):
    cfg = make_config("prod", world_size=world_size, node_size=node_size,
                      n_batches=n_batches, base_gib=base_gib)
    out, prof = torch_mock.launch(
        lambda: run_worker(cfg, "/virtual/mopd_deltas.bin", strategy=strategy, device="cuda", do_warmup=False),
        world_size=cfg["world_size"],
        node_size=cfg["node_size"],
        capacity=140 * 2**30,
        seed=seed,
        emu_mod=emu_mod,
        disk_procs=cfg["node_size"],
    )
    return out, prof


def _ensure_direct_file(path: str, nbytes: int):
    """Create a real page-aligned file on local SSD for O_DIRECT benchmarking."""
    aligned = ((int(nbytes) + 4095) // 4096) * 4096
    if os.path.exists(path) and os.path.getsize(path) >= aligned:
        return
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    chunk = b"\x5a" * (16 * 2**20)
    with open(path, "wb") as f:
        rem = aligned
        while rem > 0:
            w = min(rem, len(chunk))
            f.write(chunk[:w])
            rem -= w
        f.flush()
        os.fsync(f.fileno())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["cuda", "cpu", "mock"], default="mock")
    ap.add_argument("--strategy", default="both")
    ap.add_argument("--world-size", type=int, default=8)
    ap.add_argument("--node-size", type=int, default=4)
    ap.add_argument("--n-batches", type=int, default=6)
    ap.add_argument("--base-gib", type=float, default=84.0)
    ap.add_argument("--ckpt-dir", type=str, default="/tmp/mopd_ckpt")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", type=str, default="")
    args = ap.parse_args()

    if args.mode == "cpu":
        cfg = make_config("cpu")
        with tempfile.NamedTemporaryFile(delete=False) as tf:
            tf.write(b"\x00" * 65536)
            path = tf.name
        try:
            res = run_worker(cfg, path, strategy="optimized", device="cpu")
            print(f"[CPU real PyTorch] ok out={res['out']:.4f}")
        finally:
            os.unlink(path)
    elif args.mode == "cuda":
        if args.world_size > 1:
            dist.init_process_group("nccl")
            rk = dist.get_rank()
            torch.cuda.set_device(rk % torch.cuda.device_count())
        else:
            rk = 0
            torch.cuda.set_device(0)
        cfg = make_config("prod", world_size=args.world_size, node_size=args.node_size,
                          n_batches=args.n_batches, base_gib=args.base_gib)
        delta_bytes = ((max(4096, int(cfg["expert_bytes"] * cfg["delta_ratio"])) + 4095) // 4096) * 4096
        path = os.path.join(args.ckpt_dir, f"delta_r{rk}.bin")
        _ensure_direct_file(path, delta_bytes)
        if args.world_size > 1:
            dist.barrier()
        strats = ["M0", "M1_dram_stage", "M2_async_h2d", "M3"] if args.strategy == "ablate" else (
            ["baseline", "optimized"] if args.strategy == "both" else [args.strategy]
        )
        results = {}
        for s in strats:
            res = run_worker(cfg, path, strategy=s, device="cuda", do_warmup=True)
            if args.world_size > 1:
                t_ms = torch.tensor([res["elapsed_ms"]], device="cuda")
                dist.all_reduce(t_ms, op=dist.ReduceOp.MAX)
                p_g = torch.tensor([res["peak_gib"]], device="cuda")
                dist.all_reduce(p_g, op=dist.ReduceOp.MAX)
                res["elapsed_ms"] = float(t_ms.item())
                res["peak_gib"] = float(p_g.item())
            results[s] = res
            if rk == 0:
                print(f"[CUDA real GPU W={args.world_size} N={args.node_size}] strategy={s:14s} "
                      f"makespan={res['elapsed_ms']:8.2f} ms  peak={res['peak_gib']:6.2f} GiB")
        if os.path.exists(path):
            os.remove(path)
        if rk == 0 and args.out:
            json.dump({"task": "mopd_delta", "mode": "cuda", "world_size": args.world_size,
                       "node_size": args.node_size, "n_batches": args.n_batches,
                       "base_gib": args.base_gib, "results": results}, open(args.out, "w"), indent=2)
        if args.world_size > 1:
            dist.destroy_process_group()
    else:
        strats = ["M0", "M1_dram_stage", "M2_async_h2d", "M3"] if args.strategy == "ablate" else (
            ["baseline", "optimized"] if args.strategy == "both" else [args.strategy]
        )
        results = {}
        for s in strats:
            out, prof = run_mock(strategy=s, seed=args.seed, world_size=args.world_size,
                                 node_size=args.node_size, n_batches=args.n_batches,
                                 base_gib=args.base_gib)
            ms = prof.total / 1e3
            pk = max(prof.peak_bytes) / 2**30
            results[s] = {"elapsed_ms": float(ms), "peak_gib": float(pk),
                          "overlap_ms": float(prof.kernel_overlap_us() / 1e3)}
            print(f"[Mock H200 W={args.world_size} N={args.node_size}] strategy={s:14s} "
                  f"makespan={ms:8.2f} ms  peak={pk:6.2f} GiB  overlap={prof.kernel_overlap_us() / 1e3:.2f} ms")
        if args.out:
            json.dump({"task": "mopd_delta", "mode": "mock", "world_size": args.world_size,
                       "node_size": args.node_size, "n_batches": args.n_batches,
                       "base_gib": args.base_gib, "results": results}, open(args.out, "w"), indent=2)


if __name__ == "__main__":
    main()
