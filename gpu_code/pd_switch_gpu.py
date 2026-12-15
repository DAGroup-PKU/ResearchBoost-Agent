"""Runnable PyTorch GPU implementation of Forge v2 `pd_switch` (Disaggregated P/D/F Agentic Serving).

Supports 1 / 4 / 8 / 16 GPUs (including 2-node x 8-GPU cross-node), real PyTorch side-stream CUDA Graph
capture & replay, warmup before timed step, and Paper ablation strategies:
  - P0 / baseline   : static 2P+2D per 4-GPU block, sync KV transfer & sync tool-wait PCIe offload, no F lane
  - P1_fast_lane    : adds dedicated speculative F fast lane (3 draft + 4-tok verify) for heavy tail
  - P2_dynamic_pd   : dynamic P->D role switching + overlapped NVLink KV migration & async PCIe offload
  - P3 / optimized  : Paper Full (dynamic P/D/F switching + speculative F fast lane + async NVLink & PCIe)

Execution modes:
  - Real GPU (4/8/16x H200): torchrun --nproc_per_node=4 gpu_code/pd_switch_gpu.py --mode cuda --world-size 4 --node-size 4
  - Real PyTorch CPU sanity:      python3 gpu_code/pd_switch_gpu.py --mode cpu
  - Mocked H200 emulation:   python3 gpu_code/pd_switch_gpu.py --mode mock --world-size 16 --node-size 8
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
import torch.distributed as dist
import torch.nn.functional as F

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "pkg"))


def make_config(scale: str = "prod", world_size: int = 8, node_size: int = 4,
                decode_bulk: int = 16, decode_tail: int = 64, n_waves: int = 1,
                base_gib: float = 70.0) -> dict:
    if scale == "cpu":
        return dict(
            world_size=1, node_size=1, n_layers=2, draft_layers=1,
            hidden=128, ffn=256, n_heads=4, n_kv_heads=2, head_dim=32,
            kv_bytes_per_tok=2 * 2 * 2 * 32 * 4,
            prefill_toks=64, decode_steps_bulk=4, decode_steps_tail=12,
            spec_k=3, spec_accept=2, n_waves=1,
            base_hbm_bytes=0, dtype=torch.float32,
        )
    return dict(
        world_size=world_size, node_size=min(node_size, world_size),
        n_layers=60, draft_layers=2,
        hidden=8192, ffn=28672, n_heads=64, n_kv_heads=8, head_dim=128,
        kv_bytes_per_tok=256 * 1024,   # 256 KiB/token (60L, GQA-8, bf16 K+V)
        prefill_toks=4096, decode_steps_bulk=decode_bulk, decode_steps_tail=decode_tail,
        spec_k=3, spec_accept=2, n_waves=n_waves,
        base_hbm_bytes=int(base_gib * 2**30), dtype=torch.bfloat16,
    )


def _decoder_layer_fwd(x: torch.Tensor, k_cache: torch.Tensor, v_cache: torch.Tensor,
                       w_q: torch.Tensor, w_o: torch.Tensor,
                       w_gate: torch.Tensor, w_up: torch.Tensor, w_down: torch.Tensor,
                       n_heads: int, n_kv: int, d_head: int, is_causal: bool):
    bsz, sq, h = x.shape
    q = torch.matmul(x, w_q).view(bsz, sq, n_heads, d_head).transpose(1, 2).contiguous()
    attn = F.scaled_dot_product_attention(q, k_cache, v_cache, is_causal=is_causal, enable_gqa=(n_heads != n_kv))
    y = x + torch.matmul(attn.transpose(1, 2).contiguous().view(bsz, sq, h), w_o)
    mlp = torch.matmul(F.silu(torch.matmul(y, w_gate)) * torch.matmul(y, w_up), w_down)
    return y + mlp


def _capture_graph(fn, is_real_cuda: bool):
    """Capture a CUDA graph using PyTorch's required side-stream warmup pattern (safe on real CUDA & torch_mock)."""
    s_cap = torch.cuda.Stream()
    s_cap.wait_stream(torch.cuda.current_stream())
    if is_real_cuda:
        with torch.cuda.stream(s_cap):
            fn()
        torch.cuda.current_stream().wait_stream(s_cap)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g, stream=s_cap):
        fn()
    return g


def run_worker(cfg: dict, strategy: str = "optimized", device: str = "cuda", do_warmup: bool = False):
    """Real PyTorch multi-GPU worker for disaggregated P/D/F multi-turn agentic serving."""
    import torch_mock
    use_dist = (cfg["world_size"] > 1)
    rank = dist.get_rank() if use_dist else 0
    ws = dist.get_world_size() if use_dist else 1
    L = cfg["n_layers"]
    H, D_ff = cfg["hidden"], cfg["ffn"]
    n_heads, n_kv, d_head = cfg["n_heads"], cfg["n_kv_heads"], cfg["head_dim"]
    dtype = cfg["dtype"]
    is_cuda = (device == "cuda")
    is_real_cuda = is_cuda and (not torch_mock.is_mock_active())
    elem_b = 2 if dtype == torch.bfloat16 else 4

    use_fast = strategy in ("P1_fast_lane", "P3", "optimized")
    use_dyn = strategy in ("P2_dynamic_pd", "P3", "optimized")

    base_buf = None
    if cfg["base_hbm_bytes"] > 0 and is_cuda:
        base_buf = torch.empty(cfg["base_hbm_bytes"] // elem_b, dtype=dtype, device=device)

    w_q = torch.randn((H, H), dtype=dtype, device=device)
    w_o = torch.randn((H, H), dtype=dtype, device=device)
    w_gate = torch.randn((H, D_ff), dtype=dtype, device=device)
    w_up = torch.randn((H, D_ff), dtype=dtype, device=device)
    w_down = torch.randn((D_ff, H), dtype=dtype, device=device)
    w_draft = torch.randn((H, H), dtype=dtype, device=device)

    kv_elems_per_traj = max(1, (cfg["prefill_toks"] * cfg["kv_bytes_per_tok"]) // elem_b)
    io_stream = torch.cuda.Stream() if is_cuda else None
    comm_stream = torch.cuda.Stream() if is_cuda else None

    # Pre-allocate pinned host buffers outside timed region so P0/P2 measure PCIe DMA, not cudaHostAlloc/page-faults
    p0_host_kv = torch.empty((4 * kv_elems_per_traj,), dtype=dtype, pin_memory=True) if (is_cuda and not use_dyn and not use_fast) else None
    p2_host_pinned = torch.empty((kv_elems_per_traj,), dtype=dtype, pin_memory=True) if (is_cuda and use_dyn) else None

    if do_warmup and is_cuda:
        # Warm up exact prefill (seq_len), decode (sq=1), and spec-verify (sq=spec_k+1) cuDNN 9 / cuBLASLt plans
        with torch.no_grad():
            wx_p = torch.randn((1, cfg["prefill_toks"], H), dtype=dtype, device=device)
            wk_p = torch.randn((1, n_kv, cfg["prefill_toks"], d_head), dtype=dtype, device=device)
            _ = _decoder_layer_fwd(wx_p, wk_p, wk_p, w_q, w_o, w_gate, w_up, w_down, n_heads, n_kv, d_head, True)
            wx_d = torch.randn((1, 1, H), dtype=dtype, device=device)
            _ = _decoder_layer_fwd(wx_d, wk_p, wk_p, w_q, w_o, w_gate, w_up, w_down, n_heads, n_kv, d_head, False)
            wx_f = torch.randn((1, cfg["spec_k"] + 1, H), dtype=dtype, device=device)
            _ = _decoder_layer_fwd(wx_f, wk_p, wk_p, w_q, w_o, w_gate, w_up, w_down, n_heads, n_kv, d_head, True)
            _ = torch.matmul(wx_d, w_draft)
            del wx_p, wk_p, wx_d, wx_f
        if use_dist:
            wb = torch.empty((1024,), dtype=dtype, device=device)
            dist.all_reduce(wb)
            dist.barrier()
            del wb
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()

    ev_start = torch.cuda.Event(enable_timing=True) if is_cuda else None
    ev_end = torch.cuda.Event(enable_timing=True) if is_cuda else None
    if is_cuda:
        ev_start.record()

    # Disaggregated mapping inside each 4-GPU group (works for W=4, 8, 16; falls back cleanly for W=1)
    def _is_prefill_rank(r: int) -> bool:
        return (r % 4) in (0, 1) if ws >= 4 else True

    def _kv_peer(r: int) -> int:
        if ws < 4:
            return 0
        base = (r // 4) * 4
        return base + ((r % 4) + 2) % 4

    out_val = 0.0

    for _wave in range(cfg["n_waves"]):
        # ---- Stage 1: Chunked Prefill on P ranks + NVLink KV transfer to D ranks ----
        kv_send_buf = None
        kv_recv_buf = None
        if _is_prefill_rank(rank):
            x_p = torch.randn((1, cfg["prefill_toks"], H), dtype=dtype, device=device)
            k_p = torch.randn((1, n_kv, cfg["prefill_toks"], d_head), dtype=dtype, device=device)
            v_p = torch.randn((1, n_kv, cfg["prefill_toks"], d_head), dtype=dtype, device=device)
            for _l in range(L):
                x_p = _decoder_layer_fwd(x_p, k_p, v_p, w_q, w_o, w_gate, w_up, w_down,
                                         n_heads, n_kv, d_head, is_causal=True)
            out_val = float(x_p.mean().item()) if not is_cuda else 1.0
            kv_send_buf = torch.empty((kv_elems_per_traj,), dtype=dtype, device=device)
            del x_p, k_p, v_p
        else:
            kv_recv_buf = torch.empty((kv_elems_per_traj,), dtype=dtype, device=device)

        if use_dist:
            peer = _kv_peer(rank)
            p2p_op = dist.P2POp(dist.isend, kv_send_buf, peer) if _is_prefill_rank(rank) else dist.P2POp(dist.irecv, kv_recv_buf, peer)
            if is_cuda and use_dyn:
                ev_p = torch.cuda.Event()
                ev_p.record()
                with torch.cuda.stream(comm_stream):
                    comm_stream.wait_event(ev_p)
                    for rq in dist.batch_isend_irecv([p2p_op]):
                        rq.wait()
                    ev_kv = comm_stream.record_event()
                torch.cuda.current_stream().wait_event(ev_kv)
            else:
                for rq in dist.batch_isend_irecv([p2p_op]):
                    rq.wait()
            if kv_send_buf is not None:
                del kv_send_buf

        # ---- Stage 2: Decode + Tool-Wait KV Offload/Reload + Dynamic P/D/F Switching ----
        if not use_dyn:
            # Static P/D split: only D ranks (r%4 in {2,3}) decode; P ranks (r%4 in {0,1}) stay idle during decode!
            if not _is_prefill_rank(rank) or ws == 1:
                is_f_static = use_fast and (rank % 4 == 3 or ws == 1)
                if is_f_static:
                    # P1: dedicate rank 3 as speculative F fast lane for tail (still leaves P ranks idle!)
                    k_draft = cfg["spec_k"]
                    x_f = torch.randn((1, k_draft + 1, H), dtype=dtype, device=device)
                    x_dr = torch.randn((1, 1, H), dtype=dtype, device=device)
                    k_f = torch.randn((1, n_kv, cfg["prefill_toks"], d_head), dtype=dtype, device=device)
                    v_f = torch.randn((1, n_kv, cfg["prefill_toks"], d_head), dtype=dtype, device=device)
                    def _step_f():
                        yd = x_dr
                        for _ in range(k_draft * cfg["draft_layers"]):
                            yd = torch.matmul(yd, w_draft)
                        yv = x_f
                        for _l in range(L):
                            yv = _decoder_layer_fwd(yv, k_f, v_f, w_q, w_o, w_gate, w_up, w_down, n_heads, n_kv, d_head, True)
                        return yv
                    n_cyc = max(1, cfg["decode_steps_tail"] // (cfg["spec_accept"] + 1))
                    if is_cuda:
                        g_f = _capture_graph(_step_f, is_real_cuda)
                        for _ in range(n_cyc):
                            g_f.replay()
                        del g_f
                    else:
                        out_val = float(_step_f().mean().item())
                    del x_f, x_dr, k_f, v_f
                else:
                    bsz = 4
                    steps_n = cfg["decode_steps_bulk"] if use_fast else (cfg["decode_steps_bulk"] + cfg["decode_steps_tail"])
                    x_d = torch.randn((bsz, 1, H), dtype=dtype, device=device)
                    k_d = torch.randn((bsz, n_kv, cfg["prefill_toks"], d_head), dtype=dtype, device=device)
                    v_d = torch.randn((bsz, n_kv, cfg["prefill_toks"], d_head), dtype=dtype, device=device)
                    kv_live = torch.empty((bsz * kv_elems_per_traj,), dtype=dtype, device=device)
                    def _step_d0():
                        y = x_d
                        for _l in range(L):
                            y = _decoder_layer_fwd(y, k_d, v_d, w_q, w_o, w_gate, w_up, w_down, n_heads, n_kv, d_head, False)
                        return y
                    if is_cuda:
                        g_d = _capture_graph(_step_d0, is_real_cuda)
                        for _ in range(steps_n):
                            g_d.replay()
                        if p0_host_kv is not None:
                            p0_host_kv.copy_(kv_live, non_blocking=False)
                            kv_live.copy_(p0_host_kv, non_blocking=False)
                        del g_d
                    else:
                        out_val = float(_step_d0().mean().item())
                    del x_d, k_d, v_d, kv_live
        else:
            # Dynamic P/D(/F) switching: migrate KV from D -> former P ranks over intra-node NVLink!
            role = "F" if (use_fast and (rank % 4 == 1 or ws == 1)) else "D"
            if use_dist:
                mig_buf = torch.empty((kv_elems_per_traj,), dtype=dtype, device=device)
                peer = _kv_peer(rank)
                op_mig = dist.P2POp(dist.irecv if _is_prefill_rank(rank) else dist.isend, mig_buf, peer)
                if is_cuda:
                    with torch.cuda.stream(comm_stream):
                        for rq in dist.batch_isend_irecv([op_mig]):
                            rq.wait()
                        ev_mig = comm_stream.record_event()
                    torch.cuda.current_stream().wait_event(ev_mig)
                else:
                    for rq in dist.batch_isend_irecv([op_mig]):
                        rq.wait()
                del mig_buf

            if role == "D":
                bsz = 2
                steps_n = cfg["decode_steps_bulk"] if use_fast else (cfg["decode_steps_bulk"] + cfg["decode_steps_tail"] // 2)
                x_d = torch.randn((bsz, 1, H), dtype=dtype, device=device)
                k_d = torch.randn((bsz, n_kv, cfg["prefill_toks"], d_head), dtype=dtype, device=device)
                v_d = torch.randn((bsz, n_kv, cfg["prefill_toks"], d_head), dtype=dtype, device=device)
                kv_tool = torch.empty((kv_elems_per_traj,), dtype=dtype, device=device)
                host_pinned = p2_host_pinned
                def _step_d():
                    y = x_d
                    for _l in range(L):
                        y = _decoder_layer_fwd(y, k_d, v_d, w_q, w_o, w_gate, w_up, w_down, n_heads, n_kv, d_head, False)
                    return y
                if is_cuda:
                    g_d = _capture_graph(_step_d, is_real_cuda)
                    with torch.cuda.stream(io_stream):
                        host_pinned.copy_(kv_tool, non_blocking=True)
                    half = max(1, steps_n // 2)
                    for _ in range(half):
                        g_d.replay()
                    with torch.cuda.stream(io_stream):
                        kv_tool.copy_(host_pinned, non_blocking=True)
                        ev_io = io_stream.record_event()
                    for _ in range(steps_n - half):
                        g_d.replay()
                    torch.cuda.current_stream().wait_event(ev_io)
                    del g_d
                else:
                    out_val = float(_step_d().mean().item())
                del x_d, k_d, v_d, kv_tool
            else:
                k_draft = cfg["spec_k"]
                x_f = torch.randn((1, k_draft + 1, H), dtype=dtype, device=device)
                x_dr = torch.randn((1, 1, H), dtype=dtype, device=device)
                k_f = torch.randn((1, n_kv, cfg["prefill_toks"], d_head), dtype=dtype, device=device)
                v_f = torch.randn((1, n_kv, cfg["prefill_toks"], d_head), dtype=dtype, device=device)
                def _step_spec():
                    yd = x_dr
                    for _ in range(k_draft * cfg["draft_layers"]):
                        yd = torch.matmul(yd, w_draft)
                    yv = x_f
                    for _l in range(L):
                        yv = _decoder_layer_fwd(yv, k_f, v_f, w_q, w_o, w_gate, w_up, w_down, n_heads, n_kv, d_head, True)
                    return yv
                n_cyc = max(1, cfg["decode_steps_tail"] // (cfg["spec_accept"] + 1))
                if is_cuda:
                    g_f = _capture_graph(_step_spec, is_real_cuda)
                    for _ in range(n_cyc):
                        g_f.replay()
                    del g_f
                else:
                    out_val = float(_step_spec().mean().item())
                del x_f, x_dr, k_f, v_f

        if kv_recv_buf is not None:
            del kv_recv_buf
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
    del base_buf
    return {"rank": rank, "elapsed_ms": float(elapsed_ms), "peak_gib": float(peak_gib),
            "reserved_gib": float(res_gib), "out": out_val}


def run_mock(strategy: str = "optimized", emu_mod=None, seed: int = 42,
             world_size: int = 8, node_size: int = 4, decode_bulk: int = 16,
             decode_tail: int = 64, n_waves: int = 1, base_gib: float = 70.0):
    import torch_mock
    cfg = make_config("prod", world_size=world_size, node_size=node_size,
                      decode_bulk=decode_bulk, decode_tail=decode_tail,
                      n_waves=n_waves, base_gib=base_gib)
    out, prof = torch_mock.launch(
        lambda: run_worker(cfg, strategy=strategy, device="cuda", do_warmup=False),
        world_size=cfg["world_size"],
        node_size=cfg["node_size"],
        capacity=140 * 2**30,
        seed=seed,
        emu_mod=emu_mod,
    )
    return out, prof


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["cuda", "cpu", "mock"], default="mock")
    ap.add_argument("--strategy", default="both")
    ap.add_argument("--world-size", type=int, default=8)
    ap.add_argument("--node-size", type=int, default=4)
    ap.add_argument("--decode-bulk", type=int, default=16)
    ap.add_argument("--decode-tail", type=int, default=64)
    ap.add_argument("--n-waves", type=int, default=1)
    ap.add_argument("--base-gib", type=float, default=70.0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", type=str, default="")
    args = ap.parse_args()

    if args.mode == "cpu":
        cfg = make_config("cpu")
        res = run_worker(cfg, strategy="optimized", device="cpu")
        print(f"[CPU real PyTorch] ok out={res['out']:.4f}")
    elif args.mode == "cuda":
        if args.world_size > 1:
            dist.init_process_group("nccl")
            rk = dist.get_rank()
            torch.cuda.set_device(rk % torch.cuda.device_count())
        else:
            rk = 0
            torch.cuda.set_device(0)
        cfg = make_config("prod", world_size=args.world_size, node_size=args.node_size,
                          decode_bulk=args.decode_bulk, decode_tail=args.decode_tail,
                          n_waves=args.n_waves, base_gib=args.base_gib)
        strats = ["P0", "P1_fast_lane", "P2_dynamic_pd", "P3"] if args.strategy == "ablate" else (
            ["baseline", "optimized"] if args.strategy == "both" else [args.strategy]
        )
        results = {}
        for s in strats:
            res = run_worker(cfg, strategy=s, device="cuda", do_warmup=True)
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
        if rk == 0 and args.out:
            json.dump({"task": "pd_switch", "mode": "cuda", "world_size": args.world_size,
                       "node_size": args.node_size, "decode_bulk": args.decode_bulk,
                       "decode_tail": args.decode_tail, "n_waves": args.n_waves,
                       "base_gib": args.base_gib, "results": results}, open(args.out, "w"), indent=2)
        if args.world_size > 1:
            dist.destroy_process_group()
    else:
        strats = ["P0", "P1_fast_lane", "P2_dynamic_pd", "P3"] if args.strategy == "ablate" else (
            ["baseline", "optimized"] if args.strategy == "both" else [args.strategy]
        )
        results = {}
        for s in strats:
            out, prof = run_mock(strategy=s, seed=args.seed, world_size=args.world_size,
                                 node_size=args.node_size, decode_bulk=args.decode_bulk,
                                 decode_tail=args.decode_tail, n_waves=args.n_waves,
                                 base_gib=args.base_gib)
            ms = prof.total / 1e3
            pk = max(prof.peak_bytes) / 2**30
            results[s] = {"elapsed_ms": float(ms), "peak_gib": float(pk),
                          "overlap_ms": float(prof.kernel_overlap_us() / 1e3)}
            print(f"[Mock H200 W={args.world_size} N={args.node_size}] strategy={s:14s} "
                  f"makespan={ms:8.2f} ms  peak={pk:6.2f} GiB  overlap={prof.kernel_overlap_us() / 1e3:.2f} ms")
        if args.out:
            json.dump({"task": "pd_switch", "mode": "mock", "world_size": args.world_size,
                       "node_size": args.node_size, "decode_bulk": args.decode_bulk,
                       "decode_tail": args.decode_tail, "n_waves": args.n_waves,
                       "base_gib": args.base_gib, "results": results}, open(args.out, "w"), indent=2)


if __name__ == "__main__":
    main()
