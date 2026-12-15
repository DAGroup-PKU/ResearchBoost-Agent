"""Runnable PyTorch GPU implementation of Forge v2 `rollout_eplb` (Co-located RL Rollout + MoE Training EPLB).

Supports 1 / 4 / 8 / 16 GPUs (including 2-node x 8-GPU cross-node), real PyTorch NCCL collective semantics
(pre-created process groups, exact split sizes, warmup before timed step), pluggable `before_train` planner,
and Paper ablation strategies:
  - R0 / baseline : static uniform placement, no migration, no replicas
  - R1_shuffle    : permanent expert migration only (3x weights+opt state across GPUs)
  - R2_replica    : intra-node bf16 weight replicas overlapped on copy_stream + async grad all_reduce
  - R3 / optimized: cost-aware selective migration + intra-node double-buffered replicas (Paper Full)

Execution modes:
  - Real GPU (4/8/16x H200): torchrun --nproc_per_node=4 gpu_code/rollout_eplb_gpu.py --mode cuda --world-size 4 --node-size 4
  - Real PyTorch CPU sanity:      python3 gpu_code/rollout_eplb_gpu.py --mode cpu
  - Mocked H200 emulation:   python3 gpu_code/rollout_eplb_gpu.py --mode mock --world-size 16 --node-size 8
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "pkg"))


def make_config(scale: str = "prod", world_size: int = 8, node_size: int = 4,
                n_steps: int = 2, base_gib: float = 90.0, n_experts: int = 0) -> dict:
    if scale == "cpu":
        return dict(
            world_size=1, node_size=1, n_layers=2, n_experts=8, n_steps=1,
            hidden=128, ffn=256, n_heads=4, n_kv_heads=2, head_dim=32,
            rollout_chunks=2, decode_steps=2, seq_len=64, train_tokens=64,
            base_hbm_bytes=0, dtype=torch.float32,
        )
    # Production H200 scale (12 MoE layers x E experts, 120 MiB bf16/expert)
    eff_experts = n_experts if n_experts > 0 else max(world_size * 4, 64)
    return dict(
        world_size=world_size, node_size=min(node_size, world_size),
        n_layers=12, n_experts=eff_experts, n_steps=n_steps,
        hidden=4096, ffn=5120, n_heads=32, n_kv_heads=8, head_dim=128,
        rollout_chunks=3, decode_steps=4, seq_len=4096, train_tokens=32768,
        base_hbm_bytes=int(base_gib * 2**30), dtype=torch.bfloat16,
    )


def gen_skewed_routing(cfg: dict, seed: int = 42, skew: float = 16.0, cross_bias: float = 0.45, drift: float = 0.4):
    """Generate multi-step RL rollout chunks & train batch token routing counts[r, l, e]."""
    rng = np.random.default_rng(seed)
    R, NODE, L, E = cfg["world_size"], cfg["node_size"], cfg["n_layers"], cfg["n_experts"]
    hot = rng.integers(0, E, size=(L, 2))
    steps = []
    for st in range(cfg["n_steps"]):
        if st > 0 and drift > 0:
            mask = rng.random((L, 2)) < drift
            hot = np.where(mask, rng.integers(0, E, size=(L, 2)), hot)
        chunks = []
        for ch in range(cfg["rollout_chunks"]):
            counts = np.zeros((R, L, E), dtype=np.int32)
            for l in range(L):
                p = np.ones(E, dtype=np.float64)
                for h_e in hot[l]:
                    p[h_e] += skew * (1.0 + 0.3 * ch)
                p /= p.sum()
                for r in range(R):
                    pr = p.copy()
                    if cross_bias > 0 and R > NODE:
                        other_node = (r // NODE + 1) % max(1, R // NODE)
                        half = E // max(1, R // NODE)
                        s_e = other_node * half
                        pr[s_e : s_e + half] *= (1.0 + cross_bias)
                        pr /= pr.sum()
                    n_tok = max(E, cfg["train_tokens"] // (cfg["rollout_chunks"] * 8))
                    counts[r, l] = rng.multinomial(n_tok, pr)
            chunks.append(counts)
        train_counts = sum(chunks) * 8
        steps.append({"chunks": chunks, "train": train_counts})
    return steps


def plan_eplb(train_counts: np.ndarray, owner: np.ndarray, node_size: int, strategy: str):
    """Pluggable `before_train` EPLB planner supporting R0..R3 paper ablations."""
    R, L, E = train_counts.shape
    new_owner = owner.copy()
    replicas = [{} for _ in range(L)]
    if strategy in ("baseline", "R0") or R <= 1:
        return new_owner, replicas

    use_shuffle = strategy in ("R1_shuffle", "R3", "optimized")
    use_replica = strategy in ("R2_replica", "R3", "optimized")

    n_nodes = max(1, R // node_size)
    for l in range(L):
        tot_demand = train_counts[:, l, :].sum(axis=0)
        gpu_load = np.zeros(R, dtype=np.float64)
        for e in range(E):
            gpu_load[new_owner[l, e]] += tot_demand[e]

        # 1. Permanent expert balancing swaps (intra-node cheap swaps; cross-node only if strongly skewed & amortized)
        if use_shuffle:
            node_demand = np.zeros((n_nodes, E), dtype=np.float64)
            for r in range(R):
                node_demand[r // node_size] += train_counts[r, l]
            hot_e = np.argsort(-tot_demand)[:2]
            for e in hot_e:
                cur_g = int(new_owner[l, e])
                cur_n = cur_g // node_size
                # Prefer intra-node balance onto least-loaded peer first (zero RoCE cost)
                if strategy == "R1_shuffle" and n_nodes > 1:
                    best_n = int(np.argmax(node_demand[:, e]))
                    if best_n != cur_n and node_demand[best_n, e] > 1.20 * node_demand[cur_n, e]:
                        cands = [ee for ee in range(E) if new_owner[l, ee] // node_size == best_n]
                        swap_e = min(cands, key=lambda ee: tot_demand[ee])
                        swap_g = int(new_owner[l, swap_e])
                        new_owner[l, e], new_owner[l, swap_e] = swap_g, cur_g
                        gpu_load[cur_g] += tot_demand[swap_e] - tot_demand[e]
                        gpu_load[swap_g] += tot_demand[e] - tot_demand[swap_e]
                        continue
                # Intra-node load balancing swap if owner GPU holds both hotspots
                peers = [g for g in range(cur_n * node_size, (cur_n + 1) * node_size) if g != cur_g]
                if peers:
                    min_g = min(peers, key=lambda g: gpu_load[g])
                    if gpu_load[cur_g] > 1.35 * gpu_load[min_g]:
                        cands = [ee for ee in range(E) if new_owner[l, ee] == min_g]
                        if cands:
                            swap_e = min(cands, key=lambda ee: tot_demand[ee])
                            if tot_demand[e] > tot_demand[swap_e] * 1.5:
                                new_owner[l, e], new_owner[l, swap_e] = min_g, cur_g
                                gpu_load[cur_g] += tot_demand[swap_e] - tot_demand[e]
                                gpu_load[min_g] += tot_demand[e] - tot_demand[swap_e]

        # 2. On-the-fly intra-node bf16 weight replicas (overlapped on copy_stream during forward)
        if use_replica:
            hot_experts = np.argsort(-tot_demand)[:2]
            used_peers = set()
            for e in hot_experts:
                ow = int(new_owner[l, e])
                nid = ow // node_size
                peers = sorted(
                    [g for g in range(nid * node_size, (nid + 1) * node_size) if g != ow and g not in used_peers],
                    key=lambda g: gpu_load[g],
                )
                if peers:
                    dst = peers[0]
                    replicas[l][int(e)] = [dst]
                    used_peers.add(dst)
                    gpu_load[dst] += tot_demand[e] * 0.5
    return new_owner, replicas


def _route_tokens(counts_layer: np.ndarray, owner_l: np.ndarray, replicas_l: dict):
    R, E = counts_layer.shape
    send = np.zeros((R, R), dtype=np.int64)
    local_expert_toks = np.zeros((R, E), dtype=np.int64)
    for r in range(R):
        for e in range(E):
            c = int(counts_layer[r, e])
            if c <= 0:
                continue
            ow = int(owner_l[e])
            reps = replicas_l.get(e, [])
            if reps:
                targets = [ow] + list(reps)
                share = c // len(targets)
                rem = c - share * len(targets)
                for idx, tgt in enumerate(targets):
                    amt = share + (1 if idx < rem else 0)
                    send[r, tgt] += amt
                    local_expert_toks[tgt, e] += amt
            else:
                send[r, ow] += c
                local_expert_toks[ow, e] += c
    return send, local_expert_toks


def _run_expert_swiglu(x: torch.Tensor, w_gate: torch.Tensor, w_up: torch.Tensor, w_down: torch.Tensor):
    return torch.matmul(F.silu(torch.matmul(x, w_gate)) * torch.matmul(x, w_up), w_down)


def run_worker(cfg: dict, steps: list[dict], strategy: str = "optimized",
               device: str = "cuda", planner_fn=None, do_warmup: bool = False):
    """Real PyTorch multi-GPU worker for multi-step RL Rollout + MoE Training EPLB."""
    use_dist = (cfg["world_size"] > 1)
    rank = dist.get_rank() if use_dist else 0
    ws = dist.get_world_size() if use_dist else 1
    node_size = cfg["node_size"]
    L, E = cfg["n_layers"], cfg["n_experts"]
    H, D_ff = cfg["hidden"], cfg["ffn"]
    n_heads, n_kv, d_head = cfg["n_heads"], cfg["n_kv_heads"], cfg["head_dim"]
    dtype = cfg["dtype"]
    is_cuda = (device == "cuda")
    plan_cb = planner_fn or (lambda tc, ow, ns: plan_eplb(tc, ow, ns, strategy))

    # Pre-allocate permanent HBM state
    base_buf = None
    if cfg["base_hbm_bytes"] > 0 and is_cuda:
        base_buf = torch.empty(cfg["base_hbm_bytes"] // 2, dtype=dtype, device=device)

    owner_init = np.array([[e * ws // E for e in range(E)] for _ in range(L)], dtype=np.int32)
    w_q = torch.randn((H, H), dtype=dtype, device=device, requires_grad=True)
    w_k = torch.randn((H, n_kv * d_head), dtype=dtype, device=device, requires_grad=True)
    w_v = torch.randn((H, n_kv * d_head), dtype=dtype, device=device, requires_grad=True)
    w_o = torch.randn((H, H), dtype=dtype, device=device, requires_grad=True)

    # Pre-plan all steps to pre-create required NCCL process groups (world-collective!) before timed region
    planned = []
    cur_ow = owner_init.copy()
    group_cache: dict[tuple[int, ...], object] = {}
    for st in steps:
        new_ow, reps = plan_cb(st["train"], cur_ow, node_size)
        planned.append((cur_ow.copy(), new_ow.copy(), reps))
        if use_dist:
            for l in range(L):
                for e, dsts in reps[l].items():
                    key = tuple(sorted([int(new_ow[l, e])] + list(dsts)))
                    if key not in group_cache:
                        group_cache[key] = dist.new_group(list(key))
        cur_ow = new_ow

    local_experts: list[dict[int, tuple[torch.Tensor, torch.Tensor, torch.Tensor]]] = []
    for l in range(L):
        lmap = {}
        for e in range(E):
            if owner_init[l, e] == rank:
                lmap[e] = (
                    torch.randn((H, D_ff), dtype=dtype, device=device, requires_grad=True),
                    torch.randn((H, D_ff), dtype=dtype, device=device, requires_grad=True),
                    torch.randn((D_ff, H), dtype=dtype, device=device, requires_grad=True),
                )
        local_experts.append(lmap)

    scratch_slots = [
        (
            torch.empty((H, D_ff), dtype=dtype, device=device),
            torch.empty((H, D_ff), dtype=dtype, device=device),
            torch.empty((D_ff, H), dtype=dtype, device=device),
        )
        for _ in range(2)
    ]
    copy_stream = torch.cuda.Stream() if is_cuda else None

    # Optional real-CUDA warmup (initializes cuBLASLt, cuDNN 9 SDPA shapes, and NCCL outside timed region)
    if do_warmup and is_cuda:
        wx = torch.randn((256, H), dtype=dtype, device=device, requires_grad=True)
        wy = torch.matmul(wx, w_q)
        # Warm up exact expert SwiGLU (H x D_ff) forward & backward cuBLASLt plans
        first_exp = next(iter(local_experts[0].values()))
        we = _run_expert_swiglu(wx, first_exp[0], first_exp[1], first_exp[2])
        (wy.mean() + we.mean()).backward()
        w_q.grad = None
        for p in first_exp:
            p.grad = None
        # Warm up exact decode (no_grad) AND training prefill (fwd+bwd) GQA SDPA cuDNN 9 plans
        with torch.no_grad():
            wq_d = torch.randn((1, n_heads, 1, d_head), dtype=dtype, device=device)
            wk_f = torch.randn((1, n_kv, cfg["seq_len"], d_head), dtype=dtype, device=device)
            _ = F.scaled_dot_product_attention(wq_d, wk_f, wk_f, is_causal=False, enable_gqa=(n_heads != n_kv))
        wq_p = torch.randn((1, n_heads, cfg["seq_len"], d_head), dtype=dtype, device=device, requires_grad=True)
        wk_p = torch.randn((1, n_kv, cfg["seq_len"], d_head), dtype=dtype, device=device, requires_grad=True)
        wv_p = torch.randn((1, n_kv, cfg["seq_len"], d_head), dtype=dtype, device=device, requires_grad=True)
        F.scaled_dot_product_attention(wq_p, wk_p, wv_p, is_causal=True, enable_gqa=(n_heads != n_kv)).mean().backward()
        del wq_p, wk_p, wv_p
        # Also warm up rollout small-M (nt~85) and train large-M (nt~2048) SwiGLU cuBLASLt plans
        with torch.no_grad():
            _ = _run_expert_swiglu(torch.randn((85, H), dtype=dtype, device=device), first_exp[0], first_exp[1], first_exp[2])
        wx_l = torch.randn((2048, H), dtype=dtype, device=device, requires_grad=True)
        _run_expert_swiglu(wx_l, first_exp[0], first_exp[1], first_exp[2]).mean().backward()
        for p in first_exp:
            p.grad = None
        del wx_l
        if use_dist:
            wa = torch.empty((ws, H), dtype=dtype, device=device)
            wb = torch.empty((ws, H), dtype=dtype, device=device)
            dist.all_to_all_single(wb, wa)
            dist.all_reduce(wa)
            for grp_key, grp in group_cache.items():
                if rank in grp_key:
                    dist.all_reduce(wa, group=grp)
            dist.barrier()
            del wa, wb
        del wx, wy, we, wq_d, wk_f
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()

    ev_start = torch.cuda.Event(enable_timing=True) if is_cuda else None
    ev_a_end = torch.cuda.Event(enable_timing=True) if is_cuda else None
    ev_b_end = torch.cuda.Event(enable_timing=True) if is_cuda else None
    ev_fwd_end = torch.cuda.Event(enable_timing=True) if is_cuda else None
    ev_bwd_end = torch.cuda.Event(enable_timing=True) if is_cuda else None
    ev_end = torch.cuda.Event(enable_timing=True) if is_cuda else None
    if is_cuda:
        ev_start.record()

    owner = owner_init.copy()
    last_loss = 0.0

    for st_idx, st in enumerate(steps):
        chunks = st["chunks"]
        train_counts = st["train"]
        _, new_owner, replicas = planned[st_idx]

        # ---- Phase A: RL Rollout decode chunks (inference only: torch.no_grad()!) ----
        with torch.no_grad():
            q_dec = torch.empty((1, n_heads, 1, d_head), dtype=dtype, device=device)
            k_dec = torch.empty((1, n_kv, cfg["seq_len"], d_head), dtype=dtype, device=device)
            v_dec = torch.empty((1, n_kv, cfg["seq_len"], d_head), dtype=dtype, device=device)
            for ch_counts in chunks:
                for _dec in range(cfg["decode_steps"]):
                    for l in range(L):
                        send, loc_tok = _route_tokens(ch_counts[:, l, :], owner[l], {})
                        _ = F.scaled_dot_product_attention(q_dec, k_dec, v_dec, is_causal=False, enable_gqa=(n_heads != n_kv))

                        in_toks = int(send[rank].sum())
                        out_toks = int(send[:, rank].sum())
                        x_send = torch.empty((in_toks, H), dtype=dtype, device=device)
                        x_recv = torch.empty((out_toks, H), dtype=dtype, device=device)
                        if use_dist:
                            dist.all_to_all_single(x_recv, x_send,
                                                   output_split_sizes=send[:, rank].tolist(),
                                                   input_split_sizes=send[rank].tolist())
                        for e, (wg, wu, wd) in local_experts[l].items():
                            nt = int(loc_tok[rank, e])
                            if nt > 0:
                                xe = torch.empty((nt, H), dtype=dtype, device=device)
                                _ = _run_expert_swiglu(xe, wg, wu, wd)
                        if use_dist:
                            dist.all_to_all_single(x_send, x_recv,
                                                   output_split_sizes=send[rank].tolist(),
                                                   input_split_sizes=send[:, rank].tolist())
            del q_dec, k_dec, v_dec
        if is_cuda:
            ev_a_end.record()

        # ---- Phase B: Permanent expert weight + optimizer migration (3x weight size) ----
        if use_dist:
            mig_send = np.zeros((ws, ws), dtype=np.int64)
            for l in range(L):
                for e in range(E):
                    sg, dg = int(owner[l, e]), int(new_owner[l, e])
                    if sg != dg:
                        mig_send[sg, dg] += 3 * 3 * H * D_ff
            if int(mig_send.sum()) > 0:
                ms = torch.empty((int(mig_send[rank].sum()),), dtype=dtype, device=device)
                mr = torch.empty((int(mig_send[:, rank].sum()),), dtype=dtype, device=device)
                dist.all_to_all_single(mr, ms,
                                       output_split_sizes=mig_send[:, rank].tolist(),
                                       input_split_sizes=mig_send[rank].tolist())
                del ms, mr
        for l in range(L):
            for e in range(E):
                if owner[l, e] == rank and new_owner[l, e] != rank:
                    local_experts[l].pop(e, None)
                elif owner[l, e] != rank and new_owner[l, e] == rank:
                    local_experts[l][e] = (
                        torch.randn((H, D_ff), dtype=dtype, device=device, requires_grad=True),
                        torch.randn((H, D_ff), dtype=dtype, device=device, requires_grad=True),
                        torch.randn((D_ff, H), dtype=dtype, device=device, requires_grad=True),
                    )
        owner = new_owner.copy()
        if is_cuda:
            ev_b_end.record()

        # ---- Phase C: RL Training Forward + Backward with double-buffered async NVLink replica prefetch ----
        def _launch_replica_prefetch(layer_idx: int, slot_idx: int):
            if not use_dist or layer_idx < 0 or layer_idx >= L or not replicas[layer_idx]:
                return None
            ops = []
            swg, swu, swd = scratch_slots[slot_idx]
            for e, dsts in replicas[layer_idx].items():
                ow = int(owner[layer_idx, e])
                for dst in dsts:
                    if rank == ow:
                        wg, wu, wd = local_experts[layer_idx][e]
                        ops.extend([dist.P2POp(dist.isend, wg, dst),
                                    dist.P2POp(dist.isend, wu, dst),
                                    dist.P2POp(dist.isend, wd, dst)])
                    elif rank == dst:
                        ops.extend([dist.P2POp(dist.irecv, swg, ow),
                                    dist.P2POp(dist.irecv, swu, ow),
                                    dist.P2POp(dist.irecv, swd, ow)])
            if not ops:
                return None
            ev = torch.cuda.Event() if is_cuda else None
            if is_cuda:
                with torch.cuda.stream(copy_stream):
                    for rq in dist.batch_isend_irecv(ops):
                        rq.wait()
                    ev.record(copy_stream)
            else:
                for rq in dist.batch_isend_irecv(ops):
                    rq.wait()
            return ev

        pref_ev = {0: _launch_replica_prefetch(0, 0)}
        saved_acts = []
        loss_acc = None

        for l in range(L):
            if l + 1 < L:
                pref_ev[l + 1] = _launch_replica_prefetch(l + 1, (l + 1) % 2)
            if pref_ev.get(l) is not None and is_cuda:
                torch.cuda.current_stream().wait_event(pref_ev[l])

            x_in = torch.empty((cfg["seq_len"], H), dtype=dtype, device=device, requires_grad=True)
            q = torch.matmul(x_in, w_q).view(1, cfg["seq_len"], n_heads, d_head).transpose(1, 2).contiguous()
            k = torch.matmul(x_in, w_k).view(1, cfg["seq_len"], n_kv, d_head).transpose(1, 2).contiguous()
            v = torch.matmul(x_in, w_v).view(1, cfg["seq_len"], n_kv, d_head).transpose(1, 2).contiguous()
            attn_out = F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=(n_heads != n_kv))
            h_attn = torch.matmul(attn_out.transpose(1, 2).contiguous().view(cfg["seq_len"], H), w_o)
            saved_acts.append(h_attn)
            loss_acc = h_attn.mean() if loss_acc is None else (loss_acc + h_attn.mean())

            send, loc_tok = _route_tokens(train_counts[:, l, :], owner[l], replicas[l])
            in_toks = int(send[rank].sum())
            out_toks = int(send[:, rank].sum())
            x_send = torch.empty((in_toks, H), dtype=dtype, device=device, requires_grad=True)
            x_recv = torch.empty((out_toks, H), dtype=dtype, device=device, requires_grad=True)
            if use_dist:
                dist.all_to_all_single(x_recv, x_send,
                                       output_split_sizes=send[:, rank].tolist(),
                                       input_split_sizes=send[rank].tolist())

            slot = scratch_slots[l % 2]
            for e, (wg, wu, wd) in local_experts[l].items():
                nt = int(loc_tok[rank, e])
                if nt > 0:
                    xe = torch.empty((nt, H), dtype=dtype, device=device, requires_grad=True)
                    y = _run_expert_swiglu(xe, wg, wu, wd)
                    loss_acc = y.mean() if loss_acc is None else (loss_acc + y.mean())
            for e, dsts in replicas[l].items():
                if rank in dsts:
                    nt = int(loc_tok[rank, e])
                    if nt > 0:
                        xe = torch.empty((nt, H), dtype=dtype, device=device, requires_grad=True)
                        y = _run_expert_swiglu(xe, slot[0], slot[1], slot[2])
                        loss_acc = y.mean() if loss_acc is None else (loss_acc + y.mean())

            if use_dist:
                dist.all_to_all_single(x_send, x_recv,
                                       output_split_sizes=send[rank].tolist(),
                                       input_split_sizes=send[:, rank].tolist())

        if is_cuda:
            ev_fwd_end.record()
        if loss_acc is not None:
            loss_acc.backward()
            last_loss = float(loss_acc.item()) if not is_cuda else 0.0
        if is_cuda:
            ev_bwd_end.record()

        rep_works = []
        for l in range(L - 1, -1, -1):
            saved_acts.pop()
            send, _ = _route_tokens(train_counts[:, l, :], owner[l], replicas[l])
            if use_dist:
                gs = torch.empty((int(send[rank].sum()), H), dtype=dtype, device=device)
                gr = torch.empty((int(send[:, rank].sum()), H), dtype=dtype, device=device)
                dist.all_to_all_single(gr, gs,
                                       output_split_sizes=send[:, rank].tolist(),
                                       input_split_sizes=send[rank].tolist())
                dist.all_to_all_single(gs, gr,
                                       output_split_sizes=send[rank].tolist(),
                                       input_split_sizes=send[:, rank].tolist())
                for e, dsts in replicas[l].items():
                    key = tuple(sorted([int(owner[l, e])] + list(dsts)))
                    if rank in key:
                        g_rep = torch.empty((3 * H * D_ff,), dtype=dtype, device=device)
                        rep_works.append((dist.all_reduce(g_rep, group=group_cache[key], async_op=True), g_rep))
        for w_rep, _g in rep_works:
            if w_rep is not None:
                w_rep.wait()
        rep_works.clear()

        if use_dist:
            dp_grad = torch.empty((L * (2 * H * H + 2 * H * n_kv * d_head),), dtype=dtype, device=device)
            dist.all_reduce(dp_grad)
            del dp_grad
        w_q.detach().add_(0.0)
        if use_dist:
            dist.barrier()

    if is_cuda:
        ev_end.record()
        torch.cuda.synchronize()
        elapsed_ms = ev_start.elapsed_time(ev_end)
        phase_ms = {
            "rollout_ms": float(ev_start.elapsed_time(ev_a_end)),
            "migrate_ms": float(ev_a_end.elapsed_time(ev_b_end)),
            "train_fwd_ms": float(ev_b_end.elapsed_time(ev_fwd_end)),
            "train_bwd_ms": float(ev_fwd_end.elapsed_time(ev_bwd_end)),
            "bwd_comm_ms": float(ev_bwd_end.elapsed_time(ev_end)),
        }
        peak_gib = torch.cuda.max_memory_allocated() / 2**30
        res_gib = torch.cuda.max_memory_reserved() / 2**30
    else:
        elapsed_ms = peak_gib = res_gib = 0.0
        phase_ms = {}
    del base_buf, scratch_slots
    return {"rank": rank, "elapsed_ms": float(elapsed_ms), "peak_gib": float(peak_gib),
            "reserved_gib": float(res_gib), "phase_ms": phase_ms, "loss": last_loss}


def run_mock(strategy: str = "optimized", emu_mod=None, seed: int = 42,
             world_size: int = 8, node_size: int = 4, n_steps: int = 1,
             base_gib: float = 90.0, n_experts: int = 0):
    import torch_mock
    cfg = make_config("prod", world_size=world_size, node_size=node_size,
                      n_steps=n_steps, base_gib=base_gib, n_experts=n_experts)
    steps = gen_skewed_routing(cfg, seed=seed)
    out, prof = torch_mock.launch(
        lambda: run_worker(cfg, steps, strategy=strategy, device="cuda", do_warmup=False),
        world_size=cfg["world_size"],
        node_size=cfg["node_size"],
        capacity=140 * 2**30,
        seed=seed,
        emu_mod=emu_mod,
        a2a_mode="rail" if world_size > node_size else "nvlink",
    )
    return out, prof


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["cuda", "cpu", "mock"], default="mock")
    ap.add_argument("--strategy", default="both")
    ap.add_argument("--world-size", type=int, default=8)
    ap.add_argument("--node-size", type=int, default=4)
    ap.add_argument("--n-steps", type=int, default=1)
    ap.add_argument("--n-experts", type=int, default=0)
    ap.add_argument("--base-gib", type=float, default=90.0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", type=str, default="")
    args = ap.parse_args()

    if args.mode == "cpu":
        cfg = make_config("cpu")
        steps = gen_skewed_routing(cfg, seed=args.seed)
        res = run_worker(cfg, steps, strategy="optimized", device="cpu")
        print(f"[CPU real PyTorch] ok loss={res['loss']:.4f}")
    elif args.mode == "cuda":
        if args.world_size > 1:
            dist.init_process_group("nccl")
            rk = dist.get_rank()
            torch.cuda.set_device(rk % torch.cuda.device_count())
        else:
            rk = 0
            torch.cuda.set_device(0)
        cfg = make_config("prod", world_size=args.world_size, node_size=args.node_size,
                          n_steps=args.n_steps, base_gib=args.base_gib, n_experts=args.n_experts)
        steps = gen_skewed_routing(cfg, seed=args.seed)
        strats = ["R0", "R1_shuffle", "R2_replica", "R3"] if args.strategy == "ablate" else (
            ["baseline", "optimized"] if args.strategy == "both" else [args.strategy]
        )
        results = {}
        for s in strats:
            res = run_worker(cfg, steps, strategy=s, device="cuda", do_warmup=True)
            if args.world_size > 1:
                t_ms = torch.tensor([res["elapsed_ms"]], device="cuda")
                dist.all_reduce(t_ms, op=dist.ReduceOp.MAX)
                p_g = torch.tensor([res["peak_gib"]], device="cuda")
                dist.all_reduce(p_g, op=dist.ReduceOp.MAX)
                res["elapsed_ms"] = float(t_ms.item())
                res["peak_gib"] = float(p_g.item())
            results[s] = res
            if rk == 0:
                print(f"[CUDA real GPU W={args.world_size} N={args.node_size}] strategy={s:10s} "
                      f"elapsed={res['elapsed_ms']:8.2f} ms  peak={res['peak_gib']:6.2f} GiB  phases={res.get('phase_ms')}")
        if rk == 0 and args.out:
            json.dump({"task": "rollout_eplb", "mode": "cuda", "world_size": args.world_size,
                       "node_size": args.node_size, "n_steps": args.n_steps, "base_gib": args.base_gib,
                       "seed": args.seed, "results": results}, open(args.out, "w"), indent=2)
        if args.world_size > 1:
            dist.destroy_process_group()
    else:
        strats = ["R0", "R1_shuffle", "R2_replica", "R3"] if args.strategy == "ablate" else (
            ["baseline", "optimized"] if args.strategy == "both" else [args.strategy]
        )
        results = {}
        for s in strats:
            out, prof = run_mock(strategy=s, seed=args.seed, world_size=args.world_size,
                                 node_size=args.node_size, n_steps=args.n_steps,
                                 base_gib=args.base_gib, n_experts=args.n_experts)
            ms = prof.total / 1e3
            pk = max(prof.peak_bytes) / 2**30
            results[s] = {"elapsed_ms": float(ms), "peak_gib": float(pk),
                          "overlap_ms": float(prof.kernel_overlap_us() / 1e3),
                          "phase_ms": out[0].get("phase_ms", {})}
            print(f"[Mock H200 W={args.world_size} N={args.node_size}] strategy={s:10s} "
                  f"step={ms:8.2f} ms  peak={pk:6.2f} GiB  phases={out[0].get('phase_ms')}")
        if args.out:
            json.dump({"task": "rollout_eplb", "mode": "mock", "world_size": args.world_size,
                       "node_size": args.node_size, "n_steps": args.n_steps, "base_gib": args.base_gib,
                       "seed": args.seed, "results": results}, open(args.out, "w"), indent=2)


if __name__ == "__main__":
    main()
