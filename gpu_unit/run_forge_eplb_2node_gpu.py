"""Real 2-node (2x4 H200) RoCE + NVLink multi-stream GPU replay verifier for Forge-v2 rollout_eplb."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import statistics
import time

import torch
import torch.distributed as dist


def _scan_traces(traces_by_dir: list[Path], world_size: int) -> tuple[list[tuple[int, ...]], dict[str, int]]:
    """Collect unique all_reduce subgroups and peak buffer elements across all traces."""
    groups_set: set[tuple[int, ...]] = set()
    max_a2a = 16 * 1024 * 1024
    max_p2p = 32 * 1024 * 1024
    max_ar = 16 * 1024 * 1024
    for d in traces_by_dir:
        for r in range(world_size):
            evs = json.loads((d / f"eplb_activity-{r}.json").read_text())
            for ev in evs:
                kind = ev["kind"]
                if kind == "all_reduce":
                    g = tuple(sorted(int(x) for x in ev["group"]))
                    if len(g) >= 2:
                        groups_set.add(g)
                    max_ar = max(max_ar, int(ev.get("nbytes", 0)) // 2 + 1024)
                elif kind == "all_to_all":
                    tot = sum(max(0, int(round(float(b) / 2.0))) for b in ev.get("send_bytes", []))
                    max_a2a = max(max_a2a, tot + 4096)
                elif kind == "p2p_batch":
                    tot = sum(max(1, int(tr["nbytes"]) // 2) for tr in (ev.get("transfers") or []))
                    max_p2p = max(max_p2p, tot + 4096)
    for d in traces_by_dir:
        in_by_sid: dict[str, list[int]] = {}
        for r in range(world_size):
            for ev in json.loads((d / f"eplb_activity-{r}.json").read_text()):
                if ev["kind"] == "all_to_all":
                    sid = ev["sync_id"]
                    acc = in_by_sid.setdefault(sid, [0] * world_size)
                    for dst, b in enumerate(ev.get("send_bytes", [])):
                        acc[dst] += max(0, int(round(float(b) / 2.0)))
        for acc in in_by_sid.values():
            max_a2a = max(max_a2a, max(acc) + 4096)
    return sorted(groups_set), {"a2a": max_a2a, "p2p": max_p2p, "ar": max_ar}


def _make_subgroups(groups: list[tuple[int, ...]]) -> dict[tuple[int, ...], dist.ProcessGroup]:
    return {g: dist.new_group(ranks=list(g), backend="nccl") for g in groups}


def _matmul_chunked(x_buf: torch.Tensor, toks: int, w1: torch.Tensor, w2: torch.Tensor, reps: int = 1) -> None:
    cap = x_buf.shape[0]
    for _ in range(reps):
        rem = toks
        while rem > 0:
            c = cap if rem > cap else rem
            y = torch.matmul(x_buf[:c], w1)
            _ = torch.matmul(y, w2)
            rem -= c


def _replay_one(
    events: list[dict],
    rank: int,
    world_size: int,
    device: torch.device,
    streams: dict[str, torch.cuda.Stream],
    pg_a2a: dist.ProcessGroup,
    pg_p2p: dist.ProcessGroup,
    subgroups: dict[tuple[int, ...], dist.ProcessGroup],
    bufs: dict[str, torch.Tensor],
    weights: dict[str, torch.Tensor],
) -> tuple[float, dict[str, int]]:
    cuda_events: dict[str, torch.cuda.Event] = {}
    counts: dict[str, int] = {"a2a": 0, "p2p": 0, "ar": 0, "compute": 0}

    # Pre-allocate send/recv views from reusable scratch tensors
    a2a_send = bufs["a2a_send"]
    a2a_recv = bufs["a2a_recv"]
    p2p_buf = bufs["p2p_buf"]
    ar_buf = bufs["ar_buf"]
    x_buf = bufs["x_buf"]
    w_gate = weights["w_gate"]
    w_up = weights["w_up"]
    w_down = weights["w_down"]

    # Gather exact peer send counts for all_to_all across ranks once per trace
    # We pre-compute receive counts by exchanging send_bytes vectors across ranks in advance
    a2a_recv_splits: dict[str, list[int]] = {}
    a2a_send_splits: dict[str, list[int]] = {}
    for ev in events:
        if ev["kind"] == "all_to_all":
            sid = ev["sync_id"]
            # Align element counts to 256 BF16 elements (512 bytes)
            sb = [max(0, int(round(float(b) / 2.0))) for b in ev["send_bytes"]]
            a2a_send_splits[sid] = sb
    if a2a_send_splits:
        sids = list(a2a_send_splits.keys())
        mat_local = torch.tensor([a2a_send_splits[s] for s in sids], dtype=torch.int64, device=device)
        gathered = [torch.empty_like(mat_local) for _ in range(world_size)]
        dist.all_gather(gathered, mat_local, group=pg_a2a)
        for idx, sid in enumerate(sids):
            a2a_recv_splits[sid] = [int(gathered[src][idx, rank].item()) for src in range(world_size)]

    dist.barrier(group=pg_a2a)
    torch.cuda.synchronize(device)
    t0 = time.perf_counter()

    for ev in events:
        kind = ev["kind"]
        st_name = ev.get("stream", "compute")
        st = streams.get(st_name, streams["compute"])

        if kind == "record_event":
            ce = torch.cuda.Event(enable_timing=False)
            ce.record(st)
            cuda_events[ev["event_id"]] = ce
        elif kind == "wait_event":
            ce = cuda_events.get(ev["event_id"])
            if ce is not None:
                st.wait_event(ce)
        elif kind == "barrier":
            with torch.cuda.stream(st):
                dist.barrier(group=pg_a2a)
        elif kind == "stream_sync":
            for s in streams.values():
                s.synchronize()
        elif kind == "cpu_task":
            # Deterministic lightweight host planning work (proportional to steps)
            steps = int(ev.get("steps", 0))
            if steps > 0:
                acc = 0
                for i in range(min(steps * 12, 20000)):
                    acc = (acc + i) & 0xFFFF
        elif kind == "all_to_all":
            sid = ev["sync_id"]
            s_splits = a2a_send_splits[sid]
            r_splits = a2a_recv_splits[sid]
            s_tot = sum(s_splits)
            r_tot = sum(r_splits)
            # ALL ranks must always participate in all_to_all_single, even when s_tot == 0 and r_tot == 0
            # (e.g. bounded RoCE EPLB swaps where some ranks have 0 bytes to exchange).
            with torch.cuda.stream(st):
                dist.all_to_all_single(
                    a2a_recv[:r_tot],
                    a2a_send[:s_tot],
                    output_split_sizes=r_splits,
                    input_split_sizes=s_splits,
                    group=pg_a2a,
                )
            counts["a2a"] += 1
        elif kind == "p2p_batch":
            transfers = ev.get("transfers") or []
            ops = []
            offset = 0
            with torch.cuda.stream(st):
                for tr in transfers:
                    src, dst = int(tr["src"]), int(tr["dst"])
                    nelem = max(1, int(tr["nbytes"]) // 2)
                    if src == rank and dst != rank:
                        ops.append(dist.P2POp(dist.isend, p2p_buf[offset : offset + nelem], dst, group=pg_p2p))
                        offset += nelem
                    elif dst == rank and src != rank:
                        ops.append(dist.P2POp(dist.irecv, p2p_buf[offset : offset + nelem], src, group=pg_p2p))
                        offset += nelem
                if ops:
                    reqs = dist.batch_isend_irecv(ops)
                    for req in reqs:
                        req.wait()
            counts["p2p"] += 1
        elif kind == "all_reduce":
            grp_key = tuple(sorted(int(x) for x in ev["group"]))
            nelem = max(1, int(ev["nbytes"]) // 2)
            if len(grp_key) >= 2 and rank in grp_key:
                pg = subgroups[grp_key]
                with torch.cuda.stream(st):
                    dist.all_reduce(ar_buf[:nelem], op=dist.ReduceOp.SUM, group=pg)
            counts["ar"] += 1
        elif kind == "compute":
            op = ev["op"]
            p = ev.get("params") or {}
            with torch.cuda.stream(st):
                if op == "moe_decode":
                    m = max(8, int(p.get("quarters", 8)) * 4)
                    _matmul_chunked(x_buf, m, w_up, w_down, reps=1)
                elif op in ("dense_fwd", "dense_bwd"):
                    toks = max(64, int(p.get("tokens", 4096)) // 2)
                    reps = 2 if op == "dense_bwd" else 1
                    _matmul_chunked(x_buf, toks, w_gate, w_gate, reps=reps)
                elif op in ("train_ex_fwd", "train_ex_bwd_dx", "train_ex_bwd_dw"):
                    toks = max(64, int(p.get("recv_tokens", 4096)))
                    # Scale exact compute work proportionally to recv_tokens so load imbalance reflects real GPU latency
                    reps = 2 if op == "train_ex_bwd_dx" else 1
                    _matmul_chunked(x_buf, toks, w_up, w_down, reps=reps)
                elif op in ("sort_fwd", "unsort_fwd", "sort_bwd", "unsort_bwd", "pre_fwd", "pre_bwd", "unpermute_fwd", "unpermute_bwd"):
                    toks = min(x_buf.shape[0], max(64, int(p.get("recv_tokens", p.get("tokens", 4096)))))
                    _ = x_buf[:toks].add(0.0)
                elif op == "adam_opt_step":
                    # Memory-bandwidth update kernel
                    n_upd = min(a2a_send.numel(), 64 * 1024 * 1024)
                    _ = a2a_send[:n_upd].mul_(0.9999)
                elif op == "plan_sync":
                    _ = x_buf[:16].sum()
            counts["compute"] += 1

    for s in streams.values():
        s.synchronize()
    dist.barrier(group=pg_a2a)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return elapsed_ms, counts


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--iters", type=int, default=3)
    args = parser.parse_args()

    local_rank = int(os.environ["LOCAL_RANK"])
    rank = int(os.environ["RANK"])
    world_size = int(os.environ["WORLD_SIZE"])
    torch.cuda.set_device(local_rank)
    device = torch.device("cuda", local_rank)

    dist.init_process_group("nccl", device_id=device)
    try:
        labels = ["seed_holdout", "winner_holdout", "seed_public", "winner_public"]
        dirs = [args.stage_dir / lbl for lbl in labels]

        pg_a2a = dist.new_group(ranks=list(range(world_size)), backend="nccl")
        pg_p2p = dist.new_group(ranks=list(range(world_size)), backend="nccl")
        groups, sizes = _scan_traces(dirs, world_size)
        subgroups = _make_subgroups(groups)

        # Eagerly initialize EVERY NCCL communicator and P2P pair before async multi-stream replay.
        dummy = torch.zeros((16,), dtype=torch.bfloat16, device=device)
        dist.all_reduce(dummy, group=pg_a2a)
        dist.all_reduce(dummy, group=pg_p2p)
        for u in range(world_size):
            for v in range(u + 1, world_size):
                if rank == u:
                    ops = [dist.P2POp(dist.isend, dummy[:4], v, group=pg_p2p), dist.P2POp(dist.irecv, dummy[4:8], v, group=pg_p2p)]
                    for req in dist.batch_isend_irecv(ops):
                        req.wait()
                elif rank == v:
                    ops = [dist.P2POp(dist.irecv, dummy[4:8], u, group=pg_p2p), dist.P2POp(dist.isend, dummy[:4], u, group=pg_p2p)]
                    for req in dist.batch_isend_irecv(ops):
                        req.wait()
                dist.barrier(group=pg_a2a)
        for g in groups:
            if rank in g:
                dist.all_reduce(dummy, group=subgroups[g])
            dist.barrier(group=pg_a2a)
        torch.cuda.synchronize(device)
        if rank == 0:
            print(f"[2-node 8xH200] warmed up pg_a2a, pg_p2p (all pairs), and {len(groups)} subgroups", flush=True)

        streams = {
            "compute": torch.cuda.Stream(device=device),
            "copy": torch.cuda.Stream(device=device),
            "comm": torch.cuda.Stream(device=device),
            "shuffle": torch.cuda.Stream(device=device),
        }

        bufs = {
            "a2a_send": torch.empty((max(sizes["a2a"], 64 * 1024 * 1024),), dtype=torch.bfloat16, device=device),
            "a2a_recv": torch.empty((max(sizes["a2a"], 64 * 1024 * 1024),), dtype=torch.bfloat16, device=device),
            "p2p_buf": torch.empty((sizes["p2p"],), dtype=torch.bfloat16, device=device),
            "ar_buf": torch.empty((sizes["ar"],), dtype=torch.bfloat16, device=device),
            "x_buf": torch.randn((98304, 2048), dtype=torch.bfloat16, device=device),
        }
        weights = {
            "w_gate": torch.randn((2048, 2048), dtype=torch.bfloat16, device=device),
            "w_up": torch.randn((2048, 1024), dtype=torch.bfloat16, device=device),
            "w_down": torch.randn((1024, 2048), dtype=torch.bfloat16, device=device),
        }

        results = {}
        for lbl, d in zip(labels, dirs):
            evs = json.loads((d / f"eplb_activity-{rank}.json").read_text())
            samples = []
            counts = {}
            for step in range(args.warmup + args.iters):
                ms, counts = _replay_one(evs, rank, world_size, device, streams, pg_a2a, pg_p2p, subgroups, bufs, weights)
                if step >= args.warmup:
                    samples.append(round(ms, 3))
            med = round(statistics.median(samples), 3)
            results[lbl] = {"median_ms": med, "samples_ms": samples, "counts": counts}
            if rank == 0:
                print(f"[2-node 8xH200] {lbl}: median={med:.2f} ms samples={samples} counts={counts}", flush=True)

        if rank == 0:
            summary = {
                "device": torch.cuda.get_device_name(device),
                "world_size": world_size,
                "nodes": 2,
                "gpus_per_node": world_size // 2,
                "results": results,
                "holdout_speedup": round(results["seed_holdout"]["median_ms"] / results["winner_holdout"]["median_ms"], 4),
                "public_speedup": round(results["seed_public"]["median_ms"] / results["winner_public"]["median_ms"], 4),
            }
            args.output.write_text(json.dumps(summary, indent=2) + "\n")
            print("=== SUMMARY ===")
            print(json.dumps(summary, indent=2), flush=True)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
