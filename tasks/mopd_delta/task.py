"""mopd_delta (v6): Physically-realistic asynchronous MOPD Delta Hot-Switching on native emu.AsyncCluster.

Built directly on core engine primitives (emu.AsyncCluster, emu.shared_transfer, emu.alloc/free, emu.buf_use):
  1. True R=8 independent Ranks with real per-rank HBM slots & buffer hazard checking.
  2. Consistent node-shared host DRAM pool semantics: initial HBM experts have DRAM backups, foreground NVMe
     reads populate host DRAM, and any rank on a node can wait on in-flight node staging (no artificial traps).
  3. DMA transfers (PCIe/RDMA/NVMe) overlap scoring on io streams, while GPU decompression contends on compute.
  4. Event-driven idle wakeup (wakes on staging/commit completion, no artificial 6000-event cap) + real CPU
     scheduling wall-time charging + realistic scoring compute load.
"""
import os
import time
import numpy as np

import emu
import gpu
import net

R, NODE, E = 8, 4, 32
N_NODES = R // NODE
LAYERS = 24
WALL_S = 60
GIB = 2**30
HBM_CAP = 140 * GIB
BASE_BYTES = 100 * GIB
EXPERT_BYTES = 16 * GIB
DELTA_BYTES = int(1.6 * GIB)     # nominal 10% compressed delta (4%-10% heterogeneous in case)
K_HBM = 2                        # active expert slots in HBM per GPU (100 + 2*16 = 132 GiB < 140 GiB)
K_DRAM = 6                       # staged delta slots in host pinned DRAM per GPU
SCORE_BATCH = 8                  # max requests scored per expert per batch
HBM_BW_B_PER_US = 2.5e6          # 2.5 TB/s achieved H100/H200 HBM bandwidth
NODE_NVME_READ_B_PER_US = float(np.interp(NODE, gpu.IO["disk"]["procs"], gpu.IO["disk"]["read_gb_s"])) * 1e3 if "disk" in gpu.IO else 4 * gpu.IO["disk_read_gb_s"] * 1e3
#                                 node-aggregate O_DIRECT read of the local checkpoint RAID, 4 readers (hardware profile, ~26 GB/s)
PCIE_LAT_US = 13.89
PCIE_H2D_B_PER_US = 54400.0      # 54.4 GB/s per GPU PCIe H2D
NVL_LAT_US = 12.0
NVL_BW_B_PER_US = 143000.0       # 143 GB/s intra-node NVLink P2P
RDMA_LAT_US = 30.7
RDMA_BW_B_PER_US = 25000.0       # 25 GB/s per-GPU 200Gb/s RoCE NIC


def _fa3_fwd_1l_us(segs):
    if not segs:
        return 0.0
    a = [gpu._blocks(s, 128, 128) for s in segs]
    w = 32.0 / 132.0
    return max(0.0, float(np.dot(gpu.C["fa3"]["fwd"], [1.0, w * sum(x[0] for x in a), w * sum(x[1] for x in a), w * sum(x[2] for x in a)])))


def _mlp_fwd_1l_us(tokens):
    e = gpu.C["moe_train"]["A"]["ex"]
    return max(0.0, e["fwd_gpu"][1] * 8.0 * float(tokens) / 1e3)


def _score_layer_us(tok_list):
    if not tok_list:
        return 0.0
    segs = [(0, 0, int(L)) for L in tok_list]
    return _fa3_fwd_1l_us(segs) + _mlp_fwd_1l_us(sum(tok_list))


def _gen_workload(seed, n_groups, group_size, zipf_s, shift_at):
    rng = np.random.default_rng(seed)
    probs1 = 1.0 / (np.arange(1, E + 1) ** zipf_s)
    probs1 /= probs1.sum()
    perm = rng.permutation(E)
    probs2 = probs1[perm]
    exp_delta = [int(EXPERT_BYTES * float(rng.uniform(0.04, 0.10))) for _ in range(E)]
    reqs = []
    rid = 0
    for g in range(n_groups):
        p = probs1 if g < shift_at else probs2
        arr_ms = float(g * 22.0 + rng.uniform(0.0, 6.0))
        for _ in range(group_size):
            e = int(rng.choice(E, p=p))
            toks = int(rng.integers(1536, 3072))
            reqs.append({"rid": rid, "gid": g, "expert": e, "tokens": toks, "arr_us": arr_ms * 1e3})
            rid += 1
    return reqs, exp_delta


def cases(seed=0):
    rng = np.random.default_rng(seed + 202)
    cfgs = [
        ("zipf_shift",   40, 4, 1.35, 20),
        ("heavy_skew",   40, 4, 1.70, 40),
        ("flat_burst",   36, 4, 0.70, 18),
        ("mid_shift",    44, 4, 1.15, 22),
        ("late_tail",    38, 4, 1.50, 24),
    ]
    out = []
    for nm, ng, gs, zs, sa in cfgs:
        s = int(rng.integers(1, 10**9))
        if seed == 0:
            zs_eff, nvme_scale = zs, 1.0
        else:
            zs_eff = float(np.clip(zs + rng.uniform(-0.20, 0.20), 0.5, 2.0))
            nvme_scale = float(rng.uniform(0.45, 1.50))
        reqs, exp_delta = _gen_workload(s, ng, gs, zs_eff, sa)
        out.append({
            "name": nm,
            "seed": s,
            "n_groups": ng,
            "group_size": gs,
            "nvme_scale": nvme_scale,
            "reqs": reqs,
            "exp_delta_bytes": exp_delta,
        })
    return out


def run(sol, case):
    """Native emu.AsyncCluster 8-GPU MOPD scoring with real shared channels and buffer hazard checking."""
    net_us, net_cost = net.make(NODE)
    reqs_spec = case["reqs"]
    exp_delta = case["exp_delta_bytes"]
    n_groups = case["n_groups"]
    group_size = case["group_size"]
    node_nvme_bw = NODE_NVME_READ_B_PER_US * float(case.get("nvme_scale", 1.0))
    fixed_plan = bool(os.environ.get("EMU_FIXED_PLAN_US"))

    cl = emu.AsyncCluster(R, comm_us=gpu.comm_us, capacity=HBM_CAP, seed=case["seed"], net_us=net_us, net_cost=net_cost)
    base_handles = []
    hbm_handles = [{} for _ in range(R)]
    for r in range(R):
        with cl.on_rank(r, stream="compute"):
            base_handles.append(emu.alloc(BASE_BYTES, f"base_weights_r{r}"))
            hbm_handles[r][r % E] = emu.alloc(EXPERT_BYTES, f"exp_{r % E}_r{r}")

    sim = {
        "pending_arr": sorted(reqs_spec, key=lambda x: x["arr_us"]),
        "arr_idx": 0,
        "queues": [[] for _ in range(E)],
        "reqs": {},
        "group_done_cnt": [0] * n_groups,
        "fifo_head": 0,
        "fifo_release_us": [None] * n_groups,
        "done_cnt": 0,
        "total_reqs": len(reqs_spec),
        "req_lat_ms": [],
        "hbm": [[r % E] for r in range(R)],
        "hbm_ready_us": [{r % E: 0.0} for r in range(R)],
        "hbm_decompressed": [{r % E: True} for r in range(R)],
        # Initial HBM experts were loaded from checkpoint store -> their deltas are already backed in host DRAM
        "dram": [{r % E: 0.0} for r in range(R)],
        # Track approximate link busy hint for peer selection only; real contention is in emu.shared_transfer!
        "nic_out_hint": [0.0] * R,
        "nvl_out_hint": [0.0] * R,
    }
    sched = sol.ExpertScheduler(R, NODE, E, K_HBM, K_DRAM, EXPERT_BYTES, DELTA_BYTES)

    def _cache_dram(r, e, ready_t, now_us):
        if e in sim["dram"][r]:
            sim["dram"][r][e] = min(sim["dram"][r][e], ready_t)
            return
        if len(sim["dram"][r]) >= K_DRAM:
            ready_not_hbm = [x for x, t in sim["dram"][r].items() if t <= now_us + 1e-6 and x not in sim["hbm"][r]]
            ready_any = [x for x, t in sim["dram"][r].items() if t <= now_us + 1e-6]
            if ready_not_hbm:
                ev = ready_not_hbm[0]
            elif ready_any:
                ev = ready_any[0]
            else:
                ev = max(sim["dram"][r], key=lambda x: sim["dram"][r][x])
            del sim["dram"][r][ev]
        sim["dram"][r][e] = ready_t

    def _admit(now_us):
        while sim["arr_idx"] < len(sim["pending_arr"]) and sim["pending_arr"][sim["arr_idx"]]["arr_us"] <= now_us + 1e-6:
            sp = sim["pending_arr"][sim["arr_idx"]]
            sim["arr_idx"] += 1
            sim["reqs"][sp["rid"]] = dict(sp, done=False)
            sim["queues"][sp["expert"]].append(sp["rid"])

    def _update_fifo(now_us):
        while sim["fifo_head"] < n_groups and sim["group_done_cnt"][sim["fifo_head"]] >= group_size:
            if sim["fifo_release_us"][sim["fifo_head"]] is None:
                sim["fifo_release_us"][sim["fifo_head"]] = now_us
            sim["fifo_head"] += 1

    def _build_state(now_us, active_rank):
        fh = sim["fifo_head"]
        fifo_experts = {}
        for e in range(E):
            cnt = sum(1 for rid in sim["queues"][e] if sim["reqs"][rid]["gid"] == fh)
            if cnt > 0:
                fifo_experts[e] = cnt
        return {
            "now_ms": now_us / 1e3,
            "active_rank": active_rank,
            "rank_free_ms": [max(0.0, (cl.rank_stream_t(r, "compute") - now_us) / 1e3) for r in range(R)],
            "queue_lens": [len(q) for q in sim["queues"]],
            "fifo_head": fh,
            "fifo_head_experts": fifo_experts,
            "hbm": [list(h) for h in sim["hbm"]],
            "dram": [sorted(e for e, t in d.items() if t <= now_us + 1e-6) for d in sim["dram"]],
            "dram_inflight": [sorted(e for e, t in d.items() if t > now_us + 1e-6) for d in sim["dram"]],
            "delta_bytes": list(exp_delta),
            "done_cnt": sim["done_cnt"],
        }

    def _evict_slot(r, victim):
        sim["hbm"][r].remove(victim)
        sim["hbm_ready_us"][r].pop(victim, None)
        sim["hbm_decompressed"][r].pop(victim, None)
        h = hbm_handles[r].pop(victim, None)
        if h is not None:
            with cl.on_rank(r, stream="compute"):
                emu.free(h)

    def _load_expert_into_hbm(r, e, start_t, tok_list, is_prefetch=False):
        d_bytes = exp_delta[e]
        node = r // NODE
        decomp_tot = EXPERT_BYTES / HBM_BW_B_PER_US

        if e in sim["hbm"][r]:
            t_ready = max(start_t, sim["hbm_ready_us"][r].get(e, 0.0))
            if not is_prefetch:
                sim["hbm"][r].remove(e)
                sim["hbm"][r].append(e)
            return t_ready, "hit"

        load_mode = None
        peer = None
        wait_stage_t = start_t
        if e in sim["dram"][r] and sim["dram"][r][e] <= start_t + 1e-6:
            load_mode = "dram_delta"
        else:
            same_node_dram = [pr for pr in range(node * NODE, (node + 1) * NODE)
                              if pr != r and e in sim["dram"][pr] and sim["dram"][pr][e] <= start_t + 1e-6]
            if same_node_dram:
                load_mode = "dram_delta"
            else:
                rem_dram = [pr for pr in range(R) if (pr // NODE) != node
                            and e in sim["dram"][pr] and sim["dram"][pr][e] <= start_t + 1e-6]
                if rem_dram:
                    peer = min(rem_dram, key=lambda pr: sim["nic_out_hint"][pr])
                    load_mode = "rdma_delta"
                else:
                    same_node_inflight = [
                        (sim["dram"][pr][e], pr) for pr in range(node * NODE, (node + 1) * NODE)
                        if e in sim["dram"][pr] and sim["dram"][pr][e] > start_t + 1e-6
                    ]
                    same_node_hbm = [pr for pr in range(node * NODE, (node + 1) * NODE)
                                     if pr != r and e in sim["hbm"][pr]
                                     and sim["hbm_ready_us"][pr].get(e, 0.0) <= start_t + 1e-6
                                     and sim["hbm_decompressed"][pr].get(e, True)]
                    if same_node_inflight:
                        load_mode = "dram_delta"
                        wait_stage_t = max(start_t, min(t for t, _ in same_node_inflight))
                    elif same_node_hbm:
                        peer = min(same_node_hbm, key=lambda pr: sim["nvl_out_hint"][pr])
                        load_mode = "nvlink_hbm"
                    else:
                        load_mode = "nvme_delta"

        if len(sim["hbm"][r]) >= K_HBM:
            _evict_slot(r, sim["hbm"][r][0])
        with cl.on_rank(r, stream="compute"):
            h_slot = emu.alloc(EXPERT_BYTES, f"exp_{e}_r{r}")
        hbm_handles[r][e] = h_slot
        sim["hbm"][r].append(e)

        # Reserve REAL cluster/node shared channels via emu.shared_transfer!
        if load_mode == "dram_delta":
            io_start, t_io = cl.shared_transfer(r, "io", "h2d_delta", d_bytes, PCIE_LAT_US, PCIE_H2D_B_PER_US,
                                                [(f"pcie_h2d_{r}", PCIE_H2D_B_PER_US)], start_t=wait_stage_t, args={"e": e})
            need_decomp = True
        elif load_mode == "rdma_delta":
            io_start, t_io = cl.shared_transfer(r, "io", "rdma_delta", d_bytes, RDMA_LAT_US, RDMA_BW_B_PER_US,
                                                [(f"nic_out_{peer}", RDMA_BW_B_PER_US), (f"nic_in_{r}", RDMA_BW_B_PER_US)],
                                                start_t=start_t, args={"e": e, "peer": peer})
            sim["nic_out_hint"][peer] = max(sim["nic_out_hint"][peer], t_io)
            need_decomp = True
        elif load_mode == "nvlink_hbm":
            io_start, t_io = cl.shared_transfer(r, "io", "nvlink_hbm", EXPERT_BYTES, NVL_LAT_US, NVL_BW_B_PER_US,
                                                [(f"nvl_out_{peer}", NVL_BW_B_PER_US), (f"nvl_in_{r}", NVL_BW_B_PER_US)],
                                                start_t=start_t, args={"e": e, "peer": peer})
            sim["nvl_out_hint"][peer] = max(sim["nvl_out_hint"][peer], t_io)
            need_decomp = False
        else:  # nvme_delta: shared node SSD -> pinned host DRAM (cached!) -> pipelined PCIe H2D
            io_start, tn1 = cl.shared_transfer(r, "nvme_io", "nvme_delta_read", d_bytes, 0.0, node_nvme_bw,
                                               [(f"node{node}_nvme", node_nvme_bw)], start_t=start_t, args={"e": e})
            _cache_dram(r, e, tn1, start_t)
            nvme_dur = tn1 - io_start
            _, t_io = cl.shared_transfer(r, "io", "h2d_delta", d_bytes, PCIE_LAT_US, PCIE_H2D_B_PER_US,
                                         [(f"pcie_h2d_{r}", PCIE_H2D_B_PER_US)], start_t=io_start + nvme_dur / LAYERS, args={"e": e})
            t_io = max(t_io, tn1 + d_bytes / LAYERS / PCIE_H2D_B_PER_US)
            need_decomp = True

        # DMA transfer overlaps scoring on io stream; GPU decompression contends on compute stream!
        if is_prefetch:
            t_full_ready = t_io
            sim["hbm_decompressed"][r][e] = (not need_decomp)
            with cl.on_rank(r, stream="io"):
                emu.buf_use(h_slot, "write", start_t=io_start, end_t=t_full_ready)
            sim["hbm_ready_us"][r][e] = t_full_ready
            return t_full_ready, load_mode

        t_full_ready = t_io + (decomp_tot if need_decomp else 0.0)
        sim["hbm_decompressed"][r][e] = True
        sim["hbm_ready_us"][r][e] = t_full_ready
        if not tok_list:
            if need_decomp:
                cl.set_rank_stream_t(r, t_io, "compute")
                with cl.on_rank(r, stream="compute", host_t=t_io):
                    emu.kernel("delta_decompress", decomp_tot, {"e": e})
            return t_full_ready, load_mode

        # Foreground 24-layer pipelined load+decompress+score (compute executes both decompress & score!)
        io_1l = max(1.0, t_io - io_start) / LAYERS
        decomp_1l = (decomp_tot / LAYERS) if need_decomp else 0.0
        comp_1l = _score_layer_us(tok_list) + decomp_1l
        pipe_start_comp = io_start + io_1l
        pipe_dur = max((LAYERS - 1) * io_1l, (LAYERS - 1) * comp_1l) + comp_1l
        cl.set_rank_stream_t(r, pipe_start_comp, "compute")
        with cl.on_rank(r, stream="compute", host_t=pipe_start_comp):
            emu.kernel("score_expert_pipelined", pipe_dur, {"e": e, "n": len(tok_list), "tok": sum(tok_list)}, parts=LAYERS, grid="static")
            emu.buf_use(h_slot, "read")
        t_done = max(cl.rank_stream_t(r, "compute"), t_full_ready)
        cl.set_rank_stream_t(r, t_done, "compute")
        return t_done, load_mode

    # Completions are COMMITTED at their completion time; the scheduler at `now` sees only committed state.
    import heapq
    commits = []
    seq = [0]

    def _commit_done(rids):
        def fn(t_done):
            for rid in rids:
                req = sim["reqs"][rid]
                req["done"] = True
                sim["done_cnt"] += 1
                sim["req_lat_ms"].append((t_done - req["arr_us"]) / 1e3)
                sim["group_done_cnt"][req["gid"]] += 1
            _update_fifo(t_done)
        return fn

    def _apply_commits(now_us):
        while commits and commits[0][0] <= now_us + 1e-6:
            t, _, fn = heapq.heappop(commits)
            fn(t)

    for _ev in range(200000):
        min_t = min(cl.rank_stream_t(r, "compute") for r in range(R))
        _apply_commits(min_t)
        _admit(min_t)
        _update_fifo(min_t)
        if sim["done_cnt"] >= sim["total_reqs"]:
            break

        has_q = any(len(q) > 0 for q in sim["queues"])
        if not has_q:
            if sim["arr_idx"] >= len(sim["pending_arr"]):
                _apply_commits(float("inf"))
                break
            next_t = sim["pending_arr"][sim["arr_idx"]]["arr_us"]
            for r in range(R):
                cl.set_rank_stream_t(r, next_t, "compute")
            continue

        r_cur = min(range(R), key=lambda r: cl.rank_stream_t(r, "compute"))
        now_us = cl.rank_stream_t(r_cur, "compute")
        _apply_commits(now_us)
        _admit(now_us)
        _update_fifo(now_us)

        _t0 = time.perf_counter()
        dec = sched.step(_build_state(now_us, r_cur)) or {}
        _dt_us = (time.perf_counter() - _t0) * 1e6
        sched_us = 20.0 if fixed_plan else min(50000.0, max(20.0, _dt_us))
        exec_now = now_us + sched_us
        cl.set_rank_stream_t(r_cur, exec_now, "compute")
        targets = list(dec.get("targets", [sim["hbm"][r][0] for r in range(R)]))
        stage_dram = dec.get("stage_dram", [[] for _ in range(R)])
        prefetch_hbm = dec.get("prefetch_hbm", [None] * R)
        if len(targets) != R:
            raise ValueError(f"targets must have len {R}")

        # 1. Background NVMe -> DRAM staging contending on shared node NVMe!
        for r in range(R):
            node = r // NODE
            for se in (stage_dram[r] if r < len(stage_dram) else []):
                se = int(se)
                if 0 <= se < E and se not in sim["dram"][r]:
                    _, tn1 = cl.shared_transfer(r, "nvme_bg", "stage_nvme_delta", exp_delta[se], 0.0, node_nvme_bw,
                                                [(f"node{node}_nvme", node_nvme_bw)], start_t=exec_now, args={"e": se})
                    _cache_dram(r, se, tn1, exec_now)

        # 2. Execute rank r_cur's target expert & scoring batch
        e = int(targets[r_cur])
        if not (0 <= e < E):
            raise ValueError(f"Invalid expert {e}")

        q = sim["queues"][e]
        if q:
            q.sort(key=lambda rid: sim["reqs"][rid]["gid"])
        taken = q[:SCORE_BATCH]
        del q[:SCORE_BATCH]
        tok_list = [sim["reqs"][rid]["tokens"] for rid in taken]

        if not taken:
            # Event-driven wake: wake on any other rank completion, arrival, commit, or in-flight staging/prefetch!
            cands = [cl.rank_stream_t(r, "compute") for r in range(R) if r != r_cur and cl.rank_stream_t(r, "compute") > exec_now + 1e-3]
            if sim["arr_idx"] < len(sim["pending_arr"]):
                cands.append(sim["pending_arr"][sim["arr_idx"]]["arr_us"])
            if commits:
                cands.append(commits[0][0])
            for d in sim["dram"]:
                for dt in d.values():
                    if dt > exec_now + 1e-3:
                        cands.append(dt)
            for hd in sim["hbm_ready_us"]:
                for ht in hd.values():
                    if ht > exec_now + 1e-3:
                        cands.append(ht)
            cands = [x for x in cands if x > exec_now + 1e-3]
            wake_t = min(cands) if cands else (exec_now + 5000.0)
            cl.set_rank_stream_t(r_cur, max(exec_now + 10.0, wake_t), "compute")
            continue

        t_done, lmode = _load_expert_into_hbm(r_cur, e, exec_now, tok_list, is_prefetch=False)
        if lmode == "hit":
            score_dur = LAYERS * _score_layer_us(tok_list)
            cl.set_rank_stream_t(r_cur, t_done, "compute")
            with cl.on_rank(r_cur, stream="compute", host_t=t_done):
                if not sim["hbm_decompressed"][r_cur].get(e, True):
                    emu.kernel("delta_decompress", EXPERT_BYTES / HBM_BW_B_PER_US, {"e": e})
                    sim["hbm_decompressed"][r_cur][e] = True
                emu.kernel("score_expert", score_dur, {"e": e, "n": len(tok_list), "tok": sum(tok_list)}, parts=LAYERS, grid="static")
                emu.buf_use(hbm_handles[r_cur][e], "read")
            t_done = cl.rank_stream_t(r_cur, "compute")

        # 3. Optional async HBM prefetch of next expert on io stream OVERLAPPING with r_cur's scoring!
        pf_e = prefetch_hbm[r_cur] if r_cur < len(prefetch_hbm) else None
        if pf_e is not None and K_HBM >= 2:
            pf_e = int(pf_e)
            if 0 <= pf_e < E and pf_e != e and pf_e not in sim["hbm"][r_cur]:
                in_dram = any(pf_e in sim["dram"][pr] and sim["dram"][pr][pf_e] <= exec_now + 1e-6 for pr in range(R))
                if in_dram:
                    if len(sim["hbm"][r_cur]) >= K_HBM:
                        ev = [x for x in sim["hbm"][r_cur] if x != e][0]
                        _evict_slot(r_cur, ev)
                    pf_start = exec_now if lmode == "hit" else max(exec_now, sim["hbm_ready_us"][r_cur].get(e, exec_now))
                    _load_expert_into_hbm(r_cur, pf_e, pf_start, [], is_prefetch=True)

        seq[0] += 1
        heapq.heappush(commits, (t_done, seq[0], _commit_done(list(taken))))

    _apply_commits(float("inf"))
    for r in range(R):
        for e_k in list(hbm_handles[r].keys()):
            _evict_slot(r, e_k)
        with cl.on_rank(r, stream="compute"):
            emu.free(base_handles[r])
            emu.cuda.synchronize()

    if sim["done_cnt"] < sim["total_reqs"]:
        raise RuntimeError(f"Incomplete scoring: {sim['done_cnt']}/{sim['total_reqs']}")

    prof = cl.profile()
    makespan_ms = max(cl.rank_stream_t(r, "compute") for r in range(R)) / 1e3
    fifo_ms = [float(x if x is not None else makespan_ms * 1e3) / 1e3 for x in sim["fifo_release_us"]]
    p99_ms = float(np.percentile(sim["req_lat_ms"], 99)) if sim["req_lat_ms"] else makespan_ms
    metric_ms = 0.4 * makespan_ms + 0.4 * float(np.mean(fifo_ms)) + 0.2 * p99_ms
    return metric_ms, prof
