"""pd_switch (v6): Physically-realistic asynchronous P/D/F rollout cluster on native emu.AsyncCluster.

Built directly on core engine primitives (emu.AsyncCluster, emu.shared_transfer, emu.alloc/free):
  1. True R=8 independent Ranks in emu.AsyncCluster with real per-rank HBM accounting (incl. P-rank prefill KV).
  2. True cluster-level shared interconnect contention via emu.shared_transfer (NVLink, 200Gb/s RoCE, PCIe).
  3. Calibrated forward-only operators + realistic Speculative Decoding ((K+1)*conc verify, draft-KV build,
     realistic acceptance), real D<->F CUDA graph capture stall, noisy tool_rem/length forecasts, and real
     CPU scheduling wall-time charging.
"""
import os
import time
import numpy as np

import emu
import gpu
import net

R, NODE = 8, 4
WALL_S = 60
GIB = 2**30
HBM_CAP = 140 * GIB
WEIGHT_BYTES = 70 * GIB
KV_BYTES_PER_TOK = 256 * 1024       # 256 KiB / token (60L, GQA-8, fp16 K+V)
HBM_BW_B_PER_US = 2.5e6             # 2.5 TB/s achieved H100/H200 HBM bandwidth
LAYERS = 60
EAGER_HOST_PER_LAYER = 10.8         # us/layer eager launch overhead (calibrated)
GRAPH_CAPTURE_US = 8500.0           # host time to capture CUDA graph on P -> D/F or D <-> F switch
DECODE_CHUNK = 16                   # decode tokens per scheduling quantum
MAX_PREFILL_TOK = 8192              # chunked prefill cap per iteration
MAX_D_CONC = 32                     # high-throughput decode concurrency cap
MAX_F_CONC = 4                      # low-concurrency speculative fast-lane cap

SPEC_K_DRAFT = 3                    # 3 draft steps + 1 batched verify step
SPEC_ACCEPT_MEAN = 2.0              # realistic RL T=1 expected accepted tokens per verify cycle
DRAFT_HEAD_LAYERS = 2               # lightweight 2-layer draft head

NVLINK_BW_B_PER_US = 143e3          # 143 GB/s intra-node NVLink P2P
NVLINK_LAT_US = 12.0
ROCE_BW_B_PER_US = 25e3             # 25 GB/s per-GPU 200Gb/s RoCE NIC
ROCE_LAT_US = 30.7


def _fa3_fwd_1l_us(segs):
    if not segs:
        return 0.0
    a = [gpu._blocks(s, 128, 128) for s in segs]
    w = 32.0 / 132.0
    f = [1.0, w * sum(x[0] for x in a), w * sum(x[1] for x in a), w * sum(x[2] for x in a)]
    return max(0.0, float(np.dot(gpu.C["fa3"]["fwd"], f)))


def _mlp_fwd_1l_us(tokens):
    e = gpu.C["moe_train"]["A"]["ex"]
    return max(0.0, e["fwd_gpu"][1] * 8.0 * float(tokens) / 1e3)


def _gen_workload(seed, n_groups, group_size, burst_mode, heavy_tail, noise_sigma=0.45):
    rng = np.random.default_rng(seed)
    trajs = []
    tid = 0
    for g in range(n_groups):
        if burst_mode == "waves":
            arr_ms = float((g // 4) * 320.0 + rng.uniform(0.0, 20.0))
        elif burst_mode == "front":
            arr_ms = float(rng.uniform(0.0, 30.0))
        else:
            arr_ms = float(g * 45.0 + rng.uniform(0.0, 15.0))
        for k in range(group_size):
            is_tail = (k == group_size - 1) and (rng.random() < heavy_tail)
            turns = int(rng.integers(3, 6) if is_tail else rng.integers(1, 3))
            turn_specs = []
            for t_i in range(turns):
                p_len = int(rng.integers(2048, 4608) if t_i == 0 else rng.integers(512, 1536))
                d_len = int(rng.integers(160, 384) if is_tail else rng.integers(48, 144))
                tool_ms = float(rng.uniform(35.0, 110.0) if is_tail else rng.uniform(10.0, 35.0))
                turn_specs.append((p_len, d_len, tool_ms))
            # Realistic overlapping lognormal forecast noise (bulk & tail estimates overlap)
            est_turns = max(1.0, turns * float(np.clip(np.exp(rng.normal(0.0, noise_sigma * 0.7)), 0.45, 2.2)))
            est_d = max(16.0, float(np.mean([x[1] for x in turn_specs])) * float(np.clip(np.exp(rng.normal(0.0, noise_sigma)), 0.35, 2.8)))
            est_tool = max(5.0, float(np.mean([x[2] for x in turn_specs])) * float(np.clip(np.exp(rng.normal(0.0, noise_sigma * 0.8)), 0.40, 2.5)))
            trajs.append({
                "tid": tid, "gid": g, "arr_us": arr_ms * 1e3, "turns": turn_specs,
                "est_turns": est_turns, "est_d": est_d, "est_tool_ms": est_tool,
            })
            tid += 1
    return trajs


def cases(seed=0):
    rng = np.random.default_rng(seed + 101)
    cfgs = [
        ("waves_heavy",  22, 4, "waves",  0.55),
        ("front_burst",  24, 4, "front",  0.45),
        ("steady_tail",  22, 4, "steady", 0.60),
        ("waves_mild",   18, 4, "waves",  0.35),
        ("front_heavy",  20, 4, "front",  0.70),
    ]
    out = []
    for nm, ng, gs, bm, ht in cfgs:
        s = int(rng.integers(1, 10**9))
        if seed == 0:
            nsig, sacc, ht_eff = 0.45, SPEC_ACCEPT_MEAN, ht
        else:
            nsig = float(rng.uniform(0.40, 0.65))
            sacc = float(rng.uniform(1.75, 2.25))
            ht_eff = float(np.clip(ht + rng.uniform(-0.10, 0.10), 0.25, 0.75))
        out.append({
            "name": nm, "seed": s, "n_groups": ng, "group_size": gs,
            "spec_accept": sacc,
            "trajs": _gen_workload(s, ng, gs, bm, ht_eff, noise_sigma=nsig),
        })
    return out


def _prefill_step_primitives(segs_list):
    tot_tok = sum(q1 - q0 for _, q0, q1 in segs_list)
    if tot_tok <= 0:
        return
    tot_kv_b = sum(q1 for _, _, q1 in segs_list) * KV_BYTES_PER_TOK
    emu.transient(tot_kv_b, "prefill_kv_tmp")
    attn_1l = _fa3_fwd_1l_us(segs_list)
    mlp_1l = _mlp_fwd_1l_us(tot_tok)
    emu.kernel("prefill_attn", LAYERS * attn_1l, {"tokens": tot_tok}, host_us=LAYERS * EAGER_HOST_PER_LAYER, parts=LAYERS, grid="dynamic")
    emu.kernel("prefill_mlp", LAYERS * mlp_1l, {"tokens": tot_tok}, host_us=LAYERS * EAGER_HOST_PER_LAYER * 0.5, parts=LAYERS, grid="static")


def _draft_kv_build_primitives(kv_tok_list):
    segs = [(0, 0, int(k)) for k in kv_tok_list if k > 0]
    if not segs:
        return
    tot_tok = sum(q1 for _, _, q1 in segs)
    attn_1l = _fa3_fwd_1l_us(segs)
    mlp_1l = _mlp_fwd_1l_us(tot_tok)
    emu.kernel("draft_kv_build", DRAFT_HEAD_LAYERS * (attn_1l + mlp_1l), {"tokens": tot_tok},
               host_us=DRAFT_HEAD_LAYERS * EAGER_HOST_PER_LAYER, parts=DRAFT_HEAD_LAYERS, grid="dynamic")


def _decode_step_primitives(conc, total_kv_tokens, tokens_gen, graphed, speculative=False, spec_accept=SPEC_ACCEPT_MEAN):
    if conc <= 0 or tokens_gen <= 0:
        return
    kv_bytes = float(total_kv_tokens) * KV_BYTES_PER_TOK
    host_per_step = 0.0 if graphed else (LAYERS * EAGER_HOST_PER_LAYER)

    if not speculative:
        quarters = min(256, max(4, int(conc * 6)))
        moe_1tok = LAYERS * gpu.moe_decode_us("35b", 64, quarters)
        attn_1tok = kv_bytes / HBM_BW_B_PER_US
        emu.kernel("decode_moe", tokens_gen * moe_1tok, {"conc": conc}, host_us=tokens_gen * host_per_step, parts=tokens_gen, grid="static")
        emu.kernel("decode_kv_attn", tokens_gen * attn_1tok, {"kv_tok": int(total_kv_tokens)}, host_us=0.0, parts=tokens_gen, grid="dynamic")
    else:
        n_cycles = max(1, int(np.ceil(tokens_gen / max(1.1, float(spec_accept)))))
        q_draft = min(256, max(4, int(conc * 4)))
        draft_moe_1c = SPEC_K_DRAFT * DRAFT_HEAD_LAYERS * gpu.moe_decode_us("35b", 64, q_draft)
        draft_kv_1c = SPEC_K_DRAFT * (kv_bytes * (DRAFT_HEAD_LAYERS / float(LAYERS))) / HBM_BW_B_PER_US
        eff_tok_blocks = conc * (1.0 + SPEC_K_DRAFT)
        q_ver = min(256, max(8, int(round(eff_tok_blocks * 6))))
        verify_moe_1c = LAYERS * gpu.moe_decode_us("35b", 64, q_ver)
        verify_kv_1c = (kv_bytes / HBM_BW_B_PER_US) * (1.0 + 0.08 * SPEC_K_DRAFT)
        emu.kernel("spec_draft", n_cycles * (draft_moe_1c + draft_kv_1c), {"conc": conc, "cycles": n_cycles},
                   host_us=n_cycles * (0.0 if graphed else SPEC_K_DRAFT * DRAFT_HEAD_LAYERS * EAGER_HOST_PER_LAYER),
                   parts=n_cycles, grid="static")
        emu.kernel("spec_verify_moe", n_cycles * verify_moe_1c, {"conc": conc, "q_ver": q_ver},
                   host_us=n_cycles * host_per_step, parts=n_cycles, grid="static")
        emu.kernel("spec_verify_kv", n_cycles * verify_kv_1c, {"kv_tok": int(total_kv_tokens)},
                   host_us=0.0, parts=n_cycles, grid="dynamic")


def run(sol, case):
    """Native emu.AsyncCluster 8-GPU P/D/F rollout with real per-rank HBM and cluster shared links."""
    net_us, net_cost = net.make(NODE)
    io_cfg = gpu.io_config(disk_procs=NODE, pcie_gpus=NODE)
    pcie_lat, pcie_h2d_bw = io_cfg["h2d"][0], io_cfg["h2d"][1]
    pcie_d2h_bw = io_cfg["d2h"][1]
    trajs_spec = case["trajs"]
    n_groups = case["n_groups"]
    group_size = case["group_size"]
    spec_accept = float(case.get("spec_accept", SPEC_ACCEPT_MEAN))
    fixed_plan = bool(os.environ.get("EMU_FIXED_PLAN_US"))
    hbm_kv_tokens = int((HBM_CAP - WEIGHT_BYTES - 6 * GIB) // KV_BYTES_PER_TOK)

    cl = emu.AsyncCluster(R, comm_us=gpu.comm_us, capacity=HBM_CAP, seed=case["seed"], io=io_cfg, net_us=net_us, net_cost=net_cost)
    weight_handles = []
    for r in range(R):
        with cl.on_rank(r, stream="compute"):
            weight_handles.append(emu.alloc(WEIGHT_BYTES, f"weights_r{r}"))

    sched = sol.Scheduler(R, NODE, MAX_D_CONC, MAX_F_CONC, hbm_kv_tokens)
    init_roles = ["P" if (r % NODE == 0) else "D" for r in range(R)]
    sim = {
        "roles": list(init_roles),
        "graphed": [rl in ("D", "F") for rl in init_roles],
        "rank_kv": [0] * R,
        "rank_active": [[] for _ in range(R)],
        "kv_handles": [{} for _ in range(R)],  # rank -> {tid: [BufferHandle, ...]}
        "trajs": {},
        "pending_arr": sorted(trajs_spec, key=lambda x: x["arr_us"]),
        "arr_idx": 0,
        "prefill_q": [],
        "in_transit": [],   # (ready_us, tid, dst_rank)
        "group_done_cnt": [0] * n_groups,
        "fifo_head": 0,
        "fifo_release_us": [None] * n_groups,
        "done_cnt": 0,
        "total_trajs": len(trajs_spec),
    }

    def _alloc_kv(r, tid, nbytes):
        with cl.on_rank(r, stream="compute"):
            h = emu.alloc(nbytes, f"kv_t{tid}")
        sim["kv_handles"][r].setdefault(tid, []).append(h)

    def _free_kv(r, tid):
        hs = sim["kv_handles"][r].pop(tid, [])
        if hs:
            with cl.on_rank(r, stream="compute"):
                for h in hs:
                    emu.free(h)

    def _admit(now_us):
        while sim["arr_idx"] < len(sim["pending_arr"]) and sim["pending_arr"][sim["arr_idx"]]["arr_us"] <= now_us + 1e-6:
            sp = sim["pending_arr"][sim["arr_idx"]]
            sim["arr_idx"] += 1
            sim["trajs"][sp["tid"]] = {
                "tid": sp["tid"], "gid": sp["gid"], "turns": sp["turns"],
                "turn_idx": 0, "phase": "prefill_q", "kv_tok": 0,
                "p_rem": sp["turns"][0][0], "d_rem": sp["turns"][0][1], "d_gen": 0,
                "tool_start_us": 0.0, "tool_done_us": 0.0, "rank": -1, "want_fast": False,
                "needs_kv_reload": False, "draft_kv_built": False,
                "est_turns": sp["est_turns"], "est_d": sp["est_d"], "est_tool_ms": sp["est_tool_ms"],
            }
            sim["prefill_q"].append(sp["tid"])

    def _check_tools(now_us):
        for t in sim["trajs"].values():
            if t["phase"] == "tool" and t["tool_done_us"] <= now_us + 1e-6:
                t["turn_idx"] += 1
                p_len, d_len, _ = t["turns"][t["turn_idx"]]
                t["p_rem"], t["d_rem"], t["d_gen"] = p_len, d_len, 0
                t["needs_kv_reload"] = True
                t["draft_kv_built"] = False
                t["phase"] = "prefill_q"
                sim["prefill_q"].append(t["tid"])

    def _deliver_transit(now_us):
        still = []
        for ready_us, tid, dst in sim["in_transit"]:
            if ready_us <= now_us + 1e-6:
                t = sim["trajs"][tid]
                t["phase"] = "decode"
                t["rank"] = dst
                sim["rank_active"][dst].append(tid)
                cl.set_rank_stream_t(dst, ready_us, "compute")
            else:
                still.append((ready_us, tid, dst))
        sim["in_transit"] = still

    def _update_fifo(now_us):
        while sim["fifo_head"] < n_groups and sim["group_done_cnt"][sim["fifo_head"]] >= group_size:
            if sim["fifo_release_us"][sim["fifo_head"]] is None:
                sim["fifo_release_us"][sim["fifo_head"]] = now_us
            sim["fifo_head"] += 1

    def _build_state(now_us):
        active_info = []
        for t in sim["trajs"].values():
            if t["phase"] == "done":
                continue
            active_info.append({
                "tid": t["tid"], "gid": t["gid"], "phase": t["phase"],
                "rank": t["rank"], "kv_tok": t["kv_tok"],
                "turn_idx": t["turn_idx"],
                "p_rem": t["p_rem"],
                "d_generated": t["d_gen"],
                "est_turns_left": max(0.0, t["est_turns"] - t["turn_idx"]),
                "est_d": t["est_d"],
                "est_d_rem": max(0.0, t["est_d"] - t["d_gen"]),
                "est_tool_ms": t["est_tool_ms"],
                "tool_rem_ms": max(0.0, t["est_tool_ms"] - (now_us - t["tool_start_us"]) / 1e3) if t["phase"] == "tool" else 0.0,
                "group_rem": group_size - sim["group_done_cnt"][t["gid"]],
            })
        return {
            "now_ms": now_us / 1e3,
            "roles": list(sim["roles"]),
            "rank_kv": list(sim["rank_kv"]),
            "rank_conc": [len(a) for a in sim["rank_active"]],
            "prefill_q_len": len(sim["prefill_q"]),
            "prefill_q_tokens": sum(sim["trajs"][tid]["p_rem"] for tid in sim["prefill_q"]),
            "fifo_head": sim["fifo_head"],
            "n_groups": n_groups,
            "active": active_info,
        }

    def _async_kv_transfer(src, dst, kv_bytes, ready_src_t):
        cross = (src // NODE) != (dst // NODE)
        if cross:
            chans = [(f"nic_out_{src}", ROCE_BW_B_PER_US), (f"nic_in_{dst}", ROCE_BW_B_PER_US)]
            _, t_end = cl.shared_transfer(src, "kv_comm", "kv_rdma_send", kv_bytes, ROCE_LAT_US, ROCE_BW_B_PER_US,
                                          chans, start_t=ready_src_t, args={"src": src, "dst": dst})
        else:
            chans = [(f"nvl_out_{src}", NVLINK_BW_B_PER_US), (f"nvl_in_{dst}", NVLINK_BW_B_PER_US)]
            _, t_end = cl.shared_transfer(src, "kv_comm", "kv_nvl_send", kv_bytes, NVLINK_LAT_US, NVLINK_BW_B_PER_US,
                                          chans, start_t=ready_src_t, args={"src": src, "dst": dst})
        return t_end

    def _pcie_kv(r, kv_bytes, direction, ready_t):
        bw = pcie_d2h_bw if direction == "d2h" else pcie_h2d_bw
        chans = [(f"pcie_{direction}_{r}", bw)]
        _, t_end = cl.shared_transfer(r, "kv_comm", f"kv_pcie_{direction}", kv_bytes, pcie_lat, bw,
                                      chans, start_t=ready_t, args={"r": r})
        return t_end

    # ---------------------------------------------------------------- causal event loop
    # A step's effects (tokens generated, trajectory completion, group counts, FIFO release) are COMMITTED only at the
    # step's completion time. The scheduler is called at time `now` and sees only state committed at or before `now`.
    # Role switches / KV migrations of a rank are applied only when that rank is idle (no step in flight) at `now`.
    import heapq
    commits = []          # (t, seq, fn)
    seq = [0]
    desired = list(sim["roles"])
    pending_mig = {}      # src -> [(tid, dst)]

    def _push(t, fn):
        seq[0] += 1
        heapq.heappush(commits, (t, seq[0], fn))

    def _apply_commits(now_us):
        while commits and commits[0][0] <= now_us + 1e-6:
            t, _, fn = heapq.heappop(commits)
            fn(t)

    def _free_at(r, now_us):
        return cl.rank_stream_t(r, "compute") <= now_us + 1e-6

    def _runnable(r):
        return (sim["roles"][r] == "P" and sim["prefill_q"]) or (sim["roles"][r] in ("D", "F") and sim["rank_active"][r])

    def _route_prefilled(tids, src):
        def fn(t_now):
            for tid in tids:
                t = sim["trajs"][tid]
                f_cands = [dr for dr in range(R) if sim["roles"][dr] == "F" and len(sim["rank_active"][dr]) < MAX_F_CONC
                           and sim["rank_kv"][dr] + t["kv_tok"] <= hbm_kv_tokens]
                d_cands = [dr for dr in range(R) if sim["roles"][dr] == "D" and len(sim["rank_active"][dr]) < MAX_D_CONC
                           and sim["rank_kv"][dr] + t["kv_tok"] <= hbm_kv_tokens]
                cands = (f_cands or d_cands) if t["want_fast"] else (d_cands or f_cands)
                if cands:
                    kv_b = t["kv_tok"] * KV_BYTES_PER_TOK
                    cands.sort(key=lambda dr: (len(sim["rank_active"][dr]) * 25.0 + sim["rank_kv"][dr] * 0.002
                                               + (0.0 if dr // NODE == src // NODE else 20.0), dr))
                    dst = cands[0]
                    _alloc_kv(dst, tid, kv_b)
                    t_arr = _async_kv_transfer(src, dst, kv_b, t_now) if dst != src else t_now
                    sim["rank_kv"][dst] += t["kv_tok"]
                    t["phase"] = "transit"; t["rank"] = -1
                    sim["in_transit"].append((t_arr, tid, dst))
                else:
                    t["p_rem"] = 1; t["phase"] = "prefill_q"
                    sim["prefill_q"].append(tid)
        return fn

    def _decode_commit(r, tids, gen):
        def fn(done_t):
            for tid in tids:
                t = sim["trajs"][tid]
                t["d_rem"] -= gen; t["d_gen"] += gen; t["kv_tok"] += gen
                sim["rank_kv"][r] += gen
                _alloc_kv(r, tid, gen * KV_BYTES_PER_TOK)
                if t["d_rem"] <= 0:
                    sim["rank_active"][r].remove(tid)
                    kv_b = t["kv_tok"] * KV_BYTES_PER_TOK
                    sim["rank_kv"][r] -= t["kv_tok"]
                    _free_kv(r, tid)
                    t["rank"] = -1
                    if t["turn_idx"] + 1 < len(t["turns"]):
                        t_off = _pcie_kv(r, kv_b, "d2h", done_t)
                        t["phase"] = "tool"
                        t["tool_start_us"] = done_t
                        t["tool_done_us"] = max(done_t + t["turns"][t["turn_idx"]][2] * 1e3, t_off)
                    else:
                        t["phase"] = "done"
                        sim["done_cnt"] += 1
                        sim["group_done_cnt"][t["gid"]] += 1
            _update_fifo(done_t)
        return fn

    def _migrate(src, dst, tid, start_t):
        t = sim["trajs"][tid]
        kv_b = max(1, t["kv_tok"]) * KV_BYTES_PER_TOK
        _alloc_kv(dst, tid, kv_b)
        t_arr = _async_kv_transfer(src, dst, kv_b, start_t)
        sim["rank_active"][src].remove(tid)
        sim["rank_kv"][src] -= t["kv_tok"]
        _free_kv(src, tid)
        sim["rank_kv"][dst] += t["kv_tok"]
        t["phase"] = "transit"; t["rank"] = -1; t["draft_kv_built"] = False
        sim["in_transit"].append((t_arr, tid, dst))
        return t_arr

    def _switch_role(r, nr, now_us):
        old_r = sim["roles"][r]
        if old_r in ("D", "F") and nr == "P":
            if any(item[2] == r for item in sim["in_transit"]):
                return False
            plan = []
            room = {dr: (MAX_F_CONC if desired[dr] == "F" else MAX_D_CONC) - len(sim["rank_active"][dr]) for dr in range(R)}
            kv_room = {dr: hbm_kv_tokens - sim["rank_kv"][dr] for dr in range(R)}
            for tid in sim["rank_active"][r]:
                t = sim["trajs"][tid]
                cands = [dr for dr in range(R) if dr != r and sim["roles"][dr] in ("D", "F") and desired[dr] in ("D", "F")
                         and room[dr] > 0 and kv_room[dr] >= t["kv_tok"]]
                if not cands:
                    return False
                cands.sort(key=lambda dr: (len(sim["rank_active"][dr]), 0 if dr // NODE == r // NODE else 1, dr))
                plan.append((tid, cands[0])); room[cands[0]] -= 1; kv_room[cands[0]] -= t["kv_tok"]
            end_t = now_us
            for tid, dst in plan:
                end_t = max(end_t, _migrate(r, dst, tid, now_us))
            sim["roles"][r] = nr
            cl.set_rank_stream_t(r, end_t, "compute")
            with cl.on_rank(r, stream="compute", host_t=end_t):
                emu.kernel("kv_reorg", gpu.hbm_copy_us(2 * GIB))
            sim["graphed"][r] = False
            return True
        if old_r == "P" and nr in ("D", "F"):
            sim["roles"][r] = nr
            with cl.on_rank(r, stream="compute", host_t=now_us):
                emu.cpu_task("cuda_graph_capture", GRAPH_CAPTURE_US)
                emu.kernel("kv_reorg", gpu.hbm_copy_us(2 * GIB))
            sim["graphed"][r] = True
            return True
        if old_r in ("D", "F") and nr in ("D", "F"):
            in_f = sum(1 for item in sim["in_transit"] if item[2] == r)
            if nr == "F" and (len(sim["rank_active"][r]) + in_f) > MAX_F_CONC:
                return False
            sim["roles"][r] = nr
            with cl.on_rank(r, stream="compute", host_t=now_us):
                emu.cpu_task("cuda_graph_capture", GRAPH_CAPTURE_US)
                emu.kernel("graph_swap_sync", 50.0, host_us=0.0)
            sim["graphed"][r] = True
            return True
        return False

    now = 0.0
    tried = set()
    for _ev in range(60000):
        _apply_commits(now)
        _admit(now)
        _check_tools(now)
        _deliver_transit(now)
        _update_fifo(now)
        if sim["done_cnt"] >= sim["total_trajs"]:
            break
        if "P" not in desired and (sim["prefill_q"] or any(t["phase"] == "tool" for t in sim["trajs"].values())):
            desired[0] = "P"
        free = [r for r in range(R) if _free_at(r, now) and r not in tried]
        cand = [r for r in free if _runnable(r) or desired[r] != sim["roles"][r] or pending_mig.get(r)]
        if cand:
            r_cur = cand[0]
            tried.add(r_cur)
            cl.set_rank_stream_t(r_cur, now, "compute")
            _t0 = time.perf_counter()
            dec = sched.step(_build_state(now)) or {}
            _dt_us = (time.perf_counter() - _t0) * 1e6
            sched_us = 20.0 if fixed_plan else min(50000.0, max(20.0, _dt_us))
            step_now = now + sched_us
            cl.set_rank_stream_t(r_cur, step_now, "compute")
            new_roles = list(dec.get("roles", desired))
            if len(new_roles) != R or any(x not in ("P", "D", "F") for x in new_roles):
                raise ValueError(f"Invalid roles: {new_roles}")
            if not any(x in ("D", "F") for x in new_roles):
                new_roles[-1] = "D"
            desired = new_roles
            for tid in dec.get("route_fast", []):
                if tid in sim["trajs"]:
                    sim["trajs"][tid]["want_fast"] = True
            pending_mig = {}
            for tid, dst in dec.get("migrate_kv", []):
                t = sim["trajs"].get(tid)
                if t is not None and t["phase"] == "decode" and 0 <= dst < R:
                    pending_mig.setdefault(t["rank"], []).append((tid, int(dst)))

            # role change of THIS (idle) rank
            if desired[r_cur] != sim["roles"][r_cur]:
                _switch_role(r_cur, desired[r_cur], step_now)
            # migrations whose source is THIS (idle) rank
            for tid, dst in pending_mig.pop(r_cur, []):
                t = sim["trajs"][tid]
                if (t["phase"] == "decode" and t["rank"] == r_cur and dst != r_cur and sim["roles"][dst] in ("D", "F")
                        and len(sim["rank_active"][dst]) < (MAX_F_CONC if sim["roles"][dst] == "F" else MAX_D_CONC)
                        and sim["rank_kv"][dst] + t["kv_tok"] <= hbm_kv_tokens):
                    _migrate(r_cur, dst, tid, cl.rank_stream_t(r_cur, "compute"))

            # one step of work on THIS rank, effects committed at completion
            role = sim["roles"][r_cur]
            start = cl.rank_stream_t(r_cur, "compute")
            if start > step_now + 1e-6:
                continue   # rank is busy with the switch / migration it just started
            if role == "P" and sim["prefill_q"]:
                segs_list, done_tids, used_tok, next_q = [], [], 0, []
                reload_end_t = start
                for tid in sim["prefill_q"]:
                    t = sim["trajs"][tid]
                    if used_tok < MAX_PREFILL_TOK:
                        if t["needs_kv_reload"] and t["kv_tok"] > 0:
                            t["needs_kv_reload"] = False
                            reload_end_t = max(reload_end_t, _pcie_kv(r_cur, t["kv_tok"] * KV_BYTES_PER_TOK, "h2d", start))
                        take = min(t["p_rem"], MAX_PREFILL_TOK - used_tok)
                        used_tok += take
                        segs_list.append((0, t["kv_tok"], t["kv_tok"] + take))
                        t["p_rem"] -= take; t["kv_tok"] += take
                        if t["p_rem"] <= 0:
                            done_tids.append(tid); t["phase"] = "prefill"
                        else:
                            next_q.append(tid)
                    else:
                        next_q.append(tid)
                sim["prefill_q"] = next_q
                cl.set_rank_stream_t(r_cur, reload_end_t, "compute")
                with cl.on_rank(r_cur, stream="compute", host_t=reload_end_t):
                    _prefill_step_primitives(segs_list)
                _push(cl.rank_stream_t(r_cur, "compute"), _route_prefilled(done_tids, r_cur))
            elif role in ("D", "F") and sim["rank_active"][r_cur]:
                tids = list(sim["rank_active"][r_cur])
                gen = min(DECODE_CHUNK, min(sim["trajs"][tid]["d_rem"] for tid in tids))
                with cl.on_rank(r_cur, stream="compute", host_t=start):
                    if role == "F":
                        need_draft = [sim["trajs"][tid]["kv_tok"] for tid in tids if not sim["trajs"][tid]["draft_kv_built"]]
                        if need_draft:
                            _draft_kv_build_primitives(need_draft)
                            for tid in tids:
                                sim["trajs"][tid]["draft_kv_built"] = True
                    _decode_step_primitives(len(tids), sim["rank_kv"][r_cur], gen, sim["graphed"][r_cur],
                                            speculative=(role == "F"), spec_accept=spec_accept)
                _push(cl.rank_stream_t(r_cur, "compute"), _decode_commit(r_cur, tids, gen))
            continue

        # nothing to do at `now`: advance to the next event
        nxt = [cl.rank_stream_t(r, "compute") for r in range(R) if cl.rank_stream_t(r, "compute") > now + 1e-6]
        if commits: nxt.append(commits[0][0])
        if sim["arr_idx"] < len(sim["pending_arr"]): nxt.append(sim["pending_arr"][sim["arr_idx"]]["arr_us"])
        nxt += [t["tool_done_us"] for t in sim["trajs"].values() if t["phase"] == "tool"]
        nxt += [item[0] for item in sim["in_transit"]]
        nxt = [x for x in nxt if x > now + 1e-6]
        if not nxt:
            break
        now = min(nxt)
        tried = set()

    for r in range(R):
        with cl.on_rank(r, stream="compute"):
            emu.free(weight_handles[r])
            emu.cuda.synchronize()

    if sim["done_cnt"] < sim["total_trajs"]:
        raise RuntimeError(f"Incomplete rollout: {sim['done_cnt']}/{sim['total_trajs']}")

    prof = cl.profile()
    makespan_ms = max([cl.rank_stream_t(r, "compute") for r in range(R)] + [now]) / 1e3
    fifo_ms = [float(x if x is not None else makespan_ms * 1e3) / 1e3 for x in sim["fifo_release_us"]]
    metric_ms = 0.5 * makespan_ms + 0.5 * float(np.mean(fifo_ms))
    return metric_ms, prof
