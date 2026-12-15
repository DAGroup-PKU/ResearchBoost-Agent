"""Step-by-step ablation of the Forge V2.0 paper optimizations (paper_specs/*.md) on all 3 tasks.

Evaluates each incremental paper mechanism cleanly across public (seed=0) AND hidden seeds (7141, 52903).
"""
import importlib.util
import json
import sys
import types
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
SEEDS = (0, 7141, 52903)


def _load_task(task_name):
    for m in list(sys.modules):
        if m in ("emu", "gpu", "net", "hw_profile", "task"):
            sys.modules.pop(m, None)
    pkg, tdir = str(ROOT / "pkg"), str(ROOT / "tasks" / task_name)
    sys.path[:0] = [pkg, tdir]
    import task  # noqa: E402
    return task, (pkg, tdir)


def _cleanup_path(paths):
    sys.path = [p for p in sys.path if p not in paths]


def _eval_sol(task_mod, sol_obj, seeds=SEEDS):
    out = {}
    for s in seeds:
        rows = []
        for c in task_mod.cases(s):
            ms, _ = task_mod.run(sol_obj, c)
            rows.append((c["name"], float(ms)))
        out[s] = rows
    return out


# ==============================================================================
# 1. pd_switch Paper Ablations (paper_specs/pd_switch.md)
#    Mechanism 1: Closed-system forecasting (active turns, tool_rem, est_d)
#    Mechanism 2: Cost-model-driven proactive P/D switching over lookahead window
#    Mechanism 3: Fast-lane routing of stragglers (last-unfinished + FIFO-head + forecast)
# ==============================================================================
def make_pd_paper(use_forecast_switch=False, use_fast_lane=False):
    class Scheduler:
        def __init__(self, n_ranks, node_size, max_d_conc, max_f_conc, hbm_kv_tokens):
            self.R = n_ranks
            self.node_size = max(1, node_size)
            self.max_d = max_d_conc
            self.max_f = max_f_conc
            self.hbm_kv = hbm_kv_tokens
            self.last_switch_ms = [-1e9] * n_ranks
            self.init_done = False

        def step(self, state):
            now_ms = state["now_ms"]
            roles = list(state["roles"])
            conc = list(state["rank_conc"])
            kv = list(state["rank_kv"])
            pf_tok = state["prefill_q_tokens"]
            fifo_head = state["fifo_head"]
            active = state["active"]

            # --- Paper Mech 3 (static part): dedicate 2 speculative F ranks (1/node) when fast lane enabled ---
            if use_fast_lane and not self.init_done:
                self.init_done = True
                for node in range(self.R // self.node_size):
                    f_r = node * self.node_size + self.node_size - 1
                    if roles[f_r] == "D" and conc[f_r] <= self.max_f:
                        roles[f_r] = "F"
                        self.last_switch_ms[f_r] = now_ms

            # --- Paper Mech 1 & 2: Closed-system forecasting + cost-model proactive P/D(/F) switching ---
            if use_forecast_switch:
                LOOKAHEAD_MS = 250.0
                # Estimate upcoming prefill & decode demand over LOOKAHEAD_MS from ALL active trajectories!
                proj_pf_tok = float(pf_tok)
                proj_dec_trajs = float(sum(conc))
                for t in active:
                    ph = t["phase"]
                    if ph == "tool":
                        if t["tool_rem_ms"] <= LOOKAHEAD_MS:
                            proj_pf_tok += 1024.0   # next turn reprefill arriving within lookahead
                            proj_dec_trajs += 0.6
                    elif ph == "prefill_q":
                        proj_dec_trajs += 1.0
                    elif ph == "decode":
                        # If current decode finishes soon and more turns remain, a tool->reprefill arrives
                        est_dec_ms = t["est_d_rem"] * 1.4
                        if t["est_turns_left"] > 1.0 and (est_dec_ms + t["est_tool_ms"]) <= LOOKAHEAD_MS:
                            proj_pf_tok += 1024.0

                # Calibrated online cost model over LOOKAHEAD_MS:
                # Prefill throughput: ~60 tok/ms per P rank; Decode rate: ~28 ms/quantum per active traj / n_df.
                # Switch cost: ~10 ms (graph capture + reorg) + KV drain if non-empty.
                n_p = sum(1 for x in roles if x == "P")
                tot_dec = sum(conc)
                best_p = n_p
                best_cost = float("inf")
                for cand_p in range(1, min(4, self.R - 3) + 1):
                    cand_df = self.R - cand_p
                    pf_time = proj_pf_tok / (cand_p * 60.0)
                    dec_time = (proj_dec_trajs * 28.0) / max(1, cand_df)
                    sw_cost = abs(cand_p - n_p) * 15.0
                    tot = max(pf_time, dec_time) + sw_cost + (12.0 if cand_p != n_p else 0.0)
                    if tot < best_cost:
                        best_cost = tot
                        best_p = cand_p
                # Only shrink P below 2 once prefill queue + near-term lookahead is genuinely small
                if best_p < 2 and proj_pf_tok > 3000.0:
                    best_p = 2

                if n_p < best_p:
                    cands = [r for r in range(self.R) if roles[r] in ("D", "F") and conc[r] == 0 and now_ms - self.last_switch_ms[r] >= 50.0]
                    cands.sort(key=lambda r: (0 if roles[r] == "D" else 1, kv[r], r))
                    for r in cands[: best_p - n_p]:
                        roles[r] = "P"
                        self.last_switch_ms[r] = now_ms
                        n_p += 1
                elif n_p > best_p:
                    cands = [r for r in range(self.R) if roles[r] == "P" and now_ms - self.last_switch_ms[r] >= 50.0]
                    cands.sort(key=lambda r: (0 if r % self.node_size != 0 else 1, -r))
                    for r in cands[: n_p - best_p]:
                        roles[r] = "F" if use_fast_lane else "D"
                        self.last_switch_ms[r] = now_ms
                        n_p -= 1

                # Keep bulk D rank(s) for non-critical trajectories when decode load is non-trivial
                if use_fast_lane:
                    min_d = 2 if tot_dec > (self.R - n_p) * 2 else (1 if tot_dec > 4 else 0)
                    n_d = sum(1 for x in roles if x == "D")
                    if n_d > min_d:
                        d_cands = [r for r in range(self.R) if roles[r] == "D" and conc[r] <= self.max_f and now_ms - self.last_switch_ms[r] >= 40.0]
                        d_cands.sort(key=lambda r: (conc[r], kv[r]))
                        for r in d_cands[: n_d - min_d]:
                            roles[r] = "F"
                            self.last_switch_ms[r] = now_ms
                            n_d -= 1

            # --- Paper Mech 3: Fast-lane priority routing & migration of stragglers ---
            route_fast = []
            migrate_kv = []
            if use_fast_lane:
                # Priority: (1) last unfinished trajectory of a group, (2) FIFO-head blocker, (3) forecast remaining work
                def straggler_key(t):
                    is_last = 1 if t["group_rem"] == 1 else 0
                    is_head = 1 if t["gid"] <= fifo_head else 0
                    near_head = 1 if t["gid"] <= fifo_head + 2 else 0
                    est_rem = t["est_d_rem"] + max(0.0, t["est_turns_left"] - 1.0) * (t["est_d"] + 0.5 * t["est_tool_ms"])
                    return (is_head and is_last, is_head, is_last, near_head, est_rem)

                for t in active:
                    if t["phase"] in ("prefill_q", "tool"):
                        est_rem = t["est_d_rem"] + max(0.0, t["est_turns_left"] - 1.0) * t["est_d"]
                        if t["gid"] <= fifo_head + 1 or t["group_rem"] == 1 or est_rem >= 180.0:
                            route_fast.append(t["tid"])

                f_cands = [r for r in range(self.R) if roles[r] == "F" and conc[r] < self.max_f]
                if f_cands:
                    dec_on_d = [
                        t for t in active
                        if t["phase"] == "decode" and 0 <= t["rank"] < self.R and roles[t["rank"]] == "D"
                        and t["est_d_rem"] >= 48.0
                    ]
                    dec_on_d.sort(key=straggler_key, reverse=True)
                    for t in dec_on_d:
                        src = t["rank"]
                        avail = [dr for dr in f_cands if conc[dr] < self.max_f and kv[dr] + t["kv_tok"] <= self.hbm_kv]
                        if not avail:
                            break
                        avail.sort(key=lambda dr: (conc[dr], 0 if dr // self.node_size == src // self.node_size else 1, kv[dr]))
                        dst = avail[0]
                        migrate_kv.append((t["tid"], dst))
                        conc[dst] += 1
                        kv[dst] += t["kv_tok"]

            return {"roles": roles, "route_fast": route_fast, "migrate_kv": migrate_kv}

    m = types.SimpleNamespace(Scheduler=Scheduler)
    return m


# ==============================================================================
# 2. rollout_eplb Paper Ablations (paper_specs/rollout_eplb.md)
#    Mechanism 1: Expert Shuffle before each training step (cross-node + intra-node)
#    Mechanism 2: On-the-fly intra-node Expert Replication in reusable buffer
# ==============================================================================
def make_eplb_paper(use_shuffle=False, use_replica=False):
    EXPERT_BYTES = 128 * (2**20)

    def before_train(counts, owner, spare_bytes, node_size):
        R, L, E = counts.shape
        num_nodes = R // node_size
        ow = owner.copy()
        base_slots = (L * E) // R
        spare_slots = int(spare_bytes // EXPERT_BYTES)
        rep_reserve = min(4, spare_slots // 2) if use_replica else 0
        max_perm = base_slots + max(0, spare_slots - rep_reserve)
        perm_cnt = np.bincount(ow.ravel(), minlength=R).astype(np.int32)
        recv_cnt = np.zeros(R, dtype=np.int32)

        if use_shuffle:
            # 1a. Cross-node affinity shuffle (respecting 3x optimizer-state transient HBM & shuffle cost!)
            if num_nodes > 1:
                x_out = np.zeros(R, dtype=np.int32)
                x_in = np.zeros(R, dtype=np.int32)
                for l in range(L):
                    node_tok = np.array([counts[n * node_size:(n + 1) * node_size, l].sum(axis=0) for n in range(num_nodes)])
                    exp_tot = counts[:, l].sum(axis=0)
                    for e in np.argsort(-exp_tot)[:4]:
                        e = int(e)
                        src_r = int(ow[l, e])
                        src_n = src_r // node_size
                        best_n = int(np.argmax(node_tok[:, e]))
                        # Only pay 3x optimizer-state cross-node shuffle if net cross-node reduction exceeds 3x move cost
                        if best_n == src_n or (node_tok[best_n, e] - node_tok[src_n, e]) < max(12000.0, 0.70 * node_tok[src_n, e]):
                            continue
                        if x_out[src_r] >= 1:
                            continue
                        dst_ranks = [
                            r for r in range(best_n * node_size, (best_n + 1) * node_size)
                            if x_in[r] < 1 and perm_cnt[r] < max_perm and (perm_cnt[r] + 3 * (recv_cnt[r] + 1)) <= base_slots + spare_slots
                        ]
                        if not dst_ranks:
                            continue
                        dst_r = min(dst_ranks, key=lambda r: float(exp_tot[ow[l] == r].sum()))
                        ow[l, e] = dst_r
                        perm_cnt[src_r] -= 1; perm_cnt[dst_r] += 1; recv_cnt[dst_r] += 1
                        x_out[src_r] += 1; x_in[dst_r] += 1

            # 1b. Intra-node load-balance shuffle (cost-gated for 3x optimizer state transfer)
            for l in range(L):
                exp_tot = counts[:, l].sum(axis=0)
                for n in range(num_nodes):
                    n_ranks = list(range(n * node_size, (n + 1) * node_size))
                    for _ in range(1):
                        loads = {r: float(exp_tot[ow[l] == r].sum()) for r in n_ranks}
                        hot_r = max(n_ranks, key=lambda r: loads[r])
                        cold_r = min(n_ranks, key=lambda r: loads[r])
                        if hot_r == cold_r or loads[hot_r] < 1.80 * max(1.0, loads[cold_r]):
                            break
                        if perm_cnt[cold_r] >= max_perm or (perm_cnt[cold_r] + 3 * (recv_cnt[cold_r] + 1)) > base_slots + spare_slots:
                            break
                        cands = np.nonzero(ow[l] == hot_r)[0]
                        best_e, best_gap = None, loads[hot_r] - loads[cold_r]
                        for e in cands:
                            w = float(exp_tot[e])
                            if w <= 0:
                                continue
                            ng = abs((loads[hot_r] - w) - (loads[cold_r] + w))
                            if ng < best_gap * 0.65:
                                best_gap, best_e = ng, int(e)
                        if best_e is None:
                            break
                        ow[l, best_e] = cold_r
                        perm_cnt[hot_r] -= 1; perm_cnt[cold_r] += 1; recv_cnt[cold_r] += 1

        replicas = [{} for _ in range(L)]
        if use_replica:
            # Spec-compliant intra-node replication: replicate hottest experts across node peers up to double-buffer slots
            free_rep_slots = np.maximum(0, (base_slots + spare_slots - perm_cnt) // 2)
            for l in range(L):
                lr = {}
                exp_tot = counts[:, l].sum(axis=0).astype(np.float64)
                mean_e = float(exp_tot.sum()) / E
                used_r = np.zeros(R, dtype=np.int32)
                for e in np.argsort(-exp_tot):
                    e = int(e)
                    if exp_tot[e] < 1.8 * mean_e:
                        break
                    ow_e = int(ow[l, e])
                    n = ow_e // node_size
                    n_ranks = list(range(n * node_size, (n + 1) * node_size))
                    peers = [r for r in n_ranks if r != ow_e and used_r[r] < free_rep_slots[r]]
                    if peers:
                        lr[e] = peers
                        for pr in peers:
                            used_r[pr] += 1
                replicas[l] = lr

        return {"owner": ow, "replicas": replicas}

    return types.SimpleNamespace(before_train=before_train)


# ==============================================================================
# 3. mopd_delta Paper Ablations (paper_specs/mopd_delta.md)
#    Mechanism 1+4: Pre-staging deltas into host DRAM pool + Delta-based switching
#    Mechanism 2:   Normal mode (amortize switch: only switch if cand queue >> resident queue)
#    Mechanism 3:   Blocking mode (preemptively switch to FIFO-head blocker regardless of queue depth)
#    + Async HBM Prefetch (hardware-primitive overlap on io_stream)
# ==============================================================================
def make_mopd_paper(use_prestage_delta=False, use_normal_amortize=False, use_blocking_fifo=False, use_prefetch=False):
    class ExpertScheduler:
        def __init__(self, n_ranks, node_size, n_experts, k_hbm, k_dram, expert_bytes, delta_bytes):
            self.R = n_ranks
            self.node_size = max(1, node_size)
            self.n_nodes = max(1, n_ranks // self.node_size)
            self.E = n_experts
            self.k_hbm = k_hbm
            self.k_dram = k_dram
            self.seen = [0] * n_experts
            self.node_ssd_busy_until = [0.0] * self.n_nodes

        def step(self, state):
            now_ms = state["now_ms"]
            r_cur = state.get("active_rank", 0)
            node_cur = r_cur // self.node_size
            q = list(state["queue_lens"])
            fifo_head = state["fifo_head_experts"]
            hbm = state["hbm"]
            dram_ready = [set(d) for d in state["dram"]]
            dram_inflight = [set(d) for d in state["dram_inflight"]]
            d_bytes = state.get("delta_bytes", [1] * self.E)

            # Pure M0 baseline: exact match to tasks/mopd_delta/solution.py
            if not (use_prestage_delta or use_normal_amortize or use_blocking_fifo or use_prefetch):
                targets = [hbm[i][-1] for i in range(self.R)]
                cur = hbm[r_cur][-1]
                targets[r_cur] = cur if q[cur] > 0 else max(range(self.E), key=lambda e: q[e])
                return {"targets": targets, "stage_dram": [[] for _ in range(self.R)], "prefetch_hbm": [None] * self.R}

            for e in range(self.E):
                if q[e] > 0:
                    self.seen[e] += 1

            node_dram_ready = [set().union(*(dram_ready[i] for i in range(n * self.node_size, (n + 1) * self.node_size)))
                               for n in range(self.n_nodes)]
            node_dram_any = [set().union(*(dram_ready[i] | dram_inflight[i] for i in range(n * self.node_size, (n + 1) * self.node_size)))
                             for n in range(self.n_nodes)]
            node_hbm = [set().union(*(set(hbm[i]) for i in range(n * self.node_size, (n + 1) * self.node_size)))
                        for n in range(self.n_nodes)]
            all_dram_ready = set().union(*dram_ready)
            all_dram_any = set().union(*node_dram_any)

            targets = [hbm[i][-1] for i in range(self.R)]
            queued = [e for e in range(self.E) if q[e] > 0]
            chosen = hbm[r_cur][-1]

            if queued:
                # Resident HBM experts on r_cur (both slots!)
                res_queued = [e for e in hbm[r_cur] if q[e] > 0]
                best_res = max(res_queued, key=lambda e: (1 if (use_blocking_fifo and e in fifo_head) else 0, q[e])) if res_queued else None

                # Blocking mode (Mech 3): FIFO-head stalled -> preemptively switch to FIFO-head blocker!
                fh_queued = [e for e in fifo_head if q[e] > 0]
                if use_blocking_fifo and fh_queued:
                    if best_res is not None and best_res in fifo_head:
                        chosen = best_res
                    else:
                        def fh_key(e):
                            t = (4 if e in node_dram_ready[node_cur] else (3 if e in all_dram_ready else (2 if e in node_dram_any[node_cur] else (1 if e in node_hbm[node_cur] else 0)))) if use_prestage_delta else 0
                            return (t, fifo_head[e], q[e], -d_bytes[e])
                        chosen = max(fh_queued, key=fh_key)
                else:
                    def cand_key(e):
                        if use_prestage_delta:
                            t = 5 if e in hbm[r_cur] else (4 if e in node_dram_ready[node_cur] else (3 if e in all_dram_ready else (2 if e in node_dram_any[node_cur] else (1 if e in node_hbm[node_cur] else 0))))
                        else:
                            t = 1 if e in hbm[r_cur] else 0
                        return (t, q[e], -d_bytes[e])

                    best_cand = max(queued, key=cand_key)
                    if best_res is not None:
                        if use_normal_amortize:
                            # Normal mode (Mech 2): stay on resident HBM unless candidate queue >> resident AND cheap delta switch
                            if q[best_cand] >= max(q[best_res] * 2 + 2, 6) and (use_prestage_delta and best_cand in all_dram_ready):
                                chosen = best_cand
                            else:
                                chosen = best_res
                        else:
                            # Without normal-mode amortization, greedy longest-queue may switch even when resident has work
                            chosen = best_res if (best_res == hbm[r_cur][-1] and q[best_cand] <= q[best_res] + 1) else best_cand
                    else:
                        chosen = best_cand
                targets[r_cur] = chosen

            # Track approximate foreground SSD busy window so background pre-staging never clogs demand reads!
            chosen_is_cold = (chosen in queued and chosen not in hbm[r_cur] and chosen not in all_dram_ready and chosen not in node_dram_any[node_cur] and chosen not in node_hbm[node_cur])
            if chosen_is_cold:
                est_ssd_ms = d_bytes[chosen] / (26.0e6)
                self.node_ssd_busy_until[node_cur] = max(now_ms, self.node_ssd_busy_until[node_cur]) + est_ssd_ms

            # Pre-staging (Mech 1): stage hot/queued deltas ONLY when node SSD is idle!
            stage_dram = [[] for _ in range(self.R)]
            if use_prestage_delta:
                for n in range(self.n_nodes):
                    if now_ms < self.node_ssd_busy_until[n] - 1.0:
                        continue
                    n_ranks = list(range(n * self.node_size, (n + 1) * self.node_size))
                    if sum(len(dram_inflight[i]) for i in n_ranks) >= 1:
                        continue
                    cands = [e for e in queued if e != chosen and e not in all_dram_any and e not in node_hbm[n]]
                    if not cands:
                        cands = [e for e in range(self.E) if e not in all_dram_any and self.seen[e] >= 3]
                    if not cands:
                        continue
                    cands.sort(key=lambda e: (1 if (use_blocking_fifo and e in fifo_head) else 0, q[e], self.seen[e], -d_bytes[e]), reverse=True)
                    pick = cands[0]
                    dst_r = min(n_ranks, key=lambda i: len(dram_ready[i]) + len(dram_inflight[i]))
                    if len(dram_ready[dst_r]) + len(dram_inflight[dst_r]) < self.k_dram:
                        stage_dram[dst_r].append(pick)
                        all_dram_any.add(pick)
                        self.node_ssd_busy_until[n] = now_ms + d_bytes[pick] / (26.0e6)

            # Async HBM prefetch overlap: ONLY prefetch if empty slot or cold victim, and candidate is local DRAM + high demand
            prefetch_hbm = [None] * self.R
            if use_prefetch and self.k_hbm >= 2:
                victims = [x for x in hbm[r_cur] if x != chosen]
                can_pf = len(hbm[r_cur]) < self.k_hbm or (victims and q[victims[0]] == 0 and self.seen[victims[0]] <= 3)
                if can_pf:
                    pf_cands = [e for e in queued if e != chosen and e not in hbm[r_cur] and e in node_dram_ready[node_cur]
                                and (q[e] >= 3 or (use_blocking_fifo and e in fifo_head))]
                    if pf_cands:
                        pf_cands.sort(key=lambda e: (1 if (use_blocking_fifo and e in fifo_head) else 0, q[e], -d_bytes[e]), reverse=True)
                        prefetch_hbm[r_cur] = pf_cands[0]

            return {"targets": targets, "stage_dram": stage_dram, "prefetch_hbm": prefetch_hbm}

    return types.SimpleNamespace(ExpertScheduler=ExpertScheduler)


def summarize(name, base_res, res):
    pub_sp = [b / v for (_, b), (_, v) in zip(base_res[0], res[0])]
    hid_sp = []
    for s in (7141, 52903):
        hid_sp += [b / v for (_, b), (_, v) in zip(base_res[s], res[s])]
    g_pub = float(np.exp(np.mean(np.log(pub_sp))))
    g_hid = float(np.exp(np.mean(np.log(hid_sp))))
    pub_sum = sum(v for _, v in res[0])
    hid_sum = sum(v for s in (7141, 52903) for _, v in res[s]) / 2.0
    print(f"  {name:34s} | pub_sum={pub_sum:8.1f}ms ({g_pub:.3f}x) | hid_sum={hid_sum:8.1f}ms ({g_hid:.3f}x)")
    return {"pub_sum_ms": pub_sum, "pub_gmean": g_pub, "hid_sum_ms": hid_sum, "hid_gmean": g_hid}


def main():
    report = {}

    # --- 1. pd_switch ---
    print("\n================ 1. pd_switch (Forge V2.0 Paper Ablation) ================")
    t_pd, paths = _load_task("pd_switch")
    try:
        variants = [
            ("P0: Baseline (static 1P+3D/node)", make_pd_paper(False, False)),
            ("P1: +Fast-Lane Straggler Only", make_pd_paper(False, True)),
            ("P2: +Forecast Proactive P/D Only", make_pd_paper(True, False)),
            ("P3: Paper Full (Forecast+P/D+Fast)", make_pd_paper(True, True)),
        ]
        base = _eval_sol(t_pd, variants[0][1])
        report["pd_switch"] = {}
        for nm, sol in variants:
            res = base if nm.startswith("P0") else _eval_sol(t_pd, sol)
            report["pd_switch"][nm] = summarize(nm, base, res)
    finally:
        _cleanup_path(paths)

    # --- 2. rollout_eplb ---
    print("\n================ 2. rollout_eplb (Forge V2.0 Paper Ablation) ================")
    t_re, paths = _load_task("rollout_eplb")
    try:
        variants = [
            ("R0: Baseline (static uniform)", make_eplb_paper(False, False)),
            ("R1: +Expert Shuffle Only", make_eplb_paper(True, False)),
            ("R2: +Intra-node Replica Only", make_eplb_paper(False, True)),
            ("R3: Paper Full (Shuffle+Replica)", make_eplb_paper(True, True)),
        ]
        base = _eval_sol(t_re, variants[0][1])
        report["rollout_eplb"] = {}
        for nm, sol in variants:
            res = base if nm.startswith("R0") else _eval_sol(t_re, sol)
            report["rollout_eplb"][nm] = summarize(nm, base, res)
    finally:
        _cleanup_path(paths)

    # --- 3. mopd_delta ---
    print("\n================ 3. mopd_delta (Forge V2.0 Paper Ablation) ================")
    t_md, paths = _load_task("mopd_delta")
    try:
        variants = [
            ("M0: Baseline (greedy no-stage)", make_mopd_paper(False, False, False, False)),
            ("M1: +Pre-stage + Delta Switch", make_mopd_paper(True, False, False, False)),
            ("M2: +Normal Mode Amortization", make_mopd_paper(True, True, False, False)),
            ("M3: +Blocking FIFO-Head Mode", make_mopd_paper(True, True, True, False)),
            ("M4: Paper Full + Async Prefetch", make_mopd_paper(True, True, True, True)),
        ]
        base = _eval_sol(t_md, variants[0][1])
        report["mopd_delta"] = {}
        for nm, sol in variants:
            res = base if nm.startswith("M0") else _eval_sol(t_md, sol)
            report["mopd_delta"][nm] = summarize(nm, base, res)
    finally:
        _cleanup_path(paths)

    out_p = ROOT / "results" / "forge_v2_paper_ablation.json"
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(report, indent=2))
    print(f"\nSaved ablation report to {out_p}")


if __name__ == "__main__":
    main()
