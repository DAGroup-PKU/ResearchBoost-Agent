"""rollout_eplb (v6): Physically-realistic Co-located RL Rollout + Training EPLB (训推一体).

Key physical fidelity improvements in v6:
  1. Real CPU planner wall-time charging (sol.before_train / before_rollout_chunk measured & charged).
  2. Permanent expert shuffle moves full training state (SHUFFLE_STATE_MULT = 3: bf16 weights + fp32 master/opt)
     for both network bytes and transient HBM check; on-the-fly intra-node replicas copy bf16 weights only (1x).
  3. 2-stage rail-forwarded DeepEP-style All-to-All (NIC rail RDMA + NVLink fan-out), calibrated realistic
     hotspot skew (3-5x max/mean), realistic rollout share + dense QKV/O + DP grad all-reduce + Adam step.
  4. Backward reuses Layer L-1's already-resident forward replica buffer (no artificial L-1 re-prefetch quirk)
     and accounts for replica gradient buffers.
"""
import os
import time
import numpy as np

import emu
import gpu
import net

R, NODE, L, E = 8, 4, 12, 64
WALL_S = 60
GIB = 2**30
MIB = 2**20
EXPERT_BYTES = 128 * MIB        # 128 MiB per expert per layer (bf16 weights)
SHUFFLE_STATE_MULT = 3          # permanent move migrates bf16 weights + fp32 master/opt state (384 MiB/expert)
ACT_BYTES_PER_LAYER = 192 * MIB # saved activations per layer during Fwd (freed in Bwd)
HBM_CAP = 140 * GIB
BASE_HBM = 120 * GIB            # non-expert weights + optimizer + KV cache
N_STEPS = 3
K_CHUNKS = 3                    # partial rollout decode chunks per RL step
ROLLOUT_DECODE_STEPS = 4        # decode iterations per rollout chunk
COMPILED_HOST_OP_US = 15.0      # realistic C++/CUDA-graph kernel dispatch host overhead (us)


def _fa3_fwd_1l_us(seq_len):
    a = gpu._blocks((0, 0, int(seq_len)), 128, 128)
    w = 32.0 / 132.0
    return max(0.0, float(np.dot(gpu.C["fa3"]["fwd"], [1.0, w * a[0], w * a[1], w * a[2]])))


def _fa3_bwd_1l_us(seq_len):
    fb = gpu.attention_us([(0, 0, int(seq_len))])
    return max(0.0, fb - _fa3_fwd_1l_us(seq_len))


def _gen_workload(seed, skew, cross_bias, drift):
    rng = np.random.default_rng(seed)
    steps = []
    hot_centers = rng.integers(0, E, size=(L, 3))
    for st in range(N_STEPS):
        if st > 0 and drift > 0:
            mask = rng.random((L, 3)) < drift
            hot_centers = np.where(mask, rng.integers(0, E, size=(L, 3)), hot_centers)
        chunks = []
        for ch in range(K_CHUNKS):
            counts = np.zeros((R, L, E), dtype=np.int32)
            for l in range(L):
                base_p = np.ones(E, dtype=np.float64)
                for h_e in hot_centers[l]:
                    base_p[h_e] += skew * (1.0 + 0.30 * ch)
                base_p /= base_p.sum()
                for r in range(R):
                    p = base_p.copy()
                    if cross_bias > 0:
                        other_node = 1 - (r // NODE)
                        s_e = other_node * (E // 2)
                        p[s_e : s_e + E // 2] *= (1.0 + cross_bias)
                        p /= p.sum()
                    tok_per_rank = int(rng.integers(640, 960))
                    counts[r, l] = rng.multinomial(tok_per_rank, p)
            chunks.append(counts)
        # Realistic RL training step (e.g. 4 grad-accum microbatches over collected rollout trajectories)
        train_counts = sum(chunks) * 8
        steps.append({"chunks": chunks, "train": train_counts})
    return steps


def cases(seed=0):
    rng = np.random.default_rng(seed + 303)
    cfgs = [
        ("hot_skew_xnode",  7.0, 0.45, 0.4),
        ("hotspot_only",    9.0, 0.00, 0.3),
        ("shifting_drift",  6.0, 0.35, 0.8),
        ("moderate_skew",   5.0, 0.50, 0.5),
    ]
    out = []
    for nm, sk, cb, dr in cfgs:
        s = int(rng.integers(1, 10**9))
        if seed == 0:
            sk_eff, cb_eff, dr_eff = sk, cb, dr
        else:
            sk_eff = float(rng.uniform(4.5, 10.0))
            cb_eff = float(rng.uniform(0.0, 0.55))
            dr_eff = float(rng.uniform(0.25, 0.85))
        out.append({
            "name": nm,
            "seed": s,
            "spare_gib": 6.0,   # spare HBM per GPU for shuffle transient + double-buffered temp replicas
            "steps": _gen_workload(s, sk_eff, cb_eff, dr_eff),
        })
    return out


def _a2a_rail_us(S, node_size=NODE, lat_us=None):
    """2-stage rail-forwarded All-to-All: cross-node RDMA along same-rail peers + intra-node NVLink fan-out."""
    S = np.asarray(S, dtype=np.float64)
    r_n = len(S)
    b_nic = 25000.0
    s_rail = np.zeros((r_n, r_n), dtype=np.float64)
    s_intra = np.zeros((r_n, r_n), dtype=np.float64)
    for src in range(r_n):
        sn = src // node_size
        for dst in range(r_n):
            val = S[src, dst]
            if val <= 0.0:
                continue
            dn = dst // node_size
            if sn == dn:
                s_intra[src, dst] += val
            else:
                peer = dn * node_size + (src % node_size)
                s_rail[src, peer] += val
                s_intra[peer, dst] += val
    if s_rail.sum() <= 0.0:
        return gpu.a2a_xnode_us(s_intra, node_size=node_size, lat_us=lat_us)
    rail_t = np.maximum(s_rail.sum(axis=1), s_rail.sum(axis=0)) / b_nic + 30.7
    intra_t = np.asarray(gpu.a2a_xnode_us(s_intra, node_size=node_size, lat_us=lat_us), dtype=np.float64)
    return (np.maximum(rail_t, intra_t) + 0.35 * np.minimum(rail_t, intra_t)).tolist()


def _route_tokens(rows_e, owner_l, replicas_l, me):
    send_to_rank = np.zeros(R, dtype=np.float64)
    send_exp_to_rank = [{} for _ in range(R)]
    for e in range(E):
        cnt = int(rows_e[e])
        if cnt <= 0:
            continue
        ow = int(owner_l[e])
        reps = replicas_l.get(e, [])
        pool = [ow] + [pr for pr in reps if pr != ow]
        if len(pool) == 1:
            dst = pool[0]
            send_to_rank[dst] += cnt
            send_exp_to_rank[dst][e] = send_exp_to_rank[dst].get(e, 0) + cnt
        else:
            local_pool = [p for p in pool if p // NODE == me // NODE]
            use_pool = local_pool if local_pool else pool
            base = cnt // len(use_pool)
            rem = cnt % len(use_pool)
            for idx, dst in enumerate(use_pool):
                c = base + (1 if idx < rem else 0)
                if c > 0:
                    send_to_rank[dst] += c
                    send_exp_to_rank[dst][e] = send_exp_to_rank[dst].get(e, 0) + c
    return send_to_rank, send_exp_to_rank


def _sort_us(m_cfg, recv_tot, max_e_tok, wire):
    s = m_cfg["sort"]
    tot_mb = 2.0 * recv_tot * wire / 1e6
    mx_mb = max_e_tok * wire / 1e6
    gx, gy = s["gx"], s["gy"]
    g = float(np.interp(mx_mb, gx, gy)) if mx_mb <= gx[-1] else gy[-1] + (mx_mb - gx[-1]) * (gy[-1] - gy[-2]) / (gx[-1] - gx[-2])
    return max(s["bw"][0] + s["bw"][1] * tot_mb, g, 0.0)


def run(sol, case):
    net_us, net_cost = net.make(NODE)
    m_cfg = gpu.C["moe_train"]["B"]
    wire = 2 * m_cfg["H"]
    lat = m_cfg["a2a"]["lat_us"]
    spare_bytes = int(case["spare_gib"] * GIB)
    # Total capacity = base + permanent uniform experts + L layers of saved activations + spare_bytes
    cap_bytes = BASE_HBM + L * (E // R) * EXPERT_BYTES + L * ACT_BYTES_PER_LAYER + spare_bytes

    def a2a_fn(S, lat_us=None):
        return _a2a_rail_us(S, node_size=NODE, lat_us=lat_us)

    fixed_plan = bool(os.environ.get("EMU_FIXED_PLAN_US"))
    init_owner = np.tile(np.arange(E, dtype=np.int32) // (E // R), (L, 1))
    shared = {"owner": init_owner.copy(), "plan": None, "plan_us": 300.0}

    def main():
        me = emu.rank()
        base_h = emu.alloc(BASE_HBM, "base_kv_opt")
        perm_h = emu.alloc(int((shared["owner"] == me).sum()) * EXPERT_BYTES, "perm_experts")
        comm_stream = emu.cuda.Stream()

        def _do_shuffle(old_ow, new_ow, tag):
            nonlocal perm_h
            shuf_sb = [0.0] * R
            recv_cnt = 0
            move_bytes = EXPERT_BYTES * SHUFFLE_STATE_MULT
            for l in range(L):
                for e in range(E):
                    if old_ow[l, e] == me and new_ow[l, e] != me:
                        shuf_sb[int(new_ow[l, e])] += move_bytes
                    elif old_ow[l, e] != me and new_ow[l, e] == me:
                        recv_cnt += 1
            if recv_cnt > 0:
                # Strict physical transient HBM check: incoming weights + optimizer state before freeing old ones!
                emu.transient(recv_cnt * move_bytes, f"{tag}_recv_transient")
            if any(shuf_sb) or int((old_ow != new_ow).sum()) > 0:
                emu.dist.all_to_all([0] * R, shuf_sb, tag)
            emu.free(perm_h)
            perm_h = emu.alloc(int((new_ow == me).sum()) * EXPERT_BYTES, "perm_experts")
            if me == 0:
                shared["owner"] = new_ow.copy()
            emu.dist.barrier()

        def _prefetch_layer_replicas(l_idx, ow_l, reps_l, slot_free_ev, slot_handle):
            """Issue intra-node NVLink replica streaming on comm_stream AFTER waiting for slot reuse safety,
            and record a hardware buffer-write on slot_handle (engine raises BufferHazardError on race!)."""
            if not reps_l:
                return None
            with emu.cuda.stream(comm_stream):
                if slot_free_ev is not None:
                    slot_free_ev.wait()
                p2p_w = []
                is_recv_rank = False
                # All copies of this layer are posted together and share each GPU's NVLink egress / ingress:
                # a flow runs at 1/k of the link where k = number of concurrent copies on its busier endpoint.
                out_deg, in_deg = [0] * R, [0] * R
                for e, peers in reps_l.items():
                    for pr in peers:
                        out_deg[int(ow_l[e])] += 1; in_deg[int(pr)] += 1
                for e, peers in sorted(reps_l.items()):
                    ow_e = int(ow_l[e])
                    for pr in peers:
                        share = max(out_deg[ow_e], in_deg[int(pr)], 1)
                        if me == ow_e:
                            p2p_w.append(emu.dist.isend(np.zeros(1, dtype=np.float32), pr, nbytes=EXPERT_BYTES * share))
                        elif me == pr:
                            p2p_w.append(emu.dist.irecv(np.zeros(1, dtype=np.float32), ow_e, nbytes=EXPERT_BYTES * share))
                            is_recv_rank = True
                for w in p2p_w:
                    w.wait()
                    if is_recv_rank and slot_handle is not None and w.kind == "irecv":
                        emu.buf_use(slot_handle, "write")
                ev = emu.cuda.Event()
                ev.record()
                return ev

        for st_idx, st_data in enumerate(case["steps"]):
            # ==================== PHASE 1: PARTIAL ROLLOUT DECODE ====================
            prev_chunk_counts = None
            for ch_idx, ch_counts in enumerate(st_data["chunks"]):
                if ch_idx > 0 and hasattr(sol, "before_rollout_chunk"):
                    if me == 0:
                        _t0 = time.perf_counter()
                        shared["plan"] = sol.before_rollout_chunk(ch_idx, prev_chunk_counts.copy(), shared["owner"].copy(), spare_bytes)
                        _dt = (time.perf_counter() - _t0) * 1e6
                        shared["plan_us"] = 200.0 if fixed_plan else max(200.0, _dt)
                    emu.dist.barrier()
                    new_ow = shared["plan"]
                    if new_ow is not None:
                        new_ow = np.asarray(new_ow, dtype=np.int32)
                        assert new_ow.shape == (L, E) and new_ow.min() >= 0 and new_ow.max() < R
                        emu.cpu_task("rollout_eplb_plan", shared["plan_us"])
                        emu.kernel("plan_sync", 1.0, host_us=0.0)
                        if int((shared["owner"] != new_ow).sum()) > 0:
                            _do_shuffle(shared["owner"], new_ow, "rollout_weight_mig")

                ow_cur = shared["owner"]
                for _step in range(ROLLOUT_DECODE_STEPS):
                    for l in range(L):
                        rows = ch_counts[me, l]
                        sb = [float(rows[ow_cur[l] == d].sum()) * wire for d in range(R)]
                        got = emu.dist.all_to_all([int(rows[ow_cur[l] == d].sum()) for d in range(R)], sb, "rollout_a2a")
                        recv_tok = sum(got)
                        stored_here = max(1, int((ow_cur[l] == me).sum()))
                        quarters = min(256, max(4, recv_tok // 32))
                        gpu.moe_decode_kernel("35b", stored_here * 4, quarters)
                prev_chunk_counts = ch_counts

            # ==================== PHASE 2: CO-LOCATED TRAINING (FWD 0..L-1 -> BWD L-1..0) ====================
            train_counts = st_data["train"]
            if me == 0:
                _t0 = time.perf_counter()
                shared["plan"] = sol.before_train(train_counts.copy(), shared["owner"].copy(), spare_bytes, NODE)
                _dt = (time.perf_counter() - _t0) * 1e6
                shared["plan_us"] = 300.0 if fixed_plan else max(300.0, _dt)
            emu.dist.barrier()

            t_plan = shared["plan"] or {}
            new_ow = np.asarray(t_plan.get("owner", shared["owner"]), dtype=np.int32)
            assert new_ow.shape == (L, E) and new_ow.min() >= 0 and new_ow.max() < R, "Invalid owner array"
            layer_reps = t_plan.get("replicas", [{} for _ in range(L)])
            assert len(layer_reps) == L

            # Validate intra-node only replication and compute double-buffer HBM requirement
            max_reps_here = 0
            layers_with_reps = 0
            clean_reps = []
            for l in range(L):
                lr = {}
                my_l_reps = 0
                for e, peers in (layer_reps[l] or {}).items():
                    e = int(e)
                    ow_e = int(new_ow[l, e])
                    valid_p = []
                    for pr in peers:
                        pr = int(pr)
                        if pr == ow_e:
                            continue
                        if pr // NODE != ow_e // NODE:
                            raise ValueError(f"Cross-node replication forbidden: expert {e} owner {ow_e} -> peer {pr}")
                        valid_p.append(pr)
                        if pr == me:
                            my_l_reps += 1
                    if valid_p:
                        lr[e] = sorted(set(valid_p))
                clean_reps.append(lr)
                if lr:
                    layers_with_reps += 1
                max_reps_here = max(max_reps_here, my_l_reps)

            emu.cpu_task("eplb_train_plan", shared["plan_us"])
            emu.kernel("plan_sync", 1.0, host_us=0.0)

            if int((shared["owner"] != new_ow).sum()) > 0:
                _do_shuffle(shared["owner"], new_ow, "eplb_expert_shuffle")

            # Explicit DOUBLE BUFFER (2 separate BufferHandles) -> engine scoreboard enforces ZERO data race!
            buf_slots = [None, None]
            if max_reps_here > 0:
                buf_slots[0] = emu.alloc(max_reps_here * EXPERT_BYTES, "rep_double_buf_0")
                if layers_with_reps >= 2:
                    buf_slots[1] = emu.alloc(max_reps_here * EXPERT_BYTES, "rep_double_buf_1")
                else:
                    buf_slots[1] = buf_slots[0]

            # ---------- FORWARD PASS: l = 0 .. L-1 ----------
            act_handles = []
            saved_fwd = [None] * L
            slot_free_ev = [None, None]
            next_pref_ev = _prefetch_layer_replicas(0, new_ow[0], clean_reps[0], None, buf_slots[0])

            for l in range(L):
                rows_e = train_counts[me, l]
                sent = float(rows_e.sum())
                seq_len = max(512, int(sent // 4))
                # 1. Dense Attention + QKV/O Forward (overlaps with layer l's replica prefetch!)
                emu.kernel("dense_fwd", _fa3_fwd_1l_us(seq_len) + 15.0 * sent / 1e3,
                           {"tok": int(sent)}, host_us=COMPILED_HOST_OP_US, parts=2, grid="dynamic")

                # 2. Sync layer l's replica weights before MoE Fwd l
                if next_pref_ev is not None:
                    next_pref_ev.wait()
                if l + 1 < L:
                    next_pref_ev = _prefetch_layer_replicas(
                        l + 1, new_ow[l + 1], clean_reps[l + 1], slot_free_ev[(l + 1) % 2], buf_slots[(l + 1) % 2]
                    )
                else:
                    next_pref_ev = None

                # 3. Full MoE Forward operators
                a_pre, b_pre = m_cfg["gpu"]["pre/fwd"]
                emu.kernel("pre_fwd", max(a_pre + b_pre * sent / 1e3, 0.0), host_us=COMPILED_HOST_OP_US)
                send_to_rank, send_exp_to_rank = _route_tokens(rows_e, new_ow[l], clean_reps[l], me)
                sb = (send_to_rank * wire).tolist()
                got = emu.dist.all_to_all(send_exp_to_rank, sb, "train_dispatch_fwd", lat["dispatch_fwd"], COMPILED_HOST_OP_US)
                recv_tot = 0
                recv_by_e = {}
                rb = [0.0] * R
                for src_r, d in enumerate(got):
                    s_r = sum(d.values())
                    rb[src_r] = float(s_r * wire)
                    recv_tot += s_r
                    for e_id, c_e in d.items():
                        recv_by_e[e_id] = recv_by_e.get(e_id, 0) + c_e
                nz = float(len(recv_by_e))
                max_e_tok = float(max(recv_by_e.values())) if recv_by_e else 0.0
                srt = _sort_us(m_cfg, recv_tot, max_e_tok, wire)
                emu.kernel("sort_fwd", srt, host_us=COMPILED_HOST_OP_US)
                tok_k = recv_tot / 1e3
                emu.kernel("train_ex_fwd", max(float(np.dot(m_cfg["ex"]["fwd_gpu"], [1.0, tok_k, nz])), 0.0),
                           {"rows": int(recv_tot)}, host_us=COMPILED_HOST_OP_US, parts=2, grid="static")
                if any(me in peers for peers in clean_reps[l].values()) and buf_slots[l % 2] is not None:
                    emu.buf_use(buf_slots[l % 2], "read")
                emu.kernel("unsort_fwd", srt, host_us=COMPILED_HOST_OP_US)
                emu.dist.all_to_all([0] * R, rb, "train_combine_fwd", lat["combine_fwd"], COMPILED_HOST_OP_US)
                a_unp, b_unp = m_cfg["gpu"]["unpermute/fwd"]
                emu.kernel("unpermute_fwd", max(a_unp + b_unp * sent / 1e3, 0.0), host_us=COMPILED_HOST_OP_US)

                act_handles.append(emu.alloc(ACT_BYTES_PER_LAYER, f"act_l{l}"))
                ev_done = emu.cuda.Event()
                ev_done.record()
                slot_free_ev[l % 2] = ev_done
                saved_fwd[l] = (sent, seq_len, sb, rb, recv_tot, nz, srt)

            # ---------- BACKWARD PASS: l = L-1 .. 0 ----------
            # Layer L-1's replicas are ALREADY resident in buf_slots[(L-1)%2] from the end of Forward!
            bwd_slot_ev = [slot_free_ev[0], slot_free_ev[1]]
            pending_grad_ar = []
            next_pref_ev = None

            for l in range(L - 1, -1, -1):
                sent, seq_len, sb, rb, recv_tot, nz, srt = saved_fwd[l]
                tok_k = recv_tot / 1e3
                if next_pref_ev is not None:
                    next_pref_ev.wait()
                if l - 1 >= 0:
                    next_pref_ev = _prefetch_layer_replicas(
                        l - 1, new_ow[l - 1], clean_reps[l - 1], bwd_slot_ev[(l - 1) % 2], buf_slots[(l - 1) % 2]
                    )
                else:
                    next_pref_ev = None

                a_unpb, b_unpb = m_cfg["gpu"]["unpermute/bwd"]
                emu.kernel("unpermute_bwd", max(a_unpb + b_unpb * sent / 1e3, 0.0), host_us=COMPILED_HOST_OP_US)
                emu.dist.all_to_all([0] * R, sb, "train_combine_bwd", lat["combine_bwd"], COMPILED_HOST_OP_US)
                emu.kernel("unsort_bwd", srt, host_us=COMPILED_HOST_OP_US)
                ex_bwd_tot = max(float(np.dot(m_cfg["ex"]["bwd_gpu"], [1.0, tok_k, nz])), 0.0)
                emu.kernel("train_ex_bwd_dx", 0.60 * ex_bwd_tot, {"rows": int(recv_tot)}, host_us=COMPILED_HOST_OP_US, parts=2, grid="static")
                my_l_reps = sum(1 for peers in clean_reps[l].values() if me in peers)
                if my_l_reps > 0 and buf_slots[l % 2] is not None:
                    emu.buf_use(buf_slots[l % 2], "read")
                if my_l_reps > 0:
                    emu.transient(my_l_reps * EXPERT_BYTES, f"rep_grad_l{l}")
                emu.kernel("train_ex_bwd_dw", 0.40 * ex_bwd_tot, {"rows": int(recv_tot)}, host_us=COMPILED_HOST_OP_US, parts=2, grid="static")
                if my_l_reps > 0 and buf_slots[l % 2] is not None:
                    emu.buf_use(buf_slots[l % 2], "read")

                # gradient all-reduces of one layer run at once; a GPU in k of these groups splits its link k ways
                ar_k = [0] * R
                for e, peers in clean_reps[l].items():
                    for gr in {int(new_ow[l, e])} | set(peers):
                        ar_k[int(gr)] += 1
                for e, peers in sorted(clean_reps[l].items()):
                    ow_e = int(new_ow[l, e])
                    grp = sorted({ow_e} | set(peers))
                    if len(grp) > 1 and me in grp:
                        share = max(ar_k[g] for g in grp)
                        pending_grad_ar.append(emu.dist.all_reduce(np.zeros(1, dtype=np.float32), nbytes=EXPERT_BYTES * share, group=grp, async_op=True))

                emu.kernel("sort_bwd", srt, host_us=COMPILED_HOST_OP_US)
                emu.dist.all_to_all([0] * R, rb, "train_dispatch_bwd", lat["dispatch_bwd"], COMPILED_HOST_OP_US)
                a_preb, b_preb = m_cfg["gpu"]["pre/bwd"]
                emu.kernel("pre_bwd", max(a_preb + b_preb * sent / 1e3, 0.0), host_us=COMPILED_HOST_OP_US)

                ev_bwd = emu.cuda.Event()
                ev_bwd.record()
                bwd_slot_ev[l % 2] = ev_bwd

                emu.kernel("dense_bwd", _fa3_bwd_1l_us(seq_len) + 30.0 * sent / 1e3,
                           {"tok": int(sent)}, host_us=COMPILED_HOST_OP_US, parts=4, grid="dynamic")
                emu.free(act_handles.pop())

            for gw in pending_grad_ar:
                gw.wait()

            # Dense DP gradient all-reduce + Adam optimizer step
            emu.dist.all_reduce(np.zeros(1, dtype=np.float32), nbytes=256 * MIB)
            emu.kernel("adam_opt_step", 4000.0, host_us=COMPILED_HOST_OP_US)

            if buf_slots[0] is not None:
                emu.free(buf_slots[0])
                if buf_slots[1] is not None and buf_slots[1] is not buf_slots[0]:
                    emu.free(buf_slots[1])

        emu.free(perm_h)
        emu.free(base_h)
        emu.cuda.synchronize()
        return int(shared["owner"].sum())

    out, prof = emu.run(main, R, gpu.comm_us, capacity=cap_bytes, seed=case["seed"], a2a_us=a2a_fn, net_us=net_us, net_cost=net_cost)
    return prof.total / 1e3, prof
