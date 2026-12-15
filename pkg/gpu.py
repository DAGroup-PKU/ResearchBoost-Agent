"""GPU kernels as black boxes: what they compute is a small numpy stand-in, how long they take is a table measured on real GPUs
(cost.json). All functions are called from per-rank code running under emu.run()."""
import json
import math
from pathlib import Path

import numpy as np

import emu
from emu import dist
from hw_profile import C, IO   # pkg/cost.json + pkg/io.json overlaid by the fitted hardware profile (pkg/hw/default.json)
GiB = 2**30
if "sm" in C:
    import sys as _sys
    for _m in {_sys.modules.get(n) for n in ("emu", "emu_cpp")} - {None}:   # keep the Python and C++ engines on the same curve
        if hasattr(_m, "set_static_curve"):
            _m.set_static_curve(C["sm"]["static_us"], C["sm"]["static_slow"], C["sm"].get("streamk_short_ratio", 0.0))


def _interp_loglog(pts, nbytes):
    if nbytes <= pts[0][0]:
        return pts[0][1]
    for (b0, t0), (b1, t1) in zip(pts, pts[1:]):
        if nbytes <= b1:
            return math.exp(math.log(t0) + math.log(nbytes / b0) / math.log(b1 / b0) * math.log(t1 / t0))
    return t1 + (nbytes - b1) * (t1 - t0) / (b1 - b0)


# ---------------------------------------------------------------- communication
def comm_us(op, nbytes):
    """4-GPU NCCL time. nbytes = WHOLE tensor for every op (all_gather: output, reduce_scatter: input), as emu.dist passes it.
    p2p: one send/receive pair while the GPU also receives / sends (PP ring, swap)."""
    tab = C["comm"]
    if C.get("comm_bytes") != "whole tensor for every op" and op in ("all_gather", "reduce_scatter"):
        nbytes = nbytes / 4   # the original table was keyed by one rank's shard for these two ops
    if op == "p2p_one_way":
        if "p2p_one_way" in tab:
            return _interp_loglog(tab["p2p_one_way"], nbytes)
        op = "p2p"
    if op == "p2p":
        if "p2p" in tab:
            return _interp_loglog(tab["p2p"], nbytes)
        return 45.0 + (C["p2p_us"]["ring"] - 45.0) * nbytes / C["pp"]["act_bytes"]   # original: measured at 64 MiB, scaled above a fixed part
    return _interp_loglog(tab[op], nbytes)


def _rates(act, bo, bi, bf, R):
    rate, frozen = {f: 0.0 for f in act}, set()
    while len(frozen) < len(act):
        free = [f for f in act if f not in frozen]
        uo, ui, no, ni = np.zeros(R), np.zeros(R), np.zeros(R), np.zeros(R)
        for f in act:
            uo[f[0]] += rate[f]; ui[f[1]] += rate[f]
        for f in free:
            no[f[0]] += 1; ni[f[1]] += 1
        inc = min([bf - rate[f] for f in free] + [(bo - uo[r]) / no[r] for r in range(R) if no[r]] + [(bi - ui[r]) / ni[r] for r in range(R) if ni[r]])
        for f in free:
            rate[f] += inc; uo[f[0]] += inc; ui[f[1]] += inc
        frozen |= {f for f in free if rate[f] >= bf - 1e-6 or uo[f[0]] >= bo - 1e-6 or ui[f[1]] >= bi - 1e-6}
    return rate


def _try_cpp():
    try:
        import emu_cpp
        return emu_cpp
    except Exception:
        return None


def a2a_us(S, lat_us=None, p=None):
    """per-rank time of an all-to-all; S[s][d] = bytes. Flows share egress / ingress bandwidth fairly (each flow also has its own
    cap); rows a rank sends to itself are a local copy that partly overlaps the network part. p: fluid parameters (default: the
    profile's a2a_raw, fitted on plain all_to_all_single; else the Megatron fit moe_train.B.a2a)"""
    p = p or C.get("a2a_raw") or C["moe_train"]["B"]["a2a"]; S = np.asarray(S, float); R = len(S)
    if lat_us is None: lat_us = p["lat_us"] if isinstance(p.get("lat_us"), (int, float)) else 60.0
    cpp = _try_cpp()
    if cpp is not None:
        return cpp.a2a_us_cpp(S, p, lat_us=lat_us)
    done = np.zeros(R); t = 0.0
    left = {(s, d): S[s, d] for s in range(R) for d in range(R) if s != d and S[s, d] > 0}
    while left:
        rt = _rates(list(left), p["B_out"], p["B_in"], p["B_flow"], R); dt = min(left[f] / rt[f] for f in left); t += dt
        for f in list(left):
            left[f] -= rt[f] * dt
            if left[f] <= 1e-6:
                del left[f]; done[f[0]] = max(done[f[0]], t); done[f[1]] = max(done[f[1]], t)
    sc = np.diag(S) / p["B_self"]
    return (np.maximum(done, sc) + p["mix_k"] * np.minimum(done, sc) + (60.0 if lat_us is None else lat_us)).tolist()


# ---------------------------------------------------------------- MoE decode (grouped GEMM inside a CUDA graph)
def moe_decode_us(model, stored_experts, quarters):
    """GPU time of one MoE layer on one GPU: depends on how many quarter-experts it computes (and weakly on how many it stores)"""
    cur = C["moe_decode"][model]; ks = sorted(map(int, cur)); g = min(max(stored_experts * 4, ks[0]), ks[-1])
    f = lambda k: float(np.interp(quarters, *cur[str(k)])) + (C["nccl_delta_us"] if quarters else 0.0)  # noqa: E731
    for a, b in zip(ks, ks[1:]):
        if a <= g <= b:
            return f(a) + (g - a) / (b - a) * (f(b) - f(a))
    return f(ks[0])


def moe_decode_kernel(model, stored_experts, quarters):
    emu.kernel("experts", moe_decode_us(model, stored_experts, quarters), {"quarters": int(quarters)}, jitter_us=float(np.interp(quarters, *C["moe_jitter"][model])))


# ---------------------------------------------------------------- MoE training layer (Megatron all-to-all dispatcher, fwd + bwd)
def moe_train_layer(model, rows, owner):
    """rows[e]: token rows this GPU sends to expert e; owner[e]: GPU that holds expert e. Runs forward and backward."""
    m = C["moe_train"][model]; R, me = emu.world_size(), emu.rank(); wire = 2 * m["H"]; lat = m["a2a"]["lat_us"]
    rows, owner = np.asarray(rows), np.asarray(owner); mine = np.nonzero(owner == me)[0]; sent = float(rows.sum())

    def op(name, key, ph, gpu_us):
        emu.kernel(name, max(gpu_us, 0.0), host_us=m["host"][f"{key}/{ph}"])

    def lin(key, ph):
        a, b = m["gpu"][f"{key}/{ph}"]; op(f"{key}_{ph}", key, ph, a + b * sent / 1e3)
    r = emu._me(); meta = max(r.streams[r.cur], r.host) + m["gpu"]["pre/fwd"][0]
    lin("pre", "fwd"); r.host = max(r.host, meta)      # the host waits for the send/recv sizes
    out = [rows[owner == d] for d in range(R)]; sb = [float(o.sum()) * wire for o in out]
    got = dist.all_to_all(out, sb, "a2a_dispatch_fwd", lat["dispatch_fwd"], m["host"]["a2a_dispatch/fwd"])
    chunks = np.stack(got); cnt = chunks.sum(0); rb = (chunks.sum(1) * wire).tolist(); tok, nz = cnt.sum() / 1e3, float((cnt > 0).sum())
    tot, mx = 2 * chunks.sum() * wire / 1e6, chunks.max() * wire / 1e6; s = m["sort"]; gx, gy = s["gx"], s["gy"]
    g = float(np.interp(mx, gx, gy)) if mx <= gx[-1] else gy[-1] + (mx - gx[-1]) * (gy[-1] - gy[-2]) / (gx[-1] - gx[-2]); srt = max(s["bw"][0] + s["bw"][1] * tot, g)
    ex = lambda ph: emu.kernel(f"experts_{ph}", max(float(np.dot(m["ex"][ph + "_gpu"], [1.0, tok, nz])), 0.0), {"rows": int(cnt.sum())}, host_us=float(np.dot(m["ex"][ph + "_host"], [1.0, nz])))  # noqa: E731
    op("sort_fwd", "post", "fwd", srt); ex("fwd"); op("unsort_fwd", "unsort", "fwd", srt)
    dist.all_to_all([0] * R, rb, "a2a_combine_fwd", lat["combine_fwd"], m["host"]["a2a_combine/fwd"]); lin("unpermute", "fwd")
    lin("unpermute", "bwd"); dist.all_to_all([0] * R, sb, "a2a_combine_bwd", lat["combine_bwd"], m["host"]["a2a_combine/bwd"])
    op("unsort_bwd", "unsort", "bwd", srt); ex("bwd"); op("sort_bwd", "post", "bwd", srt)
    dist.all_to_all([0] * R, rb, "a2a_dispatch_bwd", lat["dispatch_bwd"], m["host"]["a2a_dispatch/bwd"]); lin("pre", "bwd")
    return len(mine)


# ---------------------------------------------------------------- causal attention on packed documents (FlashAttention-3, fwd + bwd)
def _blocks(seg, bm, bn):
    ds, q0, q1 = seg; qn, off = q1 - q0, q0 - ds; mb = np.arange((qn + bm - 1) // bm)
    v = (off + np.minimum(qn, (mb + 1) * bm) - 1) // bn + 1; f = np.minimum(v, (off + mb * bm + 1) // bn)
    return len(mb), int(v.sum()), int((v - f).sum()), (q1 - ds + bn - 1) // bn


def attention_us(segs):
    """segs: [(doc_start, q0, q1)]; queries q0..q1 attend to keys doc_start..q of the same document"""
    if not segs:
        return 0.0
    a = [_blocks(s, 128, 128) for s in segs]; b = [_blocks(s, 64, 128) for s in segs]; w = 32 / 132; n = len(segs)
    f = [1.0, w * sum(x[0] for x in a), w * sum(x[1] for x in a), w * sum(x[2] for x in a), w * sum(x[3] for x in b), w * sum(x[1] for x in b), sum(s[2] - s[1] for s in segs) / 1e3,
         sum(s[2] - s[0] for s in segs) / 1e3, w * n * ((max(s[2] - s[0] for s in segs) + 127) // 128), w * n * ((max(s[2] - s[1] for s in segs) + 63) // 64)]
    return float(np.dot(C["fa3"]["fb"], f))


def mlp_us(tokens):
    """MoE experts of the same layer, fwd + bwd, 8 experts per token: proportional to local tokens"""
    e = C["moe_train"]["A"]["ex"]; return (e["fwd_gpu"][1] + e["bwd_gpu"][1]) * 8 * tokens / 1e3


# ---------------------------------------------------------------- ViT (non-causal attention + MLP, 24 layers, fwd + bwd)
def vit_kernel(lengths, layers=24):
    """one ViT call on a list of independent attention units (patch counts). Launching its kernels keeps the host busy for a
    fixed time, so small calls are limited by the host, large ones by the GPU. Measured on 2 layers, scaled to 24."""
    c = C["vit"]; kp = sum(lengths) / 1e3
    emu.kernel("vit", layers / 2 * float(np.dot(c["gpu"], [1.0, len(lengths), kp, sum((x / 1e3) ** 2 for x in lengths)])), {"patches": int(sum(lengths)), "items": len(lengths)}, host_us=layers / 2 * c["host_us"])


# ---------------------------------------------------------------- unified IO / HBM / MoE primitives
def io_config(disk_procs=4, pcie_gpus=1, numa="local"):
    """IO channels of one GPU: io[kind] = (latency us, bytes/us, channel).
    pcie_gpus: GPUs of this node copying over PCIe at the same time (SPMD: usually all of them). Each GPU's link is full duplex
    (h2d and d2h on separate channels); the GPUs of one socket share the host side, so with several GPUs the per-GPU rate drops
    to the socket limit / GPUs on that socket, and when both directions together exceed the socket's limit they take turns.
    Pinned memory on the GPU's own NUMA node (numa="local"), or all of it on one NUMA node (numa="one_node": what default
    first-touch did on the calibration machines; then the whole node shares one memory controller and the socket link).
    disk_procs: processes reading / writing the node's local disk at once; each gets aggregate(procs) / procs."""
    if "pcie" in IO:
        p = IO["pcie"]; k = max(1, min(pcie_gpus, p["gpus_per_socket"] * 2))
        if numa == "one_node" and "one_node" in p:
            t = p["one_node"]
            h, d, j = (float(np.interp(k, t["gpus"], t[x])) for x in ("h2d_gb_s", "d2h_gb_s", "both_gb_s"))
        elif numa == "one_node" and k == 8:
            q = p["one_node_8"]; h, d, j = q["h2d_gb_s"], q["d2h_gb_s"], q["both_gb_s"]
        elif numa != "one_node" and "local" in p:
            t = p["local"]
            h, d, j = (float(np.interp(k, t["gpus"], t[x])) for x in ("h2d_gb_s", "d2h_gb_s", "both_gb_s"))
        else:
            ks = -(-k // 2) if k > 1 else 1   # GPUs on each socket: spread over the two
            h, d, j = (float(np.interp(ks, p["gpus_on_socket"], p[x])) for x in ("h2d_gb_s", "d2h_gb_s", "both_gb_s"))
        # On x86 host memory controllers, D2H writes cost w_d = h/d times more bus capacity than H2D reads (write-allocate/coherency).
        # Setting host = max(h, j * (1 + w_d) / 2) satisfies solo h2d (= h), solo d2h (= d), and fair concurrent h2d+d2h (= j) simultaneously!
        w_d = max(1.0, h / max(d, 1e-6))
        host = max(h, j * (1.0 + w_d) / 2.0) * 1e3
        lat = p["lat_us"]
        h2d = (lat, h * 1e3, "h2d", (("h2d", p["link_h2d_gb_s"] * 1e3, 1.0), ("host", host, 1.0)))
        d2h = (lat, d * 1e3, "d2h", (("d2h", p["link_d2h_gb_s"] * 1e3, 1.0), ("host", host, w_d)))
    else:   # original tables: one shared channel, rates measured with 4 GPUs of one socket at once
        h2d = (IO["pcie_lat_us"], IO["h2d_gb_s"] * 1e3, "pcie"); d2h = (IO["pcie_lat_us"], IO["d2h_gb_s"] * 1e3, "pcie")
    if "disk" in IO:
        q = IO["disk"]; n = max(1, disk_procs)
        dw = float(np.interp(n, q["procs"], q["write_gb_s"])) / n; dr = float(np.interp(n, q["procs"], q["read_gb_s"])) / n
    else:
        dw = IO["disk_write_gb_s"] * 4 / max(1, disk_procs); dr = IO["disk_read_gb_s"] * 4 / max(1, disk_procs)
    sw = IO["net8"]["swap"]["gpu_us"][-1]; rdma_gb_s = sw[0] / 8 / sw[1] / 1e3   # one side of the largest cross-node swap
    return {
        "h2d": h2d,
        "d2h": d2h,
        "disk_write": (0.0, dw * 1e3, "disk"),
        "disk_read": (0.0, dr * 1e3, "disk"),
        "rdma": (30.7, rdma_gb_s * 1e3, "rdma"),
    }


def a2a_xnode_us(S, node_size=4, lat_us=None, p=None):
    """Fluid max-min fair all-to-all strictly separating intra-node NVLink vs cross-node 200Gb/s NIC flows."""
    p = p or C.get("a2a_raw") or C["moe_train"]["B"]["a2a"]
    S = np.asarray(S, float)
    b_nic = 25000.0
    cpp = _try_cpp()
    if cpp is not None:
        return cpp.a2a_xnode_us_cpp(S, p, node_size=node_size, lat_us=lat_us, b_nic=b_nic)
    R = len(S)
    done = np.zeros(R)
    t = 0.0
    left = {(s, d): S[s, d] for s in range(R) for d in range(R) if s != d and S[s, d] > 0}
    while left:
        act = list(left)
        rate, frozen = {f: 0.0 for f in act}, set()
        while len(frozen) < len(act):
            free = [f for f in act if f not in frozen]
            uo, ui, no, ni = np.zeros(R), np.zeros(R), np.zeros(R), np.zeros(R)
            xo, xi, nxo, nxi = np.zeros(R), np.zeros(R), np.zeros(R), np.zeros(R)
            for f in act:
                s, d = f
                uo[s] += rate[f]; ui[d] += rate[f]
                if s // node_size != d // node_size:
                    xo[s] += rate[f]; xi[d] += rate[f]
            for f in free:
                s, d = f
                no[s] += 1; ni[d] += 1
                if s // node_size != d // node_size:
                    nxo[s] += 1; nxi[d] += 1
            cands = [p["B_flow"] - rate[f] for f in free]
            cands += [(p["B_out"] - uo[r]) / no[r] for r in range(R) if no[r]]
            cands += [(p["B_in"] - ui[r]) / ni[r] for r in range(R) if ni[r]]
            cands += [(b_nic - xo[r]) / nxo[r] for r in range(R) if nxo[r]]
            cands += [(b_nic - xi[r]) / nxi[r] for r in range(R) if nxi[r]]
            inc = max(0.0, min(cands))
            for f in free:
                s, d = f
                rate[f] += inc; uo[s] += inc; ui[d] += inc
                if s // node_size != d // node_size:
                    xo[s] += inc; xi[d] += inc
            for f in free:
                s, d = f
                cross = (s // node_size != d // node_size)
                if (
                    rate[f] >= p["B_flow"] - 1e-6
                    or uo[s] >= p["B_out"] - 1e-6
                    or ui[d] >= p["B_in"] - 1e-6
                    or (cross and (xo[s] >= b_nic - 1e-6 or xi[d] >= b_nic - 1e-6))
                ):
                    frozen.add(f)
        dt = min(left[f] / max(rate[f], 1e-9) for f in left)
        t += dt
        for f in list(left):
            left[f] -= rate[f] * dt
            if left[f] <= 1e-6:
                del left[f]
                done[f[0]] = max(done[f[0]], t)
                done[f[1]] = max(done[f[1]], t)
    sc = np.diag(S) / p["B_self"]
    has_cross = any(S[s, d] > 0 for s in range(R) for d in range(R) if s // node_size != d // node_size)
    base_lat = (76.0 if has_cross else 60.0) if lat_us is None else (lat_us + (16.0 if has_cross else 0.0))
    return (np.maximum(done, sc) + p["mix_k"] * np.minimum(done, sc) + base_lat).tolist()


def rdma_delta_load_hbm(delta_bytes, full_bytes, cross_node=True, args=None):
    """Load compressed delta via cross-node 200Gb/s RDMA (or local PCIe H2D) and decompress in HBM."""
    if cross_node:
        emu._transfer("rdma_delta", delta_bytes, "rdma", args)
    else:
        emu.h2d(delta_bytes)
    emu.kernel("delta_decompress", hbm_copy_us(full_bytes), args or {})


def hbm_copy_us(nbytes):
    """HBM intra-GPU copy / decompression duration (1.5 TB/s)."""
    return nbytes / 1.5e6


def delta_load_hbm(delta_bytes, full_bytes, args=None):
    """Stream a compressed weight delta over PCIe H2D and decompress in HBM."""
    emu.h2d(delta_bytes)
    emu.kernel("delta_decompress", hbm_copy_us(full_bytes), args or {})


def disk_load_hbm(full_bytes, args=None):
    """Load full weights from shared NVMe disk and stream over PCIe H2D."""
    emu.disk_read(full_bytes)
    emu.h2d(full_bytes)
    emu.kernel("disk_load", 1.0, args or {})


def moe_score_kernel(model, stored_experts, tokens, layers=24, args=None):
    """Multi-layer MoE scoring/decode kernel using calibrated cost.json Roofline curve."""
    quarters = min(160, max(8, int(tokens) // 128))
    dur = float(layers) * moe_decode_us(model, stored_experts, quarters)
    emu.kernel("score_expert", dur, args or {"tok": int(tokens)})
    return dur


def prefill_us(segs, layers=12):
    """Calibrated multi-layer causal prefill time (FA3 attention + MoE MLP) from cost.json."""
    tok = sum(q1 - q0 for _, q0, q1 in segs)
    return float(layers) * (attention_us(segs) + mlp_us(tok)) * 0.35


def decode_us(conc, max_tok, layers=12, graph=False, model="122b"):
    """Calibrated multi-layer batched decode time (MoE grouped GEMM + TP all-reduce + launch overhead) from cost.json."""
    quarters = min(160, max(8, int(conc) * 8))
    per_step = float(layers) * (moe_decode_us(model, 64, quarters) + comm_us("all_reduce", conc * 4096 * 2))
    if not graph:
        per_step += float(layers) * (C["ar_graph_extra_us"] + C["moe_train"]["B"]["host"]["pre/fwd"])
    steps = max(1.0, float(max_tok) / 16.0)
    return per_step * steps


def reshard_us(nbytes=512 * 1024 * 1024):
    """Calibrated in-place P/D weight resharding time (NCCL all-to-all + HBM copy) from cost.json."""
    return comm_us("all_to_all", nbytes) + hbm_copy_us(nbytes)


def moe_train_dispatched(model, rows, dispatch_target, N_step_layer):
    """Megatron MoE training layer (fwd + bwd) supporting arbitrary per-rank dispatch targets (e.g. intra-node temp replicas)."""
    m = C["moe_train"][model]; R, me = emu.world_size(), emu.rank(); wire = 2 * m["H"]; lat = m["a2a"]["lat_us"]
    rows = np.asarray(rows); dt = np.asarray(dispatch_target, int); sent = float(rows.sum()); E = len(rows)
    a_pre, b_pre = m["gpu"]["pre/fwd"]
    emu.kernel("pre_fwd", max(a_pre + b_pre * sent / 1e3, 0.0), host_us=m["host"]["pre/fwd"])
    all_dt = dist._coll("dt_gather", dt.tolist(), 0, list, us=lambda a: 0.0)
    recv_cnt = np.zeros(E, float)
    sb_fwd = [float(rows[dt == d].sum()) * wire for d in range(R)]
    for s_rank in range(R):
        s_dt = np.asarray(all_dt[s_rank], int)
        mask = (s_dt == me)
        recv_cnt[mask] += N_step_layer[s_rank][mask]
    rb_fwd = [float(N_step_layer[s_rank][np.asarray(all_dt[s_rank], int) == me].sum()) * wire for s_rank in range(R)]
    dist.all_to_all([0] * R, sb_fwd, "a2a_dispatch_fwd", lat["dispatch_fwd"], m["host"]["a2a_dispatch/fwd"])
    tok, nz = float(recv_cnt.sum()) / 1e3, float((recv_cnt > 0).sum())
    s_cfg = m["sort"]; tot_mb = 2.0 * recv_cnt.sum() * wire / 1e6; mx_mb = float(recv_cnt.max()) * wire / 1e6
    gx, gy = s_cfg["gx"], s_cfg["gy"]
    g_val = float(np.interp(mx_mb, gx, gy)) if mx_mb <= gx[-1] else gy[-1] + (mx_mb - gx[-1]) * (gy[-1] - gy[-2]) / (gx[-1] - gx[-2])
    srt = max(s_cfg["bw"][0] + s_cfg["bw"][1] * tot_mb, g_val)
    emu.kernel("sort_fwd", max(srt, 0.0), host_us=m["host"]["post/fwd"])
    emu.kernel("experts_fwd", max(float(np.dot(m["ex"]["fwd_gpu"], [1.0, tok, nz])), 0.0), {"rows": int(recv_cnt.sum())}, host_us=float(np.dot(m["ex"]["fwd_host"], [1.0, nz])))
    emu.kernel("unsort_fwd", max(srt, 0.0), host_us=m["host"]["unsort/fwd"])
    dist.all_to_all([0] * R, rb_fwd, "a2a_combine_fwd", lat["combine_fwd"], m["host"]["a2a_combine/fwd"])
    a_unp, b_unp = m["gpu"]["unpermute/fwd"]
    emu.kernel("unpermute_fwd", max(a_unp + b_unp * sent / 1e3, 0.0), host_us=m["host"]["unpermute/fwd"])
    a_unpb, b_unpb = m["gpu"]["unpermute/bwd"]
    emu.kernel("unpermute_bwd", max(a_unpb + b_unpb * sent / 1e3, 0.0), host_us=m["host"]["unpermute/bwd"])
    dist.all_to_all([0] * R, sb_fwd, "a2a_combine_bwd", lat["combine_bwd"], m["host"]["a2a_combine/bwd"])
    emu.kernel("unsort_bwd", max(srt, 0.0), host_us=m["host"]["unsort/bwd"])
    emu.kernel("experts_bwd", max(float(np.dot(m["ex"]["bwd_gpu"], [1.0, tok, nz])), 0.0), {"rows": int(recv_cnt.sum())}, host_us=float(np.dot(m["ex"]["bwd_host"], [1.0, nz])))
    emu.kernel("sort_bwd", max(srt, 0.0), host_us=m["host"]["post/bwd"])
    dist.all_to_all([0] * R, rb_fwd, "a2a_dispatch_bwd", lat["dispatch_bwd"], m["host"]["a2a_dispatch/bwd"])
    a_preb, b_preb = m["gpu"]["pre/bwd"]
    emu.kernel("pre_bwd", max(a_preb + b_preb * sent / 1e3, 0.0), host_us=m["host"]["pre/bwd"])
