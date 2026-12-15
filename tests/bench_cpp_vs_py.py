"""Benchmark Python emu.py vs C++ SimEngine (pure C++ DES) across ALL parallelism types."""
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "pkg"))

import emu as py_emu
import emu_cpp
import gpu


def bench_py(iters, fn):
    fn()
    t0 = time.perf_counter()
    for _ in range(iters):
        res = fn()
    return res, (time.perf_counter() - t0) * 1e3 / iters


def net_us_simple(op, nbytes, g):
    if op == "p2p":
        cross = (len(g) == 2 and (g[0] // 8 != g[1] // 8))
        if cross:
            return 32.4 + nbytes / 25e3
        return 45.0 + 3800.0 * (nbytes / 64e6)
    is_local = (g is not None and len(g) <= 8)
    if is_local:
        return 26.0 + nbytes / 220e3
    return 35.0 + nbytes / 180e3


def net_cost_simple(op, nbytes, g):
    if op == "p2p_late":
        return (0.0, 0.0)
    return (12.0, 16.0)


def net_cost_graph(op, nbytes, g):
    return (0.0, 16.0)


def run_fsdp2_py(R=8, layers=24):
    def fn():
        for _ in range(layers):
            buf = np.zeros(1, dtype=np.float32)
            w = py_emu.dist.all_gather(buf, nbytes=int(32e6), async_op=True, out=np.zeros(R, dtype=np.float32))
            py_emu.kernel("fwd_gemm", 420.0, host_us=10.8, parts=4, grid="static")
            w.wait()
        for _ in range(layers):
            py_emu.kernel("bwd_gemm", 840.0, host_us=10.8, parts=8, grid="static")
            buf = np.zeros(R, dtype=np.float32)
            w = py_emu.dist.reduce_scatter(buf, nbytes=int(32e6), async_op=True, out=np.zeros(1, dtype=np.float32))
            w.wait()
        py_emu.cuda.synchronize()
    return py_emu.run(fn, R, None, net_us=net_us_simple, net_cost=net_cost_simple)[1].total


def run_tbo16_py(R=16, layers=20):
    def fn():
        for _ in range(layers):
            py_emu.kernel("q_gemm", 280.0, host_us=32.4, parts=3, grid="static")
            buf = np.zeros(1, dtype=np.float32)
            w = py_emu.dist.all_reduce(buf, nbytes=int(16e6), async_op=True)
            py_emu.kernel("o_gemm", 280.0, host_us=32.4, parts=3, grid="static")
            w.wait()
        py_emu.cuda.synchronize()
    return py_emu.run(fn, R, None, net_us=net_us_simple, net_cost=net_cost_simple)[1].total


def run_pp_1f1b_py(R=8, mb=16):
    def fn():
        r = py_emu.rank()
        warmup = R - 1 - r
        steady = mb - warmup
        buf = np.zeros(1, dtype=np.float32)

        def fwd():
            if r > 0:
                py_emu.dist.irecv(buf, r - 1, nbytes=int(64e6)).wait()
            py_emu.kernel("pp_fwd", 1200.0, host_us=15.0, parts=4, grid="static")
            if r + 1 < R:
                py_emu.dist.isend(buf, r + 1, nbytes=int(64e6)).wait()

        def bwd():
            if r + 1 < R:
                py_emu.dist.irecv(buf, r + 1, nbytes=int(64e6)).wait()
            py_emu.kernel("pp_bwd", 2400.0, host_us=15.0, parts=8, grid="static")
            if r > 0:
                py_emu.dist.isend(buf, r - 1, nbytes=int(64e6)).wait()

        for _ in range(warmup):
            fwd()
        for _ in range(steady):
            if r > 0:
                py_emu.dist.irecv(buf, r - 1, nbytes=int(64e6)).wait()
            py_emu.kernel("pp_fwd", 1200.0, host_us=15.0, parts=4, grid="static")
            if r + 1 < R:
                ws = py_emu.dist.isend(buf, r + 1, nbytes=int(64e6))
                wr = py_emu.dist.irecv(buf, r + 1, nbytes=int(64e6))
                ws.wait()
                wr.wait()
            py_emu.kernel("pp_bwd", 2400.0, host_us=15.0, parts=8, grid="static")
            if r > 0:
                py_emu.dist.isend(buf, r - 1, nbytes=int(64e6)).wait()
        for _ in range(warmup):
            bwd()
        py_emu.cuda.synchronize()
    return py_emu.run(fn, R, None, net_us=net_us_simple, net_cost=net_cost_simple)[1].total


def run_offload_ckpt_py(R=4, steps=16):
    io_cfg = {
        "h2d": (13.4, 54.3e3, "h2d"),
        "d2h": (13.4, 40.0e3, "d2h"),
        "disk_write": (0.0, 4.14e3, "disk"),
    }

    def fn():
        s_io = py_emu.cuda.Stream()
        wk = py_emu.Worker()
        ev = py_emu.cuda.Event()
        for _ in range(steps):
            with py_emu.cuda.stream(s_io):
                py_emu.h2d(512e6)
            py_emu._me().streams["compute"] = max(py_emu._me().streams["compute"], py_emu._me().streams[s_io.name])
            py_emu.kernel("layer", 2000.0, host_us=10.0, parts=4, grid="static")
            ev.record()
            with py_emu.cuda.stream(s_io):
                ev.wait()
                py_emu.d2h(512e6)
            with wk:
                py_emu.disk_write(256e6)
        py_emu.cuda.synchronize()
    return py_emu.run(fn, R, None, net_us=net_us_simple, io=io_cfg)[1].total


def run_cp_ring_py(R=8, layers=12):
    def fn():
        r = py_emu.rank()
        next_r = (r + 1) % R
        prev_r = (r - 1 + R) % R
        s_comm = py_emu.cuda.Stream()
        buf = np.zeros(1, dtype=np.float32)
        for _ in range(layers):
            for step in range(R):
                ws = wr = None
                if step + 1 < R:
                    with py_emu.cuda.stream(s_comm):
                        ws = py_emu.dist.isend(buf, next_r, nbytes=int(16e6))
                        wr = py_emu.dist.irecv(buf, prev_r, nbytes=int(16e6))
                fa_us = 320.0 + 35.0 * ((r + step) % R)
                py_emu.kernel("fa3_blk", fa_us, host_us=8.5, parts=2, grid="dynamic")
                if step + 1 < R:
                    with py_emu.cuda.stream(s_comm):
                        ws.wait()
                        wr.wait()
                    py_emu._me().streams["compute"] = max(py_emu._me().streams["compute"], py_emu._me().streams[s_comm.name])
            py_emu.kernel("mlp_fb", 540.0 + 12.0 * r, host_us=10.0, parts=4, grid="static")
        py_emu.cuda.synchronize()
    return py_emu.run(fn, R, None, net_us=net_us_simple)[1].total


def run_ep_moe_py(R=8, layers=12, xnode=False):
    def fn():
        r = py_emu.rank()
        sb = [((14e6 if d in (0, 1) else 5.5e6) * (1.6 if d == r else 1.0)) for d in range(R)]
        rb = [((14e6 if r in (0, 1) else 5.5e6) * (1.6 if d == r else 1.0)) for d in range(R)]
        ex_fwd = 3100.0 if r in (0, 1) else 1450.0
        ex_bwd = 5800.0 if r in (0, 1) else 2800.0
        dummy = [0] * R
        for _ in range(layers):
            py_emu.kernel("pre_fwd", 345.0, host_us=579.7)
            py_emu.dist.all_to_all(dummy, sb, "a2a_dispatch_fwd", lat_us=80.0, host_us=152.3)
            py_emu.kernel("sort_fwd", 610.0, host_us=537.5)
            py_emu.kernel("experts_fwd", ex_fwd, host_us=2010.0)
            py_emu.kernel("unsort_fwd", 610.0, host_us=321.1)
            py_emu.dist.all_to_all(dummy, rb, "a2a_combine_fwd", lat_us=60.0, host_us=89.4)
            py_emu.kernel("unpermute_fwd", 285.0, host_us=43.3)
            py_emu.kernel("unpermute_bwd", 198.0, host_us=76.8)
            py_emu.dist.all_to_all(dummy, sb, "a2a_combine_bwd", lat_us=40.0, host_us=150.1)
            py_emu.kernel("unsort_bwd", 610.0, host_us=390.0)
            py_emu.kernel("experts_bwd", ex_bwd, host_us=4080.0)
            py_emu.kernel("sort_bwd", 610.0, host_us=394.0)
            py_emu.dist.all_to_all(dummy, rb, "a2a_dispatch_bwd", lat_us=60.0, host_us=147.1)
            py_emu.kernel("pre_bwd", 1670.0, host_us=99.2)
        py_emu.cuda.synchronize()
    a2a_fn = (lambda S, lat=None: gpu.a2a_xnode_us(S, node_size=4, lat_us=lat)) if xnode else gpu.a2a_us
    return py_emu.run(fn, R, None, net_us=net_us_simple, a2a_us=a2a_fn)[1].total


def run_xnode_hier16_py(R=16, node=8, layers=24):
    def fn():
        r = py_emu.rank()
        base = (r // node) * node
        local_grp = list(range(base, base + node))
        peer = r ^ node
        buf = np.zeros(1, dtype=np.float32)
        buf_n = np.zeros(node, dtype=np.float32)
        for _ in range(layers):
            py_emu.kernel("layer_gemm", 650.0, host_us=21.6, parts=4, grid="static")
            py_emu.dist.reduce_scatter(buf_n, nbytes=int(32e6), group=local_grp)
            ws = py_emu.dist.isend(buf, peer, nbytes=int(4e6))
            wr = py_emu.dist.irecv(buf, peer, nbytes=int(4e6))
            ws.wait()
            wr.wait()
            py_emu.dist.all_gather(buf, nbytes=int(32e6), group=local_grp)
        py_emu.cuda.synchronize()
    return py_emu.run(fn, R, None, net_us=net_us_simple, net_cost=net_cost_simple)[1].total


def run_sglang16_py(R=16, node=8, layers=60):
    def fn():
        r = py_emu.rank()
        base = (r // node) * node
        local_grp = list(range(base, base + node))
        rest_us = 135.0 + 1.5 * (r % 4)
        moe_us = 115.0 + 3.0 * (r % 8)
        buf = np.zeros(1, dtype=np.float32)
        buf16 = np.zeros(R, dtype=np.float32)
        for _ in range(layers):
            py_emu.kernel("attn_dense", rest_us)
            py_emu.dist.all_reduce(buf, nbytes=524288, group=local_grp)
            py_emu.dist.all_gather(buf, nbytes=1048576)
            py_emu.kernel("moe_decode", moe_us)
            py_emu.dist.reduce_scatter(buf16, nbytes=1048576)
        py_emu.cuda.synchronize()
    return py_emu.run(fn, R, None, net_us=net_us_simple, net_cost=net_cost_graph)[1].total


if __name__ == "__main__":
    out = subprocess.check_output([str(REPO / "cpp" / "bench_cpp")], text=True)
    cpp_stats = {}
    for line in out.strip().splitlines():
        parts = line.split()
        kv = dict(p.split("=") for p in parts if "=" in p)
        key = line.split(":")[0].strip()
        cpp_stats[key] = (float(kv.get("sim_us", kv.get("out0"))), float(kv["wall_ms"]))

    py_fsdp_us, py_fsdp_ms = bench_py(20, run_fsdp2_py)
    py_tbo_us, py_tbo_ms = bench_py(15, run_tbo16_py)
    py_pp_us, py_pp_ms = bench_py(20, run_pp_1f1b_py)
    py_io_us, py_io_ms = bench_py(30, run_offload_ckpt_py)
    py_cp_us, py_cp_ms = bench_py(15, run_cp_ring_py)
    py_ep_us, py_ep_ms = bench_py(15, lambda: run_ep_moe_py(xnode=False))
    py_epx_us, py_epx_ms = bench_py(10, lambda: run_ep_moe_py(xnode=True))
    py_xn_us, py_xn_ms = bench_py(15, run_xnode_hier16_py)
    py_sg_us, py_sg_ms = bench_py(10, run_sglang16_py)

    S16 = np.full((16, 16), 4e6, dtype=np.float64)
    np.fill_diagonal(S16, 16e6)
    p_a2a = gpu.C["moe_train"]["B"]["a2a"]
    py_a2a_out, py_a2a_ms = bench_py(80, lambda: gpu.a2a_us(S16, 60.0)[0])
    cpp_a2a_py_out, cpp_a2a_py_ms = bench_py(400, lambda: emu_cpp.a2a_us_cpp(S16, p_a2a, 60.0)[0])
    py_a2ax_out, py_a2ax_ms = bench_py(80, lambda: gpu.a2a_xnode_us(S16, node_size=8, lat_us=60.0)[0])
    cpp_a2ax_py_out, cpp_a2ax_py_ms = bench_py(400, lambda: emu_cpp.a2a_xnode_us_cpp(S16, p_a2a, node_size=8, lat_us=60.0)[0])

    rows = [
        ("FSDP2-8GPU (24L)", py_fsdp_us, py_fsdp_ms, cpp_stats["FSDP2-8GPU (24L)"]),
        ("TBO-16GPU (20L)", py_tbo_us, py_tbo_ms, cpp_stats["TBO-16GPU (20L)"]),
        ("PP-1F1B-8GPU (16mb)", py_pp_us, py_pp_ms, cpp_stats["PP-1F1B-8GPU (16mb)"]),
        ("OffloadCkpt-4GPU (16s)", py_io_us, py_io_ms, cpp_stats["OffloadCkpt-4GPU (16s)"]),
        ("CP-Ring-8GPU (12L)", py_cp_us, py_cp_ms, cpp_stats["CP-Ring-8GPU (12L)"]),
        ("EP-MoE-8GPU (12L)", py_ep_us, py_ep_ms, cpp_stats["EP-MoE-8GPU (12L)"]),
        ("EP-XNode-8GPU (12L)", py_epx_us, py_epx_ms, cpp_stats["EP-XNode-8GPU (12L)"]),
        ("XNode-Hier-16GPU (24L)", py_xn_us, py_xn_ms, cpp_stats["XNode-Hier-16GPU (24L)"]),
        ("SGLang-397B-16GPU (60L)", py_sg_us, py_sg_ms, cpp_stats["SGLang-397B-16GPU (60L)"]),
        ("a2a_us Fluid (16GPU)", py_a2a_out, py_a2a_ms, cpp_stats["a2a_us Fluid (16GPU)"]),
        ("a2a_xnode_us (16GPU)", py_a2ax_out, py_a2ax_ms, cpp_stats["a2a_xnode_us (16GPU)"]),
    ]

    print(f"{'Workload':26s} {'Py sim_us':>13s} {'Cpp sim_us':>13s} {'Diff':>9s} {'Py ms':>8s} {'Cpp ms':>8s} {'Speedup':>9s}")
    print("-" * 92)
    for name, py_u, py_m, (cpp_u, cpp_m) in rows:
        diff = abs(py_u - cpp_u)
        assert diff <= 1e-3, f"{name}: py={py_u} vs cpp={cpp_u}"
        print(f"{name:26s} {py_u:13.4f} {cpp_u:13.4f} {diff:9.2e} {py_m:8.3f} {cpp_m:8.4f} {py_m / cpp_m:8.1f}x")
    assert abs(py_a2a_out - cpp_a2a_py_out) <= 1e-6
    assert abs(py_a2ax_out - cpp_a2ax_py_out) <= 1e-6
    print(f"\nPython->C++ a2a_us_cpp (ctypes):       {cpp_a2a_py_ms:.4f} ms ({py_a2a_ms / cpp_a2a_py_ms:.1f}x vs Python)")
    print(f"Python->C++ a2a_xnode_us_cpp (ctypes): {cpp_a2ax_py_ms:.4f} ms ({py_a2ax_ms / cpp_a2ax_py_ms:.1f}x vs Python)")
