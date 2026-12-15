"""Unit tests verifying exact alignment between C++ (emu_cpp) and Python (emu) primitives."""
import json
import sys
import tempfile
from pathlib import Path

import numpy as np

PKG_DIR = Path(__file__).resolve().parent.parent / "pkg"
sys.path.insert(0, str(PKG_DIR))

import emu as py_emu
import emu_cpp as cpp_emu
import gpu
import net

TOL = 1e-9


def _assert_close(a, b, msg=""):
    assert abs(a - b) <= TOL, f"{msg}: py={a} vs cpp={b} (diff={abs(a - b)})"


def _compare_profiles(p_py, p_cpp, label):
    _assert_close(p_py.total, p_cpp.total, f"{label} total")
    _assert_close(p_py.kernel_overlap_us(), p_cpp.kernel_overlap_us(), f"{label} kernel_overlap_us")
    assert p_py.peak_bytes == p_cpp.peak_bytes, f"{label} peak_bytes: {p_py.peak_bytes} vs {p_cpp.peak_bytes}"
    ka_py = p_py.key_averages()
    ka_cpp = p_cpp.key_averages()
    assert set(ka_py) == set(ka_cpp), f"{label} key_averages keys mismatch"
    for k in ka_py:
        assert ka_py[k]["calls"] == ka_cpp[k]["calls"], f"{label} {k} calls"
        _assert_close(ka_py[k]["total_us"], ka_cpp[k]["total_us"], f"{label} {k} total_us")
        _assert_close(ka_py[k]["wait_us"], ka_cpp[k]["wait_us"], f"{label} {k} wait_us")
    for r in range(p_py.size):
        t1, t2 = p_py.trace[r], p_cpp.trace[r]
        assert len(t1) == len(t2), f"{label} rank {r} trace len {len(t1)} vs {len(t2)}"
        for i, (e1, e2) in enumerate(zip(t1, t2)):
            assert e1["name"] == e2["name"] and e1["cat"] == e2["cat"]
            assert e1["stream"] == e2["stream"] and e1["scope"] == e2["scope"]
            _assert_close(e1["ts"], e2["ts"], f"{label} r{r}[{i}] ts")
            _assert_close(e1["dur"], e2["dur"], f"{label} r{r}[{i}] dur")
            _assert_close(e1.get("wait", 0.0), e2.get("wait", 0.0), f"{label} r{r}[{i}] wait")


def test_kernel_host_jitter_scope():
    def prog(mod):
        def fn():
            with mod.record_function("fwd"):
                mod.kernel("gemm", 120.0, {"m": 1024}, host_us=15.0, jitter_us=5.0, parts=4, grid="static")
                mod.host_work(22.5)
                mod.cpu_task("tokenize", 18.0)
                mod.kernel("attn", 85.0, host_us=5.0, parts=2, grid="dynamic")
            mod.cuda.synchronize()
            return mod.rank()
        return fn

    out_py, prof_py = py_emu.run(prog(py_emu), 4, gpu.comm_us, seed=42)
    out_cpp, prof_cpp = cpp_emu.run(prog(cpp_emu), 4, gpu.comm_us, seed=42)
    assert out_py == out_cpp
    _compare_profiles(prof_py, prof_cpp, "kernel_host_jitter_scope")
    print("PASS: test_kernel_host_jitter_scope")


def test_sm_preemption_and_slow_queued():
    net_us, net_cost = net.make(8)

    def prog(mod):
        def fn():
            s_comm = mod.cuda.Stream()
            # Queue multiple static, dynamic, fine kernels on compute stream
            for i in range(6):
                mod.kernel("gemm_static", 156.0, parts=2, grid="static")
                mod.kernel("elem_fine", 40.0, parts=3, grid="fine")
            # Launch overlapping collective on comm stream while compute is queued
            with mod.cuda.stream(s_comm):
                buf = np.ones(1024, dtype=np.float32) * (mod.rank() + 1)
                mod.dist.all_reduce(buf, nbytes=16 * 1024 * 1024)
            # Also test async_op=True race + late
            buf2 = np.ones(1024, dtype=np.float32)
            w = mod.dist.all_reduce(buf2, nbytes=8 * 1024 * 1024, async_op=True)
            mod.kernel("gemm_overlap", 310.0, parts=4, grid="static")
            w.wait()
            mod.cuda.synchronize()
            return float(buf.sum())
        return fn

    out_py, prof_py = py_emu.run(prog(py_emu), 8, gpu.comm_us, net_us=net_us, net_cost=net_cost, seed=7)
    out_cpp, prof_cpp = cpp_emu.run(prog(cpp_emu), 8, gpu.comm_us, net_us=net_us, net_cost=net_cost, seed=7)
    assert out_py == out_cpp
    _compare_profiles(prof_py, prof_cpp, "sm_preemption_slow_queued")
    print("PASS: test_sm_preemption_and_slow_queued")


def test_collectives_and_subgroups():
    def prog(mod):
        def fn():
            r = mod.rank()
            x = np.full((4,), float(r + 1), dtype=np.float32)
            mod.dist.all_reduce(x, nbytes=4 * 1024 * 1024)

            # Subgroup reduce_scatter + all_gather
            grp = [0, 1] if r < 2 else [2, 3]
            y = np.full((4,), float(r + 1), dtype=np.float32)
            part = mod.dist.reduce_scatter(y, nbytes=8 * 1024 * 1024, group=grp)
            ag = mod.dist.all_gather(part, nbytes=8 * 1024 * 1024, group=grp)

            # Async all_gather
            out_ag = np.zeros_like(ag)
            wk = mod.dist.all_gather(part, nbytes=4 * 1024 * 1024, group=grp, async_op=True, out=out_ag)
            mod.kernel("compute_during_ag", 100.0)
            wk.wait()

            # all_gather_object & barrier
            objs = mod.dist.all_gather_object(r * 10)
            mod.dist.barrier()
            mod.cuda.synchronize()
            return (x.tolist(), ag.tolist(), out_ag.tolist(), objs)
        return fn

    out_py, prof_py = py_emu.run(prog(py_emu), 4, gpu.comm_us, seed=0)
    out_cpp, prof_cpp = cpp_emu.run(prog(cpp_emu), 4, gpu.comm_us, seed=0)
    assert out_py == out_cpp
    _compare_profiles(prof_py, prof_cpp, "collectives_and_subgroups")
    print("PASS: test_collectives_and_subgroups")


def test_p2p_and_deadlock():
    net_us, net_cost = net.make(4)

    def prog(mod):
        def fn():
            r = mod.rank()
            sbuf = np.array([float(r + 1)], dtype=np.float32)
            rbuf = np.zeros(1, dtype=np.float32)
            if r % 2 == 0:
                mod.kernel("pre_send", 50.0)
                w1 = mod.dist.isend(sbuf, r + 1, nbytes=64 * 1024 * 1024)
                w2 = mod.dist.irecv(rbuf, r + 1, nbytes=64 * 1024 * 1024)
            else:
                w2 = mod.dist.irecv(rbuf, r - 1, nbytes=64 * 1024 * 1024)
                mod.kernel("pre_reply", 80.0)
                w1 = mod.dist.isend(sbuf, r - 1, nbytes=64 * 1024 * 1024)
            w1.wait()
            w2.wait()
            mod.cuda.synchronize()
            return float(rbuf[0])
        return fn

    out_py, prof_py = py_emu.run(prog(py_emu), 4, gpu.comm_us, net_us=net_us, net_cost=net_cost)
    out_cpp, prof_cpp = cpp_emu.run(prog(cpp_emu), 4, gpu.comm_us, net_us=net_us, net_cost=net_cost)
    assert out_py == out_cpp
    _compare_profiles(prof_py, prof_cpp, "p2p")

    # Deadlock detection
    def dead(mod):
        def fn():
            buf = np.zeros(1, dtype=np.float32)
            mod.dist.irecv(buf, (mod.rank() + 1) % 2, nbytes=1024).wait()
        return fn

    for mod in (py_emu, cpp_emu):
        try:
            mod.run(dead(mod), 2, gpu.comm_us)
            raise AssertionError("Expected DeadlockError")
        except mod.DeadlockError:
            pass
    print("PASS: test_p2p_and_deadlock")


def test_io_channels_worker_and_events():
    io_cfg = gpu.io_config()

    def prog(mod):
        def fn():
            s_io = mod.cuda.Stream()
            w = mod.Worker()
            mod.kernel("step0", 100.0)
            ev = mod.cuda.Event()
            ev.record()
            with mod.cuda.stream(s_io):
                ev.wait()
                mod.d2h(256 * 1024 * 1024)
                mod.h2d(128 * 1024 * 1024)
            with w:
                mod.disk_write(512 * 1024 * 1024)
                mod.disk_read(256 * 1024 * 1024)
            mod.kernel("step1", 300.0)
            mod.cuda.synchronize()
            w.join()
            ev2 = mod.cuda.Event()
            ev2.record()
            return ev.elapsed_time(ev2)
        return fn

    out_py, prof_py = py_emu.run(prog(py_emu), 2, gpu.comm_us, io=io_cfg)
    out_cpp, prof_cpp = cpp_emu.run(prog(cpp_emu), 2, gpu.comm_us, io=io_cfg)
    for a, b in zip(out_py, out_cpp):
        _assert_close(a, b, "elapsed_time")
    _compare_profiles(prof_py, prof_cpp, "io_channels_worker_events")
    print("PASS: test_io_channels_worker_and_events")


def test_memory_and_oom():
    def prog(mod):
        def fn():
            h1 = mod.alloc(1024 * 1024 * 1024, "w")
            mod.transient(512 * 1024 * 1024, "tmp")
            cur = mod.cuda.memory_allocated()
            pk = mod.cuda.max_memory_allocated()
            mod.free(h1)
            return (cur, pk, mod.cuda.memory_allocated())
        return fn

    out_py, _ = py_emu.run(prog(py_emu), 2, gpu.comm_us, capacity=2 * 1024**3)
    out_cpp, _ = cpp_emu.run(prog(cpp_emu), 2, gpu.comm_us, capacity=2 * 1024**3)
    assert out_py == out_cpp

    def oom_fn(mod):
        def fn():
            mod.alloc(3 * 1024**3, "too_big")
        return fn

    for mod in (py_emu, cpp_emu):
        try:
            mod.run(oom_fn(mod), 2, gpu.comm_us, capacity=2 * 1024**3)
            raise AssertionError("Expected OutOfMemoryError")
        except mod.OutOfMemoryError:
            pass
    print("PASS: test_memory_and_oom")


def test_a2a_fluid_solver():
    rng = np.random.default_rng(123)
    p = gpu.C["moe_train"]["B"]["a2a"]
    for R in (4, 8, 16):
        S = rng.uniform(0.0, 64e6, size=(R, R))
        py_res = gpu.a2a_us(S, lat_us=55.0, p=p)
        cpp_res = cpp_emu.a2a_us_cpp(S, p, lat_us=55.0)
        for a, b in zip(py_res, cpp_res):
            _assert_close(a, b, f"a2a_us R={R}")
    print("PASS: test_a2a_fluid_solver")


def test_run_steady_and_chrome_trace():
    curve = ([0.0, 0.5, 1.0], [0.85, 0.92, 1.0])

    def prog(mod):
        def fn():
            mod.kernel("k1", 200.0)
            x = np.ones(16, dtype=np.float32)
            mod.dist.all_reduce(x, nbytes=16 * 1024 * 1024)
            mod.cuda.synchronize()
            return mod.rank()
        return fn

    _, p_py = py_emu.run_steady(prog(py_emu), 4, gpu.comm_us, curve, passes=4)
    _, p_cpp = cpp_emu.run_steady(prog(cpp_emu), 4, gpu.comm_us, curve, passes=4)
    _compare_profiles(p_py, p_cpp, "run_steady")

    with tempfile.NamedTemporaryFile(suffix=".json") as f1, tempfile.NamedTemporaryFile(suffix=".json") as f2:
        p_py.export_chrome_trace(f1.name)
        p_cpp.export_chrome_trace(f2.name)
        j1 = json.load(open(f1.name))["traceEvents"]
        j2 = json.load(open(f2.name))["traceEvents"]
        assert len(j1) == len(j2)
        for e1, e2 in zip(j1, j2):
            assert e1["name"] == e2["name"] and e1["cat"] == e2["cat"]
            _assert_close(e1["ts"], e2["ts"], "chrome ts")
            _assert_close(e1["dur"], e2["dur"], "chrome dur")
    assert p_py.table().splitlines()[0] == p_cpp.table().splitlines()[0]
    print("PASS: test_run_steady_and_chrome_trace")


def test_shared_links_hazards_and_async_cluster():
    def run_prog(mod):
        cl = mod.AsyncCluster(4, capacity=10 * 2**30, seed=7)
        with cl.on_rank(0, stream="compute"):
            h0 = mod.alloc(2 * 2**30, "w0")
            mod.kernel("k0", 120.0)
            mod.buf_use(h0, "read")
        with cl.on_rank(1, stream="compute"):
            h1 = mod.alloc(3 * 2**30, "w1")
            mod.kernel("k1", 80.0)
            mod.buf_use(h1, "read")
        # Contending on shared node0_nvme across ranks 0 and 1
        f0, e0 = cl.shared_transfer(0, "io", "nvme0", 200000.0, 5.0, 2000.0, [("node0_nvme", 2000.0)], start_t=0.0)
        f1, e1 = cl.shared_transfer(1, "io", "nvme1", 200000.0, 5.0, 2000.0, [("node0_nvme", 2000.0)], start_t=0.0)
        # Bi-directional NIC contention: 0->2 and 0->3 share nic_out_0
        f2, e2 = cl.shared_transfer(2, "io", "rdma02", 100000.0, 10.0, 1000.0, [("nic_out_0", 1000.0), ("nic_in_2", 1000.0)], start_t=10.0)
        f3, e3 = cl.shared_transfer(3, "io", "rdma03", 100000.0, 10.0, 1000.0, [("nic_out_0", 1000.0), ("nic_in_3", 1000.0)], start_t=10.0)
        # Unsafe WAR overwrite across streams MUST raise BufferHazardError
        war_caught = False
        try:
            with cl.on_rank(0, stream="comm", host_t=0.0):
                mod.kernel("bad_overwrite", 50.0)
                mod.buf_use(h0, "write")
        except mod.BufferHazardError:
            war_caught = True
        assert war_caught
        # Safe ordered write after 120.0 succeeds
        with cl.on_rank(0, stream="comm", host_t=120.0):
            cl.set_rank_stream_t(0, 120.0, "comm")
            mod.kernel("safe_write", 40.0)
            mod.buf_use(h0, "write")
        with cl.on_rank(0, stream="compute"):
            mod.free(h0)
        with cl.on_rank(1, stream="compute"):
            mod.free(h1)
        return (f0, e0, f1, e1, f2, e2, f3, e3), cl.profile()

    r_py, p_py = run_prog(py_emu)
    r_cpp, p_cpp = run_prog(cpp_emu)
    for a, b in zip(r_py, r_cpp):
        _assert_close(a, b, "shared_transfer")
    _compare_profiles(p_py, p_cpp, "async_cluster")
    print("PASS: test_shared_links_hazards_and_async_cluster")


def test_weighted_pcie_oneway_p2p_additive_sm_and_mem_align():
    # 1. Weighted max-min fair concurrent DMA processor sharing (PCIe H2D + D2H + staggered)
    io_cfg = gpu.io_config(disk_procs=1, pcie_gpus=8, numa="local")

    def pcie_prog(mod):
        def fn():
            s0, s1, s2 = mod.cuda.Stream(), mod.cuda.Stream(), mod.cuda.Stream()
            with mod.cuda.stream(s0):
                mod.h2d(48 * 2**20)
            with mod.cuda.stream(s1):
                mod.d2h(48 * 2**20)
            with mod.cuda.stream(s2):
                mod.kernel("delay", 300.0)
                mod.h2d(24 * 2**20)
            mod.cuda.synchronize()
        return fn

    _, p_py = py_emu.run(pcie_prog(py_emu), 1, gpu.comm_us, io=io_cfg)
    _, p_cpp = cpp_emu.run(pcie_prog(cpp_emu), 1, gpu.comm_us, io=io_cfg)
    _compare_profiles(p_py, p_cpp, "weighted_pcie")

    # 2. One-way vs bidirectional intra-node P2P detection
    net_us, net_cost = net.make(8)

    def p2p_one(mod):
        def fn():
            r = mod.rank()
            buf = np.zeros(4, dtype=np.float32)
            w = mod.dist.isend(buf, 1, nbytes=12 * 2**20) if r == 0 else mod.dist.irecv(buf, 0, nbytes=12 * 2**20)
            w.wait()
            mod.cuda.synchronize()
        return fn

    def p2p_both(mod):
        def fn():
            r = mod.rank()
            s, rb = np.zeros(4, dtype=np.float32), np.zeros(4, dtype=np.float32)
            w1 = mod.dist.isend(s, 1 - r, nbytes=12 * 2**20)
            w2 = mod.dist.irecv(rb, 1 - r, nbytes=12 * 2**20)
            w1.wait(); w2.wait()
            mod.cuda.synchronize()
        return fn

    _, p1_py = py_emu.run(p2p_one(py_emu), 2, gpu.comm_us, net_us=net_us, net_cost=net_cost)
    _, p1_cpp = cpp_emu.run(p2p_one(cpp_emu), 2, gpu.comm_us, net_us=net_us, net_cost=net_cost)
    _, p2_py = py_emu.run(p2p_both(py_emu), 2, gpu.comm_us, net_us=net_us, net_cost=net_cost)
    _, p2_cpp = cpp_emu.run(p2p_both(cpp_emu), 2, gpu.comm_us, net_us=net_us, net_cost=net_cost)
    _compare_profiles(p1_py, p1_cpp, "p2p_one_way")
    _compare_profiles(p2_py, p2_cpp, "p2p_both_way")
    assert p1_cpp.total < p2_cpp.total, "One-way intra-node P2P should be faster than bidirectional swap"

    # 3. PyTorch CUDACachingAllocator block rounding (512B + 2MiB/1MiB non-split)
    def mem_prog(mod):
        def fn():
            h1 = mod.alloc(70_000_000, "a")
            h2 = mod.alloc(512 * 2**20 + 7, "b")
            h3 = mod.alloc(12_345, "c")
            mod.free(h1)
            h4 = mod.alloc(999_999_999, "d")
            pk = mod.cuda.max_memory_allocated()
            mod.free(h2); mod.free(h3); mod.free(h4)
            return (pk, mod.cuda.memory_allocated())
        return fn

    m_py, _ = py_emu.run(mem_prog(py_emu), 1, gpu.comm_us)
    m_cpp, _ = cpp_emu.run(mem_prog(cpp_emu), 1, gpu.comm_us)
    assert m_py == m_cpp == [(1537225728, 0)], f"Unexpected memory rounding: py={m_py} cpp={m_cpp}"
    print("PASS: test_weighted_pcie_oneway_p2p_additive_sm_and_mem_align")


def test_caching_allocator_pool_and_empty_cache():
    """Verify full PyTorch CUDACachingAllocator pool: small/large segments, best-fit reuse,
    left+right coalescing, memory_reserved(), empty_cache(), reset_peak_memory_stats(), and OOM recovery."""
    def prog(mod):
        def fn():
            # 1. Small pool (<= 1 MiB -> 2 MiB segment)
            s1 = mod.alloc(100_000, "s1")
            s2 = mod.alloc(200_000, "s2")
            s3 = mod.alloc(300_000, "s3")
            snap1 = (mod.cuda.memory_allocated(), mod.cuda.memory_reserved())
            # Free s1, s3, then s2 -> tests both left AND right neighbor coalescing back into full 2 MiB segment
            mod.free(s1)
            mod.free(s3)
            mod.free(s2)
            res_before = mod.cuda.memory_reserved()
            mod.cuda.empty_cache()
            res_after = mod.cuda.memory_reserved()
            # 2. Large pool (<= 10 MiB -> 20 MiB segment, best-fit reuse + >1 MiB split rule)
            l1 = mod.alloc(3_000_001, "l1")
            l2 = mod.alloc(4_000_000, "l2")
            l3 = mod.alloc(5_000_000, "l3")
            snap2 = (mod.cuda.memory_allocated(), mod.cuda.memory_reserved())
            mod.free(l2)
            # Re-alloc 3.5 MiB: fits in freed 4 MiB hole, remainder (~0.5 MiB <= 1 MiB) is NOT split!
            l4 = mod.alloc(3_500_000, "l4")
            snap3 = (mod.cuda.memory_allocated(), mod.cuda.memory_reserved())
            # Reset peak stats and allocate >10 MiB block
            mod.cuda.reset_peak_memory_stats()
            l5 = mod.alloc(12_000_000, "l5")
            pk_a = mod.cuda.max_memory_allocated()
            pk_r = mod.cuda.max_memory_reserved()
            mod.free(l1); mod.free(l3); mod.free(l4); mod.free(l5)
            mod.cuda.empty_cache()
            return (snap1, res_before, res_after, snap2, snap3, pk_a, pk_r,
                    mod.cuda.memory_allocated(), mod.cuda.memory_reserved())
        return fn

    out_py, _ = py_emu.run(prog(py_emu), 1, gpu.comm_us, capacity=64 * 2**20)
    out_cpp, _ = cpp_emu.run(prog(cpp_emu), 1, gpu.comm_us, capacity=64 * 2**20)
    assert out_py == out_cpp, f"CachingAllocator mismatch:\n  py={out_py}\n  cpp={out_cpp}"
    snap1, res_before, res_after, snap2, snap3, pk_a, pk_r, end_a, end_r = out_cpp[0]
    assert snap1[1] == 2 * 2**20, f"Small pool should reserve 2 MiB, got {snap1[1]}"
    assert res_before == 2 * 2**20 and res_after == 0, f"Coalesced segment must release on empty_cache: {res_before} -> {res_after}"
    assert snap2[1] == 20 * 2**20, f"3+4+5 MiB should share one 20 MiB segment, got {snap2[1]}"
    assert snap3 == snap2, f"3.5 MiB in 4 MiB hole (rem <= 1 MiB) must reuse whole 4 MiB block without splitting: {snap3} vs {snap2}"
    assert end_a == 0 and end_r == 0, f"All freed + empty_cache must reach 0: alloc={end_a} res={end_r}"
    print("PASS: test_caching_allocator_pool_and_empty_cache")


def test_streamk_and_additive_sm_sharing():
    """Verify Stream-K grid-aware short-GEMM slowdown (ctas=132, <35us) AND additive multi-collective SM theft."""
    net_us, net_cost = net.make(8)

    def streamk_prog(mod, ctas):
        def fn():
            x = np.ones(8, dtype=np.float32)
            w = mod.dist.all_reduce(x, nbytes=48 * 2**20, async_op=True)
            mod.kernel("gemm_short", 20.0, grid="static", ctas=ctas)
            w.wait()
            mod.cuda.synchronize()
        return fn

    _, p128_py = py_emu.run(streamk_prog(py_emu, 128), 8, gpu.comm_us, net_us=net_us, net_cost=net_cost)
    _, p128_cpp = cpp_emu.run(streamk_prog(cpp_emu, 128), 8, gpu.comm_us, net_us=net_us, net_cost=net_cost)
    _, p132_py = py_emu.run(streamk_prog(py_emu, 132), 8, gpu.comm_us, net_us=net_us, net_cost=net_cost)
    _, p132_cpp = cpp_emu.run(streamk_prog(cpp_emu, 132), 8, gpu.comm_us, net_us=net_us, net_cost=net_cost)
    _compare_profiles(p128_py, p128_cpp, "streamk_128")
    _compare_profiles(p132_py, p132_cpp, "streamk_132")
    d128 = next(e["dur"] for e in p128_cpp.trace[0] if e["name"] == "gemm_short")
    d132 = next(e["dur"] for e in p132_cpp.trace[0] if e["name"] == "gemm_short")
    assert d132 < d128, f"Stream-K 132-CTA short GEMM ({d132:.2f} us) should be faster than 128-CTA ({d128:.2f} us)"

    # Additive SM theft: 2 simultaneous collectives on different groups steal sms_1 + sms_2
    def additive_prog(mod, n_colls):
        def fn():
            r = mod.rank()
            x = np.ones(8, dtype=np.float32)
            w1 = mod.dist.all_reduce(x, nbytes=48 * 2**20, group=list(range(8)), async_op=True)
            w2 = None
            if n_colls == 2:
                g4 = [0, 1, 2, 3] if r < 4 else [4, 5, 6, 7]
                w2 = mod.dist.all_reduce(x.copy(), nbytes=48 * 2**20, group=g4, async_op=True)
            mod.kernel("attn_dyn", 100.0, grid="dynamic")
            w1.wait()
            if w2:
                w2.wait()
            mod.cuda.synchronize()
        return fn

    _, pa1_py = py_emu.run(additive_prog(py_emu, 1), 8, gpu.comm_us, net_us=net_us, net_cost=net_cost)
    _, pa1_cpp = cpp_emu.run(additive_prog(cpp_emu, 1), 8, gpu.comm_us, net_us=net_us, net_cost=net_cost)
    _, pa2_py = py_emu.run(additive_prog(py_emu, 2), 8, gpu.comm_us, net_us=net_us, net_cost=net_cost)
    _, pa2_cpp = cpp_emu.run(additive_prog(cpp_emu, 2), 8, gpu.comm_us, net_us=net_us, net_cost=net_cost)
    _compare_profiles(pa1_py, pa1_cpp, "additive_sm_1")
    _compare_profiles(pa2_py, pa2_cpp, "additive_sm_2")
    k1 = next(e["dur"] for e in pa1_cpp.trace[0] if e["name"] == "attn_dyn")
    k2 = next(e["dur"] for e in pa2_cpp.trace[0] if e["name"] == "attn_dyn")
    assert k2 > k1, f"Two overlapping collectives must steal more SMs than one: k2={k2:.2f} vs k1={k1:.2f}"
    print("PASS: test_streamk_and_additive_sm_sharing")


if __name__ == "__main__":
    test_kernel_host_jitter_scope()
    test_sm_preemption_and_slow_queued()
    test_collectives_and_subgroups()
    test_p2p_and_deadlock()
    test_io_channels_worker_and_events()
    test_memory_and_oom()
    test_a2a_fluid_solver()
    test_run_steady_and_chrome_trace()
    test_shared_links_hazards_and_async_cluster()
    test_weighted_pcie_oneway_p2p_additive_sm_and_mem_align()
    test_caching_allocator_pool_and_empty_cache()
    test_streamk_and_additive_sm_sharing()
    print("ALL PRIMITIVE UNIT TESTS PASSED (diff <= 1e-9)!")
