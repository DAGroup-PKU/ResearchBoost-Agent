"""Real-GPU primitive unit measurements for the C++ simulator.

torchrun --nproc_per_node 8 gpu_unit.py out.json            (one node)
torchrun --nnodes 2 --nproc_per_node 8 ... gpu_unit.py out.json --xnode   (two nodes, cross-node cases only)

Every case records (a) the inputs the simulator takes as given (a kernel's time when it runs alone, host launch cost)
and (b) the measured time of the composed behaviour. tests/test_cpp_vs_gpu.py predicts (b) from (a) with emu_cpp and
the calibrated tables, then compares. Sizes are chosen off the calibration grid (3 * 2^k bytes) on purpose.
"""
import json
import os
import sys
import time

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.profiler import ProfilerActivity, profile

XNODE = "--xnode" in sys.argv
OUT = sys.argv[1]
dist.init_process_group("nccl")
rk, R = dist.get_rank(), dist.get_world_size()
LR = int(os.environ.get("LOCAL_RANK", rk))
NODE = int(os.environ.get("LOCAL_WORLD_SIZE", R))
torch.cuda.set_device(LR)
bf = dict(device="cuda", dtype=torch.bfloat16)
W = torch.randn(4096, 4096, **bf)
Q = torch.zeros(1024, 4096, **bf)
res = {"world": R, "node": NODE, "device": torch.cuda.get_device_name(), "torch": torch.__version__,
       "nccl": ".".join(map(str, torch.cuda.nccl.version())), "cases": []}


def log(*a):
    if rk == 0:
        print(*a, flush=True)


def sync():
    torch.cuda.synchronize(); dist.barrier(); torch.cuda.synchronize()


def med(v):
    v = sorted(v); return v[len(v) // 2]


def allmax(x):
    t = torch.tensor([float(x)], device="cuda"); dist.all_reduce(t, op=dist.ReduceOp.MAX); return float(t.item())


def gpu_time(f, reps=12, n=7, ahead=True):
    """GPU time per call with the host ahead (queue of GEMMs in front), median of n, max over ranks"""
    f(); sync(); t = []
    for _ in range(n):
        sync()
        if ahead:
            for _ in range(100): Q @ W
        s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        s.record()
        for _ in range(reps): f()
        e.record(); torch.cuda.synchronize(); t.append(s.elapsed_time(e) * 1e3 / reps)
    return allmax(med(t))


def wall(f, n=7):
    """wall time of f() from an idle GPU and idle host (includes launch costs), median, max over ranks"""
    f(); sync(); t = []
    for _ in range(n):
        sync(); a = time.perf_counter(); f(); torch.cuda.synchronize(); t.append((time.perf_counter() - a) * 1e6)
    return allmax(med(t))


def host_launch(f, k=50):
    """host time to enqueue one call (GPU kept busy so the host never waits)"""
    f(); sync(); t = []
    for _ in range(5):
        sync()
        for _ in range(300): Q @ W
        a = time.perf_counter()
        for _ in range(k): f()
        t.append((time.perf_counter() - a) * 1e6 / k); torch.cuda.synchronize()
    return allmax(med(t))


def rec(case, **kw):
    kw["case"] = case; res["cases"].append(kw); log(json.dumps(kw)[:260])


if not XNODE:
    # ------------------------------------------------------------------ 1. kernels: alone, chained, launch-bound
    for rows in (768, 3072):
        X = torch.zeros(rows, 4096, **bf); f = lambda X=X: X @ W  # noqa: E731
        alone = gpu_time(f, reps=1, n=15); host = host_launch(f)
        for nk in (8, 48):
            rec("kernel_chain", kind=f"gemm{rows}", alone_us=alone, host_us=host, n=nk, real_us=wall(lambda: [f() for _ in range(nk)]))
    tiny = torch.zeros(4096, device="cuda"); f = lambda: tiny.add_(1.0)  # noqa: E731
    alone = gpu_time(f, reps=50, n=9, ahead=True); host = host_launch(f)
    for nk in (100, 600):
        rec("kernel_chain", kind="tiny_add", alone_us=alone, host_us=host, n=nk, real_us=wall(lambda: [f() for _ in range(nk)]))

    # ------------------------------------------------------------------ 2. collectives inside one node (all 8 GPUs, and a 4-GPU group)
    g4 = dist.new_group(list(range(4)))
    for nb in [3 * 2**k for k in range(13, 28, 2)]:   # 24 KB .. 384 MB, between the calibrated powers of two
        m = nb // 2; x = torch.zeros(m, **bf); a = torch.zeros(m // R, **bf)
        ops = {"all_reduce": lambda: dist.all_reduce(x), "all_gather": lambda: dist.all_gather_into_tensor(x, a),
               "reduce_scatter": lambda: dist.reduce_scatter_tensor(a, x)}
        for op, f in ops.items():
            rec("coll_node", op=op, ranks=R, bytes=nb, gpu_us=gpu_time(f), host_us=host_launch(f, 20), wall10_us=wall(lambda: [f() for _ in range(10)]))
        if rk < 4:
            x4 = x[: m - m % 4]; a4 = torch.zeros(x4.numel() // 4, **bf)
            ops4 = {"all_reduce": lambda: dist.all_reduce(x4, group=g4), "all_gather": lambda: dist.all_gather_into_tensor(x4, a4, group=g4),
                    "reduce_scatter": lambda: dist.reduce_scatter_tensor(a4, x4, group=g4)}
        for op in ("all_reduce", "all_gather", "reduce_scatter"):
            # ranks 4..7 take part in the timing barriers only
            if rk < 4:
                f = ops4[op]; f(); torch.cuda.synchronize(); t = []
                for _ in range(7):
                    torch.cuda.synchronize()
                    for _ in range(100): Q @ W
                    s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True); s.record()
                    for _ in range(12): f()
                    e.record(); torch.cuda.synchronize(); t.append(s.elapsed_time(e) * 1e3 / 12)
                v = med(t)
            else:
                v = 0.0
            rec("coll_group4", op=op, ranks=4, bytes=nb, gpu_us=allmax(v))
        del x, a

    # ------------------------------------------------------------------ 3. send / receive inside the node (0<->1 ... pairs), one way and both ways
    for nb in [3 * 2**k for k in range(14, 28, 2)]:
        a = torch.zeros(nb // 2, **bf); b = torch.zeros(nb // 2, **bf); peer = rk ^ 1
        one = lambda: [w.wait() for w in dist.batch_isend_irecv([dist.P2POp(dist.isend, a, peer) if rk % 2 == 0 else dist.P2POp(dist.irecv, b, peer)])]  # noqa: E731
        both = lambda: [w.wait() for w in dist.batch_isend_irecv([dist.P2POp(dist.isend, a, peer), dist.P2POp(dist.irecv, b, peer)])]  # noqa: E731
        rec("p2p_node", bytes=nb, one_gpu_us=gpu_time(one), both_gpu_us=gpu_time(both), one_wall_us=wall(one))

    # ------------------------------------------------------------------ 4. PCIe: one GPU alone, both directions at once, all 8 GPUs at once
    S0, S1 = torch.cuda.Stream(), torch.cuda.Stream()
    for mb in (48, 384):
        n = mb * 2**20
        g, g2 = torch.empty(n, dtype=torch.uint8, device="cuda"), torch.empty(n, dtype=torch.uint8, device="cuda")
        c, c2 = torch.empty(n, dtype=torch.uint8).pin_memory(), torch.empty(n, dtype=torch.uint8).pin_memory()
        h = lambda: g.copy_(c, non_blocking=True)  # noqa: E731
        d = lambda: c2.copy_(g2, non_blocking=True)  # noqa: E731

        def both():
            with torch.cuda.stream(S0): g.copy_(c, non_blocking=True)
            with torch.cuda.stream(S1): c2.copy_(g2, non_blocking=True)

        def two_h2d():   # two H2D copies on two streams of one GPU: do they share the link?
            with torch.cuda.stream(S0): g.copy_(c, non_blocking=True)
            with torch.cuda.stream(S1): g2.copy_(c2, non_blocking=True)
        solo = lambda f: (lambda: f() if rk == 0 else None)  # noqa: E731
        rec("pcie", bytes=n, h2d_alone_us=wall(solo(h)), d2h_alone_us=wall(solo(d)), both_alone_us=wall(solo(both)),
            two_h2d_alone_us=wall(solo(two_h2d)), h2d_all8_us=wall(h), d2h_all8_us=wall(d), both_all8_us=wall(both))
        del g, g2, c, c2

    # ------------------------------------------------------------------ 5. local disk: write + fsync, read back cold; 1, 4 and 8 writer processes
    dd = "/work/out/disk_unit"; os.makedirs(dd, exist_ok=True)
    nb = 768 * 2**20; buf = os.urandom(16 * 2**20) * 48
    for procs in (1, 4, 8):
        fn = f"{dd}/r{rk}.bin"; act = rk < procs; sync(); a = time.perf_counter()
        if act:
            fd = os.open(fn, os.O_WRONLY | os.O_CREAT | os.O_TRUNC); os.write(fd, buf); os.fsync(fd); os.close(fd)
        tw = (time.perf_counter() - a) * 1e6 if act else 0.0; sync()
        if act:
            fd = os.open(fn, os.O_RDONLY); os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED); os.close(fd)
        sync(); a = time.perf_counter()
        if act:
            fd = os.open(fn, os.O_RDONLY); n = 0
            while True:
                b = os.read(fd, 64 * 2**20)
                if not b: break
                n += len(b)
            os.close(fd)
        tr = (time.perf_counter() - a) * 1e6 if act else 0.0; sync()
        rec("disk", procs=procs, bytes=nb, write_us=allmax(tw), read_us=allmax(tr))
        if act: os.remove(fn)
    del buf

    # ------------------------------------------------------------------ 6. SM sharing: a compute kernel alone vs while a collective runs on another stream
    s2, cur = torch.cuda.Stream(), torch.cuda.current_stream()
    K = {}
    for r in (192, 896, 3072, 6144):
        X = torch.zeros(r, 4096, **bf); K[f"gemm{r}"] = ("static", lambda X=X: X @ W)
    E = torch.zeros(1536, 12288, **bf); qq = torch.randn(1, 24, 3072, 128, **bf)
    K["silu"] = ("fine", lambda: F.silu(E)); K["sdpa"] = ("dynamic", lambda: F.scaled_dot_product_attention(qq, qq, qq, is_causal=True))
    xc = torch.zeros(48 * 2**20 // 2, **bf); coll = lambda: dist.all_reduce(xc)  # noqa: E731
    coll(); sync()
    for name, (grid, f) in K.items():
        for op in (None, coll):
            f(); sync()
            with profile(activities=[ProfilerActivity.CUDA]) as p:
                for _ in range(100): Q @ W
                ev = cur.record_event()
                with torch.cuda.stream(s2):
                    s2.wait_event(ev)
                    for _ in range(20 if op else 0): op()
                for _ in range(40): f()
                torch.cuda.synchronize()
            fn = f"/tmp/smu{rk}.json"; p.export_chrome_trace(fn)
            evs = [e for e in json.load(open(fn))["traceEvents"] if e.get("cat") == "kernel"]
            cc = sorted((float(e["ts"]), float(e["ts"]) + float(e["dur"])) for e in evs if "nccl" in e["name"])
            g = sorted((e for e in evs if "nccl" not in e["name"]), key=lambda e: float(e["ts"]))[100:]
            big = max({e["name"] for e in g}, key=lambda m: sum(float(e["dur"]) for e in g if e["name"] == m)); g = [e for e in g if e["name"] == big]
            full, free = [], []
            for e in g:
                a0, b0 = float(e["ts"]), float(e["ts"]) + float(e["dur"]); ov = sum(max(0, min(b0, y) - max(a0, x)) for x, y in cc) / (b0 - a0)
                (full if ov > .97 else free if ov < .03 else []).append(b0 - a0)
            if op is None:
                alone = med(free)
            else:
                rec("sm_share", kernel=name, grid=grid, alone_us=alone, with_us=med(full) if full else None, n_with=len(full),
                    nccl_us=med([y - x for x, y in cc]) if cc else None, grid_dims=g[0]["args"].get("grid"))

    # ------------------------------------------------------------------ 7. composed: L blocks of GEMMs, all_reduce after each, serial vs async (two halves)
    for rows, reps, nb in ((1536, 4, 3 * 2**21), (768, 6, 3 * 2**23), (3072, 2, 3 * 2**19)):
        X = torch.zeros(rows, 4096, **bf); Xh = torch.zeros(rows // 2, 4096, **bf); L = 12
        x1 = torch.zeros(nb // 2, **bf); xh = [torch.zeros(nb // 4, **bf), torch.zeros(nb // 4, **bf)]
        kq = gpu_time(lambda: [X @ W for _ in range(reps)], reps=1, n=15); kh = gpu_time(lambda: [Xh @ W for _ in range(reps)], reps=1, n=15)
        hq = host_launch(lambda: X @ W)

        def serial():
            for _ in range(L):
                for _ in range(reps): X @ W
                dist.all_reduce(x1)

        def async_():
            w = [None, None]
            for _ in range(L):
                for h in (0, 1):
                    if w[h]: w[h].wait()
                    for _ in range(reps): Xh @ W
                    w[h] = dist.all_reduce(xh[h], async_op=True)
            [x.wait() for x in w]
        rec("overlap", rows=rows, reps=reps, bytes=nb, L=L, block_us=kq, half_block_us=kh, host_per_kernel_us=hq, serial_us=wall(serial), async_us=wall(async_))

    # ------------------------------------------------------------------ 8. uneven all-to-all over 8 GPUs (seeded matrix)
    gen = torch.Generator().manual_seed(1234)
    for scale in (2**20, 2**23):
        Sm = (torch.rand(R, R, generator=gen) ** 2 * 4 * scale).long() // 2 * 2
        send = Sm[rk].tolist(); recv = Sm[:, rk].tolist()
        a = torch.zeros(sum(send) // 2, **bf); b = torch.zeros(sum(recv) // 2, **bf)
        f = lambda: dist.all_to_all_single(b, a, [v // 2 for v in recv], [v // 2 for v in send])  # noqa: E731
        rec("a2a", matrix=Sm.tolist(), gpu_us=gpu_time(f), host_us=host_launch(f, 20))

    # ------------------------------------------------------------------ 9. memory: peak of an allocation sequence
    torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats(); base = torch.cuda.memory_allocated()
    seq = [3_000_001, 70_000_000, -1, 512 * 2**20 + 7, 12_345, -2, 999_999_999]; live = []; peaks = []
    for s in seq:
        if s < 0: live.pop(0)
        else: live.append(torch.empty(s, dtype=torch.uint8, device="cuda"))
        peaks.append(torch.cuda.max_memory_allocated() - base)
    rec("memory", seq=seq, peaks=peaks, total=torch.cuda.get_device_properties(0).total_memory, free=torch.cuda.mem_get_info()[0])
    del live
else:
    # ------------------------------------------------------------------ cross-node: 16 GPUs, flat collectives, node groups, twin swap
    n = NODE; G = [dist.new_group(list(range(i * n, i * n + n))) for i in range(R // n)]; node = G[rk // n]; twin = (rk + n) % R
    for nb in [3 * 2**k for k in range(13, 28, 2)]:
        m = nb // 2; x = torch.zeros(m, **bf); a = torch.zeros(m // n, **bf); b = torch.zeros(m // n, **bf); af = torch.zeros(m // R, **bf)
        ops = {"flat_all_reduce": lambda: dist.all_reduce(x), "flat_all_gather": lambda: dist.all_gather_into_tensor(x, af),
               "flat_reduce_scatter": lambda: dist.reduce_scatter_tensor(af, x),
               "node_all_reduce": lambda: dist.all_reduce(x, group=node),
               "swap": lambda: [w.wait() for w in dist.batch_isend_irecv([dist.P2POp(dist.isend, a, twin), dist.P2POp(dist.irecv, b, twin)])]}
        for op, f in ops.items():
            rec("xnode", op=op, ranks=R, bytes=nb, gpu_us=gpu_time(f), host_us=host_launch(f, 20))
        del x, a, b, af

if rk == 0:
    json.dump(res, open(OUT, "w"), indent=1)
dist.destroy_process_group()
