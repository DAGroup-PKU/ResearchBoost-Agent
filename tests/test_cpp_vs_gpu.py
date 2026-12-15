"""Real-GPU unit tests for the C++ simulator: predict every held-out case with emu_cpp + a hardware profile and compare.

EMU_PROFILE=pkg/hw/m1.json python3 tests/test_cpp_vs_gpu.py gpu_unit/raw/unit_m2.json gpu_unit/data/gpu_unit_xnode.json gpu_unit/raw/pcie3_local_m2.json ... [--tol 0.10]
EMU_PROFILE=old  ... : the original tables

Profiles are fitted by gpu_unit/fit.py from calibration runs only (power-of-two sizes, other seeds and shapes); every file given
here is a test file (3 * 2^k sizes, other matrices, other kernel shapes, other process counts; 48 / 384 MB rows of the PCIe file).
Inputs the simulator takes as given (a kernel's time alone, host launch cost per call) come from the same GPU run.
"""
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "pkg"))
import emu_cpp as emu  # noqa: E402
import gpu  # noqa: E402
import net  # noqa: E402
import hw_profile as profile  # noqa: E402

TOL = float(sys.argv[sys.argv.index("--tol") + 1]) if "--tol" in sys.argv else 0.10
QUIET = "-q" in sys.argv
NOISE_FILES = sys.argv[sys.argv.index("--noise") + 1: sys.argv.index("--noise") + 3] if "--noise" in sys.argv else []
files = [a for a in sys.argv[1:(sys.argv.index("--noise") if "--noise" in sys.argv else None)] if a.endswith(".json")]
ROWS = []
NEW = profile.NAME != "old"


def check(group, label, sim, real, tol=None):
    tol = TOL if tol is None else tol
    err = sim / real - 1 if real else float("nan")
    ROWS.append((group, label, sim, real, err, abs(err) <= tol))


def run1(fn, R=1, **kw):
    return emu.run(fn, R, gpu.comm_us, **kw)[1].total


U8, C8 = net.make(8)


def _slow(sms, grid, us, ctas=0):
    """same rule as emu.py _slow / emu_core.cpp slow_factor with the active profile's curve"""
    if grid != "static": return 132 / (132 - sms)
    if 132 - sms >= 128: return 1.0
    sk = gpu.C.get("sm", {}).get("streamk_short_ratio", 0.0)
    if sk > 0.0 and ctas == 132 and us < 35.0:
        return float(sk)
    xs, ys = (gpu.C["sm"]["static_us"], gpu.C["sm"]["static_slow"]) if "sm" in gpu.C else ((80, 156, 310, 640, 1280, 2700), (1.95, 1.65, 1.5, 1.38, 1.28, 1.2))
    return float(np.interp(us, xs, ys))


def sim_kernel_chain(c):
    def fn():
        for _ in range(c["n"]): emu.kernel("k", c["alone_us"], host_us=c["host_us"])
        emu.cuda.synchronize()
    return run1(fn)


def sim_coll_wall10(c):
    op, nb = c["op"], c["bytes"]

    def fn():
        x = np.zeros(8)
        for _ in range(10): getattr(emu.dist, op)(x, nbytes=nb)
        emu.cuda.synchronize()
    return emu.run(fn, 8, None, net_us=U8, net_cost=C8)[1].total


def sim_overlap(c, mode):
    L, reps, nb = c["L"], c["reps"], c["bytes"]; hk = c["host_per_kernel_us"]

    def ks(us):
        emu.kernel("k", us, host_us=reps * hk, parts=reps, grid="static")

    def serial():
        for _ in range(L):
            ks(c["block_us"]); emu.dist.all_reduce(np.zeros(1), nb)
        emu.cuda.synchronize()

    def async_():
        w = [None, None]
        for _ in range(L):
            for h in (0, 1):
                if w[h]: w[h].wait()
                ks(c["half_block_us"]); w[h] = emu.dist.all_reduce(np.zeros(1), nb // 2, async_op=True)
        [x.wait() for x in w]; emu.cuda.synchronize()
    return emu.run(serial if mode == "serial" else async_, 8, None, net_us=U8, net_cost=C8)[1].total


def sim_pcie(nbytes, plan, io):
    def fn():
        ss = {}
        for st, kind in plan:
            if st not in ss: ss[st] = emu.cuda.Stream()
            with emu.cuda.stream(ss[st]): getattr(emu, kind)(nbytes)
        emu.cuda.synchronize()
    return run1(fn, io=io)


def sim_disk(c, kind):
    io = gpu.io_config(disk_procs=c["procs"])

    def fn():
        getattr(emu, kind)(c["bytes"]); emu.cuda.synchronize()
    return run1(fn, io=io)


def sim_mem(seq):
    def fn():
        live, peaks = [], []
        for s in seq:
            if s < 0: emu.free(live.pop(0))
            else: live.append(emu.alloc(s))
            peaks.append(emu.cuda.max_memory_allocated())
        return peaks
    return emu.run(fn, 1, gpu.comm_us)[0][0]


SETK = {"1": 1, "2_same": 2, "4_same": 4, "4_spread": 4, "8": 8}
UNMODELED = ("PCIe all 8 GPUs, default placement", "PCIe, pinned memory default")   # first-touch placement differs run to run (not simulatable)


def rows_for(f):
    D = json.load(open(f)); start = len(ROWS)
    if not QUIET: print(f"# {Path(f).name}: torch {D.get('torch')} nccl {D.get('nccl')} {D.get('date', '')}")
    for c in D["cases"]:
        k = c["case"]
        if k == "kernel_chain":
            check("kernel chain (wall, from idle)", f"{c['kind']} x{c['n']}", sim_kernel_chain(c), c["real_us"])
        elif k == "coll_node":
            nb, op = c["bytes"], c["op"]
            check(f"NCCL {op} 8 GPU", f"{nb / 2**20:8.3f} MB", U8(op, nb, list(range(8))), c["gpu_us"])
            check("NCCL host launch (8 GPU)", f"{op} {nb / 2**20:8.3f} MB", C8(op, nb, list(range(8)))[0], c["host_us"], tol=0.5)
            check(f"NCCL {op} 8 GPU x10 wall", f"{nb / 2**20:8.3f} MB", sim_coll_wall10(c), c["wall10_us"])
        elif k == "coll_group4":
            check(f"NCCL {c['op']} 4 GPU (gpu.comm_us)", f"{c['bytes'] / 2**20:8.3f} MB", gpu.comm_us(c["op"], c["bytes"]), c["gpu_us"])
        elif k == "p2p_node":
            nb = c["bytes"]
            check("send/recv in node, both ways (net.py)", f"{nb / 2**20:8.3f} MB", U8("p2p", nb, [0, 1]), c["both_gpu_us"])
            check("send/recv in node, both ways (gpu.comm_us)", f"{nb / 2**20:8.3f} MB", gpu.comm_us("p2p", nb), c["both_gpu_us"])
            check("send/recv in node, one way only (net.py)", f"{nb / 2**20:8.3f} MB", U8("p2p_one_way", nb, [0, 1]), c["one_gpu_us"])
        elif k == "pcie" and "set" in c:   # NUMA-placed PCIe file: 48 / 384 MB rows are test points
            if c["bytes"] not in (48 * 2**20, 384 * 2**20) or c["mem"] == "remote": continue
            n, kk = c["bytes"], SETK[c["set"]]; numa = "local" if c["mem"] == "local" else "one_node"
            if c["set"] in ("2_same", "4_same"): continue   # the model spreads GPUs over both sockets; one-socket sets are calibration-like
            io = gpu.io_config(disk_procs=1, pcie_gpus=kk, numa=numa) if NEW else gpu.io_config(disk_procs=1)
            lab = f"{n >> 20} MB {c['set']} GPUs"
            check(f"PCIe, pinned memory {c['mem']}", lab + " h2d", sim_pcie(n, [("a", "h2d")], io), c["h2d_us"])
            check(f"PCIe, pinned memory {c['mem']}", lab + " d2h", sim_pcie(n, [("a", "d2h")], io), c["d2h_us"])
            check(f"PCIe, pinned memory {c['mem']}", lab + " h2d+d2h", sim_pcie(n, [("a", "h2d"), ("b", "d2h")], io), c["both_us"])
        elif k == "pcie":
            n = c["bytes"]; lab = f"{n >> 20} MB"
            io1 = gpu.io_config(disk_procs=1, pcie_gpus=1) if NEW else gpu.io_config(disk_procs=1)
            io8 = gpu.io_config(disk_procs=1, pcie_gpus=8, numa="one_node") if NEW else gpu.io_config(disk_procs=1)   # this run left placement to first-touch
            check("PCIe one GPU", lab + " h2d", sim_pcie(n, [("a", "h2d")], io1), c["h2d_alone_us"])
            check("PCIe one GPU", lab + " d2h", sim_pcie(n, [("a", "d2h")], io1), c["d2h_alone_us"])
            check("PCIe one GPU", lab + " h2d+d2h at once", sim_pcie(n, [("a", "h2d"), ("b", "d2h")], io1), c["both_alone_us"])
            check("PCIe one GPU", lab + " 2x h2d at once", sim_pcie(n, [("a", "h2d"), ("b", "h2d")], io1), c["two_h2d_alone_us"])
            check("PCIe all 8 GPUs, default placement", lab + " h2d", sim_pcie(n, [("a", "h2d")], io8), c["h2d_all8_us"])
            check("PCIe all 8 GPUs, default placement", lab + " d2h", sim_pcie(n, [("a", "d2h")], io8), c["d2h_all8_us"])
            check("PCIe all 8 GPUs, default placement", lab + " h2d+d2h", sim_pcie(n, [("a", "h2d"), ("b", "d2h")], io8), c["both_all8_us"])
        elif k == "disk":
            check("disk write O_DIRECT", f"{c['procs']} procs x {c['bytes'] >> 20} MB", sim_disk(c, "disk_write"), c["write_us"])
            check("disk read O_DIRECT", f"{c['procs']} procs x {c['bytes'] >> 20} MB", sim_disk(c, "disk_read"), c["read_us"])
        elif k == "sm_share":
            if c["with_us"] is None: continue
            sms = C8("all_reduce", 48 * 2**20, list(range(8)))[1]
            gd = c.get("grid_dims") or []
            ctas = int(np.prod(gd)) if gd else 0
            check("SM sharing (kernel under all_reduce)", f"{c['kernel']:8s} {c['grid']:7s} alone {c['alone_us']:7.1f}", c["alone_us"] * _slow(sms, c["grid"], c["alone_us"], ctas), c["with_us"])
        elif k == "overlap":
            lab = f"{c['rows']}x{c['reps']} {c['bytes'] >> 10} KB"; s, a_ = sim_overlap(c, "serial"), sim_overlap(c, "async")
            check("GEMM+all_reduce serial (8 GPU)", lab, s, c["serial_us"])
            check("GEMM+all_reduce 2-half async (8 GPU)", lab, a_, c["async_us"])
            ROWS.append(("overlap verdict", lab, float(a_ < s), float(c["async_us"] < c["serial_us"]), 0.0, (a_ < s) == (c["async_us"] < c["serial_us"])))
        elif k == "a2a":
            S = np.array(c["matrix"], float)
            check("all_to_all uneven 8 GPU (fluid)", f"total {S.sum() / 2**20:7.1f} MB", max(gpu.a2a_us(S)), c["gpu_us"])
        elif k == "memory":
            sp = sim_mem(c["seq"])
            for i, (a_, b) in enumerate(zip(sp, c["peaks"])):
                check("memory peak after step", f"step {i}", a_, b, tol=0.01)
        elif k == "xnode":
            nb, op = c["bytes"], c["op"]; R, n = c["ranks"], D["node"]
            Ux, Cx = net.make(n)
            if op == "swap": sim = Ux("p2p", nb // n, [0, n])
            elif op.startswith("flat_"): sim = Ux(op[5:], nb, list(range(R)))
            else: sim = Ux(op[5:], nb, list(range(n)))
            check(f"2-node {op} ({R} GPU)", f"{nb / 2**20:8.3f} MB", sim, c["gpu_us"])
    return start


NOISE = {}
if NOISE_FILES:   # same test, same machine, run twice: |real_a / real_b - 1| per row is the repeatability of the hardware itself
    a0 = rows_for(NOISE_FILES[0]); ra = ROWS[a0:]; del ROWS[a0:]
    b0 = rows_for(NOISE_FILES[1]); rb = ROWS[b0:]; del ROWS[b0:]
    for x, y in zip(ra, rb):
        if (x[0], x[1]) == (y[0], y[1]) and y[3]: NOISE[(x[0], x[1])] = abs(x[3] / y[3] - 1)
for f in files:
    rows_for(f)

if __name__ == "__main__":
    last = None; npass = 0
    main = [r for r in ROWS if r[0] not in UNMODELED]; npass_main = sum(r[5] for r in main)
    npass_noise = sum(r[5] or (r[0] != "overlap verdict" and abs(r[4]) <= max(TOL, 1.5 * NOISE.get((r[0], r[1]), 0.0))) for r in main)
    for g, lab, sim, real, err, ok in ROWS:
        npass += ok
        if QUIET: continue
        if g != last:
            print(f"\n== {g}"); last = g
        if g == "overlap verdict":
            print(f"   {lab:34s} async faster? sim {bool(sim)} real {bool(real)}  {'PASS' if ok else 'FAIL'}")
        else:
            print(f"   {lab:34s} sim {sim:11.1f}  real {real:11.1f}  {err:+7.1%}  {'PASS' if ok else 'FAIL'}")
    print(f"\nprofile {profile.NAME}: {npass}/{len(ROWS)} within tolerance (default {TOL:.0%}; host launch 50%, memory 1%)")
    print(f"  without the unmodelable default-placement PCIe rows: {npass_main}/{len(main)} strict"
          + (f", {npass_noise}/{len(main)} within max(10%, 1.5 x same-machine run-to-run spread; {len(NOISE)} rows have a repeat)" if NOISE else ""))
    grp = {}
    for g, lab, sim, real, err, ok in ROWS:
        grp.setdefault(g, []).append((err, ok))
    for g, v in grp.items():
        e = [x for x, _ in v if x == x]; n_ok = sum(o for _, o in v)
        print(f"  {'ok  ' if n_ok == len(v) else 'FAIL'} {g:58s} {n_ok:3d}/{len(v):<3d}" + (f" error {min(e):+.1%}..{max(e):+.1%}" if g != "overlap verdict" else ""))
