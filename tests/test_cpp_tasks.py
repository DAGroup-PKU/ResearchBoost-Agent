"""Verify exact simulation-time parity between emu.py and emu_cpp.py across all 11 benchmark tasks."""
import importlib.util
import os
import sys
import time
from pathlib import Path

os.environ["EMU_FIXED_PLAN_US"] = "1"

ROOT = Path(__file__).resolve().parent.parent
TASKS = [
    "cp2", "pp2", "ep2", "eplb2", "vit2", "xnode", "ckpt", "offload",
    "pd_switch", "rollout_eplb", "mopd_delta",
]


def run_task(task_name: str, sol_path: Path, use_cpp: bool, seed: int = 0):
    for m in list(sys.modules):
        if m in ("emu", "pkg.emu", "gpu", "pkg.gpu", "net", "pkg.net", "evaluate", "pkg.evaluate", "task", "solution"):
            sys.modules.pop(m, None)
    sys.path[:0] = [str(ROOT / "pkg"), str(ROOT / "tasks" / task_name)]
    try:
        if use_cpp:
            import emu_cpp
            sys.modules["emu"] = emu_cpp
            sys.modules["pkg.emu"] = emu_cpp
        import evaluate
        spec = importlib.util.spec_from_file_location("solution", str(sol_path))
        mod = importlib.util.module_from_spec(spec)
        sys.modules["solution"] = mod
        spec.loader.exec_module(mod)
        t0 = time.perf_counter()
        res = evaluate.evaluate(mod, seed)
        return res, time.perf_counter() - t0
    finally:
        sys.path = [p for p in sys.path if p not in (str(ROOT / "pkg"), str(ROOT / "tasks" / task_name))]


def check_suite(label: str, path_fn):
    print(f"\n=== {label} ===")
    print(f"{'Task':14s} {'Cases':>5s} {'MaxMsDiff':>11s} {'AllOK':>6s} {'Py(s)':>7s} {'Cpp(s)':>7s} {'Status'}")
    print("-" * 64)
    all_ok = True
    for t in TASKS:
        sp = path_fn(t)
        if not sp.exists():
            continue
        po, pt = run_task(t, sp, False, seed=0)
        co, ct = run_task(t, sp, True, seed=0)
        assert len(po) == len(co), f"{t}: length mismatch"
        max_d = 0.0
        ok_match = True
        for a, b in zip(po, co):
            assert a["case"] == b["case"]
            if a.get("ok") != b.get("ok"):
                ok_match = False
            if a.get("ms") is not None and b.get("ms") is not None:
                max_d = max(max_d, abs(float(a["ms"]) - float(b["ms"])))
            elif a.get("ms") != b.get("ms"):
                ok_match = False
        passed = ok_match and max_d <= 1e-6 and all(x.get("ok") for x in co)
        if not passed:
            all_ok = False
        print(f"{t:14s} {len(co):5d} {max_d:11.2e} {str(ok_match):>6s} {pt:7.3f} {ct:7.3f} {'EXACT' if passed else 'FAIL'}")
        if not passed:
            print("  PY :", po)
            print("  CPP:", co)
    assert all_ok, f"{label} failed!"
    return all_ok


REF_MAP = {
    "cp2": "cp2_cap.py",
    "pp2": "pp_balance.py",
    "ep2": "ep2_real.py",
    "eplb2": "eplb2_swap.py",
    "vit2": "vit2_quad.py",
    "xnode": "xnode_opt.py",
    "ckpt": "ckpt_stream.py",
    "offload": "offload_stream.py",
    "pd_switch": "pd_switch_ref.py",
    "rollout_eplb": "rollout_eplb_ref.py",
    "mopd_delta": "mopd_delta_ref.py",
}

if __name__ == "__main__":
    check_suite("Baseline solutions (tasks/*/solution.py)", lambda t: ROOT / "tasks" / t / "solution.py")
    check_suite("Reference optimized solutions (refs/*.py)", lambda t: ROOT / "refs" / REF_MAP[t])
    print("\nALL 11 BASELINE + 11 REFERENCE OPTIMIZED TASKS MATCH EXACTLY (diff <= 1e-6)!")
