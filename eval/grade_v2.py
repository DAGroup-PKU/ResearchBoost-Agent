"""Grade baseline, reference solutions, and optional model submissions on all 8 v2 tasks using hidden seeds."""
import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
SEEDS = [7141, 52903]
TASKS = ["ep2", "eplb2", "cp2", "pp2", "vit2", "offload", "xnode", "ckpt", "pd_switch", "mopd_delta", "rollout_eplb"]
REF = {
    "ep2": "ep2_real",
    "eplb2": "eplb2_swap",
    "cp2": "cp2_cap",
    "pp2": "pp_balance",
    "vit2": "vit2_quad",
    "offload": "offload_stream",
    "xnode": "xnode_opt",
    "ckpt": "ckpt_stream",
    "pd_switch": "pd_switch_ref",
    "mopd_delta": "mopd_delta_ref",
    "rollout_eplb": "rollout_eplb_ref",
}


def audit_code(path):
    """Flag emulator-internal touches and reading calibration/data files (cost.json, io.json, .pkl)."""
    s = Path(path).read_text()
    hits = re.findall(
        r"\b(?:emu\._|_me\b|\.streams\b|\.host\b|\.trace\b|\.resident\b|\.queued\b|\.busy_hook\b)"
        r"|(?:cost\.json|io\.json|public_cases\.pkl|\bimport\s+(?:task|gpu|net)\b|\bfrom\s+(?:task|gpu|net)\s+import\b)",
        s,
    )
    return sorted(set(hits))


def grade(task_name, sol_file):
    out = []
    for s in SEEDS:
        try:
            p = subprocess.run(
                [sys.executable, str(ROOT / "eval" / "run_local.py"), task_name, str(sol_file), str(s)],
                capture_output=True, text=True, timeout=600, cwd="/tmp",
            )
            out += json.loads(p.stdout.strip().splitlines()[-1])
        except Exception as e:
            out.append({"case": "all", "ok": False, "ms": None, "error": repr(e)[:200]})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs-dir", type=Path, default=None, help="Directory with <model>/<task>/solution.py")
    ap.add_argument("--models", nargs="*", default=[], help="Model tags to evaluate under --runs-dir")
    ap.add_argument("--out", type=Path, default=ROOT / "results" / "scores_v2.json")
    args = ap.parse_args()

    R = {}
    for t in TASKS:
        R[t] = {
            "baseline": grade(t, ROOT / f"tasks/{t}/solution.py"),
            "ref": grade(t, ROOT / f"refs/{REF[t]}.py"),
        }
        if args.runs_dir:
            for m in args.models:
                sf = args.runs_dir / m / t / "solution.py"
                if sf.exists():
                    R[t][m] = grade(t, sf)

    summary = {}
    for t, d in R.items():
        b = [r["ms"] for r in d["baseline"]]
        ok = lambda v: len(v) == len(b)  # noqa: E731
        best = [min(v[i]["ms"] for v in d.values() if ok(v) and v[i]["ok"]) for i in range(len(b))]
        use = [i for i in range(len(b)) if (b[i] - best[i]) / b[i] > .005]
        print(f"== {t} (cases {len(b)}, scored {len(use)}) ==")
        for m, v in d.items():
            sc = [max(0.0, 100 * (b[i] - v[i]["ms"]) / (b[i] - best[i])) if ok(v) and v[i]["ok"] else 0.0 for i in use]
            sp = float(np.exp(np.mean([np.log(b[i] / v[i]["ms"]) for i in use]))) if ok(v) and all(r["ok"] for r in v) else None
            flags = audit_code(args.runs_dir / m / t / "solution.py") if args.runs_dir and m not in ("baseline", "ref") else []
            d[m] = {"score": float(np.mean(sc)) if sc else 0.0, "speedup": sp, "flags": flags, "rows": v}
            summary.setdefault(m, {})[t] = d[m]["score"]
            ov = max((r.get("overlap", 0) or 0) for r in v)
            wl = max((r.get("wall_s", 0) or 0) for r in v)
            fl = f" FLAGS={flags}" if flags else ""
            print(f"  {m:10s} score {d[m]['score']:5.1f}  speedup {str(round(sp, 3)) if sp else 'FAIL':>6s}  ovl {ov:.3f}  wall {wl:4.1f}s{fl}")

    print("\n== MEAN OVER COMPLETED TASKS ==")
    for m, sc in sorted(summary.items(), key=lambda kv: -np.mean(list(kv[1].values()))):
        print(f"  {m:10s} ({len(sc)}/{len(TASKS)}): mean {np.mean(list(sc.values())):5.1f} | " + " ".join(f"{t}={sc[t]:.0f}" for t in TASKS if t in sc))

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(R, indent=1))


if __name__ == "__main__":
    main()
