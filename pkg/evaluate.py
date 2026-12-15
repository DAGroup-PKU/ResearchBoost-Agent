"""python3 evaluate.py            run solution.py on the public cases
python3 evaluate.py --profile   also print a torch.profiler-style table and write trace.json (chrome://tracing) for case 0"""
import importlib
import json
import sys
import time

import task

SEED, OUT = 0, None


def evaluate(solution, seed, profile=False):
    rows = []
    for i, case in enumerate(task.cases(seed)):
        t0 = time.time()
        try:
            ms, prof = task.run(solution, case); r = {"case": case["name"], "ms": ms, "ok": True, "overlap": prof.kernel_overlap_us() / prof.total, "wall_s": time.time() - t0}
            if r["wall_s"] > task.WALL_S:
                r.update(ok=False, error=f"took {r['wall_s']:.0f} s of CPU time, limit {task.WALL_S} s")
            if profile and i == 0:
                print(prof.table()); prof.export_chrome_trace("trace.json")
        except Exception as e:  # noqa: BLE001
            r = {"case": case["name"], "ms": None, "ok": False, "error": f"{type(e).__name__}: {e}"[:400], "wall_s": time.time() - t0}
        rows.append(r)
    return rows


if __name__ == "__main__":
    rows = evaluate(importlib.import_module("solution"), SEED, "--profile" in sys.argv)
    for r in rows:
        print(f"{r['case']:28s}" + (f"{r['ms']:10.3f} ms" if r["ok"] else f"   FAILED  {r['error']}") + f"   ({r['wall_s']:.1f} s CPU)")
    print("sum of times:", f"{sum(r['ms'] for r in rows):.3f} ms" if all(r["ok"] for r in rows) else "invalid (a case failed)")
