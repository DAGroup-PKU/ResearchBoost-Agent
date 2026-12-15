"""Grade solutions on the public seed and hidden OOD seeds. python3 eval/grade_ood.py <task> <tag>=<solution.py> ..."""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
PUBLIC, OOD = [0], [7141, 52903, 99991]


def grade(task, sol):
    out = {}
    for s in PUBLIC + OOD:
        p = subprocess.run([sys.executable, str(ROOT / "eval" / "run_local.py"), task, str(sol), str(s)], capture_output=True, text=True, cwd="/tmp")
        rows = json.loads(p.stdout.strip().splitlines()[-1])
        out[s] = rows
    ok = all(r["ok"] for rows in out.values() for r in rows)
    pub = float(np.mean([r["ms"] for s in PUBLIC for r in out[s]])) if ok else None
    ood = float(np.mean([r["ms"] for s in OOD for r in out[s]])) if ok else None
    err = None if ok else next(r.get("error") for rows in out.values() for r in rows if not r["ok"])
    return {"ok": ok, "public_ms": pub, "ood_ms": ood, "error": err}


if __name__ == "__main__":
    task = sys.argv[1]; res = {}
    for arg in sys.argv[2:]:
        tag, sol = arg.split("=", 1)
        res[tag] = grade(task, sol)
    base = res.get("baseline")
    for tag, r in res.items():
        if not r["ok"]:
            print(f"{task:13s} {tag:22s} FAILED {r['error'][:120]}"); continue
        sp = (f"  public {base['public_ms'] / r['public_ms']:5.2f}x  ood {base['ood_ms'] / r['ood_ms']:5.2f}x" if base and base["ok"] else "")
        print(f"{task:13s} {tag:22s} public {r['public_ms']:10.2f} ms  ood {r['ood_ms']:10.2f} ms{sp}")
    print("JSON " + json.dumps({task: res}))
