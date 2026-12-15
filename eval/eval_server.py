"""Isolated black-box evaluation daemon for blind agent workspaces.

Runs OUTSIDE the agent workspace (holding the simulator, calibration tables, task harness,
and public cases in its own process memory). Accepts newline-delimited JSON requests over a
Unix domain socket and returns ONLY what a real GPU cluster provides: per-case latency/status,
CPU wall time, and optional torch.profiler-style table + Chrome trace JSON.

Usage:
    python3 eval/eval_server.py --task <task> --sock <sock_path> [--seed 0] [--ws-dir <ws>]
"""
from __future__ import annotations

import argparse
import json
import os
import socket
import socketserver
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

WORKER_CODE = r"""
import importlib.util, json, sys, tempfile, time
from pathlib import Path

pkg_dir, task_dir, sol_path, seed_s, prof_s = sys.argv[1:6]
seed, do_prof = int(seed_s), (prof_s == "1")
sys.path[:0] = [pkg_dir, task_dir]

import task

spec = importlib.util.spec_from_file_location("solution", sol_path)
mod = importlib.util.module_from_spec(spec)
sys.modules["solution"] = mod
spec.loader.exec_module(mod)

rows = []
prof_table = None
trace_json = None
for i, case in enumerate(task.cases(seed)):
    t0 = time.time()
    try:
        ms, prof = task.run(mod, case)
        r = {
            "case": case["name"],
            "ms": float(ms),
            "ok": True,
            "overlap": float(prof.kernel_overlap_us() / max(prof.total, 1e-9)),
            "wall_s": time.time() - t0,
        }
        if r["wall_s"] > task.WALL_S:
            r.update(ok=False, error=f"took {r['wall_s']:.0f} s of CPU time, limit {task.WALL_S} s")
        if do_prof and i == 0:
            prof_table = prof.table()
            with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as tf:
                tp = tf.name
            prof.export_chrome_trace(tp)
            trace_json = Path(tp).read_text()
            Path(tp).unlink(missing_ok=True)
    except Exception as e:
        r = {
            "case": case["name"],
            "ms": None,
            "ok": False,
            "error": f"{type(e).__name__}: {e}"[:400],
            "wall_s": time.time() - t0,
        }
    rows.append(r)

print(json.dumps({"rows": rows, "profile_table": prof_table, "trace_json": trace_json}))
"""


def make_handler(task_name: str, seed: int, ws_dir: Path | None):
    pkg_dir = str(ROOT / "pkg")
    task_dir = str(ROOT / "tasks" / task_name)

    class EvalHandler(socketserver.StreamRequestHandler):
        def handle(self):
            raw = self.rfile.readline()
            if not raw:
                return
            try:
                req = json.loads(raw.decode("utf-8"))
                sol_path = Path(req["solution_path"]).resolve()
                do_prof = bool(req.get("profile", False))
                if ws_dir is not None:
                    ws_res = ws_dir.resolve()
                    if ws_res not in sol_path.parents and sol_path != ws_res:
                        raise ValueError("solution_path outside allowed workspace")
                if not sol_path.is_file():
                    raise FileNotFoundError(f"solution not found: {sol_path.name}")

                env = os.environ.copy()
                env.pop("PYTHONPATH", None)
                proc = subprocess.run(
                    [sys.executable, "-c", WORKER_CODE, pkg_dir, task_dir, str(sol_path), str(seed), "1" if do_prof else "0"],
                    capture_output=True,
                    text=True,
                    timeout=240,
                    cwd=tempfile.gettempdir(),
                    env=env,
                )
                if proc.returncode != 0:
                    err = (proc.stderr or proc.stdout or f"exit {proc.returncode}").strip()[-400:]
                    err = err.replace(str(ROOT), "<sim>")
                    resp = {"rows": [{"case": "all", "ms": None, "ok": False, "error": err, "wall_s": 0.0}]}
                else:
                    lines = [ln for ln in proc.stdout.splitlines() if ln.strip()]
                    resp = json.loads(lines[-1])
                    for row in resp.get("rows", []):
                        if row.get("error"):
                            row["error"] = str(row["error"]).replace(str(ROOT), "<sim>")
            except Exception as e:  # noqa: BLE001
                resp = {"rows": [{"case": "all", "ms": None, "ok": False, "error": f"{type(e).__name__}: {e}"[:400], "wall_s": 0.0}]}
            self.wfile.write((json.dumps(resp) + "\n").encode("utf-8"))
            self.wfile.flush()

    return EvalHandler


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True)
    ap.add_argument("--sock", type=Path, required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--ws-dir", type=Path, default=None)
    args = ap.parse_args()

    if not (ROOT / "tasks" / args.task / "task.py").is_file():
        raise FileNotFoundError(f"Unknown task: {args.task}")
    args.sock.parent.mkdir(parents=True, exist_ok=True)
    if args.sock.exists():
        args.sock.unlink()

    srv = socketserver.ThreadingUnixStreamServer(str(args.sock), make_handler(args.task, args.seed, args.ws_dir))
    os.chmod(args.sock, 0o600)
    print(f"[eval_server] listening on {args.sock} for task={args.task} seed={args.seed}", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()
        args.sock.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
