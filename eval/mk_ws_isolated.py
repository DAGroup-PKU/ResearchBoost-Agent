"""Build a strictly simulator-isolated black-box agent workspace.

Unlike mk_ws.py / mk_ws_blind.py, NOTHING from the simulator or task harness is placed in
the workspace:
  - NO task.py / task.pyc
  - NO emu.py / gpu.py / net.py / hw_profile.py / libemu_cpp.*
  - NO cost.json / io.json / default.json
  - NO public_cases.pkl

The workspace contains ONLY:
  1. TASK.md       — neutral datasheet-level problem specification & interface contract
  2. PRIMITIVES.md — public API / profiler reference (standard primitives only)
  3. solution.py   — starter baseline implementation (the ONLY file the agent edits)
  4. evaluate.py   — thin black-box RPC client calling eval/eval_server.py over Unix socket
  5. .eval_sock    — Unix domain socket path for evaluate.py

Usage:
    python3 eval/mk_ws_isolated.py <task> <out_dir> --sock <sock_path>
"""
import argparse
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

SCHEDULER_TASKS = {"pd_switch", "rollout_eplb", "mopd_delta"}

EVAL_CLIENT_CODE = '''"""Black-box evaluation client (runs solution.py on the isolated evaluation service).

Usage:
    python3 evaluate.py            # run solution.py on public cases
    python3 evaluate.py --profile  # also print profiler table and write trace.json for case 0
"""
import json
import os
import socket
import sys
from pathlib import Path


def _sock_path() -> str:
    env_p = os.environ.get("EMU_EVAL_SOCK")
    if env_p:
        return env_p
    sf = Path(__file__).with_name(".eval_sock")
    if sf.is_file():
        return sf.read_text().strip()
    raise RuntimeError("Evaluation socket not configured (.eval_sock or EMU_EVAL_SOCK missing)")


def main():
    do_prof = "--profile" in sys.argv
    sol_path = str(Path(__file__).with_name("solution.py").resolve())
    req = json.dumps({"solution_path": sol_path, "profile": do_prof}) + "\\n"

    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as s:
        s.settimeout(300.0)
        s.connect(_sock_path())
        s.sendall(req.encode("utf-8"))
        chunks = []
        while True:
            b = s.recv(65536)
            if not b:
                break
            chunks.append(b)
            if b.endswith(b"\\n"):
                break
    resp = json.loads(b"".join(chunks).decode("utf-8"))

    if do_prof and resp.get("profile_table"):
        print(resp["profile_table"])
    if do_prof and resp.get("trace_json"):
        Path("trace.json").write_text(resp["trace_json"])

    rows = resp["rows"]
    for r in rows:
        status = f"{r['ms']:10.3f} ms" if r["ok"] else f"   FAILED  {r.get('error', 'unknown')}"
        print(f"{r['case']:28s}{status}   ({r.get('wall_s', 0.0):.1f} s CPU)")
    if rows and all(r["ok"] for r in rows):
        print("sum of times:", f"{sum(r['ms'] for r in rows):.3f} ms")
    else:
        print("sum of times: invalid (a case failed)")


if __name__ == "__main__":
    main()
'''

PRIMITIVES_SCHED_MD = """# Standard Interface & Profiling Reference

You are optimizing `solution.py` against an isolated GPU cluster execution backend.

## Workflow
- Edit `solution.py` using standard Python + `numpy` (no external simulator internals).
- Run `python3 evaluate.py` to measure end-to-end latency on the public workload suite.
- Run `python3 evaluate.py --profile` to obtain:
  1. A `torch.profiler`-style per-kernel / per-collective / per-link breakdown (`Calls`, `Total ms`, `Avg us`, `Waiting ms`) and per-GPU utilization / peak HBM memory.
  2. `trace.json` (Chrome trace format) for case 0, containing exact per-GPU stream timelines (`compute`, `comm`, `io`, `nvme_io`, etc.) so you can diagnose bottlenecks just as with Nsight / PyTorch Profiler.

## Constraints
- Real Python CPU execution time of your policy is measured and charged to the simulated cluster timeline, so keep per-step planning fast and lightweight.
- Hidden evaluation tests unseen seeds and varied workload/hardware regimes (domain randomization); avoid overfitting constants to public cases.
"""

PRIMITIVES_EMU_MD = """# Standard Execution Primitives Reference (`emu`)

Use only the public `emu` execution primitives below inside `solution.py`:

- **Streams & Events**: `emu.cuda.Stream()`, `with emu.cuda.stream(s): ...`, `ev = emu.cuda.Event()`, `ev.record()`, `ev.wait()`, `emu.cuda.synchronize()`
- **Compute & Host**: `emu.kernel(name, dur_us, args=None, host_us=0.0, parts=1, grid="dynamic")`, `emu.cpu_task(name, dur_us)`
- **HBM Memory & Hazard Checking**: `h = emu.alloc(nbytes, name)`, `emu.free(h)`, `emu.transient(nbytes, name)`, `emu.buf_use(h, mode)` (`"read"` / `"write"`)
- **Collectives & P2P**: `emu.rank()`, `emu.world_size()`, `emu.dist.all_reduce(...)`, `emu.dist.all_gather(...)`, `emu.dist.reduce_scatter(...)`, `emu.dist.all_to_all(...)`, `emu.dist.isend(...)`, `emu.dist.irecv(...)`, `emu.dist.barrier()`
- **Host / Storage IO**: `emu.h2d(nbytes)`, `emu.d2h(nbytes)`, `emu.disk_read(nbytes)`, `emu.disk_write(nbytes)`

Run `python3 evaluate.py` (or `python3 evaluate.py --profile` for per-kernel table + `trace.json`).
"""


def build(task: str, out_dir: Path, sock_path: Path):
    tdir = ROOT / "tasks" / task
    if not (tdir / "task.py").is_file():
        raise FileNotFoundError(f"Unknown task: {task}")
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True)

    shutil.copy2(tdir / "TASK.md", out_dir / "TASK.md")
    shutil.copy2(tdir / "solution.py", out_dir / "solution.py")
    (out_dir / "PRIMITIVES.md").write_text(PRIMITIVES_SCHED_MD if task in SCHEDULER_TASKS else PRIMITIVES_EMU_MD)
    (out_dir / "evaluate.py").write_text(EVAL_CLIENT_CODE)
    (out_dir / ".eval_sock").write_text(str(sock_path.resolve()) + "\n")
    print(f"Isolated black-box workspace for {task}: {sorted(p.name for p in out_dir.iterdir())}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("task")
    ap.add_argument("out_dir", type=Path)
    ap.add_argument("--sock", type=Path, required=True)
    args = ap.parse_args()
    build(args.task, args.out_dir, args.sock)
