#!/usr/bin/env python3
"""oversub_run.py — Run multiple RSI-Infra Bench Harbor trials concurrently on one GPU slot via dynamic leases.

Designed to run either inside a `slotd` slot (auto-reading SLOTD_GPUS, SLOTD_CPUS, SLOTD_MEMS)
or standalone with `--gpus 0,1,2,3`.

While agents read code, think, or compile on disjoint CPU slices, `CUDA_VISIBLE_DEVICES=""` keeps GPUs free.
Whenever any trial runs `bench/bench.py` (or startup `bootstrap.py`), it acquires an exclusive GPU lease over
a Unix Domain Socket from `lease_broker.py`, runs with unshared VRAM, and releases on exit.
Final verification (`--final`) drains the entire slot before running.
"""
import argparse
import json
import os
import queue
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent
sys.path.insert(0, str(HERE))
from patch_bench import patch_file  # noqa: E402


def parse_cpus(spec: str) -> list[int]:
    out = []
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            a, b = part.split("-")
            out.extend(range(int(a), int(b) + 1))
        else:
            out.append(int(part))
    return sorted(set(out))


def fmt_cpus(cs: list[int]) -> str:
    runs = []
    for c in sorted(cs):
        if runs and c == runs[-1][1] + 1:
            runs[-1][1] = c
        else:
            runs.append([c, c])
    return ",".join(f"{a}-{b}" if a != b else str(a) for a, b in runs)


def partition_cpus(spec: str, workers: int) -> tuple[list[str], str]:
    cpus = parse_cpus(spec)
    if len(cpus) < workers + 1:
        return [spec] * workers, spec
    b_cnt = min(4, max(1, len(cpus) // 16)) if len(cpus) >= workers + 2 else 1
    usable = cpus[:-b_cnt]
    broker_sl = fmt_cpus(cpus[-b_cnt:])
    slices = []
    base, rem = divmod(len(usable), workers)
    pos = 0
    for i in range(workers):
        cnt = base + (1 if i < rem else 0)
        slices.append(fmt_cpus(usable[pos:pos + cnt]))
        pos += cnt
    return slices, broker_sl


def detect_host_cpus() -> str:
    try:
        return fmt_cpus(sorted(os.sched_getaffinity(0)))
    except Exception:
        return f"0-{max(0, (os.cpu_count() or 4) - 1)}"


def task_world_size(repo: Path, task: str) -> int:
    bj = repo / "tasks" / task / "environment/workspace/bench/bench.json"
    return int(json.loads(bj.read_text(encoding="utf-8")).get("world_size", 1))


def load_env_file(path: Path) -> dict[str, str]:
    env = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        s = line.strip()
        if not s or s.startswith("#") or "=" not in s:
            continue
        k, v = s.split("=", 1)
        env[k.strip()] = v.strip().strip('"').strip("'")
    return env


def write_worker_env(base_env: dict[str, str], scratch_root: Path, dst: Path) -> None:
    lines = []
    merged = dict(base_env)
    merged["RESEARCHBOOST_SCRATCH_ROOT"] = str(scratch_root)
    for k, v in merged.items():
        lines.append(f"{k}={v}")
    dst.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_compose_override(
    dst: Path,
    *,
    gpus: list[int],
    cpuset: str,
    mems: str | None,
    sock_dir: Path,
    patched_bench: Path,
    owner: str,
    task: str,
    world_size: int,
    cgroup_parent: str | None,
) -> None:
    gpu_ids = ", ".join(f'"{g}"' for g in gpus)
    lines = [
        "services:",
        "  main:",
        f'    cpuset: "{cpuset}"',
    ]
    if cgroup_parent:
        lines.append(f'    cgroup_parent: "{cgroup_parent}"')
    lines += [
        '    entrypoint: ["/opt/oversub/oversub_entrypoint.sh"]',
        "    environment:",
        '      CUDA_VISIBLE_DEVICES: ""',
        '      GPU_LEASE_SOCK: "/run/gpu-lease/broker.sock"',
        f'      GPU_CLAIM_OWNER: "{owner}"',
        f'      GPU_CLAIM_TASK: "{task}"',
        f'      GPU_CLAIM_DEFAULT_GPUS: "{world_size}"',
        "    volumes:",
        f"      - {sock_dir}:/run/gpu-lease",
        f"      - {HERE}:/opt/oversub:ro",
        f"      - {patched_bench}:/opt/researchboost/ws/bench/bench.py:ro",
        "    deploy:",
        "      resources:",
        "        reservations:",
        "          devices:",
        "            - driver: nvidia",
        f"              device_ids: [{gpu_ids}]",
        "              capabilities: [gpu]",
    ]
    dst.write_text("\n".join(lines) + "\n", encoding="utf-8")


def wait_for_sock(sock: Path, timeout_s: float = 20.0) -> None:
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        if sock.exists():
            return
        time.sleep(0.2)
    raise RuntimeError(f"lease_broker did not create socket {sock} within {timeout_s}s")


def main() -> None:
    ap = argparse.ArgumentParser(description="Oversubscribed Harbor runner backed by a dynamic GPU lease broker")
    ap.add_argument("--tasks", required=True, help="Comma-separated task names (e.g. llava,yoco,nanochat)")
    ap.add_argument("--agent", "-a", required=True, help="Harbor agent name (passed to `harbor run -a`)")
    ap.add_argument("--model", "-m", required=True, help="Model name (passed to `harbor run -m`)")
    ap.add_argument("--env-file", default=str(REPO / "researchboost.env"), help="Path to researchboost.env")
    ap.add_argument("--workers", "-w", type=int, default=2, help="Concurrent Harbor trials sharing this GPU slot")
    ap.add_argument("--gpus", default=os.environ.get("SLOTD_GPUS", ""), help="Comma-separated physical GPU IDs (default: SLOTD_GPUS)")
    ap.add_argument("--cpus", default=os.environ.get("SLOTD_CPUS", ""), help="CPU set to split across workers (default: SLOTD_CPUS)")
    ap.add_argument("--run-dir", default="", help="Output directory for broker state, overrides, scratch, and Harbor jobs")
    ap.add_argument("--harbor", default="harbor", help="Harbor CLI executable")
    ap.add_argument("extra", nargs=argparse.REMAINDER, help="Extra arguments forwarded to `harbor run` (after `--`)")
    args = ap.parse_args()

    extra = list(args.extra)
    if extra and extra[0] == "--":
        extra = extra[1:]

    if not args.gpus:
        raise SystemExit("Pass --gpus (e.g. --gpus 0,1,2,3) or submit via slotd so SLOTD_GPUS is set.")
    gpus = [int(x.strip()) for x in args.gpus.split(",") if x.strip()]
    tasks = [t.strip() for t in args.tasks.split(",") if t.strip()]
    if not tasks:
        raise SystemExit("--tasks must list at least one task.")

    env_path = Path(args.env_file).resolve()
    if not env_path.is_file():
        raise SystemExit(f"Env file not found: {env_path}")
    base_env = load_env_file(env_path)

    run_dir = Path(args.run_dir) if args.run_dir else Path(f"./oversub-run-{time.strftime('%Y%m%d-%H%M%S')}")
    run_dir = run_dir.resolve()
    sock_dir = run_dir / "sock"
    jobs_dir = run_dir / "jobs"
    for d in (sock_dir, jobs_dir, run_dir / "patched", run_dir / "compose", run_dir / "scratch"):
        d.mkdir(parents=True, exist_ok=True)
    os.chmod(sock_dir, 0o777)

    cpu_spec = args.cpus or detect_host_cpus()
    slices, broker_cpus = partition_cpus(cpu_spec, args.workers)
    mems = os.environ.get("SLOTD_MEMS") or None
    cgroup_parent = os.environ.get("SLOTD_CGROUP_PARENT") or None

    sock_path = sock_dir / "broker.sock"
    broker_state = run_dir / "broker-state"
    broker_state.mkdir(parents=True, exist_ok=True)
    broker_log = (run_dir / "broker.log").open("w", encoding="utf-8")
    broker_cmd = [
        sys.executable, str(HERE / "lease_broker.py"),
        "--socket", str(sock_path),
        "--state-dir", str(broker_state),
        "--gpus", ",".join(str(g) for g in gpus),
    ]
    if broker_cpus:
        broker_cmd = ["taskset", "-c", broker_cpus, *broker_cmd]
    print(f"[oversub] starting lease_broker on GPUs={gpus} sock={sock_path} workers={args.workers} cpus={slices}", flush=True)
    broker = subprocess.Popen(broker_cmd, stdout=broker_log, stderr=subprocess.STDOUT)

    stop_ev = threading.Event()
    results = []
    results_lock = threading.Lock()

    def _sig(signum, _frame):
        stop_ev.set()

    signal.signal(signal.SIGTERM, _sig)
    signal.signal(signal.SIGINT, _sig)

    try:
        wait_for_sock(sock_path)
        os.chmod(sock_path, 0o666)
        q: queue.Queue[str] = queue.Queue()
        for t in tasks:
            ws = task_world_size(REPO, t)
            if ws > len(gpus):
                raise SystemExit(f"Task {t} needs {ws} GPUs, but slot only has {len(gpus)} ({gpus}).")
            q.put(t)

        def worker(wid: int) -> None:
            w_slice = slices[wid]
            w_scratch = run_dir / "scratch" / f"w{wid}"
            w_scratch.mkdir(parents=True, exist_ok=True)
            w_env_file = run_dir / f"worker-{wid}.env"
            write_worker_env(base_env, w_scratch, w_env_file)
            while not stop_ev.is_set():
                try:
                    task = q.get_nowait()
                except queue.Empty:
                    return
                try:
                    ws = task_world_size(REPO, task)
                    src_bench = REPO / "tasks" / task / "environment/workspace/bench/bench.py"
                    patched_bench = run_dir / "patched" / f"w{wid}-{task}-bench.py"
                    patch_file(src_bench, patched_bench)
                    os.chmod(patched_bench, 0o644)
                    compose_ov = run_dir / "compose" / f"w{wid}-{task}.yaml"
                    owner = f"w{wid}-{task}"
                    write_compose_override(
                        compose_ov, gpus=gpus, cpuset=w_slice, mems=mems,
                        sock_dir=sock_dir, patched_bench=patched_bench,
                        owner=owner, task=task, world_size=ws, cgroup_parent=cgroup_parent,
                    )
                    cmd = [
                        args.harbor, "run",
                        "-p", str(REPO / "tasks"),
                        "-i", task,
                        "--env-file", str(w_env_file),
                        "--extra-docker-compose", str(compose_ov),
                        "-a", args.agent,
                        "-m", args.model,
                        "-n", "1",
                        "--jobs-dir", str(jobs_dir),
                        *extra,
                    ]
                    t0 = time.time()
                    print(f"[oversub][w{wid}] start task={task} ({ws}G) cpus={w_slice}", flush=True)
                    rc = subprocess.run(cmd).returncode
                    dt = round(time.time() - t0, 1)
                    print(f"[oversub][w{wid}] done  task={task} rc={rc} wall={dt}s", flush=True)
                    with results_lock:
                        results.append({"worker": wid, "task": task, "rc": rc, "wall_s": dt})
                finally:
                    q.task_done()

        threads = [threading.Thread(target=worker, args=(i,), daemon=True) for i in range(args.workers)]
        for th in threads:
            th.start()
        for th in threads:
            th.join()
    finally:
        broker.terminate()
        try:
            broker.wait(timeout=10)
        except subprocess.TimeoutExpired:
            broker.kill()
        broker_log.close()
        (run_dir / "summary.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
        print(f"[oversub] summary written to {run_dir / 'summary.json'}", flush=True)

    failed = [r for r in results if r["rc"] != 0]
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
