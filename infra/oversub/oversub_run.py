#!/usr/bin/env python3
"""oversub_run.py — Run multiple unmodified RSI-Infra Bench trials concurrently on one GPU pool via oversub-v2.

Unlike v1 (which monkey-patched `bench.py`), oversub-v2 is 100% transparent to benchmark tasks (`tasks/*` stays
completely unmodified):
  1. `lease_broker_v2.py` arbitrates GPU leases over a Unix Domain Socket (`SESSION` + `/v1/*` REST API), enforcing
     `< 256 MiB` VRAM drain on exit, `EPOLLHUP` instant crash reclaim, `auto_unquarantine`, and a 1-second monotonic
     GPU queue-wait ledger (`/v1/owner/<owner>/state`).
  2. `shim/` (`libcuda.so.1`, `libnvidia-ml.so.1`, `liboversub_flock.so`) intercepts CUDA Driver / NVML / GPU-lock
     calls inside the container: NVML & CUDA Driver metadata queries (`nvidia-smi`, `cuDeviceGetAttribute`, `torch.cuda.device_count()`) answer
     from a static `gpu_profile.json` with zero GPU lease, while real CUDA context creation or `flock` acquires an
     exclusive lease for the task's `world_size` GPUs and remaps them to logical `0..K-1`.
  3. `scripts/run_trials.py` + `agents/*_rba.py` automatically credit GPU queue-wait intervals (`|P_other U C_intervals|`)
     so waiting for GPUs never deducts from an agent's 10-hour working budget.

Works either inside a `slotd` slot (reading `SLOTD_GPUS`, `SLOTD_CPUS`) or standalone with `--gpus 0,1,2,3`.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import fcntl
import uuid
from concurrent.futures import ThreadPoolExecutor
import shutil
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent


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
        slices.append(fmt_cpus(usable[pos : pos + cnt]))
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


def ensure_shims_built(gpus: list[int] | None = None) -> None:
    shim_dir = HERE / "shim"
    build = shim_dir / "build"
    build.mkdir(exist_ok=True)
    with (build / ".build.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        _build_shims(shim_dir, gpus)


def _build_shims(shim_dir: Path, gpus: list[int] | None = None) -> None:
    built = shim_dir / "build" / "libcuda.so.1"
    libraries = [built.parent / name for name in ("libcuda.so.1", "libnvidia-ml.so.1", "liboversub_flock.so")]
    if all(p.is_file() for p in libraries):
        sources = [p for p in shim_dir.iterdir() if p.suffix in {".c", ".h", ".py", ".txt"} or p.name == "Makefile"]
        if min(p.stat().st_mtime for p in libraries) >= max(p.stat().st_mtime for p in sources):
            return
    if shutil.which("gcc") and shutil.which("make"):
        subprocess.run(["make", "-C", str(shim_dir), "PYTHON=" + sys.executable], check=True)
        return
    if shutil.which("docker"):
        gpu_arg = f'"device={",".join(map(str, gpus))}"' if gpus else "all"
        subprocess.run(
            [
                "docker", "run", "--rm", "--gpus", gpu_arg,
                "-v", f"{shim_dir}:/shim",
                "-w", "/shim",
                "ubuntu:22.04",
                "bash", "-lc",
                "apt-get update -qq && apt-get install -y -qq build-essential python3 >/dev/null && make",
            ],
            check=True,
        )
        return
    raise RuntimeError(f"Missing compiled shims under {shim_dir / 'build'} and neither gcc nor docker is available")


def generate_profiles(out_dir: Path, sample_gpu: int, sizes: set[int], *, dry_run: bool = False,
                      other_gpus: tuple[int, ...] = ()) -> dict[int, Path]:
    prof_script = HERE / "sdk" / "gpu_profile_gen.py"
    paths: dict[int, Path] = {}
    for k in sorted(sizes):
        dst = out_dir / f"gpu_profile_{k}g.json"
        cmd = [sys.executable, str(prof_script), "--gpus", str(k), "--host-gpu", str(sample_gpu), "--out", str(dst)]
        if dry_run:
            cmd.append("--dry-run")
        elif not paths:
            for index in other_gpus:
                cmd += ["--check-gpu", str(index)]
        subprocess.run(cmd, check=True)
        paths[k] = dst
    return paths


def load_env_file(path: Path) -> dict[str, str]:
    env = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        s = line.strip()
        if not s or s.startswith("#") or "=" not in s:
            continue
        if s.startswith("export "):
            s = s[len("export ") :].lstrip()
        k, v = s.split("=", 1)
        env[k.strip()] = v.strip().strip('"').strip("'")
    return env


def write_worker_env(base_env: dict[str, str], scratch_root: Path, dst: Path) -> None:
    merged = dict(base_env, RESEARCHBOOST_SCRATCH_ROOT=str(scratch_root))
    dst.write_text("\n".join(f"{k}={v}" for k, v in merged.items()) + "\n", encoding="utf-8")


def write_oversub_compose(
    dst: Path,
    *,
    gpus: list[int],
    cpuset: str,
    sock_path: Path,
    profile_path: Path,
    scratch_task_dir: Path,
    owner: str,
    task: str,
    world_size: int,
    cgroup_parent: str | None,
) -> None:
    scratch_task_dir.mkdir(parents=True, exist_ok=True)
    gpu_ids = ", ".join(f'"{g}"' for g in gpus)
    lines = [
        "services:",
        "  main:",
        "    init: true",
        f'    cpuset: "{cpuset}"',
    ]
    if cgroup_parent:
        lines.append(f'    cgroup_parent: "{cgroup_parent}"')
    slotd_job = os.environ.get("SLOTD_JOB") or os.environ.get("SLOTD_JOB_ID")
    if slotd_job:
        lines += [
            "    labels:",
            f'      slotd.job: "{slotd_job}"',
            f'      slotd.slot: "{os.environ.get("SLOTD_SLOT", "")}"',
        ]
        if os.environ.get("SLOTD_STATE_DIR"):
            lines.append(f'      slotd.state_dir: {json.dumps(os.environ["SLOTD_STATE_DIR"])}')
    lines += [
        '    entrypoint: ["/opt/oversub-v2/oversub_entrypoint.sh"]',
        "    volumes:",
        f'      - "{HERE}:/opt/oversub-v2:ro"',
        f'      - "{sock_path}:/run/gpu-lease/broker.sock"',
        f'      - "{profile_path}:/run/gpu-lease/gpu_profile.json:ro"',
        f'      - "{scratch_task_dir}:/tmp"',
        "    deploy:",
        "      resources:",
        "        reservations:",
        "          devices: !override",
        "            - driver: nvidia",
        f"              device_ids: [{gpu_ids}]",
        "              capabilities: [gpu]",
        "    environment:",
        '      GPU_LEASE_SOCK: "/run/gpu-lease/broker.sock"',
        f'      GPU_CLAIM_OWNER: "{owner}"',
        f'      GPU_LEASE_USER: "{owner}"',
        f'      OVERSUB_LOGICAL_GPUS: "{world_size}"',
        f'      GPU_LEASE_WIDTH: "{world_size}"',
        f'      RBB_SVC_TASK: "{task}"',
        '      GPU_WAIT_PAUSE_MAX_SEC: "14400"',
        '      OVERSUB_SHIM_DIR: "/opt/oversub-v2/shim/build"',
        '      OVERSUB_SDK_DIR: "/opt/oversub-v2/sdk"',
        '      OVERSUB_GPU_PROFILE: "/run/gpu-lease/gpu_profile.json"',
        '      PYTORCH_NVML_BASED_CUDA_CHECK: "1"',
        '      BASH_DEFAULT_TIMEOUT_MS: "2700000"',
        '      BASH_MAX_TIMEOUT_MS: "7200000"',
        '      CODEX_EXEC_TIMEOUT_MS: "2700000"',
        '      GEMINI_SHELL_TIMEOUT_MS: "2700000"',
        '      OPENHANDS_BASH_TIMEOUT_SEC: "2700"',
    ]
    dst.write_text("\n".join(lines) + "\n", encoding="utf-8")


def wait_broker_ready(sock_path: Path, gpus: list[int], timeout_s: float = 20.0) -> None:
    import http.client
    import socket

    deadline = time.time() + timeout_s
    while time.time() < deadline:
        if sock_path.exists():
            try:
                conn = http.client.HTTPConnection("localhost", timeout=2.0)
                s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
                s.settimeout(2.0)
                s.connect(str(sock_path))
                conn.sock = s
                conn.request("GET", "/v1/status")
                r = conn.getresponse()
                if r.status == 200:
                    actual = json.loads(r.read())["host_gpus"]
                    if actual != gpus:
                        raise ValueError(f"Broker manages {actual}, requested {gpus} in that order")
                    return
            except (OSError, http.client.HTTPException):
                pass
            finally:
                conn.close()
        time.sleep(0.25)
    raise RuntimeError(f"lease_broker_v2 did not become ready on {sock_path}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tasks", required=True, help="comma-separated task names (e.g. llava,yoco,nanochat)")
    ap.add_argument("--workers", type=int, default=2, help="number of concurrent Harbor trials sharing the GPU pool")
    ap.add_argument("--gpus", default=os.environ.get("SLOTD_GPUS", ""), help="comma-separated physical GPUs (default: $SLOTD_GPUS)")
    ap.add_argument("--cpus", default=os.environ.get("SLOTD_CPUS", ""), help="CPU list to partition across workers (default: $SLOTD_CPUS or host CPUs)")
    ap.add_argument("--env-file", required=True, type=Path, help="path to researchboost.env")
    ap.add_argument("--secrets-env-file", type=Path, help="optional path to API keys env file")
    ap.add_argument("-a", "--agent", required=True, help="agent import path or Harbor agent (e.g. agents.codex_rba:CodexRBA)")
    ap.add_argument("-m", "--model", required=True, help="model identifier (e.g. openai/gpt-6-astra)")
    ap.add_argument("--harness", default="rba", choices=("rba", "none"))
    ap.add_argument("--agent-timeout-min", type=float, help="override agent working budget in minutes (default: task.toml 600 min)")
    ap.add_argument("--dry-run", action="store_true", help="generate Compose overrides and print commands only")
    ap.add_argument("--smoke", action="store_true", help="run smoke preparation only (not a bench score)")
    ap.add_argument("--work-dir", type=Path, help="run directory for broker socket, logs, and jobs (default: ./jobs/oversub-<timestamp>)")
    ap.add_argument("--broker-socket", type=Path, help="use an already-running lease_broker_v2 Unix socket instead of spawning one")
    ap.add_argument("harbor_extra", nargs=argparse.REMAINDER, help="extra arguments forwarded to harbor run after `--`")
    args = ap.parse_args()

    if os.environ.get("SLOTD_OVERSUB_WIDTH") and args.workers > 1 and "," in args.tasks:
        ap.error("use one worker per shared slotd job to respect its declared GPU reservation")
    if args.agent_timeout_min is not None and args.agent_timeout_min <= 0:
        ap.error("--agent-timeout-min must be positive")
    if "--enable-verification" in args.harbor_extra:
        ap.error("run final scoring separately on exclusive GPUs")
    if not args.gpus:
        sys.exit("oversub_run.py: specify --gpus (e.g. --gpus 0,1,2,3) or run inside slotd ($SLOTD_GPUS)")
    gpus = [int(x.strip()) for x in args.gpus.split(",") if x.strip()]
    tasks = [t.strip() for t in args.tasks.split(",") if t.strip()]
    if not tasks or args.workers < 1 or not gpus or min(gpus) < 0 or len(set(gpus)) != len(gpus):
        ap.error("specify tasks, positive workers and distinct non-negative GPU indices")
    if any(Path(t).name != t or not (REPO / "tasks" / t / "task.toml").is_file() for t in tasks):
        ap.error("unknown task")
    if os.environ.get("SLOTD_SLOT_MODE") == "OVERSUB" and not args.broker_socket:
        ap.error("shared slotd jobs require a common --broker-socket")
    declared = os.environ.get("RBB_HOST_LEASE_SOCK")
    if (os.environ.get("SLOTD_SLOT_MODE") == "OVERSUB" and declared
            and args.broker_socket.resolve() != Path(declared).resolve()):
        ap.error("--broker-socket must match RBB_HOST_LEASE_SOCK")
    if os.environ.get("SLOTD_GPUS") and gpus != list(map(int, os.environ["SLOTD_GPUS"].split(","))):
        ap.error("--gpus must match the assigned slot")
    world_sizes = {t: task_world_size(REPO, t) for t in tasks}
    for t, ws in world_sizes.items():
        if ws > int(os.environ.get("SLOTD_OVERSUB_WIDTH") or len(gpus)):
            ap.error(f"{t} exceeds this job's logical GPU allocation")
        if ws > len(gpus):
            sys.exit(f"task {t} needs world_size={ws} GPUs, only {len(gpus)} GPUs in pool {gpus}")

    if not args.dry_run:
        ensure_shims_built(gpus)

    run_id = uuid.uuid4().hex[:16]
    stamp = time.strftime("%Y%m%d-%H%M%S") + "-" + run_id
    work_dir = (args.work_dir or (REPO / "jobs" / f"oversub-{stamp}")).resolve()
    work_dir.mkdir(parents=True, exist_ok=True)

    # A second launcher must not reuse the same broker socket, logs or Compose files.
    with (work_dir / ".run-id").open("x") as marker:
        marker.write(run_id + "\n")
    base_env = load_env_file(args.env_file)
    base_scratch = Path(base_env.get("RESEARCHBOOST_SCRATCH_ROOT") or (work_dir / "scratch"))
    if not base_scratch.is_absolute():
        ap.error("RESEARCHBOOST_SCRATCH_ROOT must be absolute")
    if args.secrets_env_file:
        args.secrets_env_file = args.secrets_env_file.resolve(strict=True)
    cpus_spec = args.cpus or detect_host_cpus()
    worker_cpus, _ = partition_cpus(cpus_spec, max(1, args.workers))
    profiles = generate_profiles(work_dir / "profiles", gpus[0], set(world_sizes.values()),
                                 dry_run=args.dry_run, other_gpus=tuple(gpus[1:]))

    broker_proc = None
    if args.dry_run:
        sock_path = (args.broker_socket or work_dir / "sock/broker.sock").resolve()
    elif args.broker_socket:
        sock_path = args.broker_socket.resolve()
    else:
        sock_dir = work_dir / "sock"
        sock_dir.mkdir(parents=True, exist_ok=True)
        sock_path = sock_dir / "broker.sock"
        if len(os.fsencode(sock_path)) >= 108:
            ap.error("Unix socket path too long, choose a shorter --work-dir")
        broker_log = open(work_dir / "broker.log", "wb")
        broker_proc = subprocess.Popen(
            [
                sys.executable, "-u", str(HERE / "lease_broker_v2.py"),
                "--socket", str(sock_path),
                "--gpus", ",".join(map(str, gpus)),
                "--state-dir", str(work_dir / "broker-state"),
            ],
            stdout=broker_log,
            stderr=subprocess.STDOUT,
        )
    cgroup_parent = os.environ.get("SLOTD_CGROUP_PARENT")
    harbor_extra = args.harbor_extra[1:] if args.harbor_extra[:1] == ["--"] else args.harbor_extra

    if "--disable-verification" not in harbor_extra:
        harbor_extra.append("--disable-verification")

    def worker_loop(wid: int) -> list[tuple[str, int]]:
        failures = []
        cpuset = worker_cpus[wid]
        for idx in range(wid, len(tasks), args.workers):
            task = tasks[idx]
            owner = f"ov2-{run_id}-w{wid}-{idx}-{task}"
            t_dir = work_dir / f"trial-{idx:02d}-{task}"
            t_dir.mkdir(parents=True, exist_ok=True)
            w_scratch = base_scratch / owner
            w_env_file = t_dir / "researchboost.env"
            write_worker_env(base_env, w_scratch, w_env_file)

            ws = world_sizes[task]
            ov_compose = t_dir / "oversub-v2.compose.yaml"
            write_oversub_compose(
                ov_compose,
                gpus=gpus,
                cpuset=cpuset,
                sock_path=sock_path,
                profile_path=profiles[ws],
                scratch_task_dir=w_scratch / task,
                owner=owner,
                task=task,
                world_size=ws,
                cgroup_parent=cgroup_parent,
            )

            worker_jobs_dir = work_dir / f"jobs-w{wid}"
            cmd = [
                sys.executable,
                str(REPO / "scripts" / "run_trials.py"),
                "--env-file", str(w_env_file),
                "--jobs-dir", str(worker_jobs_dir),
                "--job-prefix", f"ov2w{wid}",
                "--harness", args.harness,
                "--smoke" if args.smoke else "--full",
                "--extra-docker-compose", str(ov_compose),
                "--trial", f"{task}:{args.agent}:{args.model}",
            ]
            if args.dry_run:
                cmd.append("--dry-run")
            if args.secrets_env_file:
                cmd += ["--secrets-env-file", str(args.secrets_env_file)]
            if args.agent_timeout_min is not None:
                cmd += ["--agent-timeout-min", str(args.agent_timeout_min)]
            if harbor_extra:
                cmd += ["--", *harbor_extra]

            child_env = dict(
                os.environ,
                PYTHONPATH=f"{REPO}{os.pathsep}{os.environ['PYTHONPATH']}" if os.environ.get("PYTHONPATH") else str(REPO),
                RBB_HOST_LEASE_SOCK=str(sock_path),
                GPU_CLAIM_OWNER=owner,
                GPU_WAIT_PAUSE_MAX_SEC="14400",
            )
            # Only the pool Compose override owns physical devices and scratch.
            # run_trials otherwise interprets the pool width as this task's world size.
            child_env.pop("SLOTD_GPUS", None)
            print(f"[oversub-v2] worker {wid} (CPUs {cpuset}) starting {task} (world_size={ws}, owner={owner})", flush=True)
            rc = subprocess.call(cmd, cwd=str(REPO), env=child_env)
            print(f"[oversub-v2] worker {wid} finished {task} (rc={rc})", flush=True)
            if rc != 0:
                failures.append((task, rc))
        return failures

    try:
        if not args.dry_run:
            wait_broker_ready(sock_path, gpus)
        count = min(args.workers, len(tasks))
        with ThreadPoolExecutor(max_workers=count) as pool:
            failures = [item for batch in pool.map(worker_loop, range(count)) for item in batch]
        # Aggregate per-worker summary.txt and results.jsonl into work_dir
        for fname in ("summary.txt", "results.jsonl"):
            chunks = [p.read_text(encoding="utf-8") for p in sorted(work_dir.glob(f"jobs-w*/{fname}")) if p.is_file()]
            if chunks:
                (work_dir / fname).write_text("".join(chunks), encoding="utf-8")
    finally:
        if broker_proc is not None:
            broker_proc.terminate()
            try:
                broker_proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                broker_proc.kill()
                broker_proc.wait()
            broker_log.close()

    if failures:
        sys.exit(f"oversub_run.py: {len(failures)} trial(s) failed: {failures}")


if __name__ == "__main__":
    main()
