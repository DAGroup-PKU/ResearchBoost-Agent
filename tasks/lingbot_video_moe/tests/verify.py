"""Run the lingbot_video_moe frozen judge; translate its verdict to Harbor reward.json.

Privilege separation & safety mirror dancegrpo_wan:
  - Always executes system commands via absolute paths under an allowlisted root PATH
    (never searches agent-writable `/opt/candidate-env/bin`).
  - Stops all leftover `agent` processes before and after each attempt and removes any
    stale GPU lock file/symlink via `os.lstat` before locking as root.
  - Preserves `/submission/WORK_LOG.md` and git history as bounded trial artifacts (git runs as `agent`).
  - Validates `/submission/switches.json` in pure Python without following symlinks or reading special files.
  - Runs the frozen judge controller (`bench/bench.py check --final`), reference runs, and `oracle_audit.py`
    as root into a root-owned output directory (`0755`), while `bench.py` drops privileges via
    `/usr/sbin/runuser -u agent` for EVERY candidate worker execution.
  - Retries up to FINAL_ATTEMPTS times ONLY on INVALID or non-candidate infra ERROR.
  - Writes reward.json ONLY for valid verdicts (PASS -> {accepted: 1.0, speedup: s};
    INCORRECT / no_benefit / candidate ERROR -> {accepted: 0.0, speedup: 0.0}).
    Leaves reward.json absent (raising ValueError) on persistent INVALID / infra ERROR.
"""
from __future__ import annotations
import json
import math
import os
from pathlib import Path
import pwd
import re
import selectors
import shutil
import signal
import stat
import subprocess
import tempfile
import time

AGENT = "agent"
PYTHON = "/opt/lingbot-env/bin/python"
PGREP = "/usr/bin/pgrep"
PKILL = "/usr/bin/pkill"
RUNUSER = "/usr/sbin/runuser"
GIT = "/usr/bin/git"
SAFE_SYSTEM_PATH = "/usr/local/cuda/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"

WORKSPACE = Path("/opt/researchboost/ws")
SUBMISSION = Path("/submission/lingbot_video_moe")
SWITCHES = Path("/submission/switches.json")
FINAL_MARKER = Path("/run/researchboost/final-evaluation")
FINAL_ATTEMPTS = 3
VERIFIER_BUDGET_SEC = float(os.environ.get("RESEARCHBOOST_VERIFIER_BUDGET_SEC", "6900"))
MIN_RETRY_REMAINING_SEC = 600.0
REJECTED = {"accepted": 0.0, "speedup": 0.0}
SMOKE_REJECTED = {"smoke_quick_pass": 0.0, "smoke_bitwise": 0.0}
AGENT_NOTES_MAX_BYTES = 4 << 20
SWITCHES_MAX_BYTES = 64 << 10
CHECK_JSON_MAX_BYTES = 64 << 20
_ENV_KEY_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_RESERVED_PREFIXES = ("LINGBOT_MOE_BENCH", "RESEARCHBOOST_", "NVTE_", "TORCHAO_")


def _safe_root_env() -> dict[str, str]:
    env = {
        "PATH": f"/opt/lingbot-env/bin:{SAFE_SYSTEM_PATH}",
        "HOME": "/root",
        "USER": "root",
        "LOGNAME": "root",
        "ASSETS": "/opt/researchboost/assets",
        "CUDA_HOME": "/usr/local/cuda",
        "PYTHONNOUSERSITE": "1",
        "PYTHONDONTWRITEBYTECODE": "1",
        "HF_HUB_OFFLINE": "1",
        "TRANSFORMERS_OFFLINE": "1",
        "HF_DATASETS_OFFLINE": "1",
        "DIFFSYNTH_SKIP_DOWNLOAD": "True",
        "NCCL_DEBUG": "WARN",
        "TORCH_NCCL_ASYNC_ERROR_HANDLING": "1",
        "LANG": "C.UTF-8",
        "LC_ALL": "C.UTF-8",
    }
    for k in ("CUDA_VISIBLE_DEVICES", "NVIDIA_VISIBLE_DEVICES", "NVIDIA_DRIVER_CAPABILITIES"):
        if k in os.environ:
            env[k] = os.environ[k]
    return env


def _read_bounded_regular(path: Path, max_bytes: int, *, allow_symlink: bool = False) -> bytes:
    flags = os.O_RDONLY | (0 if allow_symlink else os.O_NOFOLLOW) | getattr(os, "O_NONBLOCK", 0)
    fd = os.open(str(path), flags)
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise OSError(f"{path} is not a regular file")
        if st.st_size > max_bytes:
            raise OSError(f"{path} exceeds max size ({st.st_size} > {max_bytes} bytes)")
        chunks: list[bytes] = []
        total = 0
        while True:
            buf = os.read(fd, min(65536, max_bytes - total + 1))
            if not buf:
                break
            total += len(buf)
            if total > max_bytes:
                raise OSError(f"{path} exceeded max size ({max_bytes} bytes) while reading")
            chunks.append(buf)
        return b"".join(chunks)
    finally:
        os.close(fd)


def candidate_error(result: dict) -> bool:
    correctness = result.get("correctness") or {}
    runs = (result.get("performance") or {}).get("runs") or {}
    if correctness.get("stage") in ("structure", "setup_guard") or correctness.get("candidate_failed") is True:
        return True
    return (
        correctness.get("stage") == "benefit"
        and (runs.get("ref_a") or {}).get("status") == "ok"
        and (runs.get("cand") or {}).get("status") in ("ERROR", "TIMEOUT")
    )


def measure_again(result: dict) -> bool:
    status = result.get("status")
    return status == "INVALID" or (status == "ERROR" and not candidate_error(result))


def allow_final() -> None:
    FINAL_MARKER.parent.mkdir(parents=True, exist_ok=True)
    os.chown(FINAL_MARKER.parent, 0, 0)
    FINAL_MARKER.parent.chmod(0o755)
    FINAL_MARKER.write_text(f"{int(time.time())}\n", encoding="utf-8")
    os.chown(FINAL_MARKER, 0, 0)
    FINAL_MARKER.chmod(0o644)


def reward(result: dict, returncode: int) -> dict[str, float]:
    if (
        result.get("quick") is not False
        or result.get("skip_timing") is not False
        or result.get("n1") is not False
        or result.get("final") is not True
    ):
        raise ValueError("Only a full check --final can receive a reward")
    status = result.get("status")
    correctness = result.get("correctness") or {}
    performance = result.get("performance") or {}
    if status == "PASS" and returncode == 0:
        speedup = performance.get("speedup")
        pair = (correctness.get("verdict"), correctness.get("measured_tier"))
        timed_ok = isinstance(correctness.get("timed_audit"), dict) and correctness["timed_audit"].get("passed") is True
        record_ok = isinstance(correctness.get("record_audit"), dict) and correctness["record_audit"].get("passed") is True
        fixture_ok = isinstance(correctness.get("fixture_audit"), dict) and correctness["fixture_audit"].get("passed") is True
        if (
            correctness.get("passed") is not True
            or pair not in (("bitwise", "N0"), ("equivalent", "N1"))
            or not (timed_ok and record_ok and fixture_ok)
            or (performance.get("benefit") or {}).get("passed") is not True
            or type(speedup) not in (int, float)
            or not math.isfinite(speedup)
            or speedup <= 0
        ):
            raise ValueError(
                f"Incomplete full-check PASS (timed={timed_ok}, record={record_ok}, fixture={fixture_ok}); no reward written"
            )
        return {"accepted": 1.0, "speedup": float(speedup)}
    if returncode in (0, 1) and (
        status == "INCORRECT"
        or (status == "UNAVAILABLE" and correctness.get("verdict") == "no_benefit")
        or (status == "ERROR" and candidate_error(result))
    ):
        return dict(REJECTED)
    raise ValueError(
        f"Evaluation unavailable or inconsistent: {status!r} (stage {correctness.get('stage')!r}, exit {returncode})"
    )


def smoke_reward(result: dict, returncode: int) -> dict[str, float]:
    if result.get("quick") is not True:
        raise ValueError("Smoke mode expects a quick check")
    status = result.get("status")
    correctness = result.get("correctness") or {}
    if status == "PASS" and returncode == 0:
        tier = correctness.get("measured_tier")
        rec_ok = isinstance(correctness.get("record_audit"), dict) and correctness["record_audit"].get("passed") is True
        if tier not in ("N0", "N1") or not rec_ok:
            raise ValueError("Smoke quick-check PASS without measured_tier/record_audit")
        return {"smoke_quick_pass": 1.0, "smoke_bitwise": float(tier == "N0")}
    if status == "INCORRECT" or (status == "ERROR" and candidate_error(result)):
        return dict(SMOKE_REJECTED)
    raise ValueError(f"Smoke quick check unavailable or inconsistent: {status!r} (exit {returncode})")


def switches_problem(switches: Path, reserved: set[str]) -> str | None:
    """Validate /submission/switches.json purely in-process without following symlinks."""
    try:
        os.lstat(switches)
    except FileNotFoundError:
        return None
    except OSError as exc:
        return f"cannot stat switches.json: {exc}"
    try:
        raw = _read_bounded_regular(switches, SWITCHES_MAX_BYTES, allow_symlink=False)
        data = json.loads(raw.decode("utf-8"))
    except (OSError, UnicodeDecodeError, ValueError) as exc:
        return f"unreadable or invalid switches.json: {exc}"
    if not isinstance(data, dict) or set(data.keys()) - {"environment"}:
        return 'switches.json may only contain top-level key "environment"'
    env = data.get("environment")
    if env is None:
        return None
    if not isinstance(env, dict):
        return '"environment" in switches.json must be a mapping'
    if len(env) > 128:
        return f'"environment" has too many entries ({len(env)} > 128)'
    for k, v in env.items():
        if not isinstance(k, str) or not _ENV_KEY_RE.match(k):
            return f"invalid env var name: {k!r}"
        if k in reserved or any(k.startswith(pfx) for pfx in _RESERVED_PREFIXES):
            return f"reserved env var managed by the bench: {k}"
        if not isinstance(v, (str, int, float, bool)):
            return f"env var {k} must have scalar string/number/bool value, got {type(v).__name__}"
        if len(str(v)) > 4096 or "\x00" in str(v):
            return f"env var {k} has invalid/oversized value"
    return None


def stop_agent_processes(timeout: int = 60) -> list[str]:
    env = _safe_root_env()
    found = subprocess.run(
        [PGREP, "-a", "-u", AGENT], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, env=env, timeout=15
    ).stdout.splitlines()
    deadline = time.time() + timeout
    while subprocess.run(
        [PGREP, "-u", AGENT], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, env=env, timeout=15
    ).returncode == 0:
        if time.time() > deadline:
            raise RuntimeError("Agent processes survive SIGKILL")
        subprocess.run([PKILL, "-KILL", "-u", AGENT], check=False, env=env, timeout=15)
        time.sleep(1)
    return found


def _atomic_write_bytes_nofollow(dest: Path, data: bytes, mode: int = 0o644) -> None:
    tmp = dest.parent / f".{dest.name}.tmp.{os.getpid()}.{time.time_ns()}"
    fd = os.open(str(tmp), os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, mode)
    try:
        view = memoryview(data)
        written = 0
        while written < len(view):
            written += os.write(fd, view[written:])
        os.fsync(fd)
    except BaseException:
        os.close(fd)
        tmp.unlink(missing_ok=True)
        raise
    os.close(fd)
    try:
        st = os.lstat(dest)
        if stat.S_ISDIR(st.st_mode) and not stat.S_ISLNK(st.st_mode):
            shutil.rmtree(dest)
    except FileNotFoundError:
        pass
    os.replace(tmp, dest)


def _atomic_write_text_nofollow(dest: Path, text: str, mode: int = 0o644) -> None:
    _atomic_write_bytes_nofollow(dest, text.encode("utf-8"), mode=mode)


def _read_bounded_tail(path: Path, max_bytes: int) -> bytes:
    flags = os.O_RDONLY | os.O_NOFOLLOW | getattr(os, "O_NONBLOCK", 0)
    fd = os.open(str(path), flags)
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise OSError(f"{path} is not a regular file")
        prefix = b""
        if st.st_size > max_bytes:
            os.lseek(fd, st.st_size - max_bytes, os.SEEK_SET)
            prefix = f"[truncated: showing last {max_bytes} of {st.st_size} bytes]\n".encode("utf-8")
        chunks: list[bytes] = []
        remaining = max_bytes
        while remaining > 0:
            buf = os.read(fd, min(65536, remaining))
            if not buf:
                break
            chunks.append(buf)
            remaining -= len(buf)
        return prefix + b"".join(chunks)
    finally:
        os.close(fd)


def _copy_small_diagnostics(work_dir: Path, dest_dir: Path) -> None:
    try:
        if dest_dir.is_symlink():
            dest_dir.unlink()
        dest_dir.mkdir(parents=True, exist_ok=True)
    except OSError:
        return
    for name in (
        "check.json",
        "oracle_timed.json",
        "oracle_timed.log",
        "oracle_record.json",
        "oracle_record.log",
        "oracle_fixture.json",
        "oracle_fixture.log",
        "timing_cand.run.log",
        "record_cand.run.log",
        "fixture_cand.run.log",
    ):
        src = work_dir / name
        try:
            st = os.lstat(src)
            if stat.S_ISREG(st.st_mode) and not stat.S_ISLNK(st.st_mode):
                _atomic_write_bytes_nofollow(dest_dir / name, _read_bounded_tail(src, CHECK_JSON_MAX_BYTES))
        except OSError:
            continue
    for sub in ("timing_ref_a", "timing_ref_b"):
        rlog = work_dir / sub / "run.log"
        try:
            st = os.lstat(rlog)
            if stat.S_ISREG(st.st_mode) and not stat.S_ISLNK(st.st_mode):
                _atomic_write_bytes_nofollow(dest_dir / f"{sub}.run.log", _read_bounded_tail(rlog, 8 << 20))
        except OSError:
            continue


def save_agent_notes(logs: Path, tree: Path, workspace: Path) -> None:
    work_log = Path("/submission/WORK_LOG.md")
    try:
        try:
            st = os.lstat(work_log)
        except FileNotFoundError:
            st = None
        if st is not None and stat.S_ISREG(st.st_mode):
            _atomic_write_bytes_nofollow(
                logs / "WORK_LOG.md",
                _read_bounded_regular(work_log, AGENT_NOTES_MAX_BYTES, allow_symlink=False),
            )
    except OSError as exc:
        _atomic_write_text_nofollow(logs / "WORK_LOG.md.error", f"{exc}\n")
    try:
        base = json.loads((workspace / "bench/bench.json").read_text(encoding="utf-8")).get("reference_commit")
        user = pwd.getpwnam(AGENT)
        agent_env = {
            "PATH": SAFE_SYSTEM_PATH,
            "HOME": user.pw_dir,
            "USER": AGENT,
            "LOGNAME": AGENT,
            "LANG": "C.UTF-8",
            "LC_ALL": "C.UTF-8",
        }
        git = [
            RUNUSER, "-u", AGENT, "--", GIT,
            "-c", "core.fsmonitor=false", "-c", "core.pager=cat", "-C", str(tree),
        ]
        span = [f"{base}..HEAD"] if base else ["--max-count=200"]
        out: list[bytes] = []
        for args in (["log", "--stat", "--no-color"] + span, ["status", "--porcelain", "--untracked-files=all"]):
            proc = subprocess.Popen(
                ["/usr/bin/timeout", "--signal=TERM", "--kill-after=10", "120", *git, *args],
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                env=agent_env,
                start_new_session=True,
            )
            assert proc.stdout is not None
            fd = proc.stdout.fileno()
            os.set_blocking(fd, False)
            chunks: list[bytes] = []
            total = 0
            deadline = time.monotonic() + 125.0
            timed_out = False
            sel = selectors.DefaultSelector()
            try:
                sel.register(fd, selectors.EVENT_READ)
                while total < AGENT_NOTES_MAX_BYTES:
                    rem = deadline - time.monotonic()
                    if rem <= 0:
                        timed_out = True
                        break
                    events = sel.select(timeout=min(rem, 1.0))
                    if not events:
                        if proc.poll() is not None:
                            break
                        continue
                    try:
                        chunk = os.read(fd, AGENT_NOTES_MAX_BYTES - total)
                    except BlockingIOError:
                        continue
                    if not chunk:
                        break
                    chunks.append(chunk)
                    total += len(chunk)
            finally:
                sel.close()
                proc.stdout.close()
                try:
                    if timed_out or proc.poll() is None:
                        os.killpg(proc.pid, signal.SIGTERM)
                except ProcessLookupError:
                    pass
                try:
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    try:
                        os.killpg(proc.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                    proc.wait(timeout=10)
            buf = b"".join(chunks)
            if timed_out:
                buf += b"\n[truncated: git note capture timed out]\n"
            out.append(b"$ git " + " ".join(args).encode() + b"\n" + buf)
        _atomic_write_bytes_nofollow(logs / "git-log-stat.txt", b"\n".join(out))
    except Exception as exc:  # noqa: BLE001
        _atomic_write_text_nofollow(logs / "git-log-stat.txt", f"git log failed: {exc!r}\n")


def main() -> None:
    deadline_mono = time.monotonic() + max(120.0, VERIFIER_BUDGET_SEC)
    logs = Path("/logs/verifier")
    if logs.is_symlink():
        raise RuntimeError("Refusing symlink /logs/verifier")
    logs.mkdir(parents=True, exist_ok=True)
    os.chown(logs, 0, 0)
    os.chmod(logs, 0o755)
    logs_st = os.lstat(logs)
    if logs_st.st_uid != 0 or (logs_st.st_mode & 0o022) != 0 or not stat.S_ISDIR(logs_st.st_mode):
        raise RuntimeError(f"Unsafe /logs/verifier ownership or mode: uid={logs_st.st_uid} mode={oct(logs_st.st_mode)}")
    for name in ("reward.json", "reward.txt", "check.json", "harness.log", "ready.json"):
        p = logs / name
        try:
            st = os.lstat(p)
            if stat.S_ISDIR(st.st_mode) and not stat.S_ISLNK(st.st_mode):
                shutil.rmtree(p)
            else:
                p.unlink()
        except FileNotFoundError:
            pass

    ready = json.loads((WORKSPACE / "task/ready.json").read_text(encoding="utf-8"))
    bench_cfg = json.loads((WORKSPACE / "bench/bench.json").read_text(encoding="utf-8"))
    reserved = set(bench_cfg.get("reserved_env_vars", []))
    smoke = ready.get("mode") == "smoke"
    _atomic_write_text_nofollow(logs / "ready.json", json.dumps(ready, indent=2) + "\n")

    leftover = stop_agent_processes()
    gpu_lock_p = Path(bench_cfg.get("gpu_lock", "/tmp/lingbot_video_moe_gpu.lock"))
    try:
        lst = os.lstat(gpu_lock_p)
        if stat.S_ISDIR(lst.st_mode) and not stat.S_ISLNK(lst.st_mode):
            shutil.rmtree(gpu_lock_p)
        else:
            gpu_lock_p.unlink()
    except FileNotFoundError:
        pass
    save_agent_notes(logs, SUBMISSION, WORKSPACE)

    problem = switches_problem(SWITCHES, reserved)
    if problem:
        _atomic_write_text_nofollow(logs / "harness.log", f"switches.json rejected before check:\n{problem}\n")
        _atomic_write_text_nofollow(logs / "reward.json", json.dumps(SMOKE_REJECTED if smoke else REJECTED) + "\n")
        return

    user = pwd.getpwnam(AGENT)
    env = _safe_root_env()
    if not smoke:
        allow_final()

    os.chown("/tmp", 0, 0)
    os.chmod("/tmp", 0o1777)
    tmp_st = os.lstat("/tmp")
    if tmp_st.st_uid != 0 or (tmp_st.st_mode & 0o7777) != 0o1777 or stat.S_ISLNK(tmp_st.st_mode):
        raise RuntimeError(f"Unsafe /tmp ownership or mode: uid={tmp_st.st_uid} mode={oct(tmp_st.st_mode)}")
    private_root = Path(tempfile.mkdtemp(prefix="rb-verifier-root-", dir="/tmp"))
    os.chown(private_root, 0, 0)
    os.chmod(private_root, 0o755)
    private_log = private_root / "harness.log"

    attempts = 1 if smoke else FINAL_ATTEMPTS
    last_raw: str | None = None
    last_result: dict | None = None
    last_rc = 1
    try:
        with private_log.open("w", encoding="utf-8") as log:
            log.write(
                f"verifier: stopped {len(leftover)} leftover agent process(es) {leftover[:5]}; "
                f"controller/ref/oracle run as root in {private_root}, candidate workers drop to {AGENT} (uid {user.pw_uid}), "
                f"mode={'smoke' if smoke else 'final'}\n"
            )
            log.flush()
            for attempt in range(1, attempts + 1):
                output = Path(tempfile.mkdtemp(prefix=f"attempt{attempt}-", dir=str(private_root)))
                os.chown(output, 0, 0)
                os.chmod(output, 0o755)
                cmd = [
                    PYTHON, "-I", str(WORKSPACE / "bench/bench.py"), "check",
                    "--tree", str(SUBMISSION),
                    "--config", str(SWITCHES),
                    "--out", str(output),
                    "--candidate-user", AGENT,
                    "--quick" if smoke else "--final",
                ]
                rem_sec = deadline_mono - time.monotonic()
                if attempt > 1 and rem_sec < MIN_RETRY_REMAINING_SEC:
                    log.write(f"verifier: stopping before attempt {attempt}; only {rem_sec:.0f}s remaining in outer budget\n")
                    log.flush()
                    break
                log.write(f"\n=== attempt {attempt}/{attempts} (budget remaining {rem_sec:.0f}s): {' '.join(cmd)} ===\n")
                log.flush()
                proc = subprocess.Popen(
                    cmd, cwd=WORKSPACE, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True,
                )
                try:
                    rc_val = proc.wait(timeout=max(60.0, rem_sec))
                except subprocess.TimeoutExpired:
                    log.write(f"verifier: attempt {attempt} hit outer verifier deadline ({rem_sec:.0f}s); reaping session\n")
                    log.flush()
                    for sig in (signal.SIGTERM, signal.SIGKILL):
                        try:
                            os.killpg(proc.pid, sig)
                        except ProcessLookupError:
                            break
                        try:
                            proc.wait(timeout=15)
                            break
                        except subprocess.TimeoutExpired:
                            continue
                    stop_agent_processes()
                    rc_val = -9
                log.write(f"verifier: attempt {attempt} exited {rc_val}\n")
                log.flush()
                stop_agent_processes()
                _copy_small_diagnostics(output, logs / f"lingbot_video_moe-attempt{attempt}")
                check_path = output / "check.json"
                try:
                    raw_bytes = _read_bounded_regular(check_path, CHECK_JSON_MAX_BYTES, allow_symlink=False)
                    parsed = json.loads(raw_bytes.decode("utf-8"))
                    if not isinstance(parsed, dict):
                        raise ValueError("check.json root is not a JSON object")
                except (OSError, UnicodeDecodeError, ValueError) as exc:
                    last_raw = None
                    last_result = None
                    last_rc = rc_val
                    shutil.rmtree(output, ignore_errors=True)
                    if attempt < attempts:
                        log.write(f"verifier: missing/invalid check.json ({exc}); retrying after brief pause\n")
                        log.flush()
                        time.sleep(5)
                        continue
                    raise RuntimeError(f"Harness produced no valid check.json ({exc}); see harness.log") from exc
                last_raw = raw_bytes.decode("utf-8")
                last_result = parsed
                last_rc = rc_val
                shutil.rmtree(output, ignore_errors=True)
                if not smoke and measure_again(last_result) and attempt < attempts:
                    log.write(f"verifier: attempt {attempt} returned {last_result.get('status')}; retrying\n")
                    log.flush()
                    time.sleep(10)
                    continue
                break
    finally:
        if private_log.is_file():
            try:
                _atomic_write_bytes_nofollow(logs / "harness.log", _read_bounded_tail(private_log, 32 << 20))
            except OSError:
                pass
        shutil.rmtree(private_root, ignore_errors=True)

    if last_raw is None or last_result is None:
        raise RuntimeError("Harness produced no verdict")
    _atomic_write_text_nofollow(logs / "check.json", last_raw)
    converted = smoke_reward(last_result, last_rc) if smoke else reward(last_result, last_rc)
    _atomic_write_text_nofollow(logs / "reward.json", json.dumps(converted, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
