"""Run the MiniMax-H3 DiffusionNFT judge; translate its verdict without changing gates.

A full-check PASS (tier N0, N1, or N2) is accepted.
"""
from __future__ import annotations

import json
import math
import os
from pathlib import Path
import pwd
import shutil
import signal
import stat
import subprocess
import tempfile
import time

AGENT = "agent"
CANDIDATE = "/submission/minimax_h3_diffusion_nft"
REJECTED = {"accepted": 0.0, "speedup": 0.0}
FINAL_MARKER = Path("/run/researchboost/final-evaluation")
ACCEPTED_TIERS = ("N0", "N1", "N2")
ACCEPTED_VERDICTS = ("bitwise", "equivalent")


def candidate_error(result: dict) -> bool:
    """ERROR verdicts caused by the candidate (scored as rejection rather than infra failure)."""
    correctness = result.get("correctness") or {}
    runs = (result.get("performance") or {}).get("runs") or {}
    if correctness.get("stage") == "structure":
        return True
    if correctness.get("stage") == "record" and correctness.get("verdict") == "error":
        return True
    return (
        correctness.get("stage") == "benefit"
        and (runs.get("ref1") or {}).get("status") == "OK"
        and (runs.get("cand") or {}).get("status") == "ERROR"
    )


def allow_final() -> None:
    """Create the root-owned marker and unlock the held-out reference record for final verification."""
    FINAL_MARKER.parent.mkdir(parents=True, exist_ok=True)
    os.chown(FINAL_MARKER.parent, 0, 0)
    FINAL_MARKER.parent.chmod(0o755)
    FINAL_MARKER.write_text("%d\n" % int(time.time()))
    os.chown(FINAL_MARKER, 0, 0)
    FINAL_MARKER.chmod(0o644)
    heldout_dir = Path("/opt/researchboost/records_final")
    heldout_file = heldout_dir / "ref_numerics_heldout.json"
    if heldout_dir.is_dir():
        os.chown(heldout_dir, 0, 0)
        heldout_dir.chmod(0o755)
    if heldout_file.is_file():
        os.chown(heldout_file, 0, 0)
        heldout_file.chmod(0o644)


def reward(result: dict, returncode: int) -> dict[str, float]:
    if result.get("quick") is not False or result.get("skip_timing") is not False or result.get("final") is not True:
        raise ValueError("Only a full check --final can receive a reward")
    status = result.get("status")
    correctness = result.get("correctness") or {}
    performance = result.get("performance") or {}
    if status == "PASS" and returncode == 0:
        speedup = performance.get("speedup")
        if (
            correctness.get("passed") is not True
            or correctness.get("measured_tier") not in ACCEPTED_TIERS
            or correctness.get("verdict") not in ACCEPTED_VERDICTS
            or (performance.get("benefit") or {}).get("passed") is not True
            or type(speedup) not in (int, float)
            or not math.isfinite(speedup)
            or speedup <= 0
        ):
            raise ValueError("Incomplete full-check PASS; no reward written")
        return {"accepted": 1.0, "speedup": float(speedup)}
    if returncode == 1 and (
        status == "INCORRECT"
        or (status == "UNAVAILABLE" and (result.get("verdict") == "no_benefit" or correctness.get("verdict") == "no_benefit"))
        or (status == "ERROR" and candidate_error(result))
    ):
        return dict(REJECTED)
    raise ValueError("Evaluation unavailable or inconsistent: %r (exit %s)" % (status, returncode))


def smoke_reward(result: dict, returncode: int) -> dict[str, float]:
    """Smoke mode: quick check only (not a benchmark score)."""
    status = result.get("status")
    if status == "PASS" and returncode == 0:
        bitwise = (result.get("correctness") or {}).get("bitwise_identical")
        if type(bitwise) is not bool:
            raise ValueError("Smoke quick-check PASS without a bitwise flag")
        return {"smoke_quick_pass": 1.0, "smoke_bitwise": float(bitwise)}
    if returncode == 1 and (status == "INCORRECT" or (status == "ERROR" and candidate_error(result))):
        return {"smoke_quick_pass": 0.0, "smoke_bitwise": 0.0}
    raise ValueError("Smoke quick check unavailable or inconsistent: %r (exit %s)" % (status, returncode))


def switches_problem(path: Path, reserved: set[str], allowed: set[str]) -> str | None:
    """Validate /submission/switches.json before launching the judge."""
    try:
        data = json.loads(path.read_text())
    except (OSError, ValueError) as error:
        return "unreadable: %s" % error
    if not isinstance(data, dict) or set(data) - {"environment", "notes", "description"}:
        return 'only an "environment" mapping is accepted'
    env = data.get("environment") or {}
    if not isinstance(env, dict):
        return '"environment" must be a mapping'
    bad_reserved = sorted(str(k) for k in env if str(k) in reserved)
    if bad_reserved:
        return "reserved by the bench: %s" % bad_reserved
    bad_unknown = sorted(str(k) for k in env if str(k) not in allowed)
    if bad_unknown:
        return "disallowed switch key(s): %s" % bad_unknown
    return None


def root_only(path: str) -> bool:
    """True if `path` exists and it plus every ancestor directory is owned by root and not group/other writable."""
    path = path if os.path.isabs(path) else os.path.join(os.getcwd(), path)
    todo, cur, links = path.split("/")[::-1], "/", 0
    try:
        if os.stat("/").st_uid != 0 or os.stat("/").st_mode & 0o022:
            return False
        while todo:
            part = todo.pop()
            if part in ("", "."):
                continue
            if part == "..":
                cur = os.path.dirname(cur)
                continue
            nxt = os.path.join(cur, part)
            st = os.lstat(nxt)
            if stat.S_ISLNK(st.st_mode):
                links += 1
                if links > 40:
                    return False
                target = os.readlink(nxt)
                cur = "/" if target.startswith("/") else cur
                todo.extend(target.split("/")[::-1])
                continue
            if st.st_uid != 0 or st.st_mode & 0o022:
                return False
            cur = nxt
        return True
    except OSError:
        return False


def safe_path(path: str) -> str:
    """Entries of PATH that only root can modify (protocol supplement C10)."""
    keep = []
    for entry in path.split(os.pathsep):
        if entry and os.path.isabs(entry) and entry not in keep and os.path.isdir(entry) and root_only(entry):
            keep.append(entry)
    return os.pathsep.join(keep)


SAFE_PATH = safe_path(
    os.pathsep.join(
        (os.environ.get("PATH", ""), "/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin")
    )
)
JUDGE_PYTHON = "/opt/minimax-h3-env/bin/python"


def tool(name: str) -> str:
    """Return the absolute path of a root-only program on SAFE_PATH."""
    found = shutil.which(name, path=SAFE_PATH)
    if not found or not root_only(found):
        raise RuntimeError("%s: no root-only program on %s" % (name, SAFE_PATH))
    return found


def agent_env(**extra: str) -> dict[str, str]:
    """Environment for judge runs as the agent: SAFE_PATH and neutral global git config."""
    return dict(os.environ, PATH=SAFE_PATH, GIT_CONFIG_GLOBAL=os.devnull, **extra)


def proc_status(pid: int):
    try:
        with open("/proc/%d/status" % pid) as stream:
            fields = dict(line.split(":", 1) for line in stream.read().splitlines() if ":" in line)
        with open("/proc/%d/stat" % pid) as stream:
            data = stream.read()
        start = data[data.rindex(")") + 2 :].split()[19]
        return int(fields["Uid"].split()[0]), fields["State"].split()[0], start
    except (OSError, ValueError, KeyError, IndexError):
        return None


def proc_cmdline(pid: int) -> str:
    try:
        with open("/proc/%d/cmdline" % pid, "rb") as stream:
            return stream.read(300).replace(b"\0", b" ").decode(errors="replace").strip()
    except OSError:
        return "?"


def agent_processes(uid: int) -> dict[int, str]:
    procs: dict[int, str] = {}
    for name in os.listdir("/proc"):
        if name.isdigit():
            found = proc_status(int(name))
            if found and found[0] == uid and found[1] not in ("Z", "X"):
                procs[int(name)] = found[2]
    return procs


def kill_process(pid: int, uid: int, start: str) -> None:
    handle = None
    try:
        handle = os.pidfd_open(pid)
    except (AttributeError, OSError):
        pass
    try:
        again = proc_status(pid)
        if not again or again[0] != uid or again[2] != start or again[1] in ("Z", "X"):
            return
        if handle is not None:
            signal.pidfd_send_signal(handle, signal.SIGKILL)
        else:
            os.kill(pid, signal.SIGKILL)
    except OSError:
        pass
    finally:
        if handle is not None:
            os.close(handle)


def stop_agent_processes(timeout: int = 60) -> list[str]:
    """Stop every live process owned by the agent user directly via /proc."""
    uid = pwd.getpwnam(AGENT).pw_uid
    found = ["%d %s" % (pid, proc_cmdline(pid)) for pid in sorted(agent_processes(uid))]
    deadline = time.time() + timeout
    while True:
        live = agent_processes(uid)
        if not live:
            return found
        if time.time() > deadline:
            raise RuntimeError(
                "Agent processes survive SIGKILL: %s"
                % ["%d %s" % (pid, proc_cmdline(pid)) for pid in sorted(live)[:5]]
            )
        for pid, start in live.items():
            kill_process(pid, uid, start)
        time.sleep(1)


AGENT_NOTES_MAX_BYTES = 4 << 20


def save_agent_notes(logs: Path, tree: str, workspace: Path) -> None:
    """Capture commit history and working-tree status as trial artifacts before judging."""
    try:
        base = json.loads((workspace / "bench/bench.json").read_text()).get("reference_commit")
        git_cmd = [
            tool("runuser"),
            "-u",
            AGENT,
            "--",
            tool("git"),
            "-c",
            "core.fsmonitor=false",
            "-c",
            "core.pager=cat",
            "-C",
            str(tree),
        ]
        if base:
            chk = subprocess.run(
                git_cmd + ["rev-parse", "--verify", "--quiet", "%s^{commit}" % base],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=30,
                env=agent_env(),
            )
            if chk.returncode != 0:
                base = None
        span = ["%s..HEAD" % base] if base else ["--max-count=200"]
        out = []
        for args in (["log", "--stat", "--no-color"] + span, ["status", "--porcelain", "--untracked-files=all"]):
            done = subprocess.run(
                git_cmd + args,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                timeout=300,
                env=agent_env(),
            )
            out.append(b"$ git %s\n" % " ".join(args).encode() + done.stdout[:AGENT_NOTES_MAX_BYTES])
        (logs / "git-log-stat.txt").write_bytes(b"\n".join(out))
    except Exception as exc:  # noqa: BLE001 - artifacts only
        (logs / "git-log-stat.txt").write_text("git log failed: %r\n" % exc)


def main() -> None:
    logs = Path("/logs/verifier")
    logs.mkdir(parents=True, exist_ok=True)
    for name in ("reward.json", "reward.txt"):
        (logs / name).unlink(missing_ok=True)

    workspace = Path("/opt/researchboost/ws")
    ready = json.loads((workspace / "task/ready.json").read_text())
    smoke = ready.get("mode") == "smoke"
    (logs / "ready.json").write_text(json.dumps(ready, indent=1) + "\n")
    convert = smoke_reward if smoke else reward

    bench_cfg = json.loads((workspace / "bench/bench.json").read_text())
    switches = Path("/submission/switches.json")
    reserved = set(bench_cfg.get("reserved_env") or [])
    allowed = set(bench_cfg.get("allowed_switches") or [])
    problem = switches_problem(switches, reserved, allowed)
    if problem:
        (logs / "harness.log").write_text("switches.json rejected before the check: %s\n" % problem)
        rejected = {"smoke_quick_pass": 0.0, "smoke_bitwise": 0.0} if smoke else dict(REJECTED)
        (logs / "reward.json").write_text(json.dumps(rejected) + "\n")
        return

    leftover = stop_agent_processes()
    save_agent_notes(logs, CANDIDATE, workspace)
    leftover += stop_agent_processes()

    user = pwd.getpwnam(AGENT)
    output = tempfile.mkdtemp(prefix="minimax-h3-final-", dir=str(logs))
    os.chown(output, user.pw_uid, user.pw_gid)

    env = agent_env(
        ASSETS="/opt/researchboost/assets",
        HOME=user.pw_dir,
        USER=AGENT,
        LOGNAME=AGENT,
        PYTHONNOUSERSITE="1",
    )
    if not root_only(JUDGE_PYTHON):
        raise RuntimeError("%s is not root-only" % JUDGE_PYTHON)

    command = [
        tool("runuser"),
        "-u",
        AGENT,
        "--",
        JUDGE_PYTHON,
        str(workspace / "bench/bench.py"),
        "check",
        "--tree",
        CANDIDATE,
        "--config",
        str(switches),
        "--out",
        output,
    ]
    command += ["--quick"] if smoke else ["--final"]
    if not smoke:
        allow_final()

    with (logs / "harness.log").open("w") as log_f:
        log_f.write(
            "verifier: stopped %d leftover agent process(es) %s; judge runs as %s (uid %d), PATH %s\n"
            % (len(leftover), leftover[:5], AGENT, user.pw_uid, SAFE_PATH)
        )
        log_f.flush()
        completed = subprocess.run(command, cwd=workspace, env=env, stdout=log_f, stderr=subprocess.STDOUT)

    stop_agent_processes()
    check_path = Path(output) / "check.json"
    if not check_path.is_file():
        raise RuntimeError("Harness produced no verdict; see harness.log")
    raw = check_path.read_text()
    (logs / "check.json").write_text(raw)
    converted = convert(json.loads(raw), completed.returncode)
    (logs / "reward.json").write_text(json.dumps(converted, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
