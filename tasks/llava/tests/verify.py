"""Run the existing LLaVA judge; translate its verdict without changing gates.

LLaVA's `bench.py check` exits 0 for every verdict it writes (PASS, INCORRECT, UNAVAILABLE, ERROR, INVALID), so the
verdict is read from check.json alone; a missing check.json is an evaluation failure, not a candidate result.
"""
import json
import math
import os
from pathlib import Path
import pwd
import subprocess
import sys
import tempfile
import time

sys.path.insert(0, str(Path(__file__).resolve().parent))
import final_fallback  # noqa: E402

AGENT = "agent"
PYTHON = "/opt/llava-env/bin/python"
WORKSPACE = Path("/opt/researchboost/ws")
REJECTED = {"accepted": 0.0, "speedup": 0.0}
SMOKE_REJECTED = {"smoke_quick_pass": 0.0, "smoke_bitwise": 0.0}


LLAVA_RESERVED = {
    "TMPDIR", "TMP", "TEMP", "TORCHINDUCTOR_CACHE_DIR", "TRITON_CACHE_DIR", "CUDA_CACHE_PATH",
    "CUDA_VISIBLE_DEVICES", "PYTHONPATH", "NVIDIA_TF32_OVERRIDE", "CUBLAS_WORKSPACE_CONFIG",
    "HF_HOME", "HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "MASTER_PORT", "MASTER_ADDR",
}


def candidate_error(result):
    """ERROR verdicts the candidate caused, scored as a rejection instead of being left unscored: a changed setup
    (the judge's setup guard), a candidate timing run that failed after the reference run succeeded, or a candidate
    record/trajectory run that failed."""
    correctness = result.get("correctness") or {}
    runs = (result.get("performance") or {}).get("runs") or {}
    stage = correctness.get("stage")
    if stage in ("setup_guard", "structure", "bitwise", "loader_check", "evaluation_aborted"):
        return not (stage == "loader_check" and "reference_error" in correctness)
    if stage == "statistical" and (
        correctness.get("verdict") == "error" or (correctness.get("trajectory") or {}).get("status") == "ERROR"
    ):
        return True
    return (stage == "benefit" and (runs.get("ref_a") or {}).get("status") == "ok"
            and (runs.get("cand") or {}).get("status") in ("ERROR", "TIMEOUT"))


FINAL_MARKER = Path("/run/researchboost/final-evaluation")


def allow_final():
    """The judge refuses `check --final` to the agent user unless this root-owned marker exists in a root-owned
    directory the agent cannot write (bench.py final_allowed); written here, after the agent's processes are stopped."""
    FINAL_MARKER.parent.mkdir(parents=True, exist_ok=True)
    os.chown(FINAL_MARKER.parent, 0, 0)
    FINAL_MARKER.parent.chmod(0o755)
    FINAL_MARKER.write_text("%d\n" % int(time.time()))
    os.chown(FINAL_MARKER, 0, 0)
    FINAL_MARKER.chmod(0o644)


def reward(result):
    if (result.get("quick") is not False or result.get("skip_timing") is not False or result.get("n1") is not False
            or result.get("final") is not True):
        raise ValueError("Only a full check --final can receive a reward")
    status = result.get("status")
    correctness = result.get("correctness") or {}
    performance = result.get("performance") or {}
    if status == "PASS":
        speedup = performance.get("speedup")
        if (correctness.get("passed") is not True
                or correctness.get("verdict") not in ("bitwise", "equivalent")
                or (performance.get("benefit") or {}).get("passed") is not True
                or type(speedup) not in (int, float)
                or not math.isfinite(speedup) or speedup <= 0):
            raise ValueError("Incomplete full-check PASS; no reward written")
        return {"accepted": 1.0, "speedup": float(speedup)}
    if (status == "INCORRECT" or (status == "UNAVAILABLE" and correctness.get("verdict") == "no_benefit")
            or (status == "ERROR" and candidate_error(result))):
        return dict(REJECTED)
    raise ValueError("Evaluation unavailable or inconsistent: %r (stage %r)" % (status, correctness.get("stage")))


def smoke_reward(result):
    """Smoke mode: the quick check only. Not a benchmark score: no timing, no trajectories.
    The quick check fails only on exact checks; a non-bitwise candidate passes it and would be decided by the
    statistical gate of a full check, which smoke mode does not prepare. smoke_bitwise tells the two apart."""
    if result.get("quick") is not True:
        raise ValueError("Smoke mode expects a quick check")
    status = result.get("status")
    if status == "PASS":
        bitwise = (result.get("correctness") or {}).get("bitwise")
        if type(bitwise) is not bool:
            raise ValueError("Smoke quick-check PASS without a bitwise flag")
        return {"smoke_quick_pass": 1.0, "smoke_bitwise": float(bitwise)}
    if status == "INCORRECT" or (status == "ERROR" and candidate_error(result)):
        return dict(SMOKE_REJECTED)
    raise ValueError("Smoke quick check unavailable or inconsistent: %r" % status)


def switches_problem(python, judge, switches, workspace):
    """The judge's own candidate_environment decides; the judge exits before writing a verdict on a bad file."""
    probe = """import importlib.util, sys
from pathlib import Path
p = Path(sys.argv[1]); sys.path.insert(0, str(p.parent))
s = importlib.util.spec_from_file_location('judge', p)
m = importlib.util.module_from_spec(s); s.loader.exec_module(m)
m.candidate_environment(sys.argv[2])
"""
    done = subprocess.run([str(python), "-c", probe, str(judge), str(switches)], cwd=workspace,
                          stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    return done.stdout.strip()[-2000:] if done.returncode else None


def _live_agent_pids():
    out = subprocess.run(["pgrep", "-u", AGENT], stdout=subprocess.PIPE, text=True).stdout.split()
    live = []
    for s in out:
        try:
            st = Path("/proc/%s/stat" % s).read_text()
            if st[st.rindex(")") + 2:].split()[0] not in ("Z", "X", "x"):
                live.append(s)
        except (OSError, ValueError, IndexError):
            pass
    return live


def stop_agent_processes(timeout=60):
    """Leftover agent processes would hold the GPU lock or GPU memory (INVALID) or disturb timing windows.
    Returns the leftover non-zombie processes found."""
    live_set = set(_live_agent_pids())
    found = [
        ln for ln in subprocess.run(["pgrep", "-a", "-u", AGENT], stdout=subprocess.PIPE, text=True).stdout.splitlines()
        if ln.split(None, 1)[0] in live_set
    ]
    deadline = time.time() + timeout
    while _live_agent_pids():
        if time.time() > deadline:
            raise RuntimeError("Agent processes survive SIGKILL")
        subprocess.run(["pkill", "-KILL", "-u", AGENT])
        time.sleep(1)
    return found


def test_marker(reward, ready):
    """A trial prepared at a test world size (RESEARCHBOOST_TEST_WORLD_SIZE, test-only) is not a bench
    score; its reward carries the world size so that it cannot be mistaken for one."""
    if ready.get("test_world_size"):
        reward = dict(reward, test_world_size=float(ready["test_world_size"]))
    return reward


AGENT_NOTES_MAX_BYTES = 4 << 20


def save_agent_notes(logs, tree, workspace):
    """The agent's work log (/submission/WORK_LOG.md, if it wrote one) and the commit history of its tree since the
    reference commit, with any uncommitted changes, kept as trial artifacts before judging. Not used for scoring;
    never fails the verifier."""
    work_log = Path("/submission/WORK_LOG.md")
    try:
        if work_log.is_file() and not work_log.is_symlink():
            with work_log.open("rb") as stream:
                (logs / "WORK_LOG.md").write_bytes(stream.read(AGENT_NOTES_MAX_BYTES))
    except OSError as exc:
        (logs / "WORK_LOG.md.error").write_text("%s\n" % exc)
    try:
        base = json.loads((Path(workspace) / "bench/bench.json").read_text()).get("reference_commit")
        # As the agent (its repository, its configuration), never as root.
        git = ["runuser", "-u", AGENT, "--", "git", "-c", "core.fsmonitor=false", "-c", "core.pager=cat", "-C",
               str(tree)]
        span = ["%s..HEAD" % base] if base else ["--max-count=200"]
        out = []
        for args in (["log", "--stat", "--no-color"] + span, ["status", "--porcelain", "--untracked-files=all"]):
            done = subprocess.run(git + args, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=300)
            out.append(b"$ git %s\n" % " ".join(args).encode() + done.stdout[:AGENT_NOTES_MAX_BYTES])
        (logs / "git-log-stat.txt").write_bytes(b"\n".join(out))
    except Exception as exc:  # noqa: BLE001 - artifacts only
        (logs / "git-log-stat.txt").write_text("git log failed: %r\n" % exc)


def main():
    final_fallback.sanitize_root_path()
    logs = Path("/logs/verifier")
    logs.mkdir(parents=True, exist_ok=True)
    for name in ("reward.json", "reward.txt", "check.json", "stopped_check.json", "fallback.json", "stable.json"):
        (logs / name).unlink(missing_ok=True)
    workspace = Path("/opt/researchboost/ws")
    ready = json.loads((workspace / "task/ready.json").read_text())
    smoke = ready.get("mode") == "smoke"
    (logs / "ready.json").write_text(json.dumps(ready, indent=1) + "\n")
    convert = smoke_reward if smoke else reward
    convert2 = lambda d, rc: convert(d)
    switches = Path("/submission/switches.json")
    bench_cfg = json.loads((workspace / "bench/bench.json").read_text())
    reserved = set(bench_cfg.get("reserved_env") or []) | LLAVA_RESERVED
    problem = switches_problem(PYTHON, workspace / "bench/bench.py", switches, workspace)
    leftover = stop_agent_processes()
    save_agent_notes(logs, "/submission/llava", workspace)
    user = pwd.getpwnam(AGENT)
    env = dict(os.environ, ASSETS="/opt/researchboost/assets", HOME=user.pw_dir, USER=AGENT, LOGNAME=AGENT,
               PYTHONNOUSERSITE="1")
    if not smoke:
        allow_final()
    stopped_env_digest = final_fallback.env_digest(final_fallback.CANDIDATE_ENV)
    (logs / "harness.log").write_text(
        "verifier: stopped %d leftover agent process(es) %s; judge runs as %s (uid %d)\n"
        % (len(leftover), leftover[:5], AGENT, user.pw_uid)
    )

    def run_judge(tree, config, out_dir, quick=False, mode=None):
        cmd = ["runuser", "-u", AGENT, "--", "/opt/llava-env/bin/python", str(workspace / "bench/bench.py"),
               "check", "--tree", str(tree), "--config", str(config), "--out", str(out_dir)]
        eff_mode = mode or ("quick" if quick else "final")
        cmd += ["--quick"] if eff_mode == "quick" else (["--n1"] if eff_mode == "n1" else ["--final"])
        with (logs / "harness.log").open("a") as log:
            log.write("verifier: judging %s with %s (quick=%s)\n" % (tree, config, quick))
            log.flush()
            completed = subprocess.run(cmd, cwd=workspace, env=env, stdout=log, stderr=subprocess.STDOUT)
            log.write("verifier: judge exited %d\n" % completed.returncode)
        stop_agent_processes()
        chk = Path(out_dir) / "check.json"
        if not chk.is_file():
            raise RuntimeError("Harness produced no verdict; see harness.log")
        return json.loads(chk.read_text()), completed.returncode

    policy = final_fallback.resolve_policy("auto")
    chosen = None
    if policy == "stable" and not smoke and not problem:
        chosen = final_fallback.judge_stable(
            agent=AGENT, python="/opt/llava-env/bin/python", bench_py=workspace / "bench/bench.py", task="llava",
            logs=logs, switches_file=switches,
            judge=lambda t, c, o: run_judge(t, c, o, quick=False), convert=convert2,
        )
    if chosen:
        converted, result = chosen
        (logs / "check.json").write_text(json.dumps(result, indent=1) + "\n")
    elif problem:
        with (logs / "harness.log").open("a") as log:
            log.write("switches.json rejected before the check: %s\n" % problem)
        result = {"status": "INCORRECT", "switches_problem": problem}
        (logs / "check.json").write_text(json.dumps(result, indent=1) + "\n")
        converted = {"smoke_quick_pass": 0.0, "smoke_bitwise": 0.0} if smoke else dict(REJECTED)
    else:
        output = tempfile.mkdtemp(prefix="llava-final-", dir=str(logs))
        os.chown(output, user.pw_uid, user.pw_gid)
        result, returncode = run_judge("/submission/llava", switches, output, quick=smoke)
        (logs / "check.json").write_text((Path(output) / "check.json").read_text())
        converted = convert2(result, returncode)

    if not smoke and policy in ("auto", "fallback") and converted.get("accepted") == 0.0:
        converted = final_fallback.try_fallback(
            agent=AGENT,
            python="/opt/llava-env/bin/python",
            bench_py=workspace / "bench/bench.py",
            task="llava",
            logs=logs,
            stopped_digest=result.get("source_digest"),
            stopped_env=result.get("environment") if result.get("environment") is not None else result.get("candidate_environment"),
            stopped_env_digest=stopped_env_digest,
            original=converted,
            judge=lambda t, c, o: run_judge(t, c, o, quick=False),
            quick_judge=lambda t, c, o: run_judge(t, c, o, quick=True),
            n1_judge=lambda t, c, o: run_judge(t, c, o, mode="n1"),
            convert=convert2,
            stopped_check=result,
            switch_problem=problem,
            reserved_env=reserved,
            forbidden_prefixes=("LLAVA_BENCH_",),
            reference_commit=bench_cfg.get("reference_commit"),
            policy=policy,
        )
    (logs / "reward.json").write_text(json.dumps(test_marker(converted, ready), allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
