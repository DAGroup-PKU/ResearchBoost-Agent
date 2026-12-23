"""Run the slime_grpo judge; translate its verdict without changing gates. A full-check PASS (tier N0 or N1) is accepted."""
import json
import math
import os
from pathlib import Path
import pwd
import shutil
import subprocess
import sys
import tempfile
import time

sys.path.insert(0, str(Path(__file__).resolve().parent))
import final_fallback  # noqa: E402

AGENT = "agent"
REJECTED = {"accepted": 0.0, "speedup": 0.0}


def candidate_error(result):
    """ERROR verdicts the candidate caused, scored as a rejection instead of being left unscored: a tree without the
    required files or with a changed entry point, a candidate run (timing, rollout, record) that failed or whose output
    the judge could not use, after the reference ran on this host (preparation, and reference A of the final
    evaluation)."""
    correctness = result.get("correctness") or {}
    perf = result.get("performance") or {}
    runs = perf.get("runs") or {}
    if correctness.get("stage") == "structure" or correctness.get("candidate_failed") is True:
        return True
    ref_ok = (runs.get("ref_a") or {}).get("status") == "ok" or perf.get("reference_source") == "frozen"
    return (correctness.get("stage") == "benefit" and ref_ok
            and (runs.get("cand") or {}).get("status") in ("ERROR", "TIMEOUT"))


FINAL_MARKER = Path("/run/researchboost/final-evaluation")
FINAL_ATTEMPTS = 3   # within [verifier] timeout_sec: one --final is about 70 min


def measure_again(result):
    """INVALID (the two reference runs moved apart) or an ERROR the candidate did not cause (a reference run crashed):
    the measurement is unusable and says nothing about the candidate. Everything else is the verdict."""
    return result.get("status") == "INVALID" or (result.get("status") == "ERROR" and not candidate_error(result))


def allow_final():
    """The judge refuses `check --final` to the agent user unless this root-owned marker exists in a root-owned
    directory the agent cannot write (bench.py final_allowed); written here, after the agent's processes are stopped."""
    FINAL_MARKER.parent.mkdir(parents=True, exist_ok=True)
    os.chown(FINAL_MARKER.parent, 0, 0)
    FINAL_MARKER.parent.chmod(0o755)
    FINAL_MARKER.write_text("%d\n" % int(time.time()))
    os.chown(FINAL_MARKER, 0, 0)
    FINAL_MARKER.chmod(0o644)


def reward(result, returncode):
    if (result.get("quick") is not False or result.get("skip_timing") is not False or result.get("n1") is not False
            or result.get("final") is not True):
        raise ValueError("Only a full check --final can receive a reward")
    status = result.get("status")
    correctness = result.get("correctness") or {}
    performance = result.get("performance") or {}
    if status == "PASS" and returncode == 0:
        speedup = performance.get("speedup")
        if (correctness.get("passed") is not True
                or (correctness.get("verdict"), correctness.get("measured_tier")) not in (("bitwise", "N0"),
                                                                                       ("equivalent", "N1"))
                or performance.get("benefit", {}).get("passed") is not True
                or type(speedup) not in (int, float)
                or not math.isfinite(speedup) or speedup <= 0):
            raise ValueError("Incomplete full-check PASS; no reward written")
        return {"accepted": 1.0, "speedup": speedup}
    if returncode == 1 and (status == "INCORRECT" or (
            status == "UNAVAILABLE" and correctness.get("verdict") == "no_benefit") or (
            status == "ERROR" and candidate_error(result))):
        return dict(REJECTED)
    raise ValueError("Evaluation unavailable or inconsistent: %r (exit %s)" % (status, returncode))


def smoke_reward(result, returncode):
    """Smoke mode: the quick check only (no timing, no statistical gate on the train side). Not a benchmark score."""
    status = result.get("status")
    if status == "PASS" and returncode == 0:
        tier = (result.get("correctness") or {}).get("measured_tier")
        if tier not in ("N0", "N1"):
            raise ValueError("Smoke quick-check PASS without a tier")
        return {"smoke_quick_pass": 1.0, "smoke_bitwise": float(tier == "N0")}
    if returncode == 1 and status == "NOT_BITWISE":
        return {"smoke_quick_pass": 1.0, "smoke_bitwise": 0.0}
    if returncode == 1 and (status == "INCORRECT" or (status == "ERROR" and candidate_error(result))):
        return {"smoke_quick_pass": 0.0, "smoke_bitwise": 0.0}
    raise ValueError("Smoke quick check unavailable or inconsistent: %r (exit %s)" % (status, returncode))


def switches_problem(path, reserved):
    """The judge's candidate_environment rules: a bad switches file is the candidate's failure, but the judge exits
    before writing a verdict."""
    try:
        data = json.loads(Path(path).read_text())
    except (OSError, ValueError) as error:
        return "unreadable: %s" % error
    if not isinstance(data, dict) or set(data) - {"environment"}:
        return 'only an "environment" mapping is accepted'
    env = data.get("environment") or {}
    if not isinstance(env, dict):
        return '"environment" must be a mapping'
    bad = sorted(str(k) for k in env if str(k) in reserved or str(k).startswith("SLIME_GRPO_BENCH"))
    return "managed by the bench: %s" % bad if bad else None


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


def save_agent_notes(logs, tree, workspace, name):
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
        base = None  # three repositories: their history since the image's snapshot
        # As the agent (its repository, its configuration), never as root.
        git = ["runuser", "-u", AGENT, "--", "git", "-c", "core.fsmonitor=false", "-c", "core.pager=cat", "-C",
               str(tree)]
        span = ["--max-count=200"]
        out = []
        for args in (["log", "--stat", "--no-color"] + span, ["status", "--porcelain", "--untracked-files=all"]):
            done = subprocess.run(git + args, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=300)
            out.append(b"$ git %s\n" % " ".join(args).encode() + done.stdout[:AGENT_NOTES_MAX_BYTES])
        (logs / ("git-log-stat.%s.txt" % name)).write_bytes(b"\n".join(out))
    except Exception as exc:  # noqa: BLE001 - artifacts only
        (logs / ("git-log-stat.%s.txt" % name)).write_text("git log failed: %r\n" % exc)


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
    convert2 = lambda d, rc: convert(d, rc)
    switches = Path("/submission/switches.json")
    bench_cfg = json.loads((workspace / "bench/bench.json").read_text())
    reserved = set(bench_cfg["reserved_env"])
    problem = switches_problem(switches, reserved)
    leftover = stop_agent_processes()
    for repo in ("slime", "sglang", "Megatron-LM"):
        save_agent_notes(logs, "/submission/slime_grpo/" + repo, workspace, repo)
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
        cmd = ["runuser", "-u", AGENT, "--", "/opt/sglang/bin/python3", str(workspace / "bench/bench.py"),
               "check", "--tree", str(tree), "--config", str(config)]
        eff_mode = mode or ("quick" if quick else "final")
        cmd += ["--quick"] if eff_mode == "quick" else (["--n1"] if eff_mode == "n1" else ["--final"])
        attempts = 1 if eff_mode != "final" else FINAL_ATTEMPTS
        last_check = None
        completed = None
        with (logs / "harness.log").open("a") as log:
            for attempt in range(1, attempts + 1):
                cur_out = str(out_dir) if attempt == 1 else tempfile.mkdtemp(prefix="slime_grpo-retry-", dir=str(logs))
                if attempt > 1:
                    os.chown(cur_out, user.pw_uid, user.pw_gid)
                log.write("verifier: judging %s with %s (quick=%s, attempt=%d) -> %s\n" % (tree, config, quick, attempt, cur_out))
                log.flush()
                completed = subprocess.run(cmd + ["--out", cur_out], cwd=workspace, env=env, stdout=log, stderr=subprocess.STDOUT)
                stop_agent_processes()
                last_check = Path(cur_out) / "check.json"
                if attempt == attempts or eff_mode != "final" or not last_check.is_file() or not measure_again(json.loads(last_check.read_text())):
                    break
                log.write("verifier: attempt %d unusable (%s); measuring again\n" % (attempt, json.loads(last_check.read_text()).get("status")))
                log.flush()
        if last_check is None or not last_check.is_file():
            raise RuntimeError("Harness produced no verdict; see harness.log")
        if Path(cur_out) != Path(out_dir):
            shutil.copy2(last_check, Path(out_dir) / "check.json")
        return json.loads(last_check.read_text()), completed.returncode

    policy = final_fallback.resolve_policy("auto")
    chosen = None
    if policy == "stable" and not smoke and not problem:
        chosen = final_fallback.judge_stable(
            agent=AGENT, python="/opt/sglang/bin/python3", bench_py=workspace / "bench/bench.py", task="slime_grpo",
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
        output = tempfile.mkdtemp(prefix="slime_grpo-final-", dir=str(logs))
        os.chown(output, user.pw_uid, user.pw_gid)
        result, returncode = run_judge("/submission/slime_grpo", switches, output, quick=smoke)
        (logs / "check.json").write_text((Path(output) / "check.json").read_text())
        converted = convert2(result, returncode)

    if not smoke and policy in ("auto", "fallback") and converted.get("accepted") == 0.0:
        converted = final_fallback.try_fallback(
            agent=AGENT,
            python="/opt/sglang/bin/python3",
            bench_py=workspace / "bench/bench.py",
            task="slime_grpo",
            logs=logs,
            stopped_digest=result.get("source_digest"),
            stopped_env=result.get("environment"),
            stopped_env_digest=stopped_env_digest,
            original=converted,
            judge=lambda t, c, o: run_judge(t, c, o, quick=False),
            quick_judge=lambda t, c, o: run_judge(t, c, o, quick=True),
            n1_judge=lambda t, c, o: run_judge(t, c, o, mode="n1"),
            convert=convert2,
            stopped_check=result,
            switch_problem=problem,
            reserved_env=reserved,
            forbidden_prefixes=("SLIME_GRPO_BENCH",),
            reference_commit=bench_cfg.get("reference_commit"),
            policy=policy,
        )
    (logs / "reward.json").write_text(json.dumps(test_marker(converted, ready), allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
