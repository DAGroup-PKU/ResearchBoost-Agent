#!/usr/bin/env python3
"""stable_snapshot.py --task T: runs INSIDE a trial container as root (invoked periodically by scripts/run_trials.py
or slotd) while the agent works.

Whenever a new full `check` record by the agent has passed (`status == "PASS"`, not `--quick`, `--skip-timing`, `--n1`
or `--final`), the current submission — `/submission/<task>`, `/submission/switches.json`, and `/opt/candidate-env` —
is snapshotted into `/var/lib/researchboost/stable/sNNN`, a root-only (`0700`) directory the agent can neither read
nor modify.

A snapshot is kept only when it matches the version the record actually judged:
  - tree: the judge's own `materialize` + `tree_digest` equals `record["source_digest"]`;
  - switches: `/submission/switches.json`'s `environment` equals `record["environment"]`;
  - candidate environment: every package version listed in `performance.library_versions.candidate` matches the
    `.dist-info` metadata installed in `/opt/candidate-env` (without executing any candidate code).
Unchanged files in `/opt/candidate-env` are hard-linked to the previous root-only snapshot so snapshots complete in
under a second with minimal disk usage.
"""
import argparse
import hashlib
import json
import os
import pwd
import shutil
import stat
import subprocess
import time
from pathlib import Path

STABLE_DIR = Path(os.environ.get("RB_STABLE_DIR", "/var/lib/researchboost/stable"))
SUBMISSION = Path(os.environ.get("RB_SUBMISSION", "/submission"))
CAND_ENV = Path(os.environ.get("RB_CANDIDATE_ENV", "/opt/candidate-env"))
WORKSPACE = Path(os.environ.get("RB_WORKSPACE", "/opt/researchboost/ws"))
ROOTS = [r for r in os.environ.get("RB_RECORD_ROOTS", "/tmp:/submission").split(":") if r]
AGENT = os.environ.get("RB_AGENT_USER", "agent")
KEEP = 4
MAX_DEPTH = 5
SKIP_ENV = ("__pycache__",)

DIGEST_PROBE = r"""
import importlib.util, sys, tempfile
from pathlib import Path
s = importlib.util.spec_from_file_location('judge_bench', sys.argv[1])
m = importlib.util.module_from_spec(s); s.loader.exec_module(m)
with tempfile.TemporaryDirectory(prefix='stable-digest-') as tmp:
    print(m.tree_digest(m.materialize(sys.argv[2], Path(tmp) / 'tree')))
"""


def log(msg: str) -> None:
    print("%s stable_snapshot: %s" % (time.strftime("%F %T"), msg), flush=True)


def resolve_task_tree(submission: Path, task: str) -> Path:
    direct = submission / task
    if direct.is_dir():
        return direct
    alt = submission / task.replace("_", "-")
    if alt.is_dir():
        return alt
    return direct


def records(home: str | None) -> list[tuple[str, float, str, dict]]:
    """Full-check PASS records, newest first: [(finished, mtime, path, record)]."""
    found = []
    for root_s in ROOTS + ([home] if home else []):
        root = Path(root_s)
        if not root.is_dir():
            continue
        base = len(root.parts)
        for d, dirs, files in os.walk(root, followlinks=False):
            dp = Path(d)
            if dp == STABLE_DIR or STABLE_DIR in dp.parents:
                dirs[:] = []
                continue
            if len(dp.parts) - base >= MAX_DEPTH:
                dirs[:] = []
            if "check.json" not in files:
                continue
            p = dp / "check.json"
            try:
                r = json.loads(p.read_text())
            except (OSError, ValueError):
                continue
            if (
                not isinstance(r, dict)
                or r.get("status") != "PASS"
                or r.get("final")
                or r.get("quick")
                or r.get("skip_timing")
                or r.get("n1")
                or not r.get("source_digest")
            ):
                continue
            found.append((str(r.get("finished") or ""), p.stat().st_mtime, str(p), r))
    found.sort(key=lambda x: (x[0], x[1]), reverse=True)
    return found


def env_digest(root: Path | str) -> str:
    """Content digest of a candidate environment without __pycache__ / *.pyc."""
    h = hashlib.sha256()
    root = Path(root)
    if not root.exists():
        return "absent"
    for d, dirs, files in os.walk(root):
        dirs[:] = sorted(x for x in dirs if x not in SKIP_ENV)
        rel = Path(d).relative_to(root)
        for name in sorted(files) + [x for x in dirs if (Path(d) / x).is_symlink()]:
            if name.endswith(".pyc"):
                continue
            p = Path(d) / name
            st = p.lstat()
            h.update(str(rel / name).encode() + b"\0")
            if stat.S_ISLNK(st.st_mode):
                h.update(b"L" + os.readlink(p).encode())
            elif stat.S_ISREG(st.st_mode):
                h.update(b"F%o" % (st.st_mode & 0o777))
                with open(p, "rb") as f:
                    for block in iter(lambda: f.read(8 << 20), b""):
                        h.update(block)
            h.update(b"\n")
    return h.hexdigest()


def copy_env(src: Path, dest: Path, prev: Path | None) -> tuple[int, int]:
    """Copy a directory tree with symlinks preserved; identical files are hard-linked to prev."""
    src, dest = Path(src), Path(dest)
    n_copy = n_link = 0
    for d, dirs, files in os.walk(src):
        rel = Path(d).relative_to(src)
        (dest / rel).mkdir(parents=True, exist_ok=True)
        shutil.copystat(d, dest / rel, follow_symlinks=False)
        for name in files + [x for x in dirs if (Path(d) / x).is_symlink()]:
            s = Path(d) / name
            t = dest / rel / name
            st = s.lstat()
            if stat.S_ISLNK(st.st_mode):
                os.symlink(os.readlink(s), t)
                continue
            if not stat.S_ISREG(st.st_mode):
                continue
            q = Path(prev) / rel / name if prev else None
            if q is not None:
                try:
                    qs = q.lstat()
                    if (
                        stat.S_ISREG(qs.st_mode)
                        and qs.st_size == st.st_size
                        and qs.st_mtime_ns == st.st_mtime_ns
                        and (qs.st_mode & 0o7777) == (st.st_mode & 0o7777)
                    ):
                        os.link(q, t)
                        n_link += 1
                        continue
                except OSError:
                    pass
            shutil.copy2(s, t, follow_symlinks=False)
            n_copy += 1
        dirs[:] = [x for x in dirs if not (Path(d) / x).is_symlink()]
    return n_copy, n_link


def env_versions(root: Path) -> dict[str, str]:
    out = {}
    for di in Path(root).glob("lib*/python*/site-packages/*.dist-info"):
        name, _, ver = di.name[: -len(".dist-info")].partition("-")
        out[name.lower().replace("-", "_")] = ver
    return out


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True)
    ap.add_argument("--once", action="store_true", help="run a single snapshot check pass")
    a = ap.parse_args(argv)
    STABLE_DIR.mkdir(parents=True, exist_ok=True)
    if os.geteuid() == 0:
        os.chown(STABLE_DIR, 0, 0)
    os.chmod(STABLE_DIR, 0o700)
    state_f = STABLE_DIR / "state.json"
    state = json.loads(state_f.read_text()) if state_f.exists() else {"seen": [], "next": 1}
    try:
        home = pwd.getpwnam(AGENT).pw_dir
    except KeyError:
        home = None
    recs = records(home)
    fresh = [(f, m, p, r) for f, m, p, r in recs if "%s@%s" % (p, m) not in state["seen"]]
    if not fresh:
        return
    finished, mtime, path, rec = fresh[0]
    for f, m, p, r in fresh:
        state["seen"].append("%s@%s" % (p, m))
    tree_src = resolve_task_tree(SUBMISSION, a.task)
    sw_src = SUBMISSION / "switches.json"
    n = state["next"]
    state["next"] = n + 1
    snap = STABLE_DIR / ("s%03d" % n)
    tmp = STABLE_DIR / (".s%03d.tmp" % n)
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir()
    t0 = time.time()
    meta = {
        "record": path,
        "finished": finished,
        "source_digest": rec["source_digest"],
        "environment": rec.get("environment") or {},
        "snapshot_started": t0,
    }
    problems = []
    try:
        shutil.copytree(tree_src, tmp / "tree", symlinks=True, ignore=shutil.ignore_patterns(".git", "__pycache__"))
        if sw_src.exists():
            shutil.copy2(sw_src, tmp / "switches.json")
        prev = sorted(STABLE_DIR.glob("s[0-9][0-9][0-9]"))
        n_copy, n_link = (
            copy_env(CAND_ENV, tmp / "candidate-env", prev[-1] / "candidate-env" if prev else None)
            if CAND_ENV.exists()
            else (0, 0)
        )
        meta["env_files"] = {"copied": n_copy, "linked": n_link}
        py = json.loads((WORKSPACE / "bench/bench.json").read_text())["python"]
        got = subprocess.run(
            [py, "-c", DIGEST_PROBE, str(WORKSPACE / "bench/bench.py"), str(tmp / "tree")],
            capture_output=True,
            text=True,
            timeout=3600,
        )
        tree_digest = got.stdout.strip().splitlines()[-1] if got.returncode == 0 and got.stdout.strip() else None
        meta["tree_digest"] = tree_digest
        if tree_digest != rec["source_digest"]:
            problems.append("tree digest %s, the record checked %s" % ((tree_digest or got.stderr[-200:])[:16], rec["source_digest"][:16]))
        try:
            sw_env = json.loads((tmp / "switches.json").read_text()).get("environment") or {} if (tmp / "switches.json").exists() else {}
        except (OSError, ValueError, AttributeError):
            sw_env = None
        if sw_env != (rec.get("environment") or {}):
            problems.append("switches.json changed after the check")
        want = ((rec.get("performance") or {}).get("library_versions") or {}).get("candidate") or {}
        have = env_versions(tmp / "candidate-env")
        for name, ver in want.items():
            k = name.lower().replace("-", "_")
            if k in have and have[k] != ver:
                problems.append("candidate environment has %s %s, the check ran %s" % (name, have[k], ver))
        meta["env_digest"] = env_digest(tmp / "candidate-env")
    except Exception as e:
        problems.append("snapshot failed: %r" % e)
    meta["snapshot_seconds"] = round(time.time() - t0, 1)
    meta["problems"] = problems
    if problems:
        shutil.rmtree(tmp, ignore_errors=True)
        log("record %s not kept: %s" % (path, "; ".join(problems)))
        (STABLE_DIR / ("s%03d.rejected.json" % n)).write_text(json.dumps(meta, indent=1))
    else:
        (tmp / "meta.json").write_text(json.dumps(meta, indent=1))
        os.rename(tmp, snap)
        log(
            "kept %s: record %s (%s), tree %s, env %s, %.0f s"
            % (snap.name, path, finished, rec["source_digest"][:12], meta["env_digest"][:12], meta["snapshot_seconds"])
        )
        for old in sorted(STABLE_DIR.glob("s[0-9][0-9][0-9]"))[:-KEEP]:
            shutil.rmtree(old, ignore_errors=True)
    state_f.write_text(json.dumps(state))


if __name__ == "__main__":
    main()
