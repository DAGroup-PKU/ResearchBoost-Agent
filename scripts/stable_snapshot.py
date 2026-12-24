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
import filecmp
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
bench_p = Path(sys.argv[1]).resolve()
sys.path.insert(0, str(bench_p.parent))
s = importlib.util.spec_from_file_location('judge_bench', bench_p)
m = importlib.util.module_from_spec(s); s.loader.exec_module(m)
with tempfile.TemporaryDirectory(prefix='stable-digest-') as tmp:
    arg = m.trees_of(sys.argv[2]) if hasattr(m, 'trees_of') else sys.argv[2]
    print(m.tree_digest(m.materialize(arg, Path(tmp) / 'tree')))
"""


def record_env(rec: dict) -> dict:
    env = rec.get("environment")
    if env is None:
        env = rec.get("candidate_environment")
    return env if isinstance(env, dict) else {}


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
    """Copy a directory tree with symlinks preserved (skipping __pycache__ / *.pyc); identical files hard-link to prev."""
    src, dest = Path(src), Path(dest)
    n_copy = n_link = 0
    for d, dirs, files in os.walk(src):
        dirs[:] = [x for x in dirs if x not in SKIP_ENV]
        rel = Path(d).relative_to(src)
        (dest / rel).mkdir(parents=True, exist_ok=True)
        try:
            shutil.copystat(d, dest / rel, follow_symlinks=False)
        except FileNotFoundError:
            continue
        for name in files + [x for x in dirs if (Path(d) / x).is_symlink()]:
            if name.endswith(".pyc") or ".pyc." in name:
                continue
            s = Path(d) / name
            t = dest / rel / name
            try:
                st = s.lstat()
            except FileNotFoundError:
                continue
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
                        and filecmp.cmp(s, q, shallow=False)
                    ):
                        os.link(q, t)
                        n_link += 1
                        continue
                except OSError:
                    pass
            try:
                shutil.copy2(s, t, follow_symlinks=False)
                n_copy += 1
            except FileNotFoundError:
                continue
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
    tree_src = resolve_task_tree(SUBMISSION, a.task)
    sw_src = SUBMISSION / "switches.json"
    n = state["next"]
    state["next"] = n + 1
    snap = STABLE_DIR / ("s%03d" % n)
    tmp = STABLE_DIR / (".s%03d.tmp" % n)
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir()
    t0 = time.time()
    rec_env = record_env(rec)
    rec_speedup = ((rec.get("performance") or {}).get("speedup"))
    meta = {
        "record": path,
        "finished": finished,
        "source_digest": rec["source_digest"],
        "environment": rec_env,
        "speedup": float(rec_speedup) if isinstance(rec_speedup, (int, float)) else None,
        "snapshot_started": t0,
    }
    problems = []
    transient_error = False
    try:
        shutil.copytree(tree_src, tmp / "tree", symlinks=True, ignore=shutil.ignore_patterns(".git", "__pycache__", "*.pyc"))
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
            [py, "-I", "-B", "-c", DIGEST_PROBE, str(WORKSPACE / "bench/bench.py"), str(tmp / "tree")],
            capture_output=True,
            text=True,
            timeout=3600,
        )
        tree_digest = got.stdout.strip().splitlines()[-1] if got.returncode == 0 and got.stdout.strip() else None
        meta["tree_digest"] = tree_digest
        if tree_digest != rec["source_digest"]:
            problems.append("tree digest %s, the record checked %s" % ((tree_digest or got.stderr[-200:])[:16], rec["source_digest"][:16]))
        try:
            raw_sw = json.loads((tmp / "switches.json").read_text()).get("environment") or {} if (tmp / "switches.json").exists() else {}
            sw_env = {str(k): str(v) for k, v in raw_sw.items()} if isinstance(raw_sw, dict) else None
        except (OSError, ValueError, AttributeError):
            sw_env = None
        if sw_env != {str(k): str(v) for k, v in rec_env.items()}:
            problems.append("switches.json changed after the check")
        want = ((rec.get("performance") or {}).get("library_versions") or {}).get("candidate") or {}
        have = env_versions(tmp / "candidate-env")
        base_have = env_versions(Path(py).resolve().parents[1]) if Path(py).is_absolute() else {}
        eff_have = {**base_have, **have}
        for name, ver in want.items():
            k = name.lower().replace("-", "_")
            if eff_have and (k not in eff_have or eff_have[k] != ver):
                problems.append("candidate environment has %s %s, the check ran %s" % (name, eff_have.get(k, "absent"), ver))
        src_env_digest = env_digest(CAND_ENV) if CAND_ENV.exists() else "absent"
        meta["env_digest"] = env_digest(tmp / "candidate-env")
        if CAND_ENV.exists() and meta["env_digest"] != src_env_digest:
            transient_error = True
            problems.append("candidate environment changed during snapshot copy")
    except Exception as e:
        transient_error = True
        problems.append("snapshot failed: %r" % e)
    if not transient_error:
        for f, m, p, r in fresh:
            state["seen"].append("%s@%s" % (p, m))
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
        all_snaps = sorted(STABLE_DIR.glob("s[0-9][0-9][0-9]"))
        if len(all_snaps) > KEEP:
            # Always retain the highest-speedup snapshot plus the newest (KEEP - 1) snapshots
            best_snap = None
            best_sp = -1.0
            for sp_dir in all_snaps:
                try:
                    sp_val = json.loads((sp_dir / "meta.json").read_text()).get("speedup")
                    if isinstance(sp_val, (int, float)) and sp_val > best_sp:
                        best_sp, best_snap = float(sp_val), sp_dir
                except (OSError, ValueError):
                    pass
            keep_set = set(all_snaps[-(KEEP - 1):])
            if best_snap is not None:
                keep_set.add(best_snap)
            if len(keep_set) < KEEP:
                keep_set.update(all_snaps[-KEEP:])
            for old in all_snaps:
                if old not in keep_set:
                    shutil.rmtree(old, ignore_errors=True)
    state_tmp = state_f.with_suffix(".json.tmp")
    state_tmp.write_text(json.dumps(state))
    os.replace(state_tmp, state_f)


if __name__ == "__main__":
    main()
