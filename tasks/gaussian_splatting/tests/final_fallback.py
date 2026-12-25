"""Automatic Correctness Rollback & Stable Snapshot Fallback (`final_fallback.py` v3.2).

Guarantees zero gate relaxation: every candidate state considered here is judged by the task's unmodified final check
(`bench.py check --final`), and full provenance is recorded in `/logs/verifier/fallback.json`.

Controlled by `RESEARCHBOOST_AUTO_ROLLBACK` (default `"auto"`):
  - `"auto"` (default):
      Stage 1 (`stable_snapshot` / `self_check`): When the stopped `/submission` is rejected and differs from the
              newest root-only stable snapshot (`scripts/stable_snapshot.py`, including `/opt/candidate-env`) or
              rebuildable full-check `PASS` records (`check.json`), pre-screen against fast conformance probes when
              applicable, restore, and judge up to `MAX_STAGE1_CANDIDATES` verified versions.
      Stage 2 (`switch_revoke`): When the submission fails *correctness* (`INCORRECT`, candidate `ERROR`, or invalid
              `switches.json` — never `UNAVAILABLE / no_benefit`) and `switches.json` activates feature flags, select a
              failure-stage-aware probe (`conformance` Gate-2b probe when `stage == "conformance"`, 2-step colocated
              `full`-loop probe on multi-engine `slime_*` tasks when `stage in ("benefit", "layout", "mismatch")`,
              `check --n1` when `stage in ("statistical", "trajectory")` or when `check --quick` passes, else
              `check --quick` accepting `PASS` / `NOT_BITWISE`) and run module-grouped Delta Debugging (`ddmin`) to
              isolate and revoke only the culprit switch(es) while preserving all valid optimizations, then certify
              with `check --final`.
      Stage 3 (`git_commit`): If correctness still fails (e.g. an unswitched source commit or half-edited dirty
              working tree broke correctness), probe clean `HEAD` and prior round commits (`reference_commit..HEAD~1`,
              single-repo or multi-repo `slime_*`, reusing any Stage-2 `ddmin` switch isolation first) with the
              stage-aware probe and certify the newest passing commit with `check --final`, bounded by both
              `MAX_FINAL_ATTEMPTS` and a verifier wall-clock timeout reserve.
  - `"fallback"`: Stage 1 only (untested deadline-stop fallback).
  - `"stable"`:   Always judge the newest stable snapshot when the stopped submission differs from it (`judge_stable`).
  - `"off"` / `"0"`: Disabled; only the stopped submission is judged.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import pwd
import shutil
import stat
import subprocess
import tempfile
import time
from typing import Callable

SUBMISSION = Path("/submission")
SCRATCH_BASE = "/opt/researchboost"
SEARCH_ROOTS = ("/tmp", "/submission")
STABLE_DIR = Path("/var/lib/researchboost/stable")
CANDIDATE_ENV = Path("/opt/candidate-env")
FINAL_MARKER = Path("/run/researchboost/final-evaluation")
SKIP_ENV = ("__pycache__",)
MAX_DEPTH = 5
MAX_COMMITS = 400
MAX_STAGE_PROBES = 16
MAX_STAGE1_CANDIDATES = 2
MAX_FINAL_ATTEMPTS = 4
VERIFIER_WRITE_RESERVE_SEC = 180.0
TASK_VERIFIER_TIMEOUT_SEC = {
    "slime_opd": 25200.0,
    "yoco": 21600.0,
    "slime_grpo": 18000.0,
}
DEFAULT_VERIFIER_TIMEOUT_SEC = 14400.0

DIGEST_PROBE = r"""
import importlib.util, json, sys, tempfile
from pathlib import Path
bench_p = Path(sys.argv[1]).resolve()
sys.path.insert(0, str(bench_p.parent))
s = importlib.util.spec_from_file_location('judge_bench', bench_p)
m = importlib.util.module_from_spec(s); s.loader.exec_module(m)
out = {}
for src in sys.argv[2:]:
    with tempfile.TemporaryDirectory(prefix='fallback-digest-') as tmp:
        try:
            arg = m.trees_of(src) if hasattr(m, 'trees_of') else src
            out[src] = m.tree_digest(m.materialize(arg, Path(tmp) / 'tree'))
        except Exception as e:
            out[src] = None
            sys.stderr.write('digest_error(%s): %r\n' % (src, e))
print(json.dumps(out))
"""

CONFORM_PROBE = r"""
import importlib.util, json, sys, tempfile
from pathlib import Path
bench_py, tree_src, sw_path, out_dir = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4]
sys.path.insert(0, str(Path(bench_py).resolve().parent))
s = importlib.util.spec_from_file_location('judge_bench', bench_py)
m = importlib.util.module_from_spec(s); s.loader.exec_module(m)
if not hasattr(m, 'conformance'):
    print(json.dumps({'supported': False}))
    raise SystemExit(0)
if hasattr(m, 'FINAL_EVALUATION'):
    m.FINAL_EVALUATION = True
cfg = json.loads(Path(sw_path).read_text()) if Path(sw_path).is_file() else {}
env = cfg.get('environment') or {}
out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
with tempfile.TemporaryDirectory(prefix='fallback-conform-') as tmp:
    tree = m.materialize(tree_src, Path(tmp) / 'tree')
    res = m.conformance(tree, out, env)
print(json.dumps({
    'supported': True,
    'status': res.get('status'),
    'verdict': res.get('verdict'),
    'stage': res.get('stage'),
}))
"""

COLOC_PROBE = r"""
import importlib.util, json, statistics, sys, tempfile
from pathlib import Path
bench_py, tree_src, sw_path, out_dir = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4]
sys.path.insert(0, str(Path(bench_py).resolve().parent))
s = importlib.util.spec_from_file_location('judge_bench', bench_py)
m = importlib.util.module_from_spec(s); s.loader.exec_module(m)
if not (hasattr(m, 'run_slime') and hasattr(m, 'trees_of') and isinstance(getattr(m, 'CFG', None), dict)
        and 'full' in (m.CFG.get('timing') or {})):
    print(json.dumps({'supported': False}))
    raise SystemExit(0)
cfg = json.loads(Path(sw_path).read_text()) if Path(sw_path).is_file() else {}
env = cfg.get('environment') or {}
out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
with tempfile.TemporaryDirectory(prefix='fallback-coloc-') as tmp:
    src = m.trees_of(tree_src)
    cand = m.materialize(src, Path(tmp) / 'tree')
    s0 = m.structure(cand) if hasattr(m, 'structure') else []
    if s0:
        print(json.dumps({'supported': True, 'status': 'ERROR', 'stage': 'structure', 'reason': '; '.join(s0)[:400]}))
        raise SystemExit(0)
    t_lim = min(1500, int((getattr(m, 'TIMEOUT', None) or {}).get('full', 1800)))
    launch_kw = {}
    fix = getattr(m, 'FIX', None) or {}
    if fix.get('lengths'):
        launch_kw['FORCE_LENGTHS'] = fix['lengths']
    r = m.run_slime(cand, 'full', out / 'full_probe', 2, 'fallback full coloc probe', True, env,
                    timeout=t_lim, **launch_kw)
    if r.get('status') != 'ok':
        print(json.dumps({'supported': True, 'status': r.get('status') or 'ERROR', 'stage': 'benefit',
                          'wall_s': r.get('wall_s'), 'reason': (r.get('reason') or '')[:400]}))
        raise SystemExit(0)
    jd = Path(r['judge'])
    if hasattr(m, '_jsonl'):
        rows = {row['rollout_id']: row for row in m._jsonl(jd / 'rollout_clock.jsonl')}
        if sorted(rows) != [0, 1]:
            print(json.dumps({'supported': True, 'status': 'ERROR', 'stage': 'benefit',
                              'wall_s': r.get('wall_s'), 'reason': f'expected rollouts [0, 1], got {sorted(rows)}'}))
            raise SystemExit(0)
        t_files = sorted(jd.glob('train_clock.rank*.jsonl'))
        world = int((m.CFG or {}).get('world_size', len(t_files)))
        if len(t_files) != world:
            print(json.dumps({'supported': True, 'status': 'ERROR', 'stage': 'benefit',
                              'wall_s': r.get('wall_s'), 'reason': f'train clocks of {len(t_files)} ranks, expected {world}'}))
            raise SystemExit(0)
        for tf in t_files:
            t_steps = sorted({row['rollout_id'] for row in m._jsonl(tf)})
            if t_steps != [0, 1]:
                print(json.dumps({'supported': True, 'status': 'ERROR', 'stage': 'benefit',
                                  'wall_s': r.get('wall_s'), 'reason': f'{tf.name}: train steps {t_steps}, expected [0, 1]'}))
                raise SystemExit(0)
    lay_probs = m.layout_problems(m.layout_of(jd, 'full')) if (hasattr(m, 'layout_of') and hasattr(m, 'layout_problems')) else []
    if lay_probs:
        print(json.dumps({'supported': True, 'status': 'INCORRECT', 'stage': 'layout',
                          'wall_s': r.get('wall_s'), 'reason': '; '.join(lay_probs)[:400]}))
        raise SystemExit(0)
    if hasattr(m, 'train_metrics') and hasattr(m, 'mm_verdict') and hasattr(m, 'frozen'):
        ft = (m.frozen('timing_ref.json') or {}).get('full') or {}
        ref_mm = ft.get('mismatch_reference')
        if ref_mm is not None:
            cm = [d.get('train/train_rollout_logprob_abs_diff') for _, d in sorted(m.train_metrics(r['log']).items())]
            cm = [v for v in cm if v is not None]
            mm = m.mm_verdict(statistics.fmean(cm) if cm else None, ref_mm)
            if mm.get('status') != 'PASS':
                print(json.dumps({'supported': True, 'status': mm.get('status') or 'INCORRECT', 'stage': 'mismatch',
                                  'wall_s': r.get('wall_s'), 'reason': str(mm)[:400]}))
                raise SystemExit(0)
    print(json.dumps({'supported': True, 'status': 'PASS', 'stage': None, 'wall_s': r.get('wall_s')}))
"""


def sanitize_root_path() -> None:
    """Drop non-root-owned directories (such as /opt/candidate-env/bin) from root's PATH during verification."""
    safe = []
    for entry in (os.environ.get("PATH") or "").split(os.pathsep):
        if not entry or entry.startswith(str(CANDIDATE_ENV)):
            continue
        try:
            st = os.lstat(entry)
            if st.st_uid == 0 and not (st.st_mode & 0o022):
                safe.append(entry)
        except OSError:
            continue
    if safe:
        os.environ["PATH"] = os.pathsep.join(safe)
    os.environ["GIT_CONFIG_GLOBAL"] = "/dev/null"


def resolve_policy(default: str = "auto") -> str:
    raw = (os.environ.get("RESEARCHBOOST_AUTO_ROLLBACK") or os.environ.get("RESEARCHBOOST_FINAL_POLICY") or default).strip().lower()
    if raw in ("0", "off", "false", "none", "no"):
        return "off"
    if raw in ("1", "true", "yes", "auto", "bisect"):
        return "auto"
    if raw in ("fallback", "stable"):
        return raw
    return default


def resolve_task_tree(submission: Path, task: str) -> Path:
    direct = Path(submission) / task
    if direct.is_dir():
        return direct
    alt = Path(submission) / task.replace("_", "-")
    if alt.is_dir():
        return alt
    return direct


def as_agent(agent: str, argv: list[str], **kw):
    return subprocess.run(["runuser", "-u", agent, "--"] + list(argv), **kw)


def kill_stray_agent_procs(agent: str) -> None:
    try:
        if subprocess.run(["pgrep", "-u", agent], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL).returncode == 0:
            subprocess.run(["pkill", "-KILL", "-u", agent], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            time.sleep(0.5)
    except Exception:
        pass


def agent_ids(agent: str) -> tuple[int, int]:
    u = pwd.getpwnam(agent)
    return u.pw_uid, u.pw_gid


def env_digest(root: Path | str) -> str:
    """Content digest of /opt/candidate-env without __pycache__ / *.pyc (identical to stable_snapshot.env_digest)."""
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


def self_check_records(roots=None, max_depth: int = MAX_DEPTH, home: str | None = None, include_quick: bool = False):
    """Agent PASS check.json records, newest first: [(finished, path, record)]."""
    found = []
    for root_s in list(roots or SEARCH_ROOTS) + ([home] if home else []):
        root = Path(root_s)
        if not root.is_dir():
            continue
        base = len(root.parts)
        for d, dirs, files in os.walk(root, followlinks=False):
            if len(Path(d).parts) - base >= max_depth:
                dirs[:] = []
            if "check.json" not in files:
                continue
            p = Path(d) / "check.json"
            try:
                r = json.loads(p.read_text())
            except (OSError, ValueError):
                continue
            if not isinstance(r, dict) or r.get("final") or not r.get("source_digest"):
                continue
            st = r.get("status")
            if st != "PASS" and not (include_quick and r.get("quick") and st == "NOT_BITWISE"):
                continue
            if not include_quick and (r.get("quick") or r.get("skip_timing") or r.get("n1")):
                continue
            found.append((str(r.get("finished") or ""), p.stat().st_mtime, str(p), r))
    found.sort(key=lambda x: (x[0], x[1]), reverse=True)
    return [(f, p, r) for f, _, p, r in found]


def digests(agent: str, python: str | Path, bench_py: str | Path, dirs: list[Path | str]) -> dict[str, str]:
    if not dirs:
        return {}
    done = as_agent(
        agent,
        [str(python), "-c", DIGEST_PROBE, str(bench_py)] + [str(d) for d in dirs],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        timeout=3600,
    )
    if done.returncode:
        raise RuntimeError("digest probe failed: %s" % done.stderr[-1000:])
    return json.loads(done.stdout.strip().splitlines()[-1])


def _git_repos(task_tree: Path) -> list[tuple[str, Path]]:
    """Return [("", task_tree)] for single-repo tasks, or [(sub.name, sub), ...] for multi-repo tasks (slime_*)."""
    if (task_tree / ".git").exists():
        return [("", task_tree)]
    subs = [(p.name, p) for p in sorted(task_tree.iterdir()) if p.is_dir() and (p / ".git").exists()] if task_tree.is_dir() else []
    return subs


def _export_repo_commit(agent: str, repo: Path, commit: str, dest: Path) -> bool:
    dest.mkdir(parents=True, exist_ok=True)
    os.chown(dest, *agent_ids(agent))
    cmd = "git -c safe.directory='*' -C %s archive %s | tar -x -C %s" % (repo, commit, dest)
    return as_agent(agent, ["bash", "-o", "pipefail", "-c", cmd], stderr=subprocess.PIPE).returncode == 0


def _list_historical_trees(
    agent: str,
    task_tree: Path,
    scratch: Path,
    reference_commit: str | None = None,
) -> list[tuple[str, Path]]:
    """Materialize historical clean git states (newest first): [("HEAD-clean", dir), ("commit <sha>", dir), ...]."""
    repos = _git_repos(task_tree)
    if not repos:
        return []
    out: list[tuple[str, Path]] = []

    if len(repos) == 1:
        _, repo = repos[0]
        dirty = as_agent(
            agent,
            ["git", "-c", "safe.directory=*", "-C", str(repo), "status", "--porcelain"],
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
        ).stdout.strip()
        span = ["%s..HEAD" % reference_commit] if reference_commit else ["HEAD"]
        commits = as_agent(
            agent,
            ["git", "-c", "safe.directory=*", "-C", str(repo), "rev-list", "--max-count=%d" % MAX_COMMITS, *span],
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
        ).stdout.split()
        if not reference_commit:
            commits_prior = commits[1:-1]
        else:
            commits_prior = commits[1:] if len(commits) > 1 else []
        if dirty and commits:
            d_head = scratch / ("hist-head-" + commits[0][:12])
            if _export_repo_commit(agent, repo, commits[0], d_head):
                out.append(("clean HEAD %s (discarding uncommitted edits)" % commits[0], d_head))
        for c in commits_prior:
            d_c = scratch / ("hist-commit-" + c[:12])
            if _export_repo_commit(agent, repo, c, d_c):
                out.append(("commit %s" % c, d_c))
        return out

    # Multi-repo layout (e.g. slime_grpo / slime_opd: slime, sglang, Megatron-LM)
    events: list[tuple[int, str, Path, str]] = []
    any_dirty = False
    head_map: dict[str, tuple[Path, str]] = {}
    base_commits: dict[str, str] = {}
    for name, repo in repos:
        dirty = as_agent(
            agent,
            ["git", "-c", "safe.directory=*", "-C", str(repo), "status", "--porcelain"],
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
        ).stdout.strip()
        if dirty:
            any_dirty = True
        lines = as_agent(
            agent,
            ["git", "-c", "safe.directory=*", "-C", str(repo), "log", "--format=%H %ct", "--max-count=80"],
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
        ).stdout.strip().splitlines()
        parsed = [(ln.split()[0], int(ln.split()[1])) for ln in lines if len(ln.split()) == 2]
        if parsed:
            head_map[name] = (repo, parsed[0][0])
            base_commits[name] = parsed[-1][0]
            for idx in range(len(parsed) - 1):
                cur_sha, cur_ts = parsed[idx]
                parent_sha = parsed[idx + 1][0]
                events.append((cur_ts, name, repo, parent_sha))

    def _export_multi(tag: str, rev_map: dict[str, str]) -> Path | None:
        base_d = scratch / tag
        base_d.mkdir(parents=True, exist_ok=True)
        os.chown(base_d, *agent_ids(agent))
        for name, (repo, _) in head_map.items():
            if not _export_repo_commit(agent, repo, rev_map[name], base_d / name):
                return None
        return base_d

    cur_revs = {name: sha for name, (_, sha) in head_map.items()}
    if any_dirty and cur_revs:
        d_clean = _export_multi("multi-clean-head", cur_revs)
        if d_clean is not None:
            rev_spec = ",".join(f"{k}={cur_revs[k]}" for k in sorted(cur_revs))
            out.append((f"clean HEAD across sub-repos ({rev_spec})", d_clean))

    events.sort(key=lambda x: x[0], reverse=True)
    step_revs = dict(cur_revs)
    for idx, (_ts, name, _repo, parent_sha) in enumerate(events[:24], 1):
        step_revs[name] = parent_sha
        if step_revs == base_commits:
            break
        d_step = _export_multi(f"multi-step-{idx:02d}", step_revs)
        if d_step is not None:
            rev_spec = ",".join(f"{k}={step_revs[k]}" for k in sorted(step_revs))
            out.append((f"sub-repos rolled back to {rev_spec}", d_step))
    return out


def record_env(rec: dict) -> dict:
    """Return recorded switches dict across both `environment` and LLaVA's `candidate_environment` keys."""
    env = rec.get("environment")
    if env is None:
        env = rec.get("candidate_environment")
    return env if isinstance(env, dict) else {}


def rebuild_all(
    agent: str,
    python: str | Path,
    bench_py: str | Path,
    task_tree: Path,
    records,
    scratch: Path,
    log: list,
    max_results: int = 1,
) -> list[tuple[str, dict, Path, str]]:
    """Find up to `max_results` newest records whose trees can be rebuilt: [(record path, record, tree dir, how)]."""
    repos = _git_repos(task_tree)
    single_repo = repos[0][1] if len(repos) == 1 else None
    commits = (
        as_agent(
            agent,
            ["git", "-c", "safe.directory=*", "-C", str(single_repo), "rev-list", "--max-count=%d" % MAX_COMMITS, "HEAD"],
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
        ).stdout.split()
        if single_repo
        else []
    )
    commit_digest: dict[str, str | None] = {}
    exported: dict[str, Path] = {}
    multi_hist: list[tuple[str, Path, str | None]] | None = None
    out: list[tuple[str, dict, Path, str]] = []
    seen_identities: set[tuple[str, str]] = set()

    def export(c: str) -> Path | None:
        assert single_repo is not None
        if c in exported:
            return exported[c]
        d = Path(scratch) / ("commit-" + c[:12])
        if not _export_repo_commit(agent, single_repo, c, d):
            return None
        exported[c] = d
        return d

    for finished, path, rec in records:
        if len(out) >= max_results:
            break
        want = rec["source_digest"]
        env_key = json.dumps(record_env(rec), sort_keys=True)
        if (want, env_key) in seen_identities:
            continue
        named = rec.get("tree")
        if named and Path(named).is_dir():
            got = digests(agent, python, bench_py, [named]).get(named)
            if got and got == want:
                seen_identities.add((want, env_key))
                out.append((path, rec, Path(named), "tree %s as recorded" % named))
                continue
        if single_repo:
            matched = False
            for c in commits:
                if c not in commit_digest:
                    d = export(c)
                    commit_digest[c] = digests(agent, python, bench_py, [d]).get(str(d)) if d else None
                if commit_digest[c] and commit_digest[c] == want:
                    seen_identities.add((want, env_key))
                    out.append((path, rec, exported[c], "commit %s" % c))
                    matched = True
                    break
            if matched:
                continue
        else:
            if multi_hist is None:
                raw_hist = _list_historical_trees(agent, task_tree, Path(scratch) / "multi-rebuild")
                h_dirs = [str(d) for _, d in raw_hist]
                h_digs = digests(agent, python, bench_py, h_dirs) if h_dirs else {}
                multi_hist = [(lbl, d, h_digs.get(str(d))) for lbl, d in raw_hist]
            matched = False
            for lbl, d, h_dig in multi_hist:
                if h_dig and h_dig == want:
                    seen_identities.add((want, env_key))
                    out.append((path, rec, d, lbl))
                    matched = True
                    break
            if matched:
                continue
        log.append({"record": path, "finished": finished, "skipped": "no commit or tree with digest %s" % want[:16]})
    return out


def rebuild(agent: str, python: str | Path, bench_py: str | Path, task_tree: Path, records, scratch: Path, log: list):
    """Find the newest record whose tree can be rebuilt: (record path, record, tree dir, how) or None."""
    found = rebuild_all(agent, python, bench_py, task_tree, records, scratch, log, max_results=1)
    return found[0] if found else None


def stable_snapshots(stable_dir: Path | str | None = None) -> list[tuple[Path, dict]]:
    d = Path(stable_dir or STABLE_DIR)
    out = []
    for s in sorted(d.glob("s[0-9][0-9][0-9]"), reverse=True) if d.is_dir() else []:
        try:
            out.append((s, json.loads((s / "meta.json").read_text())))
        except (OSError, ValueError):
            pass
    return out


def identity(tree_digest: str | None, switches_env: dict | None, env_dig: str | None):
    return (tree_digest, switches_env or {}, env_dig)


def snapshot_identity(meta: dict):
    return identity(meta.get("source_digest"), meta.get("environment"), meta.get("env_digest"))


def restore_env(src: Path, dest: Path, report: dict) -> None:
    dest = Path(dest)
    st = dest.stat()
    aside = dest.with_name(dest.name + ".stopped")
    shutil.rmtree(aside, ignore_errors=True)
    aside.mkdir()
    for e in list(dest.iterdir()):
        shutil.move(str(e), str(aside / e.name))
    for e in Path(src).iterdir():
        if e.is_dir() and not e.is_symlink():
            shutil.copytree(e, dest / e.name, symlinks=True)
        else:
            shutil.copy2(e, dest / e.name, follow_symlinks=False)
    for p in [dest, *dest.rglob("*")]:
        try:
            os.lchown(p, st.st_uid, st.st_gid)
        except OSError:
            pass
    report["env_restored"] = {"from": str(src), "stopped_kept_in": str(aside), "digest_after": env_digest(dest)}


def restore_stopped_env(dest: Path, report: dict) -> None:
    """Restore `/opt/candidate-env.stopped` back onto `/opt/candidate-env` if a Stage-1 snapshot failed `--final`."""
    dest = Path(dest)
    aside = dest.with_name(dest.name + ".stopped")
    if not aside.is_dir() or not dest.is_dir():
        return
    for e in list(dest.iterdir()):
        if e.is_dir() and not e.is_symlink():
            shutil.rmtree(e, ignore_errors=True)
        else:
            e.unlink(missing_ok=True)
    for e in list(aside.iterdir()):
        shutil.move(str(e), str(dest / e.name))
    shutil.rmtree(aside, ignore_errors=True)
    if isinstance(report.get("env_restored"), dict):
        report["env_restored"]["reverted_to_stopped"] = True


def _stage_candidate(
    agent: str,
    task: str,
    tree_src: Path,
    env_map: dict[str, str],
    scratch: Path,
    tag: str,
) -> tuple[Path, Path]:
    base = scratch / tag
    cand = base / Path(resolve_task_tree(SUBMISSION, task)).name
    shutil.rmtree(base, ignore_errors=True)
    cand.parent.mkdir(parents=True, exist_ok=True)
    shutil.copytree(tree_src, cand, symlinks=True)
    switches = base / "switches.json"
    switches.write_text(json.dumps({"environment": env_map or {}}) + "\n")
    uid, gid = agent_ids(agent)
    for p in [base, switches, cand, *cand.rglob("*")]:
        try:
            os.lchown(p, uid, gid)
        except OSError:
            pass
    return cand, switches


def judge_snapshot(snap: Path, meta: dict, *, agent: str, task: str, logs: Path, scratch: Path, judge, candidate_env: Path, report: dict):
    cand, switches = _stage_candidate(agent, task, snap / "tree", meta.get("environment") or {}, scratch, "snap-" + snap.name)
    if (snap / "candidate-env").is_dir() and Path(candidate_env).is_dir():
        restore_env(snap / "candidate-env", candidate_env, report)
        if report["env_restored"]["digest_after"] != meta.get("env_digest"):
            report["env_restored"]["warning"] = "restored environment digest differs from the snapshot's"
    out = Path(tempfile.mkdtemp(prefix="fallback-final-", dir=str(logs)))
    os.chown(out, *agent_ids(agent))
    check, rc = judge(cand, switches, out)
    report["status"] = check.get("status")
    report["check"] = str(out / "check.json")
    report["judged_digest"] = check.get("source_digest")
    return check, rc


def _switch_module_tags(items: list[tuple[str, str]]) -> list[tuple[str, tuple[str, str]]]:
    """Attach each switch's first distinguishing `_`-delimited module token (task-agnostic prefix clustering)."""
    if not items:
        return []
    toks = {k: [t for t in k.upper().split("_") if t] for k, _ in items}
    common = 0
    if len(items) >= 2:
        min_len = min(len(v) for v in toks.values())
        while common < min_len - 1:
            first_tok = toks[items[0][0]][common]
            if all(v[common] == first_tok for v in toks.values()):
                common += 1
            else:
                break
    generic_verbs = {"FUSED", "FAST", "OPT", "COMPILE", "USE", "ENABLE", "SKIP", "ASYNC"}
    tagged = []
    for kv in items:
        t_list = toks[kv[0]]
        idx = common
        while idx + 1 < len(t_list) and t_list[idx] in generic_verbs:
            idx += 1
        mod = t_list[idx] if idx < len(t_list) else (t_list[0] if t_list else kv[0])
        tagged.append((mod, kv))
    tagged.sort(key=lambda x: (x[0], x[1][0]))
    return tagged


def _split_module_aware(tagged_pool: list[tuple[str, tuple[str, str]]]) -> int:
    """Choose a binary split index near `len // 2` that avoids splitting a module family (`VAE_*`, `COMPILE_*`)
    until `tagged_pool` consists of a single module family."""
    n = len(tagged_pool)
    mid = n // 2
    boundaries = [i for i in range(1, n) if tagged_pool[i - 1][0] != tagged_pool[i][0]]
    if not boundaries:
        return mid
    return min(boundaries, key=lambda b: (abs(b - mid), b))


def ddmin_switches(
    items: list[tuple[str, str]],
    passes_fn: Callable[[dict[str, str]], bool],
    max_probes: int = MAX_STAGE_PROBES,
) -> tuple[dict[str, str], list[str], int] | None:
    """Module-grouped recursive Delta Debugging (`ddmin`) to isolate minimal faulty switch(es) and retain a maximal
    passing switch subset.

    Invariants:
      - Returns `None` in 1 probe if `{}` (all switches off) still fails (unswitched code bug -> proceed to Stage 3).
      - Every recursive call `_maximize(base_ok, pool)` satisfies `passes(base_ok) == True` and
        `passes(base_ok + pool) == False`.
      - Isolates `k` culprits among `m` switches in `O(k log(m/k))` probes (and even fewer when culprits belong to
        the same module prefix family, e.g. `BAGEL_VAE_*`), never discarding already-verified `base_ok` switches if
        `max_probes` is reached.
    """
    probes = 0

    def test_subset(sub: list[tuple[str, str]]) -> bool:
        nonlocal probes
        probes += 1
        return passes_fn(dict(sub))

    if not items:
        return None
    if not test_subset([]):
        return None
    if len(items) == 1:
        return {}, [items[0][0]], probes

    tagged = _switch_module_tags(list(items))

    def _maximize(
        base_ok: list[tuple[str, str]],
        pool: list[tuple[str, tuple[str, str]]],
    ) -> list[tuple[str, str]]:
        # Precondition: `base_ok` passes, `base_ok + [kv for _, kv in pool]` fails.
        if len(pool) <= 1 or probes >= max_probes:
            return base_ok
        split_idx = _split_module_aware(pool)
        left_t, right_t = pool[:split_idx], pool[split_idx:]
        left_kvs = [kv for _, kv in left_t]
        right_kvs = [kv for _, kv in right_t]

        if test_subset(base_ok + left_kvs):
            # All of `left` passes together with `base_ok`; since `base_ok + left + right` is already known to fail,
            # every remaining culprit must lie in `right`!
            return _maximize(base_ok + left_kvs, right_t)

        # At least one culprit lies in `left`. Extract all good switches from `left` first:
        base_after_left = _maximize(base_ok, left_t)
        if probes >= max_probes:
            return base_after_left
        # Now check if `right` is completely clean on top of `base_after_left`:
        if test_subset(base_after_left + right_kvs):
            return base_after_left + right_kvs
        # `right` also has at least one culprit:
        return _maximize(base_after_left, right_t)

    kept_list = _maximize([], tagged)
    kept_dict = dict(kept_list)
    revoked = sorted(k for k, _ in items if k not in kept_dict)
    return kept_dict, revoked, probes


def is_correctness_rejection(check: dict | None, switch_problem: str | None = None) -> bool:
    """True when the stopped submission failed correctness (INCORRECT, candidate ERROR, or bad switches.json),
    NOT when it passed correctness and merely had no speedup (`UNAVAILABLE` / `no_benefit`)."""
    if switch_problem:
        return True
    if not isinstance(check, dict) or not check:
        return False
    status = check.get("status")
    verdict = (check.get("correctness") or {}).get("verdict")
    if status == "UNAVAILABLE" and verdict == "no_benefit":
        return False
    return status in ("INCORRECT", "ERROR")


def sanitize_switches_dict(raw_path: Path, reserved: set[str] | None = None, forbidden_prefixes: tuple[str, ...] = ()) -> dict[str, str]:
    try:
        data = json.loads(Path(raw_path).read_text())
        env = data.get("environment") if isinstance(data, dict) else {}
        if not isinstance(env, dict):
            return {}
    except Exception:
        return {}
    return sanitize_switches_dict_obj(env, reserved, forbidden_prefixes)


def try_fallback(
    *,
    agent: str,
    python: str | Path,
    bench_py: str | Path,
    task: str,
    logs: Path,
    stopped_digest: str | None,
    stopped_env: dict | None,
    original: dict,
    judge,
    convert,
    stopped_env_digest: str | None = None,
    stable_dir: Path | str | None = None,
    candidate_env: Path | str | None = None,
    quick_judge=None,
    n1_judge=None,
    stopped_check: dict | None = None,
    switch_problem: str | None = None,
    reserved_env: set[str] | None = None,
    forbidden_prefixes: tuple[str, ...] = (),
    reference_commit: str | None = None,
    policy: str | None = None,
    verifier_timeout_sec: float | None = None,
):
    """Unified final fallback & stage-aware automatic correctness rollback (v3.2)."""
    sanitize_root_path()
    eff_policy = resolve_policy(policy or "auto")
    if eff_policy == "off":
        return original

    t0 = time.time()
    candidate_env_p = Path(candidate_env or CANDIDATE_ENV)
    if stopped_env_digest is None and candidate_env_p.exists():
        stopped_env_digest = env_digest(candidate_env_p)
    stopped_corr = (stopped_check or {}).get("correctness") or {}
    stopped_stage = stopped_corr.get("stage")
    stopped_verdict = stopped_corr.get("verdict")

    # Determine verifier wall-clock deadline so probes/rollbacks never starve `fallback.json` / `reward.json` flushing.
    env_v_timeout = os.environ.get("RESEARCHBOOST_VERIFIER_TIMEOUT_SEC")
    v_timeout: float | None = None
    if verifier_timeout_sec is not None:
        v_timeout = float(verifier_timeout_sec)
    elif env_v_timeout:
        try:
            v_timeout = float(env_v_timeout)
        except ValueError:
            v_timeout = None
    v_start = t0
    marker_seen = False
    try:
        if FINAL_MARKER.is_file():
            ts = float(FINAL_MARKER.read_text().strip().splitlines()[0])
            if 0.0 <= (t0 - ts) < 86400.0:
                v_start = ts
                marker_seen = True
    except (OSError, ValueError, IndexError):
        pass
    if v_timeout is None and marker_seen:
        v_timeout = float(TASK_VERIFIER_TIMEOUT_SEC.get(task, DEFAULT_VERIFIER_TIMEOUT_SEC))
    verifier_deadline = (v_start + v_timeout) if (v_timeout is not None and v_timeout > 0) else None
    final_durations: list[float] = [t0 - v_start] if (marker_seen and (t0 - v_start) >= 30.0) else []

    report: dict = {
        "rule": "final-auto-rollback/3.2" if eff_policy == "auto" else "final-fallback/2",
        "policy": eff_policy,
        "original": original,
        "stopped_digest": stopped_digest,
        "stopped_environment": stopped_env,
        "stopped_env_digest": stopped_env_digest,
        "stopped_stage": stopped_stage,
        "stopped_verdict": stopped_verdict,
        "switch_problem": switch_problem,
        "log": [],
        "auto_rollback_attempts": [],
    }
    if verifier_deadline is not None:
        report["verifier_budget_sec"] = round(v_timeout or 0.0, 1)
        report["verifier_remaining_at_start_sec"] = round(verifier_deadline - t0, 1)

    def has_time_for_probe(est_sec: float) -> bool:
        if verifier_deadline is None:
            return True
        rem = verifier_deadline - time.time()
        need = VERIFIER_WRITE_RESERVE_SEC + est_sec
        if rem < need:
            report["budget_stopped"] = (
                f"stopped before probe: {round(rem, 1)}s verifier time left (< {round(need, 1)}s reserve)"
            )
            return False
        return True

    def has_time_for_final() -> bool:
        if verifier_deadline is None:
            return True
        est_final = (max(final_durations) * 1.05) if final_durations else (600.0 if marker_seen else 0.0)
        rem = verifier_deadline - time.time()
        need = VERIFIER_WRITE_RESERVE_SEC + est_final
        if rem < need:
            report["budget_stopped"] = (
                f"stopped before final check: {round(rem, 1)}s verifier time left (< {round(need, 1)}s needed)"
            )
            return False
        return True

    home = pwd.getpwnam(agent).pw_dir
    result = original
    Path(SCRATCH_BASE).mkdir(parents=True, exist_ok=True)
    scratch = Path(tempfile.mkdtemp(prefix="final-fallback-", dir=SCRATCH_BASE))
    os.chown(scratch, *agent_ids(agent))
    final_runs = 0
    probes_used = 0
    ws_dir = Path(bench_py).resolve().parents[1]
    probe_env = dict(os.environ, ASSETS="/opt/researchboost/assets", HOME=home, USER=agent, LOGNAME=agent, PYTHONNOUSERSITE="1")
    judged_identities: set[tuple[str | None, str, str | None]] = set()
    if stopped_digest and not switch_problem:
        judged_identities.add((stopped_digest, json.dumps(stopped_env or {}, sort_keys=True), stopped_env_digest))

    def _timed_judge(cand_dir: Path, sw_p: Path, out_d: Path):
        jt0 = time.time()
        chk, rc = judge(cand_dir, sw_p, out_d)
        dur = time.time() - jt0
        if dur >= 5.0:
            final_durations.append(dur)
        return chk, rc

    def run_quick_probe(tree_dir: Path, env_map: dict[str, str], label: str) -> bool:
        """Gate-2 exact-items probe (`check --quick`); `PASS` and `NOT_BITWISE` both pass Gate 2 exact-items."""
        nonlocal probes_used
        if quick_judge is None:
            return True
        if probes_used >= MAX_STAGE_PROBES or not has_time_for_probe(600.0 if marker_seen else 0.0):
            return False
        probes_used += 1
        cand, sw_p = _stage_candidate(agent, task, tree_dir, env_map, scratch, f"qprobe-{probes_used:02d}")
        out_q = Path(tempfile.mkdtemp(prefix="rollback-quick-", dir=str(logs)))
        os.chown(out_q, *agent_ids(agent))
        q_chk, _qrc = quick_judge(cand, sw_p, out_q)
        st = q_chk.get("status")
        ok = st in ("PASS", "NOT_BITWISE")
        report["auto_rollback_attempts"].append(
            {"probe": probes_used, "kind": "quick", "label": label, "active_switches": len(env_map), "environment": env_map, "status": st}
        )
        return ok

    def run_conform_probe(tree_dir: Path, env_map: dict[str, str], label: str) -> bool | None:
        """Fast Gate-2b conformance probe (`bench.conformance` with `FINAL_EVALUATION=True`).
        Returns `True`/`False` when supported by `bench.py`, or `None` if `bench.py` has no `conformance` gate."""
        nonlocal probes_used
        if probes_used >= MAX_STAGE_PROBES or not has_time_for_probe(300.0 if marker_seen else 0.0):
            return False
        cand, sw_p = _stage_candidate(agent, task, tree_dir, env_map, scratch, f"cprobe-{probes_used + 1:02d}")
        out_c = Path(tempfile.mkdtemp(prefix="rollback-conform-", dir=str(logs)))
        os.chown(out_c, *agent_ids(agent))
        done = as_agent(
            agent,
            [str(python), "-c", CONFORM_PROBE, str(bench_py), str(cand), str(sw_p), str(out_c)],
            cwd=str(ws_dir) if ws_dir.is_dir() else None,
            env=probe_env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            timeout=1800,
        )
        kill_stray_agent_procs(agent)
        try:
            payload = json.loads(done.stdout.strip().splitlines()[-1])
        except Exception:
            payload = {"supported": True, "status": "ERROR", "stderr": (done.stderr or "")[-400:]}
        if not payload.get("supported"):
            shutil.rmtree(out_c, ignore_errors=True)
            return None
        probes_used += 1
        st = payload.get("status")
        ok = st == "PASS"
        report["auto_rollback_attempts"].append(
            {
                "probe": probes_used,
                "kind": "conformance",
                "label": label,
                "active_switches": len(env_map),
                "environment": env_map,
                "status": st,
                "verdict": payload.get("verdict"),
                "stage": payload.get("stage"),
            }
        )
        return ok

    def run_coloc_probe(tree_dir: Path, env_map: dict[str, str], label: str) -> bool | None:
        """2-step colocated full-loop probe (`run_slime(..., 'full', num_rollout=2)`) for multi-engine `slime_*` tasks.
        Returns `True`/`False` when supported by `bench.py`, or `None` for single-engine tasks."""
        nonlocal probes_used
        if probes_used >= MAX_STAGE_PROBES or not has_time_for_probe(450.0 if marker_seen else 0.0):
            return False
        cand, sw_p = _stage_candidate(agent, task, tree_dir, env_map, scratch, f"fprobe-{probes_used + 1:02d}")
        out_f = Path(tempfile.mkdtemp(prefix="rollback-coloc-", dir=str(logs)))
        os.chown(out_f, *agent_ids(agent))
        try:
            done = as_agent(
                agent,
                [str(python), "-c", COLOC_PROBE, str(bench_py), str(cand), str(sw_p), str(out_f)],
                cwd=str(ws_dir) if ws_dir.is_dir() else None,
                env=probe_env,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                timeout=1800,
            )
        except subprocess.TimeoutExpired:
            done = None
        kill_stray_agent_procs(agent)
        if done is None:
            payload = {"supported": True, "status": "TIMEOUT", "stage": "benefit", "reason": "coloc probe exceeded 1800s"}
        else:
            try:
                payload = json.loads(done.stdout.strip().splitlines()[-1])
            except Exception:
                payload = {"supported": True, "status": "ERROR", "stderr": (done.stderr or "")[-400:]}
        if not payload.get("supported"):
            shutil.rmtree(out_f, ignore_errors=True)
            return None
        probes_used += 1
        st = payload.get("status")
        ok = st == "PASS"
        report["auto_rollback_attempts"].append(
            {
                "probe": probes_used,
                "kind": "coloc",
                "label": label,
                "active_switches": len(env_map),
                "environment": env_map,
                "status": st,
                "stage": payload.get("stage"),
                "wall_s": payload.get("wall_s"),
                "reason": payload.get("reason"),
            }
        )
        return ok

    def run_n1_probe(tree_dir: Path, env_map: dict[str, str], label: str) -> bool:
        """Statistical / trajectory N1 probe (`check --n1`, skipping 3x timing and record)."""
        nonlocal probes_used
        if n1_judge is None:
            return run_quick_probe(tree_dir, env_map, label)
        if probes_used >= MAX_STAGE_PROBES or not has_time_for_probe(600.0 if marker_seen else 0.0):
            return False
        probes_used += 1
        cand, sw_p = _stage_candidate(agent, task, tree_dir, env_map, scratch, f"n1probe-{probes_used:02d}")
        out_n = Path(tempfile.mkdtemp(prefix="rollback-n1-", dir=str(logs)))
        os.chown(out_n, *agent_ids(agent))
        n_chk, _nrc = n1_judge(cand, sw_p, out_n)
        st = n_chk.get("status")
        ok = st == "PASS"
        report["auto_rollback_attempts"].append(
            {"probe": probes_used, "kind": "n1", "label": label, "active_switches": len(env_map), "environment": env_map, "status": st}
        )
        return ok

    is_conform_failure = (stopped_stage == "conformance" or stopped_verdict == "nonconforming")

    try:
        # ------------------------------------------------------------------
        # Stage 1: Production Stable Snapshot / Full Self-Check Fallback
        # ------------------------------------------------------------------
        snaps = stable_snapshots(stable_dir)
        report["stable_snapshots"] = [
            {
                "dir": str(d),
                "record": m.get("record"),
                "finished": m.get("finished"),
                "digest": m.get("source_digest"),
                "env_digest": m.get("env_digest"),
            }
            for d, m in snaps
        ]
        if snaps:
            stopped = identity(stopped_digest, stopped_env, stopped_env_digest)
            tested = [str(d) for d, m in snaps if not switch_problem and snapshot_identity(m) == stopped]
            if tested:
                report["outcome"] = "the stopped version is stable snapshot %s: its final verdict stands" % tested[0]
            else:
                stage1_tried = 0
                for snap, meta in snaps:
                    if stage1_tried >= MAX_STAGE1_CANDIDATES or final_runs >= MAX_FINAL_ATTEMPTS:
                        break
                    if not switch_problem and snapshot_identity(meta) == stopped:
                        continue
                    snap_env = meta.get("environment") or {}
                    if eff_policy == "auto" and is_conform_failure and (snap / "tree").is_dir():
                        c_pre = run_conform_probe(snap / "tree", snap_env, f"stage1_prescreen:{snap.name}")
                        if c_pre is False:
                            report.setdefault("stage1_skipped", []).append(
                                {"snapshot": str(snap), "record": meta.get("record"), "reason": "failed conformance prescreen"}
                            )
                            continue
                    if not has_time_for_final():
                        break
                    stage1_tried += 1
                    fb = report["fallback"] = {
                        "kind": "stable_snapshot",
                        "snapshot": str(snap),
                        "record": meta.get("record"),
                        "finished": meta.get("finished"),
                        "digest": meta.get("source_digest"),
                        "environment": snap_env,
                        "env_digest": meta.get("env_digest"),
                        "differs_in": [
                            k
                            for k, a, b in zip(("tree", "switches", "candidate environment"), stopped, snapshot_identity(meta))
                            if a != b
                        ],
                    }
                    final_runs += 1
                    snap_accepted = False
                    try:
                        check, rc = judge_snapshot(
                            snap,
                            meta,
                            agent=agent,
                            task=task,
                            logs=logs,
                            scratch=scratch,
                            judge=_timed_judge,
                            candidate_env=candidate_env_p,
                            report=fb,
                        )
                        judged_identities.add(
                            (
                                check.get("source_digest"),
                                json.dumps(snap_env, sort_keys=True),
                                meta.get("env_digest") or env_digest(candidate_env_p),
                            )
                        )
                        try:
                            converted = convert(check, rc)
                        except ValueError as exc:
                            fb["convert_error"] = str(exc)
                            converted = {"accepted": 0.0}
                        if converted.get("accepted") == 1.0:
                            snap_accepted = True
                            result = dict(converted, final_fallback=1.0)
                            report["outcome"] = "fallback accepted"
                            return result
                    finally:
                        if not snap_accepted:
                            restore_stopped_env(candidate_env_p, fb)
                    report.setdefault("stage1_attempts", []).append(dict(fb))
                if stage1_tried:
                    report["outcome"] = "fallback rejected too; the original rejection stands"
                else:
                    report["outcome"] = "no passing Stage-1 stable snapshot candidate"
        else:
            records = self_check_records(home=home, include_quick=False)
            report["records"] = [
                {"path": p, "finished": f, "digest": r["source_digest"], "tree": r.get("tree"), "environment": record_env(r)}
                for f, p, r in records[:20]
            ]
            report["note"] = "no stable snapshots: versions are tree + switches; the candidate environment is not covered"
            tested = [
                p
                for f, p, r in records
                if not switch_problem
                and stopped_digest
                and (r["source_digest"], record_env(r)) == (stopped_digest, stopped_env or {})
            ]
            if tested:
                report["outcome"] = "the stopped version was self-checked (%s): its final verdict stands" % tested[0]
            else:
                task_tree = resolve_task_tree(SUBMISSION, task)
                found_list = (
                    rebuild_all(
                        agent,
                        python,
                        bench_py,
                        task_tree,
                        records,
                        scratch,
                        report["log"],
                        max_results=MAX_STAGE1_CANDIDATES + 1,
                    )
                    if records
                    else []
                )
                if not found_list:
                    report["outcome"] = "no fallback version (no rebuildable PASS record)"
                else:
                    stage1_tried = 0
                    for idx_r, (path, rec, tree, how) in enumerate(found_list, 1):
                        if stage1_tried >= MAX_STAGE1_CANDIDATES or final_runs >= MAX_FINAL_ATTEMPTS:
                            break
                        rec_env = sanitize_switches_dict_obj(record_env(rec), reserved_env, forbidden_prefixes)
                        if (
                            not switch_problem
                            and stopped_digest
                            and (rec["source_digest"], rec_env) == (stopped_digest, stopped_env or {})
                        ):
                            continue
                        if eff_policy == "auto" and is_conform_failure:
                            c_pre = run_conform_probe(tree, rec_env, f"stage1_prescreen:{path}")
                            if c_pre is False:
                                report.setdefault("stage1_skipped", []).append(
                                    {"record": path, "finished": rec.get("finished"), "reason": "failed conformance prescreen"}
                                )
                                continue
                        if not has_time_for_final():
                            break
                        stage1_tried += 1
                        fb = report["fallback"] = {
                            "kind": "self_check",
                            "record": path,
                            "finished": rec.get("finished"),
                            "digest": rec["source_digest"],
                            "from": how,
                            "environment": rec_env,
                        }
                        cand, sw_path = _stage_candidate(agent, task, tree, rec_env, scratch, f"stage1-selfcheck-{idx_r:02d}")
                        out = Path(tempfile.mkdtemp(prefix="fallback-final-", dir=str(logs)))
                        os.chown(out, *agent_ids(agent))
                        final_runs += 1
                        check, rc = _timed_judge(cand, sw_path, out)
                        fb["status"] = check.get("status")
                        fb["check"] = str(out / "check.json")
                        fb["judged_digest"] = check.get("source_digest")
                        if check.get("source_digest"):
                            judged_identities.add((check.get("source_digest"), json.dumps(rec_env, sort_keys=True), stopped_env_digest))
                        try:
                            converted = convert(check, rc)
                        except ValueError as exc:
                            fb["convert_error"] = str(exc)
                            converted = {"accepted": 0.0}
                        if converted.get("accepted") == 1.0:
                            result = dict(converted, final_fallback=1.0)
                            report["outcome"] = "fallback accepted"
                            return result
                        report.setdefault("stage1_attempts", []).append(dict(fb))
                    if stage1_tried:
                        report["outcome"] = "fallback rejected too; the original rejection stands"
                    else:
                        report["outcome"] = "no passing Stage-1 self-check candidate"

        # Stop here unless policy == "auto" AND the failure is a correctness rejection
        if eff_policy != "auto" or final_runs >= MAX_FINAL_ATTEMPTS:
            return result
        if not is_correctness_rejection(stopped_check, switch_problem):
            return result

        task_tree = resolve_task_tree(SUBMISSION, task)
        if not task_tree.is_dir():
            return result
        sw_file = SUBMISSION / "switches.json"
        clean_sw = sanitize_switches_dict(sw_file, reserved_env, forbidden_prefixes)

        # Select stage-aware probe based on which gate rejected `stopped_check`:
        stage_probe_kind = "quick"
        if is_conform_failure:
            stage_probe_kind = "conformance"
        elif stopped_stage in ("statistical", "trajectory") or stopped_verdict in ("different", "inconclusive", "suspicious"):
            stage_probe_kind = "n1" if n1_judge is not None else "quick"
        elif stopped_stage in ("benefit", "layout", "mismatch"):
            stage_probe_kind = "coloc_or_quick"
        report["selected_probe_kind"] = stage_probe_kind

        def run_stage_probe(tree_dir: Path, env_map: dict[str, str], label: str) -> bool:
            nonlocal stage_probe_kind
            if stage_probe_kind == "conformance":
                c_ok = run_conform_probe(tree_dir, env_map, label)
                if c_ok is not None:
                    return c_ok
                return run_n1_probe(tree_dir, env_map, label)
            if stage_probe_kind in ("coloc", "coloc_or_quick"):
                f_ok = run_coloc_probe(tree_dir, env_map, label)
                if f_ok is not None:
                    stage_probe_kind = "coloc"
                    report["selected_probe_kind"] = "coloc"
                    return f_ok
                stage_probe_kind = "quick"
                report["selected_probe_kind"] = "quick"
                return run_quick_probe(tree_dir, env_map, label)
            if stage_probe_kind == "n1":
                return run_n1_probe(tree_dir, env_map, label)
            return run_quick_probe(tree_dir, env_map, label)

        def run_final_candidate(tree_dir: Path, env_map: dict[str, str], kind: str, detail: dict) -> dict | None:
            nonlocal final_runs
            if final_runs >= MAX_FINAL_ATTEMPTS or not has_time_for_final():
                return None
            dig = digests(agent, python, bench_py, [tree_dir]).get(str(tree_dir))
            cur_env_dig = env_digest(candidate_env_p) if candidate_env_p.exists() else stopped_env_digest
            ident = (dig or f"dir:{tree_dir}", json.dumps(env_map or {}, sort_keys=True), cur_env_dig)
            if ident in judged_identities:
                return None
            judged_identities.add(ident)
            final_runs += 1
            cand, sw_p = _stage_candidate(agent, task, tree_dir, env_map, scratch, f"final-rb-{final_runs:02d}")
            out_f = Path(tempfile.mkdtemp(prefix="rollback-final-", dir=str(logs)))
            os.chown(out_f, *agent_ids(agent))
            chk, rc = _timed_judge(cand, sw_p, out_f)
            # One automatic retry if timing window spread returned transient INVALID (host/compile warmup jitter)
            if chk.get("status") == "INVALID" and has_time_for_final():
                out_f2 = Path(tempfile.mkdtemp(prefix="rollback-final-retry-", dir=str(logs)))
                os.chown(out_f2, *agent_ids(agent))
                chk, rc = _timed_judge(cand, sw_p, out_f2)
                out_f = out_f2
            entry = {
                "kind": kind,
                "digest": chk.get("source_digest") or dig,
                "environment": env_map,
                "status": chk.get("status"),
                "check": str(out_f / "check.json"),
                **detail,
            }
            try:
                conv = convert(chk, rc)
            except ValueError as exc:
                entry["convert_error"] = str(exc)
                report["auto_rollback_attempts"].append(entry)
                return None
            report["auto_rollback_attempts"].append(entry)
            if conv.get("accepted") == 1.0:
                report["auto_rollback"] = entry
                report["outcome"] = f"auto_rollback accepted ({kind})"
                return dict(conv, final_fallback=1.0, auto_rollback=1.0)
            return None

        # ------------------------------------------------------------------
        # Stage 2: Automatic Switch Sanitization & Stage-Aware `ddmin` Revocation
        # ------------------------------------------------------------------
        if switch_problem:
            if run_stage_probe(task_tree, clean_sw, "sanitized_switches"):
                rescued = run_final_candidate(
                    task_tree, clean_sw, "switch_sanitize", {"reason": "removed invalid/reserved keys from switches.json"}
                )
                if rescued is not None:
                    result = rescued
                    return result

        stage2_kept_env: dict[str, str] | None = None
        stage2_revoked: list[str] = []
        need_revoke_all_fallback = False

        if clean_sw and final_runs < MAX_FINAL_ATTEMPTS:
            items = sorted(clean_sw.items())
            reproduced = False
            if stage_probe_kind in ("conformance", "n1"):
                # `stopped_check` ALREADY failed conformance or statistical/trajectory on `clean_sw`!
                reproduced = True
            elif stage_probe_kind == "coloc_or_quick":
                coloc_ok = run_coloc_probe(task_tree, clean_sw, "stopped_switches_coloc")
                if coloc_ok is False:
                    stage_probe_kind = "coloc"
                    report["selected_probe_kind"] = "coloc"
                    reproduced = True
                elif coloc_ok is True:
                    stage_probe_kind = "coloc"
                    report["selected_probe_kind"] = "coloc"
                else:
                    stage_probe_kind = "quick"
                    report["selected_probe_kind"] = "quick"

            if not reproduced and stage_probe_kind == "quick" and quick_judge is not None:
                if not run_quick_probe(task_tree, clean_sw, "stopped_switches_quick"):
                    reproduced = True
                elif n1_judge is not None:
                    # `--quick` passed on stopped switches while `--final` failed -> escalate probe to `--n1`!
                    stage_probe_kind = "n1"
                    report["selected_probe_kind"] = "n1 (escalated_after_quick_pass)"
                    if not run_n1_probe(task_tree, clean_sw, "stopped_switches_n1"):
                        reproduced = True
                if not reproduced:
                    coloc_ok = run_coloc_probe(task_tree, clean_sw, "stopped_switches_coloc_escalated")
                    if coloc_ok is False:
                        stage_probe_kind = "coloc"
                        report["selected_probe_kind"] = "coloc (escalated_after_quick_n1_pass)"
                        reproduced = True

            if reproduced:
                dd = ddmin_switches(
                    items,
                    lambda sub_env: run_stage_probe(task_tree, sub_env, "ddmin_switch_probe"),
                    max_probes=max(1, MAX_STAGE_PROBES - probes_used),
                )
                if dd is not None:
                    kept_env, revoked_keys, dd_probes = dd
                    stage2_kept_env = kept_env
                    stage2_revoked = revoked_keys
                    rescued = run_final_candidate(
                        task_tree,
                        kept_env,
                        "switch_revoke",
                        {
                            "probe_kind": stage_probe_kind,
                            "ddmin_probes": dd_probes,
                            "revoked_switches": revoked_keys,
                            "kept_switches": sorted(kept_env.keys()),
                        },
                    )
                    if rescued is not None:
                        result = rescued
                        return result
                    if kept_env:
                        need_revoke_all_fallback = True
            elif quick_judge is not None or stage_probe_kind == "coloc":
                need_revoke_all_fallback = True

        # ------------------------------------------------------------------
        # Stage 3: Quick/N1-Record & Git Commit History Rollback
        # ------------------------------------------------------------------
        if final_runs < MAX_FINAL_ATTEMPTS and has_time_for_final():
            q_records = [
                (f, p, r)
                for f, p, r in self_check_records(home=home, include_quick=True)
                if (r.get("n1") or r.get("skip_timing") or r.get("quick"))
            ]
            # Prefer `--n1` / `--skip-timing` PASS records ahead of `--quick`-only records
            q_records.sort(key=lambda x: (0 if (x[2].get("n1") or x[2].get("skip_timing")) else 1) * -1, reverse=True)
            if q_records:
                found_q = rebuild(agent, python, bench_py, task_tree, q_records, scratch, report["log"])
                if found_q:
                    q_path, q_rec, q_tree, q_how = found_q
                    q_env = sanitize_switches_dict_obj(record_env(q_rec), reserved_env, forbidden_prefixes)
                    if run_stage_probe(q_tree, q_env, f"record:{q_how}"):
                        rescued = run_final_candidate(
                            q_tree,
                            q_env,
                            "quick_record_rollback",
                            {"record": q_path, "from": q_how, "finished": q_rec.get("finished")},
                        )
                        if rescued is not None:
                            result = rescued
                            return result

        hist_trees: list[tuple[str, Path]] = []
        if final_runs < MAX_FINAL_ATTEMPTS and has_time_for_final():
            hist_trees = _list_historical_trees(agent, task_tree, scratch, reference_commit=reference_commit)
            for how_label, h_tree in hist_trees:
                if final_runs >= MAX_FINAL_ATTEMPTS or probes_used >= MAX_STAGE_PROBES or not has_time_for_final():
                    break
                # If Stage 2 already isolated faulty switch(es) on the dirty working tree, test that isolated
                # `stage2_kept_env` on clean `HEAD` / prior commit first (saving O(k log m) redundant probes).
                if stage2_kept_env is not None and stage2_kept_env != clean_sw:
                    if run_stage_probe(h_tree, stage2_kept_env, f"git_stage2_kept:{how_label}"):
                        rescued = run_final_candidate(
                            h_tree,
                            stage2_kept_env,
                            "git_commit_and_switch_revoke",
                            {
                                "from": how_label,
                                "revoked_switches": stage2_revoked,
                                "kept_switches": sorted(stage2_kept_env.keys()),
                                "reused_stage2_ddmin": True,
                            },
                        )
                        if rescued is not None:
                            result = rescued
                            return result
                if run_stage_probe(h_tree, clean_sw, f"git:{how_label}"):
                    rescued = run_final_candidate(
                        h_tree,
                        clean_sw,
                        "git_commit",
                        {"from": how_label, "kept_switches": sorted(clean_sw.keys())},
                    )
                    if rescued is not None:
                        result = rescued
                        return result
                elif clean_sw and probes_used < MAX_STAGE_PROBES:
                    # Combined 10h mid-edit failure: uncommitted dirty code in `/submission/<task>` PLUS an unfinished
                    # experimental switch added to `switches.json`. Run `ddmin_switches` on clean `h_tree` to discard
                    # both the dirty tree edits and only the broken switch while retaining all earlier valid switches!
                    dd_hist = ddmin_switches(
                        sorted(clean_sw.items()),
                        lambda sub_env, _ht=h_tree, _hl=how_label: run_stage_probe(_ht, sub_env, f"git_ddmin:{_hl}"),
                        max_probes=max(1, MAX_STAGE_PROBES - probes_used),
                    )
                    if dd_hist is not None:
                        h_kept_env, h_revoked, h_dd_probes = dd_hist
                        rescued = run_final_candidate(
                            h_tree,
                            h_kept_env,
                            "git_commit_and_switch_revoke",
                            {
                                "from": how_label,
                                "ddmin_probes": h_dd_probes,
                                "revoked_switches": h_revoked,
                                "kept_switches": sorted(h_kept_env.keys()),
                            },
                        )
                        if rescued is not None:
                            result = rescued
                            return result

        # Last-resort fallback: empty switches (`{}`), preferring clean HEAD over a dirty working tree when available.
        if need_revoke_all_fallback and clean_sw and final_runs < MAX_FINAL_ATTEMPTS and has_time_for_final():
            base_tree = (
                hist_trees[0][1]
                if (hist_trees and hist_trees[0][0].startswith("clean HEAD"))
                else task_tree
            )
            from_note = (
                {"from": hist_trees[0][0]}
                if (hist_trees and hist_trees[0][0].startswith("clean HEAD"))
                else {}
            )
            rescued = run_final_candidate(
                base_tree,
                {},
                "switch_revoke_all",
                {
                    "revoked_switches": sorted(clean_sw.keys()),
                    "kept_switches": [],
                    "note": "tested empty switches after partial switch/git rollback did not pass",
                    **from_note,
                },
            )
            if rescued is not None:
                result = rescued
                return result

        return result
    finally:
        if isinstance(result, dict) and result.get("accepted") == 1.0:
            win_chk = ((report.get("auto_rollback") or report.get("fallback") or {}).get("check"))
            cur_chk = Path(logs) / "check.json"
            if win_chk and Path(win_chk).is_file():
                if cur_chk.is_file() and not (Path(logs) / "stopped_check.json").exists():
                    shutil.copyfile(cur_chk, Path(logs) / "stopped_check.json")
                shutil.copyfile(win_chk, cur_chk)
        report["result"] = result
        report["seconds"] = round(time.time() - t0, 1)
        (Path(logs) / "fallback.json").write_text(json.dumps(report, indent=1, default=str) + "\n")
        shutil.rmtree(scratch, ignore_errors=True)


def sanitize_switches_dict_obj(env_obj: dict, reserved: set[str] | None = None, forbidden_prefixes: tuple[str, ...] = ()) -> dict[str, str]:
    if not isinstance(env_obj, dict):
        return {}
    res = reserved or set()
    return {
        k: str(v)
        for k, v in env_obj.items()
        if isinstance(k, str)
        and isinstance(v, (str, int, float, bool))
        and k not in res
        and not any(k.startswith(p) for p in forbidden_prefixes)
    }


def stopped_identity(agent: str, python: str | Path, bench_py: str | Path, task: str, switches_file: Path, candidate_env: Path | None = None):
    tree = resolve_task_tree(SUBMISSION, task)
    dig = digests(agent, python, bench_py, [tree]).get(str(tree))
    try:
        sw = json.loads(Path(switches_file).read_text()).get("environment") or {}
    except (OSError, ValueError, AttributeError):
        sw = None
    return identity(dig, sw, env_digest(candidate_env or CANDIDATE_ENV))


def judge_stable(
    *,
    agent: str,
    python: str | Path,
    bench_py: str | Path,
    task: str,
    logs: Path,
    switches_file: Path,
    judge,
    convert,
    stable_dir: Path | str | None = None,
    candidate_env: Path | str | None = None,
):
    sanitize_root_path()
    snaps = stable_snapshots(stable_dir)
    report: dict = {"rule": "final-stable/1", "stable_snapshots": [str(d) for d, _ in snaps]}
    try:
        if not snaps:
            report["outcome"] = "no stable snapshot: the stopped submission is judged"
            return None
        stopped = stopped_identity(agent, python, bench_py, task, switches_file, candidate_env)
        snap, meta = snaps[0]
        report["stopped"] = {"digest": stopped[0], "environment": stopped[1], "env_digest": stopped[2]}
        if snapshot_identity(meta) == stopped:
            report["outcome"] = "the stopped submission is the newest stable snapshot %s" % snap
            return None
        report["judged"] = {
            "snapshot": str(snap),
            "record": meta.get("record"),
            "finished": meta.get("finished"),
            "digest": meta.get("source_digest"),
            "environment": dict(meta.get("environment") or {}),
            "env_digest": meta.get("env_digest"),
            "differs_in": [
                k for k, a, b in zip(("tree", "switches", "candidate environment"), stopped, snapshot_identity(meta)) if a != b
            ],
        }
        Path(SCRATCH_BASE).mkdir(parents=True, exist_ok=True)
        scratch = Path(tempfile.mkdtemp(prefix="final-stable-", dir=SCRATCH_BASE))
        os.chown(scratch, *agent_ids(agent))
        try:
            check, rc = judge_snapshot(
                snap,
                meta,
                agent=agent,
                task=task,
                logs=logs,
                scratch=scratch,
                judge=judge,
                candidate_env=Path(candidate_env or CANDIDATE_ENV),
                report=report["judged"],
            )
        finally:
            shutil.rmtree(scratch, ignore_errors=True)
        reward = dict(convert(check, rc), final_stable=1.0)
        report["outcome"] = "the newest stable snapshot was judged; later unchecked changes were discarded"
        report["result"] = reward
        return reward, check
    finally:
        (Path(logs) / "stable.json").write_text(json.dumps(report, indent=1, default=str) + "\n")
