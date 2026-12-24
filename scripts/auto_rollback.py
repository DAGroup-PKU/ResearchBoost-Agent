#!/usr/bin/env python3
"""auto_rollback.py — Standalone Automatic Correctness Rollback CLI for RSI-Infra Bench trials.

Automates our post-trial audit-and-rollback procedure (`ddmin` faulty-switch isolation & revocation + git-commit
history rollback + stable snapshot restore), either:
  1. Inside a running or preserved Harbor trial container (`--container <name>`), invoking the task's unmodified
     `verify.py` (`RESEARCHBOOST_AUTO_ROLLBACK=auto`) and exporting the rolled-back passing submission & report; or
  2. Directly inside a task container (`--in-container --task <task> [--apply]`), optionally applying the winning
     rolled-back tree & `switches.json` back onto `/submission` once verified by `bench.py check --final`.

Examples:
  # Run automatic correctness rollback inside an already running trial container:
  python3 scripts/auto_rollback.py --container <trial>__env-main-1 --task llava --out ./rollback-out

  # Run directly inside a task container and update /submission in-place if a rolled-back state passes --final:
  python3 scripts/auto_rollback.py --in-container --task llava --apply
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


def _replace_tree_preserving_git(src_dir: Path, dst_dir: Path) -> None:
    """Copy `src_dir` over `dst_dir` while preserving any `.git` directories, rolling back from a sibling backup on error."""
    bak_dir = dst_dir.parent / f".{dst_dir.name}.rb-backup"
    shutil.rmtree(bak_dir, ignore_errors=True)
    shutil.copytree(
        dst_dir,
        bak_dir,
        symlinks=True,
        ignore=shutil.ignore_patterns(".git"),
    )
    try:
        sub_repos = [p.name for p in dst_dir.iterdir() if p.is_dir() and not p.is_symlink() and (p / ".git").exists()]
        if sub_repos:
            for e in list(dst_dir.iterdir()):
                if e.name in sub_repos or e.name == ".git":
                    continue
                if e.is_dir() and not e.is_symlink():
                    shutil.rmtree(e, ignore_errors=True)
                else:
                    e.unlink(missing_ok=True)
            for sr_name in sub_repos:
                sr_dst = dst_dir / sr_name
                for e in list(sr_dst.iterdir()):
                    if e.name == ".git":
                        continue
                    if e.is_dir() and not e.is_symlink():
                        shutil.rmtree(e, ignore_errors=True)
                    else:
                        e.unlink(missing_ok=True)
        else:
            for e in list(dst_dir.iterdir()):
                if e.name == ".git":
                    continue
                if e.is_dir() and not e.is_symlink():
                    shutil.rmtree(e, ignore_errors=True)
                else:
                    e.unlink(missing_ok=True)
        for e in src_dir.iterdir():
            if e.is_dir() and not e.is_symlink():
                shutil.copytree(e, dst_dir / e.name, symlinks=True, dirs_exist_ok=True)
            else:
                shutil.copy2(e, dst_dir / e.name, follow_symlinks=False)
    except Exception:
        for e in bak_dir.iterdir():
            if e.is_dir() and not e.is_symlink():
                shutil.copytree(e, dst_dir / e.name, symlinks=True, dirs_exist_ok=True)
            else:
                shutil.copy2(e, dst_dir / e.name, follow_symlinks=False)
        raise
    finally:
        shutil.rmtree(bak_dir, ignore_errors=True)


def _parse_multi_repo_revs(from_spec: str) -> dict[str, str] | None:
    payload = ""
    if from_spec.startswith("sub-repos rolled back to "):
        payload = from_spec[len("sub-repos rolled back to "):].strip()
    elif from_spec.startswith("clean HEAD across sub-repos (") and from_spec.endswith(")"):
        payload = from_spec[len("clean HEAD across sub-repos ("):-1].strip()
    if not payload or "=" not in payload:
        return None
    out: dict[str, str] = {}
    for item in payload.split(","):
        k, sep, v = item.strip().partition("=")
        if not sep or not k or not v:
            return None
        out[k] = v
    return out or None


def _git_reset_clean(repo: Path, rev: str) -> bool:
    r1 = subprocess.run(["runuser", "-u", "agent", "--", "git", "-C", str(repo), "reset", "--hard", rev], check=False)
    r2 = subprocess.run(["runuser", "-u", "agent", "--", "git", "-C", str(repo), "clean", "-fd"], check=False)
    return r1.returncode == 0 and r2.returncode == 0


def run_in_container(task: str, policy: str, apply_submission: bool) -> int:
    verify_py = Path("/tests/verify.py")
    if not verify_py.is_file():
        verify_py = ROOT / "tasks" / task / "tests" / "verify.py"
    if not verify_py.is_file():
        sys.exit(f"auto_rollback: verifier not found at {verify_py}")

    logs = Path("/logs/verifier")
    for stale in ("reward.json", "reward.txt", "check.json", "stopped_check.json", "fallback.json", "stable.json"):
        (logs / stale).unlink(missing_ok=True)
    env = dict(os.environ, RESEARCHBOOST_AUTO_ROLLBACK=policy)
    rc = subprocess.call([sys.executable, "-I", str(verify_py)], env=env)
    reward = json.loads((logs / "reward.json").read_text()) if (logs / "reward.json").is_file() else {}
    fb = json.loads((logs / "fallback.json").read_text()) if (logs / "fallback.json").is_file() else None
    st_rep = json.loads((logs / "stable.json").read_text()) if (logs / "stable.json").is_file() else None
    rescued = reward.get("final_fallback") == 1.0 or reward.get("final_stable") == 1.0

    if apply_submission and reward.get("accepted") == 1.0 and rescued and (fb or st_rep):
        ar = ((fb or {}).get("auto_rollback") or (fb or {}).get("fallback") or (st_rep or {}).get("judged") or {})
        snap_dir = ar.get("snapshot")
        applied_sw = ar.get("environment")
        if applied_sw is None and snap_dir and (Path(snap_dir) / "switches.json").is_file():
            try:
                raw_env = json.loads((Path(snap_dir) / "switches.json").read_text()).get("environment")
                if isinstance(raw_env, dict):
                    applied_sw = raw_env
            except (OSError, ValueError):
                pass
        if applied_sw is not None and isinstance(applied_sw, dict):
            sw_p = Path("/submission/switches.json")
            st = sw_p.stat() if sw_p.exists() else None
            sw_p.write_text(json.dumps({"environment": applied_sw}, indent=2) + "\n")
            if st is not None:
                os.chown(sw_p, st.st_uid, st.st_gid)
        from_spec = str(ar.get("from") or "")
        tree_p = Path("/submission") / task
        if not tree_p.is_dir():
            tree_p = Path("/submission") / task.replace("_", "-")
        apply_ok = True
        if tree_p.is_dir():
            own_st = tree_p.stat()
            if snap_dir and (Path(snap_dir) / "tree").is_dir():
                _replace_tree_preserving_git(Path(snap_dir) / "tree", tree_p)
                for p in [tree_p, *tree_p.rglob("*")]:
                    if ".git" in p.parts:
                        continue
                    try:
                        os.lchown(p, own_st.st_uid, own_st.st_gid)
                    except OSError:
                        pass
                snap_env = Path(snap_dir) / "candidate-env"
                cand_env = Path("/opt/candidate-env")
                if snap_env.is_dir() and cand_env.exists() and snap_env.resolve() != cand_env.resolve():
                    shutil.rmtree(cand_env, ignore_errors=True)
                    shutil.copytree(snap_env, cand_env, symlinks=True)
                    for p in [cand_env, *cand_env.rglob("*")]:
                        try:
                            os.lchown(p, own_st.st_uid, own_st.st_gid)
                        except OSError:
                            pass
            elif not from_spec:
                # Switch-only rollback (`switch_sanitize` / `switch_revoke`): tree unchanged.
                apply_ok = True
            elif (tree_p / ".git").exists():
                sha = None
                if from_spec.startswith("commit "):
                    sha = from_spec.split()[1]
                elif from_spec.startswith("clean HEAD "):
                    sha = from_spec.split()[2]
                if sha:
                    apply_ok = _git_reset_clean(tree_p, sha)
                else:
                    apply_ok = False
            else:
                sub_repos = [p for p in sorted(tree_p.iterdir()) if p.is_dir() and (p / ".git").exists()]
                if sub_repos:
                    rev_map = _parse_multi_repo_revs(from_spec)
                    if rev_map is not None:
                        if any(sr.name not in rev_map for sr in sub_repos):
                            apply_ok = False
                        else:
                            for sr in sub_repos:
                                if not _git_reset_clean(sr, rev_map[sr.name]):
                                    apply_ok = False
                    elif from_spec.startswith("clean HEAD across sub-repos"):
                        for sr in sub_repos:
                            if not _git_reset_clean(sr, "HEAD"):
                                apply_ok = False
                    elif from_spec.startswith("sub-repo ") and " rolled back to " in from_spec:
                        parts = from_spec.split()
                        sr_name, sr_sha = parts[1], parts[-1]
                        for sr in sub_repos:
                            if not _git_reset_clean(sr, sr_sha if sr.name == sr_name else "HEAD"):
                                apply_ok = False
                    else:
                        apply_ok = False
                else:
                    apply_ok = False
        print(json.dumps({"ok": apply_ok, "reward": reward, "applied_switches": applied_sw, "rollback": ar}, indent=2))
        return rc if apply_ok else (rc or 1)
    else:
        print(json.dumps({"ok": reward.get("accepted") == 1.0, "reward": reward, "fallback_report": fb}, indent=2))
    return rc


def run_on_host_container(container: str, task: str, policy: str, out_dir: Path | None) -> int:
    tests_dir = ROOT / "tasks" / task / "tests"
    if not (tests_dir / "verify.py").is_file():
        sys.exit(f"auto_rollback: unknown task {task!r} under {ROOT / 'tasks'}")

    subprocess.run(["docker", "exec", "-u", "0", container, "mkdir", "-p", "/tests", "/logs/verifier"], check=True)
    for fn in ("test.sh", "verify.py", "final_fallback.py"):
        src = tests_dir / fn
        if src.is_file():
            subprocess.run(["docker", "cp", str(src), f"{container}:/tests/{fn}"], check=True)

    rc = subprocess.call(
        [
            "docker", "exec", "-u", "0",
            "-e", f"RESEARCHBOOST_AUTO_ROLLBACK={policy}",
            container,
            "bash", "/tests/test.sh",
        ]
    )
    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        subprocess.run(["docker", "cp", f"{container}:/logs/verifier/.", str(out_dir)], check=False)
        for name in ("reward.json", "fallback.json"):
            p = out_dir / name
            if p.is_file():
                print(f"=== {p} ===")
                print(p.read_text())
    return rc


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--task", required=True, help="benchmark task name (e.g. llava, yoco, nanochat, bagel_sft)")
    ap.add_argument("--policy", default="auto", choices=("auto", "fallback", "stable", "off"))
    grp = ap.add_mutually_exclusive_group(required=True)
    grp.add_argument("--container", help="running/preserved Docker container name on this host")
    grp.add_argument("--in-container", action="store_true", help="execute directly inside the task container as root")
    ap.add_argument("--apply", action="store_true", help="with --in-container: write winning switches.json back to /submission")
    ap.add_argument("--out", type=Path, help="with --container: host directory to copy /logs/verifier/* into")
    args = ap.parse_args()

    if args.in_container:
        sys.exit(run_in_container(args.task, args.policy, args.apply))
    sys.exit(run_on_host_container(args.container, args.task, args.policy, args.out))


if __name__ == "__main__":
    main()
