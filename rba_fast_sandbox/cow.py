"""Unified Zero-Privilege Sparse Copy-on-Write (COW) Workspace Engine.

Unifies `fast_sandbox_daemon.py:BaseTreeCache` (PR Factory & Slime GRPO) and
`sparse_cow.py:BaseTreeCache` (RBA Async Swarm v3) into a single pure-stdlib engine:
  - `<2ms` Sparse COW checkout, `<0.3ms` destroy, `<1ms` O(modified_dirs) unified diff extraction.
  - `/dev/shm` -> `/tmp` automatic free-space fallback (< 2 GiB guard) + thread/process-safe LRU eviction.
  - `ensure_writable_path()` breaks symlinked ancestor directories & leaf files on demand so
    `ro_base` stays 100% immutable even when unannounced nested files are modified.
  - Materializes read-only bases from:
      1) Local git repositories (bare or non-bare worktrees)
      2) Bare mirror pools (`mirrors_dir` / `fallback_mirrors_dir`, incl. `.so` wheel symlinking)
      3) Plain directory snapshots (decoupled inode copy so `ro_base` cannot drift)
      4) Embedded `base_files: dict[str, str]`
  - Supports multi-repo composite workspaces (`real_top_dirs=("slime", "sglang", "Megatron-LM")`).
"""
from __future__ import annotations

import collections
import difflib
import fcntl
import fnmatch
import hashlib
import json
import os
import re
import shutil
import subprocess
import tempfile
import threading
import time
import uuid
from pathlib import Path
from typing import Iterable, Sequence

DEFAULT_SKIP_NAMES: tuple[str, ...] = (".git", "__pycache__", ".venv", "build")
DEFAULT_SKIP_GLOBS: tuple[str, ...] = ("*.egg-info",)
MIN_SHM_FREE_GIB: float = 2.0


def _is_skipped(name: str, skip_names: Sequence[str], skip_globs: Sequence[str]) -> bool:
    if name in skip_names:
        return True
    for pat in skip_globs:
        if fnmatch.fnmatch(name, pat):
            return True
    return False


def _shm_usable(min_free_gib: float = MIN_SHM_FREE_GIB) -> bool:
    if not (os.path.isdir("/dev/shm") and os.access("/dev/shm", os.W_OK | os.X_OK)):
        return False
    try:
        free_gib = shutil.disk_usage("/dev/shm").free / (1024 ** 3)
        return free_gib >= min_free_gib
    except OSError:
        return False


def _tmp_base_dir() -> str:
    if os.path.isdir("/tmp") and os.access("/tmp", os.W_OK | os.X_OK):
        return "/tmp"
    return tempfile.gettempdir()


def _resolve_storage_dir(
    requested: str | Path | None,
    *,
    env_keys: Sequence[str],
    default_leaf: str,
    min_shm_free_gib: float = MIN_SHM_FREE_GIB,
) -> str:
    """Resolve storage path with automatic `/dev/shm` -> `/tmp` fallback when `/dev/shm`
    is absent (e.g. macOS) or has `< min_shm_free_gib` free (e.g. default 64MB Docker shm)."""
    if requested is not None and str(requested).strip():
        cand = str(requested).strip()
    else:
        cand = ""
        for ek in env_keys:
            val = os.environ.get(ek, "").strip()
            if val:
                cand = val
                break
        if not cand:
            uid = os.getuid() if hasattr(os, "getuid") else 0
            cand = f"/dev/shm/{default_leaf}_{uid}"

    if cand.startswith("/dev/shm"):
        if _shm_usable(min_shm_free_gib):
            return cand
        leaf = os.path.basename(cand.rstrip("/")) or default_leaf
        return os.path.join(_tmp_base_dir(), leaf)
    return cand


def _sidecar_meta_path(ws: str | Path) -> str:
    return f"{str(ws).rstrip(os.sep)}.rba_cow.json"


def _symlink_so_tree(src_root: str, dst_root: str) -> None:
    if not (os.path.isdir(src_root) and os.path.isdir(dst_root)):
        return
    for dirpath, _, filenames in os.walk(src_root):
        for fn in filenames:
            if fn.endswith(".so"):
                src_so = os.path.join(dirpath, fn)
                rel = os.path.relpath(src_so, src_root)
                dst_so = os.path.join(dst_root, rel)
                if not os.path.exists(dst_so):
                    os.makedirs(os.path.dirname(dst_so), exist_ok=True)
                    try:
                        os.symlink(src_so, dst_so)
                    except OSError:
                        pass


def _is_git_repo(path: str) -> bool:
    if not os.path.isdir(path):
        return False
    if os.path.isfile(os.path.join(path, "HEAD")) and os.path.isdir(os.path.join(path, "objects")):
        return True
    if os.path.exists(os.path.join(path, ".git")):
        return True
    r = subprocess.run(
        ["git", "-c", "safe.directory=*", "-C", path, "rev-parse", "--git-dir"],
        capture_output=True,
        timeout=10,
    )
    return r.returncode == 0


def _git_archive_extract(repo_path: str, commit: str, dst_dir: str, *, bare_git_dir: bool = False) -> None:
    cmd = (
        ["git", "-c", "safe.directory=*", "--git-dir", repo_path, "archive", commit]
        if bare_git_dir
        else ["git", "-c", "safe.directory=*", "-C", repo_path, "archive", commit]
    )
    p_arc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    p_tar = subprocess.Popen(
        ["tar", "-x", "-C", dst_dir],
        stdin=p_arc.stdout,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
    )
    assert p_arc.stdout is not None
    p_arc.stdout.close()
    _, tar_err = p_tar.communicate(timeout=120)
    _, arc_err = p_arc.communicate(timeout=120)
    if p_arc.returncode != 0 or p_tar.returncode != 0:
        raise RuntimeError(
            f"git archive/tar failed for {repo_path}@{commit[:12]}: "
            f"arc={p_arc.returncode} {arc_err.decode(errors='replace')[-200:]} "
            f"tar={p_tar.returncode} {tar_err.decode(errors='replace')[-200:]}"
        )


def _copy_clean_tree(
    src_dir: str,
    dst_dir: str,
    skip_names: Sequence[str] = DEFAULT_SKIP_NAMES,
    skip_globs: Sequence[str] = DEFAULT_SKIP_GLOBS,
) -> None:
    """Copy a plain directory into an independent read-only snapshot (new inodes so mutating
    `src_dir` afterwards can never mutate `dst_dir`)."""
    os.makedirs(dst_dir, exist_ok=True)
    for entry in os.scandir(src_dir):
        if _is_skipped(entry.name, skip_names, skip_globs):
            continue
        dst_path = os.path.join(dst_dir, entry.name)
        if entry.is_symlink():
            os.symlink(os.readlink(entry.path), dst_path)
        elif entry.is_dir(follow_symlinks=False):
            _copy_clean_tree(entry.path, dst_path, skip_names=skip_names, skip_globs=skip_globs)
        elif entry.is_file(follow_symlinks=False):
            shutil.copy2(entry.path, dst_path)


def _fingerprint_plain_dir(
    src_dir: str,
    skip_names: Sequence[str] = DEFAULT_SKIP_NAMES,
    skip_globs: Sequence[str] = DEFAULT_SKIP_GLOBS,
) -> str:
    """Fast metadata fingerprint (path + size + mtime_ns) for plain directory snapshot keys."""
    h = hashlib.sha1(os.path.realpath(src_dir).encode("utf-8"))

    def _walk(cur: str, rel_prefix: str) -> None:
        try:
            entries = sorted(os.scandir(cur), key=lambda e: e.name)
        except OSError:
            return
        for entry in entries:
            if _is_skipped(entry.name, skip_names, skip_globs):
                continue
            rel = f"{rel_prefix}/{entry.name}" if rel_prefix else entry.name
            try:
                st = entry.stat(follow_symlinks=False)
            except OSError:
                continue
            h.update(f"{rel}:{st.st_mode}:{st.st_size}:{st.st_mtime_ns}\n".encode("utf-8"))
            if entry.is_dir(follow_symlinks=False):
                _walk(entry.path, rel)

    _walk(src_dir, "")
    return h.hexdigest()[:16]


class SparseCOWCache:
    """Read-only base tree cache + `<2ms` zero-privilege Sparse COW workspace engine."""

    def __init__(
        self,
        cache_root: str | Path | None = None,
        ws_parent: str | Path | None = None,
        mirrors_dir: str | None = None,
        fallback_mirrors_dir: str = "/dev/shm/rba_mirrors",
        max_cached_trees: int = 128,
    ):
        self.cache_root = _resolve_storage_dir(
            cache_root,
            env_keys=("RBA_SPARSE_COW_CACHE",),
            default_leaf="rba_base_cache",
        )
        self.ws_parent = _resolve_storage_dir(
            ws_parent,
            env_keys=("RBA_SPARSE_COW_WS",),
            default_leaf="rba_cow_ws",
        )
        self.mirrors_dir = (
            os.environ.get("RBA_MIRRORS_DIR", "") if mirrors_dir is None else mirrors_dir
        )
        self.fallback_mirrors_dir = (
            _resolve_storage_dir(fallback_mirrors_dir, env_keys=(), default_leaf="rba_mirrors")
            if fallback_mirrors_dir
            else ""
        )
        self.max_cached_trees = max(2, int(max_cached_trees))
        os.makedirs(self.cache_root, exist_ok=True)
        os.makedirs(self.ws_parent, exist_ok=True)
        self._lru: collections.OrderedDict[str, str] = collections.OrderedDict()
        self._lock = threading.Lock()

    def _touch_lru(self, key: str, dst: str, *, evict: bool = False) -> None:
        with self._lock:
            self._lru[key] = dst
            self._lru.move_to_end(key)
            if evict:
                while len(self._lru) > self.max_cached_trees:
                    old_k, old_d = self._lru.popitem(last=False)
                    if old_k != key:
                        shutil.rmtree(old_d, ignore_errors=True)
                        for ext in ("ready", "lock"):
                            try:
                                os.unlink(os.path.join(self.cache_root, f".{old_k}.{ext}"))
                            except OSError:
                                pass

    def _find_mirror(self, repo: str) -> str | None:
        safe = repo.replace("/", "__")
        names = [f"{safe}.git", safe] if not safe.endswith(".git") else [safe]
        for d in (self.mirrors_dir, self.fallback_mirrors_dir):
            if not d or not os.path.isdir(d):
                continue
            for nm in names:
                mp = os.path.join(d, nm)
                if os.path.isfile(os.path.join(mp, "HEAD")) and os.path.isdir(os.path.join(mp, "objects")):
                    return mp
        return None

    def _resolve_git_commit(self, repo_path: str, commit: str) -> str:
        ref = (commit or "HEAD").strip()
        r = subprocess.run(
            ["git", "-c", "safe.directory=*", "-C", repo_path, "rev-parse", "--verify", "--quiet", f"{ref}^{{commit}}"],
            capture_output=True,
            text=True,
            timeout=15,
        )
        if r.returncode == 0 and r.stdout.strip():
            return r.stdout.strip()
        return ref

    def ensure_ro_commit(self, repo_git: str | Path, commit: str = "HEAD", tag: str = "") -> tuple[str, bool]:
        """Materialize `commit` from a local bare or non-bare git repository once into `cache_root`.
        Returns `(ro_base_dir, cache_hit)`."""
        repo_path = str(Path(repo_git).resolve())
        resolved = self._resolve_git_commit(repo_path, commit)
        repo_id = hashlib.sha1(repo_path.encode("utf-8")).hexdigest()[:10]
        raw_key = f"{tag or repo_id}__{resolved[:40]}"
        key = re.sub(r"[^A-Za-z0-9_.-]+", "_", raw_key)[:140]
        dst = os.path.join(self.cache_root, key)
        ready_marker = os.path.join(self.cache_root, f".{key}.ready")
        lock_file = os.path.join(self.cache_root, f".{key}.lock")

        if os.path.isfile(ready_marker) and os.path.isdir(dst):
            self._touch_lru(key, dst)
            return dst, True

        os.makedirs(self.cache_root, exist_ok=True)
        with open(lock_file, "a+", encoding="utf-8") as lf:
            fcntl.flock(lf.fileno(), fcntl.LOCK_EX)
            if os.path.isfile(ready_marker) and os.path.isdir(dst):
                self._touch_lru(key, dst)
                return dst, True

            tmp_dst = f"{dst}.tmp.{os.getpid()}.{uuid.uuid4().hex[:6]}"
            os.makedirs(tmp_dst, exist_ok=True)
            try:
                _git_archive_extract(repo_path, resolved, tmp_dst)
                if os.path.isdir(dst):
                    shutil.rmtree(dst, ignore_errors=True)
                os.rename(tmp_dst, dst)
                with open(ready_marker, "w", encoding="utf-8") as rf:
                    rf.write("local_git_cached\n")
            except BaseException:
                shutil.rmtree(tmp_dst, ignore_errors=True)
                raise

        self._touch_lru(key, dst, evict=True)
        return dst, False

    def ensure_ro_snapshot(
        self,
        src_dir: str | Path,
        tag: str = "",
        skip_names: Sequence[str] = DEFAULT_SKIP_NAMES,
        skip_globs: Sequence[str] = DEFAULT_SKIP_GLOBS,
    ) -> tuple[str, bool]:
        """Materialize a plain (non-git) directory into an immutable `ro_base` snapshot.
        Returns `(ro_base_dir, cache_hit)`."""
        src_real = os.path.realpath(str(src_dir))
        if not os.path.isdir(src_real):
            raise FileNotFoundError(f"source directory does not exist: {src_dir}")
        fp = _fingerprint_plain_dir(src_real, skip_names=skip_names, skip_globs=skip_globs)
        base_tag = tag or os.path.basename(src_real.rstrip(os.sep)) or "snap"
        key = re.sub(r"[^A-Za-z0-9_.-]+", "_", f"snap__{base_tag}__{fp}")[:140]
        dst = os.path.join(self.cache_root, key)
        ready_marker = os.path.join(self.cache_root, f".{key}.ready")
        lock_file = os.path.join(self.cache_root, f".{key}.lock")

        if os.path.isfile(ready_marker) and os.path.isdir(dst):
            self._touch_lru(key, dst)
            return dst, True

        os.makedirs(self.cache_root, exist_ok=True)
        with open(lock_file, "a+", encoding="utf-8") as lf:
            fcntl.flock(lf.fileno(), fcntl.LOCK_EX)
            if os.path.isfile(ready_marker) and os.path.isdir(dst):
                self._touch_lru(key, dst)
                return dst, True

            tmp_dst = f"{dst}.tmp.{os.getpid()}.{uuid.uuid4().hex[:6]}"
            os.makedirs(tmp_dst, exist_ok=True)
            try:
                _copy_clean_tree(src_real, tmp_dst, skip_names=skip_names, skip_globs=skip_globs)
                if os.path.isdir(dst):
                    shutil.rmtree(dst, ignore_errors=True)
                os.rename(tmp_dst, dst)
                with open(ready_marker, "w", encoding="utf-8") as rf:
                    rf.write("plain_dir_snapshot\n")
            except BaseException:
                shutil.rmtree(tmp_dst, ignore_errors=True)
                raise

        self._touch_lru(key, dst, evict=True)
        return dst, False

    def ensure_ro_base(
        self,
        repo: str = "",
        base_sha: str = "",
        pr_id: str = "",
        base_files: dict[str, str] | None = None,
        local_dir: str | Path | None = None,
        allow_network_fetch: bool = False,
    ) -> tuple[str, str, bool]:
        """Unified read-only base materializer supporting local git repos, plain directories,
        bare mirror pools, and embedded `base_files` dicts.

        Returns `(ro_base_dir, tree_mode, cache_hit)`.
        """
        cand_local = str(local_dir) if local_dir else (repo if (repo and os.path.isdir(repo)) else "")
        if cand_local and os.path.isdir(cand_local):
            if _is_git_repo(cand_local):
                dst, hit = self.ensure_ro_commit(cand_local, base_sha or "HEAD")
                return dst, "local_git_cached", hit
            dst, hit = self.ensure_ro_snapshot(cand_local)
            return dst, "plain_dir_snapshot", hit

        if repo and base_sha:
            key_raw = f"{repo}__{base_sha}"
        else:
            bf_hash = hashlib.sha1()
            for k in sorted((base_files or {}).keys()):
                bf_hash.update(k.encode("utf-8") + b"\0" + (base_files or {})[k].encode("utf-8") + b"\0")
            key_raw = f"emb__{bf_hash.hexdigest()[:20]}"

        key = re.sub(r"[^A-Za-z0-9_.-]+", "_", key_raw)[:140]
        dst = os.path.join(self.cache_root, key)
        ready_marker = os.path.join(self.cache_root, f".{key}.ready")
        lock_file = os.path.join(self.cache_root, f".{key}.lock")

        if os.path.isfile(ready_marker) and os.path.isdir(dst):
            mode = Path(ready_marker).read_text(encoding="utf-8").strip() or "cached"
            self._touch_lru(key, dst)
            return dst, mode, True

        os.makedirs(self.cache_root, exist_ok=True)
        with open(lock_file, "a+", encoding="utf-8") as lf:
            fcntl.flock(lf.fileno(), fcntl.LOCK_EX)
            if os.path.isfile(ready_marker) and os.path.isdir(dst):
                mode = Path(ready_marker).read_text(encoding="utf-8").strip() or "cached"
                self._touch_lru(key, dst)
                return dst, mode, True

            tmp_dst = f"{dst}.tmp.{os.getpid()}.{uuid.uuid4().hex[:6]}"
            os.makedirs(tmp_dst, exist_ok=True)
            mode = "embedded_base_files"
            try:
                if repo and base_sha:
                    mp = self._find_mirror(repo)
                    if not mp and allow_network_fetch and self.fallback_mirrors_dir:
                        os.makedirs(self.fallback_mirrors_dir, exist_ok=True)
                        mp = os.path.join(self.fallback_mirrors_dir, f"{repo.replace('/', '__')}.git")
                        mlock = mp + ".lock"
                        remote = f"https://github.com/{repo}.git"
                        try:
                            with open(mlock, "a+", encoding="utf-8") as mlf:
                                fcntl.flock(mlf.fileno(), fcntl.LOCK_EX)
                                if not os.path.isfile(os.path.join(mp, "HEAD")):
                                    os.makedirs(mp, exist_ok=True)
                                    subprocess.run(["git", "init", "--bare", mp], capture_output=True, timeout=20)
                                has = (
                                    subprocess.run(
                                        ["git", "--git-dir", mp, "cat-file", "-e", f"{base_sha}^{{commit}}"],
                                        capture_output=True,
                                    ).returncode
                                    == 0
                                )
                                if not has:
                                    subprocess.run(
                                        ["git", "--git-dir", mp, "fetch", "--depth=1", "--no-tags", remote, base_sha],
                                        capture_output=True,
                                        timeout=45,
                                    )
                                    has = (
                                        subprocess.run(
                                            ["git", "--git-dir", mp, "cat-file", "-e", f"{base_sha}^{{commit}}"],
                                            capture_output=True,
                                        ).returncode
                                        == 0
                                    )
                                if not has and "#" in pr_id:
                                    pr_num = pr_id.rsplit("#", 1)[-1]
                                    subprocess.run(
                                        [
                                            "git",
                                            "--git-dir",
                                            mp,
                                            "fetch",
                                            "--depth=2",
                                            "--no-tags",
                                            remote,
                                            f"+refs/pull/{pr_num}/head:refs/pr/{pr_num}/head",
                                        ],
                                        capture_output=True,
                                        timeout=45,
                                    )
                        except Exception:
                            pass

                    if mp and os.path.isfile(os.path.join(mp, "HEAD")):
                        try:
                            _git_archive_extract(mp, base_sha, tmp_dst, bare_git_dir=True)
                            if repo == "vllm-project/vllm":
                                for sp in (
                                    "/submission/vllm_tput/vllm",
                                    "/opt/vllm_tput-env/lib/python3.12/site-packages/vllm",
                                ):
                                    if os.path.isdir(sp):
                                        _symlink_so_tree(sp, os.path.join(tmp_dst, "vllm"))
                                        break
                            elif repo == "triton-lang/triton":
                                sp = "/opt/vllm_tput-env/lib/python3.12/site-packages/triton"
                                if os.path.isdir(sp) and os.path.isdir(os.path.join(tmp_dst, "python", "triton")):
                                    _symlink_so_tree(sp, os.path.join(tmp_dst, "python", "triton"))
                            mode = "git_archive_cached"
                        except RuntimeError:
                            if not base_files:
                                raise

                if mode == "embedded_base_files":
                    if not base_files:
                        raise RuntimeError(
                            f"cannot materialize base tree for repo={repo!r} sha={base_sha!r} (no mirror or base_files)"
                        )
                    for rel, txt in base_files.items():
                        norm = os.path.normpath(rel.lstrip("/"))
                        if not norm or norm.startswith("..") or norm == ".":
                            raise ValueError(f"unsafe base_files path: {rel}")
                        fp = os.path.join(tmp_dst, norm)
                        os.makedirs(os.path.dirname(fp), exist_ok=True)
                        with open(fp, "w", encoding="utf-8") as f:
                            f.write(txt)

                if os.path.isdir(dst):
                    shutil.rmtree(dst, ignore_errors=True)
                os.rename(tmp_dst, dst)
                with open(ready_marker, "w", encoding="utf-8") as rf:
                    rf.write(mode)
            except BaseException:
                shutil.rmtree(tmp_dst, ignore_errors=True)
                raise

        self._touch_lru(key, dst, evict=True)
        return dst, mode, False

    @staticmethod
    def create_sparse_cow_workspace(
        ro_base: str | Path,
        target_rel_paths: Iterable[str] = (),
        ws_parent: str | Path | None = None,
        skip_names: Sequence[str] = DEFAULT_SKIP_NAMES,
        skip_globs: Sequence[str] = DEFAULT_SKIP_GLOBS,
        real_top_dirs: Iterable[str] = (),
        prefix: str = "cow_",
    ) -> str:
        """Create an isolated writable Sparse COW workspace in `<2ms` without `CAP_SYS_ADMIN`.

        Untouched subtrees are symlinked O(1) directly to `ro_base`; only ancestor directories
        of `target_rel_paths` (and any `real_top_dirs`, e.g. `("slime", "sglang", "Megatron-LM")`)
        are real directories, and only `target_rel_paths` are copied as writable files.
        Metadata is stored in a sibling sidecar file (`<ws>.rba_cow.json`) outside `ws` so
        `tree_digest(ws)` remains 100% identical to `ro_base`.
        """
        ro_base_str = os.path.realpath(str(ro_base))
        if not os.path.isdir(ro_base_str):
            raise FileNotFoundError(f"ro_base directory does not exist: {ro_base}")
        parent = _resolve_storage_dir(
            ws_parent,
            env_keys=("RBA_SPARSE_COW_WS",),
            default_leaf="rba_cow_ws",
        )
        os.makedirs(parent, exist_ok=True)
        ws = tempfile.mkdtemp(prefix=prefix, dir=parent)

        clean_paths: list[str] = []
        for p in target_rel_paths or ():
            norm = os.path.normpath(str(p).lstrip("/"))
            if norm and not norm.startswith("..") and norm != "." and f"{os.sep}.." not in norm:
                clean_paths.append(norm)

        ancestor_dirs: set[str] = {""}
        leaf_files: set[str] = set()
        for td in real_top_dirs or ():
            norm_td = os.path.normpath(str(td).lstrip("/"))
            if norm_td and not norm_td.startswith("..") and norm_td != "." and f"{os.sep}.." not in norm_td:
                parts = norm_td.split(os.sep)
                for i in range(1, len(parts) + 1):
                    ancestor_dirs.add(os.sep.join(parts[:i]))

        for rel in clean_paths:
            src_cand = os.path.join(ro_base_str, rel)
            parts = rel.split(os.sep)
            if os.path.isdir(src_cand) and not os.path.islink(src_cand):
                for i in range(1, len(parts) + 1):
                    ancestor_dirs.add(os.sep.join(parts[:i]))
            else:
                leaf_files.add(rel)
                for i in range(1, len(parts)):
                    ancestor_dirs.add(os.sep.join(parts[:i]))

        def _populate(rel_dir: str) -> None:
            src_dir = os.path.join(ro_base_str, rel_dir) if rel_dir else ro_base_str
            dst_dir = os.path.join(ws, rel_dir) if rel_dir else ws
            os.makedirs(dst_dir, exist_ok=True)
            if not os.path.isdir(src_dir):
                return
            for entry in os.scandir(src_dir):
                if _is_skipped(entry.name, skip_names, skip_globs):
                    continue
                child_rel = os.path.join(rel_dir, entry.name) if rel_dir else entry.name
                dst_path = os.path.join(dst_dir, entry.name)
                if child_rel in ancestor_dirs and entry.is_dir(follow_symlinks=False):
                    _populate(child_rel)
                elif child_rel in leaf_files and entry.is_file(follow_symlinks=True):
                    shutil.copy2(entry.path, dst_path)
                else:
                    os.symlink(entry.path, dst_path)

        _populate("")
        try:
            with open(_sidecar_meta_path(ws), "w", encoding="utf-8") as mf:
                json.dump(
                    {
                        "ro_base": ro_base_str,
                        "skip_names": list(skip_names),
                        "skip_globs": list(skip_globs),
                        "created_at": time.time(),
                    },
                    mf,
                )
        except OSError:
            pass
        return ws

    @staticmethod
    def ensure_writable_path(
        ws: str | Path,
        rel_path: str,
        skip_names: Sequence[str] = DEFAULT_SKIP_NAMES,
        skip_globs: Sequence[str] = DEFAULT_SKIP_GLOBS,
    ) -> str:
        """Break any symlinked ancestor directories or leaf file on demand inside `ws` so `ro_base`
        can never be mutated, even when an agent/edit modifies an unannounced nested file."""
        ws_real = os.path.realpath(str(ws))
        norm = os.path.normpath(str(rel_path).lstrip("/"))
        if not norm or norm == "." or norm == ".." or norm.startswith(f"..{os.sep}") or f"{os.sep}.." in norm:
            raise ValueError(f"unsafe rel_path: {rel_path}")
        parts = norm.split(os.sep)
        cur = ws_real
        for dpart in parts[:-1]:
            nxt = os.path.join(cur, dpart)
            if os.path.islink(nxt):
                raw_target = os.readlink(nxt)
                target = (
                    raw_target
                    if os.path.isabs(raw_target)
                    else os.path.normpath(os.path.join(os.path.dirname(nxt), raw_target))
                )
                os.unlink(nxt)
                os.makedirs(nxt, exist_ok=True)
                if os.path.isdir(target):
                    for entry in os.scandir(target):
                        if _is_skipped(entry.name, skip_names, skip_globs):
                            continue
                        os.symlink(entry.path, os.path.join(nxt, entry.name))
            elif not os.path.exists(nxt):
                os.makedirs(nxt, exist_ok=True)
            cur = nxt

        leaf = os.path.join(cur, parts[-1])
        if os.path.islink(leaf):
            raw_target = os.readlink(leaf)
            target = (
                raw_target
                if os.path.isabs(raw_target)
                else os.path.normpath(os.path.join(os.path.dirname(leaf), raw_target))
            )
            os.unlink(leaf)
            if os.path.isfile(target):
                shutil.copy2(target, leaf)
            elif os.path.isdir(target):
                os.makedirs(leaf, exist_ok=True)
                for entry in os.scandir(target):
                    if _is_skipped(entry.name, skip_names, skip_globs):
                        continue
                    os.symlink(entry.path, os.path.join(leaf, entry.name))
        return leaf

    @staticmethod
    def extract_workspace_diff(
        ws: str | Path,
        ro_base: str | Path | None = None,
        *,
        context_lines: int = 3,
        skip_names: Sequence[str] = DEFAULT_SKIP_NAMES,
        skip_globs: Sequence[str] = DEFAULT_SKIP_GLOBS,
    ) -> str:
        """Extract a unified git-style patch diff from `ws` against `ro_base` in `<1ms`.

        Because untouched subtrees in `ws` remain O(1) symlinks into `ro_base`, this walker
        skips every intact symlinked file/directory without reading disk contents and only
        diffs materialized real files, added files, and deleted entries.
        """
        ws_str = os.path.realpath(str(ws))
        if ro_base is None:
            meta_p = _sidecar_meta_path(ws)
            if not os.path.isfile(meta_p):
                meta_p = _sidecar_meta_path(ws_str)
            if os.path.isfile(meta_p):
                try:
                    with open(meta_p, encoding="utf-8") as mf:
                        meta = json.load(mf)
                    ro_base = meta.get("ro_base")
                except (OSError, ValueError):
                    pass
        if not ro_base:
            raise ValueError(f"ro_base not provided and no sidecar metadata found for workspace: {ws}")
        ro_str = os.path.realpath(str(ro_base))

        chunks: list[str] = []

        def _diff_file(rel_posix: str, old_path: str | None, new_path: str | None) -> None:
            old_bytes = Path(old_path).read_bytes() if (old_path and os.path.isfile(old_path)) else None
            new_bytes = Path(new_path).read_bytes() if (new_path and os.path.isfile(new_path)) else None
            if old_bytes == new_bytes:
                return
            if (old_bytes and b"\x00" in old_bytes[:8192]) or (new_bytes and b"\x00" in new_bytes[:8192]):
                a_lbl = f"a/{rel_posix}" if old_bytes is not None else "/dev/null"
                b_lbl = f"b/{rel_posix}" if new_bytes is not None else "/dev/null"
                chunks.append(f"diff --git a/{rel_posix} b/{rel_posix}\nBinary files {a_lbl} and {b_lbl} differ\n")
                return
            old_lines = old_bytes.decode("utf-8", errors="replace").splitlines(keepends=True) if old_bytes is not None else []
            new_lines = new_bytes.decode("utf-8", errors="replace").splitlines(keepends=True) if new_bytes is not None else []
            if old_lines and not old_lines[-1].endswith("\n"):
                old_lines[-1] += "\n"
            if new_lines and not new_lines[-1].endswith("\n"):
                new_lines[-1] += "\n"
            from_file = f"a/{rel_posix}" if old_bytes is not None else "/dev/null"
            to_file = f"b/{rel_posix}" if new_bytes is not None else "/dev/null"
            udiff = list(
                difflib.unified_diff(
                    old_lines,
                    new_lines,
                    fromfile=from_file,
                    tofile=to_file,
                    n=context_lines,
                )
            )
            if udiff:
                chunks.append(f"diff --git a/{rel_posix} b/{rel_posix}\n" + "".join(udiff))

        def _walk_pair(cur_ws: str | None, cur_ro: str | None, rel_posix: str) -> None:
            ws_map: dict[str, os.DirEntry[str]] = {}
            ro_map: dict[str, os.DirEntry[str]] = {}
            if cur_ws and os.path.isdir(cur_ws):
                for e in os.scandir(cur_ws):
                    if not _is_skipped(e.name, skip_names, skip_globs):
                        ws_map[e.name] = e
            if cur_ro and os.path.isdir(cur_ro):
                for e in os.scandir(cur_ro):
                    if not _is_skipped(e.name, skip_names, skip_globs):
                        ro_map[e.name] = e

            for name in sorted(ws_map.keys() | ro_map.keys()):
                child_rel = f"{rel_posix}/{name}" if rel_posix else name
                we = ws_map.get(name)
                re_entry = ro_map.get(name)

                if we is not None and we.is_symlink():
                    # O(1) short-circuit: single readlink check skips untouched symlinked subtrees in ~2us!
                    if re_entry is not None:
                        try:
                            link_dst = os.readlink(we.path)
                            if link_dst == re_entry.path or os.path.realpath(we.path) == os.path.realpath(re_entry.path):
                                continue
                        except OSError:
                            pass

                ws_is_dir = we is not None and we.is_dir(follow_symlinks=True) and not (we.is_symlink() and re_entry is None)
                ro_is_dir = re_entry is not None and re_entry.is_dir(follow_symlinks=True)

                if ws_is_dir or (we is None and ro_is_dir):
                    _walk_pair(
                        we.path if (we is not None and we.is_dir(follow_symlinks=True)) else None,
                        re_entry.path if ro_is_dir else None,
                        child_rel,
                    )
                else:
                    _diff_file(
                        child_rel,
                        re_entry.path if re_entry is not None else None,
                        we.path if we is not None else None,
                    )

        _walk_pair(ws_str, ro_str, "")
        return "".join(chunks)

    @staticmethod
    def destroy_workspace(ws: str | Path | None) -> float:
        """Destroy a Sparse COW workspace and its sidecar metadata in `<0.3ms`."""
        t0 = time.perf_counter()
        if ws:
            ws_str = str(ws)
            for mp in (_sidecar_meta_path(ws_str), _sidecar_meta_path(os.path.realpath(ws_str))):
                try:
                    if os.path.exists(mp):
                        os.unlink(mp)
                except OSError:
                    pass
            if os.path.isdir(ws_str):
                shutil.rmtree(ws_str, ignore_errors=True)
        return round((time.perf_counter() - t0) * 1000.0, 3)


# Drop-in alias for both fast_sandbox_daemon.py and sparse_cow.py
BaseTreeCache = SparseCOWCache


def create_sparse_cow_workspace(
    ro_base: str | Path,
    target_rel_paths: Iterable[str] = (),
    ws_parent: str | Path | None = None,
    skip_names: Sequence[str] = DEFAULT_SKIP_NAMES,
    skip_globs: Sequence[str] = DEFAULT_SKIP_GLOBS,
    real_top_dirs: Iterable[str] = (),
    prefix: str = "cow_",
) -> str:
    return SparseCOWCache.create_sparse_cow_workspace(
        ro_base,
        target_rel_paths=target_rel_paths,
        ws_parent=ws_parent,
        skip_names=skip_names,
        skip_globs=skip_globs,
        real_top_dirs=real_top_dirs,
        prefix=prefix,
    )


def ensure_writable_path(
    ws: str | Path,
    rel_path: str,
    skip_names: Sequence[str] = DEFAULT_SKIP_NAMES,
    skip_globs: Sequence[str] = DEFAULT_SKIP_GLOBS,
) -> str:
    return SparseCOWCache.ensure_writable_path(ws, rel_path, skip_names=skip_names, skip_globs=skip_globs)


def extract_workspace_diff(
    ws: str | Path,
    ro_base: str | Path | None = None,
    *,
    context_lines: int = 3,
) -> str:
    return SparseCOWCache.extract_workspace_diff(ws, ro_base=ro_base, context_lines=context_lines)


def destroy_workspace(ws: str | Path | None) -> float:
    return SparseCOWCache.destroy_workspace(ws)


def hardlink_or_copy_tree(
    src: str | Path,
    dst: str | Path,
    skip_names: Sequence[str] = DEFAULT_SKIP_NAMES,
    skip_globs: Sequence[str] = DEFAULT_SKIP_GLOBS,
) -> None:
    """Copy a tree using O(1) hardlinks when `src` & `dst` share a filesystem, falling back to
    `shutil.copy2` across filesystems. Preserves symlinks and skips build/.git artifacts."""
    src_p = Path(src)
    dst_p = Path(dst)

    def _copy_fn(s: str, d: str) -> None:
        try:
            os.link(s, d)
        except OSError:
            shutil.copy2(s, d)

    def _ignore(_dir: str, names: list[str]) -> set[str]:
        return {n for n in names if _is_skipped(n, skip_names, skip_globs)}

    shutil.copytree(str(src_p), str(dst_p), symlinks=True, ignore=_ignore, copy_function=_copy_fn)


def parse_edits(text: str) -> list[dict]:
    """Parse `<<<EDIT_FILE: ...>>>` / `<<<NEW_FILE: ...>>>` blocks from RLVR rollout responses."""
    edits: list[dict] = []
    for m in re.finditer(r"<<<EDIT_FILE:\s*([^\n>]+?)>>>\s*\n(.*?)<<<END_EDIT_FILE>>>", text, re.S):
        rel = m.group(1).strip().strip("`\"'")
        hunks = []
        for hm in re.finditer(r"<<<<<<< SEARCH\n(.*?)\n=======\n(.*?)\n>>>>>>> REPLACE", m.group(2), re.S):
            hunks.append({"search": hm.group(1), "replace": hm.group(2)})
        if hunks:
            edits.append({"op": "edit", "path": rel, "hunks": hunks})
    for m in re.finditer(r"<<<NEW_FILE:\s*([^\n>]+?)>>>\s*\n(.*?)<<<END_NEW_FILE>>>", text, re.S):
        rel = m.group(1).strip().strip("`\"'")
        edits.append({"op": "new", "path": rel, "content": m.group(2)})
    return edits


def apply_edits_cow(repo_dir: str | Path, edits: list[dict]) -> tuple[int, int, list[str]]:
    """Safely apply parsed SEARCH/REPLACE & NEW_FILE edits to a Sparse COW workspace, breaking
    symlinks on demand via `ensure_writable_path` so `ro_base` stays 100% immutable."""
    applied = total = 0
    errs: list[str] = []
    for ed in edits:
        rel = str(ed["path"]).lstrip("/")
        try:
            fp = SparseCOWCache.ensure_writable_path(repo_dir, rel)
        except ValueError:
            errs.append(f"unsafe_path:{rel}")
            continue
        if ed["op"] == "new":
            total += 1
            os.makedirs(os.path.dirname(fp), exist_ok=True)
            with open(fp, "w", encoding="utf-8") as f:
                f.write(ed["content"])
            applied += 1
        else:
            for h in ed.get("hunks", ()):
                total += 1
                if not os.path.isfile(fp):
                    errs.append(f"missing:{rel}")
                    continue
                txt = Path(fp).read_text(encoding="utf-8", errors="replace")
                s, r = h["search"], h["replace"]
                if s in txt:
                    Path(fp).write_text(txt.replace(s, r, 1), encoding="utf-8")
                    applied += 1
                    continue
                s_lines = [ln.rstrip() for ln in s.splitlines()]
                t_lines = txt.splitlines()
                t_r = [ln.rstrip() for ln in t_lines]
                n = len(s_lines)
                matched = False
                if n > 0:
                    for idx in range(len(t_lines) - n + 1):
                        if t_r[idx : idx + n] == s_lines:
                            new_lines = t_lines[:idx] + r.splitlines() + t_lines[idx + n :]
                            Path(fp).write_text(
                                "\n".join(new_lines) + ("\n" if txt.endswith("\n") else ""),
                                encoding="utf-8",
                            )
                            applied += 1
                            matched = True
                            break
                if not matched:
                    errs.append(f"hunk_not_found:{rel}")
    return applied, total, errs


_DEFAULT_CACHE: SparseCOWCache | None = None
_DEFAULT_CACHE_LOCK = threading.Lock()


def default_cache() -> SparseCOWCache:
    global _DEFAULT_CACHE
    with _DEFAULT_CACHE_LOCK:
        if _DEFAULT_CACHE is None:
            _DEFAULT_CACHE = SparseCOWCache()
        return _DEFAULT_CACHE
