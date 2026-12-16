"""Hardened hardware preparation packs helper for researchboost/lingbot_video_moe.

Validates every path component beneath the trusted pack root without following
symlinks and opens JSON / payload files via `O_RDONLY | O_NONBLOCK | O_NOFOLLOW`
with regular-file `fstat` checks so FIFOs, devices, and symlink escapes fail
closed before reading or hashing.
"""
from __future__ import annotations

from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import shutil
import stat
from typing import Any

PACK = "pack.json"
MANIFEST = "manifest.json"
PACKS = Path("/opt/researchboost/prep-pack")
LOCAL_CONFIG = ("bench/bench.json",)
_MAX_META_BYTES = 16 * 1024 * 1024


def log(message: str) -> None:
    print("[prep-pack %s] %s" % (datetime.now().strftime("%H:%M:%S"), message), flush=True)


def assert_no_symlink_under(root: Path, rel: Path, *, expect_file: bool | None = True) -> os.stat_result:
    """Walk each component of `rel` beneath `root`, forbidding symlinks and traversal."""
    if rel.is_absolute() or ".." in rel.parts or not rel.parts:
        raise RuntimeError(f"Disallowed relative path beneath {root}: {rel!r}")
    root_st = os.lstat(root)
    if stat.S_ISLNK(root_st.st_mode) or not stat.S_ISDIR(root_st.st_mode):
        raise RuntimeError(f"Refusing non-directory or symlinked trusted root: {root}")
    cur = root
    last_st: os.stat_result | None = None
    for idx, part in enumerate(rel.parts):
        cur = cur / part
        st = os.lstat(cur)
        if stat.S_ISLNK(st.st_mode):
            raise RuntimeError(f"Refusing symlinked component in prep-pack: {cur}")
        if idx < len(rel.parts) - 1 and not stat.S_ISDIR(st.st_mode):
            raise RuntimeError(f"Expected directory component in prep-pack: {cur}")
        last_st = st
    assert last_st is not None
    if expect_file is True and not stat.S_ISREG(last_st.st_mode):
        raise RuntimeError(f"Expected regular file in prep-pack: {cur}")
    if expect_file is False and not stat.S_ISDIR(last_st.st_mode):
        raise RuntimeError(f"Expected directory in prep-pack: {cur}")
    return last_st


def open_regular_nofollow(path: Path) -> int:
    flags = os.O_RDONLY | os.O_NOFOLLOW | getattr(os, "O_NONBLOCK", 0)
    fd = os.open(path, flags)
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise RuntimeError(f"Refusing non-regular file in prep-pack: {path}")
        return fd
    except BaseException:
        os.close(fd)
        raise


def read_json_nofollow(root: Path, rel: Path, *, max_bytes: int = _MAX_META_BYTES) -> Any:
    assert_no_symlink_under(root, rel, expect_file=True)
    fd = open_regular_nofollow(root / rel)
    try:
        st = os.fstat(fd)
        if st.st_size > max_bytes:
            raise RuntimeError(f"Prep-pack JSON exceeds limit ({st.st_size} > {max_bytes}): {root / rel}")
        with os.fdopen(fd, "rb") as stream:
            fd = -1
            raw = stream.read(max_bytes + 1)
        if len(raw) > max_bytes:
            raise RuntimeError(f"Prep-pack JSON exceeded limit ({max_bytes}) while reading: {root / rel}")
        return json.loads(raw.decode("utf-8"))
    finally:
        if fd >= 0:
            os.close(fd)


def sha256_file(path: Path) -> str:
    fd = open_regular_nofollow(path)
    try:
        digest = hashlib.sha256()
        with os.fdopen(fd, "rb") as stream:
            fd = -1
            for block in iter(lambda: stream.read(8 << 20), b""):
                digest.update(block)
        return digest.hexdigest()
    finally:
        if fd >= 0:
            os.close(fd)


def manifest(root: Path | str, skip: tuple[str, ...] = ()) -> dict[str, dict[str, Any]]:
    """{relative path: {sha256, size, mode}} of every regular file under root."""
    root_p = Path(root)
    out: dict[str, dict[str, Any]] = {}
    for dirpath, dirnames, filenames in os.walk(root_p, followlinks=False):
        dp = Path(dirpath)
        dirnames[:] = sorted(d for d in dirnames if d != "__pycache__" and (dp != root_p or d not in skip))
        for fn in sorted(filenames):
            path = dp / fn
            rel = path.relative_to(root_p)
            if "__pycache__" in rel.parts or rel.parts[0] in skip:
                continue
            st = os.lstat(path)
            if stat.S_ISLNK(st.st_mode) or not stat.S_ISREG(st.st_mode):
                continue
            out[rel.as_posix()] = {
                "sha256": sha256_file(path),
                "size": st.st_size,
                "mode": stat.S_IMODE(st.st_mode),
            }
    return out


def workspace_hash(files: dict[str, dict[str, Any]]) -> str:
    """Hash every shipped judge file outside `targets/` (targets enter packs via reference_commit)."""
    digest = hashlib.sha256()
    for rel in sorted(files):
        if not rel.startswith("targets/"):
            digest.update(rel.encode() + b"\0" + files[rel]["sha256"].encode() + b"\n")
    return digest.hexdigest()


def pack_dir(world_size: int, packs: Path | str = PACKS) -> Path:
    return Path(packs) / ("ws%d" % world_size)


def find(task: str, world_size: int, workspace: str, prep_version: int, packs: Path | str = PACKS):
    """(pack directory, pack.json dict) when a safe matching pack exists, else (None, reason)."""
    packs_p = Path(packs)
    sub = Path("ws%d" % world_size)
    root = packs_p / sub
    try:
        assert_no_symlink_under(packs_p, sub, expect_file=False)
        meta = read_json_nofollow(root, Path(PACK))
    except (OSError, ValueError, RuntimeError) as exc:
        return None, f"no usable pack at {root}: {exc}"
    if not isinstance(meta, dict):
        return None, f"pack at {root} pack.json is not a JSON object"
    want = {"task": task, "world_size": world_size, "workspace_hash": workspace, "prep_version": prep_version}
    differ = {k: (meta.get(k), v) for k, v in want.items() if meta.get(k) != v}
    if differ:
        return None, f"pack at {root} does not match: {differ}"
    return root, meta


def verify(root: Path | str, *, prevalidated_manifest: dict[str, dict[str, Any]] | None = None) -> dict[str, dict[str, Any]]:
    """Verify every payload file under `root/files` against the manifest without following symlinks."""
    root_p = Path(root)
    files = prevalidated_manifest if prevalidated_manifest is not None else read_json_nofollow(root_p, Path(MANIFEST))
    if not isinstance(files, dict):
        raise RuntimeError("prep-pack manifest must be a JSON object")
    assert_no_symlink_under(root_p, Path("files"), expect_file=False)
    files_root = root_p / "files"
    on_disk: set[str] = set()
    for dirpath, dirnames, filenames in os.walk(files_root, followlinks=False):
        dp = Path(dirpath)
        dirnames.sort()
        for dn in dirnames:
            st = os.lstat(dp / dn)
            if stat.S_ISLNK(st.st_mode):
                raise RuntimeError(f"Refusing symlink directory in prep-pack: {dp / dn}")
        for fn in sorted(filenames):
            fp = dp / fn
            st = os.lstat(fp)
            if stat.S_ISLNK(st.st_mode) or not stat.S_ISREG(st.st_mode):
                raise RuntimeError(f"Refusing non-regular or symlink file in prep-pack: {fp}")
            on_disk.add(fp.relative_to(files_root).as_posix())
    if on_disk != set(files.keys()):
        raise RuntimeError(f"pack files and manifest differ: {sorted(on_disk ^ set(files.keys()))[:5]}")
    for rel, want in sorted(files.items()):
        rp = Path(rel)
        st = assert_no_symlink_under(root_p, Path("files") / rp, expect_file=True)
        if not isinstance(want, dict):
            raise RuntimeError(f"malformed manifest entry for {rel!r}")
        if st.st_size != int(want["size"]):
            raise RuntimeError(f"pack file {rel} size mismatch: {st.st_size} != {want['size']}")
        if sha256_file(files_root / rp) != want["sha256"]:
            raise RuntimeError(f"pack file {rel} does not match its sha256")
    return files
