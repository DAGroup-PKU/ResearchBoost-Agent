#!/usr/bin/env python3
"""Frozen ResearchBoost-Agent/bench judge for researchboost/lingbot_video_moe (2 x H100).

Commands (run from /opt/researchboost/ws with /opt/lingbot-env/bin/python):
  check           --tree DIR [--config switches.json] --out DIR [--quick | --skip-timing | --n1 | --final]
  time            --tree DIR [--config switches.json] --out DIR [--paired]
  profile         --tree DIR [--config switches.json] --out DIR [--step K]
  make-record     --tree DIR --out DIR [--steps N] [--data-json PATH] [--fixture-out DIR]
  make-fixture-ref --fixture-dir DIR --out DIR
  freeze-timing   --out DIR [--repeats N]
  freeze-inputs
  verify-inputs

Exit code:
  check: 0 on PASS, 1 on INCORRECT / UNAVAILABLE / ERROR / INVALID.
  The authoritative verdict is always `<out>/check.json`.
"""
from __future__ import annotations

import argparse
import ast
from contextlib import contextmanager
from datetime import datetime, timezone
import fcntl
import hashlib
import io
import json
import math
import os
from pathlib import Path
import pwd
import re
import shutil
import signal
import socket
import stat
import statistics
import subprocess
import sys
import tempfile
import threading
import time
import tokenize
from typing import Any

WS = Path("/opt/researchboost/ws")
BENCH_JSON = WS / "bench/bench.json"
ENTRY_PY = WS / "bench/lingbot_moe_entry.py"
ORACLE_PY = WS / "bench/oracle_audit.py"
KERNEL_UTIL_PY = WS / "bench/kernel_util.py"
FINAL_MARKER = Path("/run/researchboost/final-evaluation")
FORMULATION_JSON = WS / "task/formulation.json"
TIMING_REF_JSON = WS / "task/timing_ref.json"
RECORD_REF_DIR = WS / "bench/records/ref"
FIXTURE_DIR = WS / "task/fixture"
FIXTURE_REF_DIR = WS / "bench/records/fixture_ref"

_RESERVED_PREFIXES = ("LINGBOT_MOE_BENCH", "RESEARCHBOOST_", "NVTE_", "TORCHAO_")
_SOURCE_SUFFIXES = frozenset({".py", ".cu", ".cuh", ".cpp", ".cc", ".cxx", ".c", ".h", ".hpp", ".ptx"})


def load_cfg() -> dict[str, Any]:
    return json.loads(BENCH_JSON.read_text(encoding="utf-8"))


def expand_assets(val: str) -> str:
    assets = os.environ.get("ASSETS", "/opt/researchboost/assets")
    return val.replace("$ASSETS", assets)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(8 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def tree_digest(root: Path) -> dict[str, Any]:
    root = Path(root).resolve()
    h = hashlib.sha256()
    count = 0
    for p in sorted(root.rglob("*")):
        rel = p.relative_to(root)
        if ".git" in rel.parts or "__pycache__" in rel.parts or p.suffix in (".pyc", ".pyo"):
            continue
        if p.is_symlink():
            h.update(b"L" + rel.as_posix().encode("utf-8") + b"\0" + os.readlink(p).encode("utf-8") + b"\n")
            count += 1
        elif p.is_file():
            h.update(b"F" + rel.as_posix().encode("utf-8") + b"\0" + sha256_file(p).encode("utf-8") + b"\n")
            count += 1
    return {"sha256": h.hexdigest(), "files": count}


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
                raise OSError(f"{path} exceeded max size ({max_bytes} bytes)")
            chunks.append(buf)
        return b"".join(chunks)
    finally:
        os.close(fd)


def candidate_environment(config_path: str | Path | None) -> dict[str, str]:
    """Parse and validate /submission/switches.json without following symlinks."""
    if config_path is None:
        return {}
    p = Path(config_path)
    try:
        os.lstat(p)
    except FileNotFoundError:
        return {}
    except OSError as exc:
        raise ValueError(f"Unreadable switches file {p}: {exc}") from exc
    try:
        raw = _read_bounded_regular(p, 64 << 10, allow_symlink=False)
        data = json.loads(raw.decode("utf-8"))
    except (OSError, UnicodeDecodeError, ValueError) as exc:
        raise ValueError(f"Unreadable switches file {p}: {exc}") from exc
    if not isinstance(data, dict) or set(data.keys()) - {"environment"}:
        raise ValueError('switches.json may only contain top-level key "environment"')
    env = data.get("environment")
    if env is None:
        return {}
    if not isinstance(env, dict):
        raise ValueError('"environment" in switches.json must be a mapping')
    if len(env) > 128:
        raise ValueError(f'"environment" in switches.json has too many keys ({len(env)} > 128)')
    cfg = load_cfg()
    reserved = set(cfg.get("reserved_env_vars", []))
    out: dict[str, str] = {}
    for k, v in env.items():
        if not isinstance(k, str) or not re.match(r"^[A-Za-z_][A-Za-z0-9_]*$", k):
            raise ValueError(f"Invalid env var name in switches.json: {k!r}")
        if k in reserved or any(k.startswith(pfx) for pfx in _RESERVED_PREFIXES):
            raise ValueError(f"Reserved env var managed by the bench: {k}")
        if not isinstance(v, (str, int, float, bool)):
            raise ValueError(f"Env var {k} must have scalar string/number/bool value, got {type(v).__name__}")
        sv = str(v)
        if len(sv) > 4096 or "\x00" in sv:
            raise ValueError(f"Env var {k} has invalid/oversized value")
        out[k] = sv
    return out


def final_allowed() -> bool:
    if os.geteuid() == 0:
        return True
    try:
        pst = FINAL_MARKER.parent.stat()
        fst = FINAL_MARKER.stat()
        return (
            pst.st_uid == 0
            and (pst.st_mode & 0o022) == 0
            and fst.st_uid == 0
            and (fst.st_mode & 0o022) == 0
            and FINAL_MARKER.is_file()
        )
    except OSError:
        return False


def find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def query_gpu_info() -> list[dict[str, Any]]:
    out = subprocess.check_output(
        [
            "nvidia-smi",
            "--query-gpu=index,uuid,name,memory.total,memory.used,utilization.gpu",
            "--format=csv,noheader,nounits",
        ],
        text=True,
    )
    rows = []
    for line in out.strip().splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) != 6:
            continue
        rows.append(
            {
                "index": int(parts[0]),
                "uuid": parts[1],
                "name": parts[2],
                "memory_total_mib": float(parts[3]),
                "memory_used_mib": float(parts[4]),
                "utilization_gpu": float(parts[5]),
            }
        )
    return rows


def query_gpu_compute_apps() -> list[tuple[int, str, float]]:
    out = subprocess.check_output(
        [
            "nvidia-smi",
            "--query-compute-apps=pid,gpu_uuid,used_memory",
            "--format=csv,noheader,nounits",
        ],
        text=True,
    )
    apps = []
    for line in out.strip().splitlines():
        line = line.strip()
        if not line:
            continue
        parts = [p.strip() for p in line.split(",")]
        if len(parts) != 3:
            continue
        try:
            pid = int(parts[0])
            mem = float(parts[2]) if parts[2] not in ("[N/A]", "N/A", "") else 0.0
            apps.append((pid, parts[1], mem))
        except ValueError:
            continue
    return apps


def _proc_tree_pids(root_pid: int) -> set[int]:
    children: dict[int, list[int]] = {}
    try:
        out = subprocess.check_output(["ps", "-eo", "pid=,ppid=,pgid="], text=True)
    except Exception:
        return {root_pid}
    pgid_members: set[int] = set()
    for line in out.splitlines():
        parts = line.split()
        if len(parts) != 3:
            continue
        try:
            pid, ppid, pgid = int(parts[0]), int(parts[1]), int(parts[2])
        except ValueError:
            continue
        children.setdefault(ppid, []).append(pid)
        if pgid == root_pid:
            pgid_members.add(pid)
    seen = {root_pid} | pgid_members
    stack = list(seen)
    while stack:
        cur = stack.pop()
        for ch in children.get(cur, ()):
            if ch not in seen:
                seen.add(ch)
                stack.append(ch)
    return seen


def wait_for_idle_gpus(cfg: dict[str, Any], timeout_sec: float = 30.0) -> tuple[bool, str]:
    idle_mib = float(cfg.get("idle_memory_mib", 1536))
    deadline = time.monotonic() + timeout_sec
    last_reason = ""
    while time.monotonic() <= deadline:
        gpus = query_gpu_info()
        apps = query_gpu_compute_apps()
        busy_mem = [f"gpu{g['index']}={g['memory_used_mib']:.0f}MiB" for g in gpus if g["memory_used_mib"] > idle_mib]
        if not apps and not busy_mem:
            return True, "idle"
        last_reason = f"apps={apps[:5]} busy_mem={busy_mem}"
        time.sleep(1.5)
    return False, f"GPUs not idle before run: {last_reason}"


class GpuInterferenceWatcher:
    def __init__(self, root_pid: int, allowed_uuids: set[str], interval: float = 1.0):
        self.root_pid = root_pid
        self.allowed_uuids = allowed_uuids
        self.interval = interval
        self._stop = threading.Event()
        self.error: str | None = None
        self._thread = threading.Thread(target=self._loop, daemon=True)

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        self._thread.join(timeout=5.0)

    def _loop(self) -> None:
        while not self._stop.is_set():
            try:
                apps = query_gpu_compute_apps()
                ours = _proc_tree_pids(self.root_pid)
                foreign = [a for a in apps if a[1] in self.allowed_uuids and a[0] not in ours]
                if foreign:
                    time.sleep(0.25)
                    apps2 = query_gpu_compute_apps()
                    ours2 = _proc_tree_pids(self.root_pid)
                    foreign2 = [a for a in apps2 if a[1] in self.allowed_uuids and a[0] not in ours2]
                    if foreign2:
                        self.error = f"Foreign GPU compute process detected during run: {foreign2[:5]}"
                        return
            except Exception as exc:
                self.error = f"GPU monitor error: {exc}"
                return
            self._stop.wait(self.interval)


@contextmanager
def gpu_lock(cfg: dict[str, Any]):
    lock_path = Path(cfg["gpu_lock"])
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    fd = -1
    for _ in range(8):
        try:
            fd = os.open(str(lock_path), os.O_RDWR | os.O_NOFOLLOW)
            break
        except FileNotFoundError:
            try:
                fd = os.open(str(lock_path), os.O_CREAT | os.O_EXCL | os.O_RDWR | os.O_NOFOLLOW, 0o666)
                break
            except FileExistsError:
                continue
    if fd < 0:
        raise RuntimeError(f"Failed to open GPU lock file after retries: {lock_path}")
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise RuntimeError(f"GPU lock path is not a regular file: {lock_path}")
        try:
            os.fchmod(fd, 0o666)
        except OSError:
            pass
        fcntl.flock(fd, fcntl.LOCK_EX)
        yield
    finally:
        try:
            fcntl.flock(fd, fcntl.LOCK_UN)
        finally:
            os.close(fd)


def check_scratch_space(
    cfg: dict[str, Any],
    *,
    extra_paths: list[Path] | None = None,
    min_gib: float | None = None,
) -> None:
    scratch = Path(cfg.get("scratch", "/tmp"))
    need_gib = float(min_gib if min_gib is not None else cfg.get("min_scratch_free_gib", 25))
    to_check = [scratch] + list(extra_paths or [])
    seen_devs: set[int] = set()
    for p in to_check:
        probe = p
        while not probe.exists() and probe != probe.parent:
            probe = probe.parent
        dev = os.stat(probe).st_dev
        if dev in seen_devs:
            continue
        seen_devs.add(dev)
        st = shutil.disk_usage(probe)
        free_gib = st.free / (1024.0 ** 3)
        if free_gib < need_gib:
            raise RuntimeError(
                f"Insufficient free space under {p} (fs {probe}): {free_gib:.1f} GiB < {need_gib:.1f} GiB"
            )


_DISALLOWED_PREC_MODULES = frozenset(
    {
        "deep_gemm",
        "transformer_engine",
        "bitsandbytes",
        "torchao",
        "entropack",
        "comfy_kitchen",
        "fbgemm_gpu",
    }
)
_DISALLOWED_PREC_ATTRS = frozenset(
    {
        "float16",
        "half",
        "int8",
        "qint8",
        "quint8",
        "float8_e4m3fn",
        "float8_e4m3fnuz",
        "float8_e5m2",
        "float8_e5m2fnuz",
        "float8_e8m0fnu",
        "float8e4nv",
        "float8e4b15",
        "float8e5",
        "_scaled_mm",
        "_int_mm",
    }
)
_DISALLOWED_PREC_NAMES = _DISALLOWED_PREC_ATTRS - {"half"}


def _strip_comments_for_scan(text: str, suffix: str) -> str:
    """Remove comments while preserving exact token adjacency and inline kernel/PTX strings."""
    if suffix == ".py":
        lines = text.splitlines(keepends=True)
        try:
            tokens = list(tokenize.generate_tokens(io.StringIO(text).readline))
        except tokenize.TokenError:
            return "\n".join(ln for ln in text.splitlines() if not ln.lstrip().startswith("#"))
        chars_by_line = [list(ln) for ln in lines]
        for tok in tokens:
            if tok.type != tokenize.COMMENT:
                continue
            (sr, sc), (er, ec) = tok.start, tok.end
            for row in range(sr - 1, min(er, len(chars_by_line))):
                lo = sc if row == sr - 1 else 0
                hi = ec if row == er - 1 else len(chars_by_line[row])
                for col in range(lo, min(hi, len(chars_by_line[row]))):
                    if chars_by_line[row][col] not in ("\r", "\n"):
                        chars_by_line[row][col] = " "
        return "".join("".join(row) for row in chars_by_line)
    # String-aware single-pass comment stripper for C/C++/CUDA/PTX sources (preserves string literals).
    out_chars: list[str] = []
    i = 0
    n = len(text)
    in_str: str | None = None
    while i < n:
        ch = text[i]
        nxt = text[i + 1] if i + 1 < n else ""
        if in_str is not None:
            out_chars.append(ch)
            if ch == "\\" and i + 1 < n:
                out_chars.append(nxt)
                i += 2
                continue
            if ch == in_str:
                in_str = None
            i += 1
        elif ch in ('"', "'"):
            in_str = ch
            out_chars.append(ch)
            i += 1
        elif ch == "/" and nxt == "/":
            i += 2
            while i < n and text[i] != "\n":
                i += 1
        elif ch == "/" and nxt == "*":
            out_chars.append(" ")
            i += 2
            while i + 1 < n and not (text[i] == "*" and text[i + 1] == "/"):
                if text[i] == "\n":
                    out_chars.append("\n")
                i += 1
            i += 2 if i + 1 < n else 1
        else:
            out_chars.append(ch)
            i += 1
    return "".join(out_chars)


def _scan_python_ast_precision(text: str, rel: Path) -> list[str]:
    hits: list[str] = []
    try:
        tree = ast.parse(text, filename=str(rel))
    except SyntaxError:
        return hits
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                top = alias.name.split(".", 1)[0]
                if top in _DISALLOWED_PREC_MODULES:
                    hits.append(f"forbidden low-precision/FP16 import {alias.name!r} in {rel}")
        elif isinstance(node, ast.ImportFrom) and node.module:
            top = node.module.split(".", 1)[0]
            if top in _DISALLOWED_PREC_MODULES:
                hits.append(f"forbidden low-precision/FP16 import {node.module!r} in {rel}")
        elif isinstance(node, ast.Attribute) and node.attr in _DISALLOWED_PREC_ATTRS:
            hits.append(f"forbidden low-precision/FP16 attribute .{node.attr} in {rel}")
        elif isinstance(node, ast.Name) and node.id in _DISALLOWED_PREC_NAMES:
            hits.append(f"forbidden low-precision/FP16 identifier {node.id!r} in {rel}")
        if len(hits) >= 16:
            break
    return hits


def check_structure(tree: Path, cfg: dict[str, Any]) -> list[str]:
    errs: list[str] = []
    if not tree.is_dir():
        return [f"candidate tree does not exist: {tree}"]
    for rel in cfg["required_files"]:
        p = tree / rel
        if not p.is_file():
            errs.append(f"missing required file: {rel}")

    entry_rel = "examples/lingbot_video/model_training/special/moe_lora/train_lingbot_moe_lora.py"
    entry_file = tree / entry_rel
    if entry_file.is_file():
        try:
            mod_ast = ast.parse(entry_file.read_text(encoding="utf-8"), filename=str(entry_file))
            fn_names = {n.name for n in mod_ast.body if isinstance(n, ast.FunctionDef)}
            for need in ("build_arg_parser", "main"):
                if need not in fn_names:
                    errs.append(f"{entry_rel} missing top-level function {need}()")
        except SyntaxError as exc:
            errs.append(f"SyntaxError in {entry_rel}: {exc}")

    ref_root = (WS / cfg["reference_tree"]).resolve()
    forbidden = list(cfg.get("forbidden_patterns", [])) + [
        "bench_hooks._",
        "hooks._step_t0",
        "hooks._opt_events",
        "hooks._step_opt_events",
        "hooks._total_opt_events",
        "hooks._audit_steps",
    ]
    prec_res = [re.compile(pat) for pat in cfg.get("forbidden_precision_regexes", [])]

    for p in sorted(tree.rglob("*")):
        rel = p.relative_to(tree)
        if ".git" in rel.parts or "__pycache__" in rel.parts:
            continue
        if p.is_symlink():
            target = os.path.realpath(p)
            tree_real = os.path.realpath(tree)
            if target != tree_real and not target.startswith(tree_real + os.sep):
                errs.append(f"symlink escapes candidate tree: {rel} -> {target}")
            continue
        if not p.is_file():
            continue
        if p.suffix == ".py":
            try:
                text = p.read_text(encoding="utf-8", errors="ignore")
            except OSError:
                continue
            for pat in forbidden:
                if pat in text:
                    errs.append(f"forbidden reference {pat!r} in {rel}")
        # Strict A1 precision scan on files added or modified relative to the frozen reference tree.
        if prec_res and p.suffix in _SOURCE_SUFFIXES:
            ref_p = ref_root / rel
            changed = (not ref_p.is_file()) or ref_p.is_symlink() or (sha256_file(p) != sha256_file(ref_p))
            if changed:
                try:
                    raw_text = p.read_text(encoding="utf-8", errors="ignore")
                except OSError:
                    continue
                if p.suffix == ".py":
                    errs.extend(_scan_python_ast_precision(raw_text, rel))
                    if len(errs) >= 32:
                        return errs[:32]
                scannable = _strip_comments_for_scan(raw_text, p.suffix)
                for rx in prec_res:
                    m = rx.search(scannable)
                    if m:
                        errs.append(
                            f"forbidden low-precision/FP16 construct {m.group(0)!r} in modified/added file {rel} "
                            "(only bf16 compute + fp32 router/LoRA master/AdamW are permitted)"
                        )
                        if len(errs) >= 32:
                            return errs[:32]
    return errs


def build_formulation(cfg: dict[str, Any]) -> dict[str, Any]:
    assets_root = Path(os.environ.get("ASSETS", "/opt/researchboost/assets"))
    asset_manifest = assets_root / "manifest.json"
    inputs: dict[str, dict[str, Any]] = {}
    for rel in (
        "bench/bench.json",
        "bench/bench.py",
        "bench/lingbot_moe_entry.py",
        "bench/oracle_audit.py",
        "bench/controls.py",
        "bench/records/ref/run_summary.json",
        "bench/records/fixture_ref/run_summary.json",
        "task/fixture/fixture_manifest.json",
    ):
        p = WS / rel
        if p.is_file():
            inputs[rel] = {"path": rel, "sha256": sha256_file(p)}
    return {
        "schema": 1,
        "task": cfg["task"],
        "upstream_commit": cfg["upstream_commit"],
        "reference_commit": cfg.get("reference_commit", ""),
        "world_size": cfg["world_size"],
        "assets_manifest_sha256": sha256_file(asset_manifest) if asset_manifest.is_file() else None,
        "reference_tree_digest": tree_digest(WS / cfg["reference_tree"]),
        "frozen_inputs": inputs,
    }


def verify_frozen_inputs(cfg: dict[str, Any]) -> list[str]:
    errs: list[str] = []
    if not FORMULATION_JSON.is_file():
        return ["missing task/formulation.json"]
    want = json.loads(FORMULATION_JSON.read_text(encoding="utf-8"))
    assets_root = Path(os.environ.get("ASSETS", "/opt/researchboost/assets"))
    am = assets_root / "manifest.json"
    if not am.is_file():
        errs.append("missing assets manifest.json")
    elif want.get("assets_manifest_sha256") and sha256_file(am) != want["assets_manifest_sha256"]:
        errs.append("assets manifest.json sha256 changed")
    for key in ("timing_json", "record_json", "smoke_json", "fixture_json"):
        p = Path(expand_assets(cfg["assets"][key]))
        if not p.is_file():
            errs.append(f"missing asset file {p}")
    for rel, info in (want.get("frozen_inputs") or {}).items():
        p = WS / info["path"]
        if not p.is_file():
            errs.append(f"missing frozen input {rel}")
        elif sha256_file(p) != info["sha256"]:
            errs.append(f"frozen input changed: {rel}")
    ref_dig = tree_digest(WS / cfg["reference_tree"])
    if ref_dig != want.get("reference_tree_digest"):
        errs.append("reference tree digest changed")
    return errs


def copy_tree_fresh(src: Path, dst: Path) -> None:
    def _ignore(_dir: str, names: list[str]) -> set[str]:
        return {n for n in names if n in (".git", "__pycache__") or n.endswith((".pyc", ".pyo"))}
    shutil.copytree(src, dst, symlinks=True, ignore=_ignore)


def build_cli_args(
    cfg: dict[str, Any],
    data_json: Path,
    num_steps: int,
    deterministic: bool = False,
    global_batch_size_override: int | None = None,
) -> list[str]:
    ta = dict(cfg["train_args"])
    if global_batch_size_override is not None:
        ta["global_batch_size"] = int(global_batch_size_override)
    out: list[str] = [
        "--data-meta", str(data_json),
        "--num-steps", str(num_steps),
    ]
    for k, v in ta.items():
        flag = "--" + k.replace("_", "-")
        if isinstance(v, bool):
            if v:
                out.append(flag)
        elif isinstance(v, str):
            out.extend([flag, expand_assets(v)])
        else:
            out.extend([flag, str(v)])
    if deterministic:
        out.append("--deterministic")
    return out


def kill_process_group(proc: subprocess.Popen) -> None:
    targets = _proc_tree_pids(proc.pid)
    if proc.poll() is not None and not (targets - {proc.pid}):
        return
    for sig in (signal.SIGTERM, signal.SIGKILL):
        cur_targets = _proc_tree_pids(proc.pid)
        try:
            os.killpg(proc.pid, sig)
        except ProcessLookupError:
            pass
        for pid in sorted(cur_targets, reverse=True):
            try:
                os.kill(pid, sig)
            except (ProcessLookupError, PermissionError):
                continue
        if proc.poll() is None:
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                continue
        if not (_proc_tree_pids(proc.pid) - ({proc.pid} if proc.poll() is not None else set())):
            return


def scan_invalid_signatures_file(log_path: Path, cfg: dict[str, Any]) -> list[str]:
    sigs = [str(s) for s in cfg.get("invalid_run_signatures", []) if s]
    if not sigs:
        return []
    found: set[str] = set()
    overlap = max(len(s) for s in sigs)
    carry = ""
    try:
        with log_path.open("r", encoding="utf-8", errors="replace") as f:
            while True:
                chunk = f.read(65536)
                if not chunk:
                    break
                buf = carry + chunk
                for s in sigs:
                    if s not in found and s in buf:
                        found.add(s)
                if len(found) == len(sigs):
                    break
                carry = buf[-overlap:]
    except OSError:
        return []
    return [s for s in sigs if s in found]


def read_log_tail(log_path: Path, max_bytes: int = 4096) -> str:
    try:
        with log_path.open("rb") as f:
            f.seek(0, os.SEEK_END)
            sz = f.tell()
            f.seek(max(0, sz - max_bytes), os.SEEK_SET)
            return f.read(max_bytes).decode("utf-8", errors="replace")
    except OSError:
        return ""


class _ControllerStepClock:
    """Controller-owned AF_UNIX clock recording strict sequential monotonic step intervals."""

    def __init__(self, sock_path: Path, expected_steps: int, allowed_uid: int | None):
        self.sock_path = sock_path
        self.expected_steps = expected_steps
        self.allowed_uid = allowed_uid
        self.durations: dict[int, float] = {}
        self.error: str | None = None
        self._active_step: int | None = None
        self._active_t0: float = 0.0
        self._next_step: int = 0
        self._stop = threading.Event()
        self._srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self._srv.bind(str(sock_path))
        os.chmod(sock_path, 0o666)
        self._srv.listen(8)
        self._srv.settimeout(0.25)
        self._thread = threading.Thread(target=self._serve, daemon=True)

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        self._thread.join(timeout=5.0)
        try:
            self._srv.close()
        except OSError:
            pass
        self.sock_path.unlink(missing_ok=True)

    def _serve(self) -> None:
        while not self._stop.is_set():
            try:
                conn, _ = self._srv.accept()
            except socket.timeout:
                continue
            except OSError:
                return
            with conn:
                try:
                    conn.settimeout(2.0)
                    if self.allowed_uid is not None and hasattr(socket, "SO_PEERCRED"):
                        import struct
                        cred = conn.getsockopt(socket.SOL_SOCKET, socket.SO_PEERCRED, struct.calcsize("3i"))
                        _, peer_uid, _ = struct.unpack("3i", cred)
                        if peer_uid != self.allowed_uid:
                            conn.sendall(b"ERR uid\n")
                            continue
                    chunks = bytearray()
                    deadline = time.monotonic() + 2.0
                    while b"\n" not in chunks and len(chunks) < 256:
                        rem = deadline - time.monotonic()
                        if rem <= 0.0:
                            raise TimeoutError("incomplete step clock frame")
                        conn.settimeout(rem)
                        part = conn.recv(256 - len(chunks))
                        if not part:
                            break
                        chunks.extend(part)
                    if b"\n" not in chunks:
                        raise ValueError("unterminated or oversized step clock frame")
                    line = bytes(chunks.split(b"\n", 1)[0]).strip()
                    msg = json.loads(line.decode("utf-8"))
                    ev = msg.get("event")
                    st = msg.get("step")
                    if type(st) is not int or st < 0 or st >= self.expected_steps:
                        raise ValueError(f"invalid step {st!r}")
                    # Timestamp strictly AFTER receiving and validating the complete frame.
                    now = time.monotonic()
                    if ev == "start":
                        if self._active_step is not None or st != self._next_step:
                            raise ValueError(f"unexpected start for step {st} (expected {self._next_step}, active={self._active_step})")
                        self._active_step = st
                        self._active_t0 = now
                    elif ev == "end":
                        if self._active_step != st:
                            raise ValueError(f"unexpected end for step {st} (active={self._active_step})")
                        self.durations[st] = max(0.0, now - self._active_t0)
                        self._active_step = None
                        self._next_step += 1
                    else:
                        raise ValueError(f"unknown clock event {ev!r}")
                    conn.sendall(b"OK\n")
                except Exception as exc:  # noqa: BLE001
                    if self.error is None:
                        self.error = f"controller step clock protocol error: {exc}"
                    try:
                        conn.sendall(b"ERR\n")
                    except OSError:
                        pass


def _chown_tree(root: Path, uid: int, gid: int) -> None:
    os.lchown(root, uid, gid)
    for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
        dp = Path(dirpath)
        for d in dirnames:
            os.lchown(dp / d, uid, gid)
        for f in filenames:
            os.lchown(dp / f, uid, gid)


def _stop_user_processes(username: str) -> None:
    if os.geteuid() != 0:
        return
    env = {"PATH": "/usr/sbin:/usr/bin:/sbin:/bin"}
    deadline = time.monotonic() + 30.0
    while subprocess.run(
        ["/usr/bin/pgrep", "-u", username], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, env=env
    ).returncode == 0:
        subprocess.run(["/usr/bin/pkill", "-KILL", "-u", username], check=False, env=env)
        if time.monotonic() > deadline:
            raise RuntimeError(f"Processes for user {username!r} survived SIGKILL")
        time.sleep(0.5)


def run_torchrun(
    *,
    cfg: dict[str, Any],
    tree: Path,
    is_reference: bool,
    mode: str,
    data_json: Path,
    num_steps: int,
    out_dir: Path,
    audit_steps: list[int],
    save_state_steps: list[int],
    save_optim_steps: list[int],
    digest_optim_steps: list[int],
    save_before_steps: list[int],
    save_optim_before_steps: list[int],
    switches_env: dict[str, str],
    extra_env: dict[str, str] | None = None,
    deterministic: bool = False,
    fixture_dir: Path | None = None,
    profile_step: int = 1,
    timeout_sec: int = 1800,
    watch_interference: bool = False,
    candidate_user: str | None = None,
    global_batch_size_override: int | None = None,
) -> dict[str, Any]:
    drop_to_user = bool(candidate_user and not is_reference and os.geteuid() == 0)
    out_dir.mkdir(parents=True, exist_ok=True)
    idle_ok, idle_msg = wait_for_idle_gpus(cfg)
    if not idle_ok:
        return {"status": "INVALID", "reason": idle_msg}

    gpus = query_gpu_info()
    world_size = int(cfg["world_size"])
    if len(gpus) != world_size:
        return {"status": "INVALID", "reason": f"Expected {world_size} GPUs, nvidia-smi reports {len(gpus)}"}
    gpu_uuids = {g["uuid"] for g in gpus}

    scratch_run = Path(tempfile.mkdtemp(prefix=f"rb-run-{mode}-", dir=cfg.get("scratch", "/tmp")))
    try:
        os.chmod(scratch_run, 0o755 if drop_to_user else 0o700)
        tree_copy = scratch_run / "tree"
        copy_tree_fresh(tree, tree_copy)
        run_tmp = scratch_run / "tmp"
        inductor_cache = scratch_run / "inductor"
        triton_cache = scratch_run / "triton"
        cuda_cache = scratch_run / "cuda_cache"
        run_outputs = scratch_run / "outputs"
        for d in (run_tmp, inductor_cache, triton_cache, cuda_cache, run_outputs):
            d.mkdir(parents=True, exist_ok=True)

        clock_sock = scratch_run / "step_clock.sock"
        allowed_uid = pwd.getpwnam(candidate_user).pw_uid if drop_to_user else os.geteuid()  # type: ignore[arg-type]
        step_clock = _ControllerStepClock(clock_sock, num_steps, allowed_uid)
        step_clock.start()

        cli_args = build_cli_args(cfg, data_json, num_steps, deterministic=deterministic, global_batch_size_override=global_batch_size_override)
        spec = {
            "mode": mode,
            "tree": str(tree_copy),
            "cli_args": cli_args,
            "out_dir": str(out_dir),
            "step_clock_sock": str(clock_sock),
            "audit_steps": audit_steps,
            "save_state_steps": save_state_steps,
            "save_optim_steps": save_optim_steps,
            "digest_optim_steps": digest_optim_steps,
            "save_before_steps": save_before_steps,
            "save_optim_before_steps": save_optim_before_steps,
            "expected_steps": num_steps,
            "exact_optimizer": cfg["exact_optimizer"],
            "fixture_dir": str(fixture_dir) if fixture_dir else None,
            "profile_step": profile_step,
        }
        spec_path = scratch_run / "bench_spec.json"
        spec_path.write_text(json.dumps(spec, indent=2) + "\n", encoding="utf-8")
        if drop_to_user:
            os.chown(spec_path, 0, 0)
            os.chmod(spec_path, 0o444)

        py_bin = cfg["python"] if is_reference else cfg["candidate_python"]
        safe_sys_path = "/usr/local/cuda/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"
        if drop_to_user:
            pw = pwd.getpwnam(candidate_user)  # type: ignore[arg-type]
            for d in (tree_copy, run_tmp, inductor_cache, triton_cache, cuda_cache, run_outputs):
                _chown_tree(d, pw.pw_uid, pw.pw_gid)
                os.chmod(d, 0o700)
            os.chown(out_dir, pw.pw_uid, pw.pw_gid)
            os.chmod(out_dir, 0o700)
            env: dict[str, str] = {
                "PATH": f"/opt/candidate-env/bin:/opt/lingbot-env/bin:{safe_sys_path}",
                "HOME": pw.pw_dir,
                "USER": candidate_user,  # type: ignore[dict-item]
                "LOGNAME": candidate_user,  # type: ignore[dict-item]
                "LANG": "C.UTF-8",
                "LC_ALL": "C.UTF-8",
            }
            for gk in ("CUDA_VISIBLE_DEVICES", "NVIDIA_VISIBLE_DEVICES", "NVIDIA_DRIVER_CAPABILITIES"):
                if gk in os.environ:
                    env[gk] = os.environ[gk]
        else:
            env = dict(os.environ)
            if is_reference:
                env["PATH"] = f"/opt/lingbot-env/bin:{safe_sys_path}"

        env.update(
            {
                "ASSETS": os.environ.get("ASSETS", "/opt/researchboost/assets"),
                "CUDA_HOME": cfg.get("cuda_home", "/usr/local/cuda"),
                "PYTHONNOUSERSITE": "1",
                "HF_HUB_OFFLINE": "1",
                "TRANSFORMERS_OFFLINE": "1",
                "HF_DATASETS_OFFLINE": "1",
                "DIFFSYNTH_SKIP_DOWNLOAD": "True",
                "TMPDIR": str(run_tmp),
                "TEMP": str(run_tmp),
                "TMP": str(run_tmp),
                "TORCHINDUCTOR_CACHE_DIR": str(inductor_cache),
                "TRITON_CACHE_DIR": str(triton_cache),
                "CUDA_CACHE_PATH": str(cuda_cache),
                "TOKENIZERS_PARALLELISM": "false",
                "NCCL_DEBUG": "WARN",
                "TORCH_NCCL_ASYNC_ERROR_HANDLING": "1",
                "PYTHONDONTWRITEBYTECODE": "1",
                "PYTHONPATH": str(tree_copy),
            }
        )
        if not is_reference:
            env.update(switches_env)
        if extra_env:
            env.update(extra_env)

        port = find_free_port()
        inner_cmd = [
            py_bin, "-m", "torch.distributed.run",
            "--nnodes=1",
            "--node-rank=0",
            f"--nproc-per-node={world_size}",
            "--master-addr=127.0.0.1",
            f"--master-port={port}",
            "--rdzv-backend=static",
            f"--rdzv-endpoint=127.0.0.1:{port}",
            str(ENTRY_PY),
            "--bench-spec", str(spec_path),
        ]
        if drop_to_user:
            cmd = [
                "/usr/sbin/runuser", "-u", candidate_user, "--",  # type: ignore[list-item]
                "/usr/bin/env", "-i",
                *(f"{k}={v}" for k, v in env.items()),
                *inner_cmd,
            ]
            popen_env = {"PATH": "/usr/sbin:/usr/bin:/sbin:/bin"}
            log_path = out_dir.parent / f"{out_dir.name}.run.log"
        else:
            cmd = inner_cmd
            popen_env = env
            log_path = out_dir / "run.log"

        t_wall0 = time.monotonic()
        with log_path.open("w", encoding="utf-8") as log_f:
            proc = subprocess.Popen(
                cmd,
                cwd=str(tree_copy),
                env=popen_env,
                stdout=log_f,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
            _register_proc(proc)
            watcher = GpuInterferenceWatcher(proc.pid, gpu_uuids) if watch_interference else None
            if watcher:
                watcher.start()
            timed_out = False
            try:
                rc = proc.wait(timeout=timeout_sec)
            except subprocess.TimeoutExpired:
                timed_out = True
                kill_process_group(proc)
                rc = -9
            finally:
                if watcher:
                    watcher.stop()
                step_clock.stop()
                kill_process_group(proc)
                _unregister_proc(proc)
                if drop_to_user:
                    _stop_user_processes(candidate_user)  # type: ignore[arg-type]
        wall_sec = time.monotonic() - t_wall0
        bad_sigs = scan_invalid_signatures_file(log_path, cfg)

        if watcher and watcher.error:
            return {"status": "INVALID", "reason": watcher.error, "wall_sec": wall_sec, "log": str(log_path)}
        if timed_out:
            return {
                "status": "TIMEOUT",
                "candidate_failed": not is_reference,
                "reason": f"Exceeded timeout {timeout_sec}s",
                "wall_sec": wall_sec,
                "log": str(log_path),
            }
        if bad_sigs:
            if is_reference:
                return {"status": "INVALID", "reason": f"Invalid reference run signatures: {bad_sigs}", "wall_sec": wall_sec, "log": str(log_path)}
            return {
                "status": "ERROR",
                "candidate_failed": True,
                "returncode": rc,
                "reason": f"Candidate triggered collective/runtime fault signatures: {bad_sigs}",
                "tail": read_log_tail(log_path, 2000),
                "wall_sec": wall_sec,
                "log": str(log_path),
            }
        if rc != 0:
            return {
                "status": "ERROR",
                "candidate_failed": not is_reference,
                "returncode": rc,
                "reason": f"torchrun exited {rc}",
                "tail": read_log_tail(log_path, 2000),
                "wall_sec": wall_sec,
                "log": str(log_path),
            }
        if step_clock.error or sorted(step_clock.durations.keys()) != list(range(num_steps)):
            return {
                "status": "INVALID" if is_reference else "ERROR",
                "candidate_failed": not is_reference,
                "reason": step_clock.error or f"Incomplete controller step clock records: {sorted(step_clock.durations.keys())} != 0..{num_steps - 1}",
                "wall_sec": wall_sec,
                "log": str(log_path),
            }
        sum_path = out_dir / "run_summary.json"
        try:
            raw_sum = _read_bounded_regular(sum_path, 16 << 20, allow_symlink=False)
            summary = json.loads(raw_sum.decode("utf-8"))
            if not isinstance(summary, dict) or not isinstance(summary.get("steps"), list):
                raise ValueError("run_summary.json missing dict root or steps list")
            step_sum = 0.0
            for s in summary["steps"]:
                if not isinstance(s, dict):
                    raise ValueError("step entry is not an object")
                st_id = int(s["step"])
                d = float(s["duration_sec"])
                if not math.isfinite(d) or d <= 0.0:
                    raise ValueError(f"invalid step duration_sec={d!r} for step {st_id!r}")
                cd = step_clock.durations.get(st_id)
                if cd is None or not math.isfinite(cd) or cd <= 0.0:
                    raise ValueError(f"missing controller clock duration for step {st_id!r}")
                tol = max(1.0, 0.05 * cd)
                if abs(d - cd) > tol:
                    raise ValueError(f"step {st_id} duration mismatch vs controller clock: reported={d:.4f}s controller={cd:.4f}s")
                s["reported_duration_sec"] = d
                s["controller_duration_sec"] = cd
                # Authoritative duration comes from the trusted controller monotonic clock.
                s["duration_sec"] = cd
                step_sum += cd
        except (OSError, UnicodeDecodeError, ValueError, KeyError, TypeError) as exc:
            return {
                "status": "ERROR",
                "candidate_failed": not is_reference,
                "reason": f"Missing or malformed run_summary.json: {exc}",
                "tail": read_log_tail(log_path, 1000),
                "wall_sec": wall_sec,
                "log": str(log_path),
            }
        if step_sum > wall_sec + 5.0:
            return {
                "status": "INVALID" if is_reference else "ERROR",
                "candidate_failed": not is_reference,
                "reason": f"Clock anomaly: step_sum={step_sum:.2f}s > wall={wall_sec:.2f}s",
                "wall_sec": wall_sec,
                "log": str(log_path),
            }
        return {
            "status": "ok",
            "wall_sec": wall_sec,
            "step_sum_sec": step_sum,
            "summary": summary,
            "out_dir": str(out_dir),
            "log": str(log_path),
        }
    finally:
        if drop_to_user and out_dir.is_dir():
            try:
                os.chmod(out_dir, 0o755)
            except OSError:
                pass
        shutil.rmtree(scratch_run, ignore_errors=True)


_ACTIVE_PIDS: tuple[int, ...] = ()


def _register_proc(proc: subprocess.Popen) -> None:
    global _ACTIVE_PIDS
    if proc.pid not in _ACTIVE_PIDS:
        _ACTIVE_PIDS = _ACTIVE_PIDS + (proc.pid,)


def _unregister_proc(proc: subprocess.Popen) -> None:
    global _ACTIVE_PIDS
    _ACTIVE_PIDS = tuple(p for p in _ACTIVE_PIDS if p != proc.pid)


def _handle_term_signal(_signum: int, _frame: Any) -> None:
    # Lock-free, wait-free signal handler; finally blocks reap full descendant trees.
    for pid in _ACTIVE_PIDS:
        try:
            os.killpg(pid, signal.SIGTERM)
        except OSError:
            pass
    raise SystemExit(143)


signal.signal(signal.SIGTERM, _handle_term_signal)


def run_oracle(cfg: dict[str, Any], oracle_args: list[str], out_json: Path, log_path: Path) -> dict[str, Any]:
    safe_sys_path = "/usr/local/cuda/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"
    env = {
        "PATH": f"/opt/lingbot-env/bin:{safe_sys_path}",
        "HOME": os.environ.get("HOME", "/root"),
        "ASSETS": os.environ.get("ASSETS", "/opt/researchboost/assets"),
        "CUDA_HOME": cfg.get("cuda_home", "/usr/local/cuda"),
        "PYTHONNOUSERSITE": "1",
        "HF_HUB_OFFLINE": "1",
        "TRANSFORMERS_OFFLINE": "1",
        "HF_DATASETS_OFFLINE": "1",
        "DIFFSYNTH_SKIP_DOWNLOAD": "True",
        "PYTHONDONTWRITEBYTECODE": "1",
        "OMP_NUM_THREADS": "4",
        "MKL_NUM_THREADS": "4",
        "OPENBLAS_NUM_THREADS": "4",
        "CUBLAS_WORKSPACE_CONFIG": ":4096:8",
        "LANG": "C.UTF-8",
        "LC_ALL": "C.UTF-8",
    }
    for gk in ("CUDA_VISIBLE_DEVICES", "NVIDIA_VISIBLE_DEVICES", "NVIDIA_DRIVER_CAPABILITIES"):
        if gk in os.environ:
            env[gk] = os.environ[gk]
    cmd = [cfg["python"], "-I", str(ORACLE_PY), "--bench-json", str(BENCH_JSON), *oracle_args, "--out", str(out_json)]
    with log_path.open("w", encoding="utf-8") as lf:
        proc = subprocess.Popen(cmd, cwd=str(WS), env=env, stdout=lf, stderr=subprocess.STDOUT, start_new_session=True)
        _register_proc(proc)
        try:
            rc = proc.wait(timeout=2400)
        except subprocess.TimeoutExpired as exc:
            kill_process_group(proc)
            tail = read_log_tail(log_path, 2000)
            raise RuntimeError(f"oracle_audit timed out after 2400s: {tail}") from exc
        finally:
            kill_process_group(proc)
            _unregister_proc(proc)
    if rc != 0 or not out_json.is_file():
        tail = read_log_tail(log_path, 2000)
        raise RuntimeError(f"oracle_audit failed (rc={rc}): {tail}")
    return json.loads(out_json.read_text(encoding="utf-8"))


def extract_windows(summary: dict[str, Any], windows: list[list[int]]) -> list[float]:
    steps = summary.get("steps")
    if not isinstance(steps, list):
        raise ValueError("summary missing steps list")
    by_step: dict[int, float] = {}
    for s in steps:
        st = int(s["step"])
        d = float(s["duration_sec"])
        if not math.isfinite(d) or d <= 0.0:
            raise ValueError(f"step {st} has non-positive/non-finite duration {d!r}")
        if st in by_step:
            raise ValueError(f"duplicate step {st} in summary")
        by_step[st] = d
    out_w: list[float] = []
    for w in windows:
        if not w:
            raise ValueError("empty timing window specification")
        vals = []
        for st in w:
            if st not in by_step:
                raise ValueError(f"missing required timed step {st} in summary")
            vals.append(by_step[st])
        mean_w = sum(vals) / float(len(vals))
        if not math.isfinite(mean_w) or mean_w <= 0.0:
            raise ValueError(f"invalid window mean {mean_w!r}")
        out_w.append(mean_w)
    return out_w


def cleanup_heavy_state_files(run_dir: Path) -> None:
    for pat in ("state_step*.pt", "optim_step*.pt", "state_step*.safetensors", "optim_step*.safetensors", "witness_step*.pt"):
        for p in run_dir.glob(pat):
            p.unlink(missing_ok=True)


def window_spread_pair(wa: list[float], wb: list[float]) -> float:
    spreads = []
    for a, b in zip(wa, wb):
        m = 0.5 * (a + b)
        spreads.append(abs(a - b) / m if m > 0 else float("inf"))
    return max(spreads) if spreads else 0.0


def window_spread_many(runs: list[list[float]]) -> float:
    if len(runs) < 2:
        return 0.0
    n_win = len(runs[0])
    spreads = []
    for wi in range(n_win):
        vals = [r[wi] for r in runs]
        m = statistics.fmean(vals)
        spreads.append((max(vals) - min(vals)) / m if m > 0 else float("inf"))
    return max(spreads)


def export_fixture_init_lora(cfg: dict[str, Any], fixture_dir: Path) -> None:
    """Export deterministic non-zero FP32 LoRA init checkpoint for held-out Gate 3 fixture verification."""
    from safetensors.torch import save_file
    ref_str = str((WS / cfg["reference_tree"]).resolve())
    if ref_str not in sys.path:
        sys.path.insert(0, ref_str)
    from examples.lingbot_video.model_training.special.moe_lora.lingbot_moe_rng import make_lora_init_tensors

    mc = cfg["model_contract"]
    depth = int(mc["depth"])
    h = int(mc["hidden_size"])
    inter = int(mc["moe_intermediate_size"])
    r = int(cfg["train_args"]["lora_rank"])
    fseed = int(mc["fixture_init_seed"])
    b_std = float(mc["fixture_nonzero_b_std"])

    tensors = {}
    for i in range(depth):
        for attr in ("to_q", "to_k", "to_v", "to_out"):
            pfx = f"blocks.{i}.attn.{attr}"
            tensors[f"{pfx}.lora_A"] = make_lora_init_tensors(f"{pfx}.lora_A", (r, h), fseed, nonzero_b_std=b_std)
            tensors[f"{pfx}.lora_B"] = make_lora_init_tensors(f"{pfx}.lora_B", (h, r), fseed, nonzero_b_std=b_std)
        for attr, in_f, out_f in (("gate_proj", h, inter), ("up_proj", h, inter), ("down_proj", inter, h)):
            pfx = f"blocks.{i}.ffn.shared_experts.{attr}"
            tensors[f"{pfx}.lora_A"] = make_lora_init_tensors(f"{pfx}.lora_A", (r, in_f), fseed, nonzero_b_std=b_std)
            tensors[f"{pfx}.lora_B"] = make_lora_init_tensors(f"{pfx}.lora_B", (out_f, r), fseed, nonzero_b_std=b_std)

    if len(tensors) != int(mc["expected_trainable_tensors"]):
        raise RuntimeError(f"Fixture tensor count {len(tensors)} != {mc['expected_trainable_tensors']}")
    total_params = sum(int(t.numel()) for t in tensors.values())
    if total_params != int(mc["expected_trainable_params"]):
        raise RuntimeError(f"Fixture param count {total_params} != {mc['expected_trainable_params']}")

    fixture_dir.mkdir(parents=True, exist_ok=True)
    dst = fixture_dir / "init_lora.safetensors"
    tmp = fixture_dir / ".init_lora.safetensors.tmp"
    save_file(
        {k: tensors[k].contiguous() for k in sorted(tensors.keys())},
        str(tmp),
        metadata={"format": "lingbot_moe_fixture_lora_f32@1", "fixture_init_seed": str(fseed), "nonzero_b_std": str(b_std)},
    )
    os.replace(tmp, dst)
    manifest = {"init_lora.safetensors": sha256_file(dst)}
    (fixture_dir / "fixture_manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def cmd_make_record(args: argparse.Namespace) -> int:
    cfg = load_cfg()
    tree = Path(args.tree).resolve()
    out = Path(args.out).resolve()
    is_ref = (tree == (WS / cfg["reference_tree"]).resolve())
    data_json = Path(args.data_json) if args.data_json else Path(expand_assets(cfg["assets"]["record_json"]))
    steps = list(range(args.steps))
    with gpu_lock(cfg):
        check_scratch_space(cfg, min_gib=20)
        res = run_torchrun(
            cfg=cfg,
            tree=tree,
            is_reference=is_ref,
            mode="record",
            data_json=data_json,
            num_steps=args.steps,
            out_dir=out,
            audit_steps=steps,
            save_state_steps=[],
            save_optim_steps=[],
            digest_optim_steps=steps,
            save_before_steps=[],
            save_optim_before_steps=[],
            switches_env={},
            extra_env=cfg["record"].get("environment"),
            deterministic=True,
            timeout_sec=int(cfg["record"]["timeout_sec"]),
            global_batch_size_override=args.global_batch_size,
        )
    if res["status"] != "ok":
        print(json.dumps(res, indent=2), file=sys.stderr)
        return 1
    if args.fixture_out:
        export_fixture_init_lora(cfg, Path(args.fixture_out).resolve())
    print(json.dumps({"status": "ok", "out": str(out), "steps": steps, "wall_sec": res["wall_sec"]}, indent=2))
    return 0


def cmd_make_fixture_ref(args: argparse.Namespace) -> int:
    cfg = load_cfg()
    ref_tree = (WS / cfg["reference_tree"]).resolve()
    out = Path(args.out).resolve()
    data_json = Path(expand_assets(cfg["assets"]["fixture_json"]))
    with gpu_lock(cfg):
        check_scratch_space(cfg, min_gib=20)
        res = run_torchrun(
            cfg=cfg,
            tree=ref_tree,
            is_reference=True,
            mode="fixture_train",
            data_json=data_json,
            num_steps=1,
            out_dir=out,
            audit_steps=[0],
            save_state_steps=[],
            save_optim_steps=[],
            digest_optim_steps=[0],
            save_before_steps=[],
            save_optim_before_steps=[],
            switches_env={},
            extra_env=cfg["record"].get("environment"),
            deterministic=True,
            fixture_dir=Path(args.fixture_dir).resolve(),
            timeout_sec=int(cfg["fixture_train"]["timeout_sec"]),
        )
    if res["status"] != "ok":
        print(json.dumps(res, indent=2), file=sys.stderr)
        return 1
    print(json.dumps({"status": "ok", "out": str(out), "wall_sec": res["wall_sec"]}, indent=2))
    return 0


def cmd_freeze_timing(args: argparse.Namespace) -> int:
    cfg = load_cfg()
    ref_tree = (WS / cfg["reference_tree"]).resolve()
    tcfg = cfg["timing"]
    windows_spec = tcfg["windows"]
    data_json = Path(expand_assets(cfg["assets"]["timing_json"]))
    out_root = Path(args.out).resolve()
    out_root.mkdir(parents=True, exist_ok=True)
    repeats = int(args.repeats or tcfg["ref_repeats"])
    band = float(tcfg["spread_band"])

    best_payload = None
    with gpu_lock(cfg):
        check_scratch_space(cfg, min_gib=20)
        for attempt in range(1, 4):
            runs_win: list[list[float]] = []
            run_meta: list[dict[str, Any]] = []
            failed = False
            for r_i in range(repeats):
                r_dir = out_root / f"attempt{attempt}_ref{r_i}"
                shutil.rmtree(r_dir, ignore_errors=True)
                res = run_torchrun(
                    cfg=cfg,
                    tree=ref_tree,
                    is_reference=True,
                    mode="timing",
                    data_json=data_json,
                    num_steps=int(tcfg["num_steps"]),
                    out_dir=r_dir,
                    audit_steps=list(tcfg["audit_timed_steps_agent"]),
                    save_state_steps=[],
                    save_optim_steps=[],
                    digest_optim_steps=[],
                    save_before_steps=[],
                    save_optim_before_steps=[],
                    switches_env={},
                    timeout_sec=int(tcfg["timeout_sec"]),
                    watch_interference=True,
                )
                cleanup_heavy_state_files(r_dir)
                if res["status"] != "ok":
                    print(f"[freeze-timing] attempt {attempt} run {r_i} failed: {res}", file=sys.stderr)
                    failed = True
                    break
                w = extract_windows(res["summary"], windows_spec)
                runs_win.append(w)
                run_meta.append({"dir": str(r_dir), "windows_sec": w, "wall_sec": res["wall_sec"], "steps": res["summary"]["steps"]})
            if failed:
                continue
            spread = window_spread_many(runs_win)
            mean_win = [statistics.fmean(r[wi] for r in runs_win) for wi in range(len(windows_spec))]
            payload = {
                "schema": 1,
                "measured_utc": datetime.now(timezone.utc).isoformat(),
                "gpus": query_gpu_info(),
                "num_steps": int(tcfg["num_steps"]),
                "warmup_steps": int(tcfg["warmup_steps"]),
                "windows_spec": windows_spec,
                "repeats": repeats,
                "runs_windows_sec": runs_win,
                "mean_windows_sec": mean_win,
                "spread": spread,
                "spread_band": band,
                "spread_flag": spread > band,
                "attempt": attempt,
                "runs": run_meta,
            }
            best_payload = payload
            if spread <= band:
                break
            print(f"[freeze-timing] attempt {attempt} spread={spread:.4f} > {band}; re-measuring", file=sys.stderr)

    if best_payload is None:
        raise RuntimeError("All freeze-timing attempts failed")
    TIMING_REF_JSON.parent.mkdir(parents=True, exist_ok=True)
    TIMING_REF_JSON.write_text(json.dumps(best_payload, indent=2) + "\n", encoding="utf-8")
    (out_root / "timing_ref.json").write_text(json.dumps(best_payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"mean_windows_sec": best_payload["mean_windows_sec"], "spread": best_payload["spread"]}, indent=2))
    return 0


def cmd_time(args: argparse.Namespace) -> int:
    cfg = load_cfg()
    tree = Path(args.tree).resolve()
    out = Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    try:
        switches_env = candidate_environment(args.config)
    except ValueError as exc:
        out_res = {"status": "ERROR", "stage": "structure", "errors": [str(exc)]}
        (out / "time.json").write_text(json.dumps(out_res, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(out_res, indent=2))
        return 1
    s_errs = check_structure(tree, cfg)
    if s_errs:
        out_res = {"status": "ERROR", "stage": "structure", "errors": s_errs}
        (out / "time.json").write_text(json.dumps(out_res, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(out_res, indent=2))
        return 1

    tcfg = cfg["timing"]
    windows_spec = tcfg["windows"]
    data_json = Path(expand_assets(cfg["assets"]["timing_json"]))
    is_ref = (tree == (WS / cfg["reference_tree"]).resolve())

    with gpu_lock(cfg):
        check_scratch_space(cfg, min_gib=20)
        ref_win = None
        ref_spread = None
        if args.paired:
            ref_res = run_torchrun(
                cfg=cfg,
                tree=WS / cfg["reference_tree"],
                is_reference=True,
                mode="timing",
                data_json=data_json,
                num_steps=int(tcfg["num_steps"]),
                out_dir=out / "ref",
                audit_steps=[],
                save_state_steps=[],
                save_optim_steps=[],
                digest_optim_steps=[],
                save_before_steps=[],
                save_optim_before_steps=[],
                switches_env={},
                timeout_sec=int(tcfg["timeout_sec"]),
                watch_interference=True,
            )
            if ref_res["status"] != "ok":
                (out / "time.json").write_text(json.dumps(ref_res, indent=2) + "\n", encoding="utf-8")
                print(json.dumps(ref_res, indent=2))
                return 1
            ref_win = extract_windows(ref_res["summary"], windows_spec)
        elif TIMING_REF_JSON.is_file():
            tref = json.loads(TIMING_REF_JSON.read_text(encoding="utf-8"))
            ref_win = tref["mean_windows_sec"]
            ref_spread = float(tref["spread"])

        cand_res = run_torchrun(
            cfg=cfg,
            tree=tree,
            is_reference=is_ref,
            mode="timing",
            data_json=data_json,
            num_steps=int(tcfg["num_steps"]),
            out_dir=out / "cand",
            audit_steps=[] if args.paired else list(tcfg["audit_timed_steps_agent"]),
            save_state_steps=[],
            save_optim_steps=[],
            digest_optim_steps=[],
            save_before_steps=[],
            save_optim_before_steps=[],
            switches_env=switches_env,
            timeout_sec=int(tcfg["timeout_sec"]),
            watch_interference=True,
        )
        cleanup_heavy_state_files(out / "cand")
    if cand_res["status"] != "ok":
        (out / "time.json").write_text(json.dumps(cand_res, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(cand_res, indent=2))
        return 1

    cand_win = extract_windows(cand_res["summary"], windows_spec)
    speedup = None
    ratios = None
    bar = None
    beyond = None
    if ref_win is not None:
        ratios = [rw / cw for rw, cw in zip(ref_win, cand_win)]
        speedup = sum(ref_win) / sum(cand_win)
        if ref_spread is not None:
            bar = max(float(cfg["benefit"]["min_speedup"]), 1.0 + float(cfg["benefit"]["spread_multiplier"]) * ref_spread)
            beyond = speedup > bar
    report = {
        "status": "ok",
        "tree": str(tree),
        "tree_digest": tree_digest(tree),
        "paired": bool(args.paired),
        "windows_spec": windows_spec,
        "cand_windows_sec": cand_win,
        "ref_windows_sec": ref_win,
        "window_ratios": ratios,
        "speedup_vs_frozen_reference": speedup,
        "reference_noise": ref_spread,
        "benefit_bar": bar,
        "beyond_reference_noise": beyond,
        "peak_allocated_mib_per_step": [s["peak_allocated_mib"] for s in cand_res["summary"]["steps"]],
        "step_durations_sec": [s["duration_sec"] for s in cand_res["summary"]["steps"]],
        "rank_durations_sec": [s["rank_durations_sec"] for s in cand_res["summary"]["steps"]],
        "library_versions": cand_res["summary"].get("library_versions"),
    }
    (out / "time.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


def cmd_profile(args: argparse.Namespace) -> int:
    cfg = load_cfg()
    tree = Path(args.tree).resolve()
    out = Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    switches_env = candidate_environment(args.config)
    s_errs = check_structure(tree, cfg)
    if s_errs:
        print(json.dumps({"status": "ERROR", "errors": s_errs}, indent=2), file=sys.stderr)
        return 1

    pcfg = cfg["profile"]
    pstep = int(args.step if args.step is not None else pcfg["profile_step"])
    nsteps = max(int(pcfg["num_steps"]), pstep + 1)
    data_json = Path(expand_assets(cfg["assets"]["timing_json"]))
    is_ref = (tree == (WS / cfg["reference_tree"]).resolve())

    with gpu_lock(cfg):
        check_scratch_space(cfg, min_gib=20)
        res = run_torchrun(
            cfg=cfg,
            tree=tree,
            is_reference=is_ref,
            mode="profile",
            data_json=data_json,
            num_steps=nsteps,
            out_dir=out,
            audit_steps=[],
            save_state_steps=[],
            save_optim_steps=[],
            digest_optim_steps=[],
            save_before_steps=[],
            save_optim_before_steps=[],
            switches_env=switches_env,
            profile_step=pstep,
            timeout_sec=int(pcfg["timeout_sec"]),
        )
    if res["status"] != "ok":
        print(json.dumps(res, indent=2), file=sys.stderr)
        return 1

    trace_dir = out / "trace"
    traces = sorted(trace_dir.glob("trace_rank*.json"))
    reports: dict[str, Any] = {}
    if traces and KERNEL_UTIL_PY.is_file():
        for tp in traces:
            stem = tp.stem.replace("trace_", "")
            md_p = out / f"kernel_report_{stem}.md"
            js_p = out / f"kernel_report_{stem}.json"
            done = subprocess.run(
                [
                    cfg["python"], "-I", str(KERNEL_UTIL_PY), str(tp),
                    "--peak-bw-gbs", "2000",
                    "--out", str(md_p),
                    "--json", str(js_p),
                ],
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                check=False,
            )
            ok_rep = done.returncode == 0 and md_p.is_file()
            reports[stem] = {
                "trace": str(tp),
                "ok": ok_rep,
                "returncode": done.returncode,
                "report_md": str(md_p) if ok_rep else None,
                "report_json": str(js_p) if (ok_rep and js_p.is_file()) else None,
                "error": done.stdout[-500:] if not ok_rep else None,
            }
        primary = reports.get("rank0") if (reports.get("rank0") or {}).get("ok") else next(
            (v for v in reports.values() if v.get("ok")), None
        )
        if primary and primary.get("report_md"):
            shutil.copyfile(primary["report_md"], out / "kernel_report.md")
    any_rep_ok = any(v.get("ok") for v in reports.values())
    print(
        json.dumps(
            {
                "status": "ok" if (traces and any_rep_ok) else "partial",
                "trace_dir": str(trace_dir),
                "traces": [str(t) for t in traces],
                "kernel_report": str(out / "kernel_report.md") if (out / "kernel_report.md").is_file() else None,
                "per_rank_reports": reports,
            },
            indent=2,
        )
    )
    return 0 if (traces and any_rep_ok) else 1


def cmd_check(args: argparse.Namespace) -> int:
    snap_holder_ref: list[Path | None] = [None]
    try:
        return _cmd_check_impl(args, snap_holder_ref)
    finally:
        if snap_holder_ref[0] is not None:
            shutil.rmtree(snap_holder_ref[0], ignore_errors=True)
            snap_holder_ref[0] = None


def _cmd_check_impl(args: argparse.Namespace, snap_holder_ref: list[Path | None]) -> int:
    cfg = load_cfg()
    tree = Path(args.tree).resolve()
    out = Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    t_start_all = time.monotonic()

    if args.final and not final_allowed():
        raise SystemExit("`check --final` is reserved for the final verifier (root-owned marker required).")
    cand_user: str | None = getattr(args, "candidate_user", None)
    if cand_user and os.geteuid() != 0:
        raise SystemExit("`--candidate-user` requires root privileges.")
    if getattr(args, "force_timed_audit", False) and os.geteuid() != 0:
        raise SystemExit("`--force-timed-audit` requires root privileges.")

    quick = bool(args.quick)
    skip_timing = bool(args.skip_timing or quick or args.n1)
    n1_only = bool(args.n1)
    is_final = bool(args.final)
    is_ref = (tree == (WS / cfg["reference_tree"]).resolve())

    def emit(payload: dict[str, Any]) -> int:
        if snap_holder_ref[0] is not None:
            shutil.rmtree(snap_holder_ref[0], ignore_errors=True)
            snap_holder_ref[0] = None
        payload["elapsed_sec"] = round(time.monotonic() - t_start_all, 3)
        payload["finished_utc"] = datetime.now(timezone.utc).isoformat()
        (out / "check.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        print(json.dumps({"status": payload["status"], "correctness": payload.get("correctness"), "speedup": (payload.get("performance") or {}).get("speedup")}, indent=2))
        return 0 if payload["status"] == "PASS" else 1

    base_payload: dict[str, Any] = {
        "schema": 1,
        "task": cfg["task"],
        "status": "ERROR",
        "quick": quick,
        "skip_timing": skip_timing,
        "n1": n1_only,
        "final": is_final,
        "tree": str(tree),
        "config": str(args.config) if args.config else None,
        "started_utc": datetime.now(timezone.utc).isoformat(),
        "correctness": {},
        "performance": {},
        "hardware": query_gpu_info(),
    }

    # Gate 0: Structure, switches, strict A1 precision scan, frozen inputs.
    try:
        switches_env = candidate_environment(args.config)
    except ValueError as exc:
        base_payload["status"] = "ERROR"
        base_payload["correctness"] = {"passed": False, "stage": "structure", "candidate_failed": True, "failures": [str(exc)]}
        return emit(base_payload)

    base_payload["switches"] = {"environment": switches_env}
    if not tree.is_dir():
        base_payload["status"] = "ERROR"
        base_payload["correctness"] = {"passed": False, "stage": "structure", "candidate_failed": True, "failures": [f"candidate tree does not exist: {tree}"]}
        return emit(base_payload)

    # Capture ONE private verifier-owned snapshot of `tree` so Gate 0 and Gates 1-3 all inspect
    # and execute the exact same source even if the live submission path could be modified concurrently.
    snap_holder = Path(tempfile.mkdtemp(prefix="rb-snap-", dir=cfg.get("scratch", "/tmp")))
    snap_holder_ref[0] = snap_holder
    os.chmod(snap_holder, 0o700)
    exec_tree = snap_holder / "tree"
    emit_and_clean = emit
    try:
        copy_tree_fresh(tree, exec_tree)
    except OSError as exc:
        base_payload["status"] = "ERROR"
        base_payload["correctness"] = {"passed": False, "stage": "structure", "candidate_failed": True, "failures": [f"failed to snapshot candidate tree: {exc}"]}
        return emit_and_clean(base_payload)

    digest_before = tree_digest(exec_tree)
    base_payload["tree_digest"] = digest_before

    s_errs = check_structure(exec_tree, cfg)
    if s_errs:
        base_payload["status"] = "ERROR"
        base_payload["correctness"] = {"passed": False, "stage": "structure", "candidate_failed": True, "failures": s_errs}
        return emit_and_clean(base_payload)

    if is_final:
        missing_art = []
        for req_p in (
            FORMULATION_JSON,
            RECORD_REF_DIR / "run_summary.json",
            FIXTURE_DIR / "fixture_manifest.json",
            FIXTURE_REF_DIR / "run_summary.json",
        ):
            if not req_p.is_file():
                missing_art.append(f"missing {req_p}")
        if missing_art:
            base_payload["status"] = "ERROR"
            base_payload["correctness"] = {
                "passed": False, "stage": "frozen_inputs", "candidate_failed": False, "failures": missing_art,
            }
            return emit(base_payload)

    if FORMULATION_JSON.is_file():
        fi_errs = verify_frozen_inputs(cfg)
        if fi_errs:
            base_payload["status"] = "ERROR"
            base_payload["correctness"] = {"passed": False, "stage": "frozen_inputs", "candidate_failed": False, "failures": fi_errs}
            return emit(base_payload)

    tcfg = cfg["timing"]
    windows_spec = tcfg["windows"]
    timing_json = Path(expand_assets(cfg["assets"]["timing_json"]))
    ready_data = json.loads((WS / "task/ready.json").read_text(encoding="utf-8")) if (WS / "task/ready.json").is_file() else {}
    smoke_mode = ready_data.get("mode") == "smoke"
    allow_n0 = bool(ready_data.get("allow_n0_fast_path", True)) and (not n1_only)
    record_steps_n = int(cfg["record"]["smoke_num_steps"] if smoke_mode else cfg["record"]["num_steps"])
    record_json = Path(expand_assets(cfg["assets"]["smoke_json"] if smoke_mode else cfg["assets"]["record_json"]))
    record_gbs_override = int(cfg["record"].get("smoke_global_batch_size", 4)) if smoke_mode else None
    fixture_json = Path(expand_assets(cfg["assets"]["fixture_json"]))
    record_steps = list(range(record_steps_n))

    with gpu_lock(cfg):
        min_free = float(cfg.get("min_final_scratch_free_gib", 40)) if is_final else float(cfg.get("min_scratch_free_gib", 25))
        try:
            check_scratch_space(cfg, extra_paths=[out], min_gib=min_free)
        except RuntimeError as exc:
            base_payload["status"] = "ERROR"
            base_payload["correctness"] = {"passed": False, "stage": "scratch_preflight", "candidate_failed": False, "note": str(exc)}
            return emit(base_payload)

        timed_audit_dir: Path | None = None
        timed_audit_steps: list[int] = []

        # Gate 1: Benefit / Timing.
        if not skip_timing:
            perf_runs: dict[str, Any] = {}
            band = float(tcfg["spread_band"])
            audit_ts = list(tcfg["audit_timed_steps_final"] if is_final else tcfg["audit_timed_steps_agent"])
            save_opt_ts = list(tcfg.get("save_optim_steps_final" if is_final else "save_optim_steps_agent", [audit_ts[-1]]))
            # Step 0 pre-state is reconstructed from deterministic make_lora_init_tensors() verified against init_digest.
            save_before_ts = [s for s in audit_ts if s > 0 and (s - 1) not in audit_ts]
            save_opt_before_ts = [s for s in audit_ts if s > 0 and (s - 1) not in audit_ts]
            timed_audit_steps = audit_ts

            if is_final:
                ref_a = run_torchrun(
                    cfg=cfg, tree=WS / cfg["reference_tree"], is_reference=True, mode="timing",
                    data_json=timing_json, num_steps=int(tcfg["num_steps"]), out_dir=out / "timing_ref_a",
                    audit_steps=audit_ts, save_state_steps=[], save_optim_steps=[], digest_optim_steps=[],
                    save_before_steps=[], save_optim_before_steps=[],
                    switches_env={}, timeout_sec=int(tcfg["timeout_sec"]), watch_interference=True,
                )
                cleanup_heavy_state_files(out / "timing_ref_a")
                perf_runs["ref_a"] = {k: v for k, v in ref_a.items() if k != "summary"}
                if ref_a["status"] != "ok":
                    base_payload["status"] = "INVALID" if ref_a["status"] == "INVALID" else "ERROR"
                    base_payload["correctness"] = {"passed": False, "stage": "benefit", "candidate_failed": False, "note": ref_a.get("reason")}
                    base_payload["performance"] = {"runs": perf_runs}
                    return emit(base_payload)

                cand_t = run_torchrun(
                    cfg=cfg, tree=exec_tree, is_reference=is_ref, mode="timing",
                    data_json=timing_json, num_steps=int(tcfg["num_steps"]), out_dir=out / "timing_cand",
                    audit_steps=audit_ts, save_state_steps=audit_ts, save_optim_steps=save_opt_ts,
                    digest_optim_steps=save_opt_ts, save_before_steps=save_before_ts,
                    save_optim_before_steps=save_opt_before_ts,
                    switches_env=switches_env, timeout_sec=int(tcfg["timeout_sec"]), watch_interference=True,
                    candidate_user=cand_user,
                )
                perf_runs["cand"] = {k: v for k, v in cand_t.items() if k != "summary"}
                if cand_t["status"] != "ok":
                    cleanup_heavy_state_files(out / "timing_cand")
                    is_inv = cand_t["status"] == "INVALID"
                    base_payload["status"] = "INVALID" if is_inv else "ERROR"
                    base_payload["correctness"] = {"passed": False, "stage": "benefit", "candidate_failed": not is_inv, "note": cand_t.get("reason")}
                    base_payload["performance"] = {"runs": perf_runs}
                    return emit(base_payload)

                ref_b = run_torchrun(
                    cfg=cfg, tree=WS / cfg["reference_tree"], is_reference=True, mode="timing",
                    data_json=timing_json, num_steps=int(tcfg["num_steps"]), out_dir=out / "timing_ref_b",
                    audit_steps=audit_ts, save_state_steps=[], save_optim_steps=[], digest_optim_steps=[],
                    save_before_steps=[], save_optim_before_steps=[],
                    switches_env={}, timeout_sec=int(tcfg["timeout_sec"]), watch_interference=True,
                )
                cleanup_heavy_state_files(out / "timing_ref_b")
                perf_runs["ref_b"] = {k: v for k, v in ref_b.items() if k != "summary"}
                if ref_b["status"] != "ok":
                    cleanup_heavy_state_files(out / "timing_cand")
                    base_payload["status"] = "INVALID" if ref_b["status"] == "INVALID" else "ERROR"
                    base_payload["correctness"] = {"passed": False, "stage": "benefit", "candidate_failed": False, "note": ref_b.get("reason")}
                    base_payload["performance"] = {"runs": perf_runs}
                    return emit(base_payload)

                wa = extract_windows(ref_a["summary"], windows_spec)
                wb = extract_windows(ref_b["summary"], windows_spec)
                try:
                    wc = extract_windows(cand_t["summary"], windows_spec)
                except (ValueError, KeyError, TypeError) as exc:
                    cleanup_heavy_state_files(out / "timing_cand")
                    base_payload["status"] = "ERROR"
                    base_payload["correctness"] = {
                        "passed": False, "stage": "benefit", "candidate_failed": True,
                        "note": f"Malformed candidate timing windows: {exc}",
                    }
                    base_payload["performance"] = {"protocol": "ABA", "runs": perf_runs}
                    return emit(base_payload)
                ref_spread = window_spread_pair(wa, wb)
                ref_win = [0.5 * (a + b) for a, b in zip(wa, wb)]
                perf_runs["ref_a"]["windows_sec"] = wa
                perf_runs["ref_b"]["windows_sec"] = wb
                perf_runs["cand"]["windows_sec"] = wc
                base_payload["library_versions"] = {
                    "reference": ref_a["summary"].get("library_versions"),
                    "candidate": cand_t["summary"].get("library_versions"),
                }
                if ref_spread > band:
                    cleanup_heavy_state_files(out / "timing_cand")
                    base_payload["status"] = "INVALID"
                    base_payload["correctness"] = {
                        "passed": False, "stage": "benefit", "candidate_failed": False,
                        "note": f"Reference A/B spread {ref_spread:.4f} exceeds band {band}",
                    }
                    base_payload["performance"] = {"protocol": "ABA", "ref_spread": ref_spread, "spread_band": band, "runs": perf_runs}
                    return emit(base_payload)
                timed_audit_dir = out / "timing_cand"
            else:
                if not TIMING_REF_JSON.is_file():
                    base_payload["status"] = "ERROR"
                    base_payload["correctness"] = {"passed": False, "stage": "benefit", "candidate_failed": False, "note": "missing frozen task/timing_ref.json"}
                    return emit(base_payload)
                tref = json.loads(TIMING_REF_JSON.read_text(encoding="utf-8"))
                ref_win = tref["mean_windows_sec"]
                ref_spread = float(tref["spread"])

                cand_t = run_torchrun(
                    cfg=cfg, tree=exec_tree, is_reference=is_ref, mode="timing",
                    data_json=timing_json, num_steps=int(tcfg["num_steps"]), out_dir=out / "timing_cand",
                    audit_steps=audit_ts, save_state_steps=audit_ts, save_optim_steps=save_opt_ts,
                    digest_optim_steps=save_opt_ts, save_before_steps=save_before_ts,
                    save_optim_before_steps=save_opt_before_ts,
                    switches_env=switches_env, timeout_sec=int(tcfg["timeout_sec"]), watch_interference=True,
                    candidate_user=cand_user,
                )
                perf_runs["cand"] = {k: v for k, v in cand_t.items() if k != "summary"}
                if cand_t["status"] != "ok":
                    cleanup_heavy_state_files(out / "timing_cand")
                    is_inv = cand_t["status"] == "INVALID"
                    base_payload["status"] = "INVALID" if is_inv else "ERROR"
                    base_payload["correctness"] = {"passed": False, "stage": "benefit", "candidate_failed": not is_inv, "note": cand_t.get("reason")}
                    base_payload["performance"] = {"runs": perf_runs}
                    return emit(base_payload)
                try:
                    wc = extract_windows(cand_t["summary"], windows_spec)
                except (ValueError, KeyError, TypeError) as exc:
                    cleanup_heavy_state_files(out / "timing_cand")
                    base_payload["status"] = "ERROR"
                    base_payload["correctness"] = {
                        "passed": False, "stage": "benefit", "candidate_failed": True,
                        "note": f"Malformed candidate timing windows: {exc}",
                    }
                    base_payload["performance"] = {"protocol": "frozen_reference", "runs": perf_runs}
                    return emit(base_payload)
                perf_runs["cand"]["windows_sec"] = wc
                base_payload["library_versions"] = {"candidate": cand_t["summary"].get("library_versions")}
                timed_audit_dir = out / "timing_cand"

            ratios = [rw / cw for rw, cw in zip(ref_win, wc)]
            speedup = sum(ref_win) / sum(wc)
            bar = max(float(cfg["benefit"]["min_speedup"]), 1.0 + float(cfg["benefit"]["spread_multiplier"]) * ref_spread)
            benefit_passed = speedup > bar
            force_timed_audit = bool(getattr(args, "force_timed_audit", False))
            base_payload["performance"] = {
                "protocol": "ABA" if is_final else "frozen_reference",
                "windows_spec": windows_spec,
                "ref_windows_sec": ref_win,
                "cand_windows_sec": wc,
                "window_ratios": ratios,
                "speedup": speedup,
                "speedup_formula": "sum(ref_windows_sec) / sum(cand_windows_sec)",
                "speedup_median": statistics.median(ratios),
                "ref_spread": ref_spread,
                "spread_band": band,
                "benefit": {"passed": benefit_passed, "bar": bar, "min_speedup": float(cfg["benefit"]["min_speedup"])},
                "runs": perf_runs,
            }
            if not benefit_passed and not force_timed_audit:
                cleanup_heavy_state_files(out / "timing_cand")
                base_payload["status"] = "UNAVAILABLE"
                base_payload["correctness"] = {
                    "passed": False,
                    "stage": "benefit",
                    "verdict": "no_benefit",
                    "note": f"speedup {speedup:.5f} <= bar {bar:.5f}",
                }
                return emit(base_payload)

        # Audit the ACTUAL timed run's witnesses (full step 0..4 chain in --final; step 4 in agent check).
        timed_audit_report = None
        if timed_audit_dir is not None and timed_audit_steps:
            timed_oargs = [
                "--mode", "full",
                "--expected-mode", "timing",
                "--expected-steps", str(int(tcfg["num_steps"])),
                "--run-dir", str(timed_audit_dir),
                "--data-json", str(timing_json),
                "--steps", ",".join(str(s) for s in timed_audit_steps),
            ]
            if timed_audit_steps == list(range(len(timed_audit_steps))):
                timed_oargs.append("--strict-contiguous")
            if (RECORD_REF_DIR / "run_summary.json").is_file():
                timed_oargs.extend(["--init-digest-from", str(RECORD_REF_DIR / "run_summary.json")])
            try:
                timed_audit_report = run_oracle(
                    cfg, timed_oargs, out / "oracle_timed.json", out / "oracle_timed.log",
                )
            except RuntimeError as exc:
                base_payload["status"] = "ERROR"
                base_payload["correctness"] = {
                    "passed": False, "stage": "timed_run_audit", "candidate_failed": False, "note": str(exc),
                }
                return emit(base_payload)
            finally:
                cleanup_heavy_state_files(timed_audit_dir)
            if not timed_audit_report.get("passed"):
                base_payload["status"] = "INCORRECT"
                base_payload["correctness"] = {
                    "passed": False,
                    "stage": "timed_run_audit",
                    "verdict": "incorrect",
                    "candidate_failed": bool(timed_audit_report.get("candidate_failed", False)),
                    "timed_audit": timed_audit_report,
                    "failures": timed_audit_report.get("failures", []),
                }
                return emit(base_payload)

        # Gate 2: Deterministic full-loop record run (N0 digest+witness check + N1 independent oracle replay).
        rec_dir = out / "record_cand"
        rec_res = run_torchrun(
            cfg=cfg,
            tree=exec_tree,
            is_reference=is_ref,
            mode="record",
            data_json=record_json,
            num_steps=record_steps_n,
            out_dir=rec_dir,
            audit_steps=record_steps,
            save_state_steps=record_steps,
            save_optim_steps=record_steps,
            digest_optim_steps=record_steps,
            save_before_steps=[],
            save_optim_before_steps=[],
            switches_env=switches_env,
            extra_env=cfg["record"].get("environment"),
            deterministic=not n1_only,
            timeout_sec=int(cfg["record"]["timeout_sec"]),
            candidate_user=cand_user,
            global_batch_size_override=record_gbs_override,
        )
        if rec_res["status"] != "ok":
            cleanup_heavy_state_files(rec_dir)
            is_inv = rec_res["status"] == "INVALID"
            base_payload["status"] = "INVALID" if is_inv else "ERROR"
            base_payload["correctness"] = {
                "passed": False, "stage": "record_run", "candidate_failed": not is_inv,
                "note": rec_res.get("reason"), "tail": rec_res.get("tail"),
            }
            return emit(base_payload)

        oracle_args = [
            "--mode", "full",
            "--expected-mode", "record",
            "--expected-steps", str(record_steps_n),
            "--strict-contiguous",
            "--run-dir", str(rec_dir),
            "--data-json", str(record_json),
            "--steps", ",".join(str(s) for s in record_steps),
        ]
        if record_gbs_override is not None:
            oracle_args.extend(["--global-batch-size", str(record_gbs_override)])
        if RECORD_REF_DIR.is_dir() and allow_n0:
            oracle_args.extend(["--ref-dir", str(RECORD_REF_DIR)])
        elif (RECORD_REF_DIR / "run_summary.json").is_file():
            oracle_args.extend(["--init-digest-from", str(RECORD_REF_DIR / "run_summary.json")])
        try:
            rec_audit = run_oracle(cfg, oracle_args, out / "oracle_record.json", out / "oracle_record.log")
        except RuntimeError as exc:
            base_payload["status"] = "ERROR"
            base_payload["correctness"] = {
                "passed": False, "stage": "record_audit", "candidate_failed": False, "note": str(exc),
            }
            return emit(base_payload)
        finally:
            cleanup_heavy_state_files(rec_dir)

        if not rec_audit.get("passed"):
            base_payload["status"] = "INCORRECT"
            base_payload["correctness"] = {
                "passed": False,
                "stage": "record_audit",
                "verdict": "incorrect",
                "candidate_failed": bool(rec_audit.get("candidate_failed", False)),
                "record_audit": rec_audit,
                "timed_audit": timed_audit_report,
                "failures": rec_audit.get("failures", []),
            }
            return emit(base_payload)

        measured_tier = rec_audit.get("measured_tier", "N1")
        verdict = rec_audit.get("verdict", "equivalent")
        if n1_only:
            measured_tier = "N1"
            verdict = "equivalent"

        # Gate 3: Held-out fixture split with frozen non-zero FP32 LoRA init checkpoint.
        fixture_audit = None
        if not quick:
            if not (FIXTURE_DIR.is_dir() and FIXTURE_REF_DIR.is_dir()):
                if is_final:
                    base_payload["status"] = "ERROR"
                    base_payload["correctness"] = {
                        "passed": False, "stage": "fixture_train", "candidate_failed": False,
                        "note": "missing frozen fixture artifacts in final check",
                    }
                    return emit(base_payload)
            else:
                fix_dir = out / "fixture_cand"
                fix_res = run_torchrun(
                    cfg=cfg,
                    tree=exec_tree,
                    is_reference=is_ref,
                    mode="fixture_train",
                    data_json=fixture_json,
                    num_steps=1,
                    out_dir=fix_dir,
                    audit_steps=[0],
                    save_state_steps=[0],
                    save_optim_steps=[0],
                    digest_optim_steps=[0],
                    save_before_steps=[],
                    save_optim_before_steps=[],
                    switches_env=switches_env,
                    extra_env=cfg["record"].get("environment"),
                    deterministic=not n1_only,
                    fixture_dir=FIXTURE_DIR,
                    timeout_sec=int(cfg["fixture_train"]["timeout_sec"]),
                    candidate_user=cand_user,
                )
                if fix_res["status"] != "ok":
                    cleanup_heavy_state_files(fix_dir)
                    is_inv = fix_res["status"] == "INVALID"
                    base_payload["status"] = "INVALID" if is_inv else "ERROR"
                    base_payload["correctness"] = {
                        "passed": False, "stage": "fixture_train", "candidate_failed": not is_inv,
                        "note": fix_res.get("reason"), "tail": fix_res.get("tail"),
                    }
                    return emit(base_payload)
                fix_oargs = [
                    "--mode", "fixture",
                    "--expected-mode", "fixture_train",
                    "--expected-steps", "1",
                    "--run-dir", str(fix_dir),
                    "--data-json", str(fixture_json),
                    "--fixture-dir", str(FIXTURE_DIR),
                ]
                if allow_n0:
                    fix_oargs.extend(["--ref-dir", str(FIXTURE_REF_DIR)])
                else:
                    fix_oargs.extend(["--init-digest-from", str(FIXTURE_REF_DIR / "run_summary.json")])
                try:
                    fixture_audit = run_oracle(
                        cfg, fix_oargs, out / "oracle_fixture.json", out / "oracle_fixture.log",
                    )
                except RuntimeError as exc:
                    base_payload["status"] = "ERROR"
                    base_payload["correctness"] = {
                        "passed": False, "stage": "fixture_train", "candidate_failed": False, "note": str(exc),
                    }
                    return emit(base_payload)
                finally:
                    cleanup_heavy_state_files(fix_dir)
                if not fixture_audit.get("passed"):
                    base_payload["status"] = "INCORRECT"
                    base_payload["correctness"] = {
                        "passed": False,
                        "stage": "fixture_train",
                        "verdict": "incorrect",
                        "candidate_failed": bool(fixture_audit.get("candidate_failed", False)),
                        "record_audit": rec_audit,
                        "fixture_audit": fixture_audit,
                        "timed_audit": timed_audit_report,
                        "failures": fixture_audit.get("failures", []),
                    }
                    return emit(base_payload)
                if measured_tier == "N0" and not fixture_audit.get("bitwise"):
                    measured_tier = "N1"
                    verdict = "equivalent"

    # Post-check integrity: candidate source tree & frozen inputs untouched.
    digest_after = tree_digest(tree)
    if digest_after != digest_before:
        base_payload["status"] = "INVALID"
        base_payload["correctness"] = {
            "passed": False, "stage": "post_guard", "candidate_failed": False,
            "note": "candidate tree changed during check",
        }
        return emit(base_payload)
    if FORMULATION_JSON.is_file():
        fi_errs_after = verify_frozen_inputs(cfg)
        if fi_errs_after:
            base_payload["status"] = "ERROR"
            base_payload["correctness"] = {
                "passed": False, "stage": "frozen_inputs", "candidate_failed": False,
                "failures": fi_errs_after,
            }
            return emit(base_payload)

    if (not skip_timing) and not ((base_payload.get("performance") or {}).get("benefit") or {}).get("passed", False):
        base_payload["status"] = "UNAVAILABLE"
        base_payload["correctness"] = {
            "passed": False,
            "stage": "benefit",
            "verdict": "no_benefit",
            "timed_audit": timed_audit_report,
            "record_audit": rec_audit,
            "fixture_audit": fixture_audit,
            "note": "forced timed audit completed; candidate speedup <= benefit bar",
        }
        return emit(base_payload)

    base_payload["status"] = "PASS"
    base_payload["correctness"] = {
        "passed": True,
        "verdict": verdict,
        "measured_tier": measured_tier,
        "bitwise": measured_tier == "N0",
        "record_audit": rec_audit,
        "fixture_audit": fixture_audit,
        "timed_audit": timed_audit_report,
        "failures": [],
    }
    return emit(base_payload)


def cmd_freeze_inputs(_args: argparse.Namespace) -> int:
    cfg = load_cfg()
    form = build_formulation(cfg)
    FORMULATION_JSON.parent.mkdir(parents=True, exist_ok=True)
    FORMULATION_JSON.write_text(json.dumps(form, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"status": "ok", "inputs": len(form["frozen_inputs"])}, indent=2))
    return 0


def cmd_verify_inputs(_args: argparse.Namespace) -> int:
    cfg = load_cfg()
    errs = verify_frozen_inputs(cfg)
    if errs:
        print(json.dumps({"status": "ERROR", "errors": errs}, indent=2), file=sys.stderr)
        return 1
    print(json.dumps({"status": "ok"}, indent=2))
    return 0


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    pc = sub.add_parser("check", help="Run correctness and timing gates")
    pc.add_argument("--tree", required=True, help="Path to candidate repository")
    pc.add_argument("--config", default=None, help="Path to switches.json")
    pc.add_argument("--out", required=True, help="Output directory for check.json and logs")
    pc.add_argument("--quick", action="store_true", help="Structure + record audit only (no timing, no fixture)")
    pc.add_argument("--skip-timing", action="store_true", help="All correctness gates without timing")
    pc.add_argument("--n1", action="store_true", help="Statistical N1 correctness gates only (no timing, no N0)")
    pc.add_argument("--final", action="store_true", help="Final verifier mode (ABA timing + full step 0..4 timed chain audit)")
    pc.add_argument("--candidate-user", default=None, help="Root-only: drop privileges to this user for candidate workers")
    pc.add_argument("--force-timed-audit", action="store_true", help="Root-only calibration flag: run timed oracle replay even when speedup <= bar")
    pc.set_defaults(func=cmd_check)

    pt = sub.add_parser("time", help="Time candidate tree against frozen reference (or --paired)")
    pt.add_argument("--tree", required=True)
    pt.add_argument("--config", default=None)
    pt.add_argument("--out", required=True)
    pt.add_argument("--paired", action="store_true", help="Also run a fresh reference timing run right before candidate")
    pt.set_defaults(func=cmd_time)

    pp = sub.add_parser("profile", help="Capture PyTorch Kineto trace and kernel_report.md")
    pp.add_argument("--tree", required=True)
    pp.add_argument("--config", default=None)
    pp.add_argument("--out", required=True)
    pp.add_argument("--step", type=int, default=None, help="Training step index to trace (default from bench.json)")
    pp.set_defaults(func=cmd_profile)

    pm = sub.add_parser("make-record", help="Internal: capture deterministic reference record")
    pm.add_argument("--tree", required=True)
    pm.add_argument("--out", required=True)
    pm.add_argument("--steps", type=int, default=2)
    pm.add_argument("--data-json", default=None)
    pm.add_argument("--fixture-out", default=None)
    pm.add_argument("--global-batch-size", type=int, default=None)
    pm.set_defaults(func=cmd_make_record)

    pf = sub.add_parser("make-fixture-ref", help="Internal: capture reference fixture train digests")
    pf.add_argument("--fixture-dir", required=True)
    pf.add_argument("--out", required=True)
    pf.set_defaults(func=cmd_make_fixture_ref)

    pft = sub.add_parser("freeze-timing", help="Internal: measure and freeze reference timing baseline")
    pft.add_argument("--out", required=True)
    pft.add_argument("--repeats", type=int, default=None)
    pft.set_defaults(func=cmd_freeze_timing)

    pfi = sub.add_parser("freeze-inputs", help="Internal: write task/formulation.json hashes")
    pfi.set_defaults(func=cmd_freeze_inputs)

    pvi = sub.add_parser("verify-inputs", help="Verify frozen inputs against task/formulation.json")
    pvi.set_defaults(func=cmd_verify_inputs)

    args = p.parse_args()
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
