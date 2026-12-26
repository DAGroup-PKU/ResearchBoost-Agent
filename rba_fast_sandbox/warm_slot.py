"""Unified Pre-Warmed Worker & Unix-Socket Probe Daemon (`WarmProbeSlot`, `WarmProbeDaemon`).

Unifies `fast_sandbox_daemon.py:WarmWorkerSlot` and `bench_warm_daemon.py:WarmWorkerSlot`:
  - `cpu` mode: Pre-warmed Zygote (`os.fork()` per probe, 0 GPU lease, ~5ms startup + OS isolation),
    plus optional persistent single-worker mode (`fork_per_call=False`).
  - `gpu` mode: Persistent Warm-CUDA worker slot (pre-imported `torch`, `triton`, `numpy`, warmed
    CUDA context & cuBLAS handle) with short idle auto-timeout (default 45s) and instant
    `WarmProbeDaemon.stop_all()` shutdown before `submit` / `--final` / `--cold`.
  - PEP-420 `_NamespacePath`-safe reverse-depth `sys.modules` candidate eviction:
    Evicts candidate repo modules, PEP-420 namespace packages backed by candidate trees, probe scripts,
    and synthetic stubs while preserving stdlib & `site-packages` / `dist-packages` C++ extensions
    (protecting process-global `TORCH_LIBRARY` registrations).
  - Clears `linecache`, resets `torch._dynamo`, invalidates `importlib` caches, runs `gc.collect()`,
    and calls `torch.cuda.synchronize(); torch.cuda.empty_cache()` after each call.
  - Content-addressed SHA1 result cache + automatic crash/timeout supervisor respawn.
"""
from __future__ import annotations

import argparse
import collections
import gc
import hashlib
import importlib
import io
import json
import linecache
import os
import runpy
import select
import signal
import socket
import struct
import subprocess
import sys
import sysconfig
import tempfile
import threading
import time
import traceback
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from typing import Any, Iterable

PKG_ROOT = str(Path(__file__).resolve().parents[1])
if PKG_ROOT not in sys.path:
    sys.path.insert(0, PKG_ROOT)

from rba_fast_sandbox.cache_env import configure_compile_cache_env  # noqa: E402
from rba_fast_sandbox.cow import (  # noqa: E402
    DEFAULT_SKIP_GLOBS,
    DEFAULT_SKIP_NAMES,
    _is_skipped,
    create_sparse_cow_workspace,
    destroy_workspace,
)


# ---------------------------------------------------------------------------
# Binary length-prefixed JSON framing (UDS & pipe safe)
# ---------------------------------------------------------------------------
def _send_frame(sock_or_fd: Any, obj: dict[str, Any]) -> None:
    data = json.dumps(obj, ensure_ascii=False).encode("utf-8")
    hdr = struct.pack(">I", len(data))
    if hasattr(sock_or_fd, "sendall"):
        sock_or_fd.sendall(hdr + data)
    else:
        sock_or_fd.write(hdr + data)
        sock_or_fd.flush()


def _recv_exact(sock_or_fd: Any, n: int) -> bytes:
    buf = bytearray()
    while len(buf) < n:
        chunk = sock_or_fd.recv(n - len(buf)) if hasattr(sock_or_fd, "recv") else sock_or_fd.read(n - len(buf))
        if not chunk:
            raise EOFError("peer closed connection")
        buf.extend(chunk)
    return bytes(buf)


def _recv_frame(sock_or_fd: Any) -> dict[str, Any]:
    hdr = _recv_exact(sock_or_fd, 4)
    (length,) = struct.unpack(">I", hdr)
    if length > 64 * 1024 * 1024:
        raise ValueError(f"frame too large: {length}")
    payload = _recv_exact(sock_or_fd, length)
    return json.loads(payload.decode("utf-8"))


# ---------------------------------------------------------------------------
# PEP-420-safe sys.modules classification & eviction
# ---------------------------------------------------------------------------
def _compute_stdlib_and_site_prefixes() -> tuple[str, ...]:
    prefixes: set[str] = set()
    try:
        paths = sysconfig.get_paths()
        for key in ("stdlib", "platstdlib", "purelib", "platlib"):
            val = paths.get(key)
            if val:
                prefixes.add(os.path.realpath(val))
    except Exception:
        pass
    for p in (sys.prefix, sys.base_prefix, getattr(sys, "exec_prefix", "")):
        if p:
            for sub in ("lib", "Lib"):
                cand = os.path.join(p, sub)
                if os.path.isdir(cand):
                    prefixes.add(os.path.realpath(cand))
    return tuple(sorted(prefixes, key=len, reverse=True))


_PROTECTED_PREFIXES: tuple[str, ...] = _compute_stdlib_and_site_prefixes()


def _is_site_or_stdlib_path(path_str: str) -> bool:
    if not path_str:
        return False
    try:
        real = os.path.realpath(path_str)
    except OSError:
        real = path_str
    p = real.replace("\\", "/")
    if (
        "/site-packages/" in p
        or p.endswith("/site-packages")
        or "/dist-packages/" in p
        or p.endswith("/dist-packages")
        or p.startswith("/usr/lib/")
        or p.startswith("/usr/local/lib/")
        or "/lib/python" in p
    ):
        return True
    for pref in _PROTECTED_PREFIXES:
        if real == pref or real.startswith(pref + os.sep):
            return True
    return False


def _is_under_dir(path_real: str, root_real: str) -> bool:
    return bool(root_real) and (path_real == root_real or path_real.startswith(root_real + os.sep))


def _should_evict_module(
    mod_name: str,
    mod_obj: Any,
    base_modules: set[str],
    repo_real: str,
    script_real: str,
) -> bool:
    """Decide whether `mod_name` was loaded from candidate/probe code and must be evicted.

    Preserves:
      - All pre-warmed `base_modules`
      - Any module backed by stdlib / `site-packages` / `dist-packages` (including PEP-420
        namespace packages like `google` for `google.protobuf`, and C++ `TORCH_LIBRARY` modules)
    Evicts:
      - Candidate regular packages & submodules under `repo_real`
      - Candidate PEP-420 `_NamespacePath` packages (`__file__ is None`) backed by `repo_real`
        or non-stdlib/non-site-packages directories
      - Probe/verify scripts, `/dev/shm` / `/tmp` COW overlay modules, and synthetic stubs
    """
    if mod_name in base_modules:
        return False
    if mod_obj is None:
        return True

    mfile = getattr(mod_obj, "__file__", None)
    if not mfile:
        # PEP-420 namespace package (`_NamespacePath`) or synthetic dynamic module
        try:
            mpath = getattr(mod_obj, "__path__", None)
            if mpath is not None:
                resolved_paths = [os.path.realpath(str(p)) for p in list(mpath) if p]
                if resolved_paths:
                    if any(_is_under_dir(rp, repo_real) for rp in resolved_paths):
                        return True
                    if all(_is_site_or_stdlib_path(rp) for rp in resolved_paths):
                        return False
                    return True
        except Exception:
            pass
        return True

    try:
        mreal = os.path.realpath(mfile)
    except OSError:
        mreal = str(mfile)

    if _is_under_dir(mreal, repo_real):
        return True
    if script_real and mreal == script_real:
        return True
    # Protect genuine stdlib & site-packages C++ / Python modules
    if _is_site_or_stdlib_path(mreal):
        return False
    for marker in (
        "/rba_base_cache",
        "/rba_cow_ws",
        "/rbe_base_cache",
        "/rbe_cow_ws",
        "/rbe_bench_cache",
        "/submission/",
        "/dev/shm/",
        "/tmp/",
        "/private/tmp/",
        "/var/folders/",
        "/private/var/folders/",
    ):
        if marker in mreal or mreal.startswith(marker):
            return True
    return False


# ---------------------------------------------------------------------------
# Output parsing (unifies probe & VERIFY_RESULT_JSON schemas)
# ---------------------------------------------------------------------------
def parse_verify_and_probe_output(stdout_txt: str, stderr_txt: str, rc: int, elapsed_ms: float) -> dict[str, Any]:
    verify_json: dict[str, Any] | None = None
    json_err: str | None = None
    for ln in reversed(stdout_txt.splitlines()):
        if ln.startswith("VERIFY_RESULT_JSON:"):
            try:
                parsed = json.loads(ln[len("VERIFY_RESULT_JSON:") :].strip())
                if isinstance(parsed, dict):
                    verify_json = parsed
            except Exception as exc:
                json_err = str(exc)
            break

    out: dict[str, Any] = {
        "ok": rc == 0,
        "rc": int(rc),
        "stdout": stdout_txt[-16384:],
        "stderr": stderr_txt[-8192:],
        "stderr_tail": (stderr_txt if stderr_txt else stdout_txt)[-1200:],
        "elapsed_ms": round(elapsed_ms, 2),
        "verify_ms": round(elapsed_ms, 2),
        "elapsed_s": round(elapsed_ms / 1000.0, 4),
    }
    if verify_json is not None:
        sc = max(0.0, min(1.0, float(verify_json.get("score", 1.0 if rc == 0 else 0.0))))
        out["verify_json"] = verify_json
        out["ok"] = True
        out["score"] = round(sc, 4)
        out["passed"] = bool(verify_json.get("passed", sc >= 0.999))
        out["sub_scores"] = verify_json.get("sub_scores") or {}
        out["metrics"] = verify_json.get("metrics") or {}
        out["log"] = str(verify_json.get("log", ""))[:1200]
    elif json_err is not None:
        out["ok"] = False
        out["score"] = 0.0
        out["passed"] = False
        out["sub_scores"] = {}
        out["log"] = f"json_parse_err:{json_err}"
    else:
        out["score"] = 1.0 if rc == 0 else 0.0
        out["passed"] = rc == 0
        out["sub_scores"] = {}
        out["log"] = "ok" if rc == 0 else f"no_json rc={rc}"
    return out


class _WarmAlarmTimeout(BaseException):
    """Internal SIGALRM timeout exception that bypasses user `except Exception:` blocks."""


# ---------------------------------------------------------------------------
# In-process execution + reverse-depth candidate eviction
# ---------------------------------------------------------------------------
def _exec_in_warm_process(
    *,
    script_path: str | None,
    code_str: str | None,
    repo_dir: str,
    script_args: list[str],
    is_gpu: bool,
    base_modules: set[str],
    base_sys_path: list[str],
    base_cwd: str,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    py_paths: list[str] = []
    if repo_dir and os.path.isdir(repo_dir):
        py_paths.append(repo_dir)
        for sub in ("src", "python"):
            sp = os.path.join(repo_dir, sub)
            if os.path.isdir(sp):
                py_paths.append(sp)

    old_argv = list(sys.argv)
    old_pp = os.environ.get("PYTHONPATH")
    sys.path[:] = py_paths + list(base_sys_path)
    if py_paths:
        os.environ["PYTHONPATH"] = os.pathsep.join(py_paths + ([old_pp] if old_pp else []))
    sys.argv = [script_path or "<warm-code>", *list(script_args or ())]

    out_buf = io.StringIO()
    err_buf = io.StringIO()
    rc = 0
    fatal_cuda = False
    evicted = 0
    try:
        if repo_dir and os.path.isdir(repo_dir):
            os.chdir(repo_dir)
        import random

        random.seed(0)
        if "numpy" in sys.modules:
            try:
                sys.modules["numpy"].random.seed(0)
            except Exception:
                pass
        if is_gpu and "torch" in sys.modules:
            try:
                torch_mod = sys.modules["torch"]
                torch_mod.manual_seed(0)
                if torch_mod.cuda.is_available():
                    torch_mod.cuda.manual_seed_all(0)
            except Exception:
                pass

        with redirect_stdout(out_buf), redirect_stderr(err_buf):
            try:
                if script_path:
                    runpy.run_path(script_path, run_name="__main__")
                else:
                    glb = {"__name__": "__main__", "__file__": "<warm-code>"}
                    exec(compile(code_str or "", "<warm-code>", "exec"), glb, glb)
            except SystemExit as se:
                code = se.code
                if isinstance(code, int):
                    rc = code
                elif code is not None:
                    rc = 1
                    err_buf.write(str(code) + "\n")
            except _WarmAlarmTimeout:
                raise
            except BaseException:
                rc = 1
                err_buf.write(traceback.format_exc())
    finally:
        sys.argv = old_argv
        sys.path[:] = list(base_sys_path)
        if old_pp is None:
            os.environ.pop("PYTHONPATH", None)
        else:
            os.environ["PYTHONPATH"] = old_pp
        try:
            os.chdir(base_cwd)
        except OSError:
            pass

        repo_real = os.path.realpath(repo_dir) if repo_dir else ""
        script_real = os.path.realpath(script_path) if script_path else ""

        # Reverse dotted-depth eviction: children (`pkg_ns.submod`) before parents (`pkg_ns`)
        for mod_name in sorted(list(sys.modules.keys()), key=lambda k: k.count("."), reverse=True):
            mod_obj = sys.modules.get(mod_name)
            try:
                ev = _should_evict_module(mod_name, mod_obj, base_modules, repo_real, script_real)
            except Exception:
                ev = mod_name not in base_modules
            if ev:
                sys.modules.pop(mod_name, None)
                evicted += 1
                if "." in mod_name:
                    parent_name, child_attr = mod_name.rsplit(".", 1)
                    parent_mod = sys.modules.get(parent_name)
                    if parent_mod is not None and getattr(parent_mod, child_attr, None) is mod_obj:
                        try:
                            delattr(parent_mod, child_attr)
                        except Exception:
                            pass

        # Clear linecache so @triton.jit / torch.compile / tracebacks always read updated source lines
        linecache.clearcache()
        if "torch._dynamo" in sys.modules:
            try:
                sys.modules["torch._dynamo"].reset()
            except Exception:
                pass
        importlib.invalidate_caches()
        gc.collect()

        if is_gpu and "torch" in sys.modules:
            try:
                torch_mod = sys.modules["torch"]
                if torch_mod.cuda.is_available():
                    torch_mod.cuda.synchronize()
                    torch_mod.cuda.empty_cache()
            except Exception as ce:
                fatal_cuda = True
                err_buf.write(f"\n[RBA_FAST_SANDBOX_CUDA_DIRTY] {ce}\n")

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    res = parse_verify_and_probe_output(out_buf.getvalue(), err_buf.getvalue(), rc, elapsed_ms)
    res["fatal_cuda"] = fatal_cuda
    res["evicted_modules"] = evicted
    return res


def _run_warm_worker_loop(mode: str, cache_root: str, fork_per_call: bool, preload_heavy: bool = True) -> None:
    """Entry point for persistent pre-warmed worker subprocess."""
    configure_compile_cache_env(cache_root, update_environ=True)
    is_gpu = mode == "gpu"
    t_warm0 = time.perf_counter()

    # Always pre-import common stdlib modules
    for std_mod in ("ast", "contextlib", "difflib", "hashlib", "inspect", "math", "re", "tempfile", "traceback"):
        try:
            __import__(std_mod)
        except Exception:
            pass

    if preload_heavy:
        for opt_mod in ("numpy", "scipy", "pytest", "einops"):
            try:
                __import__(opt_mod)
            except Exception:
                pass
        try:
            import torch

            if is_gpu:
                for tm in ("triton", "triton.language"):
                    try:
                        __import__(tm)
                    except Exception:
                        pass
                if torch.cuda.is_available():
                    a = torch.ones((16, 16), device="cuda", dtype=torch.float16)
                    _ = (a @ a).sum().item()
                    torch.cuda.synchronize()
                    del a
                    torch.cuda.empty_cache()
        except Exception:
            pass

    warm_ms = round((time.perf_counter() - t_warm0) * 1000.0, 1)
    base_modules = set(sys.modules.keys())
    base_sys_path = list(sys.path)
    base_cwd = os.getcwd()

    proto_in = os.fdopen(os.dup(0), "rb", buffering=0)
    proto_out = os.fdopen(os.dup(1), "wb", buffering=0)
    # Isolate raw fd 0/1 to /dev/null so native C/C++/CUDA writes never corrupt framing on proto_out
    _dn = os.open(os.devnull, os.O_RDWR)
    os.dup2(_dn, 0)
    os.dup2(_dn, 1)
    os.close(_dn)

    use_fork = bool(fork_per_call and not is_gpu and hasattr(os, "fork"))
    _send_frame(
        proto_out,
        {
            "ready": True,
            "mode": mode,
            "use_fork": use_fork,
            "pid": os.getpid(),
            "warm_ms": warm_ms,
        },
    )

    while True:
        try:
            req = _recv_frame(proto_in)
        except EOFError:
            break
        cmd = req.get("cmd", "probe")
        if cmd == "shutdown":
            _send_frame(proto_out, {"ok": True, "bye": True})
            break

        sp = req.get("script_path")
        code_str = req.get("code")
        repo_dir = req.get("repo_dir") or ""
        script_args = list(req.get("args") or [])
        timeout_s = max(1, int(req.get("timeout", 60)))

        if use_fork:
            r_fd, w_fd = os.pipe()
            t0 = time.perf_counter()
            pid = os.fork()
            if pid == 0:
                os.close(r_fd)
                try:
                    res = _exec_in_warm_process(
                        script_path=sp,
                        code_str=code_str,
                        repo_dir=repo_dir,
                        script_args=script_args,
                        is_gpu=False,
                        base_modules=base_modules,
                        base_sys_path=base_sys_path,
                        base_cwd=base_cwd,
                    )
                    res["child_pid"] = os.getpid()
                except BaseException as exc:
                    res = parse_verify_and_probe_output(
                        "",
                        f"fork_exc:{exc}\n{traceback.format_exc()[-1000:]}",
                        1,
                        0.0,
                    )
                try:
                    with os.fdopen(w_fd, "wb") as wf:
                        wf.write(json.dumps(res, ensure_ascii=False).encode("utf-8"))
                except Exception:
                    pass
                os._exit(0)
            else:
                os.close(w_fd)
                chunks: list[bytes] = []
                deadline = time.monotonic() + timeout_s
                timed_out = False
                while True:
                    rem = deadline - time.monotonic()
                    if rem <= 0:
                        timed_out = True
                        break
                    rlist, _, _ = select.select([r_fd], [], [], min(0.25, rem))
                    if rlist:
                        data = os.read(r_fd, 65536)
                        if not data:
                            break
                        chunks.append(data)
                os.close(r_fd)
                if timed_out:
                    try:
                        os.kill(pid, signal.SIGKILL)
                    except OSError:
                        pass
                    try:
                        os.waitpid(pid, 0)
                    except ChildProcessError:
                        pass
                    res = parse_verify_and_probe_output("", f"timeout_{timeout_s}s", 124, timeout_s * 1000.0)
                    res["log"] = f"timeout_{timeout_s}s"
                else:
                    try:
                        os.waitpid(pid, 0)
                    except ChildProcessError:
                        pass
                    raw = b"".join(chunks)
                    if raw:
                        res = json.loads(raw.decode("utf-8"))
                        el = round((time.perf_counter() - t0) * 1000.0, 2)
                        res["elapsed_ms"] = el
                        res["verify_ms"] = el
                        res["elapsed_s"] = round(el / 1000.0, 4)
                    else:
                        el = round((time.perf_counter() - t0) * 1000.0, 2)
                        res = parse_verify_and_probe_output("", "fork_child_crashed", 1, el)
                        res["log"] = "fork_child_crashed"
                res["exec_mode"] = "cpu_zygote_fork"
                res["worker_pid"] = os.getpid()
                _send_frame(proto_out, res)
        else:
            def _alarm_handler(_signum: int, _frame: Any) -> None:
                raise _WarmAlarmTimeout(f"warm_worker_timeout_{timeout_s}s")

            old_alrm = signal.signal(signal.SIGALRM, _alarm_handler)
            signal.alarm(timeout_s)
            timed_out_inproc = False
            try:
                res = _exec_in_warm_process(
                    script_path=sp,
                    code_str=code_str,
                    repo_dir=repo_dir,
                    script_args=script_args,
                    is_gpu=is_gpu,
                    base_modules=base_modules,
                    base_sys_path=base_sys_path,
                    base_cwd=base_cwd,
                )
                res["exec_mode"] = "gpu_warm_worker" if is_gpu else "cpu_warm_worker"
                res["worker_pid"] = os.getpid()
            except _WarmAlarmTimeout:
                timed_out_inproc = True
                res = parse_verify_and_probe_output("", f"timeout_{timeout_s}s", 124, timeout_s * 1000.0)
                res["log"] = f"timeout_{timeout_s}s"
                res["fatal_cuda"] = True
                res["exec_mode"] = "gpu_warm_worker" if is_gpu else "cpu_warm_worker"
                res["worker_pid"] = os.getpid()
            finally:
                signal.alarm(0)
                signal.signal(signal.SIGALRM, old_alrm)

            _send_frame(proto_out, res)
            if res.get("fatal_cuda") or timed_out_inproc:
                os._exit(99)


# ---------------------------------------------------------------------------
# Content-addressed SHA1 helper
# ---------------------------------------------------------------------------
def compute_content_sha1(
    *,
    mode: str = "cpu",
    script_path: str | None = None,
    code: str | None = None,
    repo_dir: str = "",
    args: Iterable[str] = (),
    target_files: Iterable[str] | None = None,
) -> str:
    """Compute a deterministic SHA1 digest over the script/code, args, and candidate files."""
    h = hashlib.sha1()
    h.update(f"mode={mode}\0".encode("utf-8"))
    if script_path and os.path.isfile(script_path):
        h.update(b"script\0" + Path(script_path).read_bytes() + b"\0")
    elif code is not None:
        h.update(b"code\0" + code.encode("utf-8") + b"\0")
    for a in args or ():
        h.update(b"arg\0" + str(a).encode("utf-8") + b"\0")

    if repo_dir and os.path.isdir(repo_dir):
        if target_files:
            for rel in sorted(set(target_files)):
                fp = os.path.join(repo_dir, rel.lstrip("/"))
                if os.path.isfile(fp):
                    h.update(b"file\0" + rel.encode("utf-8") + b"\0" + Path(fp).read_bytes() + b"\0")
        else:
            for dirpath, dirnames, filenames in os.walk(repo_dir, followlinks=True):
                dirnames[:] = sorted(d for d in dirnames if not _is_skipped(d, DEFAULT_SKIP_NAMES, DEFAULT_SKIP_GLOBS))
                for fn in sorted(filenames):
                    if _is_skipped(fn, DEFAULT_SKIP_NAMES, DEFAULT_SKIP_GLOBS):
                        continue
                    fp = os.path.join(dirpath, fn)
                    rel = os.path.relpath(fp, repo_dir).replace("\\", "/")
                    try:
                        if os.path.isfile(fp) and os.path.getsize(fp) <= (8 << 20):
                            h.update(b"file\0" + rel.encode("utf-8") + b"\0" + Path(fp).read_bytes() + b"\0")
                    except OSError:
                        pass
    return h.hexdigest()


# ---------------------------------------------------------------------------
# Supervisor Slot (`WarmProbeSlot`)
# ---------------------------------------------------------------------------
class WarmProbeSlot:
    """Supervisor managing one persistent pre-warmed worker subprocess with SHA1 result caching
    and automatic respawn on timeout, crash, or sticky CUDA state."""

    def __init__(
        self,
        mode: str = "cpu",
        nvme_cache_root: str | None = None,
        *,
        python_bin: str | None = None,
        jit_root: str | None = None,
        cuda_visible_devices: str | None = None,
        fork_per_call: bool | None = None,
        preload_heavy: bool = True,
        enable_result_cache: bool = True,
        max_cache_entries: int = 8192,
    ):
        self.mode = "gpu" if mode == "gpu" else "cpu"
        self.python_bin = python_bin or sys.executable
        self.nvme_cache_root = nvme_cache_root or jit_root or os.environ.get("RBA_COMPILE_CACHE_DIR") or ""
        self.cuda_visible_devices = cuda_visible_devices
        self.fork_per_call = (self.mode == "cpu") if fork_per_call is None else bool(fork_per_call)
        self.preload_heavy = bool(preload_heavy)
        self.enable_result_cache = bool(enable_result_cache)
        self.max_cache_entries = max(16, int(max_cache_entries))

        self._lock = threading.Lock()
        self._cache_lock = threading.Lock()
        self._result_cache: collections.OrderedDict[str, dict[str, Any]] = collections.OrderedDict()
        self._proc: subprocess.Popen[bytes] | None = None
        self.warm_ms: float = 0.0
        self.worker_pid: int | None = None
        self.respawns: int = 0
        self.calls: int = 0
        self.cache_hits: int = 0
        self._start_worker()

    def _start_worker(self) -> None:
        self._kill_worker()
        env = dict(os.environ)
        existing_pp = env.get("PYTHONPATH", "")
        env["PYTHONPATH"] = f"{PKG_ROOT}{os.pathsep}{existing_pp}" if existing_pp else PKG_ROOT
        if sys.platform == "darwin":
            env.setdefault("OBJC_DISABLE_INITIALIZE_FORK_SAFETY", "YES")
            env.setdefault("MPLBACKEND", "Agg")
        if self.cuda_visible_devices is not None:
            env["CUDA_VISIBLE_DEVICES"] = str(self.cuda_visible_devices)
        elif self.mode == "cpu":
            env["CUDA_VISIBLE_DEVICES"] = ""

        cmd = [
            self.python_bin,
            os.path.abspath(__file__),
            "--internal-worker",
            self.mode,
            "--jit-cache",
            self.nvme_cache_root,
        ]
        if not self.fork_per_call:
            cmd.append("--no-fork")
        if not self.preload_heavy:
            cmd.append("--no-preload-heavy")

        self._proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            env=env,
            bufsize=0,
            start_new_session=True,
        )
        hello = _recv_frame(self._proc.stdout)
        self.warm_ms = float(hello.get("warm_ms", 0.0))
        self.worker_pid = int(hello.get("pid", self._proc.pid))

    def _kill_worker(self) -> None:
        if self._proc is not None:
            for pipe in (self._proc.stdin, self._proc.stdout, self._proc.stderr):
                if pipe is not None:
                    try:
                        pipe.close()
                    except Exception:
                        pass
            try:
                os.killpg(os.getpgid(self._proc.pid), signal.SIGKILL)
            except Exception:
                try:
                    self._proc.kill()
                except Exception:
                    pass
            try:
                self._proc.wait(timeout=3)
            except Exception:
                pass
            self._proc = None
            self.worker_pid = None

    def clear_cache(self) -> None:
        with self._cache_lock:
            self._result_cache.clear()

    def _lookup_cache(self, cache_key: str | None) -> dict[str, Any] | None:
        if not (self.enable_result_cache and cache_key):
            return None
        if os.environ.get("RBA_FINAL_COLD") == "1":
            return None
        with self._cache_lock:
            hit = self._result_cache.get(cache_key)
            if hit is None:
                return None
            self._result_cache.move_to_end(cache_key)
            self.cache_hits += 1
            out = dict(hit)
            out["result_cache_hit"] = True
            out["cache_key"] = cache_key
            out["elapsed_ms"] = 0.05
            out["verify_ms"] = 0.05
            out["elapsed_s"] = 0.0001
            return out

    def _store_cache(self, cache_key: str | None, res: dict[str, Any]) -> None:
        if not (self.enable_result_cache and cache_key):
            return
        if os.environ.get("RBA_FINAL_COLD") == "1":
            return
        if res.get("rc") == 124 or str(res.get("exec_mode", "")).endswith(("_crashed", "_respawned")):
            return
        with self._cache_lock:
            self._result_cache[cache_key] = dict(res)
            self._result_cache.move_to_end(cache_key)
            while len(self._result_cache) > self.max_cache_entries:
                self._result_cache.popitem(last=False)

    def run_probe(
        self,
        *,
        script_path: str | None = None,
        code: str | None = None,
        repo_dir: str = "",
        args: list[str] | None = None,
        timeout: int = 60,
        use_cow: bool = False,
        cow_writable: list[str] | None = None,
        cache_key: str | None = None,
        auto_cache: bool = False,
        target_files: Iterable[str] | None = None,
    ) -> dict[str, Any]:
        eff_key = cache_key
        if eff_key is None and auto_cache and self.enable_result_cache:
            eff_key = compute_content_sha1(
                mode=self.mode,
                script_path=script_path,
                code=code,
                repo_dir=repo_dir,
                args=args or (),
                target_files=target_files,
            )

        cached = self._lookup_cache(eff_key)
        if cached is not None:
            return cached

        cow_ws: str | None = None
        target_dir = repo_dir
        try:
            if use_cow and repo_dir and os.path.isdir(repo_dir):
                cow_ws = create_sparse_cow_workspace(repo_dir, target_rel_paths=cow_writable or ())
                target_dir = cow_ws

            with self._lock:
                self.calls += 1
                if self._proc is None or self._proc.poll() is not None:
                    self.respawns += 1
                    self._start_worker()
                try:
                    assert self._proc is not None and self._proc.stdin is not None and self._proc.stdout is not None
                    _send_frame(
                        self._proc.stdin,
                        {
                            "cmd": "probe",
                            "script_path": script_path,
                            "code": code,
                            "repo_dir": target_dir,
                            "args": list(args or ()),
                            "timeout": int(timeout),
                        },
                    )
                    rlist, _, _ = select.select([self._proc.stdout], [], [], int(timeout) + 5)
                    if not rlist:
                        self.respawns += 1
                        self._start_worker()
                        res = parse_verify_and_probe_output("", f"timeout_{timeout}s", 124, timeout * 1000.0)
                        res["log"] = f"timeout_{timeout}s"
                        res["exec_mode"] = f"{self.mode}_respawned"
                        res["result_cache_hit"] = False
                        return res
                    res = _recv_frame(self._proc.stdout)
                    if res.get("fatal_cuda") or res.get("rc") == 124:
                        if self._proc.poll() is not None or res.get("fatal_cuda"):
                            self.respawns += 1
                            self._start_worker()
                except Exception as exc:
                    self.respawns += 1
                    self._start_worker()
                    res = parse_verify_and_probe_output("", f"worker_crashed:{exc}", 1, 0.0)
                    res["log"] = f"worker_crashed:{exc}"
                    res["exec_mode"] = f"{self.mode}_crashed"
                    res["result_cache_hit"] = False
                    return res

            res["result_cache_hit"] = False
            if eff_key:
                res["cache_key"] = eff_key
                self._store_cache(eff_key, res)
            return res
        finally:
            if cow_ws:
                destroy_workspace(cow_ws)

    def run_verify(
        self,
        verify_py_path: str,
        repo_dir: str,
        timeout: int = 85,
        cache_key: str | None = None,
    ) -> dict[str, Any]:
        """Drop-in compatible `fast_sandbox_daemon.py:WarmWorkerSlot.run_verify` entry point."""
        return self.run_probe(
            script_path=verify_py_path,
            repo_dir=repo_dir,
            args=[repo_dir],
            timeout=timeout,
            cache_key=cache_key,
        )

    def close(self) -> None:
        with self._lock:
            if self._proc is not None and self._proc.poll() is None:
                try:
                    assert self._proc.stdin is not None
                    _send_frame(self._proc.stdin, {"cmd": "shutdown"})
                    self._proc.wait(timeout=2)
                except Exception:
                    pass
            self._kill_worker()


# Drop-in alias
WarmWorkerSlot = WarmProbeSlot


# ---------------------------------------------------------------------------
# Unix-Socket Daemon & Client (`WarmProbeDaemon`)
# ---------------------------------------------------------------------------
def default_sock_path(mode: str = "cpu") -> str:
    m = "gpu" if mode == "gpu" else "cpu"
    for env_key in (f"RBA_WARM_SOCK_{m.upper()}", f"BENCH_WARM_SOCK_{m.upper()}"):
        val = os.environ.get(env_key, "").strip()
        if val:
            return val
    uid = os.getuid() if hasattr(os, "getuid") else 0
    base = "/tmp" if (os.path.isdir("/tmp") and os.access("/tmp", os.W_OK)) else tempfile.gettempdir()
    return os.path.join(base, f"rba-warm-{m}-{uid}.sock")


def send_rpc(sock_path: str, req: dict[str, Any], timeout: float = 120.0) -> dict[str, Any]:
    c = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    c.settimeout(timeout)
    try:
        c.connect(sock_path)
        _send_frame(c, req)
        return _recv_frame(c)
    finally:
        try:
            c.close()
        except Exception:
            pass


def stop_daemon(sock_path: str) -> bool:
    if not sock_path or not os.path.exists(sock_path):
        return False
    try:
        send_rpc(sock_path, {"cmd": "shutdown"}, timeout=3.0)
        for _ in range(40):
            if not os.path.exists(sock_path):
                return True
            time.sleep(0.05)
        return True
    except Exception:
        try:
            os.unlink(sock_path)
        except OSError:
            pass
        return False


def serve_daemon(
    sock_path: str,
    mode: str = "cpu",
    python_bin: str | None = None,
    jit_root: str | None = None,
    idle_timeout_s: float | None = None,
    fork_per_call: bool | None = None,
    preload_heavy: bool = True,
) -> None:
    eff_idle = (45.0 if mode == "gpu" else 1800.0) if idle_timeout_s is None else float(idle_timeout_s)
    if os.path.exists(sock_path):
        try:
            os.unlink(sock_path)
        except OSError:
            pass
    os.makedirs(os.path.dirname(os.path.abspath(sock_path)), exist_ok=True)
    slot = WarmProbeSlot(
        mode=mode,
        python_bin=python_bin,
        nvme_cache_root=jit_root,
        fork_per_call=fork_per_call,
        preload_heavy=preload_heavy,
    )
    srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    srv.bind(sock_path)
    try:
        os.chmod(sock_path, 0o600)
    except OSError:
        pass
    srv.listen(32)
    srv.settimeout(0.5)
    last_activity = time.monotonic()
    stop_flag = False

    def _on_sig(_signum: int, _frame: Any) -> None:
        nonlocal stop_flag
        stop_flag = True

    signal.signal(signal.SIGTERM, _on_sig)
    signal.signal(signal.SIGINT, _on_sig)

    try:
        while not stop_flag:
            if eff_idle > 0 and (time.monotonic() - last_activity) >= eff_idle:
                break
            try:
                conn, _ = srv.accept()
            except socket.timeout:
                continue
            except OSError:
                break
            last_activity = time.monotonic()
            try:
                conn.settimeout(300.0)
                req = _recv_frame(conn)
                cmd = req.get("cmd", "probe")
                if cmd in ("status", "ping"):
                    _send_frame(
                        conn,
                        {
                            "ok": True,
                            "running": True,
                            "mode": slot.mode,
                            "pid": os.getpid(),
                            "worker_pid": slot.worker_pid,
                            "warm_ms": slot.warm_ms,
                            "calls": slot.calls,
                            "cache_hits": slot.cache_hits,
                            "respawns": slot.respawns,
                            "idle_s": round(time.monotonic() - last_activity, 2),
                            "idle_timeout_s": eff_idle,
                            "socket": sock_path,
                        },
                    )
                elif cmd == "shutdown":
                    _send_frame(conn, {"ok": True, "stopped": True})
                    stop_flag = True
                elif cmd == "verify":
                    res = slot.run_verify(
                        req["verify_py_path"],
                        req["repo_dir"],
                        timeout=int(req.get("timeout", 85)),
                        cache_key=req.get("cache_key"),
                    )
                    _send_frame(conn, res)
                else:
                    res = slot.run_probe(
                        script_path=req.get("script_path"),
                        code=req.get("code"),
                        repo_dir=req.get("repo_dir") or "",
                        args=req.get("args") or [],
                        timeout=int(req.get("timeout", 60)),
                        use_cow=bool(req.get("use_cow", False)),
                        cow_writable=req.get("cow_writable") or [],
                        cache_key=req.get("cache_key"),
                        auto_cache=bool(req.get("auto_cache", False)),
                    )
                    _send_frame(conn, res)
            except Exception as exc:
                try:
                    _send_frame(conn, {"ok": False, "rc": 1, "stdout": "", "stderr": str(exc), "elapsed_ms": 0.0})
                except Exception:
                    pass
            finally:
                try:
                    conn.close()
                except Exception:
                    pass
                last_activity = time.monotonic()
    finally:
        slot.close()
        try:
            srv.close()
        except Exception:
            pass
        try:
            if os.path.exists(sock_path):
                os.unlink(sock_path)
        except OSError:
            pass


def ensure_daemon(
    sock_path: str | None = None,
    mode: str = "cpu",
    python_bin: str | None = None,
    jit_root: str | None = None,
    idle_timeout_s: float | None = None,
    preload_heavy: bool = True,
) -> str:
    sock = sock_path or default_sock_path(mode)
    if os.path.exists(sock):
        try:
            st = send_rpc(sock, {"cmd": "status"}, timeout=2.0)
            if st.get("ok"):
                return sock
        except Exception:
            try:
                os.unlink(sock)
            except OSError:
                pass

    eff_idle = (45.0 if mode == "gpu" else 1800.0) if idle_timeout_s is None else float(idle_timeout_s)
    uid = os.getuid() if hasattr(os, "getuid") else 0
    log_dir = "/tmp" if (os.path.isdir("/tmp") and os.access("/tmp", os.W_OK)) else tempfile.gettempdir()
    log_path = os.path.join(log_dir, f"rba-warm-{mode}-{uid}.log")
    env = dict(os.environ)
    existing_pp = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{PKG_ROOT}{os.pathsep}{existing_pp}" if existing_pp else PKG_ROOT
    cmd = [
        sys.executable,
        os.path.abspath(__file__),
        "--serve",
        sock,
        "--mode",
        mode,
        "--python",
        python_bin or sys.executable,
        "--jit-cache",
        jit_root or os.environ.get("RBA_COMPILE_CACHE_DIR", ""),
        "--idle-timeout",
        str(eff_idle),
    ]
    if not preload_heavy:
        cmd.append("--no-preload-heavy")

    with open(log_path, "a", encoding="utf-8") as lf:
        daemon_proc = subprocess.Popen(
            cmd,
            stdout=lf,
            stderr=subprocess.STDOUT,
            stdin=subprocess.DEVNULL,
            env=env,
            start_new_session=True,
            close_fds=True,
        )
        # Intentionally detached daemon process; mark disowned so Popen.__del__ emits no ResourceWarning.
        daemon_proc.returncode = 0

    deadline = time.monotonic() + 30.0
    while time.monotonic() < deadline:
        if os.path.exists(sock):
            try:
                st = send_rpc(sock, {"cmd": "status"}, timeout=2.0)
                if st.get("ok"):
                    return sock
            except Exception:
                pass
        time.sleep(0.05)
    raise RuntimeError(f"WarmProbeDaemon failed to start on {sock} (see {log_path})")


class WarmProbeDaemon:
    """High-level Unix-socket daemon controller & client for sub-second inner-loop probes."""

    def __init__(
        self,
        mode: str = "cpu",
        sock_path: str | None = None,
        *,
        python_bin: str | None = None,
        cache_dir: str | None = None,
        idle_timeout_s: float | None = None,
        preload_heavy: bool = True,
    ):
        self.mode = "gpu" if mode == "gpu" else "cpu"
        self.sock_path = sock_path or default_sock_path(self.mode)
        self.python_bin = python_bin or sys.executable
        self.cache_dir = cache_dir or os.environ.get("RBA_COMPILE_CACHE_DIR", "")
        self.idle_timeout_s = (45.0 if self.mode == "gpu" else 1800.0) if idle_timeout_s is None else float(idle_timeout_s)
        self.preload_heavy = preload_heavy

    def start(self) -> dict[str, Any]:
        ensure_daemon(
            self.sock_path,
            mode=self.mode,
            python_bin=self.python_bin,
            jit_root=self.cache_dir,
            idle_timeout_s=self.idle_timeout_s,
            preload_heavy=self.preload_heavy,
        )
        return self.status()

    def status(self) -> dict[str, Any]:
        if not os.path.exists(self.sock_path):
            return {"ok": False, "running": False, "mode": self.mode, "socket": self.sock_path}
        try:
            return send_rpc(self.sock_path, {"cmd": "status"}, timeout=2.0)
        except Exception as exc:
            return {"ok": False, "running": False, "mode": self.mode, "socket": self.sock_path, "error": str(exc)}

    def run(
        self,
        *,
        script_path: str | None = None,
        code: str | None = None,
        repo_dir: str = "",
        args: list[str] | None = None,
        timeout: int = 60,
        use_cow: bool = False,
        cow_writable: list[str] | None = None,
        cache_key: str | None = None,
        auto_cache: bool = False,
    ) -> dict[str, Any]:
        if os.environ.get("RBA_FINAL_COLD") == "1":
            raise RuntimeError("WarmProbeDaemon is forbidden when RBA_FINAL_COLD=1 (official cold evaluation)")
        ensure_daemon(
            self.sock_path,
            mode=self.mode,
            python_bin=self.python_bin,
            jit_root=self.cache_dir,
            idle_timeout_s=self.idle_timeout_s,
            preload_heavy=self.preload_heavy,
        )
        return send_rpc(
            self.sock_path,
            {
                "cmd": "probe",
                "script_path": os.path.abspath(script_path) if script_path else None,
                "code": code,
                "repo_dir": os.path.abspath(repo_dir) if repo_dir else "",
                "args": list(args or ()),
                "timeout": int(timeout),
                "use_cow": bool(use_cow),
                "cow_writable": list(cow_writable or ()),
                "cache_key": cache_key,
                "auto_cache": bool(auto_cache),
            },
            timeout=float(timeout) + 15.0,
        )

    def shutdown(self) -> bool:
        return stop_daemon(self.sock_path)

    stop = shutdown

    @staticmethod
    def stop_all(extra_sockets: Iterable[str] = ()) -> dict[str, bool]:
        """Immediately shut down all warm daemons (CPU + GPU) before `submit` / `--final` / `--cold`."""
        targets = {
            default_sock_path("cpu"),
            default_sock_path("gpu"),
            "/tmp/bench-warm-cpu.sock",
            "/tmp/bench-warm-gpu.sock",
            *extra_sockets,
        }
        results: dict[str, bool] = {}
        for s in sorted(targets):
            if s and os.path.exists(s):
                results[s] = stop_daemon(s)
        return results


def _internal_main() -> None:
    ap = argparse.ArgumentParser(prog="rba-warm-worker")
    ap.add_argument("--internal-worker", choices=["cpu", "gpu"], default=None)
    ap.add_argument("--serve", default=None)
    ap.add_argument("--mode", choices=["cpu", "gpu"], default="cpu")
    ap.add_argument("--python", default=sys.executable)
    ap.add_argument("--jit-cache", default="")
    ap.add_argument("--idle-timeout", type=float, default=None)
    ap.add_argument("--no-fork", action="store_true")
    ap.add_argument("--no-preload-heavy", action="store_true")
    a = ap.parse_args()

    if a.internal_worker:
        _run_warm_worker_loop(
            a.internal_worker,
            a.jit_cache,
            fork_per_call=not a.no_fork,
            preload_heavy=not a.no_preload_heavy,
        )
        return
    if a.serve:
        serve_daemon(
            a.serve,
            mode=a.mode,
            python_bin=a.python,
            jit_root=a.jit_cache,
            idle_timeout_s=a.idle_timeout,
            fork_per_call=False if a.no_fork else None,
            preload_heavy=not a.no_preload_heavy,
        )
        return
    ap.error("specify --internal-worker or --serve")


if __name__ == "__main__":
    _internal_main()
