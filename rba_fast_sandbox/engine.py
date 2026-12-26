"""Unified `FastSandboxEngine` combining Sparse COW, WarmProbeSlot, NVMeCompileCache & Micro-Lease.

100% signature-compatible drop-in replacement for `fast_sandbox_daemon.py:FastSandboxEngine`
and `serve_unix_socket`, while also exposing multi-repo COW checkouts, `<1ms` patch diffing,
`G=8` reference baseline timing cache, and Two-Stage GPU Micro-Lease execution.
"""
from __future__ import annotations

import os
import signal
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any, Iterable

from rba_fast_sandbox.cache_env import NVMeCompileCache
from rba_fast_sandbox.cow import SparseCOWCache
from rba_fast_sandbox.lease import TwoStageMicroLease
from rba_fast_sandbox.warm_slot import (
    WarmProbeSlot,
    _recv_frame,
    _send_frame,
    parse_verify_and_probe_output,
)


class FastSandboxEngine:
    """Unified 4-pillar Fast Sandbox Engine for Single-Agent RBA, Async Swarm, Task Crafting & RLVR."""

    def __init__(
        self,
        mode: str = "gpu",
        mirrors_dir: str | None = None,
        fallback_mirrors_dir: str = "/dev/shm/rba_mirrors",
        base_cache_root: str | None = "/dev/shm/rba_base_cache",
        nvme_cache_root: str | None = None,
        cuda_visible_devices: str | None = None,
        enable_result_cache: bool = True,
        *,
        ws_parent: str | None = None,
        python_bin: str | None = None,
        fork_per_call: bool | None = None,
        preload_heavy: bool = True,
        max_cached_trees: int = 128,
        lease: TwoStageMicroLease | None = None,
    ):
        self.mode = "gpu" if mode == "gpu" else "cpu"
        self.compile_cache = NVMeCompileCache(nvme_cache_root, apply_to_env=True)
        self.nvme_cache_root = self.compile_cache.cache_root
        self.tree_cache = SparseCOWCache(
            cache_root=base_cache_root,
            ws_parent=ws_parent,
            mirrors_dir=mirrors_dir,
            fallback_mirrors_dir=fallback_mirrors_dir,
            max_cached_trees=max_cached_trees,
        )
        self.worker = WarmProbeSlot(
            mode=self.mode,
            nvme_cache_root=self.nvme_cache_root,
            python_bin=python_bin,
            cuda_visible_devices=cuda_visible_devices,
            fork_per_call=fork_per_call,
            preload_heavy=preload_heavy,
            enable_result_cache=enable_result_cache,
        )
        self.lease = lease or TwoStageMicroLease()
        self.enable_result_cache = bool(enable_result_cache)
        self._result_cache: dict[str, dict[str, Any]] = {}
        self._rc_lock = threading.Lock()

    def checkout_cow(
        self,
        repo: str = "",
        base_sha: str = "",
        target_rel_paths: Iterable[str] = (),
        pr_id: str = "",
        base_files: dict[str, str] | None = None,
        *,
        local_dir: str | Path | None = None,
        real_top_dirs: Iterable[str] = (),
    ) -> tuple[str, str, bool, float]:
        """Materialize read-only base tree once and create a `<2ms` Sparse COW workspace.
        Returns `(ws_dir, tree_mode, base_cache_hit, checkout_ms)`."""
        t0 = time.perf_counter()
        ro_base, tree_mode, hit = self.tree_cache.ensure_ro_base(
            repo=repo,
            base_sha=base_sha,
            pr_id=pr_id,
            base_files=base_files,
            local_dir=local_dir,
        )
        ws = self.tree_cache.create_sparse_cow_workspace(
            ro_base,
            target_rel_paths=target_rel_paths,
            ws_parent=self.tree_cache.ws_parent,
            real_top_dirs=real_top_dirs,
        )
        return ws, tree_mode, hit, round((time.perf_counter() - t0) * 1000.0, 2)

    def verify_workspace(
        self,
        verify_py_path: str,
        repo_dir: str,
        timeout: int = 85,
        cache_key: str | None = None,
        *,
        cold: bool = False,
    ) -> dict[str, Any]:
        """Run `verify_py_path` against `repo_dir` with content-addressed dedup & safe isolation."""
        force_cold = bool(cold or os.environ.get("RBA_FINAL_COLD") == "1")
        if not force_cold and self.enable_result_cache and cache_key:
            with self._rc_lock:
                hit = self._result_cache.get(cache_key)
                if hit is not None:
                    out = dict(hit)
                    out["result_cache_hit"] = True
                    out["verify_ms"] = 0.05
                    out["elapsed_ms"] = 0.05
                    out["elapsed_s"] = 0.0001
                    return out

        needs_fresh_proc = force_cold
        if not needs_fresh_proc and self.mode == "gpu":
            try:
                vp_txt = Path(verify_py_path).read_text(encoding="utf-8", errors="ignore")
                if "TRITON_INTERPRET" in vp_txt:
                    needs_fresh_proc = True
            except OSError:
                pass

        if needs_fresh_proc:
            t0 = time.perf_counter()
            env = dict(os.environ)
            py_paths = [repo_dir] + [
                os.path.join(repo_dir, s)
                for s in ("src", "python")
                if os.path.isdir(os.path.join(repo_dir, s))
            ]
            env["PYTHONPATH"] = os.pathsep.join(py_paths + ([env["PYTHONPATH"]] if env.get("PYTHONPATH") else []))
            if self.worker.cuda_visible_devices is not None:
                env["CUDA_VISIBLE_DEVICES"] = str(self.worker.cuda_visible_devices)
            try:
                p = subprocess.run(
                    [self.worker.python_bin, verify_py_path, repo_dir],
                    capture_output=True,
                    text=True,
                    errors="replace",
                    timeout=timeout,
                    env=env,
                    start_new_session=True,
                )
                res = parse_verify_and_probe_output(p.stdout, p.stderr, p.returncode, (time.perf_counter() - t0) * 1000.0)
            except subprocess.TimeoutExpired:
                res = parse_verify_and_probe_output("", f"timeout_{timeout}s", 124, timeout * 1000.0)
                res["ok"] = False
                res["score"] = 0.0
                res["passed"] = False
                res["log"] = f"timeout_{timeout}s"
            res["exec_mode"] = "cold_isolated_subproc" if force_cold else "isolated_subproc_triton_interpret"
            res["result_cache_hit"] = False
        else:
            res = self.worker.run_verify(verify_py_path, repo_dir, timeout=timeout, cache_key=None)
            res["result_cache_hit"] = False

        if not force_cold and self.enable_result_cache and cache_key and res.get("ok"):
            with self._rc_lock:
                if len(self._result_cache) > 8192:
                    self._result_cache.clear()
                self._result_cache[cache_key] = dict(res)
        return res

    def run_probe(self, **kwargs: Any) -> dict[str, Any]:
        return self.worker.run_probe(**kwargs)

    def extract_diff(self, ws: str | Path, ro_base: str | Path | None = None) -> str:
        return self.tree_cache.extract_workspace_diff(ws, ro_base=ro_base)

    def destroy_workspace(self, ws: str | Path) -> float:
        return self.tree_cache.destroy_workspace(ws)

    def close(self) -> None:
        self.worker.close()

    def __enter__(self) -> FastSandboxEngine:
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.close()


def serve_unix_socket(
    sock_path: str,
    mode: str = "gpu",
    mirrors_dir: str | None = None,
    nvme_cache_root: str | None = None,
) -> None:
    """Drop-in compatible Unix-socket server for `fast_sandbox_daemon.py --serve`."""
    if os.path.exists(sock_path):
        os.unlink(sock_path)
    engine = FastSandboxEngine(mode=mode, mirrors_dir=mirrors_dir, nvme_cache_root=nvme_cache_root)
    srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    srv.bind(sock_path)
    srv.listen(64)
    stop = False

    def _sig(_s: int, _f: Any) -> None:
        nonlocal stop
        stop = True

    signal.signal(signal.SIGTERM, _sig)
    signal.signal(signal.SIGINT, _sig)
    srv.settimeout(1.0)
    try:
        while not stop:
            try:
                conn, _ = srv.accept()
            except socket.timeout:
                continue
            with conn:
                try:
                    req = _recv_frame(conn)
                    cmd = req.get("cmd", "verify")
                    if cmd in ("ping", "status"):
                        _send_frame(
                            conn,
                            {
                                "ok": True,
                                "mode": mode,
                                "warm_ms": engine.worker.warm_ms,
                                "respawns": engine.worker.respawns,
                            },
                        )
                    elif cmd == "shutdown":
                        _send_frame(conn, {"ok": True, "stopped": True})
                        stop = True
                    elif cmd == "verify":
                        res = engine.verify_workspace(
                            req["verify_py_path"],
                            req["repo_dir"],
                            timeout=int(req.get("timeout", 85)),
                            cache_key=req.get("cache_key"),
                            cold=bool(req.get("cold", False)),
                        )
                        _send_frame(conn, res)
                    else:
                        _send_frame(conn, {"ok": False, "error": f"unknown_cmd:{cmd}"})
                except Exception as exc:
                    try:
                        _send_frame(conn, {"ok": False, "error": str(exc)})
                    except Exception:
                        pass
    finally:
        srv.close()
        engine.close()
        if os.path.exists(sock_path):
            try:
                os.unlink(sock_path)
            except OSError:
                pass
