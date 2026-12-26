"""Unified Two-Stage GPU Micro-Lease Coordinator, UDS Broker Client & Cold-Judge Guardrail.

Unifies `gpu_claim_uds.py` (Bench-Service v2 UDS Lease Broker client + `TimingWindowGuard`)
with standalone `fcntl.flock` micro-leases, RLVR `TrainerDrainCoordinator`, and strict `--cold` /
`--final` cold-subprocess enforcement:

  - Stage A (`compile` / `syntax`, 0 GPU lock):
      AST/bytecode syntax checks & CPU/AOT builds run with `CUDA_VISIBLE_DEVICES=""` and
      acquire ZERO GPU lock time (`gpu_lock_held_ms == 0.0`).
  - Stage B (`func` / `smoke`, 0 exclusive timing lock):
      Functional / correctness check (CPU or VRAM-aware shared GPU sub-slot when
      `vram_budget_gib <= 60 GiB`, auto-falling back to exclusive slot above 60 GiB).
      Short-circuits on failure before Stage C.
  - Stage C (`timing` `[t0, t1]`, brief exclusive GPU micro-lease):
      Acquires exclusive GPU timing lock ONLY across `[t0, t1]` via Bench-Service v2 UDS
      broker (with `TimingWindowGuard` `lease_epoch` & `wait_delta_s` verification) OR
      local `fcntl.flock` + thread lock, yielding cleanly to active RLVR Trainer steps.
  - Cold / Final Guardrail (`cold=True` / `final=True`):
      Stops all active `WarmProbeDaemon` workers, forbids in-process callables and result
      caches, sets `RBA_FINAL_COLD=1`, and runs a clean cold subprocess under exclusive lease.
"""
from __future__ import annotations

import ast
import contextlib
import fcntl
import http.client
import json
import os
import py_compile
import re
import signal
import socket
import subprocess
import sys
import tempfile
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Callable, Iterable, Sequence
from urllib.parse import quote

from rba_fast_sandbox.warm_slot import WarmProbeDaemon

DEFAULT_SOCK = os.environ.get("GPU_LEASE_SOCK", "/run/gpu-lease/broker.sock")
SHARED_SUBSLOT_VRAM_LIMIT_GIB = float(os.environ.get("SWARM_SHARED_VRAM_LIMIT_GIB", "60.0"))

_PROCESS_FLOCK_TABLE: dict[str, threading.Lock] = {}
_PROCESS_FLOCK_GUARD = threading.Lock()


def _get_process_lock(lock_path: str) -> threading.Lock:
    real = os.path.realpath(lock_path)
    with _PROCESS_FLOCK_GUARD:
        lk = _PROCESS_FLOCK_TABLE.get(real)
        if lk is None:
            lk = threading.Lock()
            _PROCESS_FLOCK_TABLE[real] = lk
        return lk


def default_lock_file() -> str:
    env_p = os.environ.get("RBA_GPU_LOCK_FILE", "").strip()
    if env_p:
        return env_p
    uid = os.getuid() if hasattr(os, "getuid") else 0
    base = "/tmp" if (os.path.isdir("/tmp") and os.access("/tmp", os.W_OK)) else tempfile.gettempdir()
    return os.path.join(base, f"rba-gpu-microlease-{uid}.lock")


class TimingWindowTaintedError(RuntimeError):
    """Raised when a strict [t0, t1] timing window observes lease_epoch drift or non-zero wait_delta."""


def detect_container_id() -> str:
    """Best-effort 12-to-64-char Docker container ID from /proc/self/cgroup, mountinfo, or hostname."""
    for path in ("/proc/self/cgroup", "/proc/self/mountinfo"):
        try:
            txt = Path(path).read_text(encoding="utf-8", errors="replace")
            m = re.search(r"(?:docker[-/]|containers/|cri-containerd-)([0-9a-f]{12,64})", txt)
            if m:
                return m.group(1)
        except OSError:
            pass
    try:
        hn = Path("/etc/hostname").read_text(encoding="utf-8").strip()
        if re.fullmatch(r"[0-9a-f]{12,64}", hn):
            return hn
    except OSError:
        pass
    return ""


class UnixHTTPConnection(http.client.HTTPConnection):
    def __init__(self, unix_socket: str, timeout: float = 45.0):
        super().__init__("localhost", timeout=timeout)
        self.unix_socket = unix_socket

    def connect(self) -> None:
        sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        sock.settimeout(self.timeout)
        sock.connect(self.unix_socket)
        self.sock = sock


def uds_req(
    sock_path: str,
    method: str,
    path: str,
    payload: dict[str, Any] | None = None,
    timeout: float = 45.0,
) -> tuple[int, dict[str, Any]]:
    body = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Content-Type": "application/json"} if body is not None else {}
    conn = UnixHTTPConnection(sock_path, timeout=timeout)
    try:
        conn.request(method, path, body=body, headers=headers)
        resp = conn.getresponse()
        raw = resp.read().decode("utf-8", errors="replace")
        try:
            data = json.loads(raw) if raw else {}
        except Exception:
            data = {"raw": raw}
        return resp.status, data
    except Exception as exc:
        return 0, {"error": f"broker unreachable ({sock_path}): {exc}"}
    finally:
        try:
            conn.close()
        except Exception:
            pass


def query_owner_state(sock_path: str, owner: str, timeout: float = 5.0) -> dict[str, Any] | None:
    """Query Bench-Service v2 `/v1/owner/<owner>/state` and return normalized epoch & wait totals."""
    ow = (owner or "").strip()
    if not ow or not sock_path or not os.path.exists(sock_path):
        return None
    code, data = uds_req(sock_path, "GET", f"/v1/owner/{quote(ow, safe='')}/state", timeout=timeout)
    if code != 200 or not isinstance(data, dict):
        return None
    return {
        "owner": ow,
        "lease_epoch": int(data.get("lease_epoch") or 0),
        "credited_wait_s": float(data.get("credited_wait_s") or 0.0),
        "total_queued_s": float(data.get("total_queued_s") or data.get("credited_wait_s") or 0.0),
        "uncredited_wait_s": float(data.get("uncredited_wait_s") or 0.0),
        "raw": data,
    }


def resolve_stage_lease_policy(
    kind: str,
    gpus: int,
    *,
    vram_budget_gib: float | None = None,
    shared_ok: bool = False,
    quiet_scope: str | None = None,
    vram_limit_gib: float | None = None,
) -> dict[str, Any]:
    """Resolve two-stage micro-lease policy for a workload:
      - `compile` or `gpus <= 0`: Stage A CPU-only build -> 0 GPU lease.
      - `time` / `timing` / `final` / `cold`: Stage C timing -> exclusive quiet lock (`quiet_scope="all"`).
      - `smoke` / `check` / `func` with `shared_ok=True`: Stage B functional check -> shared sub-slot
        (`quiet_scope="gpu"`) ONLY if `vram_budget_gib <= vram_limit_gib` (60 GiB); otherwise
        falls back to exclusive full-slot to prevent OOM.
    """
    limit = float(SHARED_SUBSLOT_VRAM_LIMIT_GIB if vram_limit_gib is None else vram_limit_gib)
    k = (kind or "smoke").strip().lower()
    req_gpus = int(gpus)

    if k in ("compile", "syntax") or req_gpus <= 0:
        return {
            "stage": "compile",
            "acquire_gpu": False,
            "gpus": 0,
            "quiet_scope": None,
            "shared_subslot": False,
            "exclusive": False,
            "vram_budget_gib": vram_budget_gib,
            "reason": "stage_a_compile_zero_gpu_lease",
        }

    if k in ("time", "timing", "final", "cold"):
        return {
            "stage": "timing",
            "acquire_gpu": True,
            "gpus": req_gpus,
            "quiet_scope": quiet_scope or "all",
            "shared_subslot": False,
            "exclusive": True,
            "vram_budget_gib": vram_budget_gib,
            "reason": "stage_c_timing_exclusive_quiet_lock",
        }

    if k in ("smoke", "check", "func") and shared_ok:
        if vram_budget_gib is not None and float(vram_budget_gib) <= limit:
            return {
                "stage": "check_shared",
                "acquire_gpu": True,
                "gpus": req_gpus,
                "quiet_scope": quiet_scope or "gpu",
                "shared_subslot": True,
                "exclusive": False,
                "vram_budget_gib": float(vram_budget_gib),
                "reason": f"stage_b_shared_subslot_vram_{float(vram_budget_gib):.1f}GiB_le_{limit:.1f}GiB",
            }
        fb_reason = (
            "vram_budget_unknown_fallback_exclusive"
            if vram_budget_gib is None
            else f"vram_budget_{float(vram_budget_gib):.1f}GiB_gt_{limit:.1f}GiB_fallback_exclusive"
        )
        return {
            "stage": "check_exclusive_fallback",
            "acquire_gpu": True,
            "gpus": req_gpus,
            "quiet_scope": quiet_scope or "all",
            "shared_subslot": False,
            "exclusive": True,
            "vram_budget_gib": vram_budget_gib,
            "reason": fb_reason,
        }

    return {
        "stage": "standard",
        "acquire_gpu": True,
        "gpus": req_gpus,
        "quiet_scope": quiet_scope,
        "shared_subslot": False,
        "exclusive": quiet_scope == "all",
        "vram_budget_gib": vram_budget_gib,
        "reason": f"standard_{k}",
    }


class TimingWindowGuard:
    """Bracket a timing segment `[t0, t1]` and verify lease integrity via Bench-Service v2."""

    def __init__(
        self,
        sock_path: str | None = None,
        owner: str | None = None,
        *,
        allow_epoch_delta: int = 0,
        raise_on_taint: bool = False,
        timeout: float = 5.0,
    ):
        self.sock_path = sock_path or os.environ.get("GPU_LEASE_SOCK", DEFAULT_SOCK)
        self.owner = (owner or os.environ.get("GPU_CLAIM_OWNER", "")).strip()
        self.allow_epoch_delta = int(allow_epoch_delta)
        self.raise_on_taint = bool(raise_on_taint)
        self.timeout = float(timeout)
        self.state_t0: dict[str, Any] | None = None
        self.state_t1: dict[str, Any] | None = None
        self.receipt: dict[str, Any] = {"checked": False, "clean": True}
        self.tainted: bool = False

    def __enter__(self) -> TimingWindowGuard:
        self.state_t0 = query_owner_state(self.sock_path, self.owner, timeout=self.timeout)
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> bool:
        self.state_t1 = query_owner_state(self.sock_path, self.owner, timeout=self.timeout)
        if self.state_t0 is None or self.state_t1 is None:
            self.receipt = {
                "checked": False,
                "owner": self.owner,
                "clean": True,
                "reason": "broker_state_unavailable",
            }
            return False

        ep0 = int(self.state_t0["lease_epoch"])
        ep1 = int(self.state_t1["lease_epoch"])
        w0 = float(self.state_t0["total_queued_s"])
        w1 = float(self.state_t1["total_queued_s"])
        ep_delta = ep1 - ep0
        wait_delta = round(max(0.0, w1 - w0), 6)
        epoch_ok = (ep_delta == 0) if self.allow_epoch_delta == 0 else (0 <= ep_delta <= self.allow_epoch_delta)
        wait_ok = wait_delta == 0.0
        clean = bool(epoch_ok and wait_ok)
        self.tainted = not clean
        self.receipt = {
            "checked": True,
            "owner": self.owner,
            "epoch_t0": ep0,
            "epoch_t1": ep1,
            "epoch_delta": ep_delta,
            "wait_t0_s": round(w0, 6),
            "wait_t1_s": round(w1, 6),
            "wait_delta_s": wait_delta,
            "epoch_unchanged": ep0 == ep1,
            "allow_epoch_delta": self.allow_epoch_delta,
            "clean": clean,
        }
        if self.tainted and self.raise_on_taint and exc_type is None:
            raise TimingWindowTaintedError(
                f"timing window tainted for {self.owner}: "
                f"epoch {ep0}->{ep1} (delta={ep_delta}, max={self.allow_epoch_delta}), "
                f"wait_delta={wait_delta:.3f}s"
            )
        return False


def acquire_blocking(
    sock_path: str,
    owner: str,
    task: str,
    kind: str,
    gpus: int,
    ttl: float = 300.0,
    max_s: float = 3600.0,
    quiet_scope: str | None = None,
    wait_timeout: float = 3600.0,
    priority: float | None = None,
    fast_ack: bool = True,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "owner": owner,
        "task": task,
        "kind": kind,
        "gpus": int(gpus),
        "ttl_s": float(ttl),
        "max_s": float(max_s),
        "fast_ack": bool(fast_ack),
    }
    if quiet_scope:
        payload["quiet_scope"] = quiet_scope
    if priority is not None:
        payload["priority"] = float(priority)
    cid = detect_container_id()
    if cid:
        payload["container_id"] = cid
    code, resp = uds_req(sock_path, "POST", "/v1/leases/acquire", payload)
    if code == 400:
        raise RuntimeError(f"gpu-claim invalid request: {resp}")
    if code != 200:
        raise RuntimeError(f"gpu-claim acquire failed (HTTP {code}): {resp}")
    if resp.get("status") == "GRANTED":
        return resp

    tid = resp["ticket_id"]
    deadline = time.time() + wait_timeout
    try:
        while True:
            rem = deadline - time.time()
            if rem <= 0:
                uds_req(sock_path, "DELETE", f"/v1/tickets/{tid}")
                raise TimeoutError(f"gpu-claim timed out after {wait_timeout}s waiting for {tid}")
            ps = min(15.0, max(1.0, rem))
            pcode, presp = uds_req(sock_path, "GET", f"/v1/tickets/{tid}?wait_s={ps}", timeout=ps + 15)
            if pcode == 200 and presp.get("status") == "GRANTED":
                return presp
            if pcode == 200 and presp.get("status") == "QUEUED":
                continue
            raise RuntimeError(f"gpu-claim ticket {tid} failed: HTTP {pcode} {presp}")
    except BaseException:
        uds_req(sock_path, "DELETE", f"/v1/tickets/{tid}")
        raise


class ManagedLease:
    """Context manager supporting Bench-Service v2 UDS broker with automatic `fcntl.flock` fallback."""

    def __init__(
        self,
        what: str = "check",
        gpus: int = 1,
        kind: str | None = None,
        owner: str | None = None,
        task: str | None = None,
        sock_path: str | None = None,
        lock_file: str | None = None,
        ttl: float = 300.0,
        max_s: float = 3600.0,
        priority: float | None = None,
        quiet_scope: str | None = None,
        vram_budget_gib: float | None = None,
        shared_ok: bool = False,
        fallback_to_flock: bool = True,
    ):
        self.what = what
        self.gpus = int(gpus)
        self.sock_path = sock_path or os.environ.get("GPU_LEASE_SOCK", DEFAULT_SOCK)
        self.lock_file = lock_file or default_lock_file()
        self.owner = owner or os.environ.get("GPU_CLAIM_OWNER", "agent")
        self.task = task or os.environ.get("GPU_CLAIM_TASK", "rba")
        self.kind = kind or self._infer_kind(what)
        self.ttl = ttl
        self.max_s = max_s
        self.priority = priority
        self.vram_budget_gib = vram_budget_gib
        self.shared_ok = bool(shared_ok)
        self.fallback_to_flock = bool(fallback_to_flock)
        self.policy = resolve_stage_lease_policy(
            self.kind,
            self.gpus,
            vram_budget_gib=self.vram_budget_gib,
            shared_ok=self.shared_ok,
            quiet_scope=quiet_scope,
        )
        self.quiet_scope = self.policy["quiet_scope"]
        self.lease_id: str | None = None
        self.lease_epoch: int | None = None
        self.gpus_granted: list[int] = []
        self.host_gpus: list[int] = []
        self.cuda_devs: str | None = "" if not self.policy["acquire_gpu"] else None
        self.wait_s: float = 0.0
        self.held_s: float = 0.0
        self.backend: str = "none"
        self._t_acquired: float = 0.0
        self._stop_hb = threading.Event()
        self._hb_thread: threading.Thread | None = None
        self._flock_fd: Any = None
        self._proc_lock: threading.Lock | None = None

    @staticmethod
    def _infer_kind(what: str) -> str:
        w = (what or "").lower()
        if "compile" in w or "build" in w or "syntax" in w:
            return "compile"
        if "final" in w or "cold" in w:
            return "final"
        if "time" in w or "timing" in w:
            return "time"
        if "profile" in w:
            return "profile"
        if "record" in w or "traj" in w or "eval" in w or "check" in w:
            return "check"
        return "smoke"

    def _hb_loop(self) -> None:
        interval = max(15.0, self.ttl / 3.0)
        while not self._stop_hb.wait(interval):
            if self.lease_id:
                uds_req(self.sock_path, "POST", f"/v1/leases/{self.lease_id}/heartbeat", {"extend_s": self.ttl})

    def __enter__(self) -> ManagedLease:
        if not self.policy["acquire_gpu"]:
            self.backend = "zero_gpu"
            self.lease_id = None
            self.cuda_devs = ""
            self.wait_s = 0.0
            self._t_acquired = time.perf_counter()
            return self

        t_wait0 = time.perf_counter()
        if self.sock_path and os.path.exists(self.sock_path):
            granted = acquire_blocking(
                self.sock_path,
                self.owner,
                self.task,
                self.kind,
                self.policy["gpus"],
                ttl=self.ttl,
                max_s=self.max_s,
                quiet_scope=self.quiet_scope,
                priority=self.priority,
            )
            self.backend = "uds_broker"
            self.lease_id = granted["lease_id"]
            self.lease_epoch = granted.get("lease_epoch")
            self.gpus_granted = list(granted.get("gpus") or [])
            self.host_gpus = list(granted.get("host_gpus") or [])
            self.cuda_devs = granted["cuda_visible_devices"]
            self.wait_s = float(granted.get("wait_s", time.perf_counter() - t_wait0))
            self._t_acquired = time.perf_counter()
            uds_req(self.sock_path, "POST", f"/v1/leases/{self.lease_id}/heartbeat", {"extend_s": self.ttl})
            self._hb_thread = threading.Thread(target=self._hb_loop, daemon=True)
            self._hb_thread.start()
            return self

        if not self.fallback_to_flock:
            raise RuntimeError(f"UDS GPU lease broker socket not found: {self.sock_path}")

        os.makedirs(os.path.dirname(os.path.abspath(self.lock_file)), exist_ok=True)
        shared_mode = bool(self.policy.get("shared_subslot") and not self.policy.get("exclusive"))
        if not shared_mode:
            self._proc_lock = _get_process_lock(self.lock_file)
            self._proc_lock.acquire()
        try:
            self._flock_fd = open(self.lock_file, "a+", encoding="utf-8")
            fcntl.flock(self._flock_fd.fileno(), fcntl.LOCK_SH if shared_mode else fcntl.LOCK_EX)
        except BaseException:
            if self._proc_lock is not None:
                self._proc_lock.release()
                self._proc_lock = None
            raise

        self.backend = "flock_shared" if shared_mode else "flock_exclusive"
        self.lease_id = f"flock-{uuid.uuid4().hex[:10]}"
        self.cuda_devs = os.environ.get("CUDA_VISIBLE_DEVICES")
        self.wait_s = time.perf_counter() - t_wait0
        self._t_acquired = time.perf_counter()
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        if self._t_acquired:
            self.held_s = max(0.0, time.perf_counter() - self._t_acquired)
        self._stop_hb.set()
        if self.backend == "uds_broker" and self.lease_id:
            uds_req(
                self.sock_path,
                "POST",
                f"/v1/leases/{self.lease_id}/release",
                {"reason": "error" if exc_type else "done", "exit_code": 1 if exc_type else 0},
            )
        if self._flock_fd is not None:
            try:
                fcntl.flock(self._flock_fd.fileno(), fcntl.LOCK_UN)
            except OSError:
                pass
            try:
                self._flock_fd.close()
            except OSError:
                pass
            self._flock_fd = None
        if self._proc_lock is not None:
            self._proc_lock.release()
            self._proc_lock = None


# ---------------------------------------------------------------------------
# RLVR Trainer Active-Step Drain Hooks (`TrainerDrainCoordinator`)
# ---------------------------------------------------------------------------
class TrainerDrainCoordinator:
    """Coordinates colocated RLVR Trainer active steps with Rollout Stage-C GPU micro-leases.

    Works across threads and processes via an atomic marker directory (`state_dir`):
      - When the Trainer calls `with drain.trainer_active_step():`, new Stage-C GPU timing
        verifications pause before acquiring the GPU lock, and the Trainer waits until all
        in-flight Stage-C verifiers drain to 0 before starting NCCL/backward/optimizer.step().
    """

    def __init__(self, state_dir: str | Path | None = None):
        uid = os.getuid() if hasattr(os, "getuid") else 0
        base = "/tmp" if (os.path.isdir("/tmp") and os.access("/tmp", os.W_OK)) else tempfile.gettempdir()
        self.state_dir = str(
            state_dir
            or os.environ.get("RBA_TRAINER_DRAIN_DIR", "").strip()
            or os.path.join(base, f"rba-trainer-drain-{uid}")
        )
        os.makedirs(self.state_dir, exist_ok=True)
        self._stepping_file = os.path.join(self.state_dir, "trainer.stepping")

    def is_trainer_stepping(self) -> bool:
        return os.path.exists(self._stepping_file)

    def active_verifier_count(self) -> int:
        try:
            count = 0
            for entry in os.scandir(self.state_dir):
                if entry.name.startswith("verifier.") and entry.name.endswith(".active"):
                    # Prune dead-PID markers automatically
                    parts = entry.name.split(".")
                    if len(parts) >= 4:
                        try:
                            pid = int(parts[1])
                            os.kill(pid, 0)
                        except ProcessLookupError:
                            try:
                                os.unlink(entry.path)
                            except OSError:
                                pass
                            continue
                        except PermissionError:
                            pass
                    count += 1
            return count
        except OSError:
            return 0

    def wait_until_verifiers_drained(self, timeout_s: float = 60.0) -> bool:
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            if self.active_verifier_count() == 0:
                return True
            time.sleep(0.01)
        return self.active_verifier_count() == 0

    @contextlib.contextmanager
    def trainer_active_step(self, drain_timeout_s: float = 60.0):
        """Bracket an RLVR Trainer `forward_backward + optimizer.step()` window."""
        os.makedirs(self.state_dir, exist_ok=True)
        with open(self._stepping_file, "w", encoding="utf-8") as f:
            f.write(f"{os.getpid()} {time.time()}\n")
        try:
            self.wait_until_verifiers_drained(timeout_s=drain_timeout_s)
            yield self
        finally:
            try:
                os.unlink(self._stepping_file)
            except OSError:
                pass

    @contextlib.contextmanager
    def verifier_step_guard(self, wait_timeout_s: float = 120.0):
        """Pause Stage-C GPU micro-lease entry if the Trainer is stepping, and register active token."""
        deadline = time.monotonic() + wait_timeout_s
        while self.is_trainer_stepping():
            if time.monotonic() >= deadline:
                break
            time.sleep(0.01)
        os.makedirs(self.state_dir, exist_ok=True)
        token = os.path.join(
            self.state_dir,
            f"verifier.{os.getpid()}.{threading.get_ident()}.{uuid.uuid4().hex[:8]}.active",
        )
        with open(token, "w", encoding="utf-8") as f:
            f.write(f"{time.time()}\n")
        try:
            yield
        finally:
            try:
                os.unlink(token)
            except OSError:
                pass


# ---------------------------------------------------------------------------
# Subprocess & Syntax check helpers
# ---------------------------------------------------------------------------
def check_python_syntax_files(files: Iterable[str | Path], *, check_bytecode: bool = True) -> dict[str, Any]:
    """0-GPU AST + bytecode pre-check for candidate Python files."""
    t0 = time.perf_counter()
    checked: list[str] = []
    for f in files:
        fp = str(f)
        if not os.path.isfile(fp):
            return {
                "ok": False,
                "rc": 1,
                "error": f"file_not_found:{fp}",
                "checked_files": checked,
                "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            }
        try:
            src = Path(fp).read_text(encoding="utf-8")
            ast.parse(src, filename=fp)
            if check_bytecode:
                with tempfile.NamedTemporaryFile(suffix=".pyc", delete=True) as tmp_pyc:
                    py_compile.compile(fp, cfile=tmp_pyc.name, doraise=True)
            checked.append(fp)
        except (SyntaxError, py_compile.PyCompileError, UnicodeDecodeError) as exc:
            return {
                "ok": False,
                "rc": 1,
                "error": f"{type(exc).__name__}: {exc}",
                "failed_file": fp,
                "checked_files": checked,
                "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            }
    return {
        "ok": True,
        "rc": 0,
        "checked_files": checked,
        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
    }


def _run_step_action(
    action: Callable[[], dict[str, Any] | bool] | Sequence[str] | str,
    *,
    env: dict[str, str],
    cwd: str | None = None,
    timeout_s: float = 300.0,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    if callable(action):
        raw = action()
        el = round((time.perf_counter() - t0) * 1000.0, 2)
        if isinstance(raw, dict):
            out = dict(raw)
            out.setdefault("ok", out.get("rc", 0) == 0)
            out.setdefault("rc", 0 if out["ok"] else 1)
            out.setdefault("elapsed_ms", el)
            return out
        ok = bool(raw)
        return {"ok": ok, "rc": 0 if ok else 1, "elapsed_ms": el}

    cmd: list[str] | str
    use_shell = isinstance(action, str)
    cmd = action if use_shell else [str(x) for x in action]
    try:
        p = subprocess.run(
            cmd,
            shell=use_shell,
            cwd=cwd or None,
            env=env,
            capture_output=True,
            text=True,
            errors="replace",
            timeout=timeout_s,
            start_new_session=True,
        )
        return {
            "ok": p.returncode == 0,
            "rc": p.returncode,
            "stdout": p.stdout[-16384:],
            "stderr": p.stderr[-8192:],
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }
    except subprocess.TimeoutExpired as exc:
        return {
            "ok": False,
            "rc": 124,
            "stdout": (exc.stdout or "")[-4096:] if isinstance(exc.stdout, str) else "",
            "stderr": f"timeout_{timeout_s}s",
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }


# ---------------------------------------------------------------------------
# Unified Two-Stage Micro-Lease Orchestrator (`TwoStageMicroLease`)
# ---------------------------------------------------------------------------
class TwoStageMicroLease:
    """Two-Stage (A: 0-GPU compile -> B: functional -> C: `[t0, t1]` exclusive GPU micro-lease)
    coordinator with RLVR Trainer drain hooks and strict `--cold` / `--final` isolation."""

    def __init__(
        self,
        *,
        sock_path: str | None = None,
        lock_file: str | None = None,
        owner: str | None = None,
        task: str | None = None,
        gpus: int = 1,
        vram_budget_gib: float | None = None,
        shared_ok: bool = False,
        trainer_drain: TrainerDrainCoordinator | None = None,
        fallback_to_flock: bool = True,
    ):
        self.sock_path = sock_path or os.environ.get("GPU_LEASE_SOCK", DEFAULT_SOCK)
        self.lock_file = lock_file or default_lock_file()
        self.owner = owner or os.environ.get("GPU_CLAIM_OWNER", "agent")
        self.task = task or os.environ.get("GPU_CLAIM_TASK", "rba")
        self.gpus = int(gpus)
        self.vram_budget_gib = vram_budget_gib
        self.shared_ok = bool(shared_ok)
        self.trainer_drain = trainer_drain
        self.fallback_to_flock = bool(fallback_to_flock)

    @contextlib.contextmanager
    def timing_micro_lease(self, *, strict_timing: bool = False):
        """Acquire exclusive `[t0, t1]` Stage-C GPU timing micro-lease (with Trainer drain guard
        and `TimingWindowGuard`)."""
        drain_cm = self.trainer_drain.verifier_step_guard() if self.trainer_drain is not None else contextlib.nullcontext()
        with drain_cm:
            lease = ManagedLease(
                what="time",
                gpus=self.gpus,
                kind="time",
                owner=self.owner,
                task=self.task,
                sock_path=self.sock_path,
                lock_file=self.lock_file,
                quiet_scope="all",
                fallback_to_flock=self.fallback_to_flock,
            )
            with lease:
                guard = TimingWindowGuard(
                    self.sock_path,
                    self.owner,
                    allow_epoch_delta=0,
                    raise_on_taint=strict_timing,
                )
                with guard:
                    yield lease, guard

    def run_cold_isolated(
        self,
        cmd: Sequence[str] | str,
        *,
        cwd: str | None = None,
        timeout_s: float = 3600.0,
        extra_env: dict[str, str] | None = None,
        strict_timing: bool = False,
    ) -> dict[str, Any]:
        """Strict `--cold` / `--final` execution guardrail:
          1. Rejects in-process Python callables (must spawn a fresh cold OS subprocess).
          2. Immediately stops all warm probe daemons (`WarmProbeDaemon.stop_all()`).
          3. Strips warm-cache / warm-socket shortcuts and sets `RBA_FINAL_COLD=1`.
          4. Runs `cmd` in a clean session under an exclusive full-slot GPU lease.
        """
        if callable(cmd):
            raise TypeError("cold/final verification requires an isolated subprocess command, not an in-process callable")
        if not cmd:
            raise ValueError("cold/final verification command must not be empty")

        stopped_daemons = WarmProbeDaemon.stop_all()
        env = dict(os.environ)
        for warm_var in ("RBA_WARM_SOCK_CPU", "RBA_WARM_SOCK_GPU", "BENCH_WARM_SOCK_CPU", "BENCH_WARM_SOCK_GPU"):
            env.pop(warm_var, None)
        env["RBA_FINAL_COLD"] = "1"
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        env["PYTHONUNBUFFERED"] = "1"
        if extra_env:
            env.update(extra_env)

        with self.timing_micro_lease(strict_timing=strict_timing) as (lease, guard):
            if lease.cuda_devs is not None:
                env["CUDA_VISIBLE_DEVICES"] = lease.cuda_devs
            step_res = _run_step_action(cmd, env=env, cwd=cwd, timeout_s=timeout_s)

        return {
            "ok": bool(step_res.get("ok")),
            "rc": int(step_res.get("rc", 1)),
            "stage": "cold",
            "cold_isolated": True,
            "warm_daemons_stopped": stopped_daemons,
            "gpu_lock_acquired": True,
            "gpu_lock_backend": lease.backend,
            "gpu_lock_wait_ms": round(lease.wait_s * 1000.0, 3),
            "gpu_lock_held_ms": round(lease.held_s * 1000.0, 3),
            "timing_receipt": guard.receipt,
            "timing_clean": not guard.tainted,
            "result": step_res,
        }

    def run_pipeline(
        self,
        *,
        syntax_files: Iterable[str | Path] = (),
        stage_a_compile: Callable[[], dict[str, Any] | bool] | Sequence[str] | str | None = None,
        stage_b_func: Callable[[], dict[str, Any] | bool] | Sequence[str] | str | None = None,
        stage_c_timing: Callable[[], dict[str, Any] | bool] | Sequence[str] | str | None = None,
        func_needs_gpu: bool = False,
        cold: bool = False,
        final: bool = False,
        cwd: str | None = None,
        timeout_s: float = 300.0,
        strict_timing: bool = False,
    ) -> dict[str, Any]:
        """Execute Stage A (0-GPU compile) -> Stage B (functional) -> Stage C (`[t0, t1]` exclusive
        GPU timing micro-lease), short-circuiting immediately so compile/functional failures hold
        0.0 ms of exclusive timing GPU lock!"""
        if cold or final or os.environ.get("RBA_FINAL_COLD") == "1":
            target_cmd = stage_c_timing or stage_b_func or stage_a_compile
            if target_cmd is None:
                raise ValueError("cold/final mode requires a command to execute")
            return self.run_cold_isolated(
                target_cmd,  # type: ignore[arg-type]
                cwd=cwd,
                timeout_s=timeout_s,
                strict_timing=strict_timing,
            )

        receipt: dict[str, Any] = {
            "ok": True,
            "rc": 0,
            "cold_isolated": False,
            "failed_stage": None,
            "gpu_lock_acquired": False,
            "gpu_lock_backend": "none",
            "gpu_lock_wait_ms": 0.0,
            "gpu_lock_held_ms": 0.0,
            "stage_a": None,
            "stage_b": None,
            "stage_c": None,
        }

        # ---- Stage A: 0-GPU Syntax / AST / Compile Pre-Check ----
        sfiles = list(syntax_files or ())
        if sfiles or stage_a_compile is not None:
            t_a0 = time.perf_counter()
            if sfiles:
                syn_res = check_python_syntax_files(sfiles)
                if not syn_res["ok"]:
                    receipt["ok"] = False
                    receipt["rc"] = int(syn_res.get("rc", 1))
                    receipt["failed_stage"] = "compile"
                    receipt["stage_a"] = syn_res
                    return receipt

            if stage_a_compile is not None:
                env_a = dict(os.environ)
                env_a["CUDA_VISIBLE_DEVICES"] = ""
                env_a["GPU_LEASE_STAGE"] = "compile"
                env_a["GPU_LEASE_GPUS"] = "0"
                res_a = _run_step_action(stage_a_compile, env=env_a, cwd=cwd, timeout_s=timeout_s)
                res_a["elapsed_ms"] = round((time.perf_counter() - t_a0) * 1000.0, 2)
                receipt["stage_a"] = res_a
                if not res_a.get("ok"):
                    receipt["ok"] = False
                    receipt["rc"] = int(res_a.get("rc", 1))
                    receipt["failed_stage"] = "compile"
                    return receipt
            else:
                receipt["stage_a"] = syn_res

        # ---- Stage B: Functional / Numerics Check (0 exclusive timing lock) ----
        if stage_b_func is not None:
            env_b = dict(os.environ)
            env_b["GPU_LEASE_STAGE"] = "func"
            if func_needs_gpu:
                lease_b = ManagedLease(
                    what="check",
                    gpus=self.gpus,
                    kind="check",
                    owner=self.owner,
                    task=self.task,
                    sock_path=self.sock_path,
                    lock_file=self.lock_file,
                    vram_budget_gib=self.vram_budget_gib,
                    shared_ok=self.shared_ok,
                    fallback_to_flock=self.fallback_to_flock,
                )
                with lease_b:
                    if lease_b.cuda_devs is not None:
                        env_b["CUDA_VISIBLE_DEVICES"] = lease_b.cuda_devs
                    res_b = _run_step_action(stage_b_func, env=env_b, cwd=cwd, timeout_s=timeout_s)
                res_b["lease_policy"] = lease_b.policy
            else:
                env_b.setdefault("CUDA_VISIBLE_DEVICES", "")
                res_b = _run_step_action(stage_b_func, env=env_b, cwd=cwd, timeout_s=timeout_s)

            receipt["stage_b"] = res_b
            if not res_b.get("ok"):
                receipt["ok"] = False
                receipt["rc"] = int(res_b.get("rc", 1))
                receipt["failed_stage"] = "func"
                return receipt

        # ---- Stage C: Brief Exclusive [t0, t1] GPU Timing Micro-Lease ----
        if stage_c_timing is not None:
            env_c = dict(os.environ)
            env_c["GPU_LEASE_STAGE"] = "timing"
            with self.timing_micro_lease(strict_timing=strict_timing) as (lease_c, guard_c):
                if lease_c.cuda_devs is not None:
                    env_c["CUDA_VISIBLE_DEVICES"] = lease_c.cuda_devs
                res_c = _run_step_action(stage_c_timing, env=env_c, cwd=cwd, timeout_s=timeout_s)

            receipt["gpu_lock_acquired"] = True
            receipt["gpu_lock_backend"] = lease_c.backend
            receipt["gpu_lock_wait_ms"] = round(lease_c.wait_s * 1000.0, 3)
            receipt["gpu_lock_held_ms"] = round(lease_c.held_s * 1000.0, 3)
            receipt["timing_receipt"] = guard_c.receipt
            receipt["timing_clean"] = not guard_c.tainted
            receipt["stage_c"] = res_c
            if not res_c.get("ok"):
                receipt["ok"] = False
                receipt["rc"] = int(res_c.get("rc", 1))
                receipt["failed_stage"] = "timing"

        return receipt
