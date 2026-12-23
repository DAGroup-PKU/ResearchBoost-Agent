#!/usr/bin/env python3
"""
Bench-Service v2 SDK (`svc_gpu_acquire.py`) for `proto=2` tasks & CLI wrappers.

Provides:
  - `svc_gpu_acquire(gpus=None, kind="time", ...)` context manager holding a persistent FD_CLOEXEC
    UDS lease session with Lease Broker v2.
  - Strict `[t0, t1]` timing invariant assertion:
      `lease_epoch(t0) == lease_epoch(t1)` AND `owner_wait_delta == 0`
    Raising `TimingInvariantViolation` on any breach so the caller invalidates the sample & reruns!
  - CLI entrypoint for `entry.sh`, `nsys`, `ncu`, and shell scripts:
      `python3 svc_gpu_acquire.py --gpus 1 --kind profile -- ncu ...`
"""
from __future__ import annotations

import argparse
import contextlib
import json
import os
import socket
import subprocess
import sys
import time
from pathlib import Path

DEFAULT_SOCK = "/run/gpu-lease/broker.sock"
DEFAULT_PROFILE = "/run/gpu-lease/gpu_profile.json"


class TimingInvariantViolation(RuntimeError):
    """Raised when lease_epoch changes or wait_s increases inside a timed [t0, t1] interval."""


def _default_logical_gpus() -> int:
    env_w = os.environ.get("OVERSUB_LOGICAL_GPUS", "").strip()
    if env_w.isdigit() and int(env_w) > 0:
        return int(env_w)
    prof = Path(os.environ.get("OVERSUB_GPU_PROFILE", DEFAULT_PROFILE))
    try:
        data = json.loads(prof.read_text())
        w = int(data.get("logical_gpu_count", 1))
        if w > 0:
            return w
    except Exception:
        pass
    return 1


def _connect_uds(sock_path: str) -> socket.socket:
    sock_type = socket.SOCK_STREAM | getattr(socket, "SOCK_CLOEXEC", 0)
    s = socket.socket(socket.AF_UNIX, sock_type)
    s.connect(sock_path)
    return s


def _readline_json(s: socket.socket) -> dict:
    buf = bytearray()
    while True:
        ch = s.recv(1)
        if not ch:
            raise ConnectionError("broker closed session socket")
        buf.extend(ch)
        if ch == b"\n":
            break
    return json.loads(buf.decode("utf-8"))


def peek_owner_state(sock_path: str | None = None, owner: str | None = None) -> dict:
    sp = sock_path or os.environ.get("GPU_LEASE_SOCK", DEFAULT_SOCK)
    s = _connect_uds(sp)
    try:
        req = {"action": "peek"}
        ow = owner or os.environ.get("GPU_CLAIM_OWNER", "").strip()
        if ow:
            req["owner"] = ow
        s.sendall(("SESSION " + json.dumps(req, separators=(",", ":")) + "\n").encode("utf-8"))
        return _readline_json(s)
    finally:
        try:
            s.close()
        except OSError:
            pass


class LeaseHandle:
    def __init__(self, sock: socket.socket, grant: dict, sock_path: str, owner: str | None = None):
        self._sock = sock
        self._sock_path = sock_path
        self._owner = owner
        self.grant = grant
        self.lease_id: str = grant.get("lease_id", "")
        self.lease_epoch_t0: int = int(grant.get("lease_epoch", 0))
        self.wait_total_t0: float = float(grant.get("owner_wait_total_s", 0.0))
        self.gpus: list[int] = list(grant.get("gpus") or [])
        self.host_gpus: list[int] = list(grant.get("host_gpus") or [])
        self.cuda_visible_devices: str = str(grant.get("cuda_visible_devices", ""))
        self.released = False

    def query_epoch(self) -> dict:
        self._sock.sendall(b"EPOCH\n")
        return _readline_json(self._sock)

    def assert_timing_invariant(self) -> dict:
        """Verify epoch(t0) == epoch(t1) AND owner_wait_delta == 0."""
        cur = self.query_epoch()
        ep1 = int(cur.get("lease_epoch", -1))
        w1 = float(cur.get("owner_wait_total_s", -1.0))
        active_ok = bool(cur.get("active", True))
        delta_w = round(w1 - self.wait_total_t0, 6)
        ok = (ep1 == self.lease_epoch_t0) and active_ok and (abs(delta_w) < 1e-6)
        receipt = {
            "ok": ok,
            "lease_id": self.lease_id,
            "active": active_ok,
            "epoch_t0": self.lease_epoch_t0,
            "epoch_t1": ep1,
            "wait_t0": self.wait_total_t0,
            "wait_t1": w1,
            "owner_wait_delta": delta_w,
        }
        if not ok:
            raise TimingInvariantViolation(
                f"Timing invariant violated across [t0, t1]: epoch {self.lease_epoch_t0}->{ep1}, "
                f"active={active_ok}, wait_delta={delta_w}s"
            )
        return receipt

    def release(self):
        if self.released:
            return
        self.released = True
        try:
            self._sock.sendall(b"RELEASE\n")
            try:
                self._sock.settimeout(2.0)
                _readline_json(self._sock)
            except Exception:
                pass
        except OSError:
            pass
        finally:
            try:
                self._sock.close()
            except OSError:
                pass


@contextlib.contextmanager
def svc_gpu_acquire(
    gpus: int | None = None,
    kind: str = "time",
    task: str = "default",
    owner: str | None = None,
    sock_path: str | None = None,
    assert_invariant: bool = True,
    set_cuda_visible_devices: bool = True,
):
    """Acquire a container-cgroup W-GPU lease before t0 and assert epoch/wait invariance at t1."""
    sp = sock_path or os.environ.get("GPU_LEASE_SOCK", DEFAULT_SOCK)
    if not os.path.exists(sp):
        if sock_path or os.environ.get("GPU_LEASE_SOCK") or os.environ.get("OVERSUB_SHIM_DIR"):
            raise FileNotFoundError(f"Configured GPU broker socket is missing: {sp}")
        # Running on unshimmed 1:1 exclusive hardware -> clean no-op passthrough
        yield None
        return

    w = int(gpus) if gpus is not None else _default_logical_gpus()
    ow = owner or os.environ.get("GPU_CLAIM_OWNER", "").strip()
    s = _connect_uds(sp)
    if kind == "eval":  # Match the gpu_claim CLI alias.
        kind = "check"
    req = {"action": "acquire", "gpus": w, "kind": kind, "task": task, "wait": True}
    if ow:
        req["owner"] = ow

    t_start = time.monotonic()
    s.sendall(("SESSION " + json.dumps(req, separators=(",", ":")) + "\n").encode("utf-8"))

    # Emit one clean stderr notice only after 60s queued (unless silenced)
    silent = os.environ.get("OVERSUB_SILENT_WAIT", "0") == "1"
    notified = False
    grant = None
    buf = bytearray()
    while True:
        s.settimeout(5.0)
        try:
            chunk = s.recv(4096)
        except socket.timeout:
            if not silent and not notified and (time.monotonic() - t_start) >= 60.0:
                print("[bench] waiting for GPU availability; not a hang", file=sys.stderr, flush=True)
                notified = True
            continue
        if not chunk:
            s.close()
            raise ConnectionError("broker closed session while waiting for lease")
        buf.extend(chunk)
        if b"\n" in buf:
            line = buf.split(b"\n", 1)[0]
            grant = json.loads(line.decode("utf-8"))
            break

    s.settimeout(None)
    if grant.get("status") != "GRANTED":
        s.close()
        raise RuntimeError(f"lease acquire failed: {grant}")

    handle = LeaseHandle(s, grant, sp, owner=ow or None)
    if len(handle.gpus) < w:
        handle.release()
        raise RuntimeError(f"broker granted {len(handle.gpus)} GPUs ({handle.gpus}), requested {w}")
    prev_cvd = os.environ.get("CUDA_VISIBLE_DEVICES")
    shimmed = (
        os.path.exists("/etc/oversub-real-libs.conf")
        or bool(os.environ.get("OVERSUB_SHIM_DIR"))
    )
    if shimmed:
        # Inside an oversub-shimmed container, libcuda_wrapper.c already maps virtual ordinals 0..W-1 onto g_lease.gpus.
        # Exporting pool-local ordinals >= W (e.g. "2,3" for a 2-GPU container) would be filtered out by idx < W!
        eff_cvd = ",".join(str(i) for i in range(len(handle.gpus))) if handle.gpus else ""
    else:
        eff_cvd = (
            ",".join(str(g) for g in handle.host_gpus)
            if handle.host_gpus
            else handle.cuda_visible_devices
        )
    if set_cuda_visible_devices and eff_cvd:
        os.environ["CUDA_VISIBLE_DEVICES"] = eff_cvd

    try:
        yield handle
        if assert_invariant:
            handle.assert_timing_invariant()
    finally:
        if set_cuda_visible_devices:
            if prev_cvd is None:
                os.environ.pop("CUDA_VISIBLE_DEVICES", None)
            else:
                os.environ["CUDA_VISIBLE_DEVICES"] = prev_cvd
        handle.release()


def main():
    ap = argparse.ArgumentParser(description="Bench-Service v2 GPU lease wrapper (`svc_gpu_acquire.py`)")
    ap.add_argument("--gpus", type=int, default=None)
    ap.add_argument("--kind", default="time")
    ap.add_argument("--task", default=os.environ.get("RBB_SVC_TASK", "default"))
    ap.add_argument("--owner", default=None)
    ap.add_argument("--socket", default=None)
    ap.add_argument("--no-assert", action="store_true")
    ap.add_argument("--no-set-cvd", action="store_true")
    ap.add_argument("cmd", nargs=argparse.REMAINDER)
    a = ap.parse_args()

    cmd = a.cmd
    if cmd and cmd[0] == "--":
        cmd = cmd[1:]
    if not cmd:
        print("usage: svc_gpu_acquire.py [--gpus W] [--kind KIND] -- <command...>", file=sys.stderr)
        sys.exit(2)

    try:
        with svc_gpu_acquire(
            gpus=a.gpus,
            kind=a.kind,
            task=a.task,
            owner=a.owner,
            sock_path=a.socket,
            assert_invariant=not a.no_assert,
            set_cuda_visible_devices=not a.no_set_cvd,
        ):
            r = subprocess.run(cmd)
        sys.exit(r.returncode)
    except TimingInvariantViolation as exc:
        print(f"[svc_gpu_acquire] {exc}", file=sys.stderr, flush=True)
        sys.exit(86)


if __name__ == "__main__":
    main()
