#!/usr/bin/env python3
"""
gpu_claim_uds.py — Zero-dependency Python client for Production Lease Broker over Unix Domain Socket.
Used both directly (`gpu-claim run -- ...`) and transparently inside patched RBB `bench.py` GpuLock!
"""
import argparse
import http.client
import json
import os
import signal
import socket
import subprocess
import sys
import threading
import time

DEFAULT_SOCK = os.environ.get("GPU_LEASE_SOCK", "/run/gpu-lease/broker.sock")


class UnixHTTPConnection(http.client.HTTPConnection):
    def __init__(self, unix_socket, timeout=45):
        super().__init__("localhost", timeout=timeout)
        self.unix_socket = unix_socket

    def connect(self):
        sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        sock.settimeout(self.timeout)
        sock.connect(self.unix_socket)
        self.sock = sock


def uds_req(sock_path, method, path, payload=None, timeout=45):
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
    except Exception as e:
        return 0, {"error": f"broker unreachable ({sock_path}): {e}"}
    finally:
        try:
            conn.close()
        except Exception:
            pass


def acquire_blocking(sock_path, owner, task, kind, gpus, ttl=300.0, max_s=3600.0, quiet_scope=None,
                     wait_timeout=3600.0, priority=None, fast_ack=True, numa_node=None):
    payload = {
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
    if numa_node is not None:
        payload["numa_node"] = int(numa_node)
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
    """Context manager for bench.py GpuLock integration (acquires lease, runs heartbeat thread, releases on exit)."""

    def __init__(self, what="check", gpus=1, kind=None, owner=None, task=None, sock_path=None,
                 ttl=300.0, max_s=3600.0, priority=None, quiet_scope=None, numa_node=None):
        self.what = what
        self.gpus = int(gpus)
        self.sock_path = sock_path or os.environ.get("GPU_LEASE_SOCK", DEFAULT_SOCK)
        self.owner = owner or os.environ.get("GPU_CLAIM_OWNER", "agent")
        self.task = task or os.environ.get("GPU_CLAIM_TASK", "rbb")
        self.kind = kind or self._infer_kind(what)
        self.ttl = ttl
        self.max_s = max_s
        self.priority = priority
        self.quiet_scope = quiet_scope
        self.numa_node = numa_node
        self.lease_id = None
        self.gpus_granted = []
        self.host_gpus = []
        self.cuda_devs = None
        self.granted_numa_node = 0
        self.wait_s = 0.0
        self._stop_hb = threading.Event()
        self._hb_thread = None

    @staticmethod
    def _infer_kind(what: str) -> str:
        w = (what or "").lower()
        if "final" in w:
            return "final"
        if "time" in w or "timing" in w:
            return "time"
        if "profile" in w:
            return "profile"
        if "record" in w or "traj" in w or "eval" in w or "check" in w:
            return "check"
        return "smoke"

    def _hb_loop(self):
        interval = max(15.0, self.ttl / 3.0)
        while not self._stop_hb.wait(interval):
            if self.lease_id:
                uds_req(self.sock_path, "POST", f"/v1/leases/{self.lease_id}/heartbeat", {"extend_s": self.ttl})

    def timing_window(self, phase: str = "aba", ttl_s: float = 300.0):
        """Context manager activating the broker's Dual-NUMA Timing-Window Lifecycle Gate."""
        return TimingWindowGate(
            sock_path=self.sock_path,
            lease_id=self.lease_id or "",
            owner=self.owner,
            numa_node=self.granted_numa_node,
            phase=phase,
            ttl_s=ttl_s,
        )

    def __enter__(self):
        granted = acquire_blocking(
            self.sock_path, self.owner, self.task, self.kind, self.gpus, ttl=self.ttl, max_s=self.max_s,
            quiet_scope=self.quiet_scope, priority=self.priority, numa_node=self.numa_node,
        )
        self.lease_id = granted["lease_id"]
        self.gpus_granted = list(granted.get("gpus") or [])
        self.host_gpus = list(granted.get("host_gpus") or [])
        self.cuda_devs = granted["cuda_visible_devices"]
        self.granted_numa_node = int(granted.get("numa_node", 0))
        self.wait_s = float(granted.get("wait_s", 0.0))
        # Immediate initial heartbeat acknowledges lease receipt & extends fast_ack 60s TTL -> full ttl
        uds_req(self.sock_path, "POST", f"/v1/leases/{self.lease_id}/heartbeat", {"extend_s": self.ttl})
        self._hb_thread = threading.Thread(target=self._hb_loop, daemon=True)
        self._hb_thread.start()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self._stop_hb.set()
        if self.lease_id:
            uds_req(
                self.sock_path,
                "POST",
                f"/v1/leases/{self.lease_id}/release",
                {"reason": "error" if exc_type else "done", "exit_code": 1 if exc_type else 0},
            )


class TimingWindowGate:
    """Context manager wrapping an ABA Ref/Cand timing phase with the Broker's Lifecycle Gate.

    While entered on NUMA node N, steady-state workloads already running on NUMA node 1-N keep
    running uninterrupted, while heavy new CUDA context launches / teardowns on node 1-N are
    deferred until `__exit__` so global NVIDIA RM locks never spike this timing window.
    """

    def __init__(self, sock_path=None, lease_id="", owner="", numa_node=0, phase="aba", ttl_s=300.0):
        self.sock_path = sock_path or os.environ.get("GPU_LEASE_SOCK", DEFAULT_SOCK)
        self.lease_id = lease_id or os.environ.get("GPU_LEASE_ID", "")
        self.owner = owner or os.environ.get("GPU_CLAIM_OWNER", "agent")
        self.numa_node = int(numa_node)
        self.phase = phase
        self.ttl_s = float(ttl_s)
        self.window_id = None

    def __enter__(self):
        code, resp = uds_req(self.sock_path, "POST", "/v1/timing-window/enter", {
            "lease_id": self.lease_id,
            "owner": self.owner,
            "numa_node": self.numa_node,
            "phase": self.phase,
            "ttl_s": self.ttl_s,
        })
        if code == 200:
            self.window_id = resp.get("window_id")
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        if self.window_id:
            uds_req(self.sock_path, "POST", "/v1/timing-window/exit", {"window_id": self.window_id})


def cmd_run(a, rest):
    if not rest:
        sys.stderr.write("gpu-claim run: command required after --\n")
        return 78
    try:
        granted = acquire_blocking(
            a.socket, a.owner, a.task, a.kind, a.gpus, ttl=a.ttl, max_s=a.max_s,
            quiet_scope=a.quiet_scope, wait_timeout=a.wait_timeout, priority=a.priority,
            numa_node=a.numa_node,
        )
    except Exception as e:
        sys.stderr.write(f"[gpu-claim] {e}\n")
        return 75

    lid = granted["lease_id"]
    devs = granted["cuda_visible_devices"]
    wait_s = float(granted.get("wait_s", 0.0))
    granted_numa = int(granted.get("numa_node", 0))
    stop_hb = threading.Event()
    t0 = time.time()

    def hb():
        while not stop_hb.wait(max(15.0, a.ttl / 3.0)):
            uds_req(a.socket, "POST", f"/v1/leases/{lid}/heartbeat", {"extend_s": a.ttl})

    # Immediate ACK heartbeat extends fast_ack 60s initial TTL -> full a.ttl
    uds_req(a.socket, "POST", f"/v1/leases/{lid}/heartbeat", {"extend_s": a.ttl})
    threading.Thread(target=hb, daemon=True).start()
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = devs
    env["GPU_LEASE_ID"] = lid
    env["GPU_LEASE_NUMA_NODE"] = str(granted_numa)
    env["GPU_LEASE_WAIT_S"] = str(wait_s)
    rc = 1
    proc = None
    try:
        cpu_sl = os.environ.get("OVERSUB_CPU_SLICE")
        run_cmd = ["taskset", "-c", cpu_sl, *rest] if cpu_sl else rest
        proc = subprocess.Popen(run_cmd, env=env, start_new_session=True)
        pgid = os.getpgid(proc.pid)

        def _fwd(signum, frame):
            try:
                os.killpg(pgid, signal.SIGTERM)
            except OSError:
                pass

        signal.signal(signal.SIGTERM, _fwd)
        signal.signal(signal.SIGINT, _fwd)
        rc = proc.wait()
    finally:
        stop_hb.set()
        if proc and proc.poll() is None:
            try:
                pgid = os.getpgid(proc.pid)
                os.killpg(pgid, signal.SIGTERM)
                time.sleep(1.0)
                if proc.poll() is None:
                    os.killpg(pgid, signal.SIGKILL)
            except OSError:
                pass
        code, rresp = uds_req(a.socket, "POST", f"/v1/leases/{lid}/release", {"reason": "done" if rc == 0 else f"exit_{rc}", "exit_code": rc})
        sys.stderr.write(
            f"[gpu-claim] lease={lid} owner={a.owner} kind={a.kind} gpus={devs} "
            f"wait={wait_s:.2f}s held={time.time()-t0:.2f}s clean={rresp.get('clean_gpu')} tainted={rresp.get('tainted')} rc={rc}\n"
        )
    return rc


def main():
    argv = sys.argv[1:]
    rest = []
    if "--" in argv:
        i = argv.index("--")
        argv, rest = argv[:i], argv[i + 1:]
    ap = argparse.ArgumentParser(prog="gpu-claim")
    ap.add_argument("--socket", default=DEFAULT_SOCK)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("run")
    p.add_argument("--socket", default=DEFAULT_SOCK)
    p.add_argument("--owner", default=os.environ.get("GPU_CLAIM_OWNER", "agent"))
    p.add_argument("--task", default=os.environ.get("GPU_CLAIM_TASK", "rbb"))
    p.add_argument("--kind", default="smoke", choices=["compile", "smoke", "profile", "time", "check", "final"])
    p.add_argument("--gpus", type=int, default=int(os.environ.get("GPU_CLAIM_DEFAULT_GPUS", "1")))
    p.add_argument("--ttl", type=float, default=300.0)
    p.add_argument("--max-s", type=float, default=3600.0)
    p.add_argument("--quiet-scope", default=None, choices=[None, "gpu", "numa", "all"])
    p.add_argument("--numa-node", type=int, default=None, help="Optional target NUMA node (0 or 1 on dual-NUMA 8-GPU host)")
    p.add_argument("--priority", type=float, default=None, help="Optional numeric priority override (default from kind)")
    p.add_argument("--wait-timeout", type=float, default=3600.0)
    for n in ("status", "metrics"):
        sp = sub.add_parser(n)
        sp.add_argument("--socket", default=DEFAULT_SOCK)
    a = ap.parse_args(argv)
    if a.cmd == "run":
        sys.exit(cmd_run(a, rest))
    code, resp = uds_req(a.socket, "GET", f"/v1/{a.cmd}")
    print(json.dumps(resp, indent=2))
    sys.exit(0 if code == 200 else 1)


if __name__ == "__main__":
    main()
