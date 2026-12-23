#!/usr/bin/env python3
"""
Bench-Service v2 Host-Authoritative GPU Lease Broker & 1s Monotonic Wait Ledger (`lease_broker_v2.py`).

Implements the 4-model signed-off Transparent GPU Oversubscription & Wait-Time Accounting Protocol:
  1. Exact container-cgroup owner identification (`SO_PEERCRED` PID -> Docker cgroup ID) with
     container-cgroup multi-rank coalescing (`torchrun`, `mp.spawn`, `Ray`, `sglang`, `vLLM`).
  2. Exact W in {1, 2, 4} atomic leases per 4-GPU NUMA half with pair-preserving (0,1)/(2,3)
     placement + FIFO with 60s head-ticket backfill stop.
  3. Persistent FD_CLOEXEC UDS session tracking via `epoll` (`EPOLLHUP` on crash/SIGKILL/OOM)
     + verified drain (PF_EXITING filter, <256 MiB VRAM across two 250ms samples,
     `ncu --clock-control reset`, quarantine on residue).
  4. Canonical 1s Monotonic Host Wait Ledger persisted in SQLite WAL:
       IdleWait(u, t) = 1 iff Q(u,t) >= 1 and A(u,t) == 0 and L(u,t) == 0 and cpu_1s(u,t) <= 0.25
     (whole-cgroup CPU delta with NO process exclusions; L(u,t) from host model-gateway;
     strictly monotonic forward integration; exports raw credited intervals C_intervals +
     uncredited_wait_s + /v1/owner/<id>/state).
  5. Queue-wait SLA controls:
     - 180s priority escalation
     - 120s sticky queue-position retention on kill (0 credit while disconnected)
     - 60s idle-hog alert + half admission pause (NEVER kills live agent servers)
     - 80% cap head-of-queue boost & 100% cap `infra_void` flag
     - rolling `p95_wait_s` export.
"""
from __future__ import annotations

import argparse
import collections
import fcntl
import stat
import io
import json
import math
import os
import re
import select
import signal
import socket
import sqlite3
import struct
import subprocess
import sys
import threading
import time
import urllib.request
import uuid
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlparse

KIND_CONFIG = {
    "final":   {"prio": 100, "ttl": 300, "max_s": 7200, "settle_s": 10.0, "default_scope": "all"},
    "check":   {"prio": 80,  "ttl": 300, "max_s": 5400, "settle_s": 3.0,  "default_scope": "gpu"},
    "time":    {"prio": 80,  "ttl": 300, "max_s": 3600, "settle_s": 3.0,  "default_scope": "gpu"},
    "profile": {"prio": 50,  "ttl": 300, "max_s": 2400, "settle_s": 0.0,  "default_scope": "gpu"},
    "auto":    {"prio": 45,  "ttl": 300, "max_s": 3600, "settle_s": 0.0,  "default_scope": "gpu"},
    "smoke":   {"prio": 40,  "ttl": 180, "max_s": 1800, "settle_s": 0.0,  "default_scope": "gpu"},
    "compile": {"prio": 20,  "ttl": 180, "max_s": 1800, "settle_s": 0.0,  "default_scope": "gpu"},
}

PF_EXITING = 0x00000004
SO_PEERCRED = getattr(socket, "SO_PEERCRED", 17)
DOCKER_CID_RE = re.compile(r"(?:docker[-/]|cri-containerd[-/]|containerd[-/])([0-9a-f]{64})")
DOCKER_CID_SHORT_RE = re.compile(r"/docker/([0-9a-f]{12,64})")
SLOTD_CID_RE = re.compile(r"/([0-9a-f]{64})(?:/|$)")


def now_wall() -> float:
    return time.time()


def now_mono() -> float:
    return time.monotonic()


def proc_is_exiting(pid: int) -> bool:
    """Return True if process is gone, zombie, or has kernel PF_EXITING flag."""
    try:
        st = Path(f"/proc/{pid}/stat").read_text()
        rp = st.rfind(")")
        fields = st[rp + 2:].split()
        state = fields[0]
        flags = int(fields[6])
        return state in ("Z", "X", "x") or bool(flags & PF_EXITING)
    except Exception:
        return True


def proc_cgroup_info(pid: int) -> tuple[str, str]:
    """Return (container_id_or_empty, canonical_cgroup_relpath) for host PID."""
    try:
        txt = Path(f"/proc/{pid}/cgroup").read_text()
    except Exception:
        return "", ""
    cid = ""
    cpu_path = ""
    v2_path = ""
    for line in txt.splitlines():
        parts = line.split(":", 2)
        if len(parts) != 3:
            continue
        hier, ctrls, rel = parts
        m = DOCKER_CID_RE.search(rel) or DOCKER_CID_SHORT_RE.search(rel) or SLOTD_CID_RE.search(rel)
        if m and not cid:
            cid = m.group(1)
        if hier == "0" and ctrls == "":
            v2_path = rel
        if "cpuacct" in ctrls.split(",") or "cpu" in ctrls.split(","):
            cpu_path = rel
    relpath = cpu_path or v2_path or "/"
    return cid, relpath


def read_cgroup_cpu_sec(cgroup_relpath: str, cid: str = "") -> float | None:
    """Read cumulative whole-cgroup CPU time in seconds (NO process exclusions).

    Supports both cgroup v2 (`cpu.stat` `usage_usec`) and cgroup v1 (`cpu,cpuacct/.../cpuacct.usage` ns).
    """
    candidates_v2 = []
    candidates_v1 = []
    rel = (cgroup_relpath or "").lstrip("/")
    if rel:
        candidates_v2.append(Path("/sys/fs/cgroup") / rel / "cpu.stat")
        candidates_v1.append(Path("/sys/fs/cgroup/cpu,cpuacct") / rel / "cpuacct.usage")
        candidates_v1.append(Path("/sys/fs/cgroup/cpuacct") / rel / "cpuacct.usage")
    if cid:
        candidates_v2.append(Path("/sys/fs/cgroup/system.slice") / f"docker-{cid}.scope" / "cpu.stat")
        candidates_v2.append(Path("/sys/fs/cgroup/docker") / cid / "cpu.stat")
        candidates_v1.append(Path("/sys/fs/cgroup/cpu,cpuacct/docker") / cid / "cpuacct.usage")
        candidates_v1.append(Path("/sys/fs/cgroup/cpuacct/docker") / cid / "cpuacct.usage")
    for p in candidates_v2:
        try:
            if p.is_file():
                for ln in p.read_text().splitlines():
                    if ln.startswith("usage_usec "):
                        return float(ln.split()[1]) / 1e6
        except Exception:
            pass
    for p in candidates_v1:
        try:
            if p.is_file():
                return float(p.read_text().strip()) / 1e9
        except Exception:
            pass
    return None


def get_peer_cred(conn: socket.socket) -> tuple[int, int, int]:
    """Return (pid, uid, gid) via SO_PEERCRED on Unix domain socket."""
    try:
        raw = conn.getsockopt(socket.SOL_SOCKET, SO_PEERCRED, struct.calcsize("3i"))
        pid, uid, gid = struct.unpack("3i", raw)
        return int(pid), int(uid), int(gid)
    except Exception:
        return -1, -1, -1


def query_nvidia_gpus_default() -> dict[int, dict]:
    cmd = [
        "nvidia-smi",
        "--query-gpu=index,uuid,name,utilization.gpu,utilization.memory,memory.used,memory.total,"
        "temperature.gpu,power.draw,clocks.current.sm",
        "--format=csv,noheader,nounits",
    ]
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=15)
    except Exception:
        return {}
    out = {}
    if r.returncode != 0:
        return out
    for line in r.stdout.strip().splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 10:
            continue
        try:
            idx = int(parts[0])
            def _f(v):
                return float(v) if v not in ("N/A", "[N/A]", "") else 0.0
            out[idx] = {
                "index": idx,
                "uuid": parts[1],
                "name": parts[2],
                "util_gpu": _f(parts[3]),
                "util_mem": _f(parts[4]),
                "mem_used_mib": float(parts[5]),
                "mem_total_mib": _f(parts[6]),
                "temp_c": _f(parts[7]),
                "power_w": _f(parts[8]),
                "clock_sm_mhz": _f(parts[9]),
            }
        except ValueError:
            continue
    return out


def query_compute_apps_default(uuid_to_local: dict[str, int]) -> list[dict] | None:
    cmd = [
        "nvidia-smi",
        "--query-compute-apps=gpu_uuid,pid,process_name,used_gpu_memory",
        "--format=csv,noheader,nounits",
    ]
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=15)
    except Exception:
        return None
    out = []
    if r.returncode != 0:
        return None
    for line in r.stdout.strip().splitlines():
        line = line.strip()
        if not line:
            continue
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 4:
            return None
        guuid = parts[0]
        if guuid not in uuid_to_local:
            continue
        try:
            pid = int(parts[1])
            mem = float(parts[3]) if parts[3] not in ("N/A", "[N/A]", "") else 0.0
            out.append({
                "gpu_idx": uuid_to_local[guuid],
                "gpu_uuid": guuid,
                "pid": pid,
                "process_name": parts[2],
                "used_mem_mib": mem,
            })
        except ValueError:
            return None
    return out


def reset_gpu_clocks_default(host_gpus: list[int]) -> bool:
    """Reset GPU clocks after profiling leases (`ncu --clock-control reset`, fallback `nvidia-smi`), scoped to host_gpus."""
    gstr = ",".join(str(g) for g in host_gpus)
    try:
        r = subprocess.run(
            ["ncu", "--clock-control", "reset"],
            env=dict(os.environ, CUDA_VISIBLE_DEVICES=gstr),
            capture_output=True,
            text=True,
            timeout=10,
        )
        if r.returncode == 0:
            return True
    except Exception:
        pass
    try:
        r = subprocess.run(["nvidia-smi", "-i", gstr, "-rgc"], capture_output=True, text=True, timeout=10)
        return r.returncode == 0
    except Exception:
        return False


def container_id_of_name(name: str) -> str:
    if not name:
        return ""
    try:
        r = subprocess.run(["docker", "inspect", "-f", "{{.Id}}", name],
                           capture_output=True, text=True, timeout=5)
        if r.returncode == 0:
            return r.stdout.strip()
    except Exception:
        pass
    return ""


class SessionClient:
    """Represents one persistent FD_CLOEXEC UDS connection attached to a ticket or active lease."""

    def __init__(self, conn: socket.socket, owner: str, peer_pid: int, cid: str, cgroup_path: str):
        self.conn = conn
        self.fd = conn.fileno()
        self.owner = owner
        self.peer_pid = peer_pid
        self.cid = cid
        self.cgroup_path = cgroup_path
        self.ticket_id: str | None = None
        self.lease_id: str | None = None
        self.connected_at = now_mono()
        self.closed = False

    def send_json(self, obj: dict) -> bool:
        if self.closed:
            return False
        try:
            payload = (json.dumps(obj, separators=(",", ":")) + "\n").encode("utf-8")
            self.conn.sendall(payload)
            return True
        except OSError:
            return False


class LeaseBrokerV2:
    """Host-Authoritative Lease Broker v2 with 1s Monotonic Wait Ledger."""

    def __init__(
        self,
        host_gpus: list[int],
        state_dir: Path,
        *,
        sample_interval_s: float = 1.0,
        settle_scale: float = 1.0,
        idle_mem_mib: float = 256.0,
        drain_timeout_s: float = 12.0,
        drain_sample_gap_s: float = 0.25,
        backfill_stop_s: float = 60.0,
        prio_escalate_s: float = 180.0,
        sticky_retain_s: float = 120.0,
        idle_hog_alert_s: float = 300.0,
        auto_unquarantine_clean_s: float = 5.0,
        idle_hog_reroute_s: float = 600.0,
        gpu_wait_pause_max_sec: float = 14400.0,
        cpu_idle_threshold: float = 0.25,
        ticket_stale_s: float = 45.0,
        timing_window_ttl_s: float = 300.0,
        numa_groups: dict[int, list[int]] | None = None,
        gateway_state_file: str | None = None,
        gateway_url: str | None = None,
        gateway_stale_s: float = 30.0,
        gpu_query_fn=None,
        apps_query_fn=None,
        clock_reset_fn=None,
        cpu_reader_fn=None,
        dry_run: bool = False,
    ):
        self.host_gpus = [int(g) for g in host_gpus]
        if not self.host_gpus or min(self.host_gpus) < 0 or len(set(self.host_gpus)) != len(self.host_gpus):
            raise ValueError("expected distinct non-negative GPU indices")
        self.n_gpus = len(self.host_gpus)
        self.local_ids = list(range(self.n_gpus))
        self.host_to_local = {hg: li for li, hg in enumerate(self.host_gpus)}
        if numa_groups:
            self.numa_groups = {int(k): sorted(int(g) for g in v) for k, v in numa_groups.items()}
        elif self.n_gpus == 8:
            self.numa_groups = {0: [0, 1, 2, 3], 1: [4, 5, 6, 7]}
        else:
            self.numa_groups = {0: list(self.local_ids)}
        self.gpu_to_numa = {}
        for nid, gs in self.numa_groups.items():
            for g in gs:
                self.gpu_to_numa[g] = nid

        self.state_dir = Path(state_dir)
        self.state_dir.mkdir(parents=True, exist_ok=True)
        self.db_path = self.state_dir / "broker_v2.db"
        self.events_path = self.state_dir / "events.jsonl"
        self.leases_path = self.state_dir / "leases.jsonl"

        self.sample_interval_s = float(sample_interval_s)
        self.settle_scale = float(settle_scale)
        self.idle_mem_mib = float(idle_mem_mib)
        self.drain_timeout_s = float(drain_timeout_s)
        self.drain_sample_gap_s = float(drain_sample_gap_s)
        self.backfill_stop_s = float(backfill_stop_s)
        self.prio_escalate_s = float(prio_escalate_s)
        self.sticky_retain_s = float(sticky_retain_s)
        self.idle_hog_alert_s = float(idle_hog_alert_s)
        self.idle_hog_reroute_s = float(idle_hog_reroute_s)
        self.gpu_wait_pause_max_sec = float(gpu_wait_pause_max_sec)
        self.cpu_idle_threshold = float(cpu_idle_threshold)
        self.ticket_stale_s = float(ticket_stale_s)
        self.timing_window_ttl_s = float(timing_window_ttl_s)
        self.gateway_state_file = gateway_state_file
        self.gateway_url = gateway_url
        self.gateway_stale_s = float(gateway_stale_s)
        self.dry_run = bool(dry_run)

        self._gpu_query_fn = gpu_query_fn or (self._dry_run_gpus if dry_run else query_nvidia_gpus_default)
        self._apps_query_fn = apps_query_fn or (lambda u2l: [] if dry_run else query_compute_apps_default(u2l))
        self._clock_reset_fn = clock_reset_fn or (lambda hgs: True if dry_run else reset_gpu_clocks_default(hgs))
        self._cpu_reader_fn = cpu_reader_fn or read_cgroup_cpu_sec

        self.lock = threading.RLock()
        self.cond = threading.Condition(self.lock)
        self.stop_ev = threading.Event()

        hw = self._gpu_query_fn()
        if any(hg not in hw for hg in self.host_gpus):
            raise RuntimeError("Missing GPU telemetry at startup, check nvidia-smi and --gpus")
        self.uuid_to_local = {hw[hg]["uuid"]: li for li, hg in enumerate(self.host_gpus) if hg in hw}
        self.gpu_info = {li: hw[hg] for li, hg in enumerate(self.host_gpus)}
        self.last_hw = hw

        # Container-cgroup owner identity & mapping
        self.owner_cid: dict[str, str] = {}        # owner -> container_id
        self.cid_to_owner: dict[str, str] = {}     # container_id -> owner
        self.cgp_to_owner: dict[str, str] = {}     # cgroup_path -> owner
        self.owner_cgroup: dict[str, str] = {}     # owner -> cgroup relpath
        self.owner_last_cpu: dict[str, tuple[float, float]] = {}  # owner -> (mono_ts, cpu_sec)
        self.owner_last_cpu_rate: dict[str, float] = {}

        # Active leases & queued tickets (1 active lease / 1 queued ticket per container owner!)
        self.active_leases: dict[str, dict] = {}       # lease_id -> lease dict
        self.owner_active_lease: dict[str, str] = {}   # owner -> lease_id
        self.owner_queued_ticket: dict[str, str] = {}  # owner -> ticket_id
        self.gpu_owner: dict[int, str | None] = {li: None for li in self.local_ids}
        self.quarantined: dict[int, dict] = {}
        self.quarantine_clean_since: dict[int, float] = {}
        self.auto_unquarantine_clean_s = float(auto_unquarantine_clean_s)
        self.tickets: dict[str, dict] = {}
        self.queue: list[str] = []

        # Persistent session FDs: fd -> SessionClient
        self.sessions_by_fd: dict[int, SessionClient] = {}
        self.lease_sessions: dict[str, set[int]] = collections.defaultdict(set)
        self.ticket_sessions: dict[str, set[int]] = collections.defaultdict(set)
        self._epoll = select.epoll() if hasattr(select, "epoll") else None

        # 1s Monotonic Host Wait Ledger state (strictly monotonic forward integration!)
        self.owner_credited_s: dict[str, float] = {}
        self.owner_total_queued_s: dict[str, float] = {}
        self.owner_uncredited_s: dict[str, float] = {}
        self.owner_intervals: dict[str, list[list[float]]] = collections.defaultdict(list)
        self.owner_lease_epoch: dict[str, int] = collections.defaultdict(int)
        self.owner_infra_void: dict[str, bool] = {}
        self.owner_cap_boost: dict[str, bool] = {}
        self.owner_last_ledger_state: dict[str, dict] = {}
        self._last_ledger_mono: float | None = None

        # Host model-gateway active LLM spans: owner -> int count (plus optional file/url)
        self.gateway_manual_spans: dict[str, int] = collections.defaultdict(int)
        self.gateway_coverage_ok: bool = True

        # SLA & fairness state
        self.sticky_queue_pos: dict[str, dict] = {}    # owner -> {submitted_at, retain_until}
        self.recent_wait_s: collections.deque = collections.deque(maxlen=200)
        self.lease_idle_since: dict[str, float | None] = {}   # lease_id -> mono_ts
        self.admission_paused_halves: dict[int, dict] = {}    # numa_id -> alert info
        self.idle_hog_alerts: collections.deque = collections.deque(maxlen=200)
        self.timing_windows: dict[str, dict] = {}
        self.lifecycle_gate_deferrals = 0
        self.quiet_since: dict[int, float] = {li: now_wall() for li in self.local_ids}
        self.started_at = now_wall()
        self.started_mono = now_mono()

        self._init_db()
        self._load_state_from_db()
        self._emit("broker_v2_start", host_gpus=self.host_gpus, numa_groups=self.numa_groups,
                   gpu_wait_pause_max_sec=self.gpu_wait_pause_max_sec, dry_run=self.dry_run)

    def _dry_run_gpus(self) -> dict[int, dict]:
        return {
            hg: {
                "index": hg,
                "uuid": f"GPU-DRYRUN-0000-0000-0000-{hg:012d}",
                "name": "NVIDIA H200",
                "util_gpu": 0.0,
                "util_mem": 0.0,
                "mem_used_mib": 0.0,
                "mem_total_mib": 143771.0,
                "temp_c": 30.0,
                "power_w": 55.0,
                "clock_sm_mhz": 210.0,
            }
            for hg in self.host_gpus
        }

    # ------------------------------------------------------------------ SQLite WAL persistence

    def _init_db(self):
        self.db = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.execute("PRAGMA synchronous=NORMAL")
        self.db.execute("""
            CREATE TABLE IF NOT EXISTS leases (
                lease_id TEXT PRIMARY KEY,
                owner TEXT,
                task TEXT,
                kind TEXT,
                lease_epoch INTEGER,
                gpus_json TEXT,
                host_gpus_json TEXT,
                quiet_scope TEXT,
                status TEXT,
                submitted_at REAL,
                granted_at REAL,
                released_at REAL,
                expires_at REAL,
                hard_deadline REAL,
                wait_s REAL,
                held_s REAL,
                clean_gpu INTEGER,
                container_id TEXT,
                reason TEXT,
                exit_code INTEGER
            )
        """)
        self.db.execute("""
            CREATE TABLE IF NOT EXISTS owner_ledger (
                owner TEXT PRIMARY KEY,
                credited_wait_s REAL DEFAULT 0.0,
                total_queued_s REAL DEFAULT 0.0,
                uncredited_wait_s REAL DEFAULT 0.0,
                lease_epoch INTEGER DEFAULT 0,
                infra_void INTEGER DEFAULT 0,
                cap_boost INTEGER DEFAULT 0,
                container_id TEXT DEFAULT '',
                cgroup_path TEXT DEFAULT '',
                updated_at REAL DEFAULT 0.0
            )
        """)
        self.db.execute("""
            CREATE TABLE IF NOT EXISTS wait_intervals (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                owner TEXT NOT NULL,
                start_ts REAL NOT NULL,
                end_ts REAL NOT NULL
            )
        """)
        self.db.execute("CREATE INDEX IF NOT EXISTS idx_wi_owner ON wait_intervals(owner, start_ts)")
        self.db.commit()

    def _load_state_from_db(self):
        for row in self.db.execute(
            "SELECT owner, credited_wait_s, total_queued_s, uncredited_wait_s, lease_epoch, "
            "infra_void, cap_boost, container_id, cgroup_path FROM owner_ledger"
        ).fetchall():
            ow, cr, tq, un, ep, iv, cb, cid, cgp = row
            self.owner_credited_s[ow] = float(cr or 0.0)
            self.owner_total_queued_s[ow] = float(tq or 0.0)
            self.owner_uncredited_s[ow] = float(un or 0.0)
            self.owner_lease_epoch[ow] = int(ep or 0)
            self.owner_infra_void[ow] = bool(iv)
            self.owner_cap_boost[ow] = bool(cb)
            if cid:
                self.owner_cid[ow] = cid
                self.cid_to_owner[cid] = ow
            if cgp:
                self.owner_cgroup[ow] = cgp
        for ow, st, en in self.db.execute(
            "SELECT owner, start_ts, end_ts FROM wait_intervals ORDER BY owner, start_ts"
        ).fetchall():
            self.owner_intervals[ow].append([float(st), float(en)])

        tnow = now_wall()
        adopted = 0
        for row in self.db.execute(
            "SELECT lease_id, owner, task, kind, lease_epoch, gpus_json, quiet_scope, submitted_at, "
            "granted_at, expires_at, hard_deadline, wait_s, container_id FROM leases WHERE status='ACTIVE'"
        ).fetchall():
            lid, owner, task, kind, ep, gjson, qscope, sub, gr, exp, hd, ws, cid = row
            gpus = json.loads(gjson)
            if tnow > hd:
                self.db.execute(
                    "UPDATE leases SET status='REAPED', reason='expired_across_restart', released_at=? "
                    "WHERE lease_id=?", (tnow, lid)
                )
                continue
            ls = {
                "lease_id": lid, "ticket_id": "adopted", "owner": owner, "task": task, "kind": kind,
                "lease_epoch": int(ep or 0), "gpus": gpus,
                "host_gpus": [self.host_gpus[g] for g in gpus],
                "quiet_scope": qscope, "ttl_s": KIND_CONFIG.get(kind, {}).get("ttl", 300),
                "max_s": KIND_CONFIG.get(kind, {}).get("max_s", 3600),
                "submitted_at": sub, "granted_at": gr, "expires_at": max(exp, tnow + 60.0),
                "hard_deadline": hd, "wait_s": ws, "container_id": cid or "",
                "status": "ACTIVE", "session_bound": False, "revoke_requested": False,
            }
            self.active_leases[lid] = ls
            self.owner_active_lease[owner] = lid
            for g in gpus:
                if g in self.gpu_owner:
                    self.gpu_owner[g] = lid
            adopted += 1
        self.db.commit()
        if adopted:
            self._emit("broker_adopted_leases", count=adopted)

    def _persist_lease_locked(self, ls: dict):
        if self.stop_ev.is_set():
            return
        self.db.execute(
            """INSERT OR REPLACE INTO leases
               (lease_id, owner, task, kind, lease_epoch, gpus_json, host_gpus_json, quiet_scope, status,
                submitted_at, granted_at, released_at, expires_at, hard_deadline, wait_s, held_s,
                clean_gpu, container_id, reason, exit_code)
               VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
            (
                ls["lease_id"], ls["owner"], ls["task"], ls["kind"], int(ls.get("lease_epoch", 0)),
                json.dumps(ls["gpus"]), json.dumps(ls["host_gpus"]), ls["quiet_scope"], ls["status"],
                ls["submitted_at"], ls["granted_at"], ls.get("released_at"), ls["expires_at"],
                ls["hard_deadline"], ls["wait_s"], ls.get("held_s"),
                1 if ls.get("clean_gpu", True) else 0,
                ls.get("container_id", ""), ls.get("reason", ""), ls.get("exit_code"),
            ),
        )
        self.db.commit()

    def _persist_owner_ledger_locked(self, owner: str):
        if self.stop_ev.is_set():
            return
        self.db.execute(
            """INSERT OR REPLACE INTO owner_ledger
               (owner, credited_wait_s, total_queued_s, uncredited_wait_s, lease_epoch,
                infra_void, cap_boost, container_id, cgroup_path, updated_at)
               VALUES (?,?,?,?,?,?,?,?,?,?)""",
            (
                owner,
                round(self.owner_credited_s.get(owner, 0.0), 4),
                round(self.owner_total_queued_s.get(owner, 0.0), 4),
                round(self.owner_uncredited_s.get(owner, 0.0), 4),
                int(self.owner_lease_epoch.get(owner, 0)),
                1 if self.owner_infra_void.get(owner) else 0,
                1 if self.owner_cap_boost.get(owner) else 0,
                self.owner_cid.get(owner, ""),
                self.owner_cgroup.get(owner, ""),
                now_wall(),
            ),
        )
        self.db.commit()

    def _append_credited_interval_locked(self, owner: str, start_ts: float, end_ts: float):
        """Strictly monotonic forward interval integration in memory + SQLite WAL."""
        if end_ts <= start_ts:
            return
        ivs = self.owner_intervals[owner]
        if ivs and start_ts <= ivs[-1][1] + 0.35:
            # Merge contiguous 1s ticks into one clean interval
            ivs[-1][1] = max(ivs[-1][1], end_ts)
            row = self.db.execute(
                "SELECT id FROM wait_intervals WHERE owner=? ORDER BY id DESC LIMIT 1", (owner,)
            ).fetchone()
            if row:
                self.db.execute("UPDATE wait_intervals SET end_ts=? WHERE id=?", (ivs[-1][1], row[0]))
            else:
                self.db.execute(
                    "INSERT INTO wait_intervals(owner, start_ts, end_ts) VALUES(?,?,?)",
                    (owner, ivs[-1][0], ivs[-1][1]),
                )
        else:
            ivs.append([start_ts, end_ts])
            self.db.execute(
                "INSERT INTO wait_intervals(owner, start_ts, end_ts) VALUES(?,?,?)",
                (owner, start_ts, end_ts),
            )
        self.db.commit()

    def _emit(self, event_type: str, **fields):
        rec = {"ts": round(now_wall(), 3), "event": event_type}
        rec.update(fields)
        try:
            with open(self.events_path, "a") as f:
                f.write(json.dumps(rec, sort_keys=True) + "\n")
        except Exception:
            pass

    # ------------------------------------------------------------------ Owner / Cgroup resolution

    def register_owner(self, owner: str, container_name: str = "", container_id: str = "", cgroup_path: str = ""):
        cid = container_id or container_id_of_name(container_name)
        with self.lock:
            if cid:
                self.owner_cid[owner] = cid
                self.cid_to_owner[cid] = owner
            if cgroup_path:
                self.owner_cgroup[owner] = cgroup_path
            elif cid and owner not in self.owner_cgroup:
                self.owner_cgroup[owner] = f"/docker/{cid}"
            self.owner_credited_s.setdefault(owner, 0.0)
            self.owner_total_queued_s.setdefault(owner, 0.0)
            self.owner_uncredited_s.setdefault(owner, 0.0)
            self._persist_owner_ledger_locked(owner)
            self._emit("owner_registered", owner=owner, container_id=cid[:16], cgroup_path=self.owner_cgroup.get(owner, ""))
            return 200, {"owner": owner, "container_id": cid, "cgroup_path": self.owner_cgroup.get(owner, "")}

    def resolve_peer_owner(self, peer_pid: int, req_owner: str = "") -> tuple[str, str, str]:
        """Resolve canonical container-cgroup owner from SO_PEERCRED PID.

        Inside Docker containers, all processes share the same 64-hex container cgroup ID and
        automatically coalesce onto ONE owner even under `env -i`!
        Outside Docker (host testing), uses registered/requested owner or cgroup path.
        """
        cid, cgp = proc_cgroup_info(peer_pid) if peer_pid > 0 else ("", "")
        with self.lock:
            if cid:
                owner = self.cid_to_owner.get(cid)
                if not owner:
                    owner = req_owner.strip() if req_owner and req_owner.strip() else f"cid:{cid[:12]}"
                    self.cid_to_owner[cid] = owner
                    self.owner_cid[owner] = cid
                if cgp and owner not in self.owner_cgroup:
                    self.owner_cgroup[owner] = cgp
                return owner, cid, self.owner_cgroup.get(owner, cgp)
            # Non-Docker peer (host tests / local SDK): honor explicit req_owner; coalesce empty req_owner by non-root cgroup
            if req_owner and req_owner.strip():
                owner = req_owner.strip()
                if cgp and cgp not in ("/", ""):
                    self.cgp_to_owner[cgp] = owner
            elif cgp and cgp not in ("/", ""):
                owner = self.cgp_to_owner.get(cgp) or f"cg:{cgp}"
            else:
                owner = f"cg:pid:{peer_pid}"
            if cgp and owner not in self.owner_cgroup:
                self.owner_cgroup[owner] = cgp
            return owner, "", self.owner_cgroup.get(owner, cgp)

    # ------------------------------------------------------------------ Host model-gateway L(u, t)

    def set_gateway_span(self, owner: str, delta: int = 0, active: int | None = None):
        with self.lock:
            if active is not None:
                self.gateway_manual_spans[owner] = max(0, int(active))
            else:
                self.gateway_manual_spans[owner] = max(0, self.gateway_manual_spans.get(owner, 0) + int(delta))
            return 200, {"owner": owner, "active_llm_spans": self.gateway_manual_spans[owner]}

    def _query_gateway_active_map(self) -> tuple[dict[str, int], bool]:
        """Return ({owner: active_in_flight_llm_count}, coverage_ok)."""
        active = {ow: cnt for ow, cnt in self.gateway_manual_spans.items() if cnt > 0}
        coverage_ok = True

        if self.gateway_state_file:
            p = Path(self.gateway_state_file)
            try:
                data = json.loads(p.read_text())
                updated_at = float(data.get("updated_at", now_wall()))
                if now_wall() - updated_at > self.gateway_stale_s:
                    coverage_ok = False
                else:
                    if isinstance(data.get("active_counts"), dict):
                        for ow, c in data["active_counts"].items():
                            active[ow] = active.get(ow, 0) + int(c)
                    for ow in data.get("active_owners") or []:
                        active[ow] = active.get(ow, 0) + 1
            except Exception:
                coverage_ok = False

        if self.gateway_url:
            try:
                with urllib.request.urlopen(self.gateway_url, timeout=1.5) as resp:
                    data = json.loads(resp.read().decode("utf-8", errors="replace"))
                    if isinstance(data.get("active_counts"), dict):
                        for ow, c in data["active_counts"].items():
                            active[ow] = active.get(ow, 0) + int(c)
                    for ow in data.get("active_owners") or []:
                        active[ow] = active.get(ow, 0) + 1
            except Exception:
                coverage_ok = False

        return active, coverage_ok

    # ------------------------------------------------------------------ Canonical 1s Monotonic Wait Ledger

    def ledger_tick(
        self,
        dt: float | None = None,
        now_m: float | None = None,
        now_w: float | None = None,
        override_cpu_rates: dict[str, float] | None = None,
        override_llm_active: dict[str, int] | None = None,
    ) -> dict[str, dict]:
        """Run one strictly monotonic forward tick of the Host Wait Ledger.

        Formula (4/4 consensus):
          IdleWait(u, t) = 1 iff Q(u,t) >= 1 and A(u,t) == 0 and L(u,t) == 0 and cpu_1s(u,t) <= 0.25
        """
        t_m = now_mono() if now_m is None else float(now_m)
        t_w = now_wall() if now_w is None else float(now_w)

        with self.lock:
            if dt is None:
                if self._last_ledger_mono is None:
                    step_dt = self.sample_interval_s
                else:
                    step_dt = max(0.0, min(5.0, t_m - self._last_ledger_mono))
            else:
                step_dt = max(0.0, float(dt))
            self._last_ledger_mono = t_m
            if step_dt <= 0.0:
                return {}

            if override_llm_active is not None:
                gw_active, gw_ok = dict(override_llm_active), True
            else:
                gw_active, gw_ok = self._query_gateway_active_map()
            self.gateway_coverage_ok = gw_ok

            # Owners to evaluate: any owner with a queued ticket, active lease, or known ledger row
            owners = set(self.owner_queued_ticket.keys()) | set(self.owner_active_lease.keys()) | set(self.owner_credited_s.keys())
            snapshot = {}

            for ow in owners:
                tid = self.owner_queued_ticket.get(ow)
                tk = self.tickets.get(tid) if tid else None
                # Q(u,t) >= 1 iff container has an actively connected queued ticket (disconnected sticky pos => Q=0!)
                q_val = 0
                if tk and tk["status"] == "QUEUED":
                    if tk.get("session_bound"):
                        q_val = 1 if len(self.ticket_sessions.get(tid, ())) > 0 else 0
                    else:
                        q_val = 1

                lid = self.owner_active_lease.get(ow)
                a_val = 1 if (lid and lid in self.active_leases) else 0

                # Fail-closed when gateway is configured but unhealthy: do not credit unverified seconds!
                l_val = int(gw_active.get(ow, 0)) if gw_ok else 1

                cpu_ok = True
                if override_cpu_rates is not None and ow in override_cpu_rates:
                    cpu_rate = float(override_cpu_rates[ow])
                else:
                    cpu_sec = self._cpu_reader_fn(self.owner_cgroup.get(ow, ""), self.owner_cid.get(ow, ""))
                    prev = self.owner_last_cpu.get(ow)
                    if cpu_sec is not None:
                        if prev is not None and t_m > prev[0]:
                            cpu_rate = max(0.0, (cpu_sec - prev[1]) / (t_m - prev[0]))
                        else:
                            cpu_rate = 0.0
                        self.owner_last_cpu[ow] = (t_m, cpu_sec)
                    else:
                        cpu_rate = 0.0
                        if not self.dry_run:
                            cpu_ok = False
                self.owner_last_cpu_rate[ow] = round(cpu_rate, 4)

                idle_wait = 1 if (q_val >= 1 and a_val == 0 and l_val == 0 and cpu_ok and cpu_rate <= self.cpu_idle_threshold) else 0

                earliest_sub = min(
                    (
                        self.tickets[q_tid]["submitted_at"]
                        for q_tid in self.queue
                        if q_tid in self.tickets
                        and self.tickets[q_tid]["owner"] == ow
                        and self.tickets[q_tid]["status"] == "QUEUED"
                    ),
                    default=t_w - step_dt,
                )
                iv_start = max(t_w - step_dt, min(t_w, earliest_sub))
                eff_dt = max(0.0, t_w - iv_start)
                if q_val >= 1 and eff_dt > 0:
                    self.owner_total_queued_s[ow] = self.owner_total_queued_s.get(ow, 0.0) + eff_dt
                if idle_wait == 1 and eff_dt > 0:
                    self.owner_credited_s[ow] = self.owner_credited_s.get(ow, 0.0) + eff_dt
                    self._append_credited_interval_locked(ow, iv_start, t_w)

                # Always enforce non-negative uncredited_wait_s = |W| - |C|
                tot_q = self.owner_total_queued_s.get(ow, 0.0)
                cred = self.owner_credited_s.get(ow, 0.0)
                self.owner_uncredited_s[ow] = max(0.0, tot_q - cred)

                # Cap fairness: 80% head-of-queue boost; 100% infra_void flag
                if self.gpu_wait_pause_max_sec > 0:
                    if not self.owner_cap_boost.get(ow) and cred >= 0.80 * self.gpu_wait_pause_max_sec:
                        self.owner_cap_boost[ow] = True
                        self._emit("owner_cap_80pct_boost", owner=ow, credited_wait_s=round(cred, 2))
                    if not self.owner_infra_void.get(ow) and cred >= self.gpu_wait_pause_max_sec:
                        self.owner_infra_void[ow] = True
                        self._emit("owner_cap_100pct_infra_void", owner=ow, credited_wait_s=round(cred, 2))

                if q_val >= 1 or idle_wait == 1:
                    self._persist_owner_ledger_locked(ow)

                st = {
                    "Q": q_val, "A": a_val, "L": l_val,
                    "cpu_1s": round(cpu_rate, 4),
                    "idle_wait": idle_wait,
                    "credited_wait_s": round(self.owner_credited_s.get(ow, 0.0), 3),
                    "uncredited_wait_s": round(self.owner_uncredited_s.get(ow, 0.0), 3),
                    "total_queued_s": round(self.owner_total_queued_s.get(ow, 0.0), 3),
                }
                self.owner_last_ledger_state[ow] = st
                snapshot[ow] = st

            return snapshot

    # ------------------------------------------------------------------ Placement & FIFO + 60s Backfill Stop

    def _available_locked(self, g: int) -> bool:
        hw = self.last_hw.get(self.host_gpus[g], {})
        return (self.gpu_owner[g] is None and g not in self.quarantined
                and hw.get("mem_used_mib", self.idle_mem_mib) < self.idle_mem_mib)

    def _free_gpus_locked(self, numa_node: int | None = None) -> list[int]:
        pool = self.numa_groups[numa_node] if (numa_node is not None and numa_node in self.numa_groups) else self.local_ids
        return [g for g in pool if self._available_locked(g)]

    def _choose_gpus_locked(self, n_gpus: int, numa_node: int | None, quiet_scope: str, reserved: set[int]) -> list[int] | None:
        if n_gpus not in (1, 2, 4) and n_gpus != self.n_gpus:
            # Allow generic W <= n_gpus as fallback, prioritizing W in {1, 2, 4}
            pass

        if quiet_scope == "all":
            if any(self.gpu_owner[g] is not None for g in self.local_ids):
                return None
            free = [g for g in self._free_gpus_locked(numa_node) if g not in reserved]
            return free[:n_gpus] if len(free) >= n_gpus else None

        cand_numas = [numa_node] if (numa_node is not None and numa_node in self.numa_groups) else sorted(self.numa_groups)

        if quiet_scope == "numa":
            for nid in cand_numas:
                half = self.numa_groups[nid]
                if len(half) < n_gpus:
                    continue
                if any(not self._available_locked(g) or g in reserved for g in half):
                    continue
                return half[:n_gpus]
            return None

        # Best-fit pair-preserving placement per 4-GPU NUMA half: preserves (0,1) and (2,3)
        for nid in cand_numas:
            half = self.numa_groups[nid]
            free = [g for g in half if self._available_locked(g) and g not in reserved]
            if len(free) < n_gpus:
                continue
            free_set = set(free)
            pairs = [(half[i], half[i + 1]) for i in range(0, len(half) - 1, 2)]

            if n_gpus == 4 and len(half) >= 4:
                if len(free) >= 4:
                    return free[:4]
            elif n_gpus == 2:
                # Prefer intact aligned pair (0,1) or (2,3)
                for a, b in pairs:
                    if a in free_set and b in free_set:
                        return [a, b]
                # Only fall back to unaligned within same NUMA half
                return free[:2]
            elif n_gpus == 1:
                # Prefer an already-split pair so intact pairs remain free for 2-GPU jobs!
                for a, b in pairs:
                    if (a in free_set) ^ (b in free_set):
                        return [a if a in free_set else b]
                return [free[0]]
            else:
                return free[:n_gpus]
        return None

    def _effective_priority_locked(self, tk: dict, tnow: float) -> tuple:
        """Compute scheduling priority key (higher priority first, then FIFO submitted_at).

        Includes:
          - 80% cap head-of-queue boost (+200)
          - 180s queue-wait priority escalation (+50)
          - sticky queue position (uses restored submitted_at)
        """
        wait_s = max(0.0, tnow - tk["submitted_at"])
        eff_prio = float(tk["base_prio"])
        if self.owner_cap_boost.get(tk["owner"]):
            eff_prio += 200.0
        if wait_s >= self.prio_escalate_s:
            eff_prio += 50.0
        return (-eff_prio, tk["submitted_at"])

    def _settle_ok_locked(self, gpus: list[int], settle_s: float, tnow: float) -> bool:
        if settle_s <= 0:
            return True
        return all((tnow - self.quiet_since.get(g, 0.0)) >= settle_s for g in gpus)

    def _timing_window_blocks_locked(self, gpus: list[int], ignore_gate: bool, tnow: float) -> bool:
        if ignore_gate or not self.timing_windows:
            return False
        expired = [wid for wid, w in self.timing_windows.items() if tnow >= w["expires_at"]]
        for wid in expired:
            self.timing_windows.pop(wid, None)
        if not self.timing_windows:
            return False
        target_numas = {self.gpu_to_numa.get(g, 0) for g in gpus}
        for w in self.timing_windows.values():
            if w["numa_node"] not in target_numas:
                return True
        return False

    def _evict_stale_http_tickets_locked(self, tnow: float):
        if self.ticket_stale_s <= 0:
            return
        stale = []
        for tid in list(self.queue):
            tk = self.tickets.get(tid)
            if not tk or tk["status"] != "QUEUED":
                continue
            if tk.get("session_bound"):
                # Persistent UDS session tickets are governed by EPOLLHUP, not HTTP poll staleness
                continue
            if (tnow - tk.get("last_poll_at", tk["submitted_at"])) > self.ticket_stale_s:
                stale.append(tid)
        for tid in stale:
            self._cancel_ticket_locked(tid, reason="stale_poll_timeout", save_sticky=True)

    def _record_p95_wait_locked(self, wait_s: float):
        self.recent_wait_s.append(max(0.0, float(wait_s)))

    def p95_wait_s(self) -> float:
        with self.lock:
            if not self.recent_wait_s:
                return 0.0
            vals = sorted(self.recent_wait_s)
            idx = min(len(vals) - 1, int(math.ceil(0.95 * len(vals))) - 1)
            return round(vals[idx], 3)

    def _schedule_locked(self):
        tnow = now_wall()
        self._evict_stale_http_tickets_locked(tnow)
        if not self.queue:
            return

        # Order queue by effective priority (80% cap boost, 180s escalation, FIFO submitted_at)
        self.queue.sort(key=lambda tid: self._effective_priority_locked(self.tickets[tid], tnow))

        reserved_gpus: set[int] = set()
        reserved_all = False
        remaining: list[str] = []
        granted_any = False

        for pos_idx, tid in enumerate(self.queue):
            tk = self.tickets[tid]
            if tk["status"] != "QUEUED":
                continue

            if reserved_all:
                remaining.append(tid)
                continue

            # If owner already holds an active lease (e.g. race), coalesce immediately
            existing_lid = self.owner_active_lease.get(tk["owner"])
            if existing_lid and existing_lid in self.active_leases:
                ls = self.active_leases[existing_lid]
                tk["status"] = "GRANTED"
                tk["lease_id"] = existing_lid
                tk["gpus_granted"] = list(ls["gpus"])
                tk["wait_s"] = round(max(0.0, tnow - tk["submitted_at"]), 3)
                tk["granted_at"] = tnow
                self.owner_queued_ticket.pop(tk["owner"], None)
                self._notify_ticket_sessions_locked(tid, ls, coalesced=True)
                granted_any = True
                continue

            chosen = self._choose_gpus_locked(tk["gpus"], tk.get("numa_node"), tk["quiet_scope"], reserved_gpus)
            if chosen is not None and not self._settle_ok_locked(chosen, tk["settle_s"], tnow):
                chosen = None
            if chosen is not None and self._timing_window_blocks_locked(chosen, tk.get("ignore_timing_gate", False), tnow):
                self.lifecycle_gate_deferrals += 1
                chosen = None

            if chosen is not None:
                lease_id = "ls_" + uuid.uuid4().hex[:12]
                wait_s = round(max(0.0, tnow - tk["submitted_at"]), 3)
                self._record_p95_wait_locked(wait_s)
                self.owner_lease_epoch[tk["owner"]] = self.owner_lease_epoch.get(tk["owner"], 0) + 1
                ep = self.owner_lease_epoch[tk["owner"]]
                ls = {
                    "lease_id": lease_id,
                    "ticket_id": tid,
                    "owner": tk["owner"],
                    "task": tk["task"],
                    "kind": tk["kind"],
                    "lease_epoch": ep,
                    "gpus": list(chosen),
                    "host_gpus": [self.host_gpus[g] for g in chosen],
                    "quiet_scope": tk["quiet_scope"],
                    "ttl_s": tk["ttl_s"],
                    "max_s": tk["max_s"],
                    "submitted_at": tk["submitted_at"],
                    "granted_at": tnow,
                    "expires_at": tnow + tk["ttl_s"],
                    "hard_deadline": tnow + tk["max_s"],
                    "wait_s": wait_s,
                    "container_id": tk.get("container_id", self.owner_cid.get(tk["owner"], "")),
                    "status": "ACTIVE",
                    "session_bound": bool(tk.get("session_bound", False)),
                    "revoke_requested": False,
                }
                self.active_leases[lease_id] = ls
                self.owner_active_lease[tk["owner"]] = lease_id
                self.owner_queued_ticket.pop(tk["owner"], None)
                self.sticky_queue_pos.pop(tk["owner"], None)
                for g in chosen:
                    self.gpu_owner[g] = lease_id
                tk["status"] = "GRANTED"
                tk["lease_id"] = lease_id
                tk["gpus_granted"] = list(chosen)
                tk["wait_s"] = wait_s
                tk["granted_at"] = tnow
                self._persist_lease_locked(ls)
                self._persist_owner_ledger_locked(tk["owner"])
                self._notify_ticket_sessions_locked(tid, ls, coalesced=False)
                granted_any = True
                self._emit(
                    "lease_granted",
                    lease_id=lease_id, owner=tk["owner"], task=tk["task"], kind=tk["kind"],
                    lease_epoch=ep, gpus=chosen, host_gpus=ls["host_gpus"], wait_s=wait_s,
                    credited_wait_s=round(self.owner_credited_s.get(tk["owner"], 0.0), 3),
                )
            else:
                remaining.append(tid)
                wait_s = max(0.0, tnow - tk["submitted_at"])
                # FIFO with 60s head-ticket backfill stop!
                if pos_idx == 0 and wait_s >= self.backfill_stop_s:
                    if tk.get("numa_node") is not None and tk["numa_node"] in self.numa_groups:
                        for g in self.numa_groups[tk["numa_node"]]:
                            reserved_gpus.add(g)
                    else:
                        reserved_all = True
                    continue

                if tk["quiet_scope"] == "all":
                    reserved_all = True
                elif tk["quiet_scope"] == "numa":
                    req_n = tk.get("numa_node")
                    cands = [req_n] if (req_n is not None and req_n in self.numa_groups) else sorted(self.numa_groups)
                    best_n = min(
                        (n for n in cands if len(self.numa_groups[n]) >= tk["gpus"]),
                        key=lambda n: (sum(1 for g in self.numa_groups[n] if self.gpu_owner[g] is not None or g in reserved_gpus), n),
                        default=None,
                    )
                    if best_n is not None:
                        for g in self.numa_groups[best_n]:
                            reserved_gpus.add(g)
                elif tk["gpus"] >= 2 or tk["base_prio"] >= 80:
                    free = [g for g in self._free_gpus_locked(tk.get("numa_node")) if g not in reserved_gpus]
                    for g in free[: tk["gpus"]]:
                        reserved_gpus.add(g)

        self.queue = remaining
        if granted_any:
            self.cond.notify_all()

    def _notify_ticket_sessions_locked(self, tid: str, ls: dict, coalesced: bool):
        fds = list(self.ticket_sessions.pop(tid, set()))
        lid = ls["lease_id"]
        resp = {
            "status": "GRANTED",
            "lease_id": lid,
            "lease_epoch": ls["lease_epoch"],
            "owner": ls["owner"],
            "gpus": ls["gpus"],
            "host_gpus": ls["host_gpus"],
            "cuda_visible_devices": ",".join(str(g) for g in ls["gpus"]),
            "coalesced": coalesced,
            "credited_wait_s": round(self.owner_credited_s.get(ls["owner"], 0.0), 3),
            "owner_wait_total_s": round(self.owner_total_queued_s.get(ls["owner"], 0.0), 3),
        }
        alive = 0
        for fd in fds:
            sc = self.sessions_by_fd.get(fd)
            if not sc or sc.closed:
                continue
            sc.ticket_id = None
            sc.lease_id = lid
            if sc.send_json(resp):
                self.lease_sessions[lid].add(fd)
                alive += 1
            else:
                self._close_session_locked(fd, trigger_release=False)
        if ls.get("session_bound") and alive == 0 and len(self.lease_sessions.get(lid, set())) == 0:
            # All waiting clients died just as grant happened -> release asynchronously
            self._release_async_locked(ls, "all_waiters_gone_at_grant", 137)

    # ------------------------------------------------------------------ Acquire / Coalesce / Cancel

    def _enqueue_or_coalesce_locked(
        self,
        *,
        owner: str,
        gpus: int,
        kind: str = "auto",
        task: str = "default",
        quiet_scope: str | None = None,
        numa_node: int | None = None,
        settle_s: float | None = None,
        priority: float | None = None,
        ttl_s: float | None = None,
        max_s: float | None = None,
        cid: str = "",
        session_client: SessionClient | None = None,
        wait_if_busy: bool = True,
    ) -> tuple[int, dict]:
        if kind not in KIND_CONFIG:
            return 400, {"error": f"invalid kind: {kind}"}
        cfg = KIND_CONFIG[kind]
        if gpus < 1 or gpus > self.n_gpus:
            return 400, {"error": f"requested gpus={gpus} out of [1,{self.n_gpus}]"}

        qscope = str(quiet_scope or cfg["default_scope"])
        if qscope not in ("gpu", "numa", "all"):
            return 400, {"error": f"invalid quiet_scope: {qscope}"}
        if numa_node is not None and numa_node not in self.numa_groups:
            return 400, {"error": f"invalid numa_node: {numa_node}"}

        tnow = now_wall()
        if cid:
            self.owner_cid[owner] = cid
            self.cid_to_owner[cid] = owner

        # 1. Container-cgroup coalescing: if owner already holds an ACTIVE lease with >= requested gpus, attach immediately!
        existing_lid = self.owner_active_lease.get(owner)
        if existing_lid and existing_lid in self.active_leases and len(self.active_leases[existing_lid]["gpus"]) >= gpus:
            ls = self.active_leases[existing_lid]
            if session_client is not None:
                session_client.lease_id = existing_lid
                self.lease_sessions[existing_lid].add(session_client.fd)
            return 200, {
                "status": "GRANTED",
                "lease_id": existing_lid,
                "lease_epoch": ls["lease_epoch"],
                "owner": owner,
                "gpus": ls["gpus"],
                "host_gpus": ls["host_gpus"],
                "cuda_visible_devices": ",".join(str(g) for g in ls["gpus"]),
                "coalesced": True,
                "credited_wait_s": round(self.owner_credited_s.get(owner, 0.0), 3),
                "owner_wait_total_s": round(self.owner_total_queued_s.get(owner, 0.0), 3),
            }

        # 2. Container-cgroup coalescing: if owner already has a QUEUED ticket, attach as co-waiter!
        existing_tid = self.owner_queued_ticket.get(owner)
        if existing_tid and existing_tid in self.tickets and self.tickets[existing_tid]["status"] == "QUEUED":
            tk = self.tickets[existing_tid]
            if gpus > tk["gpus"]:
                tk["gpus"] = gpus
            if session_client is not None:
                session_client.ticket_id = existing_tid
                self.ticket_sessions[existing_tid].add(session_client.fd)
                tk["session_bound"] = True
            return 200, self._ticket_view_locked(tk)

        # Non-blocking probe (LOCK_EX | LOCK_NB): fail immediately if GPUs aren't free right now
        if not wait_if_busy:
            chosen = self._choose_gpus_locked(gpus, numa_node, qscope, set())
            if chosen is None:
                return 200, {"status": "BUSY", "owner": owner}

        # 3. Restore 120s sticky queue-position retention if owner re-queued after kill
        submitted_at = tnow
        sticky = self.sticky_queue_pos.get(owner)
        sticky_restored = False
        if sticky and tnow <= sticky["retain_until"]:
            submitted_at = sticky["submitted_at"]
            sticky_restored = True
        self.sticky_queue_pos.pop(owner, None)

        tid = "tk_" + uuid.uuid4().hex[:12]
        eff_ttl = max(30.0, float(ttl_s or cfg["ttl"]))
        eff_max = max(eff_ttl, float(max_s or cfg["max_s"]))
        eff_settle = float(settle_s) if settle_s is not None else (cfg["settle_s"] * self.settle_scale)
        eff_prio = float(priority) if priority is not None else float(cfg["prio"])

        tk = {
            "ticket_id": tid,
            "owner": owner,
            "task": task,
            "kind": kind,
            "gpus": gpus,
            "base_prio": eff_prio,
            "quiet_scope": qscope,
            "settle_s": eff_settle,
            "numa_node": numa_node,
            "ignore_timing_gate": False,
            "ttl_s": eff_ttl,
            "max_s": eff_max,
            "container_id": cid or self.owner_cid.get(owner, ""),
            "submitted_at": submitted_at,
            "enqueued_at": tnow,
            "last_poll_at": tnow,
            "status": "QUEUED",
            "lease_id": None,
            "gpus_granted": None,
            "wait_s": 0.0,
            "session_bound": session_client is not None,
            "sticky_restored": sticky_restored,
        }
        self.tickets[tid] = tk
        self.owner_queued_ticket[owner] = tid
        self.queue.append(tid)
        if session_client is not None:
            session_client.ticket_id = tid
            self.ticket_sessions[tid].add(session_client.fd)

        self._emit(
            "ticket_queued",
            ticket_id=tid, owner=owner, task=task, kind=kind, gpus=gpus,
            priority=eff_prio, quiet_scope=qscope, sticky_restored=sticky_restored,
        )
        self._schedule_locked()
        return 200, self._ticket_view_locked(tk)

    def acquire_http(self, req: dict, peer_pid: int = -1) -> tuple[int, dict]:
        owner, cid, _ = self.resolve_peer_owner(peer_pid, req_owner=str(req.get("owner") or ""))
        with self.lock:
            return self._enqueue_or_coalesce_locked(
                owner=owner,
                gpus=int(req.get("gpus", 1)),
                kind=str(req.get("kind") or "auto"),
                task=str(req.get("task") or "default"),
                quiet_scope=req.get("quiet_scope"),
                numa_node=int(req["numa_node"]) if req.get("numa_node") is not None else None,
                settle_s=float(req["settle_s"]) if req.get("settle_s") is not None else None,
                priority=float(req["priority"]) if req.get("priority") is not None else None,
                ttl_s=float(req["ttl_s"]) if req.get("ttl_s") is not None else None,
                max_s=float(req["max_s"]) if req.get("max_s") is not None else None,
                cid=cid or str(req.get("container_id") or ""),
                session_client=None,
                wait_if_busy=bool(req.get("wait", True)),
            )

    def _cancel_ticket_locked(self, tid: str, reason: str = "cancelled", save_sticky: bool = True) -> bool:
        tk = self.tickets.get(tid)
        if not tk or tk["status"] != "QUEUED":
            return False
        tk["status"] = "CANCELLED"
        if tid in self.queue:
            self.queue.remove(tid)
        if self.owner_queued_ticket.get(tk["owner"]) == tid:
            self.owner_queued_ticket.pop(tk["owner"], None)
        if save_sticky and self.sticky_retain_s > 0:
            self.sticky_queue_pos[tk["owner"]] = {
                "submitted_at": tk["submitted_at"],
                "retain_until": now_wall() + self.sticky_retain_s,
            }
        self._emit("ticket_cancelled", ticket_id=tid, owner=tk["owner"], reason=reason,
                   sticky_retained_s=self.sticky_retain_s if save_sticky else 0.0)
        self._schedule_locked()
        return True

    def cancel_ticket(self, tid: str) -> tuple[int, dict]:
        with self.lock:
            tk = self.tickets.get(tid)
            if not tk:
                return 404, {"error": "ticket not found"}
            if tk["status"] == "QUEUED":
                self._cancel_ticket_locked(tid, reason="http_delete", save_sticky=True)
                return 200, {"cancelled": True}
            if tk["status"] == "GRANTED":
                return 409, {"error": "already granted", "lease_id": tk["lease_id"]}
            return 200, {"cancelled": False, "status": tk["status"]}

    def poll_ticket(self, tid: str, wait_s: float = 0.0) -> tuple[int, dict]:
        deadline = now_wall() + max(0.0, min(wait_s, 30.0))
        with self.lock:
            tk = self.tickets.get(tid)
            if not tk:
                return 404, {"error": "ticket not found"}
            tk["last_poll_at"] = now_wall()
            while tk["status"] == "QUEUED":
                tk["last_poll_at"] = now_wall()
                self._schedule_locked()
                if tk["status"] != "QUEUED":
                    break
                rem = deadline - now_wall()
                if rem <= 0:
                    break
                self.cond.wait(timeout=min(rem, 0.5))
            tk["last_poll_at"] = now_wall()
            return 200, self._ticket_view_locked(tk)

    def _ticket_view_locked(self, tk: dict) -> dict:
        pos = self.queue.index(tk["ticket_id"]) if tk["ticket_id"] in self.queue else -1
        ow = tk["owner"]
        out = {
            "ticket_id": tk["ticket_id"],
            "owner": ow,
            "status": tk["status"],
            "queue_pos": pos,
            "wait_s": round(tk["wait_s"] if tk["status"] == "GRANTED" else max(0.0, now_wall() - tk["submitted_at"]), 3),
            "credited_wait_s": round(self.owner_credited_s.get(ow, 0.0), 3),
            "owner_wait_total_s": round(self.owner_total_queued_s.get(ow, 0.0), 3),
            "lease_epoch": int(self.owner_lease_epoch.get(ow, 0)),
        }
        if tk["status"] == "GRANTED":
            ls = self.active_leases.get(tk["lease_id"])
            out["lease_id"] = tk["lease_id"]
            out["gpus"] = tk["gpus_granted"]
            out["host_gpus"] = [self.host_gpus[g] for g in tk["gpus_granted"]]
            out["cuda_visible_devices"] = ",".join(str(g) for g in tk["gpus_granted"])
            out["expires_at"] = ls["expires_at"] if ls else 0
            out["quiet_scope"] = tk["quiet_scope"]
        return out

    def heartbeat(self, lease_id: str, req: dict) -> tuple[int, dict]:
        with self.lock:
            ls = self.active_leases.get(lease_id)
            if not ls or ls.get("releasing"):
                return 404, {"error": "lease not active"}
            tnow = now_wall()
            ext = float(req.get("extend_s") or ls["ttl_s"])
            ls["expires_at"] = min(ls["hard_deadline"], tnow + ext)
            self.db.execute("UPDATE leases SET expires_at=? WHERE lease_id=?", (ls["expires_at"], lease_id))
            self.db.commit()
            return 200, {"ok": True, "expires_at": ls["expires_at"], "revoke_requested": ls["revoke_requested"]}

    # ------------------------------------------------------------------ Verified Drain & Release

    def _verified_drain_for_lease(self, ls: dict) -> tuple[bool, list[int]]:
        """Verified drain: PF_EXITING filter + <256 MiB VRAM across TWO consecutive 250ms samples.

        Resets GPU clocks after profile leases. Returns (is_clean, dirty_local_gpus).
        """
        local_gpus = list(ls["gpus"])
        host_gpus = list(ls["host_gpus"])
        if ls.get("kind") == "profile":
            self._clock_reset_fn(host_gpus)

        deadline = now_mono() + self.drain_timeout_s
        consecutive_clean = 0
        dirty_gpus: list[int] = []

        while True:
            sample = self._apps_query_fn(self.uuid_to_local)
            if sample is None:
                return False, list(local_gpus)
            apps = [
                a for a in sample
                if a["gpu_idx"] in local_gpus and not proc_is_exiting(a["pid"])
            ]
            hw = self._gpu_query_fn()
            dirty_gpus = []
            for lg, hg in zip(local_gpus, host_gpus):
                mem = float(hw.get(hg, {}).get("mem_used_mib", self.idle_mem_mib))
                has_app = any(a["gpu_idx"] == lg for a in apps)
                if has_app or mem >= self.idle_mem_mib:
                    dirty_gpus.append(lg)

            if not dirty_gpus:
                consecutive_clean += 1
                if consecutive_clean >= 2:
                    return True, []
                time.sleep(self.drain_sample_gap_s)
            else:
                consecutive_clean = 0
                if now_mono() >= deadline:
                    return False, dirty_gpus
                time.sleep(self.drain_sample_gap_s)

    def _begin_drain_locked(self, ls: dict) -> None:
        # Stop coalescing before unlocking or spawning the drain thread. Otherwise
        # the next process can reuse a dying lease while its GPUs are being checked.
        # gpu_owner keeps the cards reserved until verified drain completes.
        ls["releasing"] = True
        tk = self.tickets.get(ls.get("ticket_id") or "")
        if tk and tk.get("status") == "GRANTED":
            tk["status"] = "DRAINING"
        if self.owner_active_lease.get(ls["owner"]) == ls["lease_id"]:
            self.owner_active_lease.pop(ls["owner"])

    def _release_async_locked(self, ls: dict, reason: str, exit_code: int) -> None:
        if not ls.get("releasing"):
            self._begin_drain_locked(ls)
            threading.Thread(target=self._finish_release, args=(ls, reason, exit_code), daemon=True).start()

    def release(self, lease_id: str, reason: str = "done", exit_code: int = 0) -> tuple[int, dict]:
        with self.lock:
            ls = self.active_leases.get(lease_id)
            if not ls:
                return 404, {"error": "lease not active"}
            if ls.get("releasing"):
                return 200, {"ok": True, "already_releasing": True}
            self._begin_drain_locked(ls)
        return self._finish_release(ls, reason, exit_code)

    def _finish_release(self, ls: dict, reason: str, exit_code: int) -> tuple[int, dict]:
        lease_id = ls["lease_id"]
        clean, dirty_gpus = self._verified_drain_for_lease(ls)

        with self.lock:
            ls = self.active_leases.pop(lease_id, None)
            if not ls:
                return 200, {"ok": True}
            self.lease_idle_since.pop(lease_id, None)

            # Detach any remaining sessions for this lease
            for fd in list(self.lease_sessions.pop(lease_id, set())):
                sc = self.sessions_by_fd.get(fd)
                if sc:
                    sc.lease_id = None

            tnow = now_wall()
            ls["status"] = "RELEASED"
            ls["released_at"] = tnow
            tk = self.tickets.get(ls.get("ticket_id") or "")
            if tk and tk.get("lease_id") == lease_id:
                tk["status"] = "RELEASED"
                tk["gpus_granted"] = None
            ls["held_s"] = round(max(0.0, tnow - ls["granted_at"]), 3)
            ls["clean_gpu"] = clean
            ls["reason"] = reason
            ls["exit_code"] = exit_code

            for g in ls["gpus"]:
                if self.gpu_owner.get(g) == lease_id:
                    self.gpu_owner[g] = None
                self.quiet_since[g] = tnow
                if not clean and g in dirty_gpus:
                    self.quarantine_clean_since.pop(g, None)
                    self.quarantined[g] = {
                        "gpu": g, "host_gpu": self.host_gpus[g],
                        "since": tnow, "reason": f"drain_residue_from_{lease_id}",
                        "owner": ls["owner"],
                    }
                    self._emit("gpu_quarantined", gpu=g, host_gpu=self.host_gpus[g],
                               lease_id=lease_id, owner=ls["owner"])

            self._persist_lease_locked(ls)
            try:
                with open(self.leases_path, "a") as f:
                    f.write(json.dumps(ls, sort_keys=True) + "\n")
            except Exception:
                pass
            self._emit("lease_released", lease_id=lease_id, owner=ls["owner"], gpus=ls["gpus"],
                       held_s=ls["held_s"], clean=clean, dirty_gpus=dirty_gpus, reason=reason)
            self._schedule_locked()
            return 200, {"ok": True, "clean_gpu": clean, "dirty_gpus": dirty_gpus, "held_s": ls["held_s"]}

    # ------------------------------------------------------------------ Persistent Session (EPOLLHUP)

    def handle_session_socket(self, conn: socket.socket, first_line: bytes):
        """Handle a persistent FD_CLOEXEC session connection (`SESSION {...}`)."""
        peer_pid, uid, gid = get_peer_cred(conn)
        try:
            raw_json = first_line[len(b"SESSION "):].strip().decode("utf-8", errors="replace")
            req = json.loads(raw_json) if raw_json else {}
        except Exception as exc:
            try:
                conn.sendall((json.dumps({"error": f"bad session json: {exc}"}) + "\n").encode())
            except OSError:
                pass
            conn.close()
            return

        action = str(req.get("action") or "acquire")
        owner, cid, cgp = self.resolve_peer_owner(peer_pid, req_owner=str(req.get("owner") or ""))

        if action == "peek":
            # Zero-lease instant query for libnvidia-ml.so.1 and flock t0/t1 epoch checks
            with self.lock:
                lid = self.owner_active_lease.get(owner)
                ls = self.active_leases.get(lid) if lid else None
                resp = {
                    "leased": ls is not None,
                    "owner": owner,
                    "lease_id": ls["lease_id"] if ls else "",
                    "lease_epoch": int(self.owner_lease_epoch.get(owner, 0)),
                    "gpus": ls["gpus"] if ls else [],
                    "host_gpus": ls["host_gpus"] if ls else [],
                    "cuda_visible_devices": ",".join(str(g) for g in ls["gpus"]) if ls else "",
                    "credited_wait_s": round(self.owner_credited_s.get(owner, 0.0), 3),
                    "owner_wait_total_s": round(self.owner_total_queued_s.get(owner, 0.0), 3),
                    "uncredited_wait_s": round(self.owner_uncredited_s.get(owner, 0.0), 3),
                    "infra_void": bool(self.owner_infra_void.get(owner, False)),
                }
            try:
                conn.sendall((json.dumps(resp, separators=(",", ":")) + "\n").encode())
            except OSError:
                pass
            conn.close()
            return

        if action != "acquire":
            try:
                conn.sendall((json.dumps({"error": f"unknown action: {action}"}) + "\n").encode())
            except OSError:
                pass
            conn.close()
            return

        sc = SessionClient(conn, owner=owner, peer_pid=peer_pid, cid=cid, cgroup_path=cgp)
        wait_if_busy = bool(req.get("wait", True))

        with self.lock:
            self.sessions_by_fd[sc.fd] = sc
            code, resp = self._enqueue_or_coalesce_locked(
                owner=owner,
                gpus=int(req.get("gpus", 1)),
                kind=str(req.get("kind") or "auto"),
                task=str(req.get("task") or "default"),
                quiet_scope=req.get("quiet_scope"),
                numa_node=int(req["numa_node"]) if req.get("numa_node") is not None else None,
                settle_s=float(req["settle_s"]) if req.get("settle_s") is not None else None,
                priority=float(req["priority"]) if req.get("priority") is not None else None,
                ttl_s=float(req["ttl_s"]) if req.get("ttl_s") is not None else None,
                max_s=float(req["max_s"]) if req.get("max_s") is not None else None,
                cid=cid,
                session_client=sc,
                wait_if_busy=wait_if_busy,
            )

            if code != 200 or resp.get("status") == "BUSY":
                sc.send_json(resp)
                self._close_session_locked(sc.fd, trigger_release=False)
                return

            if resp.get("status") == "GRANTED":
                # If already granted immediately (not via _notify_ticket_sessions_locked)
                lid = resp["lease_id"]
                if sc.fd not in self.lease_sessions.get(lid, set()):
                    sc.lease_id = lid
                    self.lease_sessions[lid].add(sc.fd)
                # Note: if granted during _schedule_locked inside _enqueue_or_coalesce_locked,
                # _notify_ticket_sessions_locked ALREADY sent the GRANTED line to sc!
                if resp.get("coalesced"):
                    if not sc.send_json(resp):
                        self._close_session_locked(sc.fd, trigger_release=True)
                        return

            # Register FD with epoll for immediate EPOLLHUP / RELEASE detection
            if self._epoll is not None:
                try:
                    conn.setblocking(False)
                    self._epoll.register(sc.fd, select.EPOLLIN | select.EPOLLHUP | select.EPOLLRDHUP | select.EPOLLERR)
                except OSError:
                    self._close_session_locked(sc.fd, trigger_release=True)

    def _close_session_locked(self, fd: int, trigger_release: bool = True):
        sc = self.sessions_by_fd.pop(fd, None)
        if not sc or sc.closed:
            return
        sc.closed = True
        if self._epoll is not None:
            try:
                self._epoll.unregister(fd)
            except OSError:
                pass
        try:
            sc.conn.close()
        except OSError:
            pass

        if sc.ticket_id:
            tid = sc.ticket_id
            s = self.ticket_sessions.get(tid)
            if s is not None:
                s.discard(fd)
                if not s:
                    self.ticket_sessions.pop(tid, None)
                    # All waiting clients for this container exited / SIGKILLed -> cancel & retain sticky pos!
                    self._cancel_ticket_locked(tid, reason="session_epollhup", save_sticky=True)

        if sc.lease_id:
            lid = sc.lease_id
            s = self.lease_sessions.get(lid)
            if s is not None:
                s.discard(fd)
                if trigger_release and not s and lid in self.active_leases:
                    self.lease_sessions.pop(lid, None)
                    self._release_async_locked(self.active_leases[lid], "session_epollhup", 0)

    def epoll_loop(self):
        """Monitor all persistent session FDs for immediate EPOLLHUP or explicit RELEASE/EPOCH commands."""
        if self._epoll is None:
            return
        while not self.stop_ev.is_set():
            try:
                events = self._epoll.poll(timeout=0.2)
            except InterruptedError:
                continue
            except OSError:
                break
            for fd, ev in events:
                if ev & (select.EPOLLHUP | select.EPOLLRDHUP | select.EPOLLERR):
                    with self.lock:
                        self._close_session_locked(fd, trigger_release=True)
                    continue
                if ev & select.EPOLLIN:
                    with self.lock:
                        sc = self.sessions_by_fd.get(fd)
                        if not sc:
                            continue
                        try:
                            data = sc.conn.recv(4096)
                        except BlockingIOError:
                            continue
                        except OSError:
                            data = b""
                        if not data:
                            self._close_session_locked(fd, trigger_release=True)
                            continue
                        for line in data.splitlines():
                            cmd = line.strip().upper()
                            if cmd == b"RELEASE":
                                sc.send_json({"ok": True, "releasing": True})
                                self._close_session_locked(fd, trigger_release=True)
                                break
                            elif cmd == b"EPOCH":
                                ow = sc.owner
                                lid = sc.lease_id or ""
                                is_active = bool(lid and lid in self.active_leases and not self.active_leases[lid].get("releasing"))
                                sc.send_json({
                                    "owner": ow,
                                    "lease_id": lid,
                                    "active": is_active,
                                    "lease_epoch": int(self.owner_lease_epoch.get(ow, 0)),
                                    "credited_wait_s": round(self.owner_credited_s.get(ow, 0.0), 3),
                                    "owner_wait_total_s": round(self.owner_total_queued_s.get(ow, 0.0), 3),
                                })

    # ------------------------------------------------------------------ Background Monitor (1s Ledger + Idle-Hog)

    def _check_idle_hogs_locked(self, hw: dict[int, dict], t_m: float):
        """60s idle-hog alert + admission pause on that NUMA half (NEVER kills live agent servers!)."""
        for nid, alert in list(self.admission_paused_halves.items()):
            if alert.get("lease_id") not in self.active_leases:
                self.admission_paused_halves.pop(nid, None)
        if not self.queue:
            self.lease_idle_since.clear()
            return

        waiting_owners = {self.tickets[tid]["owner"] for tid in self.queue if tid in self.tickets}
        if not waiting_owners:
            return

        for lid, ls in list(self.active_leases.items()):
            # Check if all granted GPUs of this lease are at 0% GPU util
            max_util = max((float(hw.get(hg, {}).get("util_gpu", 0.0)) for hg in ls["host_gpus"]), default=0.0)
            if max_util <= 0.5:
                since = self.lease_idle_since.get(lid)
                if since is None:
                    self.lease_idle_since[lid] = t_m
                elif (t_m - since) >= self.idle_hog_alert_s:
                    nid = self.gpu_to_numa.get(ls["gpus"][0], 0)
                    if nid not in self.admission_paused_halves:
                        alert = {
                            "ts": round(now_wall(), 3),
                            "numa_node": nid,
                            "lease_id": lid,
                            "holder_owner": ls["owner"],
                            "idle_s": round(t_m - since, 1),
                            "waiting_owners": sorted(waiting_owners),
                            "action": "alert_and_pause_admission_only",
                        }
                        self.admission_paused_halves[nid] = alert
                        self.idle_hog_alerts.append(alert)
                        self._emit("idle_hog_alert", **alert)
            else:
                self.lease_idle_since[lid] = None

    def _check_auto_unquarantine_locked(self, hw: dict, apps: list[dict], t_m: float):
        if not self.quarantined:
            return
        for g in list(self.quarantined.keys()):
            hg = self.host_gpus[g]
            mem = float(hw.get(hg, {}).get("mem_used_mib", self.idle_mem_mib))
            has_app = any(a["gpu_idx"] == g for a in apps)
            if (not has_app) and (mem < self.idle_mem_mib):
                since = self.quarantine_clean_since.get(g)
                if since is None:
                    self.quarantine_clean_since[g] = t_m
                elif (t_m - since) >= self.auto_unquarantine_clean_s:
                    info = self.quarantined.pop(g, None)
                    self.quarantine_clean_since.pop(g, None)
                    self.quiet_since[g] = now_wall()
                    self._emit(
                        "gpu_auto_unquarantined",
                        gpu=g,
                        host_gpu=hg,
                        mem_used_mib=round(mem, 1),
                        clean_s=round(t_m - since, 2),
                        prev_reason=(info or {}).get("reason"),
                    )
            else:
                self.quarantine_clean_since.pop(g, None)

    def unquarantine(self, gpus: list[int] | None = None, force: bool = False) -> tuple[int, dict]:
        hw = self._gpu_query_fn()
        sample = self._apps_query_fn(self.uuid_to_local)
        if sample is None and not force:
            return 503, {"error": "GPU process telemetry unavailable"}
        apps = [a for a in sample or [] if not proc_is_exiting(a["pid"])]
        with self.lock:
            targets = sorted(self.quarantined.keys()) if not gpus else [int(g) for g in gpus if int(g) in self.quarantined]
            cleared: list[int] = []
            skipped: dict[str, str] = {}
            tnow = now_wall()
            for g in targets:
                hg = self.host_gpus[g]
                mem = float(hw.get(hg, {}).get("mem_used_mib", self.idle_mem_mib))
                has_app = any(a["gpu_idx"] == g for a in apps)
                if not force and (has_app or mem >= self.idle_mem_mib):
                    skipped[str(g)] = f"dirty (has_app={has_app}, mem_used_mib={mem:.1f})"
                    continue
                info = self.quarantined.pop(g, None)
                self.quarantine_clean_since.pop(g, None)
                self.quiet_since[g] = tnow
                cleared.append(g)
                self._emit(
                    "gpu_manual_unquarantined",
                    gpu=g,
                    host_gpu=hg,
                    force=force,
                    mem_used_mib=round(mem, 1),
                    prev_reason=(info or {}).get("reason"),
                )
            if cleared:
                self._schedule_locked()
            return 200, {
                "ok": True,
                "unquarantined": cleared,
                "skipped": skipped,
                "remaining_quarantined": sorted(self.quarantined.keys()),
                "free_gpus": self._free_gpus_locked(),
            }

    def background_loop(self):
        next_tick = now_mono() + self.sample_interval_s
        while not self.stop_ev.is_set():
            hw = self._gpu_query_fn()
            t_m = now_mono()
            t_w = now_wall()

            # 1. Run canonical 1s monotonic host wait ledger tick
            self.ledger_tick(now_m=t_m, now_w=t_w)

            # Query active GPU compute apps only if any GPU is quarantined (zero steady-state overhead)
            sample = self._apps_query_fn(self.uuid_to_local) if self.quarantined else None
            q_apps = [a for a in sample or [] if not proc_is_exiting(a["pid"])]

            # 2. Check TTL expirations, auto-unquarantine recovered GPUs, idle hogs, and dispatch
            expired_lids = []
            with self.lock:
                self.last_hw = hw
                for g, hg in enumerate(self.host_gpus):
                    if hg in hw:
                        self.gpu_info[g] = hw[hg]
                for lid, ls in list(self.active_leases.items()):
                    if t_w >= ls["hard_deadline"]:
                        expired_lids.append((lid, "hard_deadline_exceeded"))
                    elif not ls.get("session_bound") and t_w >= ls["expires_at"]:
                        expired_lids.append((lid, "ttl_expired"))
                self._check_auto_unquarantine_locked(hw if sample is not None else {}, q_apps, t_m)
                self._check_idle_hogs_locked(hw, t_m)
                self._schedule_locked()

            for lid, reason in expired_lids:
                self.release(lid, reason=reason, exit_code=124)

            sleep_s = max(0.05, next_tick - now_mono())
            self.stop_ev.wait(timeout=sleep_s)
            next_tick += self.sample_interval_s
            if next_tick < now_mono() - 2.0:
                next_tick = now_mono() + self.sample_interval_s

    # ------------------------------------------------------------------ State & Inspection Endpoints

    def owner_state(self, owner: str) -> dict:
        with self.lock:
            lid = self.owner_active_lease.get(owner)
            ls = self.active_leases.get(lid) if lid else None
            tid = self.owner_queued_ticket.get(owner)
            tk = self.tickets.get(tid) if tid else None
            last_st = self.owner_last_ledger_state.get(owner, {})
            wait_s_live = max(0.0, now_wall() - tk["submitted_at"]) if (tk and tk["status"] == "QUEUED") else 0.0
            reroute = bool(
                tk and tk["status"] == "QUEUED"
                and wait_s_live >= self.idle_hog_reroute_s
                and bool(self.admission_paused_halves)
            )
            return {
                "owner": owner,
                "container_id": self.owner_cid.get(owner, ""),
                "cgroup_path": self.owner_cgroup.get(owner, ""),
                "lease_epoch": int(self.owner_lease_epoch.get(owner, 0)),
                "credited_wait_s": round(self.owner_credited_s.get(owner, 0.0), 3),
                "total_queued_s": round(self.owner_total_queued_s.get(owner, 0.0), 3),
                "uncredited_wait_s": round(self.owner_uncredited_s.get(owner, 0.0), 3),
                "C_intervals": [list(iv) for iv in self.owner_intervals.get(owner, [])],
                "gpu_wait_pause_max_sec": self.gpu_wait_pause_max_sec,
                "cap_boost_active": bool(self.owner_cap_boost.get(owner, False)),
                "infra_void": bool(self.owner_infra_void.get(owner, False)),
                "idle_hog_reroute_recommended": reroute,
                "gateway_coverage": self.gateway_coverage_ok,
                "Q": last_st.get("Q", 1 if (tk and tk["status"] == "QUEUED") else 0),
                "A": last_st.get("A", 1 if ls else 0),
                "L": last_st.get("L", 0),
                "last_cpu_1s": self.owner_last_cpu_rate.get(owner, 0.0),
                "active_lease": ls,
                "queued_ticket": self._ticket_view_locked(tk) if tk else None,
            }

    def status_snapshot(self) -> dict:
        with self.lock:
            return {
                "version": "v2",
                "ts": round(now_wall(), 3),
                "uptime_s": round(now_wall() - self.started_at, 1),
                "host_gpus": self.host_gpus,
                "numa_groups": self.numa_groups,
                "free_gpus": self._free_gpus_locked(),
                "quarantined": self.quarantined,
                "active_leases": list(self.active_leases.values()),
                "queue": [self._ticket_view_locked(self.tickets[tid]) for tid in self.queue if tid in self.tickets],
                "p95_wait_s": self.p95_wait_s(),
                "admission_paused_halves": self.admission_paused_halves,
                "idle_hog_alerts_count": len(self.idle_hog_alerts),
                "gateway_coverage": self.gateway_coverage_ok,
                "gpu_wait_pause_max_sec": self.gpu_wait_pause_max_sec,
                "owner_wait_total_s": {ow: round(v, 3) for ow, v in self.owner_credited_s.items()},
                "owner_uncredited_wait_s": {ow: round(v, 3) for ow, v in self.owner_uncredited_s.items()},
                "owner_infra_void": dict(self.owner_infra_void),
                "owner_lease_epoch": dict(self.owner_lease_epoch),
                "lifecycle_gate_deferrals": self.lifecycle_gate_deferrals,
            }

    def enter_timing_window(self, req: dict) -> tuple[int, dict]:
        with self.lock:
            lid = str(req.get("lease_id") or "")
            ls = self.active_leases.get(lid) if lid else None
            owner = str(req.get("owner") or (ls["owner"] if ls else "anon"))
            nid = int(req["numa_node"]) if req.get("numa_node") is not None else (
                self.gpu_to_numa.get(ls["gpus"][0], 0) if ls else 0
            )
            ttl = min(600.0, max(5.0, float(req.get("ttl_s") or self.timing_window_ttl_s)))
            wid = "tw_" + uuid.uuid4().hex[:10]
            tnow = now_wall()
            w = {"window_id": wid, "lease_id": lid, "owner": owner, "numa_node": nid,
                 "entered_at": tnow, "expires_at": tnow + ttl}
            self.timing_windows[wid] = w
            self._emit("timing_window_enter", **w)
            return 200, w

    def exit_timing_window(self, window_id: str = "", lease_id: str = "") -> tuple[int, dict]:
        with self.lock:
            removed = 0
            if window_id and window_id in self.timing_windows:
                self.timing_windows.pop(window_id, None)
                removed += 1
            elif lease_id:
                for wid in [k for k, v in self.timing_windows.items() if v.get("lease_id") == lease_id]:
                    self.timing_windows.pop(wid, None)
                    removed += 1
            if removed:
                self._schedule_locked()
            return 200, {"removed": removed}

    def close(self):
        self.stop_ev.set()
        with self.lock:
            for fd in list(self.sessions_by_fd.keys()):
                self._close_session_locked(fd, trigger_release=False)
            if self._epoll is not None:
                try:
                    self._epoll.close()
                except OSError:
                    pass
            try:
                self.db.close()
            except Exception:
                pass


# ------------------------------------------------------------------ Multiplexed UDS Server (SESSION + HTTP/1.1)

class DualProtocolUnixServer:
    """Single Unix domain socket serving BOTH persistent `SESSION` connections and HTTP/1.1 `/v1/...`."""

    def __init__(self, sock_path: Path, broker: LeaseBrokerV2):
        self.sock_path = Path(sock_path)
        self.broker = broker
        self.sock_path.parent.mkdir(parents=True, exist_ok=True)
        self._lockfile = self.sock_path.with_name(self.sock_path.name + ".lock").open("a")
        try:
            fcntl.flock(self._lockfile, fcntl.LOCK_EX | fcntl.LOCK_NB)
            if self.sock_path.exists():
                if not stat.S_ISSOCK(self.sock_path.lstat().st_mode):
                    raise RuntimeError(f"Not a broker socket: {self.sock_path}")
                with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as probe:
                    probe.settimeout(1)
                    try:
                        probe.connect(str(self.sock_path))
                    except ConnectionRefusedError:
                        self.sock_path.unlink()
                    else:
                        raise RuntimeError(f"Broker already listening at {self.sock_path}")
        except BaseException:
            self._lockfile.close()
            raise
        self.srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self.srv.bind(str(self.sock_path))
        os.chmod(self.sock_path, 0o666)
        self.srv.listen(256)
        self.srv.settimeout(0.5)
        self._stop = threading.Event()

    def serve_forever(self):
        while not self._stop.is_set():
            try:
                conn, _ = self.srv.accept()
            except socket.timeout:
                continue
            except OSError:
                break
            t = threading.Thread(target=self._dispatch_conn, args=(conn,), daemon=True)
            t.start()

    def shutdown(self):
        if self._stop.is_set():
            return
        self._stop.set()
        try:
            self.srv.close()
        except OSError:
            pass
        try:
            self.sock_path.unlink(missing_ok=True)
        finally:
            self._lockfile.close()

    def _read_line(self, conn: socket.socket, limit: int = 65536) -> bytes:
        buf = bytearray()
        conn.settimeout(10.0)
        while len(buf) < limit:
            ch = conn.recv(1)
            if not ch:
                break
            buf.extend(ch)
            if ch == b"\n":
                break
        return bytes(buf)

    def _dispatch_conn(self, conn: socket.socket):
        try:
            first_line = self._read_line(conn)
            if not first_line:
                conn.close()
                return
            if first_line.startswith(b"SESSION "):
                # Persistent FD_CLOEXEC session protocol (handoff ownership to broker/epoll)
                self.broker.handle_session_socket(conn, first_line)
                return
            # Otherwise parse HTTP/1.1 request
            self._handle_http(conn, first_line)
        except Exception:
            try:
                conn.close()
            except OSError:
                pass

    def _handle_http(self, conn: socket.socket, request_line: bytes):
        try:
            peer_pid, _, _ = get_peer_cred(conn)
            parts_req = request_line.decode("iso-8859-1").strip().split()
            if len(parts_req) < 2:
                self._send_http(conn, 400, {"error": "bad request"})
                return
            method, raw_path = parts_req[0], parts_req[1]
            headers = {}
            while True:
                line = self._read_line(conn)
                if not line or line in (b"\r\n", b"\n"):
                    break
                if b":" in line:
                    k, v = line.decode("iso-8859-1").split(":", 1)
                    headers[k.strip().lower()] = v.strip()
            clen = int(headers.get("content-length", "0") or "0")
            body_bytes = b""
            if clen > 0:
                rem = clen
                chunks = []
                while rem > 0:
                    c = conn.recv(min(rem, 65536))
                    if not c:
                        break
                    chunks.append(c)
                    rem -= len(c)
                body_bytes = b"".join(chunks)
            body = json.loads(body_bytes.decode("utf-8")) if body_bytes.strip() else {}

            u = urlparse(raw_path)
            qs = parse_qs(u.query)
            segs = [p for p in u.path.split("/") if p]
            code, resp = self._route_http(method, segs, qs, body, peer_pid)
            self._send_http(conn, code, resp)
        except Exception as exc:
            self._send_http(conn, 500, {"error": str(exc)})
        finally:
            try:
                conn.close()
            except OSError:
                pass

    def _send_http(self, conn: socket.socket, code: int, obj: dict):
        payload = json.dumps(obj, separators=(",", ":")).encode("utf-8")
        reason = {200: "OK", 400: "Bad Request", 404: "Not Found", 409: "Conflict", 429: "Too Many Requests"}.get(code, "Error")
        hdr = (
            f"HTTP/1.1 {code} {reason}\r\n"
            f"Content-Type: application/json\r\n"
            f"Content-Length: {len(payload)}\r\n"
            f"Connection: close\r\n\r\n"
        ).encode("ascii")
        try:
            conn.sendall(hdr + payload)
        except OSError:
            pass

    def _route_http(self, method: str, segs: list[str], qs: dict, body: dict, peer_pid: int) -> tuple[int, dict]:
        b = self.broker
        if method == "GET":
            if segs == ["v1", "status"]:
                return 200, b.status_snapshot()
            if segs == ["v1", "health"]:
                return 200, {"ok": True, "version": "v2", "p95_wait_s": b.p95_wait_s()}
            if len(segs) >= 4 and segs[0] == "v1" and segs[1] == "owner" and segs[-1] == "state":
                return 200, b.owner_state(unquote("/".join(segs[2:-1])))
            if segs == ["v1", "ledger", "intervals"]:
                ow = (qs.get("owner") or [""])[0]
                if ow:
                    st = b.owner_state(ow)
                    return 200, {"owner": ow, "C_intervals": st["C_intervals"],
                                 "credited_wait_s": st["credited_wait_s"],
                                 "uncredited_wait_s": st["uncredited_wait_s"],
                                 "infra_void": st["infra_void"]}
                with b.lock:
                    return 200, {"intervals": {k: [list(iv) for iv in v] for k, v in b.owner_intervals.items()}}
            if len(segs) == 3 and segs[0] == "v1" and segs[1] == "tickets":
                wait_s = float((qs.get("wait") or ["0"])[0])
                return b.poll_ticket(segs[2], wait_s=wait_s)
            return 404, {"error": "not found"}

        if method == "POST":
            if segs == ["v1", "owners", "register"] or segs == ["v1", "containers", "register"]:
                return b.register_owner(
                    owner=str(body.get("owner") or ""),
                    container_name=str(body.get("container_name") or ""),
                    container_id=str(body.get("container_id") or ""),
                    cgroup_path=str(body.get("cgroup_path") or ""),
                )
            if segs == ["v1", "gateway", "span"]:
                return b.set_gateway_span(
                    owner=str(body.get("owner") or ""),
                    delta=int(body.get("delta", 0)),
                    active=body.get("active"),
                )
            if segs == ["v1", "leases", "acquire"]:
                return b.acquire_http(body, peer_pid=peer_pid)
            if len(segs) == 4 and segs[0] == "v1" and segs[1] == "leases":
                lid, action = segs[2], segs[3]
                if action == "heartbeat":
                    return b.heartbeat(lid, body)
                if action == "release":
                    return b.release(lid, reason=str(body.get("reason") or "done"), exit_code=int(body.get("exit_code", 0)))
            if segs == ["v1", "timing-window", "enter"]:
                return b.enter_timing_window(body)
            if segs == ["v1", "timing-window", "exit"]:
                return b.exit_timing_window(
                    window_id=str(body.get("window_id") or ""),
                    lease_id=str(body.get("lease_id") or ""),
                )
            if segs == ["v1", "unquarantine"]:
                return b.unquarantine(gpus=body.get("gpus"), force=bool(body.get("force", False)))
            return 404, {"error": "not found"}

        if method == "DELETE":
            if len(segs) == 3 and segs[0] == "v1" and segs[1] == "tickets":
                return b.cancel_ticket(segs[2])
            return 404, {"error": "not found"}

        return 405, {"error": "method not allowed"}


def main():
    ap = argparse.ArgumentParser(description="Bench-Service v2 GPU Lease Broker & 1s Monotonic Wait Ledger")
    ap.add_argument("--socket", required=True, help="Unix domain socket path")
    ap.add_argument("--gpus", required=True, help="Comma-separated physical host GPU indices (e.g. 4,5,6,7)")
    ap.add_argument("--state-dir", default=None, help="Broker state directory (default: <socket-dir>/state)")
    ap.add_argument("--sample-interval", type=float, default=1.0)
    ap.add_argument("--settle-scale", type=float, default=1.0)
    ap.add_argument("--idle-mem-mib", type=float, default=256.0)
    ap.add_argument("--backfill-stop-s", type=float, default=60.0)
    ap.add_argument("--prio-escalate-s", type=float, default=180.0)
    ap.add_argument("--sticky-retain-s", type=float, default=120.0)
    ap.add_argument("--idle-hog-alert-s", type=float, default=300.0)
    ap.add_argument("--gpu-wait-pause-max-sec", type=float, default=14400.0)
    ap.add_argument("--gateway-state-file", default=None)
    ap.add_argument("--gateway-url", default=None)
    ap.add_argument("--numa-groups", default=None)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    if not a.state_dir:
        a.state_dir = str(Path(a.socket).resolve().parent / "state")

    host_gpus = [int(x.strip()) for x in a.gpus.split(",") if x.strip() != ""]
    if not host_gpus or min(host_gpus) < 0 or len(host_gpus) != len(set(host_gpus)):
        ap.error("provide distinct non-negative GPU indices")
    numa_groups = None
    if a.numa_groups:
        numa_groups = {}
        for part in a.numa_groups.split(";"):
            part = part.strip()
            if not part:
                continue
            nid_s, gs_s = part.split(":", 1)
            numa_groups[int(nid_s.strip())] = [int(x.strip()) for x in gs_s.split(",") if x.strip() != ""]

    broker = LeaseBrokerV2(
        host_gpus=host_gpus,
        state_dir=Path(a.state_dir),
        sample_interval_s=a.sample_interval,
        settle_scale=a.settle_scale,
        idle_mem_mib=a.idle_mem_mib,
        backfill_stop_s=a.backfill_stop_s,
        prio_escalate_s=a.prio_escalate_s,
        sticky_retain_s=a.sticky_retain_s,
        idle_hog_alert_s=a.idle_hog_alert_s,
        gpu_wait_pause_max_sec=a.gpu_wait_pause_max_sec,
        gateway_state_file=a.gateway_state_file,
        gateway_url=a.gateway_url,
        numa_groups=numa_groups,
        dry_run=a.dry_run,
    )

    t_bg = threading.Thread(target=broker.background_loop, daemon=True)
    t_ep = threading.Thread(target=broker.epoll_loop, daemon=True)
    srv = DualProtocolUnixServer(Path(a.socket), broker)
    t_bg.start()
    t_ep.start()
    print(f"lease_broker_v2 listening on unix://{a.socket} host_gpus={host_gpus} state={a.state_dir}", flush=True)

    def _sig(signum, frame):
        srv.shutdown()
        broker.close()

    signal.signal(signal.SIGTERM, _sig)
    signal.signal(signal.SIGINT, _sig)
    try:
        srv.serve_forever()
    finally:
        srv.shutdown()
        broker.close()


if __name__ == "__main__":
    main()
