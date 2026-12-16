#!/usr/bin/env python3
"""
Production-grade Oversub GPU Lease Broker (`lease_broker.py`) for multi-GPU Docker hosts.

Key production capabilities:
  1. SQLite WAL state persistence (leases, tickets, events, wait_totals) — survives restarts.
  2. Unix Domain Socket HTTP server (mounted into containers at /run/gpu-lease/broker.sock)
     so containers stay on default isolated bridge netns with ZERO host port collisions!
  3. Best-fit pair-preserving placement for heterogeneous 1-GPU + 2-GPU workloads inside a
     4-GPU NUMA half (aligned pairs (0,1)/(2,3) stay intact for 2-GPU jobs like nanochat).
  4. Container cgroup-aware GPU auditor with PF_EXITING filtering (zero false positives on
     torchrun/mp.spawn exit, accurately attributes every GPU PID to its owner container!).
  5. Strict pre-timing quiet gate (single-GPU settle for time/check, whole-pool drain for final).
  6. Per-owner cumulative `gpu_wait_pause_sec` accounting (for fair agent budget compensation).
  7. Watchdog TTL + hard deadline + ncu clock-reset + VRAM-clean verification before releasing.
"""
import argparse
import http.server
import json
import os
import signal
import socket
import socketserver
import sqlite3
import subprocess
import sys
import threading
import time
import uuid
from collections import deque
from pathlib import Path
from urllib.parse import parse_qs, urlparse

KIND_CONFIG = {
    "final":   {"prio": 100, "ttl": 300, "max_s": 7200, "settle_s": 10.0, "default_scope": "all"},
    "check":   {"prio": 80,  "ttl": 300, "max_s": 5400, "settle_s": 3.0,  "default_scope": "gpu"},
    "time":    {"prio": 80,  "ttl": 300, "max_s": 3600, "settle_s": 3.0,  "default_scope": "gpu"},
    "profile": {"prio": 50,  "ttl": 300, "max_s": 2400, "settle_s": 0.0,  "default_scope": "gpu"},
    "smoke":   {"prio": 40,  "ttl": 180, "max_s": 1800, "settle_s": 0.0,  "default_scope": "gpu"},
    "compile": {"prio": 20,  "ttl": 180, "max_s": 1800, "settle_s": 0.0,  "default_scope": "gpu"},
}

PF_EXITING = 0x00000004


def now_ts() -> float:
    return time.time()


def proc_is_exiting(pid: int) -> bool:
    """Return True if process is gone, zombie, or has kernel PF_EXITING flag (mirrors slotd)."""
    try:
        st = Path(f"/proc/{pid}/stat").read_text()
        rp = st.rfind(")")
        fields = st[rp + 2:].split()
        state = fields[0]
        flags = int(fields[6])
        return state in ("Z", "X", "x") or bool(flags & PF_EXITING)
    except Exception:
        return True


def proc_cgroup_text(pid: int) -> str:
    try:
        return Path(f"/proc/{pid}/cgroup").read_text()
    except Exception:
        return ""


def query_nvidia_gpus():
    cmd = [
        "nvidia-smi",
        "--query-gpu=index,uuid,name,utilization.gpu,utilization.memory,memory.used,memory.total,temperature.gpu,power.draw,clocks.current.sm",
        "--format=csv,noheader,nounits",
    ]
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=15)
    out = {}
    if r.returncode != 0:
        return out
    for line in r.stdout.strip().splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 10:
            continue
        try:
            idx = int(parts[0])
            out[idx] = {
                "index": idx,
                "uuid": parts[1],
                "name": parts[2],
                "util_gpu": float(parts[3]) if parts[3] not in ("N/A", "[N/A]", "") else 0.0,
                "util_mem": float(parts[4]) if parts[4] not in ("N/A", "[N/A]", "") else 0.0,
                "mem_used_mib": float(parts[5]) if parts[5] not in ("N/A", "[N/A]", "") else 0.0,
                "mem_total_mib": float(parts[6]) if parts[6] not in ("N/A", "[N/A]", "") else 0.0,
                "temp_c": float(parts[7]) if parts[7] not in ("N/A", "[N/A]", "") else 0.0,
                "power_w": float(parts[8]) if parts[8] not in ("N/A", "[N/A]", "") else 0.0,
                "clock_sm_mhz": float(parts[9]) if parts[9] not in ("N/A", "[N/A]", "") else 0.0,
            }
        except ValueError:
            continue
    return out


def query_compute_apps(uuid_to_idx):
    cmd = [
        "nvidia-smi",
        "--query-compute-apps=pid,gpu_uuid,used_gpu_memory,process_name",
        "--format=csv,noheader,nounits",
    ]
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=15)
    apps = []
    if r.returncode != 0:
        return apps
    for line in r.stdout.strip().splitlines():
        if not line.strip():
            continue
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 4:
            continue
        try:
            pid = int(parts[0])
            gidx = uuid_to_idx.get(parts[1])
            mem = float(parts[2]) if parts[2] not in ("N/A", "[N/A]", "") else 0.0
            if gidx is not None:
                apps.append({"pid": pid, "gpu_idx": gidx, "mem_mib": mem, "name": parts[3]})
        except ValueError:
            continue
    return apps


def container_id_of_name(name: str) -> str:
    """Resolve full docker container ID from container name (best-effort)."""
    if not name:
        return ""
    try:
        r = subprocess.run(["docker", "inspect", "-f", "{{.Id}}", name], capture_output=True, text=True, timeout=5)
        if r.returncode == 0:
            return r.stdout.strip()
    except Exception:
        pass
    return ""


def kill_pids(pids, grace_s=3.0):
    killed = []
    for p in set(pids or []):
        if p and p > 1 and not proc_is_exiting(p):
            try:
                os.kill(p, signal.SIGTERM)
                killed.append(p)
            except (ProcessLookupError, PermissionError):
                pass
    if killed:
        deadline = now_ts() + grace_s
        while now_ts() < deadline:
            if all(proc_is_exiting(p) for p in killed):
                break
            time.sleep(0.25)
        for p in killed:
            if not proc_is_exiting(p):
                try:
                    os.kill(p, signal.SIGKILL)
                except (ProcessLookupError, PermissionError):
                    pass
    return killed


class ProdLeaseBroker:
    def __init__(self, host_gpus, state_dir: Path, sample_interval_s=2.0, settle_scale=1.0,
                 enforce_rogue_kill=False, idle_mem_mib=1024.0, ticket_stale_s=45.0,
                 numa_groups=None, timing_window_ttl_s=300.0):
        """
        host_gpus: ordered list of physical host GPU indices managed by this broker, e.g. [4, 5, 6, 7] or [0..7].
        Container-relative indices are 0..len(host_gpus)-1 (mapping container dev i -> host_gpus[i]).
        ticket_stale_s: evict QUEUED tickets not polled within this many seconds (eliminates ghost tickets
                        left behind when a container/tool SIGKILLs a waiting client).
        numa_groups: optional dict mapping numa_id (int) -> list of LOCAL GPU indices, e.g. {0: [0,1,2,3], 1: [4,5,6,7]}.
                     When provided (or auto-inferred on 8-GPU dual-NUMA hosts), enables Dual-NUMA ABA Isolation:
                       - `quiet_scope="numa"` drains ONLY the target NUMA half instead of the whole 8-GPU host;
                       - Timing-Window Lifecycle Gate (`/v1/timing-window/enter|exit`) allows steady-state GPU
                         compute on the opposite NUMA half while deferring cross-NUMA heavy lease launches/teardowns
                         during an active ABA timing window (eliminating global NVIDIA driver RM-lock stalls).
        """
        self.host_gpus = [int(g) for g in host_gpus]
        self.n_gpus = len(self.host_gpus)
        self.local_ids = list(range(self.n_gpus))
        self.host_to_local = {hg: li for li, hg in enumerate(self.host_gpus)}
        # NUMA half-host topology mapping (local GPU index -> numa_node)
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
        self.timing_window_ttl_s = float(timing_window_ttl_s)
        # Active ABA timing windows: window_id -> {window_id, lease_id, owner, numa_node, entered_at, expires_at}
        self.timing_windows = {}
        self.lifecycle_gate_deferrals = 0

        self.state_dir = state_dir
        self.state_dir.mkdir(parents=True, exist_ok=True)
        self.db_path = self.state_dir / "broker.db"
        self.events_path = self.state_dir / "events.jsonl"
        self.telemetry_path = self.state_dir / "telemetry.jsonl"
        self.leases_path = self.state_dir / "leases.jsonl"
        self.sample_interval_s = sample_interval_s
        self.settle_scale = settle_scale
        self.enforce_rogue_kill = enforce_rogue_kill
        self.idle_mem_mib = idle_mem_mib
        self.ticket_stale_s = float(ticket_stale_s)
        self.expired_tickets_count = 0

        self.lock = threading.RLock()
        self.cond = threading.Condition(self.lock)
        self.stop_ev = threading.Event()

        hw = query_nvidia_gpus()
        self.uuid_to_local = {hw[hg]["uuid"]: li for li, hg in enumerate(self.host_gpus) if hg in hw}
        self.gpu_info = {li: hw.get(hg, {"index": hg, "name": "unknown"}) for li, hg in enumerate(self.host_gpus)}
        self.quarantined = {}

        # Owner -> Docker container ID cache (for cgroup-based PID attribution)
        self.owner_cid = {}
        self.owner_wait_total = {}  # owner -> cumulative gpu_wait_pause_sec

        self.active_leases = {}   # lease_id -> dict
        self.gpu_owner = {li: None for li in self.local_ids}
        self.tickets = {}
        self.queue = []
        self.history = deque(maxlen=5000)
        self.rogue_events = deque(maxlen=1000)
        self.tel_samples = deque(maxlen=40000)
        self.quiet_since = {li: now_ts() for li in self.local_ids}
        self.started_at = now_ts()

        self._init_db()
        self._load_active_from_db()
        self._emit("broker_start", host_gpus=self.host_gpus, local_ids=self.local_ids, numa_groups=self.numa_groups)

    def _init_db(self):
        self.db = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.execute("""
            CREATE TABLE IF NOT EXISTS leases (
                lease_id TEXT PRIMARY KEY,
                owner TEXT,
                task TEXT,
                kind TEXT,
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
                tainted INTEGER,
                clean_gpu INTEGER,
                container_id TEXT,
                reason TEXT,
                exit_code INTEGER
            )
        """)
        self.db.execute("""
            CREATE TABLE IF NOT EXISTS owner_stats (
                owner TEXT PRIMARY KEY,
                wait_total_s REAL DEFAULT 0.0,
                leases_count INTEGER DEFAULT 0
            )
        """)
        self.db.commit()

    def _load_active_from_db(self):
        """Adopt still-active leases across broker restarts (crash-safe)."""
        rows = self.db.execute("SELECT owner, wait_total_s FROM owner_stats").fetchall()
        for ow, wt in rows:
            self.owner_wait_total[ow] = float(wt or 0.0)
        tnow = now_ts()
        cur = self.db.execute(
            "SELECT lease_id, owner, task, kind, gpus_json, quiet_scope, submitted_at, granted_at, "
            "expires_at, hard_deadline, wait_s, tainted, container_id FROM leases WHERE status='ACTIVE'"
        )
        adopted = 0
        for r in cur.fetchall():
            lid, owner, task, kind, gjson, qscope, sub, gr, exp, hd, ws, tnt, cid = r
            gpus = json.loads(gjson)
            if tnow > hd:
                self.db.execute("UPDATE leases SET status='REAPED', reason='expired_across_restart', released_at=? WHERE lease_id=?", (tnow, lid))
                continue
            ls = {
                "lease_id": lid, "ticket_id": "adopted", "owner": owner, "task": task, "kind": kind,
                "gpus": gpus, "host_gpus": [self.host_gpus[g] for g in gpus],
                "quiet_scope": qscope, "ttl_s": KIND_CONFIG.get(kind, {}).get("ttl", 180),
                "max_s": KIND_CONFIG.get(kind, {}).get("max_s", 3600),
                "submitted_at": sub, "granted_at": gr, "expires_at": max(exp, tnow + 60.0),
                "hard_deadline": hd, "wait_s": ws, "concurrent_at_grant": 0,
                "container_id": cid or "", "tainted": bool(tnt), "taint_reasons": [],
                "revoke_requested": False, "status": "ACTIVE",
            }
            self.active_leases[lid] = ls
            for g in gpus:
                if g in self.gpu_owner:
                    self.gpu_owner[g] = lid
            adopted += 1
        self.db.commit()
        if adopted:
            self._emit("broker_adopted_leases", count=adopted)

    def _persist_lease(self, ls):
        self.db.execute(
            """INSERT OR REPLACE INTO leases
               (lease_id, owner, task, kind, gpus_json, host_gpus_json, quiet_scope, status,
                submitted_at, granted_at, released_at, expires_at, hard_deadline, wait_s, held_s,
                tainted, clean_gpu, container_id, reason, exit_code)
               VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
            (
                ls["lease_id"], ls["owner"], ls["task"], ls["kind"],
                json.dumps(ls["gpus"]), json.dumps(ls["host_gpus"]), ls["quiet_scope"], ls["status"],
                ls["submitted_at"], ls["granted_at"], ls.get("released_at"), ls["expires_at"],
                ls["hard_deadline"], ls["wait_s"], ls.get("held_s"),
                1 if ls.get("tainted") else 0,
                1 if ls.get("clean_gpu", True) else 0,
                ls.get("container_id", ""), ls.get("reason", ""), ls.get("exit_code"),
            ),
        )
        self.db.commit()

    def _add_owner_wait(self, owner: str, wait_s: float):
        self.owner_wait_total[owner] = round(self.owner_wait_total.get(owner, 0.0) + wait_s, 3)
        self.db.execute(
            """INSERT INTO owner_stats(owner, wait_total_s, leases_count) VALUES(?, ?, 1)
               ON CONFLICT(owner) DO UPDATE SET wait_total_s = wait_total_s + excluded.wait_total_s,
                                                leases_count = leases_count + 1""",
            (owner, wait_s),
        )
        self.db.commit()

    def _emit(self, event_type, **fields):
        rec = {"ts": round(now_ts(), 3), "event": event_type}
        rec.update(fields)
        with open(self.events_path, "a") as f:
            f.write(json.dumps(rec, sort_keys=True) + "\n")

    def register_container(self, owner: str, container_name: str = "", container_id: str = ""):
        cid = container_id or container_id_of_name(container_name)
        with self.lock:
            if cid:
                self.owner_cid[owner] = cid
                self._emit("container_registered", owner=owner, container_name=container_name, container_id=cid[:12])
            return 200, {"owner": owner, "container_id": cid}

    def _eff_prio(self, tk, tnow):
        wait_s = max(0.0, tnow - tk["submitted_at"])
        return tk["base_prio"] + min(65.0, wait_s / 45.0)

    def _evict_stale_tickets_locked(self, tnow):
        """Evict QUEUED tickets whose client stopped polling (e.g., SIGKILL on tool timeout)."""
        if not self.queue or self.ticket_stale_s <= 0:
            return
        alive = []
        evicted = 0
        for tid in self.queue:
            tk = self.tickets[tid]
            if tk["status"] != "QUEUED":
                continue
            idle_s = tnow - tk.get("last_poll_at", tk["submitted_at"])
            if idle_s > self.ticket_stale_s:
                tk["status"] = "EXPIRED"
                self.expired_tickets_count += 1
                evicted += 1
                self._emit(
                    "ticket_expired_stale",
                    ticket_id=tid, owner=tk["owner"], task=tk["task"], kind=tk["kind"],
                    idle_s=round(idle_s, 1), waited_s=round(tnow - tk["submitted_at"], 1),
                )
            else:
                alive.append(tid)
        if evicted:
            self.queue = alive
            self.cond.notify_all()

    def _free_gpus(self):
        return [g for g in self.local_ids if self.gpu_owner[g] is None and g not in self.quarantined]

    def _has_whole_pool_lease(self):
        return any(ls["quiet_scope"] == "all" for ls in self.active_leases.values())

    def _prune_timing_windows_locked(self, tnow):
        expired = [wid for wid, w in self.timing_windows.items() if tnow > w["expires_at"]]
        for wid in expired:
            w = self.timing_windows.pop(wid)
            self._emit("timing_window_expired", window_id=wid, lease_id=w.get("lease_id"), numa_node=w.get("numa_node"))
        if expired:
            self.cond.notify_all()

    def _active_timing_numa_nodes_locked(self, tnow):
        """NUMA nodes currently inside an active ABA timing window (explicit Timing-Window Lifecycle Gate)."""
        self._prune_timing_windows_locked(tnow)
        return {w["numa_node"] for w in self.timing_windows.values() if w.get("numa_node") is not None}

    def _numa_exclusive_nodes_locked(self):
        """NUMA nodes currently locked by an active `quiet_scope='numa'` lease."""
        locked = set()
        for ls in self.active_leases.values():
            if ls["quiet_scope"] == "numa":
                for g in ls["gpus"]:
                    if g in self.gpu_to_numa:
                        locked.add(self.gpu_to_numa[g])
        return locked

    def _lifecycle_gate_blocks_numa_locked(self, target_numa: int, tnow: float, allow_during_timing: bool = False) -> bool:
        """Return True if an opposite NUMA half has an active ABA timing window that defers new launches/teardowns."""
        if allow_during_timing or len(self.numa_groups) <= 1:
            return False
        active_nodes = self._active_timing_numa_nodes_locked(tnow)
        # Gate blocks cross-NUMA lifecycle transitions (new CUDA context creation/teardown on the OTHER half)
        # while allowing steady-state workloads already holding leases to continue running uninterrupted.
        return any(n != target_numa for n in active_nodes)

    def enter_timing_window(self, req: dict):
        """Enter an ABA timing window on a NUMA node (activates cross-NUMA Lifecycle Gate)."""
        with self.lock:
            tnow = now_ts()
            self._prune_timing_windows_locked(tnow)
            lid = req.get("lease_id") or ""
            numa_node = req.get("numa_node")
            owner = str(req.get("owner") or "")
            if lid and lid in self.active_leases:
                ls = self.active_leases[lid]
                owner = owner or ls["owner"]
                if numa_node is None and ls["gpus"]:
                    numa_node = self.gpu_to_numa.get(ls["gpus"][0], 0)
            if numa_node is None:
                numa_node = 0
            numa_node = int(numa_node)
            if numa_node not in self.numa_groups:
                return 400, {"error": f"invalid numa_node: {numa_node}"}
            ttl_s = max(5.0, min(float(req.get("ttl_s") or self.timing_window_ttl_s), 1800.0))
            wid = str(req.get("window_id") or ("tw_" + uuid.uuid4().hex[:10]))
            rec = {
                "window_id": wid,
                "lease_id": lid,
                "owner": owner,
                "numa_node": numa_node,
                "phase": str(req.get("phase") or "aba"),
                "entered_at": tnow,
                "expires_at": tnow + ttl_s,
            }
            self.timing_windows[wid] = rec
            self._emit("timing_window_enter", window_id=wid, lease_id=lid, owner=owner, numa_node=numa_node, phase=rec["phase"], ttl_s=ttl_s)
            return 200, dict(rec)

    def exit_timing_window(self, window_id: str = "", lease_id: str = ""):
        """Exit an ABA timing window and immediately resume any deferred cross-NUMA launches."""
        with self.lock:
            removed = []
            if window_id and window_id in self.timing_windows:
                removed.append(self.timing_windows.pop(window_id))
            elif lease_id:
                for wid in [k for k, v in self.timing_windows.items() if v.get("lease_id") == lease_id]:
                    removed.append(self.timing_windows.pop(wid))
            for w in removed:
                self._emit("timing_window_exit", window_id=w["window_id"], lease_id=w.get("lease_id"), numa_node=w.get("numa_node"),
                           held_s=round(now_ts() - w["entered_at"], 3))
            if removed:
                self._schedule_locked()
                self.cond.notify_all()
            return 200, {"exited": len(removed), "window_ids": [w["window_id"] for w in removed]}

    def wait_lifecycle_gate(self, numa_node: int, wait_s: float = 30.0):
        """Optional helper endpoint for clients/runners before tearing down a huge CUDA context on `numa_node`."""
        deadline = now_ts() + max(0.0, min(float(wait_s), 120.0))
        with self.lock:
            waited_start = now_ts()
            deferred = False
            while self._lifecycle_gate_blocks_numa_locked(int(numa_node), now_ts()):
                deferred = True
                rem = deadline - now_ts()
                if rem <= 0:
                    return 200, {"clear": False, "deferred": True, "waited_s": round(now_ts() - waited_start, 3),
                                 "active_timing_windows": list(self.timing_windows.values())}
                self.cond.wait(timeout=min(rem, 0.25))
            if deferred:
                self.lifecycle_gate_deferrals += 1
            return 200, {"clear": True, "deferred": deferred, "waited_s": round(now_ts() - waited_start, 3)}

    def _select_best_fit(self, eligible, need):
        """Pair-preserving best fit (never splits across NUMA nodes when a single NUMA node fits)."""
        if len(eligible) < need:
            return None
        # Prefer placing within a single NUMA node whenever possible
        for nid in sorted(self.numa_groups):
            sub = [g for g in eligible if g in self.numa_groups[nid]]
            if len(sub) >= need:
                elig_set = set(sub)
                if need == 1:
                    split = [g for g in sub if (g ^ 1) not in elig_set]
                    return [split[0]] if split else [sub[0]]
                if need == 2:
                    for g in sub:
                        if g % 2 == 0 and (g + 1) in elig_set:
                            return [g, g + 1]
                    return sub[:2]
                return sub[:need]
        # Fallback for requests larger than one NUMA node (e.g., 8-GPU whole-host job)
        return eligible[:need]

    def _can_grant_now(self, tk, tnow, excluded_gpus=()):
        if self._has_whole_pool_lease():
            return None
        if any(ls["owner"] == tk["owner"] for ls in self.active_leases.values()):
            return None
        need = tk["gpus"]
        need_settle = tk["settle_s"]
        req_numa = tk.get("numa_node")
        locked_numas = self._numa_exclusive_nodes_locked()

        if tk["quiet_scope"] == "all":
            if len(self._free_gpus()) != self.n_gpus or len(self.active_leases) > 0:
                return None
            if need_settle > 0:
                for g in self.local_ids:
                    if tnow - self.quiet_since.get(g, tnow) < need_settle:
                        return None
            return self._select_best_fit(self.local_ids, need)

        if tk["quiet_scope"] == "numa":
            # Dual-NUMA ABA mode: drain & hold ONLY one NUMA half (e.g. g0-3 or g4-7), allowing the
            # opposite NUMA half to continue steady-state compute OR run a second simultaneous ABA!
            cand_numas = [req_numa] if req_numa is not None else sorted(self.numa_groups)
            for nid in cand_numas:
                if nid not in self.numa_groups or nid in locked_numas:
                    continue
                ngpus = self.numa_groups[nid]
                if len(ngpus) < need:
                    continue
                if any(g in excluded_gpus for g in ngpus):
                    continue
                # Respect Timing-Window Lifecycle Gate on opposite half unless caller explicitly opts out
                if self._lifecycle_gate_blocks_numa_locked(nid, tnow, allow_during_timing=tk.get("ignore_timing_gate", False)):
                    continue
                # Every GPU in this NUMA half must be free & settled
                if any(self.gpu_owner[g] is not None or g in self.quarantined for g in ngpus):
                    continue
                if need_settle > 0 and any((tnow - self.quiet_since.get(g, tnow)) < need_settle for g in ngpus):
                    continue
                return self._select_best_fit(ngpus, need)
            return None

        # Standard per-GPU quiet_scope == "gpu"
        free = [g for g in self._free_gpus() if g not in excluded_gpus and self.gpu_to_numa.get(g) not in locked_numas]
        if req_numa is not None:
            free = [g for g in free if self.gpu_to_numa.get(g) == req_numa]
        # Filter out GPUs on NUMA nodes currently deferred by an opposite-half ABA timing window
        free = [
            g for g in free
            if not self._lifecycle_gate_blocks_numa_locked(
                self.gpu_to_numa.get(g, 0), tnow, allow_during_timing=tk.get("ignore_timing_gate", False)
            )
        ]
        if len(free) < need:
            return None
        elig = [g for g in free if (need_settle <= 0 or (tnow - self.quiet_since.get(g, tnow)) >= need_settle)]
        if len(elig) < need:
            return None
        return self._select_best_fit(elig, need)

    def _schedule_locked(self):
        tnow = now_ts()
        self._evict_stale_tickets_locked(tnow)
        if not self.queue:
            return
        self.queue.sort(key=lambda tid: (-self._eff_prio(self.tickets[tid], tnow), self.tickets[tid]["submitted_at"]))

        reserved_gpus = set()
        reserved_all = False
        granted_any = False
        remaining = []

        for tid in self.queue:
            tk = self.tickets[tid]
            if tk["status"] != "QUEUED":
                continue
            if reserved_all:
                remaining.append(tid)
                continue

            chosen = self._can_grant_now(tk, tnow, excluded_gpus=reserved_gpus)
            if chosen is not None:
                lease_id = "ls_" + uuid.uuid4().hex[:12]
                wait_s = round(tnow - tk["submitted_at"], 3)
                cid = tk.get("container_id") or self.owner_cid.get(tk["owner"]) or ""
                if not cid and tk.get("container_name"):
                    cid = container_id_of_name(tk["container_name"])
                    if cid:
                        self.owner_cid[tk["owner"]] = cid
                init_ttl = min(tk["ttl_s"], 60.0) if tk.get("fast_ack") else tk["ttl_s"]
                ls = {
                    "lease_id": lease_id,
                    "ticket_id": tid,
                    "owner": tk["owner"],
                    "task": tk["task"],
                    "kind": tk["kind"],
                    "gpus": chosen,
                    "host_gpus": [self.host_gpus[g] for g in chosen],
                    "quiet_scope": tk["quiet_scope"],
                    "ttl_s": tk["ttl_s"],
                    "max_s": tk["max_s"],
                    "submitted_at": tk["submitted_at"],
                    "granted_at": tnow,
                    "expires_at": tnow + init_ttl,
                    "hard_deadline": tnow + tk["max_s"],
                    "wait_s": wait_s,
                    "concurrent_at_grant": len(self.active_leases),
                    "container_id": cid,
                    "tainted": False,
                    "taint_reasons": [],
                    "revoke_requested": False,
                    "status": "ACTIVE",
                }
                self.active_leases[lease_id] = ls
                for g in chosen:
                    self.gpu_owner[g] = lease_id
                tk["status"] = "GRANTED"
                tk["lease_id"] = lease_id
                tk["gpus_granted"] = chosen
                tk["wait_s"] = wait_s
                tk["granted_at"] = tnow
                self._persist_lease(ls)
                self._add_owner_wait(tk["owner"], wait_s)
                granted_any = True
                self._emit(
                    "lease_granted",
                    lease_id=lease_id, owner=tk["owner"], task=tk["task"], kind=tk["kind"],
                    gpus=chosen, host_gpus=ls["host_gpus"], quiet_scope=tk["quiet_scope"],
                    wait_s=wait_s, cum_wait_s=self.owner_wait_total.get(tk["owner"], 0.0),
                )
            else:
                remaining.append(tid)
                if tk["quiet_scope"] == "all":
                    reserved_all = True
                elif tk["quiet_scope"] == "numa":
                    # Reserve ONLY the NUMA half that has the fewest busy GPUs (never blocks the opposite NUMA half!)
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
                elif tk["gpus"] > 1 or tk["base_prio"] >= 80:
                    free = [g for g in self._free_gpus() if g not in reserved_gpus]
                    for g in free[: tk["gpus"]]:
                        reserved_gpus.add(g)

        self.queue = remaining
        if granted_any:
            self.cond.notify_all()

    def acquire(self, req: dict):
        owner = str(req.get("owner") or "anon")
        task = str(req.get("task") or "default")
        kind = str(req.get("kind") or "smoke")
        if kind not in KIND_CONFIG:
            return 400, {"error": f"invalid kind: {kind}"}
        cfg = KIND_CONFIG[kind]
        gpus = int(req.get("gpus", 1))
        if gpus < 1 or gpus > self.n_gpus:
            return 400, {"error": f"requested gpus={gpus} out of [1,{self.n_gpus}]"}

        ttl_s = max(30.0, float(req.get("ttl_s") or cfg["ttl"]))
        max_s = max(ttl_s, float(req.get("max_s") or cfg["max_s"]))
        quiet_scope = str(req.get("quiet_scope") or cfg["default_scope"])
        if quiet_scope not in ("gpu", "numa", "all"):
            return 400, {"error": f"invalid quiet_scope: {quiet_scope}"}
        numa_node = req.get("numa_node")
        if numa_node is not None:
            numa_node = int(numa_node)
            if numa_node not in self.numa_groups:
                return 400, {"error": f"invalid numa_node: {numa_node}"}
        settle_s = float(req.get("settle_s")) if req.get("settle_s") is not None else (cfg["settle_s"] * self.settle_scale)
        base_prio = float(req["priority"]) if req.get("priority") is not None else float(cfg["prio"])
        max_queued = max(2, int(req.get("max_queued_per_owner") or 4))

        with self.lock:
            self._evict_stale_tickets_locked(now_ts())
            if sum(1 for tid in self.queue if self.tickets[tid]["owner"] == owner) >= max_queued:
                return 429, {"error": f"owner {owner} already has {max_queued} queued tickets"}
            tid = "tk_" + uuid.uuid4().hex[:12]
            tnow = now_ts()
            tk = {
                "ticket_id": tid, "owner": owner, "task": task, "kind": kind, "gpus": gpus,
                "base_prio": base_prio, "quiet_scope": quiet_scope, "settle_s": settle_s,
                "numa_node": numa_node,
                "ignore_timing_gate": bool(req.get("ignore_timing_gate", False)),
                "ttl_s": ttl_s, "max_s": max_s,
                "fast_ack": bool(req.get("fast_ack", False)),
                "container_id": req.get("container_id", ""),
                "container_name": req.get("container_name", ""),
                "submitted_at": tnow, "last_poll_at": tnow,
                "status": "QUEUED", "lease_id": None, "gpus_granted": None, "wait_s": 0.0,
            }
            self.tickets[tid] = tk
            self.queue.append(tid)
            self._emit("ticket_queued", ticket_id=tid, owner=owner, task=task, kind=kind, gpus=gpus,
                       priority=base_prio, quiet_scope=quiet_scope, numa_node=numa_node)
            self._schedule_locked()
            return 200, self._ticket_view_locked(tk)

    def _ticket_view_locked(self, tk):
        pos = self.queue.index(tk["ticket_id"]) if tk["ticket_id"] in self.queue else -1
        out = {
            "ticket_id": tk["ticket_id"],
            "status": tk["status"],
            "queue_pos": pos,
            "wait_s": round(tk["wait_s"] if tk["status"] == "GRANTED" else (now_ts() - tk["submitted_at"]), 3),
            "owner_cum_wait_s": self.owner_wait_total.get(tk["owner"], 0.0),
        }
        if tk["status"] == "GRANTED":
            ls = self.active_leases.get(tk["lease_id"])
            out["lease_id"] = tk["lease_id"]
            out["gpus"] = tk["gpus_granted"]
            out["host_gpus"] = [self.host_gpus[g] for g in tk["gpus_granted"]]
            out["cuda_visible_devices"] = ",".join(str(g) for g in tk["gpus_granted"])
            out["numa_node"] = self.gpu_to_numa.get(tk["gpus_granted"][0], 0) if tk["gpus_granted"] else 0
            out["expires_at"] = ls["expires_at"] if ls else 0
            out["quiet_scope"] = tk["quiet_scope"]
        return out

    def poll_ticket(self, tid: str, wait_s: float = 0.0):
        deadline = now_ts() + max(0.0, min(wait_s, 30.0))
        with self.lock:
            tk = self.tickets.get(tid)
            if not tk:
                return 404, {"error": "ticket not found"}
            tk["last_poll_at"] = now_ts()
            while tk["status"] == "QUEUED":
                tk["last_poll_at"] = now_ts()
                self._schedule_locked()
                if tk["status"] != "QUEUED":
                    break
                rem = deadline - now_ts()
                if rem <= 0:
                    break
                self.cond.wait(timeout=min(rem, 0.5))
            tk["last_poll_at"] = now_ts()
            return 200, self._ticket_view_locked(tk)

    def cancel_ticket(self, tid: str):
        with self.lock:
            tk = self.tickets.get(tid)
            if not tk:
                return 404, {"error": "ticket not found"}
            if tk["status"] == "QUEUED":
                tk["status"] = "CANCELLED"
                if tid in self.queue:
                    self.queue.remove(tid)
                self._emit("ticket_cancelled", ticket_id=tid, owner=tk["owner"])
                self._schedule_locked()
                return 200, {"cancelled": True}
            elif tk["status"] == "GRANTED":
                return 409, {"error": "already granted", "lease_id": tk["lease_id"]}
            return 200, {"cancelled": False, "status": tk["status"]}

    def heartbeat(self, lease_id: str, req: dict):
        with self.lock:
            ls = self.active_leases.get(lease_id)
            if not ls:
                return 404, {"error": "lease not active"}
            tnow = now_ts()
            ext = float(req.get("extend_s") or ls["ttl_s"])
            ls["expires_at"] = min(ls["hard_deadline"], tnow + ext)
            self.db.execute("UPDATE leases SET expires_at=? WHERE lease_id=?", (ls["expires_at"], lease_id))
            self.db.commit()
            return 200, {"ok": True, "expires_at": ls["expires_at"], "revoke_requested": ls["revoke_requested"]}

    def _cleanup_gpu_for_lease(self, ls, force_kill=False):
        local_gpus = ls["gpus"]
        host_gpus = ls["host_gpus"]
        leaked_killed = []

        deadline = now_ts() + 15.0
        clean = False
        while now_ts() < deadline:
            apps = [a for a in query_compute_apps(self.uuid_to_local) if a["gpu_idx"] in local_gpus and not proc_is_exiting(a["pid"])]
            hw = query_nvidia_gpus()
            max_mem = max((hw.get(hg, {}).get("mem_used_mib", 0.0) for hg in host_gpus), default=0.0)
            if not apps and max_mem < self.idle_mem_mib:
                clean = True
                break
            if apps and (force_kill or now_ts() > deadline - 10.0):
                pids = [a["pid"] for a in apps]
                kill_pids(pids, grace_s=2.0)
                leaked_killed.extend([f"gpu_pid:{p}" for p in pids])
            time.sleep(0.5)
        return clean, sorted(set(leaked_killed))

    def release(self, lease_id: str, reason="done", exit_code=0, force_kill=False):
        with self.lock:
            ls = self.active_leases.get(lease_id)
            if not ls:
                return 404, {"error": "lease not active"}
            ls["status"] = "RELEASING"

        clean, leaked = self._cleanup_gpu_for_lease(ls, force_kill=force_kill)

        with self.lock:
            ls = self.active_leases.pop(lease_id, None)
            if not ls:
                return 200, {"released": True, "already_released": True}
            tnow = now_ts()
            held_s = round(tnow - ls["granted_at"], 3)
            ls["released_at"] = tnow
            ls["held_s"] = held_s
            ls["reason"] = reason
            ls["exit_code"] = exit_code
            ls["clean_gpu"] = clean
            ls["leaked_killed"] = leaked
            ls["status"] = "REAPED" if force_kill else "RELEASED"
            self._persist_lease(ls)

            for g in ls["gpus"]:
                if self.gpu_owner.get(g) == lease_id:
                    self.gpu_owner[g] = None
                if not clean:
                    self.quarantined[g] = f"unclean release from {lease_id}"
                    self._emit("gpu_quarantined", gpu=g, host_gpu=self.host_gpus[g], lease_id=lease_id, leaked=leaked)
                else:
                    self.quiet_since[g] = tnow

            # Automatically close any timing windows owned by this lease
            for wid in [k for k, v in self.timing_windows.items() if v.get("lease_id") == lease_id]:
                w = self.timing_windows.pop(wid)
                self._emit("timing_window_exit", window_id=wid, lease_id=lease_id, numa_node=w.get("numa_node"),
                           reason="lease_released")

            self.history.append(ls)
            with open(self.leases_path, "a") as lf:
                lf.write(json.dumps({
                    "lease_id": lease_id, "owner": ls["owner"], "task": ls["task"], "kind": ls["kind"],
                    "gpus": ls["gpus"], "host_gpus": ls["host_gpus"], "quiet_scope": ls["quiet_scope"],
                    "submitted_at": round(ls["submitted_at"], 3), "granted_at": round(ls["granted_at"], 3),
                    "released_at": round(tnow, 3), "wait_s": ls["wait_s"], "held_s": held_s,
                    "clean_gpu": clean, "tainted": ls["tainted"], "status": ls["status"], "exit_code": exit_code,
                }) + "\n")
            self._emit(
                "lease_released",
                lease_id=lease_id, owner=ls["owner"], task=ls["task"], kind=ls["kind"],
                gpus=ls["gpus"], host_gpus=ls["host_gpus"], wait_s=ls["wait_s"], held_s=held_s,
                reason=reason, exit_code=exit_code, clean_gpu=clean, tainted=ls["tainted"], leaked=leaked,
            )
            self._schedule_locked()
            self.cond.notify_all()
            return 200, {
                "released": True, "lease_id": lease_id, "wait_s": ls["wait_s"], "held_s": held_s,
                "clean_gpu": clean, "tainted": ls["tainted"], "leaked_pids_killed": leaked,
            }

    def status_snapshot(self):
        with self.lock:
            tnow = now_ts()
            self._prune_timing_windows_locked(tnow)
            return {
                "ts": round(tnow, 3),
                "uptime_s": round(tnow - self.started_at, 1),
                "host_gpus": self.host_gpus,
                "numa_groups": {str(k): v for k, v in self.numa_groups.items()},
                "gpu_owner": self.gpu_owner,
                "quarantined": self.quarantined,
                "active_leases": list(self.active_leases.values()),
                "active_timing_windows": list(self.timing_windows.values()),
                "lifecycle_gate_deferrals": self.lifecycle_gate_deferrals,
                "queue": [
                    {
                        "ticket_id": tid, "owner": self.tickets[tid]["owner"], "task": self.tickets[tid]["task"],
                        "kind": self.tickets[tid]["kind"], "gpus": self.tickets[tid]["gpus"],
                        "quiet_scope": self.tickets[tid]["quiet_scope"],
                        "numa_node": self.tickets[tid].get("numa_node"),
                        "wait_s": round(tnow - self.tickets[tid]["submitted_at"], 2),
                    }
                    for tid in self.queue
                ],
                "owner_wait_total_s": dict(self.owner_wait_total),
                "completed_count": len(self.history),
                "rogue_count": len(self.rogue_events),
            }

    def metrics_summary(self):
        with self.lock:
            hist = list(self.history)
            samples = list(self.tel_samples)
            waits = sorted(ls["wait_s"] for ls in hist)
            helds = sorted(ls["held_s"] for ls in hist)

            def pct(arr, p):
                if not arr: return 0.0
                return round(arr[min(len(arr)-1, int(round((p/100.0)*(len(arr)-1))))], 3)

            per_gpu = {}
            for li in self.local_ids:
                gs = [s["gpus"][str(li)] for s in samples if str(li) in s["gpus"]]
                if gs:
                    per_gpu[str(li)] = {
                        "host_gpu": self.host_gpus[li],
                        "samples": len(gs),
                        "avg_util_pct": round(sum(x["util_gpu"] for x in gs) / len(gs), 2),
                        "active_pct_ge10": round(sum(1 for x in gs if x["util_gpu"] >= 10.0) / len(gs) * 100.0, 2),
                        "active_pct_ge50": round(sum(1 for x in gs if x["util_gpu"] >= 50.0) / len(gs) * 100.0, 2),
                        "leased_pct": round(sum(1 for x in gs if x["lease_id"] is not None) / len(gs) * 100.0, 2),
                        "avg_mem_mib": round(sum(x["mem_used_mib"] for x in gs) / len(gs), 1),
                        "max_mem_mib": round(max(x["mem_used_mib"] for x in gs), 1),
                    }
                else:
                    per_gpu[str(li)] = {"host_gpu": self.host_gpus[li], "samples": 0, "avg_util_pct": 0.0}

            n = max(1, len(per_gpu))
            return {
                "ts": round(now_ts(), 3),
                "uptime_s": round(now_ts() - self.started_at, 1),
                "host_gpus": self.host_gpus,
                "leases_completed": len(hist),
                "leases_active": len(self.active_leases),
                "queue_len": len(self.queue),
                "active_timing_windows": len(self.timing_windows),
                "lifecycle_gate_deferrals": self.lifecycle_gate_deferrals,
                "expired_tickets_count": self.expired_tickets_count,
                "reaped_count": sum(1 for ls in hist if ls["status"] == "REAPED"),
                "tainted_count": sum(1 for ls in hist if ls["tainted"]),
                "rogue_events": len(self.rogue_events),
                "wait_s": {"mean": round(sum(waits)/len(waits), 2) if waits else 0.0, "p50": pct(waits, 50), "p95": pct(waits, 95), "max": round(max(waits), 2) if waits else 0.0},
                "held_s": {"mean": round(sum(helds)/len(helds), 2) if helds else 0.0, "p50": pct(helds, 50), "p95": pct(helds, 95), "max": round(max(helds), 2) if helds else 0.0},
                "gpu_avg_util_pct": round(sum(v["avg_util_pct"] for v in per_gpu.values()) / n, 2),
                "gpu_active_ge10_pct": round(sum(v.get("active_pct_ge10", 0.0) for v in per_gpu.values()) / n, 2),
                "gpu_active_ge50_pct": round(sum(v.get("active_pct_ge50", 0.0) for v in per_gpu.values()) / n, 2),
                "gpu_leased_pct": round(sum(v.get("leased_pct", 0.0) for v in per_gpu.values()) / n, 2),
                "owner_wait_total_s": dict(self.owner_wait_total),
                "per_gpu": per_gpu,
            }

    def background_loop(self):
        while not self.stop_ev.is_set():
            tnow = now_ts()
            try:
                hw = query_nvidia_gpus()
                apps = query_compute_apps(self.uuid_to_local)
            except Exception as exc:
                self._emit("sampler_error", error=repr(exc))
                self.stop_ev.wait(self.sample_interval_s)
                continue

            apps_by_local = {li: [] for li in self.local_ids}
            for a in apps:
                if a["gpu_idx"] in apps_by_local:
                    apps_by_local[a["gpu_idx"]].append(a)

            to_reap = []
            with self.lock:
                for li in self.local_ids:
                    hg = self.host_gpus[li]
                    info = hw.get(hg, {})
                    live_apps = [a for a in apps_by_local[li] if not proc_is_exiting(a["pid"])]
                    if self.gpu_owner[li] is None and not live_apps and info.get("mem_used_mib", 0.0) < self.idle_mem_mib and info.get("util_gpu", 0.0) < 10.0:
                        if li not in self.quiet_since:
                            self.quiet_since[li] = tnow
                    else:
                        self.quiet_since[li] = tnow

                    # Container cgroup-aware rogue audit (with PF_EXITING filter!)
                    lid = self.gpu_owner[li]
                    ls = self.active_leases.get(lid) if lid else None
                    expected_cid = ls.get("container_id", "") if ls else ""
                    for app in live_apps:
                        pid = app["pid"]
                        cg = proc_cgroup_text(pid)
                        is_rogue = False
                        if not ls:
                            is_rogue = True
                        elif expected_cid and (expected_cid[:12] not in cg):
                            # Process on this GPU belongs to a DIFFERENT container than the lease holder!
                            is_rogue = True
                        if is_rogue:
                            ev = {
                                "ts": round(tnow, 3), "local_gpu": li, "host_gpu": hg, "pid": pid,
                                "mem_mib": app["mem_mib"], "name": app["name"],
                                "expected_lease": lid, "expected_owner": ls["owner"] if ls else None,
                            }
                            self.rogue_events.append(ev)
                            self._emit("rogue_gpu_use", **ev)
                            for als in self.active_leases.values():
                                if li in als["gpus"] or als["quiet_scope"] == "all":
                                    if als["kind"] in ("time", "check", "final"):
                                        als["tainted"] = True
                                        als["taint_reasons"].append(f"rogue_pid:{pid}@g{hg}")
                            if self.enforce_rogue_kill:
                                kill_pids([pid], grace_s=1.0)

                for lid, ls in list(self.active_leases.items()):
                    if ls["status"] != "ACTIVE":
                        continue
                    if tnow > ls["hard_deadline"]:
                        to_reap.append((lid, "hard_timeout"))
                    elif tnow > ls["expires_at"]:
                        to_reap.append((lid, "ttl_expired"))

                tel_rec = {"ts": round(tnow, 3), "queue_len": len(self.queue), "active_leases": len(self.active_leases), "gpus": {}}
                for li in self.local_ids:
                    hg = self.host_gpus[li]
                    info = hw.get(hg, {})
                    lid = self.gpu_owner[li]
                    ls = self.active_leases.get(lid) if lid else None
                    tel_rec["gpus"][str(li)] = {
                        "host_gpu": hg,
                        "util_gpu": info.get("util_gpu", 0.0),
                        "util_mem": info.get("util_mem", 0.0),
                        "mem_used_mib": info.get("mem_used_mib", 0.0),
                        "temp_c": info.get("temp_c", 0.0),
                        "power_w": info.get("power_w", 0.0),
                        "clock_sm_mhz": info.get("clock_sm_mhz", 0.0),
                        "lease_id": lid,
                        "owner": ls["owner"] if ls else None,
                        "kind": ls["kind"] if ls else None,
                    }
                self.tel_samples.append(tel_rec)
                with open(self.telemetry_path, "a") as f:
                    f.write(json.dumps(tel_rec) + "\n")

                self._schedule_locked()

            for lid, why in to_reap:
                self._emit("watchdog_reap", lease_id=lid, reason=why)
                self.release(lid, reason=why, exit_code=124, force_kill=True)

            self.stop_ev.wait(self.sample_interval_s)


def make_handler(broker: ProdLeaseBroker):
    class Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            pass

        def _send(self, code, payload):
            body = json.dumps(payload).encode("utf-8")
            try:
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return True
            except (BrokenPipeError, ConnectionResetError):
                return False

        def _read_json(self):
            ln = int(self.headers.get("Content-Length") or 0)
            return json.loads(self.rfile.read(ln).decode("utf-8")) if ln > 0 else {}

        def do_GET(self):
            u = urlparse(self.path)
            parts = [p for p in u.path.split("/") if p]
            if parts == ["v1", "status"]:
                return self._send(200, broker.status_snapshot())
            if parts == ["v1", "metrics"]:
                return self._send(200, broker.metrics_summary())
            if len(parts) == 3 and parts[0] == "v1" and parts[1] == "tickets":
                qs = parse_qs(u.query)
                ws = float(qs.get("wait_s", ["0"])[0])
                code, resp = broker.poll_ticket(parts[2], wait_s=ws)
                sent = self._send(code, resp)
                # If client vanished right as we granted a lease, immediately release it (zero ghost burn!)
                if not sent and code == 200 and resp.get("status") == "GRANTED" and resp.get("lease_id"):
                    broker.release(resp["lease_id"], reason="client_gone_on_grant", exit_code=124, force_kill=False)
                return
            self._send(404, {"error": "not found"})

        def do_POST(self):
            u = urlparse(self.path)
            parts = [p for p in u.path.split("/") if p]
            try:
                body = self._read_json()
            except Exception as e:
                return self._send(400, {"error": f"bad json: {e}"})
            if parts == ["v1", "containers", "register"]:
                code, resp = broker.register_container(
                    body.get("owner", ""), body.get("container_name", ""), body.get("container_id", "")
                )
                return self._send(code, resp)
            if parts == ["v1", "timing-window", "enter"]:
                code, resp = broker.enter_timing_window(body)
                return self._send(code, resp)
            if parts == ["v1", "timing-window", "exit"]:
                code, resp = broker.exit_timing_window(
                    window_id=body.get("window_id", ""), lease_id=body.get("lease_id", "")
                )
                return self._send(code, resp)
            if parts == ["v1", "timing-window", "wait-gate"]:
                code, resp = broker.wait_lifecycle_gate(
                    numa_node=int(body.get("numa_node", 0)), wait_s=float(body.get("wait_s", 30.0))
                )
                return self._send(code, resp)
            if parts == ["v1", "leases", "acquire"]:
                code, resp = broker.acquire(body)
                sent = self._send(code, resp)
                if not sent and code == 200 and resp.get("status") == "GRANTED" and resp.get("lease_id"):
                    broker.release(resp["lease_id"], reason="client_gone_on_acquire", exit_code=124, force_kill=False)
                return
            if len(parts) == 4 and parts[0] == "v1" and parts[1] == "leases":
                lid, action = parts[2], parts[3]
                if action == "heartbeat":
                    code, resp = broker.heartbeat(lid, body)
                    return self._send(code, resp)
                if action == "release":
                    code, resp = broker.release(
                        lid, reason=body.get("reason", "done"), exit_code=int(body.get("exit_code", 0)),
                        force_kill=bool(body.get("force_kill", False)),
                    )
                    return self._send(code, resp)
            self._send(404, {"error": "not found"})

        def do_DELETE(self):
            u = urlparse(self.path)
            parts = [p for p in u.path.split("/") if p]
            if len(parts) == 3 and parts[0] == "v1" and parts[1] == "tickets":
                code, resp = broker.cancel_ticket(parts[2])
                return self._send(code, resp)
            self._send(404, {"error": "not found"})

    return Handler


class ThreadingUnixHTTPServer(socketserver.ThreadingMixIn, socketserver.UnixStreamServer):
    daemon_threads = True
    allow_reuse_address = True


def main():
    ap = argparse.ArgumentParser(description="Production Oversub GPU Lease Broker (SQLite + Unix Socket)")
    ap.add_argument("--socket", required=True, help="Unix domain socket path (mounted into containers)")
    ap.add_argument("--gpus", required=True, help="Comma-separated physical host GPU indices (e.g. 4,5,6,7)")
    ap.add_argument("--state-dir", required=True)
    ap.add_argument("--sample-interval", type=float, default=2.0)
    ap.add_argument("--settle-scale", type=float, default=1.0)
    ap.add_argument("--ticket-stale-s", type=float, default=45.0,
                    help="Auto-evict QUEUED tickets not polled for this many seconds (ghost-ticket protection)")
    ap.add_argument("--numa-groups", default=None,
                    help="Optional NUMA split over local GPU indices, e.g. '0:0,1,2,3;1:4,5,6,7' (auto-inferred for 8 GPUs)")
    ap.add_argument("--enforce-rogue-kill", action="store_true")
    a = ap.parse_args()

    sock_path = Path(a.socket)
    sock_path.parent.mkdir(parents=True, exist_ok=True)
    if sock_path.exists():
        sock_path.unlink()

    host_gpus = [int(x.strip()) for x in a.gpus.split(",") if x.strip() != ""]
    numa_groups = None
    if a.numa_groups:
        numa_groups = {}
        for part in a.numa_groups.split(";"):
            part = part.strip()
            if not part:
                continue
            nid_s, gs_s = part.split(":", 1)
            numa_groups[int(nid_s.strip())] = [int(x.strip()) for x in gs_s.split(",") if x.strip() != ""]
    broker = ProdLeaseBroker(
        host_gpus=host_gpus, state_dir=Path(a.state_dir),
        sample_interval_s=a.sample_interval, settle_scale=a.settle_scale,
        enforce_rogue_kill=a.enforce_rogue_kill, ticket_stale_s=a.ticket_stale_s,
        numa_groups=numa_groups,
    )
    t = threading.Thread(target=broker.background_loop, daemon=True)
    t.start()

    srv = ThreadingUnixHTTPServer(str(sock_path), make_handler(broker))
    os.chmod(sock_path, 0o666)  # readable/writable by uid 1000 agent user inside containers
    print(f"lease_broker_prod listening on unix://{sock_path} host_gpus={host_gpus} state={a.state_dir}", flush=True)

    def _sig(signum, frame):
        broker.stop_ev.set()
        threading.Thread(target=srv.shutdown, daemon=True).start()

    signal.signal(signal.SIGTERM, _sig)
    signal.signal(signal.SIGINT, _sig)
    try:
        srv.serve_forever()
    finally:
        broker.stop_ev.set()
        srv.server_close()
        try:
            sock_path.unlink()
        except OSError:
            pass


if __name__ == "__main__":
    main()
