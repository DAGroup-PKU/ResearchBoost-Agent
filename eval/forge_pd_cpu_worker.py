#!/usr/bin/env python3
"""Trusted Forge-v2 `pd_switch` split-replay CPU worker.

Conforms to `eval/run_transfer_blind.py` CLI:
    forge_pd_cpu_worker.py --case pd_switch --tree <dir> --output <json>
reading the serialized workload JSON from stdin.

Architecture & Security Guarantees:
  1. Anti-Oracle Isolation:
     Candidate `slime/rollout/pd_coordinator.py` and
     `sglang/srt/disaggregation/role_switcher.py` execute in an isolated
     subprocess (or read-only `--network=none` Docker container when configured)
     with `NVIDIA_VISIBLE_DEVICES=void` and zero calibration mounts.
     The trusted stepper communicates over a strict JSON-lines pipe and ONLY
     ever sends arrival-time observable fields (`tid, gid, prompt_len, turn_idx,
     p_rem, d_generated, est_turns_left, est_d, est_d_rem, est_tool_ms,
     tool_rem_ms, group_rem, kv_offloaded`). Ground-truth `d_len`, `tool_ms`,
     true remaining turns, and per-step `F`-mode MTP acceptance counts never
     leave the trusted process.
  2. Discrete JSONL Event Log:
     Every virtual-cluster action emits a structured event (`prefill_batch`,
     `decode_step`, `role_switch`, `kv_transfer`, `kv_offload`, `req_commit`,
     `group_release`) priced deterministically from SM90/H200 hardware
     calibrations (`pkg/cost.json`, `pkg/io.json`, `gpu_unit/data/`).
  3. Independent Trusted Witnesses:
     (a) Request & multi-turn causal completeness (contiguous prefill, exact
         decode token count with trusted deterministic MTP acceptance counts,
         tool-wait causality, Windowed-FIFO `group_release` order).
     (b) KV residency & drain integrity (no role switch dropping live KV,
         strict residency before decode and turn > 0 prefill).
     (c) Per-GPU HBM capacity (`CachingAllocator`, matching `mem/memgraph.py`)
         and concurrency caps (`max_d_conc`, `max_f_conc`).
     (d) AST `edit_footprint` execution coverage and fail-closed `unsupported`
         (`CoverageGap`) on uncalibrated ops or unexecuted edits.
  4. Deterministic Repeatability:
     All micro-jitter and MTP acceptance sequences are deterministically derived
     from `workload_sha256`; wall-clock scheduling time is never mixed into
     `elapsed_ms`, guaranteeing bit-exact reproducibility for `--resume-pending`.
"""
from __future__ import annotations

import argparse
import ast
import bisect
from hashlib import sha256
import heapq
import json
import math
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
EVAL_DIR = Path(__file__).resolve().parent
for _p in (str(EVAL_DIR), str(ROOT / "mem"), str(ROOT / "pkg")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from forge_pd_seed import (
    DEFAULT_SWITCHES,
    EDITABLE_FILES,
    PD_COORDINATOR_PY,
    ROLE_SWITCHER_PY,
    WHITELISTED_SWITCH_KEYS,
)
from transfer_revision import tree_digest


# ---------------------------------------------------------------------------
# Exceptions mapped directly to Observation.failure values
# ---------------------------------------------------------------------------

class InvalidCandidateError(RuntimeError):
    """Illegal revision, bad switches, concurrency cap breach, or sandbox crash."""


class IncorrectOutputError(RuntimeError):
    """Causal, completeness, KV residency/drain, or FIFO ordering violation."""


class CoverageGapError(RuntimeError):
    """Uncalibrated op/parameter or unexecuted edit -> fail-closed `unsupported`."""


# ---------------------------------------------------------------------------
# PyTorch CUDACachingAllocator (uses mem/memgraph.py when torch is available,
# with bit-exact pure-Python implementation matching mem/memgraph.py otherwise)
# ---------------------------------------------------------------------------

try:
    from memgraph import CachingAllocator as _MemgraphAllocator  # type: ignore
except Exception:
    _MemgraphAllocator = None


_MB = 2**20
_GIB = 2**30


class PureCachingAllocator:
    """Exact replica of `mem/memgraph.py::CachingAllocator` without requiring torch."""

    def __init__(self, capacity: int | None = None, overhead: int = 0):
        self.capacity = capacity
        self.overhead = overhead
        self.allocated = 0
        self.reserved = 0
        self.peak_allocated = 0
        self.peak_reserved = 0
        self.free: dict[bool, list[tuple[int, int]]] = {True: [], False: []}
        self.blk: dict[int, list[Any]] = {}
        self.n = 0
        self.seg: dict[int, int] = {}

    def _new(self, size: int, small: bool, prev: int | None, nxt: int | None, seg: int) -> int:
        self.n += 1
        self.blk[self.n] = [size, small, prev, nxt, False, seg]
        return self.n

    def _release_cached(self) -> None:
        for small in (True, False):
            for s, i in list(self.free[small]):
                if self.seg[self.blk[i][5]] == s:
                    self.free[small].remove((s, i))
                    self.reserved -= s
                    del self.seg[self.blk[i][5]], self.blk[i]

    def empty_cache(self) -> None:
        self._release_cached()

    def malloc(self, nbytes: int) -> int:
        nbytes = int(nbytes)
        if nbytes <= 0:
            return 0
        size = max(512, (nbytes + 511) // 512 * 512)
        small = size <= _MB
        fl = self.free[small]
        k = bisect.bisect_left(fl, (size, 0))
        if k < len(fl):
            i = fl.pop(k)[1]
        else:
            seg = 2 * _MB if small else 20 * _MB if size <= 10 * _MB else (size + 2 * _MB - 1) // (2 * _MB) * (2 * _MB)
            if self.capacity and self.reserved + seg + self.overhead > self.capacity:
                self._release_cached()
                if self.reserved + seg + self.overhead > self.capacity:
                    raise MemoryError(
                        f"CUDA out of memory: tried to allocate {seg / _MB:.0f} MiB; "
                        f"{self.allocated / _GIB:.2f} GiB allocated, "
                        f"{(self.reserved - self.allocated) / _GIB:.2f} GiB reserved but unallocated"
                    )
            i = self._new(seg, small, None, None, self.n + 1)
            self.seg[i] = seg
            self.reserved += seg
            self.peak_reserved = max(self.peak_reserved, self.reserved)
        b = self.blk[i]
        rest = b[0] - size
        if rest >= 512 if small else rest > _MB:
            j = self._new(rest, small, i, b[3], b[5])
            if b[3]:
                self.blk[b[3]][2] = j
            b[0], b[3] = size, j
            self.blk[j][4] = True
            bisect.insort(fl, (rest, j))
        b[4] = False
        self.allocated += b[0]
        self.peak_allocated = max(self.peak_allocated, self.allocated)
        return i

    def release(self, i: int) -> None:
        if i == 0:
            return
        b = self.blk[i]
        self.allocated -= b[0]
        fl = self.free[b[1]]
        for side in (2, 3):
            j = b[side]
            if j and self.blk[j][4]:
                c = self.blk.pop(j)
                fl.remove((c[0], j))
                b[0] += c[0]
                b[side] = c[side]
                if c[side]:
                    self.blk[c[side]][5 - side] = i
        b[4] = True
        bisect.insort(fl, (b[0], i))


def make_allocator(capacity: int, overhead: int = 0):
    cls = _MemgraphAllocator if _MemgraphAllocator is not None else PureCachingAllocator
    return cls(capacity=capacity, overhead=overhead)


# ---------------------------------------------------------------------------
# Hardware & Model Constants (Qwen3.5-35B-A3B TP1 on 8x H200 SM90)
# ---------------------------------------------------------------------------

MAX_HW_D_CONC = 64
MAX_HW_F_CONC = 8
CALIBRATED_SPEC_K = frozenset({1, 2, 3, 4, 5, 6, 7, 8})
MIN_CHUNKED_PREFILL = 512
MAX_CHUNKED_PREFILL = 16384
DECODE_QUANTUM_D = 16       # tokens per scheduling quantum in D mode
DECODE_CYCLES_F = 6         # MTP verify cycles per scheduling quantum in F mode
LAYERS_35B = 40             # Qwen3.5-35B-A3B transformer layers
MTP_LAYERS = 1              # Native Qwen3.5 embedded MTP (NEXTN) layer
HBM_BW_B_PER_US = 2.5e6     # 2.5 TB/s achieved HBM3e bandwidth on H200
EAGER_HOST_PER_LAYER_US = 10.8
SCHED_OVERHEAD_US = 20.0    # Deterministic coordinator step budget
GRAPH_BUCKET_BYTES = 128 * _MB
PREFILL_SCRATCH_BASE_BYTES = 512 * _MB
MAX_SIM_EVENTS = 80000

# Strictly whitelisted observable trajectory fields sent to candidate sandbox.
OBSERVABLE_TRAJ_FIELDS = frozenset({
    "tid",
    "gid",
    "phase",
    "rank",
    "kv_tok",
    "turn_idx",
    "prompt_len",
    "p_rem",
    "d_generated",
    "est_turns_left",
    "est_d",
    "est_d_rem",
    "est_tool_ms",
    "tool_rem_ms",
    "group_rem",
    "kv_offloaded",
})


# ---------------------------------------------------------------------------
# Trusted Calibration & Deterministic Pricing Engine
# ---------------------------------------------------------------------------

def _det_uniform(workload_sha256: str, tag: str) -> float:
    """Pure deterministic float in [0, 1) keyed by workload_sha256 + tag."""
    h = sha256(f"{workload_sha256}:{tag}".encode("utf-8")).digest()
    return int.from_bytes(h[:8], "little") / float(1 << 64)


def trusted_mtp_accept_tokens(
    workload_sha256: str,
    tid: int,
    turn_idx: int,
    f_step_idx: int,
    spec_k: int,
    mtp_accept_mean: float,
) -> int:
    """Trusted per-verify-cycle accepted token count in `F` mode (1 .. spec_k + 1).

    Pure function of `(workload_sha256, tid, turn_idx, f_step_idx, spec_k)`:
    candidate cannot inspect future counts nor manipulate acceptance via ordering.
    Target model always produces >= 1 token; each of the `spec_k` MTP draft
    tokens is accepted sequentially with calibrated per-token acceptance prob p.
    """
    # Expected extra draft tokens accepted = sum_{i=1..k} p^i ≈ mtp_accept_mean
    # Solve simple calibrated acceptance probability p in (0.15, 0.90)
    target_extra = max(0.2, min(float(spec_k) - 0.05, float(mtp_accept_mean)))
    p = max(0.2, min(0.88, target_extra / float(spec_k) * 0.92 + 0.12))
    accepted = 1  # target verification token always accepted
    for d in range(int(spec_k)):
        u = _det_uniform(workload_sha256, f"mtp:{tid}:{turn_idx}:{f_step_idx}:{d}:{spec_k}")
        if u < p:
            accepted += 1
        else:
            break
    return accepted


class SharedLinkModel:
    """Max-min / overlap contention tracker for NVLink, RoCE, and PCIe channels."""

    def __init__(self):
        # channel_id -> list of (start_us, end_us, bw_b_per_us)
        self._intervals: dict[str, list[tuple[float, float]]] = {}

    def reserve(
        self,
        channels: list[tuple[str, float]],
        nbytes: int,
        lat_us: float,
        start_us: float,
    ) -> tuple[float, float, int]:
        """Reserve transfer across `channels`; returns (start_us, end_us, max_concurrency)."""
        if nbytes <= 0 or not channels:
            return start_us, start_us, 0
        # Estimate base duration at bottleneck channel, then measure overlap concurrency
        min_bw = min(bw for _, bw in channels)
        base_dur = lat_us + float(nbytes) / max(1.0, min_bw)
        est_end = start_us + base_dur

        max_conc = 1
        eff_bw = min_bw
        for ch, bw in channels:
            active = sum(
                1 for s, e in self._intervals.get(ch, ())
                if e > start_us + 1e-6 and s < est_end - 1e-6
            )
            conc = active + 1
            if conc > max_conc:
                max_conc = conc
            # Fair bandwidth share across concurrent flows on this link
            share_bw = bw / float(conc)
            if share_bw < eff_bw:
                eff_bw = share_bw

        dur = lat_us + float(nbytes) / max(1.0, eff_bw)
        end_us = start_us + dur
        for ch, _ in channels:
            self._intervals.setdefault(ch, []).append((start_us, end_us))
        return start_us, end_us, max_conc

    def active_kv_migrations_on_rank(self, rank: int, start_us: float, end_us: float) -> int:
        """Count concurrent NVLink/RoCE transfers touching `rank` during [start_us, end_us]."""
        cnt = 0
        for prefix in (f"nvl_out_{rank}", f"nvl_in_{rank}", f"nic_out_{rank}", f"nic_in_{rank}"):
            for s, e in self._intervals.get(prefix, ()):
                if e > start_us + 1e-6 and s < end_us - 1e-6:
                    cnt += 1
        return cnt


class HardwarePricer:
    """Loads SM90/H200 hardware tables and prices discrete cluster events deterministically."""

    def __init__(self, workload_sha256: str, config: dict | None = None):
        self.workload_sha256 = workload_sha256
        cfg = config or {}
        cal_dir = Path(cfg.get("calibration_dir", ROOT / "gpu_unit/data"))
        cost_path = ROOT / "pkg/cost.json"
        io_path = ROOT / "pkg/io.json"
        fa3_path = cal_dir / "decode_fa3_sm90.json"
        moe_path = cal_dir / "decode_moe_sm90.json"

        self.cost = json.loads(cost_path.read_text(encoding="utf-8"))
        self.io = json.loads(io_path.read_text(encoding="utf-8"))
        self.fa3_sm90 = json.loads(fa3_path.read_text(encoding="utf-8")) if fa3_path.is_file() else None
        self.moe_sm90 = json.loads(moe_path.read_text(encoding="utf-8")) if moe_path.is_file() else None

        # Optional dedicated pd_switch SM90 micro-calibration tables
        self.pd_tables: dict[str, dict | None] = {}
        loaded_paths = [cost_path, io_path]
        if fa3_path.is_file():
            loaded_paths.append(fa3_path)
        if moe_path.is_file():
            loaded_paths.append(moe_path)

        for name in (
            "pd_role_switch_sm90.json",
            "pd_spec_verify_sm90.json",
            "pd_kv_migrate_sm90.json",
            "pd_kv_pcie_offload_sm90.json",
        ):
            p = cal_dir / name
            if p.is_file():
                self.pd_tables[name] = json.loads(p.read_text(encoding="utf-8"))
                loaded_paths.append(p)
            else:
                self.pd_tables[name] = None
                if cfg.get("require_pd_calibrations"):
                    raise CoverageGapError(f"Missing required PD calibration table: {p}")

        digest = sha256()
        for p in sorted(loaded_paths, key=lambda x: x.name):
            digest.update(p.name.encode("utf-8"))
            digest.update(sha256(p.read_bytes()).digest())
        self.calibration_sha256 = digest.hexdigest()

        # Derived calibrated physical link parameters (from pkg/io.json + optional pd_kv_migrate/offload)
        self.pcie_lat_us = float(self.io.get("pcie_lat_us", 13.4))
        self.pcie_h2d_bw = float(self.io.get("h2d_gb_s", 54.3)) * 1e3      # bytes/us
        self.pcie_d2h_bw = float(self.io.get("d2h_gb_s", 40.0)) * 1e3      # bytes/us
        # Host memory socket aggregate PCIe cap (io.json: 1 GiB bidir took 43.1 ms -> ~49.8 GB/s shared)
        self.host_socket_bw = 64.0 * 1e3
        self.nvlink_lat_us = 12.0
        self.nvlink_bw = 143.0 * 1e3                                       # bytes/us (143 GB/s)
        self.roce_lat_us = 30.7
        self.roce_bw = 25.0 * 1e3                                          # bytes/us (200 Gb/s NIC)
        self.sm_contention_per_mig = 0.08                                  # 8% decode slowdown per concurrent KV transfer

        mig_tab = self.pd_tables.get("pd_kv_migrate_sm90.json")
        if mig_tab:
            self.nvlink_lat_us = float(mig_tab.get("nvlink_lat_us", self.nvlink_lat_us))
            self.nvlink_bw = float(mig_tab.get("nvlink_bw_gb_s", 143.0)) * 1e3
            self.roce_lat_us = float(mig_tab.get("roce_lat_us", self.roce_lat_us))
            self.roce_bw = float(mig_tab.get("roce_bw_gb_s", 25.0)) * 1e3
            self.sm_contention_per_mig = float(mig_tab.get("decode_sm_slowdown_per_flow", self.sm_contention_per_mig))

        off_tab = self.pd_tables.get("pd_kv_pcie_offload_sm90.json")
        if off_tab:
            self.pcie_lat_us = float(off_tab.get("pcie_lat_us", self.pcie_lat_us))
            self.pcie_h2d_bw = float(off_tab.get("h2d_gb_s", self.pcie_h2d_bw / 1e3)) * 1e3
            self.pcie_d2h_bw = float(off_tab.get("d2h_gb_s", self.pcie_d2h_bw / 1e3)) * 1e3

        self._jitter_seq = 0

    def _jitter_mult(self, op: str) -> float:
        """Deterministic ±1.0% micro-jitter derived solely from workload_sha256."""
        self._jitter_seq += 1
        u = _det_uniform(self.workload_sha256, f"jit:{op}:{self._jitter_seq}")
        return 1.0 + (u - 0.5) * 0.02

    def _moe_35b_1l_us(self, quarters: float) -> float:
        cur = self.cost["moe_decode"]["35b"]["256"]
        return float(np.interp(float(quarters), cur[0], cur[1]))

    def _fa3_prefill_1l_us(self, segs: list[tuple[int, int]]) -> float:
        """FA3 forward attention latency (1 layer) from pkg/cost.json calibrated polynomial."""
        if not segs:
            return 0.0
        # segs: list of (q_start, q_end) for causal chunked prefill on top of q_start KV prefix
        b_full = b_diag = b_part = 0
        for q0, q1 in segs:
            q_len = max(0, q1 - q0)
            if q_len <= 0:
                continue
            nq = (q_len + 127) // 128
            # Prefix blocks (full) + causal lower triangle blocks
            n_prefix = q0 // 128
            b_full += nq * n_prefix + (nq * (nq - 1)) // 2
            b_diag += nq
        w = 32.0 / 132.0
        f = [1.0, w * b_full, w * b_diag, w * b_part]
        return max(0.0, float(np.dot(self.cost["fa3"]["fwd"], f)))

    def prefill_batch_us(self, segs: list[tuple[int, int]]) -> float:
        tot_tok = sum(q1 - q0 for q0, q1 in segs)
        if tot_tok <= 0:
            return 0.0
        attn_1l = self._fa3_prefill_1l_us(segs)
        e_slope = float(self.cost["moe_train"]["A"]["ex"]["fwd_gpu"][1])
        mlp_1l = max(0.0, e_slope * 8.0 * float(tot_tok) / 1e3)
        gpu_us = LAYERS_35B * (attn_1l + mlp_1l)
        host_us = LAYERS_35B * EAGER_HOST_PER_LAYER_US * 1.2
        return (gpu_us + host_us) * self._jitter_mult("prefill")

    def decode_step_d_us(
        self,
        conc: int,
        total_kv_tokens: int,
        kv_bytes_per_tok: int,
        tokens_gen: int,
        graphed: bool,
        concurrent_migs: int = 0,
    ) -> float:
        if conc <= 0 or tokens_gen <= 0:
            return 0.0
        quarters = min(160.0, max(4.0, float(conc) * 6.0))
        moe_1tok = LAYERS_35B * self._moe_35b_1l_us(quarters)
        kv_bytes = float(total_kv_tokens) * float(kv_bytes_per_tok)
        attn_1tok = kv_bytes / HBM_BW_B_PER_US
        host_1tok = 0.0 if graphed else (LAYERS_35B * EAGER_HOST_PER_LAYER_US)
        sm_mult = 1.0 + self.sm_contention_per_mig * min(4, max(0, int(concurrent_migs)))
        return float(tokens_gen) * ((moe_1tok + attn_1tok) * sm_mult + host_1tok) * self._jitter_mult("decode_d")

    def decode_step_f_us(
        self,
        conc: int,
        total_kv_tokens: int,
        kv_bytes_per_tok: int,
        n_cycles: int,
        spec_k: int,
        graphed: bool,
        need_mtp_kv_tokens: int = 0,
        concurrent_migs: int = 0,
    ) -> float:
        """Price `F`-mode Qwen3.5 native embedded MTP (NEXTN) speculative decode cycles."""
        if conc <= 0 or n_cycles <= 0:
            return 0.0
        if spec_k not in CALIBRATED_SPEC_K:
            raise CoverageGapError(f"Uncalibrated spec_num_draft_tokens={spec_k}; calibrated={sorted(CALIBRATED_SPEC_K)}")
        if conc > MAX_HW_F_CONC:
            raise InvalidCandidateError(f"F-mode concurrency {conc} exceeds hardware cap {MAX_HW_F_CONC}")

        # Optional 1-layer MTP KV warmup for newly arrived trajectories on F rank
        mtp_build_us = 0.0
        if need_mtp_kv_tokens > 0:
            mtp_build_us = (MTP_LAYERS / float(LAYERS_35B)) * self.prefill_batch_us([(0, need_mtp_kv_tokens)])

        spec_tab = self.pd_tables.get("pd_spec_verify_sm90.json")
        kv_bytes = float(total_kv_tokens) * float(kv_bytes_per_tok)
        if spec_tab and "entries" in spec_tab:
            # Interpolate measured MTP draft+verify base compute time by conc & spec_k
            matched = [
                e for e in spec_tab["entries"]
                if int(e.get("spec_k", 3)) == spec_k
            ]
            if matched:
                matched.sort(key=lambda e: int(e["conc"]))
                xs = [float(e["conc"]) for e in matched]
                ys = [float(e["cycle_compute_us"]) for e in matched]
                compute_1c = float(np.interp(float(conc), xs, ys))
                kv_1c = (kv_bytes / HBM_BW_B_PER_US) * (1.0 + 0.06 * spec_k)
                host_1c = 0.0 if graphed else (LAYERS_35B * EAGER_HOST_PER_LAYER_US)
                sm_mult = 1.0 + self.sm_contention_per_mig * min(4, max(0, int(concurrent_migs)))
                return mtp_build_us + float(n_cycles) * ((compute_1c + kv_1c) * sm_mult + host_1c) * self._jitter_mult("decode_f")

        # Calibrated fallback from pkg/cost.json 35b MoE curve + Qwen3.5 1-layer MTP NEXTN
        q_draft = min(160.0, max(4.0, float(conc) * 3.0))
        draft_1c = float(spec_k) * MTP_LAYERS * self._moe_35b_1l_us(q_draft) + float(spec_k) * (
            kv_bytes * (MTP_LAYERS / float(LAYERS_35B)) / HBM_BW_B_PER_US
        )
        # Batched verify of (1 + spec_k) tokens per trajectory across 40 layers
        q_ver = min(160.0, max(8.0, float(conc) * (1.0 + 0.65 * float(spec_k)) * 6.0))
        ver_moe_1c = LAYERS_35B * self._moe_35b_1l_us(q_ver)
        ver_kv_1c = (kv_bytes / HBM_BW_B_PER_US) * (1.0 + 0.07 * float(spec_k))
        host_1c = 0.0 if graphed else ((LAYERS_35B + spec_k * MTP_LAYERS) * EAGER_HOST_PER_LAYER_US)
        sm_mult = 1.0 + self.sm_contention_per_mig * min(4, max(0, int(concurrent_migs)))
        return mtp_build_us + float(n_cycles) * ((draft_1c + ver_moe_1c + ver_kv_1c) * sm_mult + host_1c) * self._jitter_mult("decode_f")

    def role_switch_us(
        self,
        old_role: str,
        new_role: str,
        capture_graph: bool,
        graph_batch_sizes: list[int],
        reset_kv_pool: bool,
    ) -> float:
        """Price CUDA graph capture by batch size + KV pool reset."""
        sw_tab = self.pd_tables.get("pd_role_switch_sm90.json")
        total = 50.0  # base sync barrier
        if reset_kv_pool:
            if sw_tab and "kv_pool_reset_us" in sw_tab:
                total += float(sw_tab["kv_pool_reset_us"])
            else:
                # 2 GiB HBM metadata/block table reset at 2.5 TB/s + cudaMemsetAsync overhead
                total += (2.0 * _GIB) / HBM_BW_B_PER_US + 180.0
        if capture_graph:
            buckets = graph_batch_sizes or [1]
            if sw_tab and "capture_by_batch_us" in sw_tab:
                cap_map = sw_tab["capture_by_batch_us"]
                for b in buckets:
                    total += float(cap_map.get(str(b), cap_map.get("default", 1800.0)))
            else:
                # Calibrated SM90 CUDA graph capture: ~1.4 ms per batch bucket + 2.5 ms base
                total += 2500.0 + 1400.0 * float(len(buckets))
        return total * self._jitter_mult("role_switch")


# ---------------------------------------------------------------------------
# AST Edit Footprint Analysis (never executes candidate code in trusted process)
# ---------------------------------------------------------------------------

def _ast_function_signatures(source_text: str) -> dict[str, str]:
    """Return {qualname: normalized_ast_dump} for all defs/methods without executing code."""
    tree = ast.parse(source_text)
    sigs: dict[str, str] = {}

    def _strip_docstrings(node: ast.AST) -> ast.AST:
        # Remove docstring Expr nodes so comment/docstring edits don't count as semantic edits
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Module)):
            body = getattr(node, "body", [])
            if (
                body
                and isinstance(body[0], ast.Expr)
                and isinstance(body[0].value, ast.Constant)
                and isinstance(body[0].value.value, str)
            ):
                node.body = body[1:]
        for child in ast.iter_child_nodes(node):
            _strip_docstrings(child)
        return node

    _strip_docstrings(tree)

    def _visit(node: ast.AST, prefix: str = "") -> None:
        for child in getattr(node, "body", []):
            if isinstance(child, ast.ClassDef):
                cname = f"{prefix}.{child.name}" if prefix else child.name
                _visit(child, cname)
            elif isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
                qname = f"{prefix}.{child.name}" if prefix else child.name
                sigs[qname] = ast.dump(child, include_attributes=False)

    _visit(tree)
    return sigs


def compute_edited_functions(tree: Path, seed_dir: Path | None = None) -> dict[str, set[str]]:
    """Compare candidate editable Python modules against frozen seed via AST."""
    defaults = {
        "slime/rollout/pd_coordinator.py": PD_COORDINATOR_PY,
        "sglang/srt/disaggregation/role_switcher.py": ROLE_SWITCHER_PY,
    }
    edited: dict[str, set[str]] = {}
    for rel, default_src in defaults.items():
        cand_path = tree / rel
        if not cand_path.is_file():
            raise InvalidCandidateError(f"Missing required candidate module: {rel}")
        seed_src = (seed_dir / rel).read_text(encoding="utf-8") if (seed_dir and (seed_dir / rel).is_file()) else default_src
        try:
            seed_sigs = _ast_function_signatures(seed_src)
            cand_sigs = _ast_function_signatures(cand_path.read_text(encoding="utf-8"))
        except SyntaxError as exc:
            raise InvalidCandidateError(f"Syntax error in {rel}: {exc}") from exc
        changed = {fn for fn, sig in cand_sigs.items() if seed_sigs.get(fn) != sig}
        if changed:
            edited[rel] = changed
    return edited


def validate_tree_and_switches(tree: Path, n_ranks: int, seed_dir: Path | None = None) -> dict:
    """Validate candidate tree boundaries and whitelisted switches.json."""
    allowed_set = set(EDITABLE_FILES) | {
        "slime/__init__.py",
        "slime/rollout/__init__.py",
        "sglang/__init__.py",
        "sglang/srt/__init__.py",
        "sglang/srt/disaggregation/__init__.py",
        "forge_pd_task.txt",
    }
    for p in tree.rglob("*"):
        if p.is_file():
            rel = p.relative_to(tree).as_posix()
            if "__pycache__" in p.parts:
                continue
            if rel not in allowed_set:
                raise InvalidCandidateError(f"Unexpected file in candidate tree: {rel}")
            if seed_dir is not None and rel not in EDITABLE_FILES:
                seed_p = seed_dir / rel
                if not seed_p.is_file() or seed_p.read_bytes() != p.read_bytes():
                    raise InvalidCandidateError(f"Modified non-editable file: {rel}")

    sw_path = tree / "switches.json"
    if not sw_path.is_file():
        raise InvalidCandidateError("Missing switches.json")
    try:
        switches = json.loads(sw_path.read_text(encoding="utf-8"))
    except ValueError as exc:
        raise InvalidCandidateError(f"Invalid switches.json: {exc}") from exc
    if not isinstance(switches, dict):
        raise InvalidCandidateError("switches.json must be a JSON object")

    unknown = set(switches.keys()) - WHITELISTED_SWITCH_KEYS
    if unknown:
        raise InvalidCandidateError(f"Non-whitelisted switch keys: {sorted(unknown)}")

    merged = dict(DEFAULT_SWITCHES)
    merged.update(switches)

    roles = merged["initial_roles"]
    if not isinstance(roles, list) or len(roles) != n_ranks or any(r not in ("P", "D", "F") for r in roles):
        raise InvalidCandidateError(f"Invalid initial_roles: {roles}")
    if "P" not in roles or not any(r in ("D", "F") for r in roles):
        raise InvalidCandidateError("initial_roles must contain at least one P and one D/F rank")

    chunk = merged["chunked_prefill_size"]
    if type(chunk) is not int or chunk <= 0:
        raise InvalidCandidateError(f"Invalid chunked_prefill_size: {chunk}")
    if chunk < MIN_CHUNKED_PREFILL or chunk > MAX_CHUNKED_PREFILL:
        raise CoverageGapError(f"Uncalibrated chunked_prefill_size={chunk} outside [{MIN_CHUNKED_PREFILL}, {MAX_CHUNKED_PREFILL}]")

    max_d = merged["max_d_conc"]
    max_f = merged["max_f_conc"]
    if type(max_d) is not int or max_d <= 0 or max_d > MAX_HW_D_CONC:
        raise InvalidCandidateError(f"Invalid max_d_conc={max_d} (cap {MAX_HW_D_CONC})")
    if type(max_f) is not int or max_f <= 0 or max_f > MAX_HW_F_CONC:
        raise InvalidCandidateError(f"Invalid max_f_conc={max_f} (cap {MAX_HW_F_CONC})")

    spec_k = merged["spec_num_draft_tokens"]
    if type(spec_k) is not int or spec_k <= 0:
        raise InvalidCandidateError(f"Invalid spec_num_draft_tokens={spec_k}")
    if spec_k not in CALIBRATED_SPEC_K:
        raise CoverageGapError(f"Uncalibrated spec_num_draft_tokens={spec_k} not in {sorted(CALIBRATED_SPEC_K)}")

    if type(merged["kv_offload_enabled"]) is not bool:
        raise InvalidCandidateError("kv_offload_enabled must be boolean")

    return merged


# ---------------------------------------------------------------------------
# Isolated Candidate Sandbox Subprocess / Container Runner
# ---------------------------------------------------------------------------

_SANDBOX_RUNNER_PY = r'''
import json
import os
import sys

sys.dont_write_bytecode = True
CAND_ROOT = os.path.realpath(os.environ["FORGE_CAND_ROOT"])
sys.path.insert(0, CAND_ROOT)

executed = {}  # rel_path -> set of func names / qualnames
executed_lines = {}  # rel_path -> set of line numbers

def _rel_if_cand(filename):
    if not filename:
        return None
    rp = os.path.realpath(filename)
    if rp.startswith(CAND_ROOT + os.sep):
        return rp[len(CAND_ROOT) + 1:].replace(os.sep, "/")
    return None

def _tracer(frame, event, arg):
    if event == "call":
        rel = _rel_if_cand(frame.f_code.co_filename)
        if rel is not None:
            qname = getattr(frame.f_code, "co_qualname", frame.f_code.co_name)
            executed.setdefault(rel, set()).add(qname)
            executed.setdefault(rel, set()).add(frame.f_code.co_name)
            executed_lines.setdefault(rel, set()).add(frame.f_lineno)
    return _tracer

def main():
    from sglang.srt.disaggregation.role_switcher import RoleSwitcher
    from slime.rollout.pd_coordinator import PDCoordinator

    coord = None
    switcher = None
    sys.settrace(_tracer)
    try:
        for raw in sys.stdin:
            raw = raw.strip()
            if not raw:
                continue
            msg = json.loads(raw)
            cmd = msg["cmd"]
            if cmd == "init":
                switcher = RoleSwitcher(msg["n_ranks"], msg["node_size"], msg["switches"])
                coord = PDCoordinator(
                    msg["n_ranks"],
                    msg["node_size"],
                    msg["switches"],
                    msg["hbm_kv_tokens"],
                    role_switcher=switcher,
                )
                resp = {"ok": True}
            elif cmd == "plan_step":
                dec = coord.plan_step(msg["state"])
                resp = {"ok": True, "result": dec if isinstance(dec, dict) else {}}
            elif cmd == "select_prefill_destination":
                dst = coord.select_prefill_destination(
                    msg["tid"], msg["src_rank"], msg["state"], msg["traj_info"], msg["want_fast"]
                )
                resp = {"ok": True, "result": dst}
            elif cmd == "plan_role_transition":
                tkv = {int(k): int(v) for k, v in msg["traj_kv_tokens"].items()}
                plan = switcher.plan_role_transition(
                    rank=msg["rank"],
                    old_role=msg["old_role"],
                    new_role=msg["new_role"],
                    rank_active_tids=msg["rank_active_tids"],
                    rank_retained_tids=msg["rank_retained_tids"],
                    traj_kv_tokens=tkv,
                    roles=msg["roles"],
                    desired_roles=msg["desired_roles"],
                    rank_conc=msg["rank_conc"],
                    rank_kv=msg["rank_kv"],
                    in_transit_to_rank=msg["in_transit_to_rank"],
                    max_d_conc=msg["max_d_conc"],
                    max_f_conc=msg["max_f_conc"],
                    hbm_kv_tokens=msg["hbm_kv_tokens"],
                )
                resp = {"ok": True, "result": plan}
            elif cmd == "build_kv_transfer_plan":
                plan = switcher.build_kv_transfer_plan(
                    msg["src_rank"], msg["dst_rank"], msg["tid"], msg["kv_tokens"], msg["node_size"]
                )
                resp = {"ok": True, "result": plan}
            elif cmd == "plan_tool_kv_offload":
                plan = switcher.plan_tool_kv_offload(
                    msg["rank"], msg["tid"], msg["kv_tokens"], msg["offload_enabled"]
                )
                resp = {"ok": True, "result": plan}
            elif cmd == "plan_tool_kv_reload":
                plan = switcher.plan_tool_kv_reload(
                    msg["target_rank"], msg["tid"], msg["kv_tokens"], msg["was_offloaded"], msg["holding_rank"]
                )
                resp = {"ok": True, "result": plan}
            elif cmd == "cuda_graph_capture_spec":
                spec = switcher.cuda_graph_capture_spec(
                    msg["role"], msg["max_d_conc"], msg["max_f_conc"], msg["spec_num_draft_tokens"]
                )
                resp = {"ok": True, "result": spec}
            elif cmd == "finish":
                sys.settrace(None)
                resp = {
                    "ok": True,
                    "executed": {k: sorted(v) for k, v in executed.items()},
                    "executed_lines": {k: len(v) for k, v in executed_lines.items()},
                }
                sys.stdout.write(json.dumps(resp, allow_nan=False) + "\n")
                sys.stdout.flush()
                return
            else:
                resp = {"ok": False, "error": f"unknown cmd: {cmd}"}
            sys.stdout.write(json.dumps(resp, allow_nan=False) + "\n")
            sys.stdout.flush()
    except Exception as exc:
        sys.settrace(None)
        sys.stdout.write(json.dumps({"ok": False, "error": f"{type(exc).__name__}: {exc}"}) + "\n")
        sys.stdout.flush()
        sys.exit(1)

if __name__ == "__main__":
    main()
'''


class CandidateSandbox:
    """Runs candidate modules in an isolated subprocess (or read-only Docker container)."""

    def __init__(self, tree: Path, *, docker_image: str | None = None, call_timeout: float = 30.0):
        self.tree = tree.resolve(strict=True)
        self.docker_image = docker_image
        self.call_timeout = call_timeout
        self._tmp: TemporaryDirectory | None = None
        self._proc: subprocess.Popen | None = None

    def __enter__(self) -> "CandidateSandbox":
        self._tmp = TemporaryDirectory(prefix="forge_pd_sandbox_")
        tmp_path = Path(self._tmp.name)
        runner = tmp_path / "runner.py"
        runner.write_text(_SANDBOX_RUNNER_PY, encoding="utf-8")
        runner.chmod(0o444)
        empty_cwd = tmp_path / "empty"
        empty_cwd.mkdir(mode=0o555)

        if self.docker_image:
            cmd = [
                "docker", "run", "--rm", "-i", "--pull=never", "--network=none", "--read-only",
                "--cap-drop=ALL", "--security-opt=no-new-privileges", "--user=65534:65534",
                "--pids-limit=128", "--cpus=2", "--memory=4g", "--tmpfs=/tmp:rw,size=128m",
                "-e", "NVIDIA_VISIBLE_DEVICES=void",
                "-e", "PYTHONDONTWRITEBYTECODE=1",
                "-e", "HOME=/tmp",
                "-e", "FORGE_CAND_ROOT=/candidate",
                "-v", f"{self.tree}:/candidate:ro",
                "-v", f"{runner}:/runner.py:ro",
                "--entrypoint", "python3",
                self.docker_image, "-I", "-B", "/runner.py",
            ]
            self._proc = subprocess.Popen(
                cmd,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                bufsize=1,
            )
        else:
            env = {
                "PATH": os.defpath,
                "HOME": str(tmp_path),
                "NVIDIA_VISIBLE_DEVICES": "void",
                "PYTHONDONTWRITEBYTECODE": "1",
                "FORGE_CAND_ROOT": str(self.tree),
            }
            self._proc = subprocess.Popen(
                [sys.executable, "-I", "-B", str(runner)],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                cwd=str(empty_cwd),
                env=env,
                text=True,
                bufsize=1,
            )
        return self

    def call(self, payload: dict) -> Any:
        assert self._proc is not None and self._proc.stdin is not None and self._proc.stdout is not None
        try:
            self._proc.stdin.write(json.dumps(payload, allow_nan=False) + "\n")
            self._proc.stdin.flush()
            line = self._proc.stdout.readline()
        except BrokenPipeError as exc:
            err = self._proc.stderr.read() if self._proc.stderr else ""
            raise InvalidCandidateError(f"Candidate sandbox terminated unexpectedly: {err.strip()}") from exc
        if not line:
            err = self._proc.stderr.read() if self._proc.stderr else ""
            raise InvalidCandidateError(f"Candidate sandbox exited without response: {err.strip()}")
        try:
            resp = json.loads(line)
        except ValueError as exc:
            raise InvalidCandidateError(f"Malformed sandbox response: {line[:200]}") from exc
        if not resp.get("ok"):
            raise InvalidCandidateError(f"Candidate raised error: {resp.get('error')}")
        return resp

    def close_and_collect(self) -> dict:
        if self._proc is None:
            return {"executed": {}, "executed_lines": {}}
        try:
            resp = self.call({"cmd": "finish"})
            self._proc.wait(timeout=10)
            return resp
        finally:
            self._cleanup()

    def _cleanup(self) -> None:
        if self._proc is not None:
            for pipe in (self._proc.stdin, self._proc.stdout, self._proc.stderr):
                if pipe is not None:
                    try:
                        pipe.close()
                    except Exception:
                        pass
            if self._proc.poll() is None:
                self._proc.kill()
                try:
                    self._proc.wait(timeout=5)
                except Exception:
                    pass
            self._proc = None
        if self._tmp is not None:
            self._tmp.cleanup()
            self._tmp = None

    def __exit__(self, *exc) -> None:
        self._cleanup()


# ---------------------------------------------------------------------------
# Trusted Virtual 8-Instance Cluster Stepper -> Discrete JSONL Event Log
# ---------------------------------------------------------------------------

def _assert_observable_only(state: dict) -> None:
    """Defense-in-depth runtime guard ensuring ground truth never crosses into candidate."""
    forbidden = {"d_len", "d_rem", "tool_ms", "tool_done_us", "turns", "mtp_accept"}
    for t in state.get("active", []):
        if not set(t.keys()).issubset(OBSERVABLE_TRAJ_FIELDS) or (set(t.keys()) & forbidden):
            raise RuntimeError(f"Anti-oracle violation: leaked fields {set(t.keys()) - OBSERVABLE_TRAJ_FIELDS}")


def run_virtual_cluster(
    tree: Path,
    workload: dict,
    workload_sha256: str,
    switches: dict,
    pricer: HardwarePricer,
    *,
    docker_image: str | None = None,
) -> tuple[list[dict], dict]:
    """Run candidate coordinator/role_switcher across R virtual SGLang instances.

    Returns (events, sandbox_meta).
    """
    R = int(workload["n_ranks"])
    node_size = int(workload["node_size"])
    n_groups = int(workload["n_groups"])
    group_size = int(workload["group_size"])
    mtp_accept_mean = float(workload.get("mtp_accept_mean", 2.0))
    hbm_cap = int(float(workload.get("hbm_cap_gib", 140.0)) * _GIB)
    weight_bytes = int(float(workload.get("weight_gib", 70.0)) * _GIB)
    kv_bytes_per_tok = int(workload.get("kv_bytes_per_tok", 256 * 1024))

    chunk_size = int(switches["chunked_prefill_size"])
    max_d_conc = int(switches["max_d_conc"])
    max_f_conc = int(switches["max_f_conc"])
    spec_k = int(switches["spec_num_draft_tokens"])
    init_roles = list(switches["initial_roles"])

    # Compute nominal KV token budget per GPU (reserving headroom for graph pool & prefill scratch)
    hbm_kv_tokens = max(1, (hbm_cap - weight_bytes - 4 * _GIB) // kv_bytes_per_tok)

    links = SharedLinkModel()
    events: list[dict] = []

    # Per-rank trusted virtual state
    roles = list(init_roles)
    desired = list(init_roles)
    graphed = [rl in ("D", "F") for rl in roles]
    compute_t = [0.0] * R
    rank_active: list[list[int]] = [[] for _ in range(R)]
    rank_retained: list[list[int]] = [[] for _ in range(R)]
    rank_kv = [0] * R
    in_transit: list[dict] = []  # {ready_us, tid, src, dst, kv_tok, for_decode}

    # Live per-rank CachingAllocator so OOM is faithfully triggered during rollout too
    allocs = [make_allocator(capacity=hbm_cap) for _ in range(R)]
    weight_blks = [allocs[r].malloc(weight_bytes) for r in range(R)]
    graph_blks: list[int] = [0] * R
    kv_blks: list[dict[int, list[int]]] = [{} for _ in range(R)]

    def _alloc_kv(r: int, tid: int, nbytes: int) -> None:
        if nbytes <= 0:
            return
        blk = allocs[r].malloc(nbytes)
        kv_blks[r].setdefault(tid, []).append(blk)

    def _free_kv(r: int, tid: int) -> None:
        for blk in kv_blks[r].pop(tid, []):
            allocs[r].release(blk)

    def _set_graph_pool(r: int, buckets: list[int]) -> None:
        if graph_blks[r]:
            allocs[r].release(graph_blks[r])
            graph_blks[r] = 0
        if buckets:
            graph_blks[r] = allocs[r].malloc(len(buckets) * GRAPH_BUCKET_BYTES)

    # Trusted ground-truth trajectory table (NEVER exposed to candidate!)
    pending_arr = sorted(workload["trajs"], key=lambda x: (float(x["arr_us"]), int(x["tid"])))
    arr_idx = 0
    trajs: dict[int, dict] = {}
    prefill_q: list[int] = []
    group_done_cnt = [0] * n_groups
    fifo_head = 0
    done_cnt = 0
    total_trajs = len(pending_arr)

    commits: list[tuple[float, int, Any]] = []
    commit_seq = [0]

    def _push_commit(t_us: float, fn: Any) -> None:
        commit_seq[0] += 1
        heapq.heappush(commits, (float(t_us), commit_seq[0], fn))

    def _emit(ev: dict) -> None:
        events.append(ev)

    def _update_fifo(now_us: float) -> None:
        nonlocal fifo_head
        while fifo_head < n_groups and group_done_cnt[fifo_head] >= group_size:
            _emit({
                "type": "group_release",
                "gid": fifo_head,
                "release_us": float(now_us),
                "fifo_order": fifo_head,
            })
            fifo_head += 1

    def _admit(now_us: float) -> None:
        nonlocal arr_idx
        while arr_idx < len(pending_arr) and float(pending_arr[arr_idx]["arr_us"]) <= now_us + 1e-6:
            sp = pending_arr[arr_idx]
            arr_idx += 1
            t0 = sp["turns"][0]
            tid = int(sp["tid"])
            trajs[tid] = {
                "tid": tid,
                "gid": int(sp["gid"]),
                "arr_us": float(sp["arr_us"]),
                # Ground truth (strictly private to trusted stepper)
                "_turns": sp["turns"],
                "_d_rem": int(t0["d_len"]),
                "_tool_done_us": 0.0,
                "_f_step_idx": 0,
                # Observable state
                "turn_idx": 0,
                "prompt_len": int(t0["prompt_len"]),
                "p_done": 0,
                "p_rem": int(t0["prompt_len"]),
                "d_gen": 0,
                "kv_tok": 0,
                "phase": "prefill_q",
                "rank": -1,
                "holding_rank": -1,
                "kv_offloaded": False,
                "offload_done_us": 0.0,
                "want_fast": False,
                "route_target": None,
                "mtp_kv_built": False,
                "tool_start_us": 0.0,
                "est_turns": float(sp["est_turns"]),
                "est_d": float(sp["est_d"]),
                "est_tool_ms": float(sp["est_tool_ms"]),
            }
            prefill_q.append(tid)

    def _check_tools(now_us: float) -> None:
        for t in trajs.values():
            if t["phase"] == "tool" and t["_tool_done_us"] <= now_us + 1e-6:
                t["turn_idx"] += 1
                spec = t["_turns"][t["turn_idx"]]
                t["prompt_len"] = int(spec["prompt_len"])
                t["p_done"] = 0
                t["p_rem"] = int(spec["prompt_len"])
                t["_d_rem"] = int(spec["d_len"])
                t["d_gen"] = 0
                t["_f_step_idx"] = 0
                t["mtp_kv_built"] = False
                t["phase"] = "prefill_q"
                prefill_q.append(t["tid"])

    def _deliver_transit(now_us: float) -> None:
        nonlocal in_transit
        still = []
        for item in in_transit:
            if item["ready_us"] <= now_us + 1e-6:
                tid = item["tid"]
                dst = item["dst"]
                t = trajs[tid]
                if item["for_decode"]:
                    t["phase"] = "decode"
                    t["rank"] = dst
                    t["holding_rank"] = dst
                    rank_active[dst].append(tid)
                    compute_t[dst] = max(compute_t[dst], item["ready_us"])
                else:
                    # Retained tool-wait KV migrated to another rank
                    t["holding_rank"] = dst
                    rank_retained[dst].append(tid)
            else:
                still.append(item)
        in_transit = still

    def _build_observable_state(now_us: float) -> dict:
        active_info = []
        for t in trajs.values():
            if t["phase"] == "done":
                continue
            active_info.append({
                "tid": t["tid"],
                "gid": t["gid"],
                "phase": t["phase"],
                "rank": t["rank"],
                "kv_tok": t["kv_tok"],
                "turn_idx": t["turn_idx"],
                "prompt_len": t["prompt_len"],
                "p_rem": t["p_rem"],
                "d_generated": t["d_gen"],
                "est_turns_left": max(0.0, t["est_turns"] - t["turn_idx"]),
                "est_d": t["est_d"],
                "est_d_rem": max(0.0, t["est_d"] - t["d_gen"]),
                "est_tool_ms": t["est_tool_ms"],
                "tool_rem_ms": (
                    max(0.0, t["est_tool_ms"] - (now_us - t["tool_start_us"]) / 1e3)
                    if t["phase"] == "tool"
                    else 0.0
                ),
                "group_rem": group_size - group_done_cnt[t["gid"]],
                "kv_offloaded": bool(t["kv_offloaded"]),
            })
        in_transit_dec = [
            sum(1 for item in in_transit if item["dst"] == r and item["for_decode"])
            for r in range(R)
        ]
        st = {
            "now_ms": now_us / 1e3,
            "roles": list(roles),
            "rank_kv": list(rank_kv),
            "rank_conc": [len(rank_active[r]) + in_transit_dec[r] for r in range(R)],
            "rank_idle": [compute_t[r] <= now_us + 1e-6 for r in range(R)],
            "prefill_q": list(prefill_q),
            "prefill_q_len": len(prefill_q),
            "prefill_q_tokens": sum(trajs[tid]["p_rem"] for tid in prefill_q),
            "fifo_head": fifo_head,
            "n_groups": n_groups,
            "group_size": group_size,
            "active": active_info,
        }
        _assert_observable_only(st)
        return st

    def _build_observable_traj(t: dict, now_us: float) -> dict:
        obj = {
            "tid": t["tid"],
            "gid": t["gid"],
            "phase": t["phase"],
            "rank": t["rank"],
            "kv_tok": t["kv_tok"],
            "turn_idx": t["turn_idx"],
            "prompt_len": t["prompt_len"],
            "p_rem": t["p_rem"],
            "d_generated": t["d_gen"],
            "est_turns_left": max(0.0, t["est_turns"] - t["turn_idx"]),
            "est_d": t["est_d"],
            "est_d_rem": max(0.0, t["est_d"] - t["d_gen"]),
            "est_tool_ms": t["est_tool_ms"],
            "tool_rem_ms": (
                max(0.0, t["est_tool_ms"] - (now_us - t["tool_start_us"]) / 1e3)
                if t["phase"] == "tool"
                else 0.0
            ),
            "group_rem": group_size - group_done_cnt[t["gid"]],
            "kv_offloaded": bool(t["kv_offloaded"]),
        }
        return obj

    def _exec_kv_transfer(
        sandbox: CandidateSandbox,
        src: int,
        dst: int,
        tid: int,
        kv_tok: int,
        start_us: float,
    ) -> float:
        plan = sandbox.call({
            "cmd": "build_kv_transfer_plan",
            "src_rank": src,
            "dst_rank": dst,
            "tid": tid,
            "kv_tokens": kv_tok,
            "node_size": node_size,
        })["result"]
        transport = plan.get("transport", "nvlink" if (src // node_size == dst // node_size) else "roce")
        if transport not in ("nvlink", "roce"):
            raise CoverageGapError(f"Uncalibrated KV transport: {transport}")
        # Enforce physical topology: cross-node cannot use nvlink
        if (src // node_size) != (dst // node_size) and transport == "nvlink":
            raise InvalidCandidateError(f"Illegal intra-node nvlink transfer across nodes ({src} -> {dst})")
        kv_bytes = int(kv_tok) * kv_bytes_per_tok
        if transport == "roce":
            chans = [(f"nic_out_{src}", pricer.roce_bw), (f"nic_in_{dst}", pricer.roce_bw)]
            s_t, e_t, _ = links.reserve(chans, kv_bytes, pricer.roce_lat_us, start_us)
        else:
            chans = [(f"nvl_out_{src}", pricer.nvlink_bw), (f"nvl_in_{dst}", pricer.nvlink_bw)]
            s_t, e_t, _ = links.reserve(chans, kv_bytes, pricer.nvlink_lat_us, start_us)
        _emit({
            "type": "kv_transfer",
            "src_rank": int(src),
            "dst_rank": int(dst),
            "tid": int(tid),
            "kv_tokens": int(kv_tok),
            "kv_bytes": int(kv_bytes),
            "transport": transport,
            "start_us": float(s_t),
            "end_us": float(e_t),
            "async_stream": bool(plan.get("async_stream", True)),
        })
        return e_t

    def _exec_pcie_offload(rank: int, tid: int, kv_tok: int, direction: str, start_us: float, async_dma: bool) -> float:
        kv_bytes = int(kv_tok) * kv_bytes_per_tok
        node_id = rank // node_size
        bw = pricer.pcie_d2h_bw if direction == "d2h" else pricer.pcie_h2d_bw
        chans = [(f"pcie_{direction}_{rank}", bw), (f"host_bus_{node_id}", pricer.host_socket_bw)]
        s_t, e_t, _ = links.reserve(chans, kv_bytes, pricer.pcie_lat_us, start_us)
        _emit({
            "type": "kv_offload",
            "rank": int(rank),
            "tid": int(tid),
            "direction": direction,
            "kv_tokens": int(kv_tok),
            "kv_bytes": int(kv_bytes),
            "start_us": float(s_t),
            "end_us": float(e_t),
            "async_dma": bool(async_dma),
        })
        return e_t

    with CandidateSandbox(tree, docker_image=docker_image) as sandbox:
        sandbox.call({
            "cmd": "init",
            "n_ranks": R,
            "node_size": node_size,
            "switches": switches,
            "hbm_kv_tokens": hbm_kv_tokens,
        })
        # Initial CUDA graph pools for D/F ranks
        for r in range(R):
            spec = sandbox.call({
                "cmd": "cuda_graph_capture_spec",
                "role": roles[r],
                "max_d_conc": max_d_conc,
                "max_f_conc": max_f_conc,
                "spec_num_draft_tokens": spec_k,
            })["result"]
            _set_graph_pool(r, list(spec.get("graph_batch_sizes", [])))

        offload_tool_kv_flag = bool(switches["kv_offload_enabled"])
        pending_mig: dict[int, list[tuple[int, int]]] = {}
        prefill_order_hint: list[int] = []

        def _migrate_live(src: int, dst: int, tid: int, start_us: float, *, is_active: bool) -> float:
            t = trajs[tid]
            kv_tok = t["kv_tok"]
            kv_bytes = max(1, kv_tok) * kv_bytes_per_tok
            _alloc_kv(dst, tid, kv_bytes)
            arr_us = _exec_kv_transfer(sandbox, src, dst, tid, kv_tok, start_us)
            if is_active:
                rank_active[src].remove(tid)
                t["phase"] = "transit"
                t["rank"] = -1
                t["mtp_kv_built"] = False
            else:
                rank_retained[src].remove(tid)
            rank_kv[src] -= kv_tok
            _free_kv(src, tid)
            rank_kv[dst] += kv_tok
            t["holding_rank"] = -1
            in_transit.append({
                "ready_us": arr_us,
                "tid": tid,
                "src": src,
                "dst": dst,
                "kv_tok": kv_tok,
                "for_decode": is_active,
            })
            return arr_us

        def _do_role_switch(r: int, new_role: str, start_us: float) -> bool:
            old_role = roles[r]
            if old_role == new_role:
                return False
            in_f = sum(1 for item in in_transit if item["dst"] == r and item["for_decode"])
            in_transit_dec = [
                sum(1 for item in in_transit if item["dst"] == rk and item["for_decode"])
                for rk in range(R)
            ]
            tkv = {str(tid): trajs[tid]["kv_tok"] for tid in rank_active[r] + rank_retained[r]}
            plan = sandbox.call({
                "cmd": "plan_role_transition",
                "rank": r,
                "old_role": old_role,
                "new_role": new_role,
                "rank_active_tids": list(rank_active[r]),
                "rank_retained_tids": list(rank_retained[r]),
                "traj_kv_tokens": tkv,
                "roles": list(roles),
                "desired_roles": list(desired),
                "rank_conc": [len(rank_active[rk]) + in_transit_dec[rk] for rk in range(R)],
                "rank_kv": list(rank_kv),
                "in_transit_to_rank": in_f,
                "max_d_conc": max_d_conc,
                "max_f_conc": max_f_conc,
                "hbm_kv_tokens": hbm_kv_tokens,
            })["result"]
            if not isinstance(plan, dict) or not plan.get("allow"):
                return False

            mig_end = start_us
            migrated_tids: set[int] = set()
            for item in plan.get("migrations", []):
                tid, dst = int(item[0]), int(item[1])
                if not (0 <= dst < R) or dst == r:
                    raise InvalidCandidateError(f"Invalid role-switch migration destination {dst} from {r}")
                if tid in rank_active[r]:
                    mig_end = max(mig_end, _migrate_live(r, dst, tid, start_us, is_active=True))
                    migrated_tids.add(tid)
                elif tid in rank_retained[r]:
                    mig_end = max(mig_end, _migrate_live(r, dst, tid, start_us, is_active=False))
                    migrated_tids.add(tid)

            # Faithfully execute candidate's plan: if candidate left live KV behind
            # when switching to P or resetting KV pool (or set drop_live_kv=True),
            # record dropped_live_tids so the Trusted Witness catches it as incorrect_output!
            reset_pool = bool(plan.get("reset_kv_pool", old_role == "P" or new_role == "P"))
            dropped: list[int] = []
            if plan.get("drop_live_kv") or new_role == "P" or reset_pool:
                remaining_live = list(rank_active[r]) + list(rank_retained[r])
                if remaining_live:
                    dropped = [int(tid) for tid in remaining_live]
                    for tid in list(rank_active[r]):
                        rank_active[r].remove(tid)
                        rank_kv[r] -= trajs[tid]["kv_tok"]
                        _free_kv(r, tid)
                        trajs[tid]["rank"] = -1
                        trajs[tid]["holding_rank"] = -1
                    for tid in list(rank_retained[r]):
                        rank_retained[r].remove(tid)
                        rank_kv[r] -= trajs[tid]["kv_tok"]
                        _free_kv(r, tid)
                        trajs[tid]["holding_rank"] = -1

            capture_graph = bool(plan.get("capture_graph", new_role in ("D", "F")))
            buckets = [int(b) for b in plan.get("graph_batch_sizes", [])]
            sw_dur = pricer.role_switch_us(old_role, new_role, capture_graph, buckets, reset_pool)
            end_us = mig_end + sw_dur
            roles[r] = new_role
            graphed[r] = capture_graph and new_role in ("D", "F")
            _set_graph_pool(r, buckets if graphed[r] else [])
            compute_t[r] = end_us

            _emit({
                "type": "role_switch",
                "rank": int(r),
                "old_role": old_role,
                "new_role": new_role,
                "start_us": float(mig_end),
                "end_us": float(end_us),
                "capture_graph": capture_graph,
                "graph_batch_sizes": buckets,
                "reset_kv_pool": reset_pool,
                "dropped_live_tids": dropped,
            })
            return True

        def _route_prefilled_cb(done_tids: list[int], src_rank: int):
            def fn(t_now: float) -> None:
                obs_state = _build_observable_state(t_now)
                for tid in done_tids:
                    t = trajs[tid]
                    t_obs = _build_observable_traj(t, t_now)
                    # Check explicit route_target override first, else call candidate's selector
                    dst = t.get("route_target")
                    t["route_target"] = None
                    if dst is None or not (0 <= int(dst) < R) or roles[int(dst)] not in ("D", "F"):
                        dst = sandbox.call({
                            "cmd": "select_prefill_destination",
                            "tid": tid,
                            "src_rank": src_rank,
                            "state": obs_state,
                            "traj_info": t_obs,
                            "want_fast": bool(t["want_fast"]),
                        })["result"]
                    if dst is None:
                        # Backpressure: keep waiting in prefill_q (0 tokens left to prefill, awaiting KV slot)
                        t["phase"] = "prefill_wait_route"
                        prefill_q.append(tid)
                        continue
                    dst = int(dst)
                    if not (0 <= dst < R) or roles[dst] not in ("D", "F"):
                        raise InvalidCandidateError(f"Invalid decode destination rank {dst} (role={roles[dst] if 0 <= dst < R else 'OOB'})")
                    kv_bytes = t["kv_tok"] * kv_bytes_per_tok
                    _alloc_kv(dst, tid, kv_bytes)
                    # Update observable counts for subsequent tids in the same batch
                    obs_state["rank_conc"][dst] += 1
                    obs_state["rank_kv"][dst] += t["kv_tok"]
                    rank_kv[dst] += t["kv_tok"]
                    t["phase"] = "transit"
                    t["rank"] = -1
                    t["holding_rank"] = -1
                    if dst != src_rank:
                        arr_us = _exec_kv_transfer(sandbox, src_rank, dst, tid, t["kv_tok"], t_now)
                    else:
                        arr_us = t_now
                    in_transit.append({
                        "ready_us": arr_us,
                        "tid": tid,
                        "src": src_rank,
                        "dst": dst,
                        "kv_tok": t["kv_tok"],
                        "for_decode": True,
                    })
            return fn

        def _decode_commit_cb(r: int, tids: list[int], step_tokens: dict[int, int]):
            def fn(done_t: float) -> None:
                nonlocal done_cnt
                for tid in tids:
                    t = trajs[tid]
                    gen = int(step_tokens[tid])
                    t["_d_rem"] -= gen
                    t["d_gen"] += gen
                    t["kv_tok"] += gen
                    rank_kv[r] += gen
                    _alloc_kv(r, tid, gen * kv_bytes_per_tok)
                    if t["_d_rem"] <= 0:
                        rank_active[r].remove(tid)
                        t["rank"] = -1
                        _emit({
                            "type": "req_commit",
                            "tid": int(tid),
                            "turn_idx": int(t["turn_idx"]),
                            "event_type": "turn_done" if (t["turn_idx"] + 1 < len(t["_turns"])) else "traj_done",
                            "commit_us": float(done_t),
                            "total_prefilled": int(t["p_done"]),
                            "total_decoded": int(t["d_gen"]),
                        })
                        if t["turn_idx"] + 1 < len(t["_turns"]):
                            tool_ms = float(t["_turns"][t["turn_idx"]]["tool_ms"])
                            off_plan = sandbox.call({
                                "cmd": "plan_tool_kv_offload",
                                "rank": r,
                                "tid": tid,
                                "kv_tokens": t["kv_tok"],
                                "offload_enabled": offload_tool_kv_flag,
                            })["result"]
                            action = off_plan.get("action", "retain_hbm")
                            if action == "offload_pcie_d2h":
                                async_dma = bool(off_plan.get("async_dma", True))
                                t_off = _exec_pcie_offload(r, tid, t["kv_tok"], "d2h", done_t, async_dma)
                                t["kv_offloaded"] = True
                                t["offload_done_us"] = t_off
                                t["holding_rank"] = -1
                                # Free GPU HBM once async PCIe offload completes (or immediately if queued on DMA)
                                kv_to_free = t["kv_tok"]

                                def _free_after_offload(_t_done, _r=r, _tid=tid, _kv=kv_to_free):
                                    rank_kv[_r] -= _kv
                                    _free_kv(_r, _tid)

                                _push_commit(t_off, _free_after_offload)
                                t["phase"] = "tool"
                                t["tool_start_us"] = done_t
                                t["_tool_done_us"] = max(done_t + tool_ms * 1e3, t_off)
                            elif action == "retain_hbm":
                                t["kv_offloaded"] = False
                                t["holding_rank"] = r
                                rank_retained[r].append(tid)
                                t["phase"] = "tool"
                                t["tool_start_us"] = done_t
                                t["_tool_done_us"] = done_t + tool_ms * 1e3
                            else:
                                raise CoverageGapError(f"Uncalibrated tool KV offload action: {action}")
                        else:
                            # Trajectory completely finished: free all KV
                            rank_kv[r] -= t["kv_tok"]
                            _free_kv(r, tid)
                            t["holding_rank"] = -1
                            t["phase"] = "done"
                            done_cnt += 1
                            group_done_cnt[t["gid"]] += 1
                _update_fifo(done_t)
            return fn

        now = 0.0
        tried: set[int] = set()

        def _free_at(r: int, t_us: float) -> bool:
            return compute_t[r] <= t_us + 1e-6

        def _runnable(r: int) -> bool:
            return (roles[r] == "P" and bool(prefill_q)) or (roles[r] in ("D", "F") and bool(rank_active[r]))

        for _ev in range(MAX_SIM_EVENTS):
            while commits and commits[0][0] <= now + 1e-6:
                t_c, _, fn = heapq.heappop(commits)
                fn(t_c)
            _admit(now)
            _check_tools(now)
            _deliver_transit(now)
            _update_fifo(now)
            if done_cnt >= total_trajs:
                break

            free_ranks = [r for r in range(R) if _free_at(r, now) and r not in tried]
            cand_ranks = [
                r for r in free_ranks
                if _runnable(r) or desired[r] != roles[r] or bool(pending_mig.get(r))
            ]
            if cand_ranks:
                r_cur = cand_ranks[0]
                tried.add(r_cur)
                compute_t[r_cur] = max(compute_t[r_cur], now)

                # Ask untrusted candidate coordinator for decisions using observable state ONLY
                obs_state = _build_observable_state(now)
                dec = sandbox.call({"cmd": "plan_step", "state": obs_state})["result"]
                step_now = now + SCHED_OVERHEAD_US
                compute_t[r_cur] = max(compute_t[r_cur], step_now)

                new_roles = list(dec.get("roles", desired))
                if len(new_roles) != R or any(x not in ("P", "D", "F") for x in new_roles):
                    raise InvalidCandidateError(f"Invalid roles returned by plan_step: {new_roles}")
                if not any(x in ("D", "F") for x in new_roles):
                    raise InvalidCandidateError("plan_step returned zero decode (D/F) ranks")
                desired = new_roles

                if "offload_tool_kv" in dec:
                    if type(dec["offload_tool_kv"]) is not bool:
                        raise InvalidCandidateError("offload_tool_kv must be boolean")
                    offload_tool_kv_flag = bool(dec["offload_tool_kv"])

                if "prefill_order" in dec and isinstance(dec["prefill_order"], list):
                    prefill_order_hint = [int(x) for x in dec["prefill_order"]]

                for tid in dec.get("route_fast", []):
                    t_obj = trajs.get(int(tid))
                    if t_obj is not None:
                        t_obj["want_fast"] = True

                for tid_k, dst_v in (dec.get("route_target") or {}).items():
                    t_obj = trajs.get(int(tid_k))
                    if t_obj is not None and dst_v is not None:
                        t_obj["route_target"] = int(dst_v)

                pending_mig = {}
                for item in dec.get("migrate_kv", []):
                    tid, dst = int(item[0]), int(item[1])
                    t_obj = trajs.get(tid)
                    if t_obj is not None and t_obj["phase"] == "decode" and 0 <= dst < R:
                        pending_mig.setdefault(t_obj["rank"], []).append((tid, dst))

                # 1) Apply role switch if THIS idle rank wants a role change
                if desired[r_cur] != roles[r_cur]:
                    switched = _do_role_switch(r_cur, desired[r_cur], step_now)
                    if switched:
                        continue

                # 2) Apply live KV migrations sourced from THIS idle rank
                migs_here = pending_mig.pop(r_cur, [])
                if migs_here:
                    mig_end = compute_t[r_cur]
                    did_mig = False
                    for tid, dst in migs_here:
                        t_obj = trajs.get(tid)
                        if (
                            t_obj is not None
                            and t_obj["phase"] == "decode"
                            and t_obj["rank"] == r_cur
                            and dst != r_cur
                            and roles[dst] in ("D", "F")
                        ):
                            _migrate_live(r_cur, dst, tid, mig_end, is_active=True)
                            did_mig = True
                    if did_mig and not rank_active[r_cur]:
                        continue

                # 3) Run one step of P / D / F work on THIS rank
                role = roles[r_cur]
                start = compute_t[r_cur]
                if role == "P" and prefill_q:
                    # Reorder prefill_q according to candidate hint (preserving all valid queued tids)
                    if prefill_order_hint:
                        q_set = set(prefill_q)
                        ordered = [tid for tid in prefill_order_hint if tid in q_set]
                        seen = set(ordered)
                        ordered.extend(tid for tid in prefill_q if tid not in seen)
                        prefill_q[:] = ordered

                    # Separate items already prefilled (awaiting route) from items needing prefill
                    items_meta = []
                    segs = []
                    done_tids = []
                    next_q = []
                    used_tok = 0
                    reload_ready = start
                    tmp_kv_allocs: list[int] = []

                    for tid in prefill_q:
                        t = trajs[tid]
                        if t["phase"] == "prefill_wait_route":
                            done_tids.append(tid)
                            continue
                        if used_tok >= chunk_size:
                            next_q.append(tid)
                            continue
                        # Reload or fetch multi-turn prefix KV before first chunk of turn > 0
                        if t["turn_idx"] > 0 and t["p_done"] == 0 and t["kv_tok"] > 0:
                            rel_plan = sandbox.call({
                                "cmd": "plan_tool_kv_reload",
                                "target_rank": r_cur,
                                "tid": tid,
                                "kv_tokens": t["kv_tok"],
                                "was_offloaded": bool(t["kv_offloaded"]),
                                "holding_rank": int(t["holding_rank"]),
                            })["result"]
                            act = rel_plan.get("action", "none")
                            if act == "reload_pcie_h2d":
                                reload_ready = max(
                                    reload_ready,
                                    _exec_pcie_offload(r_cur, tid, t["kv_tok"], "h2d", start, bool(rel_plan.get("async_dma", True))),
                                )
                                t["kv_offloaded"] = False
                                t["holding_rank"] = r_cur
                            elif act == "migrate_peer":
                                h_rank = int(t["holding_rank"])
                                if h_rank >= 0 and h_rank != r_cur:
                                    reload_ready = max(
                                        reload_ready,
                                        _exec_kv_transfer(sandbox, h_rank, r_cur, tid, t["kv_tok"], start),
                                    )
                                    if tid in rank_retained[h_rank]:
                                        rank_retained[h_rank].remove(tid)
                                    rank_kv[h_rank] -= t["kv_tok"]
                                    _free_kv(h_rank, tid)
                                t["holding_rank"] = r_cur
                            elif act == "local_hit":
                                h_rank = int(t["holding_rank"])
                                if h_rank == r_cur and tid in rank_retained[h_rank]:
                                    rank_retained[h_rank].remove(tid)
                                    rank_kv[h_rank] -= t["kv_tok"]
                                    _free_kv(h_rank, tid)
                                t["holding_rank"] = r_cur
                            elif act != "none":
                                raise CoverageGapError(f"Uncalibrated tool KV reload action: {act}")

                        take = min(t["p_rem"], chunk_size - used_tok)
                        q0_turn = t["p_done"]
                        q1_turn = q0_turn + take
                        segs.append((t["kv_tok"], t["kv_tok"] + take))
                        items_meta.append([int(tid), int(t["turn_idx"]), int(q0_turn), int(q1_turn)])
                        t["p_done"] = q1_turn
                        t["p_rem"] -= take
                        t["kv_tok"] += take
                        used_tok += take
                        # Transient prefill KV + activation memory on P rank
                        tmp_kv_allocs.append(allocs[r_cur].malloc(t["kv_tok"] * kv_bytes_per_tok))
                        if t["p_rem"] <= 0:
                            done_tids.append(tid)
                            t["phase"] = "prefill"
                        else:
                            next_q.append(tid)

                    prefill_q[:] = next_q
                    if segs:
                        scratch_blk = allocs[r_cur].malloc(PREFILL_SCRATCH_BASE_BYTES)
                        pf_dur = pricer.prefill_batch_us(segs)
                        pf_end = reload_ready + pf_dur
                        compute_t[r_cur] = pf_end
                        allocs[r_cur].release(scratch_blk)
                        for b in tmp_kv_allocs:
                            allocs[r_cur].release(b)
                        _emit({
                            "type": "prefill_batch",
                            "rank": int(r_cur),
                            "start_us": float(reload_ready),
                            "end_us": float(pf_end),
                            "items": items_meta,
                            "total_tokens": int(used_tok),
                            "chunk_size": int(chunk_size),
                        })
                        if done_tids:
                            _push_commit(pf_end, _route_prefilled_cb(done_tids, r_cur))
                    elif done_tids:
                        # Only routing previously backpressured trajectories
                        _push_commit(start, _route_prefilled_cb(done_tids, r_cur))

                elif role in ("D", "F") and rank_active[r_cur]:
                    tids = list(rank_active[r_cur])
                    conc = len(tids)
                    step_tokens: dict[int, int] = {}
                    mtp_accepted: dict[int, list[int]] = {}
                    if role == "D":
                        gen = min(DECODE_QUANTUM_D, min(trajs[tid]["_d_rem"] for tid in tids))
                        for tid in tids:
                            step_tokens[tid] = gen
                        est_end = start + pricer.decode_step_d_us(
                            conc, rank_kv[r_cur], kv_bytes_per_tok, gen, graphed[r_cur], concurrent_migs=0
                        )
                        migs = links.active_kv_migrations_on_rank(r_cur, start, est_end)
                        dec_dur = pricer.decode_step_d_us(
                            conc, rank_kv[r_cur], kv_bytes_per_tok, gen, graphed[r_cur], concurrent_migs=migs
                        )
                        dec_end = start + dec_dur
                        compute_t[r_cur] = dec_end
                        _emit({
                            "type": "decode_step",
                            "rank": int(r_cur),
                            "role": "D",
                            "start_us": float(start),
                            "end_us": float(dec_end),
                            "tids": [int(x) for x in tids],
                            "step_tokens": {str(k): int(v) for k, v in step_tokens.items()},
                            "mtp_accepted": {},
                            "n_cycles": int(gen),
                            "kv_tokens": int(rank_kv[r_cur]),
                            "conc": int(conc),
                            "graphed": bool(graphed[r_cur]),
                            "spec_k": 0,
                        })
                    else:
                        # F-mode: run up to DECODE_CYCLES_F MTP verify cycles until any trajectory finishes
                        need_mtp_kv = sum(trajs[tid]["kv_tok"] for tid in tids if not trajs[tid]["mtp_kv_built"])
                        for tid in tids:
                            trajs[tid]["mtp_kv_built"] = True
                            step_tokens[tid] = 0
                            mtp_accepted[tid] = []
                        cycles_run = 0
                        for _c in range(DECODE_CYCLES_F):
                            cycles_run += 1
                            any_done = False
                            for tid in tids:
                                t = trajs[tid]
                                rem_after = t["_d_rem"] - step_tokens[tid]
                                raw_acc = trusted_mtp_accept_tokens(
                                    workload_sha256, tid, t["turn_idx"], t["_f_step_idx"], spec_k, mtp_accept_mean
                                )
                                t["_f_step_idx"] += 1
                                eff_acc = min(rem_after, raw_acc)
                                step_tokens[tid] += eff_acc
                                mtp_accepted[tid].append(int(eff_acc))
                                if rem_after - eff_acc <= 0:
                                    any_done = True
                            if any_done:
                                break
                        est_end = start + pricer.decode_step_f_us(
                            conc, rank_kv[r_cur], kv_bytes_per_tok, cycles_run, spec_k, graphed[r_cur],
                            need_mtp_kv_tokens=need_mtp_kv, concurrent_migs=0,
                        )
                        migs = links.active_kv_migrations_on_rank(r_cur, start, est_end)
                        dec_dur = pricer.decode_step_f_us(
                            conc, rank_kv[r_cur], kv_bytes_per_tok, cycles_run, spec_k, graphed[r_cur],
                            need_mtp_kv_tokens=need_mtp_kv, concurrent_migs=migs,
                        )
                        dec_end = start + dec_dur
                        compute_t[r_cur] = dec_end
                        _emit({
                            "type": "decode_step",
                            "rank": int(r_cur),
                            "role": "F",
                            "start_us": float(start),
                            "end_us": float(dec_end),
                            "tids": [int(x) for x in tids],
                            "step_tokens": {str(k): int(v) for k, v in step_tokens.items()},
                            "mtp_accepted": {str(k): v for k, v in mtp_accepted.items()},
                            "n_cycles": int(cycles_run),
                            "kv_tokens": int(rank_kv[r_cur]),
                            "conc": int(conc),
                            "graphed": bool(graphed[r_cur]),
                            "spec_k": int(spec_k),
                        })
                    _push_commit(dec_end, _decode_commit_cb(r_cur, tids, step_tokens))
                continue

            # Advance simulation clock to next discrete event
            nxt = [compute_t[r] for r in range(R) if compute_t[r] > now + 1e-6]
            if commits:
                nxt.append(commits[0][0])
            if arr_idx < len(pending_arr):
                nxt.append(float(pending_arr[arr_idx]["arr_us"]))
            for t in trajs.values():
                if t["phase"] == "tool":
                    nxt.append(t["_tool_done_us"])
            for item in in_transit:
                nxt.append(item["ready_us"])
            nxt = [x for x in nxt if x > now + 1e-6]
            if not nxt:
                break
            now = min(nxt)
            tried = set()

        sandbox_meta = sandbox.close_and_collect()

    # Release static weights cleanly
    for r in range(R):
        if graph_blks[r]:
            allocs[r].release(graph_blks[r])
        allocs[r].release(weight_blks[r])

    return events, sandbox_meta


# ---------------------------------------------------------------------------
# Independent Trusted Witness & Scorer (verifies JSONL events from scratch)
# ---------------------------------------------------------------------------

def verify_and_score_events(
    events: list[dict],
    workload: dict,
    workload_sha256: str,
    switches: dict,
    pricer: HardwarePricer,
) -> dict:
    """Independently verify all 3 physical/correctness witnesses and compute metrics.

    Witness 1: Request & multi-turn causal completeness + MTP acceptance + FIFO release.
    Witness 2: KV residency & drain integrity across role switches and transfers.
    Witness 3: Per-GPU HBM capacity via CachingAllocator + D/F concurrency caps.
    """
    R = int(workload["n_ranks"])
    n_groups = int(workload["n_groups"])
    group_size = int(workload["group_size"])
    mtp_accept_mean = float(workload.get("mtp_accept_mean", 2.0))
    hbm_cap = int(float(workload.get("hbm_cap_gib", 140.0)) * _GIB)
    weight_bytes = int(float(workload.get("weight_gib", 70.0)) * _GIB)
    kv_bytes_per_tok = int(workload.get("kv_bytes_per_tok", 256 * 1024))
    max_d_conc = int(switches["max_d_conc"])
    max_f_conc = int(switches["max_f_conc"])
    spec_k = int(switches["spec_num_draft_tokens"])

    # Ground-truth expectations per trajectory
    gt = {int(sp["tid"]): sp for sp in workload["trajs"]}
    # Per-traj tracking: prefilled tokens per turn, decoded tokens per turn, F-step counter, last finish time
    pf_cursor: dict[tuple[int, int], int] = {}
    pf_end_us: dict[tuple[int, int], float] = {}
    dec_count: dict[tuple[int, int], int] = {}
    dec_end_us: dict[tuple[int, int], float] = {}
    f_step_idx: dict[tuple[int, int], int] = {}
    traj_done_us: dict[int, float] = {}

    # Witness 2: Independent symbolic KV residency table
    # tid -> {"state": "none"|"prefilling"|"hbm"|"transit"|"host"|"freed", "rank": int, "ready_us": float, "kv_tok": int}
    kv_state: dict[int, dict[str, Any]] = {
        tid: {"state": "none", "rank": -1, "ready_us": 0.0, "kv_tok": 0}
        for tid in gt
    }

    # Witness 3: Independent CachingAllocator replay per rank
    allocs = [make_allocator(capacity=hbm_cap) for _ in range(R)]
    for r in range(R):
        allocs[r].malloc(weight_bytes)
    graph_blks = [0] * R
    for r, rl in enumerate(switches["initial_roles"]):
        if rl == "D":
            nb = len([b for b in (1, 2, 4, 8, 16, 32) if b <= max_d_conc] or [max_d_conc])
            graph_blks[r] = allocs[r].malloc(nb * GRAPH_BUCKET_BYTES)
        elif rl == "F":
            nb = len([b for b in (1, 2, 4, 8) if b <= max_f_conc] or [max_f_conc])
            graph_blks[r] = allocs[r].malloc(nb * GRAPH_BUCKET_BYTES)
    live_kv_blks: list[dict[int, list[int]]] = [{} for _ in range(R)]

    def _w_alloc(r: int, tid: int, nbytes: int) -> None:
        if nbytes > 0:
            live_kv_blks[r].setdefault(tid, []).append(allocs[r].malloc(nbytes))

    def _w_free(r: int, tid: int) -> None:
        for b in live_kv_blks[r].pop(tid, []):
            allocs[r].release(b)

    group_releases: dict[int, float] = {}
    release_seq: list[int] = []
    counts = {
        "prefill_batches": 0,
        "decode_steps": 0,
        "f_mode_steps": 0,
        "role_switches": 0,
        "kv_transfers": 0,
        "kv_offloads": 0,
    }
    total_kv_mig_bytes = 0
    total_kv_off_bytes = 0
    max_event_us = 0.0

    # Chronological verification (events emitted in causal order; verify timestamps & invariants)
    for ev in events:
        etype = ev["type"]
        if "end_us" in ev:
            max_event_us = max(max_event_us, float(ev["end_us"]))
        elif "commit_us" in ev:
            max_event_us = max(max_event_us, float(ev["commit_us"]))
        elif "release_us" in ev:
            max_event_us = max(max_event_us, float(ev["release_us"]))

        if etype == "prefill_batch":
            counts["prefill_batches"] += 1
            r = int(ev["rank"])
            s_us, e_us = float(ev["start_us"]), float(ev["end_us"])
            if e_us < s_us:
                raise IncorrectOutputError("Negative duration prefill_batch")
            tmp_blks = [allocs[r].malloc(PREFILL_SCRATCH_BASE_BYTES)]
            for tid, turn_idx, q0, q1 in ev["items"]:
                tid, turn_idx, q0, q1 = int(tid), int(turn_idx), int(q0), int(q1)
                if tid not in gt or not (0 <= turn_idx < len(gt[tid]["turns"])):
                    raise IncorrectOutputError(f"Unknown trajectory/turn ({tid}, {turn_idx}) in prefill_batch")
                plen = int(gt[tid]["turns"][turn_idx]["prompt_len"])
                cur = pf_cursor.get((tid, turn_idx), 0)
                if q0 != cur or not (q0 < q1 <= plen):
                    raise IncorrectOutputError(
                        f"Non-contiguous prefill for tid={tid} turn={turn_idx}: got [{q0},{q1}), expected start {cur} <= {plen}"
                    )
                if turn_idx == 0 and q0 == 0 and s_us + 1e-3 < float(gt[tid]["arr_us"]):
                    raise IncorrectOutputError(f"Causal violation: tid={tid} prefilled before arrival")
                if turn_idx > 0 and q0 == 0:
                    prev_dec = dec_end_us.get((tid, turn_idx - 1))
                    if prev_dec is None:
                        raise IncorrectOutputError(f"Causal violation: tid={tid} turn={turn_idx} started before prev turn decode")
                    prev_tool_us = float(gt[tid]["turns"][turn_idx - 1]["tool_ms"]) * 1e3
                    if s_us + 1e-3 < prev_dec + prev_tool_us:
                        raise IncorrectOutputError(
                            f"Tool-wait causality violation: tid={tid} turn={turn_idx} started at {s_us} < {prev_dec + prev_tool_us}"
                        )
                    # Witness 2: verify previous turn KV was reloaded or migrated to rank r
                    ks = kv_state[tid]
                    if ks["state"] == "host":
                        raise IncorrectOutputError(f"KV residency violation: tid={tid} prefilled on r={r} while KV still offloaded on host")
                    if ks["state"] == "hbm" and ks["rank"] != r:
                        raise IncorrectOutputError(f"KV residency violation: tid={tid} prefilled on r={r} while KV resident on r={ks['rank']}")
                    if ks["ready_us"] > s_us + 1e-3:
                        raise IncorrectOutputError(f"KV readiness hazard: tid={tid} KV ready at {ks['ready_us']} > prefill start {s_us}")
                pf_cursor[(tid, turn_idx)] = q1
                kv_state[tid]["kv_tok"] += (q1 - q0)
                tmp_blks.append(allocs[r].malloc(kv_state[tid]["kv_tok"] * kv_bytes_per_tok))
                if q1 == plen:
                    pf_end_us[(tid, turn_idx)] = e_us
                    kv_state[tid]["state"] = "hbm"
                    kv_state[tid]["rank"] = r
                    kv_state[tid]["ready_us"] = e_us
            for b in tmp_blks:
                allocs[r].release(b)

        elif etype == "kv_transfer":
            counts["kv_transfers"] += 1
            src, dst, tid = int(ev["src_rank"]), int(ev["dst_rank"]), int(ev["tid"])
            kv_tok, kv_bytes = int(ev["kv_tokens"]), int(ev["kv_bytes"])
            s_us, e_us = float(ev["start_us"]), float(ev["end_us"])
            if e_us < s_us or kv_bytes != kv_tok * kv_bytes_per_tok:
                raise IncorrectOutputError(f"Malformed kv_transfer for tid={tid}")
            total_kv_mig_bytes += kv_bytes
            _w_alloc(dst, tid, kv_bytes)
            _w_free(src, tid)
            kv_state[tid]["state"] = "hbm"
            kv_state[tid]["rank"] = dst
            kv_state[tid]["ready_us"] = e_us

        elif etype == "kv_offload":
            counts["kv_offloads"] += 1
            r, tid = int(ev["rank"]), int(ev["tid"])
            direction = ev["direction"]
            kv_tok, kv_bytes = int(ev["kv_tokens"]), int(ev["kv_bytes"])
            s_us, e_us = float(ev["start_us"]), float(ev["end_us"])
            total_kv_off_bytes += kv_bytes
            if direction == "d2h":
                _w_free(r, tid)
                kv_state[tid]["state"] = "host"
                kv_state[tid]["rank"] = -1
                kv_state[tid]["ready_us"] = e_us
            elif direction == "h2d":
                if kv_state[tid]["state"] != "host":
                    raise IncorrectOutputError(f"KV reload hazard: tid={tid} reloaded H2D when state={kv_state[tid]['state']}")
                kv_state[tid]["state"] = "hbm"
                kv_state[tid]["rank"] = r
                kv_state[tid]["ready_us"] = e_us
            else:
                raise CoverageGapError(f"Uncalibrated kv_offload direction: {direction}")

        elif etype == "role_switch":
            counts["role_switches"] += 1
            r = int(ev["rank"])
            dropped = ev.get("dropped_live_tids", [])
            if dropped:
                raise IncorrectOutputError(
                    f"KV drain violation on rank {r} role switch ({ev['old_role']}->{ev['new_role']}): dropped live KV for tids={dropped}"
                )
            # Witness 2: verify no live KV remains orphaned on rank r if switching to P or resetting KV pool
            if ev["new_role"] == "P" or ev.get("reset_kv_pool"):
                orphaned = [
                    tid for tid, ks in kv_state.items()
                    if ks["state"] == "hbm" and ks["rank"] == r and tid not in traj_done_us
                ]
                if orphaned:
                    raise IncorrectOutputError(
                        f"KV drain violation on rank {r} ({ev['old_role']}->{ev['new_role']}): un-migrated live KV tids={orphaned}"
                    )
            if graph_blks[r]:
                allocs[r].release(graph_blks[r])
                graph_blks[r] = 0
            if ev.get("capture_graph") and ev["new_role"] in ("D", "F"):
                buckets = ev.get("graph_batch_sizes") or [1]
                graph_blks[r] = allocs[r].malloc(len(buckets) * GRAPH_BUCKET_BYTES)

        elif etype == "decode_step":
            counts["decode_steps"] += 1
            r = int(ev["rank"])
            role = ev["role"]
            conc = int(ev["conc"])
            s_us, e_us = float(ev["start_us"]), float(ev["end_us"])
            tids = [int(x) for x in ev["tids"]]
            if conc != len(tids) or len(set(tids)) != len(tids):
                raise IncorrectOutputError(f"Duplicate or mismatched tids in decode_step on rank {r}")
            # Witness 3: Concurrency caps
            if role == "D" and conc > max_d_conc:
                raise InvalidCandidateError(f"D-mode concurrency {conc} exceeded max_d_conc={max_d_conc} on rank {r}")
            if role == "F":
                counts["f_mode_steps"] += 1
                if conc > max_f_conc:
                    raise InvalidCandidateError(f"F-mode concurrency {conc} exceeded max_f_conc={max_f_conc} on rank {r}")
                if int(ev["spec_k"]) != spec_k:
                    raise IncorrectOutputError("Mismatched spec_k in F-mode decode_step")

            for tid in tids:
                # Witness 2: KV must be resident on rank r and ready <= start_us
                ks = kv_state[tid]
                if ks["state"] != "hbm" or ks["rank"] != r:
                    raise IncorrectOutputError(
                        f"KV residency violation: tid={tid} decoded on rank {r} while KV is {ks['state']} on rank {ks['rank']}"
                    )
                if ks["ready_us"] > s_us + 1e-3:
                    raise IncorrectOutputError(
                        f"KV readiness hazard: tid={tid} decoded at {s_us} before KV ready at {ks['ready_us']}"
                    )
                # Find active turn_idx for tid
                active_turn = None
                for ti in range(len(gt[tid]["turns"])):
                    if (tid, ti) in pf_end_us and dec_count.get((tid, ti), 0) < int(gt[tid]["turns"][ti]["d_len"]):
                        active_turn = ti
                        break
                if active_turn is None:
                    raise IncorrectOutputError(f"Decode step for tid={tid} with no prefilled unfinished turn")
                if s_us + 1e-3 < pf_end_us[(tid, active_turn)]:
                    raise IncorrectOutputError(f"Causal violation: tid={tid} turn={active_turn} decoded before prefill completed")

                d_len = int(gt[tid]["turns"][active_turn]["d_len"])
                prev_dec = dec_count.get((tid, active_turn), 0)
                gen = int(ev["step_tokens"][str(tid)])
                if gen <= 0 or prev_dec + gen > d_len:
                    raise IncorrectOutputError(
                        f"Invalid decode token increment {gen} for tid={tid} turn={active_turn} (prev={prev_dec}, target={d_len})"
                    )
                if role == "F":
                    # Witness 1: independently verify every MTP verify cycle acceptance count!
                    acc_list = [int(x) for x in ev["mtp_accepted"][str(tid)]]
                    if sum(acc_list) != gen:
                        raise IncorrectOutputError(f"F-mode mtp_accepted sum mismatch for tid={tid}")
                    rem_cur = d_len - prev_dec
                    f_idx = f_step_idx.get((tid, active_turn), 0)
                    for obs_acc in acc_list:
                        exp_raw = trusted_mtp_accept_tokens(
                            workload_sha256, tid, active_turn, f_idx, spec_k, mtp_accept_mean
                        )
                        exp_eff = min(rem_cur, exp_raw)
                        if obs_acc != exp_eff:
                            raise IncorrectOutputError(
                                f"MTP acceptance tampering/mismatch for tid={tid} turn={active_turn} step={f_idx}: got {obs_acc}, expected {exp_eff}"
                            )
                        rem_cur -= obs_acc
                        f_idx += 1
                    f_step_idx[(tid, active_turn)] = f_idx

                dec_count[(tid, active_turn)] = prev_dec + gen
                ks["kv_tok"] += gen
                _w_alloc(r, tid, gen * kv_bytes_per_tok)
                if prev_dec + gen == d_len:
                    dec_end_us[(tid, active_turn)] = e_us
                    if active_turn + 1 == len(gt[tid]["turns"]):
                        traj_done_us[tid] = e_us
                        _w_free(r, tid)
                        ks["state"] = "freed"
                        ks["rank"] = -1

        elif etype == "req_commit":
            pass

        elif etype == "group_release":
            gid = int(ev["gid"])
            rel_us = float(ev["release_us"])
            if gid in group_releases:
                raise IncorrectOutputError(f"Duplicate group_release for gid={gid}")
            group_releases[gid] = rel_us
            release_seq.append(gid)

        else:
            raise CoverageGapError(f"Unknown/uncalibrated event type: {etype}")

    # Witness 1 final completeness check across ALL trajectories and turns
    for tid, sp in gt.items():
        for ti, tspec in enumerate(sp["turns"]):
            if pf_cursor.get((tid, ti), 0) != int(tspec["prompt_len"]):
                raise IncorrectOutputError(f"Incomplete prefill for tid={tid} turn={ti}")
            if dec_count.get((tid, ti), 0) != int(tspec["d_len"]):
                raise IncorrectOutputError(
                    f"Incomplete decode for tid={tid} turn={ti}: {dec_count.get((tid, ti), 0)}/{tspec['d_len']}"
                )
        if tid not in traj_done_us:
            raise IncorrectOutputError(f"Trajectory tid={tid} never completed")

    # Windowed-FIFO group_release verification
    if release_seq != list(range(n_groups)):
        raise IncorrectOutputError(f"Windowed-FIFO group_release order violated: got {release_seq[:10]}...")
    prev_rel = 0.0
    for g in range(n_groups):
        g_tids = [tid for tid, sp in gt.items() if int(sp["gid"]) == g]
        if len(g_tids) != group_size:
            raise IncorrectOutputError(f"Group {g} size mismatch")
        g_max_done = max(traj_done_us[tid] for tid in g_tids)
        rel_us = group_releases[g]
        if rel_us + 1e-3 < max(prev_rel, g_max_done):
            raise IncorrectOutputError(
                f"FIFO release causality violated for gid={g}: release={rel_us} < max({prev_rel}, {g_max_done})"
            )
        prev_rel = rel_us

    makespan_ms = max(max_event_us, max(traj_done_us.values())) / 1e3
    rel_list_ms = [group_releases[g] / 1e3 for g in range(n_groups)]
    mean_group_release_ms = float(np.mean(rel_list_ms))
    p99_group_release_ms = float(np.percentile(rel_list_ms, 99))
    elapsed_ms = 0.5 * makespan_ms + 0.5 * mean_group_release_ms
    if not math.isfinite(elapsed_ms) or elapsed_ms <= 0.0:
        raise IncorrectOutputError(f"Non-finite elapsed_ms={elapsed_ms}")

    peak_hbm_gib = max(a.peak_allocated for a in allocs) / float(_GIB)
    peak_reserved_gib = max(a.peak_reserved for a in allocs) / float(_GIB)

    return {
        "elapsed_ms": round(elapsed_ms, 6),
        "profile": {
            "makespan_ms": round(makespan_ms, 6),
            "mean_group_release_ms": round(mean_group_release_ms, 6),
            "p99_group_release_ms": round(p99_group_release_ms, 6),
            "peak_hbm_gib": round(peak_hbm_gib, 4),
            "peak_reserved_gib": round(peak_reserved_gib, 4),
            "prefill_batches": counts["prefill_batches"],
            "decode_steps": counts["decode_steps"],
            "f_mode_steps": counts["f_mode_steps"],
            "role_switches": counts["role_switches"],
            "kv_transfers": counts["kv_transfers"],
            "kv_offloads": counts["kv_offloads"],
            "total_kv_migrated_gib": round(total_kv_mig_bytes / float(_GIB), 4),
            "total_kv_offloaded_gib": round(total_kv_off_bytes / float(_GIB), 4),
            "total_trajs": len(gt),
            "n_groups": n_groups,
        },
    }


# ---------------------------------------------------------------------------
# Top-Level Evaluation Entrypoint
# ---------------------------------------------------------------------------

def evaluate(
    tree: Path,
    workload_bytes: bytes,
    config: dict | None = None,
    *,
    trace_path: Path | None = None,
) -> dict:
    """Evaluate a candidate source tree against a serialized workload.

    Returns a dictionary compatible with `run_transfer_blind.py::trusted_worker`
    and `blind_loop.py::Observation`.
    """
    cfg = dict(config or {})
    workload_sha256 = sha256(workload_bytes).hexdigest()
    before_digest = tree_digest(tree)

    try:
        workload = json.loads(workload_bytes.decode("utf-8"))
        if workload.get("schema") != "forge_pd_workload_v1":
            raise InvalidCandidateError(f"Unsupported workload schema: {workload.get('schema')}")
    except (UnicodeDecodeError, ValueError) as exc:
        raise InvalidCandidateError(f"Malformed workload payload: {exc}") from exc

    seed_dir = Path(cfg["seed"]).resolve() if cfg.get("seed") else None
    if seed_dir is not None and cfg.get("seed_sha256"):
        if tree_digest(seed_dir) != cfg["seed_sha256"]:
            raise CoverageGapError("Pinned seed tree digest mismatch")

    docker_image = cfg.get("docker_image") or os.environ.get("FORGE_PD_DOCKER_IMAGE") or None

    try:
        n_ranks = int(workload["n_ranks"])
        switches = validate_tree_and_switches(tree, n_ranks, seed_dir=seed_dir)
        edited_fns = compute_edited_functions(tree, seed_dir=seed_dir)
        pricer = HardwarePricer(workload_sha256, config=cfg)

        events, sandbox_meta = run_virtual_cluster(
            tree,
            workload,
            workload_sha256,
            switches,
            pricer,
            docker_image=docker_image,
        )

        # Verify source tree did not mutate during replay
        if tree_digest(tree) != before_digest:
            raise InvalidCandidateError("Candidate source tree mutated during replay")

        # AST edit_footprint execution coverage check (fail-closed -> unsupported)
        executed_map: dict[str, list[str]] = sandbox_meta.get("executed", {})
        unexecuted: list[str] = []
        for rel, fn_set in edited_fns.items():
            exec_set = set(executed_map.get(rel, ()))
            for qname in sorted(fn_set):
                short = qname.split(".")[-1]
                if qname not in exec_set and short not in exec_set:
                    unexecuted.append(f"{rel}:{qname}")
        if unexecuted and not cfg.get("allow_unexecuted_edits", False):
            raise CoverageGapError(f"Unexecuted edited function(s) lack replay coverage: {', '.join(unexecuted)}")

        scored = verify_and_score_events(events, workload, workload_sha256, switches, pricer)

        if trace_path is not None:
            trace_path.write_text(
                json.dumps(
                    {
                        "tree_sha256": before_digest,
                        "workload_sha256": workload_sha256,
                        "calibration_sha256": pricer.calibration_sha256,
                        "switches": switches,
                        "edited_functions": {k: sorted(v) for k, v in edited_fns.items()},
                        "executed_functions": executed_map,
                        "profile": scored["profile"],
                        "elapsed_ms": scored["elapsed_ms"],
                        "events": events,
                    },
                    allow_nan=False,
                ),
                encoding="utf-8",
            )

        return {
            "valid": True,
            "failure": None,
            "elapsed_ms": scored["elapsed_ms"],
            "profile": scored["profile"],
            "tree_sha256": before_digest,
            "workload_sha256": workload_sha256,
        }

    except MemoryError as exc:
        print(f"FORGE_PD_OOM: {exc}", file=sys.stderr)
        return {
            "valid": False,
            "failure": "out_of_memory",
            "elapsed_ms": None,
            "profile": {},
            "tree_sha256": before_digest,
            "workload_sha256": workload_sha256,
        }
    except IncorrectOutputError as exc:
        print(f"FORGE_PD_INCORRECT: {exc}", file=sys.stderr)
        return {
            "valid": False,
            "failure": "incorrect_output",
            "elapsed_ms": None,
            "profile": {},
            "tree_sha256": before_digest,
            "workload_sha256": workload_sha256,
        }
    except InvalidCandidateError as exc:
        print(f"FORGE_PD_INVALID: {exc}", file=sys.stderr)
        return {
            "valid": False,
            "failure": "invalid_candidate",
            "elapsed_ms": None,
            "profile": {},
            "tree_sha256": before_digest,
            "workload_sha256": workload_sha256,
        }
    except CoverageGapError as exc:
        print(f"FORGE_PD_UNCOVERED: {exc}", file=sys.stderr)
        return {
            "valid": False,
            "failure": "unsupported",
            "elapsed_ms": None,
            "profile": {},
            "tree_sha256": before_digest,
            "workload_sha256": workload_sha256,
        }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=["pd_switch"], required=True)
    parser.add_argument("--tree", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--trace", type=Path, help="Optional path to save full JSON event trace")
    parser.add_argument("--config", type=Path, help="Optional worker JSON config file")
    args = parser.parse_args(argv)

    cfg: dict = {}
    cfg_path = args.config or (Path(os.environ["FORGE_PD_WORKER_CONFIG"]) if os.environ.get("FORGE_PD_WORKER_CONFIG") else None)
    if cfg_path is not None and cfg_path.is_file():
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))

    workload_bytes = sys.stdin.buffer.read()
    result = evaluate(args.tree, workload_bytes, cfg, trace_path=args.trace)
    args.output.write_text(json.dumps(result, allow_nan=False, sort_keys=True), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
