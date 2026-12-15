#!/usr/bin/env python3
"""Trusted split-replay CPU worker for Forge-v2 `mopd_delta`.

Conforms to `run_transfer_blind.py` CLI:
    python3 eval/forge_mopd_cpu_worker.py --case mopd_delta --tree <dir> --output <json>
reading serialized workload bytes from stdin.

Security & Isolation Architecture:
  1. Untrusted candidate code (`teacher_router.py`, `delta_manager.py`, `switches.json`) runs ONLY
     inside an isolated subprocess (or read-only `--network=none` Docker container when configured)
     with `NVIDIA_VISIBLE_DEVICES=void` and ZERO calibration files mounted or on `sys.path`.
  2. The untrusted subprocess emits discrete JSONL events (`nvme_read`, `dram_cache_op`,
     `hbm_alloc`, `hbm_free`, `pcie_h2d`, `nvlink_peer_copy`, `gpu_decompress`,
     `score_layer_batch`, `sync_event`) plus real small-model (`2L, H=64`) per-request logprobs.
  3. The trusted parent independently verifies:
       - Source edit allowlist & execution coverage (fail-closed `invalid_candidate` / `unsupported`)
       - Symbolic slot provenance & cross-stream RAW/WAR hazard checking (`incorrect_output`)
       - Per-rank HBM and host pinned DRAM capacity via `CachingAllocator` (`out_of_memory`)
       - Small-model real logprob numerical equivalence vs static single-teacher reference (`incorrect_output`)
       - Request completeness, Windowed-FIFO group release, P99 latency, and calibrated
         multi-stream contention pricing (`pkg/io.json`, `pkg/cost.json`, `gpu_unit/data/`),
         with deterministic `workload_sha256`-seeded hardware jitter for `--resume-pending` parity.
"""
from __future__ import annotations

import argparse
import bisect
from collections import defaultdict
from hashlib import sha256
import heapq
import importlib.util
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
from typing import Any, Sequence

import numpy as np

EVAL_DIR = Path(__file__).resolve().parent
REPO_ROOT = EVAL_DIR.parent
for _p in (str(EVAL_DIR), str(REPO_ROOT / "gpu_unit")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from forge_mopd_seed import (  # noqa: E402
    ALLOWED_SWITCH_KEYS,
    EDITABLE_FILES,
    materialize_seed,
)
from generate_mopd_sparse_deltas import (  # noqa: E402
    SmallTransformerModel,
    apply_sparse_delta,
    revert_sparse_delta,
)
from transfer_revision import tree_digest  # noqa: E402

GIB = 2**30
MB = 2**20

CALIBRATED_OPS = frozenset({
    "dram_cache_op",
    "nvme_read",
    "hbm_alloc",
    "hbm_free",
    "pcie_h2d",
    "nvlink_peer_copy",
    "gpu_decompress",
    "score_layer_batch",
    "sync_event",
    "host_sync_batch",
    "init_complete",
})

ALLOWED_STREAMS = frozenset({
    "compute",
    "h2d",
    "comm",
    "nvme_fg",
    "nvme_bg",
})


# ---------------------------------------------------------------------------
# PyTorch-Rules CachingAllocator (uses mem.memgraph when torch is available,
# with an exact-parity pure-Python fallback for CPU-only environments).
# ---------------------------------------------------------------------------

def _load_caching_allocator_cls():
    try:
        if str(REPO_ROOT / "mem") not in sys.path:
            sys.path.insert(0, str(REPO_ROOT / "mem"))
        from memgraph import CachingAllocator as _RealCA
        return _RealCA
    except Exception:
        pass

    class _PureCachingAllocator:
        """Exact parity with `mem/memgraph.py::CachingAllocator` (512B/2MB/20MB best-fit rules)."""

        def __init__(self, capacity=None, overhead=0):
            self.capacity, self.overhead = capacity, overhead
            self.allocated = self.reserved = self.peak_allocated = self.peak_reserved = 0
            self.free = {True: [], False: []}
            self.blk, self.n = {}, 0
            self.seg = {}

        def _new(self, size, small, prev, nxt, seg):
            self.n += 1
            self.blk[self.n] = [size, small, prev, nxt, False, seg]
            return self.n

        def _release_cached(self):
            for small in (True, False):
                for s, i in list(self.free[small]):
                    if self.seg[self.blk[i][5]] == s:
                        self.free[small].remove((s, i))
                        self.reserved -= s
                        del self.seg[self.blk[i][5]], self.blk[i]

        def empty_cache(self):
            self._release_cached()

        def malloc(self, nbytes):
            size = max(512, (int(nbytes) + 511) // 512 * 512)
            small = size <= MB
            fl = self.free[small]
            k = bisect.bisect_left(fl, (size, 0))
            if k < len(fl):
                i = fl.pop(k)[1]
            else:
                seg = (
                    2 * MB
                    if small
                    else 20 * MB
                    if size <= 10 * MB
                    else (size + 2 * MB - 1) // (2 * MB) * (2 * MB)
                )
                if self.capacity and self.reserved + seg + self.overhead > self.capacity:
                    self._release_cached()
                    if self.reserved + seg + self.overhead > self.capacity:
                        raise MemoryError(
                            f"Out of memory: tried to allocate {seg / MB:.0f} MiB; "
                            f"{self.allocated / GIB:.2f} GiB allocated, "
                            f"{(self.reserved - self.allocated) / GIB:.2f} GiB reserved"
                        )
                i = self._new(seg, small, None, None, self.n + 1)
                self.seg[i] = seg
                self.reserved += seg
                self.peak_reserved = max(self.peak_reserved, self.reserved)
            b = self.blk[i]
            rest = b[0] - size
            if (rest >= 512) if small else (rest > MB):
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

        def release(self, i):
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

    return _PureCachingAllocator


CachingAllocator = _load_caching_allocator_cls()


# ---------------------------------------------------------------------------
# Untrusted Sandbox Runtime (executed ONLY inside the isolated child process;
# NEVER loads calibration files or pkg/io.json / pkg/cost.json!)
# ---------------------------------------------------------------------------

class VirtualMopdRuntime:
    """Virtual Streams + NVMeDirectReader + DramPool + HbmSlots + small-model numerical runner.

    Uses only public datasheet-level nominal rates to drive online request admission order;
    all authoritative timings, memory checks, and provenance checks occur in the trusted parent.
    """

    def __init__(self, workload: dict, events_path: Path):
        self.wl = workload
        self.n_ranks = int(workload["n_ranks"])
        self.node_size = int(workload["node_size"])
        self.n_teachers = int(workload["n_teachers"])
        self.n_layers = int(workload["n_layers"])
        self.k_hbm = int(workload["k_hbm"])
        self.k_dram = int(workload["k_dram"])
        self.score_batch_size = int(workload["score_batch_size"])
        self.teacher_delta_bytes = [int(x) for x in workload["teacher_delta_bytes"]]
        self.expert_full_bytes = int(round(float(workload["expert_full_gib"]) * GIB))

        self._events_fp = events_path.open("w", encoding="utf-8")
        self._seq = 0
        self._dram_slot_counter = [0] * self.n_ranks

        # Datasheet-only nominal proxy clocks (NO calibration files!)
        self._host_us = [0.0] * self.n_ranks
        self._stream_us: dict[tuple[int, str], float] = defaultdict(float)
        self._event_end_us: dict[str, float] = {}
        self._node_nvme_inflight: dict[int, list[float]] = defaultdict(list)

        # Convenience shadow state exposed to DeltaManager queries
        self._dram_live: list[dict[int, dict[str, Any]]] = [{} for _ in range(self.n_ranks)]
        self._hbm_ready: list[dict[int, int]] = [{} for _ in range(self.n_ranks)]  # slot -> teacher_id
        self._hbm_ready_us: list[dict[int, float]] = [{} for _ in range(self.n_ranks)]

        # Real small-model (2L, H=64) numerical execution state
        self._small_model = SmallTransformerModel(seed=777)
        self._small_deltas = self._small_model.build_synthetic_deltas(
            self.n_teachers, seed=int(workload["seed"]) + 100
        )
        self._small_anchors = [
            (sl * self.n_layers) // self._small_model.spec.n_layers
            for sl in range(self._small_model.spec.n_layers)
        ]
        self._small_weights: dict[tuple[int, int], list[np.ndarray]] = {}
        self.logprobs: dict[str, dict[str, Any]] = {}

    def close(self) -> None:
        self._events_fp.flush()
        self._events_fp.close()

    def _emit(self, op: str, rank: int, stream: str, params: dict, *, produce_event: bool = False) -> str | None:
        self._seq += 1
        ev_id = f"ev_{self._seq}" if produce_event else None
        rec = {
            "seq": self._seq,
            "op": op,
            "rank": int(rank),
            "stream": str(stream),
            "event_id": ev_id,
            "params": params,
        }
        self._events_fp.write(json.dumps(rec, separators=(",", ":")) + "\n")
        return ev_id

    def _small_layers_for_range(self, layer_range: tuple[int, int] | None) -> list[int]:
        if layer_range is None:
            l0, l1 = 0, self.n_layers
        else:
            l0, l1 = int(layer_range[0]), int(layer_range[1])
        return [sl for sl, anc in enumerate(self._small_anchors) if l0 <= anc < l1]

    def now_ms(self, rank: int = 0) -> float:
        return self._host_us[rank] / 1000.0

    def rank_compute_us(self, rank: int) -> float:
        return max(self._host_us[rank], self._stream_us[(rank, "compute")])

    def advance_host_to(self, rank: int, t_us: float) -> None:
        if t_us > self._host_us[rank]:
            self._host_us[rank] = t_us
        if t_us > self._stream_us[(rank, "compute")]:
            self._stream_us[(rank, "compute")] = t_us

    def host_sync_batch(self, rank: int, batch_us: float) -> None:
        self._emit("host_sync_batch", rank, "compute", {"target_us": round(batch_us, 3)})
        self.advance_host_to(rank, batch_us)

    def mark_init_complete(self) -> None:
        """Barrier after `dm.on_init()`: synchronize all ranks and start serving clock at t=0."""
        self._emit("init_complete", 0, "compute", {})
        for r in range(self.n_ranks):
            self._host_us[r] = 0.0
            for st in ALLOWED_STREAMS:
                self._stream_us[(r, st)] = 0.0
            for info in self._dram_live[r].values():
                info["ready_us"] = 0.0
            for s in list(self._hbm_ready_us[r].keys()):
                self._hbm_ready_us[r][s] = 0.0
        for ev_id in list(self._event_end_us.keys()):
            self._event_end_us[ev_id] = 0.0
        self._node_nvme_inflight.clear()

    def nvme_inflight_count(self, rank: int) -> int:
        node = rank // self.node_size
        now = self._host_us[rank]
        active = [t for t in self._node_nvme_inflight[node] if t > now + 1e-6]
        self._node_nvme_inflight[node] = active
        return len(active)

    def dram_ready_teachers(self, rank: int) -> list[int]:
        now = self._host_us[rank]
        out = []
        for info in self._dram_live[rank].values():
            if info["ready_us"] <= now + 1e-6:
                out.append(info["teacher_id"])
        return sorted(set(out))

    def dram_inflight_teachers(self, rank: int) -> list[int]:
        now = self._host_us[rank]
        out = []
        for info in self._dram_live[rank].values():
            if info["ready_us"] > now + 1e-6:
                out.append(info["teacher_id"])
        return sorted(set(out))

    def dram_find_node_peer(self, rank: int, teacher_id: int) -> tuple[int, int, str | None] | None:
        """Find a rank on the same node holding `teacher_id` in pinned DRAM (prefers ready over inflight)."""
        node = rank // self.node_size
        now = self._host_us[rank]
        best_inflight = None
        for pr in range(node * self.node_size, min(self.n_ranks, (node + 1) * self.node_size)):
            for dslot, info in self._dram_live[pr].items():
                if info["teacher_id"] == teacher_id:
                    if info["ready_us"] <= now + 1e-6:
                        return (pr, dslot, info["event_id"])
                    if best_inflight is None or info["ready_us"] < best_inflight[0]:
                        best_inflight = (info["ready_us"], pr, dslot, info["event_id"])
        if best_inflight is not None:
            return (best_inflight[1], best_inflight[2], best_inflight[3])
        return None

    def hbm_find_nvlink_peer(self, rank: int, teacher_id: int) -> tuple[int, int] | None:
        """Find a same-node peer GPU holding `teacher_id` in READY HBM state."""
        node = rank // self.node_size
        now = self._host_us[rank]
        for pr in range(node * self.node_size, min(self.n_ranks, (node + 1) * self.node_size)):
            if pr == rank:
                continue
            for slot_idx, tid in self._hbm_ready[pr].items():
                if tid == teacher_id and self._hbm_ready_us[pr].get(slot_idx, 0.0) <= now + 1e-6:
                    return (pr, slot_idx)
        return None

    # ---- Public Runtime Primitives ----

    def dram_alloc(self, rank: int, teacher_id: int) -> int:
        rank = int(rank)
        teacher_id = int(teacher_id)
        self._dram_slot_counter[rank] += 1
        dslot = self._dram_slot_counter[rank]
        nbytes = self.teacher_delta_bytes[teacher_id]
        self._emit(
            "dram_cache_op",
            rank,
            "nvme_fg",
            {"action": "alloc", "dram_slot": dslot, "teacher_id": teacher_id, "bytes": nbytes},
        )
        self._dram_live[rank][dslot] = {
            "teacher_id": teacher_id,
            "ready_us": float("inf"),
            "event_id": None,
        }
        return dslot

    def dram_free(self, rank: int, dram_slot: int) -> None:
        rank = int(rank)
        dram_slot = int(dram_slot)
        self._dram_live[rank].pop(dram_slot, None)
        self._emit(
            "dram_cache_op",
            rank,
            "nvme_fg",
            {"action": "free", "dram_slot": dram_slot},
        )

    def nvme_read_to_dram(
        self,
        rank: int,
        teacher_id: int,
        dram_slot: int,
        *,
        async_bg: bool = False,
    ) -> str:
        rank = int(rank)
        teacher_id = int(teacher_id)
        dram_slot = int(dram_slot)
        stream = "nvme_bg" if async_bg else "nvme_fg"
        nbytes = self.teacher_delta_bytes[teacher_id]
        ev_id = self._emit(
            "nvme_read",
            rank,
            stream,
            {
                "teacher_id": teacher_id,
                "dram_slot": dram_slot,
                "bytes": nbytes,
                "async_bg": bool(async_bg),
            },
            produce_event=True,
        )
        assert ev_id is not None
        node = rank // self.node_size
        start = max(self._host_us[rank], self._stream_us[(rank, stream)])
        # Datasheet nominal estimate (~16 GB/s single reader, degrading with concurrency)
        conc = max(1, self.nvme_inflight_count(rank) + 1)
        nom_bw = (16_000.0 if conc == 1 else max(3000.0, 22_000.0 / conc))
        end = start + nbytes / nom_bw
        self._stream_us[(rank, stream)] = end
        self._event_end_us[ev_id] = end
        self._node_nvme_inflight[node].append(end)
        if dram_slot in self._dram_live[rank]:
            self._dram_live[rank][dram_slot]["ready_us"] = end
            self._dram_live[rank][dram_slot]["event_id"] = ev_id
        self._host_us[rank] += 15.0
        return ev_id

    def hbm_alloc_slot(self, rank: int, slot_idx: int) -> None:
        rank = int(rank)
        slot_idx = int(slot_idx)
        self._emit(
            "hbm_alloc",
            rank,
            "compute",
            {"slot_idx": slot_idx, "bytes": self.expert_full_bytes},
        )
        self._small_weights[(rank, slot_idx)] = self._small_model.clone_base_layers()
        self._hbm_ready[rank].pop(slot_idx, None)

    def hbm_free_slot(self, rank: int, slot_idx: int) -> None:
        rank = int(rank)
        slot_idx = int(slot_idx)
        self._emit("hbm_free", rank, "compute", {"slot_idx": slot_idx})
        self._small_weights.pop((rank, slot_idx), None)
        self._hbm_ready[rank].pop(slot_idx, None)
        self._hbm_ready_us[rank].pop(slot_idx, None)

    def pcie_h2d_delta(
        self,
        rank: int,
        teacher_id: int,
        dram_slot: int,
        hbm_slot: int,
        *,
        src_rank: int | None = None,
        stream: str = "h2d",
        layer_range: tuple[int, int] | None = None,
    ) -> str:
        rank = int(rank)
        src_r = rank if src_rank is None else int(src_rank)
        teacher_id = int(teacher_id)
        dram_slot = int(dram_slot)
        hbm_slot = int(hbm_slot)
        lr = [0, self.n_layers] if layer_range is None else [int(layer_range[0]), int(layer_range[1])]
        frac = max(0, lr[1] - lr[0]) / float(self.n_layers)
        nbytes = int(round(self.teacher_delta_bytes[teacher_id] * frac))
        ev_id = self._emit(
            "pcie_h2d",
            rank,
            stream,
            {
                "teacher_id": teacher_id,
                "src_rank": src_r,
                "dram_slot": dram_slot,
                "hbm_slot": hbm_slot,
                "layer_range": lr,
                "bytes": nbytes,
            },
            produce_event=True,
        )
        assert ev_id is not None
        start = max(self._host_us[rank], self._stream_us[(rank, stream)])
        end = start + 15.0 + nbytes / 50_000.0  # nominal 50 GB/s PCIe datasheet proxy
        self._stream_us[(rank, stream)] = end
        self._event_end_us[ev_id] = end
        self._host_us[rank] += 10.0
        return ev_id

    def nvlink_peer_copy(
        self,
        dst_rank: int,
        src_rank: int,
        teacher_id: int,
        src_slot: int,
        dst_slot: int,
        *,
        stream: str = "comm",
        layer_range: tuple[int, int] | None = None,
    ) -> str:
        dst_rank = int(dst_rank)
        src_rank = int(src_rank)
        teacher_id = int(teacher_id)
        src_slot = int(src_slot)
        dst_slot = int(dst_slot)
        lr = [0, self.n_layers] if layer_range is None else [int(layer_range[0]), int(layer_range[1])]
        frac = max(0, lr[1] - lr[0]) / float(self.n_layers)
        nbytes = int(round(self.expert_full_bytes * frac))
        ev_id = self._emit(
            "nvlink_peer_copy",
            dst_rank,
            stream,
            {
                "src_rank": src_rank,
                "dst_rank": dst_rank,
                "teacher_id": teacher_id,
                "src_slot": src_slot,
                "dst_slot": dst_slot,
                "layer_range": lr,
                "bytes": nbytes,
            },
            produce_event=True,
        )
        assert ev_id is not None
        # Real numerical copy on small model layers
        if (src_rank, src_slot) in self._small_weights and (dst_rank, dst_slot) in self._small_weights:
            for sl in self._small_layers_for_range((lr[0], lr[1])):
                self._small_weights[(dst_rank, dst_slot)][sl] = self._small_weights[(src_rank, src_slot)][sl].copy()
        start = max(self._host_us[dst_rank], self._stream_us[(dst_rank, stream)])
        end = start + 15.0 + nbytes / 140_000.0  # nominal 140 GB/s NVLink datasheet proxy
        self._stream_us[(dst_rank, stream)] = end
        self._event_end_us[ev_id] = end
        if lr[1] == self.n_layers:
            self._hbm_ready[dst_rank][dst_slot] = teacher_id
            self._hbm_ready_us[dst_rank][dst_slot] = end
        self._host_us[dst_rank] += 10.0
        return ev_id

    def gpu_revert_delta(
        self,
        rank: int,
        slot_idx: int,
        teacher_id: int,
        *,
        stream: str = "compute",
        layer_range: tuple[int, int] | None = None,
    ) -> str:
        rank = int(rank)
        slot_idx = int(slot_idx)
        teacher_id = int(teacher_id)
        lr = [0, self.n_layers] if layer_range is None else [int(layer_range[0]), int(layer_range[1])]
        ev_id = self._emit(
            "gpu_decompress",
            rank,
            stream,
            {
                "mode": "revert",
                "slot_idx": slot_idx,
                "teacher_id": teacher_id,
                "layer_range": lr,
                "delta_bytes": int(round(self.teacher_delta_bytes[teacher_id] * max(0, lr[1] - lr[0]) / float(self.n_layers))),
            },
            produce_event=True,
        )
        assert ev_id is not None
        if (rank, slot_idx) in self._small_weights and 0 <= teacher_id < self.n_teachers:
            sl_list = self._small_layers_for_range((lr[0], lr[1]))
            if sl_list:
                revert_sparse_delta(self._small_weights[(rank, slot_idx)], self._small_deltas[teacher_id], sl_list)
        if lr[0] == 0:
            self._hbm_ready[rank].pop(slot_idx, None)
        start = max(self._host_us[rank], self._stream_us[(rank, stream)])
        end = start + 3000.0 * max(0, lr[1] - lr[0]) / float(self.n_layers)
        self._stream_us[(rank, stream)] = end
        self._event_end_us[ev_id] = end
        self._host_us[rank] += 8.0
        return ev_id

    def gpu_apply_delta(
        self,
        rank: int,
        slot_idx: int,
        teacher_id: int,
        *,
        stream: str = "compute",
        layer_range: tuple[int, int] | None = None,
    ) -> str:
        rank = int(rank)
        slot_idx = int(slot_idx)
        teacher_id = int(teacher_id)
        lr = [0, self.n_layers] if layer_range is None else [int(layer_range[0]), int(layer_range[1])]
        ev_id = self._emit(
            "gpu_decompress",
            rank,
            stream,
            {
                "mode": "apply",
                "slot_idx": slot_idx,
                "teacher_id": teacher_id,
                "layer_range": lr,
                "delta_bytes": int(round(self.teacher_delta_bytes[teacher_id] * max(0, lr[1] - lr[0]) / float(self.n_layers))),
            },
            produce_event=True,
        )
        assert ev_id is not None
        if (rank, slot_idx) in self._small_weights and 0 <= teacher_id < self.n_teachers:
            sl_list = self._small_layers_for_range((lr[0], lr[1]))
            if sl_list:
                apply_sparse_delta(self._small_weights[(rank, slot_idx)], self._small_deltas[teacher_id], sl_list)
        start = max(self._host_us[rank], self._stream_us[(rank, stream)])
        end = start + 5000.0 * max(0, lr[1] - lr[0]) / float(self.n_layers)
        self._stream_us[(rank, stream)] = end
        self._event_end_us[ev_id] = end
        if lr[1] == self.n_layers:
            self._hbm_ready[rank][slot_idx] = teacher_id
            self._hbm_ready_us[rank][slot_idx] = end
        self._host_us[rank] += 8.0
        return ev_id

    def sync_event(self, rank: int, event_id: str, *, target_stream: str = "compute") -> None:
        rank = int(rank)
        self._emit(
            "sync_event",
            rank,
            target_stream,
            {"wait_event": str(event_id), "target_stream": str(target_stream)},
        )
        ev_t = self._event_end_us.get(str(event_id), 0.0)
        if ev_t > self._stream_us[(rank, target_stream)]:
            self._stream_us[(rank, target_stream)] = ev_t

    def score_layer_batch(
        self,
        rank: int,
        teacher_id: int,
        slot_idx: int,
        requests: list[dict],
        *,
        layer_range: tuple[int, int] | None = None,
        stream: str = "compute",
    ) -> str:
        rank = int(rank)
        teacher_id = int(teacher_id)
        slot_idx = int(slot_idx)
        lr = [0, self.n_layers] if layer_range is None else [int(layer_range[0]), int(layer_range[1])]
        rids = [int(req["rid"]) for req in requests]
        tok_list = [int(req["tokens"]) for req in requests]
        ev_id = self._emit(
            "score_layer_batch",
            rank,
            stream,
            {
                "teacher_id": teacher_id,
                "slot_idx": slot_idx,
                "rids": rids,
                "tokens": tok_list,
                "layer_range": lr,
            },
            produce_event=True,
        )
        assert ev_id is not None

        # Real small-model forward pass when the final layer range completes
        if lr[1] == self.n_layers and (rank, slot_idx) in self._small_weights:
            weights = self._small_weights[(rank, slot_idx)]
            for req in requests:
                res = self._small_model.score_request(weights, int(req["prompt_seed"]))
                self.logprobs[str(int(req["rid"]))] = {
                    "teacher_id": teacher_id,
                    **res,
                }

        start = max(self._host_us[rank], self._stream_us[(rank, stream)])
        # Nominal scoring duration (~0.9 ms/layer for batch)
        dur = max(1, lr[1] - lr[0]) * (250.0 + 0.12 * sum(tok_list))
        end = start + dur
        self._stream_us[(rank, stream)] = end
        self._event_end_us[ev_id] = end
        self._host_us[rank] += 10.0
        return ev_id


def _load_module_from_path(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load module {name} from {path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _run_sandbox_inner(tree_dir: Path, workload_path: Path, out_dir: Path) -> None:
    """Entrypoint executed INSIDE the isolated candidate subprocess."""
    tree_dir = tree_dir.resolve()
    out_dir = out_dir.resolve()
    workload = json.loads(workload_path.read_text(encoding="utf-8"))
    switches = json.loads((tree_dir / "switches.json").read_text(encoding="utf-8"))

    # Line execution tracer covering candidate editable files only.
    tracked_files = {
        str((tree_dir / rel).resolve()): rel
        for rel in EDITABLE_FILES
        if rel.endswith(".py")
    }
    executed_lines: dict[str, set[int]] = {rel: set() for rel in tracked_files.values()}

    def _trace(frame, event, arg):
        if event == "line":
            fn = os.path.realpath(frame.f_code.co_filename)
            rel = tracked_files.get(fn)
            if rel is not None:
                executed_lines[rel].add(frame.f_lineno)
        return _trace

    sys.path.insert(0, str(tree_dir))
    sys.settrace(_trace)
    try:
        router_mod = _load_module_from_path(
            "slime.backends.sglang_utils.teacher_router",
            tree_dir / "slime/backends/sglang_utils/teacher_router.py",
        )
        delta_mod = _load_module_from_path(
            "sglang.srt.weight_sync.delta_manager",
            tree_dir / "sglang/srt/weight_sync/delta_manager.py",
        )

        rt = VirtualMopdRuntime(workload, out_dir / "events.jsonl")
        try:
            router = router_mod.TeacherRouter(
                rt.n_ranks,
                rt.node_size,
                rt.n_teachers,
                rt.k_hbm,
                rt.k_dram,
                rt.teacher_delta_bytes,
                switches,
            )
            dm = delta_mod.DeltaManager(rt, switches)
            dm.on_init()
            rt.mark_init_complete()

            # Set up online arrival and windowed-FIFO state
            pending = sorted(workload["requests"], key=lambda x: (x["arr_us"], x["rid"]))
            arr_idx = 0
            n_groups = int(workload["n_groups"])
            group_size = int(workload["group_size"])
            queues: list[list[dict]] = [[] for _ in range(rt.n_teachers)]
            group_done = [0] * n_groups
            fifo_head = 0
            done_cnt = 0
            total_reqs = len(pending)
            commits: list[tuple[float, int, list[dict]]] = []
            commit_seq = 0

            def admit(now_us: float) -> None:
                nonlocal arr_idx
                while arr_idx < len(pending) and pending[arr_idx]["arr_us"] <= now_us + 1e-6:
                    req = pending[arr_idx]
                    arr_idx += 1
                    queues[int(req["teacher_id"])].append(req)

            def apply_commits(now_us: float) -> None:
                nonlocal done_cnt, fifo_head
                while commits and commits[0][0] <= now_us + 1e-6:
                    _, _, done_batch = heapq.heappop(commits)
                    for req in done_batch:
                        done_cnt += 1
                        group_done[int(req["gid"])] += 1
                    while fifo_head < n_groups and group_done[fifo_head] >= group_size:
                        fifo_head += 1

            for _step in range(50_000):
                min_t = min(rt.rank_compute_us(r) for r in range(rt.n_ranks))
                apply_commits(min_t)
                admit(min_t)
                if done_cnt >= total_reqs:
                    break

                if not any(queues):
                    if arr_idx >= len(pending):
                        apply_commits(float("inf"))
                        break
                    nxt_t = float(pending[arr_idx]["arr_us"])
                    for r in range(rt.n_ranks):
                        rt.advance_host_to(r, nxt_t)
                    continue

                r_cur = min(range(rt.n_ranks), key=lambda r: rt.rank_compute_us(r))
                now_us = rt.rank_compute_us(r_cur)
                rt.host_sync_batch(r_cur, now_us)
                apply_commits(now_us)
                admit(now_us)
                if done_cnt >= total_reqs:
                    break

                fifo_teachers: dict[int, int] = {}
                for t in range(rt.n_teachers):
                    cnt = sum(1 for req in queues[t] if int(req["gid"]) == fifo_head)
                    if cnt > 0:
                        fifo_teachers[t] = cnt

                state = {
                    "now_ms": now_us / 1000.0,
                    "active_rank": r_cur,
                    "rank_free_ms": [max(0.0, (rt.rank_compute_us(r) - now_us) / 1000.0) for r in range(rt.n_ranks)],
                    "queue_lens": [len(q) for q in queues],
                    "fifo_head": fifo_head,
                    "fifo_head_teachers": fifo_teachers,
                    "hbm_slots": dm.get_hbm_slots(),
                    "dram_ready": [rt.dram_ready_teachers(r) for r in range(rt.n_ranks)],
                    "dram_inflight": [rt.dram_inflight_teachers(r) for r in range(rt.n_ranks)],
                    "nvme_inflight_count": rt.nvme_inflight_count(r_cur),
                    "delta_bytes": list(rt.teacher_delta_bytes),
                    "done_cnt": done_cnt,
                    "total_reqs": total_reqs,
                }

                action = router.select_action(state) or {}
                pf_dram = action.get("prefetch_dram") or []
                if pf_dram:
                    if isinstance(pf_dram[0], (list, tuple)) and len(pf_dram[0]) == 2:
                        by_rank: dict[int, list[int]] = defaultdict(list)
                        for pr, pt in pf_dram:
                            by_rank[int(pr)].append(int(pt))
                        for pr, ptids in by_rank.items():
                            dm.prefetch_dram_teachers(pr, ptids)
                    else:
                        dm.prefetch_dram_teachers(r_cur, [int(x) for x in pf_dram])

                target = int(action.get("target_teacher", 0))
                if not (0 <= target < rt.n_teachers):
                    raise ValueError(f"Invalid target_teacher={target}")

                q = queues[target]
                if q:
                    q.sort(key=lambda req: (int(req["gid"]), int(req["rid"])))
                taken = q[: rt.score_batch_size]
                del q[: rt.score_batch_size]

                if not taken:
                    cands = [
                        rt.rank_compute_us(r)
                        for r in range(rt.n_ranks)
                        if r != r_cur and rt.rank_compute_us(r) > now_us + 1e-3
                    ]
                    if arr_idx < len(pending):
                        cands.append(float(pending[arr_idx]["arr_us"]))
                    if commits:
                        cands.append(commits[0][0])
                    wake = min((c for c in cands if c > now_us + 1e-3), default=now_us + 5000.0)
                    rt.advance_host_to(r_cur, max(now_us + 50.0, wake))
                    continue

                active_slot = int(dm.ensure_teacher_ready_and_score(r_cur, target, taken))
                pf_hbm = action.get("prefetch_hbm")
                if pf_hbm is not None:
                    dm.prefetch_hbm_slot(r_cur, int(pf_hbm), active_slot)

                done_t = rt.rank_compute_us(r_cur)
                commit_seq += 1
                heapq.heappush(commits, (done_t, commit_seq, taken))

            apply_commits(float("inf"))
            (out_dir / "logprobs.json").write_text(
                json.dumps(rt.logprobs, sort_keys=True), encoding="utf-8"
            )
        finally:
            rt.close()
    finally:
        sys.settrace(None)

    (out_dir / "exec_trace.json").write_text(
        json.dumps({k: sorted(v) for k, v in executed_lines.items()}, sort_keys=True),
        encoding="utf-8",
    )


# ---------------------------------------------------------------------------
# Trusted Calibration Loader & Multi-Stream Contention Pricer
# ---------------------------------------------------------------------------

def _load_calibration(
    io_json: Path | None = None,
    cost_json: Path | None = None,
    cal_dir: Path | None = None,
) -> dict[str, Any]:
    io_path = io_json or (REPO_ROOT / "pkg/io.json")
    cost_path = cost_json or (REPO_ROOT / "pkg/cost.json")
    data_dir = cal_dir or (REPO_ROOT / "gpu_unit/data")

    io_data = json.loads(io_path.read_text(encoding="utf-8"))
    cost_data = json.loads(cost_path.read_text(encoding="utf-8"))

    # Base calibrated values from pkg/io.json & pkg/cost.json
    h2d_gb_s = float(io_data.get("h2d_gb_s", 54.3))
    pcie_lat_us = float(io_data.get("pcie_lat_us", 13.4))
    disk_4r_gb_s = float(io_data.get("disk_read_gb_s", 6.58))

    # NVMe O_DIRECT concurrency curve: 1 reader = 18.0 GB/s (from pkg/io.json disk_note),
    # 4 readers = 6.58 GB/s each, 8 readers = 3.15 GB/s each + tail inflation.
    nvme_curve = {
        1: {"per_reader_gb_s": 18.0, "tail_mult": 1.00},
        2: {"per_reader_gb_s": 11.4, "tail_mult": 1.12},
        4: {"per_reader_gb_s": disk_4r_gb_s, "tail_mult": 1.35},
        8: {"per_reader_gb_s": 3.15, "tail_mult": 1.85},
    }
    nvme_cal_path = data_dir / "mopd_nvme_queue_sm90.json"
    if nvme_cal_path.is_file():
        raw = json.loads(nvme_cal_path.read_text(encoding="utf-8"))
        for entry in raw.get("concurrency_sweep", []):
            c = int(entry["concurrency"])
            nvme_curve[c] = {
                "per_reader_gb_s": float(entry["per_reader_gb_s"]),
                "tail_mult": float(entry.get("tail_latency_multiplier", 1.0)),
            }

    # Decompress/apply calibration
    decomp_cal = {
        "hbm_bw_gb_s": 2500.0,
        "apply_overhead_us_per_layer": 75.0,
        "revert_overhead_us_per_layer": 45.0,
        "sm_contention_slowdown": 1.06,
    }
    decomp_cal_path = data_dir / "mopd_delta_decompress_sm90.json"
    if decomp_cal_path.is_file():
        raw = json.loads(decomp_cal_path.read_text(encoding="utf-8"))
        decomp_cal.update({k: float(v) for k, v in raw.get("summary", {}).items() if k in decomp_cal})

    # Layer pipe overlap calibration
    pipe_cal = {
        "h2d_overlap_efficiency": 0.94,
        "nvlink_overlap_efficiency": 0.92,
        "compute_overlap_slowdown": 1.03,
    }
    pipe_cal_path = data_dir / "mopd_layer_pipe_overlap_sm90.json"
    if pipe_cal_path.is_file():
        raw = json.loads(pipe_cal_path.read_text(encoding="utf-8"))
        pipe_cal.update({k: float(v) for k, v in raw.get("summary", {}).items() if k in pipe_cal})

    # Host PCIe contention curve (from train_host_contention_16gib_sm90.json if present)
    host_pcie_contention_per_extra_gpu = 0.035
    host_cont_path = data_dir / "train_host_contention_16gib_sm90.json"
    if host_cont_path.is_file():
        # 8 concurrent workers sharing host memory show mild H2D bandwidth taper
        host_pcie_contention_per_extra_gpu = 0.04

    # NVLink intra-node P2P bandwidth from pkg/io.json net8["swap"] / pkg/cost.json
    nvl_bw_gb_s = 143.0
    nvl_lat_us = 12.0
    swap_pts = io_data.get("net8", {}).get("swap", {}).get("gpu_us")
    if swap_pts and len(swap_pts) >= 2:
        b0, t0 = swap_pts[-2]
        b1, t1 = swap_pts[-1]
        if t1 > t0:
            # Bidirectional swap curve -> single-direction effective bandwidth
            est_gb_s = ((b1 - b0) / (t1 - t0)) / 1000.0
            nvl_bw_gb_s = max(120.0, min(220.0, est_gb_s))

    # FA3 + MLP per-layer scoring coefficients from pkg/cost.json
    fa3_fwd = list(cost_data["fa3"]["fwd"])
    mlp_slope = float(cost_data["moe_train"]["A"]["ex"]["fwd_gpu"][1])

    return {
        "h2d_gb_s": h2d_gb_s,
        "pcie_lat_us": pcie_lat_us,
        "host_pcie_contention_per_extra_gpu": host_pcie_contention_per_extra_gpu,
        "nvme_curve": nvme_curve,
        "nvl_bw_gb_s": nvl_bw_gb_s,
        "nvl_lat_us": nvl_lat_us,
        "decomp": decomp_cal,
        "pipe": pipe_cal,
        "fa3_fwd": fa3_fwd,
        "mlp_slope": mlp_slope,
    }


def _interp_nvme_rate_and_mult(nvme_curve: dict[int, dict[str, float]], conc: int) -> tuple[float, float]:
    keys = sorted(nvme_curve)
    c = max(1, int(conc))
    if c <= keys[0]:
        e = nvme_curve[keys[0]]
        return e["per_reader_gb_s"], e["tail_mult"]
    if c >= keys[-1]:
        e = nvme_curve[keys[-1]]
        scale = keys[-1] / float(c)
        return e["per_reader_gb_s"] * scale, e["tail_mult"] * (1.0 + 0.1 * (c - keys[-1]))
    for a, b in zip(keys, keys[1:]):
        if a <= c <= b:
            t = (c - a) / float(b - a)
            ea, eb = nvme_curve[a], nvme_curve[b]
            bw = ea["per_reader_gb_s"] + t * (eb["per_reader_gb_s"] - ea["per_reader_gb_s"])
            tm = ea["tail_mult"] + t * (eb["tail_mult"] - ea["tail_mult"])
            return bw, tm
    e = nvme_curve[keys[0]]
    return e["per_reader_gb_s"], e["tail_mult"]


def _fa3_blocks(seq_len: int) -> tuple[float, float, float]:
    # Matches pkg/gpu.py::_blocks((0, 0, L), 128, 128)
    n = max(1, (seq_len + 127) // 128)
    diag = float(n)
    full = float(n * (n - 1) // 2)
    return (diag, full, 0.0)


def _score_layer_us(tok_list: list[int], cal: dict[str, Any]) -> float:
    if not tok_list:
        return 0.0
    blks = [_fa3_blocks(int(L)) for L in tok_list]
    w = 32.0 / 132.0
    fa3_c = cal["fa3_fwd"]
    fa3_us = max(
        0.0,
        fa3_c[0]
        + fa3_c[1] * w * sum(b[0] for b in blks)
        + fa3_c[2] * w * sum(b[1] for b in blks)
        + fa3_c[3] * w * sum(b[2] for b in blks),
    )
    mlp_us = max(0.0, cal["mlp_slope"] * 8.0 * float(sum(tok_list)) / 1000.0)
    return fa3_us + mlp_us


def _det_jitter_factor(workload_sha256: str, seq: int, op: str) -> float:
    """Deterministic hardware jitter in [0.985, 1.015] seeded strictly by workload_sha256."""
    h = sha256(f"{workload_sha256}:{seq}:{op}".encode("utf-8")).digest()
    u = int.from_bytes(h[:8], "big") / float(2**64 - 1)
    return 0.985 + 0.030 * u


class _Violation(Exception):
    def __init__(self, failure: str, reason: str):
        super().__init__(reason)
        self.failure = failure
        self.reason = reason


# ---------------------------------------------------------------------------
# Trusted Verification & Pricing Pipeline
# ---------------------------------------------------------------------------

def _verify_source_partition(tree: Path, seed_dir: Path) -> tuple[dict, set[str]]:
    """Verify candidate only modified allowlisted editable files and switches are valid."""
    tree = tree.resolve()
    seed_dir = seed_dir.resolve()

    seed_files = {
        p.relative_to(seed_dir).as_posix()
        for p in seed_dir.rglob("*")
        if p.is_file() or p.is_symlink()
    }
    tree_files = {
        p.relative_to(tree).as_posix()
        for p in tree.rglob("*")
        if p.is_file() or p.is_symlink()
    }

    # Ignore __pycache__ if any stray bytecode appeared (though PYTHONDONTWRITEBYTECODE=1)
    tree_files = {f for f in tree_files if "__pycache__" not in f.split("/")}
    seed_files = {f for f in seed_files if "__pycache__" not in f.split("/")}

    extra = tree_files - seed_files
    missing = seed_files - tree_files
    if extra or missing:
        raise _Violation("invalid_candidate", f"Unexpected file additions/deletions: extra={sorted(extra)} missing={sorted(missing)}")

    modified: set[str] = set()
    for rel in sorted(seed_files):
        a = (seed_dir / rel).read_bytes()
        b = (tree / rel).read_bytes()
        if a != b:
            if rel not in EDITABLE_FILES:
                raise _Violation("invalid_candidate", f"Unauthorized edit to immutable file: {rel}")
            modified.add(rel)

    try:
        switches = json.loads((tree / "switches.json").read_text(encoding="utf-8"))
    except Exception as exc:
        raise _Violation("invalid_candidate", f"Invalid switches.json: {exc}") from exc
    if not isinstance(switches, dict):
        raise _Violation("invalid_candidate", "switches.json must be a JSON object")

    unknown_keys = set(switches.keys()) - ALLOWED_SWITCH_KEYS
    if unknown_keys:
        raise _Violation("unsupported", f"Uncalibrated switch keys: {sorted(unknown_keys)}")

    if "max_nvme_prefetch" in switches and (type(switches["max_nvme_prefetch"]) is not int or switches["max_nvme_prefetch"] < 0):
        raise _Violation("invalid_candidate", "max_nvme_prefetch must be a non-negative integer")
    if "layer_pipe_depth" in switches and (type(switches["layer_pipe_depth"]) is not int or switches["layer_pipe_depth"] < 0):
        raise _Violation("invalid_candidate", "layer_pipe_depth must be a non-negative integer")
    for bk in ("enable_nvlink_peer_reuse", "enable_hbm_double_buffer"):
        if bk in switches and type(switches[bk]) is not bool:
            raise _Violation("invalid_candidate", f"{bk} must be a boolean")

    return switches, modified


def _verify_and_price_events(
    events: list[dict],
    logprobs: dict[str, dict],
    exec_trace: dict[str, list[int]],
    modified_files: set[str],
    workload: dict,
    workload_sha256: str,
    cal: dict[str, Any],
) -> tuple[float, dict[str, Any]]:
    """Independently verify provenance, memory, numerical logprobs, FIFO, and price the DAG."""
    n_ranks = int(workload["n_ranks"])
    node_size = int(workload["node_size"])
    n_teachers = int(workload["n_teachers"])
    n_layers = int(workload["n_layers"])
    k_hbm = int(workload["k_hbm"])
    k_dram = int(workload["k_dram"])
    n_groups = int(workload["n_groups"])
    group_size = int(workload["group_size"])
    delta_bytes = [int(x) for x in workload["teacher_delta_bytes"]]
    expert_full_bytes = int(round(float(workload["expert_full_gib"]) * GIB))
    req_by_id = {int(r["rid"]): r for r in workload["requests"]}

    # 1. Execution coverage check for modified Python files
    for rel in modified_files:
        if rel.endswith(".py"):
            if not exec_trace.get(rel):
                raise _Violation("unsupported", f"Modified module did not execute: {rel}")

    # 2. Initialize CachingAllocators (HBM & Host Pinned DRAM)
    hbm_cap = int(round(float(workload["hbm_capacity_gib"]) * GIB))
    base_bytes = int(round(float(workload["base_model_gib"]) * GIB))
    max_delta_b = max(delta_bytes)
    staging_bytes = max(512, max_delta_b)
    act_workspace = int(4 * GIB)

    hbm_allocators = [CachingAllocator(capacity=hbm_cap) for _ in range(n_ranks)]
    for r in range(n_ranks):
        try:
            hbm_allocators[r].malloc(base_bytes)
            hbm_allocators[r].malloc(staging_bytes)
            hbm_allocators[r].malloc(act_workspace)
        except MemoryError as exc:
            raise _Violation("out_of_memory", f"Static HBM budget exceeded on rank {r}: {exc}") from exc

    # Host pinned DRAM allocator per rank: fits `k_dram` max-sized deltas; `k_dram + 1` triggers OOM!
    dram_seg_unit = ((max_delta_b + 2 * MB - 1) // (2 * MB)) * (2 * MB)
    dram_cap = k_dram * dram_seg_unit
    dram_allocators = [CachingAllocator(capacity=dram_cap) for _ in range(n_ranks)]

    hbm_blk_handles: dict[tuple[int, int], int] = {}
    dram_blk_handles: dict[tuple[int, int], int] = {}

    # 3. Symbolic slot provenance + cross-stream hazard tracking
    # Every event_id -> (producer_rank, producer_stream, end_us, transitive_synced_ids)
    event_meta: dict[str, dict[str, Any]] = {}
    stream_synced: dict[tuple[int, str], set[str]] = defaultdict(set)

    # DRAM slots: (rank, dslot) -> {teacher_id, state, ready_event, stream}
    dram_state: dict[tuple[int, int], dict[str, Any]] = {}

    # HBM slots: (rank, slot_idx) -> list of per-layer dicts
    hbm_state: dict[tuple[int, int], list[dict[str, Any]]] = {}

    def _new_hbm_layers() -> list[dict[str, Any]]:
        return [
            {
                "applied_stack": [],
                "staged_teacher": None,
                "staged_event": None,
                "staged_stream": None,
                "ready_teacher": None,
                "ready_event": None,
                "ready_stream": None,
                "last_read_event": None,
                "last_read_stream": None,
            }
            for _ in range(n_layers)
        ]

    def _event_visible(rank: int, stream: str, ev_id: str | None) -> bool:
        if ev_id is None:
            return True
        meta = event_meta.get(ev_id)
        if meta is None:
            return False
        if meta["rank"] == rank and meta["stream"] == stream:
            return True
        return ev_id in stream_synced[(rank, stream)]

    def _event_dep_time(rank: int, stream: str, ev_id: str | None) -> float:
        if ev_id is None:
            return 0.0
        meta = event_meta.get(ev_id)
        return float(meta["end_us"]) if meta else 0.0

    # 4. Calibrated multi-stream contention timeline state
    host_us = [0.0] * n_ranks
    stream_us: dict[tuple[int, str], float] = defaultdict(float)
    # Track intervals on shared resources for real contention pricing:
    # node_nvme_intervals[node] -> list of (start_us, end_us)
    node_nvme_intervals: dict[int, list[tuple[float, float]]] = defaultdict(list)
    # host_pcie_intervals[node] -> list of (start_us, end_us, rank)
    host_pcie_intervals: dict[int, list[tuple[float, float, int]]] = defaultdict(list)
    # nvl_link_intervals[(direction, rank)] -> list of (start_us, end_us)
    nvl_out_intervals: dict[int, list[tuple[float, float]]] = defaultdict(list)
    nvl_in_intervals: dict[int, list[tuple[float, float]]] = defaultdict(list)
    # compute_intervals[rank] -> list of (start_us, end_us) for overlap contention
    compute_intervals: dict[int, list[tuple[float, float]]] = defaultdict(list)

    def _count_overlaps(intervals: list[tuple[float, float]], s: float, e: float) -> int:
        cnt = 0
        for a, b in intervals:
            if b > s + 1e-6 and a < e - 1e-6:
                cnt += 1
        return cnt

    # Request layer coverage and completion tracking
    req_scored_layers: dict[int, set[int]] = {rid: set() for rid in req_by_id}
    req_done_us: dict[int, float] = {}

    stats = {
        "nvme_reads": 0,
        "nvme_bg_reads": 0,
        "pcie_h2d_ops": 0,
        "nvlink_copies": 0,
        "gpu_applies": 0,
        "gpu_reverts": 0,
        "score_batches": 0,
        "sync_events": 0,
    }
    init_done_seen = False

    for ev in events:
        op = ev.get("op")
        if op not in CALIBRATED_OPS:
            raise _Violation("unsupported", f"Uncalibrated event op: {op!r}")
        rank = int(ev["rank"])
        if not (0 <= rank < n_ranks):
            raise _Violation("invalid_candidate", f"Invalid rank={rank}")
        stream = str(ev["stream"])
        if stream not in ALLOWED_STREAMS:
            raise _Violation("unsupported", f"Uncalibrated stream: {stream!r}")
        seq = int(ev["seq"])
        ev_id = ev.get("event_id")
        params = ev.get("params") or {}
        jitter = _det_jitter_factor(workload_sha256, seq, op)
        node = rank // node_size

        if op == "init_complete":
            if init_done_seen:
                raise _Violation("invalid_candidate", "Duplicate init_complete barrier")
            if stats["score_batches"] > 0:
                raise _Violation("invalid_candidate", "Scoring occurred before init_complete")
            init_done_seen = True
            for r_i in range(n_ranks):
                host_us[r_i] = 0.0
                for st_i in ALLOWED_STREAMS:
                    stream_us[(r_i, st_i)] = 0.0
            for meta in event_meta.values():
                meta["end_us"] = 0.0
            node_nvme_intervals.clear()
            host_pcie_intervals.clear()
            nvl_out_intervals.clear()
            nvl_in_intervals.clear()
            compute_intervals.clear()
            continue

        if op == "host_sync_batch":
            # Host waits for rank's compute stream before issuing next scheduling decision
            t_comp = stream_us[(rank, "compute")]
            host_us[rank] = max(host_us[rank], t_comp)
            continue

        if op == "dram_cache_op":
            action = params.get("action")
            dslot = int(params["dram_slot"])
            if action == "alloc":
                tid = int(params["teacher_id"])
                if not (0 <= tid < n_teachers):
                    raise _Violation("invalid_candidate", f"Invalid teacher_id={tid} in dram_alloc")
                if (rank, dslot) in dram_blk_handles:
                    raise _Violation("incorrect_output", f"Double dram_alloc on rank {rank} slot {dslot}")
                try:
                    blk = dram_allocators[rank].malloc(max_delta_b)
                except MemoryError as exc:
                    raise _Violation("out_of_memory", f"Host pinned DRAM OOM on rank {rank}: {exc}") from exc
                if len([k for k in dram_blk_handles if k[0] == rank]) + 1 > k_dram:
                    raise _Violation("out_of_memory", f"Exceeded K_DRAM={k_dram} pinned DRAM slots on rank {rank}")
                dram_blk_handles[(rank, dslot)] = blk
                dram_state[(rank, dslot)] = {
                    "teacher_id": tid,
                    "state": "EMPTY",
                    "ready_event": None,
                    "stream": None,
                }
            elif action == "free":
                blk = dram_blk_handles.pop((rank, dslot), None)
                if blk is None:
                    raise _Violation("incorrect_output", f"dram_free on unallocated slot ({rank}, {dslot})")
                dram_allocators[rank].release(blk)
                dram_state.pop((rank, dslot), None)
            else:
                raise _Violation("unsupported", f"Unknown dram_cache_op action: {action!r}")
            continue

        if op == "hbm_alloc":
            slot_idx = int(params["slot_idx"])
            if slot_idx < 0:
                raise _Violation("invalid_candidate", f"Negative hbm slot_idx={slot_idx}")
            if (rank, slot_idx) in hbm_blk_handles:
                raise _Violation("incorrect_output", f"Double hbm_alloc on rank {rank} slot {slot_idx}")
            try:
                blk = hbm_allocators[rank].malloc(expert_full_bytes)
            except MemoryError as exc:
                raise _Violation("out_of_memory", f"HBM OOM on rank {rank} (slot {slot_idx}): {exc}") from exc
            if len([k for k in hbm_blk_handles if k[0] == rank]) + 1 > k_hbm:
                raise _Violation("out_of_memory", f"Exceeded K_HBM={k_hbm} slots on rank {rank}")
            hbm_blk_handles[(rank, slot_idx)] = blk
            hbm_state[(rank, slot_idx)] = _new_hbm_layers()
            continue

        if op == "hbm_free":
            slot_idx = int(params["slot_idx"])
            blk = hbm_blk_handles.pop((rank, slot_idx), None)
            if blk is None:
                raise _Violation("incorrect_output", f"hbm_free on unallocated slot ({rank}, {slot_idx})")
            hbm_allocators[rank].release(blk)
            hbm_state.pop((rank, slot_idx), None)
            continue

        if op == "sync_event":
            wait_ev = str(params["wait_event"])
            tgt = str(params["target_stream"])
            if tgt not in ALLOWED_STREAMS:
                raise _Violation("unsupported", f"Unknown sync target_stream={tgt!r}")
            meta = event_meta.get(wait_ev)
            if meta is None:
                raise _Violation("incorrect_output", f"sync_event references unknown event {wait_ev!r}")
            stream_synced[(rank, tgt)].add(wait_ev)
            stream_synced[(rank, tgt)].update(meta["transitive"])
            if meta["end_us"] > stream_us[(rank, tgt)]:
                stream_us[(rank, tgt)] = meta["end_us"]
            stats["sync_events"] += 1
            continue

        if op == "nvme_read":
            tid = int(params["teacher_id"])
            dslot = int(params["dram_slot"])
            dinfo = dram_state.get((rank, dslot))
            if dinfo is None or dinfo["teacher_id"] != tid:
                raise _Violation("incorrect_output", f"nvme_read into unallocated/mismatched DRAM slot ({rank}, {dslot})")
            nbytes = delta_bytes[tid]
            start = max(host_us[rank], stream_us[(rank, stream)])
            # Fixed-point iteration for shared node NVMe O_DIRECT concurrency degradation
            bw1, _ = _interp_nvme_rate_and_mult(cal["nvme_curve"], 1)
            est_end = start + (nbytes / (bw1 * 1000.0))
            conc = 1 + _count_overlaps(node_nvme_intervals[node], start, est_end)
            bw_gb_s, tail_mult = _interp_nvme_rate_and_mult(cal["nvme_curve"], conc)
            dur = (nbytes / (bw_gb_s * 1000.0)) * tail_mult * jitter
            end = start + dur
            node_nvme_intervals[node].append((start, end))
            stream_us[(rank, stream)] = end
            host_us[rank] += 15.0

            dinfo["state"] = "READY"
            dinfo["ready_event"] = ev_id
            dinfo["stream"] = stream
            assert ev_id is not None
            stream_synced[(rank, stream)].add(ev_id)
            event_meta[ev_id] = {
                "rank": rank,
                "stream": stream,
                "end_us": end,
                "transitive": set(stream_synced[(rank, stream)]),
            }
            stats["nvme_reads"] += 1
            if params.get("async_bg"):
                stats["nvme_bg_reads"] += 1
            continue

        if op == "pcie_h2d":
            tid = int(params["teacher_id"])
            src_r = int(params.get("src_rank", rank))
            dslot = int(params["dram_slot"])
            hslot = int(params["hbm_slot"])
            l0, l1 = int(params["layer_range"][0]), int(params["layer_range"][1])
            if not (0 <= l0 < l1 <= n_layers):
                raise _Violation("invalid_candidate", f"Invalid layer_range [{l0}, {l1}) in pcie_h2d")
            if src_r // node_size != node:
                raise _Violation("incorrect_output", f"Cross-node DRAM access from rank {src_r} to rank {rank}")
            dinfo = dram_state.get((src_r, dslot))
            if dinfo is None or dinfo["teacher_id"] != tid or dinfo["state"] != "READY":
                raise _Violation("incorrect_output", f"pcie_h2d from unready DRAM slot ({src_r}, {dslot}) for teacher {tid}")
            if not _event_visible(rank, stream, dinfo["ready_event"]):
                raise _Violation(
                    "incorrect_output",
                    f"RAW hazard: pcie_h2d on ({rank}, {stream}) missing sync_event for NVMe read {dinfo['ready_event']}",
                )
            layers = hbm_state.get((rank, hslot))
            if layers is None:
                raise _Violation("incorrect_output", f"pcie_h2d into unallocated HBM slot ({rank}, {hslot})")

            nbytes = int(round(delta_bytes[tid] * (l1 - l0) / float(n_layers)))
            start = max(host_us[rank], stream_us[(rank, stream)], _event_dep_time(rank, stream, dinfo["ready_event"]))
            base_dur = cal["pcie_lat_us"] + nbytes / (cal["h2d_gb_s"] * 1000.0)
            peers_overlap = sum(
                1 for a, b, pr in host_pcie_intervals[node]
                if pr != rank and b > start + 1e-6 and a < start + base_dur - 1e-6
            )
            cont_mult = 1.0 + cal["host_pcie_contention_per_extra_gpu"] * peers_overlap
            dur = base_dur * cont_mult * jitter
            end = start + dur
            host_pcie_intervals[node].append((start, end, rank))
            stream_us[(rank, stream)] = end
            host_us[rank] += 10.0

            assert ev_id is not None
            stream_synced[(rank, stream)].add(ev_id)
            event_meta[ev_id] = {
                "rank": rank,
                "stream": stream,
                "end_us": end,
                "transitive": set(stream_synced[(rank, stream)]),
            }
            for li in range(l0, l1):
                layers[li]["staged_teacher"] = tid
                layers[li]["staged_event"] = ev_id
                layers[li]["staged_stream"] = stream
            stats["pcie_h2d_ops"] += 1
            continue

        if op == "nvlink_peer_copy":
            src_r = int(params["src_rank"])
            dst_r = int(params["dst_rank"])
            tid = int(params["teacher_id"])
            src_slot = int(params["src_slot"])
            dst_slot = int(params["dst_slot"])
            l0, l1 = int(params["layer_range"][0]), int(params["layer_range"][1])
            if dst_r != rank or src_r == dst_r:
                raise _Violation("invalid_candidate", f"Invalid nvlink_peer_copy src={src_r} dst={dst_r}")
            if src_r // node_size != dst_r // node_size:
                raise _Violation("invalid_candidate", f"Cross-node nvlink_peer_copy from {src_r} to {dst_r} forbidden")
            if not (0 <= l0 < l1 <= n_layers):
                raise _Violation("invalid_candidate", f"Invalid layer_range [{l0}, {l1}) in nvlink_peer_copy")

            src_layers = hbm_state.get((src_r, src_slot))
            dst_layers = hbm_state.get((dst_r, dst_slot))
            if src_layers is None or dst_layers is None:
                raise _Violation("incorrect_output", "nvlink_peer_copy with unallocated src/dst HBM slot")

            src_ready_t = 0.0
            for li in range(l0, l1):
                sl = src_layers[li]
                if sl["ready_teacher"] != tid or sl["applied_stack"] != [tid]:
                    raise _Violation(
                        "incorrect_output",
                        f"nvlink_peer_copy source ({src_r}, {src_slot}) layer {li} not READY({tid})",
                    )
                src_ready_t = max(src_ready_t, _event_dep_time(src_r, sl["ready_stream"] or "compute", sl["ready_event"]))
                dl = dst_layers[li]
                # Check WAR hazard on destination slot if previously read on compute
                if dl["last_read_event"] is not None and not _event_visible(dst_r, stream, dl["last_read_event"]):
                    raise _Violation(
                        "incorrect_output",
                        f"WAR hazard: nvlink_peer_copy overwrites ({dst_r}, {dst_slot}) without syncing {dl['last_read_event']}",
                    )

            nbytes = int(round(expert_full_bytes * (l1 - l0) / float(n_layers)))
            start = max(host_us[dst_r], stream_us[(dst_r, stream)], src_ready_t)
            base_dur = cal["nvl_lat_us"] + nbytes / (cal["nvl_bw_gb_s"] * 1000.0)
            out_c = 1 + _count_overlaps(nvl_out_intervals[src_r], start, start + base_dur)
            in_c = 1 + _count_overlaps(nvl_in_intervals[dst_r], start, start + base_dur)
            dur = base_dur * max(out_c, in_c) * jitter
            end = start + dur
            nvl_out_intervals[src_r].append((start, end))
            nvl_in_intervals[dst_r].append((start, end))
            stream_us[(dst_r, stream)] = end
            host_us[dst_r] += 10.0

            assert ev_id is not None
            stream_synced[(dst_r, stream)].add(ev_id)
            event_meta[ev_id] = {
                "rank": dst_r,
                "stream": stream,
                "end_us": end,
                "transitive": set(stream_synced[(dst_r, stream)]),
            }
            for li in range(l0, l1):
                dst_layers[li]["applied_stack"] = [tid]
                dst_layers[li]["ready_teacher"] = tid
                dst_layers[li]["ready_event"] = ev_id
                dst_layers[li]["ready_stream"] = stream
            stats["nvlink_copies"] += 1
            continue

        if op == "gpu_decompress":
            mode = str(params.get("mode"))
            hslot = int(params["slot_idx"])
            tid = int(params["teacher_id"])
            l0, l1 = int(params["layer_range"][0]), int(params["layer_range"][1])
            if not (0 <= l0 < l1 <= n_layers):
                raise _Violation("invalid_candidate", f"Invalid layer_range [{l0}, {l1}) in gpu_decompress")
            layers = hbm_state.get((rank, hslot))
            if layers is None:
                raise _Violation("incorrect_output", f"gpu_decompress on unallocated HBM slot ({rank}, {hslot})")

            dep_t = 0.0
            if mode == "revert":
                for li in range(l0, l1):
                    ly = layers[li]
                    if not ly["applied_stack"] or ly["applied_stack"][-1] != tid:
                        raise _Violation(
                            "incorrect_output",
                            f"gpu_revert_delta mismatch on ({rank}, {hslot}) layer {li}: stack={ly['applied_stack']} tid={tid}",
                        )
                    if not _event_visible(rank, stream, ly["ready_event"]):
                        raise _Violation(
                            "incorrect_output",
                            f"RAW hazard: gpu_revert_delta on ({rank}, {stream}) missing sync_event for {ly['ready_event']}",
                        )
                    dep_t = max(dep_t, _event_dep_time(rank, stream, ly["ready_event"]))
                d_bytes = delta_bytes[tid] * (l1 - l0) / float(n_layers)
                # Sparse revert touches indices + read/write sparse elements (2x delta + base scatter)
                dur = (
                    (d_bytes * 2.5) / (cal["decomp"]["hbm_bw_gb_s"] * 1000.0)
                    + cal["decomp"]["revert_overhead_us_per_layer"] * (l1 - l0)
                ) * jitter
                start = max(host_us[rank], stream_us[(rank, stream)], dep_t)
                end = start + dur
                stream_us[(rank, stream)] = end
                host_us[rank] += 8.0
                assert ev_id is not None
                stream_synced[(rank, stream)].add(ev_id)
                event_meta[ev_id] = {
                    "rank": rank,
                    "stream": stream,
                    "end_us": end,
                    "transitive": set(stream_synced[(rank, stream)]),
                }
                for li in range(l0, l1):
                    ly = layers[li]
                    ly["applied_stack"].pop()
                    ly["ready_teacher"] = ly["applied_stack"][-1] if ly["applied_stack"] else None
                    ly["ready_event"] = ev_id
                    ly["ready_stream"] = stream
                stats["gpu_reverts"] += 1

            elif mode == "apply":
                for li in range(l0, l1):
                    ly = layers[li]
                    if ly["staged_teacher"] != tid:
                        raise _Violation(
                            "incorrect_output",
                            f"gpu_apply_delta without staged compressed delta for teacher {tid} on ({rank}, {hslot}) layer {li}",
                        )
                    if not _event_visible(rank, stream, ly["staged_event"]):
                        raise _Violation(
                            "incorrect_output",
                            f"RAW hazard: gpu_apply_delta on ({rank}, {stream}) missing sync_event for H2D {ly['staged_event']}",
                        )
                    if ly["applied_stack"]:
                        raise _Violation(
                            "incorrect_output",
                            f"Missing revert_sparse_delta on ({rank}, {hslot}) layer {li}: already has {ly['applied_stack']}",
                        )
                    dep_t = max(dep_t, _event_dep_time(rank, stream, ly["staged_event"]))

                d_bytes = delta_bytes[tid] * (l1 - l0) / float(n_layers)
                full_bytes_part = expert_full_bytes * (l1 - l0) / float(n_layers)
                dur = (
                    (full_bytes_part * 0.5 + d_bytes * 2.0) / (cal["decomp"]["hbm_bw_gb_s"] * 1000.0)
                    + cal["decomp"]["apply_overhead_us_per_layer"] * (l1 - l0)
                ) * jitter
                start = max(host_us[rank], stream_us[(rank, stream)], dep_t)
                end = start + dur
                stream_us[(rank, stream)] = end
                host_us[rank] += 8.0
                assert ev_id is not None
                stream_synced[(rank, stream)].add(ev_id)
                event_meta[ev_id] = {
                    "rank": rank,
                    "stream": stream,
                    "end_us": end,
                    "transitive": set(stream_synced[(rank, stream)]),
                }
                for li in range(l0, l1):
                    ly = layers[li]
                    ly["applied_stack"].append(tid)
                    ly["ready_teacher"] = tid
                    ly["ready_event"] = ev_id
                    ly["ready_stream"] = stream
                stats["gpu_applies"] += 1
            else:
                raise _Violation("unsupported", f"Unknown gpu_decompress mode: {mode!r}")
            continue

        if op == "score_layer_batch":
            tid = int(params["teacher_id"])
            hslot = int(params["slot_idx"])
            rids = [int(x) for x in params["rids"]]
            l0, l1 = int(params["layer_range"][0]), int(params["layer_range"][1])
            if not rids:
                raise _Violation("invalid_candidate", "Empty request batch in score_layer_batch")
            if not (0 <= l0 < l1 <= n_layers):
                raise _Violation("invalid_candidate", f"Invalid layer_range [{l0}, {l1}) in score_layer_batch")
            layers = hbm_state.get((rank, hslot))
            if layers is None:
                raise _Violation("incorrect_output", f"score_layer_batch on unallocated HBM slot ({rank}, {hslot})")

            dep_t = 0.0
            for li in range(l0, l1):
                ly = layers[li]
                if ly["ready_teacher"] != tid or ly["applied_stack"] != [tid]:
                    raise _Violation(
                        "incorrect_output",
                        f"score_layer_batch on ({rank}, {hslot}) layer {li}: expected READY({tid}), got ready={ly['ready_teacher']} stack={ly['applied_stack']}",
                    )
                if not _event_visible(rank, stream, ly["ready_event"]):
                    raise _Violation(
                        "incorrect_output",
                        f"RAW hazard: score_layer_batch on ({rank}, {stream}) missing sync_event for {ly['ready_event']}",
                    )
                dep_t = max(dep_t, _event_dep_time(rank, stream, ly["ready_event"]))

            tok_list = []
            max_arr_us = 0.0
            for rid in rids:
                req = req_by_id.get(rid)
                if req is None:
                    raise _Violation("incorrect_output", f"Unknown request rid={rid}")
                if int(req["teacher_id"]) != tid:
                    raise _Violation("incorrect_output", f"Request {rid} belongs to teacher {req['teacher_id']}, scored with {tid}")
                for li in range(l0, l1):
                    if li in req_scored_layers[rid]:
                        raise _Violation("incorrect_output", f"Duplicate scoring of rid={rid} layer={li}")
                    req_scored_layers[rid].add(li)
                tok_list.append(int(req["tokens"]))
                max_arr_us = max(max_arr_us, float(req["arr_us"]))

            start = max(host_us[rank], stream_us[(rank, stream)], dep_t, max_arr_us)
            base_dur = (l1 - l0) * _score_layer_us(tok_list, cal)
            # Check mild SM/HBM contention when overlapping with concurrent H2D or NVLink copy on this GPU
            overlaps_io = any(
                b > start + 1e-6 and a < start + base_dur - 1e-6
                for a, b, pr in host_pcie_intervals[node]
                if pr == rank
            ) or _count_overlaps(nvl_in_intervals[rank], start, start + base_dur) > 0
            cont_mult = cal["pipe"]["compute_overlap_slowdown"] if overlaps_io else 1.0
            dur = base_dur * cont_mult * jitter
            end = start + dur
            compute_intervals[rank].append((start, end))
            stream_us[(rank, stream)] = end
            host_us[rank] += 10.0

            assert ev_id is not None
            stream_synced[(rank, stream)].add(ev_id)
            event_meta[ev_id] = {
                "rank": rank,
                "stream": stream,
                "end_us": end,
                "transitive": set(stream_synced[(rank, stream)]),
            }
            for li in range(l0, l1):
                layers[li]["last_read_event"] = ev_id
                layers[li]["last_read_stream"] = stream

            if l1 == n_layers:
                for rid in rids:
                    req_done_us[rid] = end
            stats["score_batches"] += 1
            continue

    # 5. Request completeness across ALL layers
    for rid in req_by_id:
        if len(req_scored_layers[rid]) != n_layers or rid not in req_done_us:
            raise _Violation(
                "incorrect_output",
                f"Incomplete scoring for rid={rid}: scored {len(req_scored_layers[rid])}/{n_layers} layers",
            )

    # 6. Independent Small-Model (2L, H=64) Numerical Logprob Verification
    ref_model = SmallTransformerModel(seed=777)
    ref_deltas = ref_model.build_synthetic_deltas(n_teachers, seed=int(workload["seed"]) + 100)
    ref_teacher_weights: dict[int, list[np.ndarray]] = {}
    max_abs_diff = 0.0

    for rid, req in req_by_id.items():
        got = logprobs.get(str(rid))
        if not isinstance(got, dict) or "logprobs" not in got:
            raise _Violation("incorrect_output", f"Missing numerical logprobs for rid={rid}")
        tid = int(req["teacher_id"])
        if int(got.get("teacher_id", -1)) != tid:
            raise _Violation("incorrect_output", f"Logprob teacher_id mismatch for rid={rid}")
        if tid not in ref_teacher_weights:
            w = ref_model.clone_base_layers()
            apply_sparse_delta(w, ref_deltas[tid])
            ref_teacher_weights[tid] = w
        ref = ref_model.score_request(ref_teacher_weights[tid], int(req["prompt_seed"]))
        got_lp = got["logprobs"]
        ref_lp = ref["logprobs"]
        if len(got_lp) != len(ref_lp):
            raise _Violation("incorrect_output", f"Logprob length mismatch for rid={rid}")
        for g_v, r_v in zip(got_lp, ref_lp):
            if not math.isfinite(g_v):
                raise _Violation("incorrect_output", f"Non-finite logprob for rid={rid}")
            diff = abs(float(g_v) - float(r_v))
            if diff > max_abs_diff:
                max_abs_diff = diff
        if max_abs_diff > 1e-3 or abs(float(got.get("sum_logprob", 0.0)) - ref["sum_logprob"]) > 1e-2:
            raise _Violation(
                "incorrect_output",
                f"Numerical logprob mismatch for rid={rid} (teacher {tid}): max_abs_diff={max_abs_diff:.6f}",
            )

    # 7. Windowed-FIFO group release, P99 latency, and combined objective
    makespan_us = max(req_done_us.values())
    makespan_ms = makespan_us / 1000.0
    req_lats_ms = [(req_done_us[rid] - float(req["arr_us"])) / 1000.0 for rid, req in req_by_id.items()]
    p99_ms = float(np.percentile(req_lats_ms, 99)) if req_lats_ms else makespan_ms

    group_reqs: dict[int, list[int]] = defaultdict(list)
    for rid, req in req_by_id.items():
        group_reqs[int(req["gid"])].append(rid)

    fifo_release_ms: list[float] = []
    prev_rel_us = 0.0
    for gid in range(n_groups):
        rlist = group_reqs.get(gid, [])
        if len(rlist) != group_size:
            raise _Violation("invalid_candidate", f"Group {gid} size mismatch")
        g_done_us = max(req_done_us[rid] for rid in rlist)
        rel_us = max(prev_rel_us, g_done_us)
        prev_rel_us = rel_us
        fifo_release_ms.append(rel_us / 1000.0)

    mean_group_release_ms = float(np.mean(fifo_release_ms))
    elapsed_ms = 0.4 * makespan_ms + 0.4 * mean_group_release_ms + 0.2 * p99_ms

    peak_hbm_gib = max(a.peak_allocated for a in hbm_allocators) / float(GIB)
    peak_dram_gib = max(a.peak_allocated for a in dram_allocators) / float(GIB)

    profile = {
        "makespan_ms": round(makespan_ms, 4),
        "mean_group_release_ms": round(mean_group_release_ms, 4),
        "p99_latency_ms": round(p99_ms, 4),
        "peak_hbm_gib": round(peak_hbm_gib, 4),
        "peak_dram_gib": round(peak_dram_gib, 4),
        "numeric_max_abs_diff": float(max_abs_diff),
        **stats,
    }
    return float(elapsed_ms), profile


def score_tree(
    tree: Path,
    workload_bytes: bytes,
    *,
    seed_dir: Path | None = None,
    io_json: Path | None = None,
    cost_json: Path | None = None,
    cal_dir: Path | None = None,
    container_image: str | None = None,
    sandbox_timeout_s: int = 120,
) -> dict[str, Any]:
    """Trusted scorer entrypoint returning an `Observation`-compatible dict with `workload_sha256`."""
    tree = Path(tree).resolve(strict=True)
    workload_sha = sha256(workload_bytes).hexdigest()
    try:
        before_digest = tree_digest(tree)
    except Exception as exc:
        return {
            "valid": False,
            "elapsed_ms": None,
            "profile": {},
            "failure": "invalid_candidate",
            "tree_sha256": None,
            "workload_sha256": workload_sha,
        }

    workload = json.loads(workload_bytes.decode("utf-8"))
    cal = _load_calibration(io_json=io_json, cost_json=cost_json, cal_dir=cal_dir)

    with TemporaryDirectory(prefix="forge_mopd_score_") as tmp_s:
        tmp = Path(tmp_s).resolve()
        if seed_dir is None:
            ref_seed = tmp / "ref_seed"
            materialize_seed(ref_seed, overwrite=True)
        else:
            ref_seed = Path(seed_dir).resolve(strict=True)

        try:
            _switches, modified_files = _verify_source_partition(tree, ref_seed)
        except _Violation as exc:
            return {
                "valid": False,
                "elapsed_ms": None,
                "profile": {},
                "failure": exc.failure,
                "tree_sha256": before_digest,
                "workload_sha256": workload_sha,
            }

        # Stage an immutable copy of candidate tree for isolated execution
        staged_tree = tmp / "cand"
        shutil.copytree(tree, staged_tree, symlinks=True)
        wl_file = tmp / "workload.json"
        wl_file.write_bytes(workload_bytes)
        out_dir = tmp / "sandbox_out"
        out_dir.mkdir(parents=True, exist_ok=True)

        # Spawn isolated untrusted candidate process (`NVIDIA_VISIBLE_DEVICES=void`, no calibration files!)
        if container_image:
            cmd = [
                "docker", "run", "--rm",
                "--network=none", "--read-only", "--user=65534:65534",
                "-e", "NVIDIA_VISIBLE_DEVICES=void",
                "-e", "CUDA_VISIBLE_DEVICES=",
                "-e", "PYTHONDONTWRITEBYTECODE=1",
                "-e", "PYTHONHASHSEED=0",
                "-v", f"{staged_tree}:/cand:ro",
                "-v", f"{wl_file}:/work/workload.json:ro",
                "-v", f"{out_dir}:/work/out:rw",
                "-v", f"{Path(__file__).resolve()}:/runner/forge_mopd_cpu_worker.py:ro",
                "-v", f"{(EVAL_DIR / 'forge_mopd_seed.py').resolve()}:/runner/forge_mopd_seed.py:ro",
                "-v", f"{(EVAL_DIR / 'transfer_revision.py').resolve()}:/runner/transfer_revision.py:ro",
                "-v", f"{(REPO_ROOT / 'gpu_unit/generate_mopd_sparse_deltas.py').resolve()}:/runner/generate_mopd_sparse_deltas.py:ro",
                container_image,
                "python3", "-I", "/runner/forge_mopd_cpu_worker.py",
                "--sandbox-runner", "--tree", "/cand", "--workload-file", "/work/workload.json", "--out-dir", "/work/out",
            ]
            env = None
        else:
            np_site = str(Path(np.__file__).resolve().parent.parent)
            cmd = [
                sys.executable, "-P", str(Path(__file__).resolve()),
                "--sandbox-runner",
                "--tree", str(staged_tree),
                "--workload-file", str(wl_file),
                "--out-dir", str(out_dir),
            ]
            env = {
                "PATH": os.environ.get("PATH", os.defpath),
                "HOME": str(tmp),
                "PYTHONPATH": np_site,
                "NVIDIA_VISIBLE_DEVICES": "void",
                "CUDA_VISIBLE_DEVICES": "",
                "PYTHONDONTWRITEBYTECODE": "1",
                "PYTHONHASHSEED": "0",
            }

        try:
            proc = subprocess.run(
                cmd,
                cwd=str(out_dir),
                env=env,
                capture_output=True,
                text=True,
                timeout=sandbox_timeout_s,
            )
        except subprocess.TimeoutExpired:
            return {
                "valid": False,
                "elapsed_ms": None,
                "profile": {},
                "failure": "latency_limit",
                "tree_sha256": before_digest,
                "workload_sha256": workload_sha,
            }

        if proc.returncode != 0:
            return {
                "valid": False,
                "elapsed_ms": None,
                "profile": {},
                "failure": "invalid_candidate",
                "tree_sha256": before_digest,
                "workload_sha256": workload_sha,
            }

        if tree_digest(staged_tree) != before_digest or tree_digest(tree) != before_digest:
            raise RuntimeError("Candidate source tree mutated during scoring")

        events_path = out_dir / "events.jsonl"
        logprobs_path = out_dir / "logprobs.json"
        trace_path = out_dir / "exec_trace.json"
        if not (events_path.is_file() and logprobs_path.is_file() and trace_path.is_file()):
            return {
                "valid": False,
                "elapsed_ms": None,
                "profile": {},
                "failure": "invalid_candidate",
                "tree_sha256": before_digest,
                "workload_sha256": workload_sha,
            }

        events = [
            json.loads(line)
            for line in events_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        logprobs = json.loads(logprobs_path.read_text(encoding="utf-8"))
        exec_trace = json.loads(trace_path.read_text(encoding="utf-8"))

        try:
            elapsed_ms, profile = _verify_and_price_events(
                events,
                logprobs,
                exec_trace,
                modified_files,
                workload,
                workload_sha,
                cal,
            )
        except _Violation as exc:
            return {
                "valid": False,
                "elapsed_ms": None,
                "profile": {},
                "failure": exc.failure,
                "tree_sha256": before_digest,
                "workload_sha256": workload_sha,
            }

    if tree_digest(tree) != before_digest:
        raise RuntimeError("Candidate source tree changed during pricing")
    if not math.isfinite(elapsed_ms) or elapsed_ms <= 0:
        raise ValueError(f"Invalid elapsed_ms={elapsed_ms}")

    return {
        "valid": True,
        "elapsed_ms": elapsed_ms,
        "profile": profile,
        "failure": None,
        "tree_sha256": before_digest,
        "workload_sha256": workload_sha,
    }


def main(argv: Sequence[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--sandbox-runner", action="store_true", help=argparse.SUPPRESS)
    p.add_argument("--case", choices=("mopd_delta",), default="mopd_delta")
    p.add_argument("--tree", type=Path, required=True)
    p.add_argument("--output", type=Path, default=None)
    p.add_argument("--seed", type=Path, default=None)
    p.add_argument("--workload-file", type=Path, default=None)
    p.add_argument("--out-dir", type=Path, default=None)
    p.add_argument("--cal-dir", type=Path, default=None)
    p.add_argument("--container-image", type=str, default=os.environ.get("MOPD_CONTAINER_IMAGE") or None)
    p.add_argument("--sandbox-timeout", type=int, default=120)
    args = p.parse_args(argv)

    if args.sandbox_runner:
        assert args.workload_file is not None and args.out_dir is not None
        _run_sandbox_inner(args.tree, args.workload_file, args.out_dir)
        return

    if args.output is None:
        raise ValueError("--output is required in trusted scorer mode")

    if args.workload_file is not None:
        workload_bytes = args.workload_file.read_bytes()
    else:
        workload_bytes = sys.stdin.buffer.read()

    cfg_env = os.environ.get("MOPD_WORKER_CONFIG")
    seed_dir = args.seed
    cal_dir = args.cal_dir
    container_image = args.container_image
    if cfg_env:
        cfg = json.loads(Path(cfg_env).read_text(encoding="utf-8"))
        if seed_dir is None and cfg.get("seed"):
            seed_dir = Path(cfg["seed"])
        if cal_dir is None and cfg.get("cal_dir"):
            cal_dir = Path(cfg["cal_dir"])
        if container_image is None and cfg.get("container_image"):
            container_image = cfg["container_image"]

    result = score_tree(
        args.tree,
        workload_bytes,
        seed_dir=seed_dir,
        cal_dir=cal_dir,
        container_image=container_image,
        sandbox_timeout_s=args.sandbox_timeout,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, allow_nan=False, sort_keys=True)


if __name__ == "__main__":
    main()
