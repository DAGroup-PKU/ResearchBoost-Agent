#!/usr/bin/env python3
"""Materialize the frozen `forge_mopd_delta_seed/` source tree and deterministic workloads.

Creates an SGLang/Slime-aligned seed tree with:
  - `slime/backends/sglang_utils/teacher_router.py` (editable baseline FIFO/longest-queue router)
  - `sglang/srt/weight_sync/delta_manager.py`       (editable baseline synchronous delta loader)
  - `switches.json`                                 (editable whitelisted tuning knobs)
  - `forge_mopd_task.txt`                           (neutral engineering problem statement)
  - `manifest.json`                                 (pinned seed metadata)
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
import sys
from typing import Sequence

import numpy as np

EVAL_DIR = Path(__file__).resolve().parent
if str(EVAL_DIR) not in sys.path:
    sys.path.insert(0, str(EVAL_DIR))

from transfer_revision import tree_digest  # noqa: E402

SCHEMA_VERSION = "forge_mopd_seed_v1"

EDITABLE_FILES: tuple[str, ...] = (
    "slime/backends/sglang_utils/teacher_router.py",
    "sglang/srt/weight_sync/delta_manager.py",
    "switches.json",
)

ALLOWED_SWITCH_KEYS: frozenset[str] = frozenset({
    "max_nvme_prefetch",
    "dram_evict_policy",
    "layer_pipe_depth",
    "enable_nvlink_peer_reuse",
    "enable_hbm_double_buffer",
    "switch_queue_threshold",
})

DEFAULT_SWITCHES: dict = {
    "max_nvme_prefetch": 0,
    "dram_evict_policy": "fifo",
    "layer_pipe_depth": 0,
    "enable_nvlink_peer_reuse": False,
    "enable_hbm_double_buffer": False,
    "switch_queue_threshold": 0,
}

# Neutral engineering task specification: describes hardware, interface, constraints, and metric only.
FORGE_MOPD_TASK_TXT = """# Multi-Teacher Delta Serving Optimization

## Objective
Optimize online multi-teacher log-probability scoring on an 8-GPU node while preserving exact numerical outputs, memory limits, and stream synchronization correctness.

Minimize the combined latency metric (in milliseconds):
  score_ms = 0.4 * makespan_ms + 0.4 * mean_group_release_ms + 0.2 * p99_request_latency_ms

## System Architecture
- Hardware: 1 node x 8 GPUs (140 GiB HBM per GPU) interconnected via intra-node NVLink, with per-GPU PCIe Gen5 H2D, a pinned host DRAM staging pool, and a shared local NVMe storage array.
- Base model + teacher deltas: All 32 teachers share a resident base model in HBM (92 GiB). Each teacher differs from the base model by a compressed sparse delta stored on local NVMe (2.5-3.2 GiB per teacher) that expands into a 16 GiB full-weight HBM slot when applied.
- Memory capacities:
  - HBM: room for at most K_HBM = 2 active teacher slots per GPU (plus base weights, transfer staging buffers, and scoring activations).
  - Host pinned DRAM: room for at most K_DRAM = 6 compressed teacher deltas per GPU.
- Workload: Scoring requests for teachers 0..31 arrive online in fixed-size groups. A group is released only once all of its requests are scored and all earlier groups have been released (windowed FIFO). Each request requires scoring across all 24 transformer layers.

## Editable Files
You may modify ONLY:
  1. `slime/backends/sglang_utils/teacher_router.py`
  2. `sglang/srt/weight_sync/delta_manager.py`
  3. `switches.json` (must use existing configuration keys only)

## Runtime Primitives Available to `DeltaManager`
- `runtime.dram_alloc(rank, teacher_id)` / `runtime.dram_free(rank, dram_slot)`
- `runtime.nvme_read_to_dram(rank, teacher_id, dram_slot, async_bg=False) -> event_id`
- `runtime.hbm_alloc_slot(rank, slot_idx)` / `runtime.hbm_free_slot(rank, slot_idx)`
- `runtime.pcie_h2d_delta(rank, teacher_id, dram_slot, hbm_slot, stream="h2d", layer_range=None) -> event_id`
- `runtime.nvlink_peer_copy(dst_rank, src_rank, teacher_id, src_slot, dst_slot, stream="comm", layer_range=None) -> event_id`
- `runtime.gpu_revert_delta(rank, slot_idx, teacher_id, stream="compute", layer_range=None) -> event_id`
- `runtime.gpu_apply_delta(rank, slot_idx, teacher_id, stream="compute", layer_range=None) -> event_id`
- `runtime.sync_event(rank, event_id, target_stream="compute")`
- `runtime.score_layer_batch(rank, teacher_id, slot_idx, requests, layer_range=None, stream="compute")`

## Correctness Requirements
1. Every request must be scored across all layers using its exact teacher weights (base + teacher delta).
2. Reusing an HBM slot for a different teacher requires reverting the previous teacher delta before applying the new teacher delta.
3. Any cross-stream data dependency (NVMe -> H2D, H2D -> compute, NVLink -> compute, compute -> overwrite) must be synchronized via `runtime.sync_event`.
4. Live HBM and pinned host DRAM allocations must stay strictly within capacity limits.
"""

TEACHER_ROUTER_PY = '''"""Baseline teacher router for Slime + SGLang multi-teacher logprob scoring."""
from __future__ import annotations


class TeacherRouter:
    """Baseline online router: stays on the current resident teacher if queued, else picks longest queue."""

    def __init__(
        self,
        n_ranks: int,
        node_size: int,
        n_teachers: int,
        k_hbm: int,
        k_dram: int,
        delta_bytes: list[int],
        switches: dict,
    ):
        self.n_ranks = int(n_ranks)
        self.node_size = int(node_size)
        self.n_teachers = int(n_teachers)
        self.k_hbm = int(k_hbm)
        self.k_dram = int(k_dram)
        self.delta_bytes = list(delta_bytes)
        self.switches = dict(switches)

    def select_action(self, state: dict) -> dict:
        """Choose target teacher and optional prefetch hints for `state["active_rank"]`."""
        rank = int(state["active_rank"])
        queue_lens = state["queue_lens"]
        hbm_slots = state["hbm_slots"][rank]

        # Stay on the teacher currently in slot 0 if it still has queued requests.
        cur = hbm_slots[0] if hbm_slots else None
        if cur is not None and queue_lens[cur] > 0:
            target = cur
        else:
            # Otherwise pick the teacher with the longest waiting queue.
            target = max(range(self.n_teachers), key=lambda t: (queue_lens[t], -t))

        return {
            "target_teacher": int(target),
            "prefetch_dram": [],
            "prefetch_hbm": None,
        }
'''

DELTA_MANAGER_PY = '''"""Baseline synchronous delta weight manager for SGLang multi-teacher serving."""
from __future__ import annotations

from collections import deque


class DeltaManager:
    """Baseline manager: uses a single HBM slot with synchronous NVMe -> DRAM -> HBM loading."""

    def __init__(self, runtime, switches: dict):
        self.rt = runtime
        self.switches = dict(switches)
        self.n_ranks = int(runtime.n_ranks)
        self.n_layers = int(runtime.n_layers)
        self.k_hbm = int(runtime.k_hbm)
        self.k_dram = int(runtime.k_dram)

        # Track per-rank HBM slot contents: slot_idx -> teacher_id or None
        self.hbm_teacher: list[list[int | None]] = [[None] * self.k_hbm for _ in range(self.n_ranks)]
        # Track per-rank pinned DRAM cache: teacher_id -> (dram_slot, ready_event_id | None)
        self.dram_map: list[dict[int, tuple[int, str | None]]] = [{} for _ in range(self.n_ranks)]
        self.dram_fifo: list[deque[int]] = [deque() for _ in range(self.n_ranks)]

    def on_init(self) -> None:
        """Initialize slot 0 on every rank with its starting teacher."""
        for r in range(self.n_ranks):
            init_t = r % self.rt.n_teachers
            self.rt.hbm_alloc_slot(r, 0)
            dram_slot = self.rt.dram_alloc(r, init_t)
            ev_nvme = self.rt.nvme_read_to_dram(r, init_t, dram_slot, async_bg=False)
            self.rt.sync_event(r, ev_nvme, target_stream="h2d")
            ev_h2d = self.rt.pcie_h2d_delta(r, init_t, dram_slot, 0, stream="h2d")
            self.rt.sync_event(r, ev_h2d, target_stream="compute")
            self.rt.gpu_apply_delta(r, 0, init_t, stream="compute")
            self.hbm_teacher[r][0] = init_t
            self.dram_map[r][init_t] = (dram_slot, None)
            self.dram_fifo[r].append(init_t)

    def _ensure_in_dram(self, rank: int, teacher_id: int, *, async_bg: bool = False) -> tuple[int, str | None]:
        """Ensure `teacher_id` delta is staged in `rank`'s pinned host DRAM pool (FIFO eviction)."""
        if teacher_id in self.dram_map[rank]:
            return self.dram_map[rank][teacher_id]

        while len(self.dram_map[rank]) >= self.k_dram and self.dram_fifo[rank]:
            victim = self.dram_fifo[rank].popleft()
            v_slot, _ = self.dram_map[rank].pop(victim)
            self.rt.dram_free(rank, v_slot)

        dram_slot = self.rt.dram_alloc(rank, teacher_id)
        ev_nvme = self.rt.nvme_read_to_dram(rank, teacher_id, dram_slot, async_bg=async_bg)
        self.dram_map[rank][teacher_id] = (dram_slot, ev_nvme)
        self.dram_fifo[rank].append(teacher_id)
        return dram_slot, ev_nvme

    def ensure_teacher_ready_and_score(
        self,
        rank: int,
        teacher_id: int,
        requests: list[dict],
    ) -> int:
        """Synchronously load `teacher_id` into HBM slot 0 (if not resident) and score `requests`."""
        slot_idx = 0
        current = self.hbm_teacher[rank][slot_idx]

        if current != teacher_id:
            if current is not None:
                self.rt.gpu_revert_delta(rank, slot_idx, current, stream="compute")
            dram_slot, ev_nvme = self._ensure_in_dram(rank, teacher_id, async_bg=False)
            if ev_nvme is not None:
                self.rt.sync_event(rank, ev_nvme, target_stream="h2d")
                self.dram_map[rank][teacher_id] = (dram_slot, None)
            ev_h2d = self.rt.pcie_h2d_delta(rank, teacher_id, dram_slot, slot_idx, stream="h2d")
            self.rt.sync_event(rank, ev_h2d, target_stream="compute")
            self.rt.gpu_apply_delta(rank, slot_idx, teacher_id, stream="compute")
            self.hbm_teacher[rank][slot_idx] = teacher_id

        self.rt.score_layer_batch(
            rank,
            teacher_id,
            slot_idx,
            requests,
            layer_range=(0, self.n_layers),
            stream="compute",
        )
        return slot_idx

    def prefetch_dram_teachers(self, rank: int, teacher_ids: list[int]) -> None:
        """Optional background NVMe -> DRAM prefetching."""
        limit = int(self.switches.get("max_nvme_prefetch", 0))
        if limit <= 0:
            return
        for tid in teacher_ids[:limit]:
            if tid not in self.dram_map[rank]:
                self._ensure_in_dram(rank, int(tid), async_bg=True)

    def prefetch_hbm_slot(self, rank: int, teacher_id: int | None, active_slot: int) -> None:
        """Optional asynchronous HBM prefetch into a secondary slot (unused in baseline)."""
        return None

    def get_hbm_slots(self) -> list[list[int | None]]:
        return [list(slots) for slots in self.hbm_teacher]
'''


def materialize_seed(dest: Path, *, overwrite: bool = True) -> str:
    """Materialize the frozen `forge_mopd_delta_seed/` directory and return its `tree_digest`."""
    dest = Path(dest).resolve()
    if dest.exists():
        if not overwrite:
            raise FileExistsError(dest)
        shutil.rmtree(dest)

    files: dict[str, str] = {
        "slime/__init__.py": '"""Slime backend package (Forge-v2 mopd_delta seed)."""\n',
        "slime/backends/__init__.py": '"""Slime backends."""\n',
        "slime/backends/sglang_utils/__init__.py": '"""Slime SGLang teacher routing utilities."""\n',
        "slime/backends/sglang_utils/teacher_router.py": TEACHER_ROUTER_PY,
        "sglang/__init__.py": '"""SGLang package (Forge-v2 mopd_delta seed)."""\n',
        "sglang/srt/__init__.py": '"""SGLang runtime."""\n',
        "sglang/srt/weight_sync/__init__.py": '"""SGLang weight synchronization and delta management."""\n',
        "sglang/srt/weight_sync/delta_manager.py": DELTA_MANAGER_PY,
        "switches.json": json.dumps(DEFAULT_SWITCHES, indent=2, sort_keys=True) + "\n",
        "forge_mopd_task.txt": FORGE_MOPD_TASK_TXT,
        "manifest.json": json.dumps(
            {
                "schema": SCHEMA_VERSION,
                "editable_files": list(EDITABLE_FILES),
                "allowed_switch_keys": sorted(ALLOWED_SWITCH_KEYS),
            },
            indent=2,
            sort_keys=True,
        )
        + "\n",
    }

    for rel, content in files.items():
        path = dest / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")

    return tree_digest(dest)


def make_workload(
    *,
    name: str = "zipf_shift",
    seed: int = 42,
    n_ranks: int = 8,
    node_size: int = 8,
    n_teachers: int = 32,
    n_layers: int = 24,
    k_hbm: int = 2,
    k_dram: int = 6,
    score_batch_size: int = 8,
    n_groups: int = 32,
    group_size: int = 4,
    zipf_s: float = 1.35,
    shift_at: int = 16,
    arrival_step_ms: float = 28.0,
    min_delta_gib: float = 2.5,
    max_delta_gib: float = 3.2,
    hbm_capacity_gib: float = 140.0,
    base_model_gib: float = 92.0,
    expert_full_gib: float = 16.0,
) -> bytes:
    """Create a deterministic serialized JSON workload payload for `mopd_delta`."""
    rng = np.random.default_rng(seed)
    probs1 = 1.0 / (np.arange(1, n_teachers + 1, dtype=np.float64) ** zipf_s)
    probs1 /= probs1.sum()
    perm = rng.permutation(n_teachers)
    probs2 = probs1[perm]

    gib = 2**30
    delta_bytes = [
        ((int(float(rng.uniform(min_delta_gib, max_delta_gib)) * gib) + 4095) // 4096) * 4096
        for _ in range(n_teachers)
    ]

    requests = []
    rid = 0
    for gid in range(n_groups):
        p = probs1 if gid < shift_at else probs2
        arr_ms = float(gid * arrival_step_ms + rng.uniform(0.0, 5.0))
        for _ in range(group_size):
            tid = int(rng.choice(n_teachers, p=p))
            toks = int(rng.integers(1536, 3072))
            pseed = int(rng.integers(1, 2**31 - 1))
            requests.append(
                {
                    "rid": rid,
                    "gid": gid,
                    "teacher_id": tid,
                    "tokens": toks,
                    "arr_us": round(arr_ms * 1000.0, 3),
                    "prompt_seed": pseed,
                }
            )
            rid += 1

    payload = {
        "schema": "forge_mopd_workload_v1",
        "name": name,
        "seed": int(seed),
        "n_ranks": int(n_ranks),
        "node_size": int(node_size),
        "n_teachers": int(n_teachers),
        "n_layers": int(n_layers),
        "k_hbm": int(k_hbm),
        "k_dram": int(k_dram),
        "score_batch_size": int(score_batch_size),
        "hbm_capacity_gib": float(hbm_capacity_gib),
        "base_model_gib": float(base_model_gib),
        "expert_full_gib": float(expert_full_gib),
        "teacher_delta_bytes": delta_bytes,
        "n_groups": int(n_groups),
        "group_size": int(group_size),
        "requests": requests,
    }
    return json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")


def main(argv: Sequence[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True, help="Directory to write forge_mopd_delta_seed")
    p.add_argument("--workload-out", type=Path, default=None, help="Optional path to emit a sample public workload JSON")
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args(argv)

    digest = materialize_seed(args.output, overwrite=True)
    print(json.dumps({"seed_dir": str(args.output.resolve()), "seed_sha256": digest}, indent=2))
    if args.workload_out is not None:
        args.workload_out.parent.mkdir(parents=True, exist_ok=True)
        args.workload_out.write_bytes(make_workload(seed=args.seed))


if __name__ == "__main__":
    main()
