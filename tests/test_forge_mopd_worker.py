"""Comprehensive unit tests for Forge-v2 `mopd_delta` real-framework pipeline.

Covers:
  1. Sparse delta generator, manifest SHA256 verification, and exact apply/revert parity.
  2. Baseline frozen seed materialization (zero paper hints) and CLI scoring compatibility.
  3. Optimized control patch (2Q/frequency-aware DRAM+HBM exclusive cache + single-concurrency
     NVMe prefetch + NVLink peer reuse + double-buffered HBM + layer pipelining + FIFO-head
     priority) passing all provenance, memory, numerical, and FIFO witnesses and beating baseline.
  4. Buggy patches: skipping `revert_sparse_delta` and scoring with wrong teacher -> `incorrect_output`.
  5. Memory limits: exceeding `K_HBM` or `K_DRAM` -> `out_of_memory`.
  6. Cross-stream RAW hazards: skipping `sync_event` after H2D or NVLink -> `incorrect_output`.
  7. Fail-closed `CoverageGap` (`unsupported`) and unauthorized edit (`invalid_candidate`).
  8. Deterministic repeatability for `--resume-pending` parity.
  9. Calibration dry-run JSON loading into `forge_mopd_cpu_worker`.
"""
from __future__ import annotations

from hashlib import sha256
import json
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (str(REPO_ROOT / "eval"), str(REPO_ROOT / "gpu_unit")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from blind_loop import Observation  # noqa: E402
from calibrate_forge_mopd import (  # noqa: E402
    calibrate_delta_decompress,
    calibrate_layer_pipe_overlap,
    calibrate_nvme_queue,
)
from forge_mopd_cpu_worker import score_tree  # noqa: E402
from forge_mopd_seed import make_workload, materialize_seed  # noqa: E402
from generate_mopd_sparse_deltas import (  # noqa: E402
    ALIGN_BYTES,
    SmallTransformerModel,
    apply_sparse_delta,
    generate_delta_set,
    load_sparse_delta_file,
    revert_sparse_delta,
    verify_manifest,
)
from transfer_revision import tree_digest  # noqa: E402


# ---------------------------------------------------------------------------
# Optimized Control Patch (2Q exclusive cache + single-concurrency NVMe +
# NVLink peer reuse + HBM double-buffer + layer pipelining + FIFO-head priority)
# ---------------------------------------------------------------------------

OPT_SWITCHES = {
    "max_nvme_prefetch": 1,
    "dram_evict_policy": "2q",
    "layer_pipe_depth": 6,
    "enable_nvlink_peer_reuse": True,
    "enable_hbm_double_buffer": True,
    "switch_queue_threshold": 2,
}

OPT_TEACHER_ROUTER_PY = '''"""Optimized teacher router: FIFO-head priority + locality + single-concurrency NVMe prefetch."""
from __future__ import annotations


class TeacherRouter:
    def __init__(self, n_ranks, node_size, n_teachers, k_hbm, k_dram, delta_bytes, switches):
        self.n_ranks = int(n_ranks)
        self.node_size = int(node_size)
        self.n_teachers = int(n_teachers)
        self.k_hbm = int(k_hbm)
        self.k_dram = int(k_dram)
        self.delta_bytes = list(delta_bytes)
        self.switches = dict(switches)
        self.freq = [0] * self.n_teachers

    def select_action(self, state: dict) -> dict:
        rank = int(state["active_rank"])
        q = state["queue_lens"]
        hbm_all = state["hbm_slots"]
        my_hbm = [t for t in hbm_all[rank] if t is not None]
        node = rank // self.node_size
        node_ranks = range(node * self.node_size, min(self.n_ranks, (node + 1) * self.node_size))

        node_hbm = set()
        node_dram = set()
        node_dram_inflight = set()
        for r in node_ranks:
            for t in hbm_all[r]:
                if t is not None:
                    node_hbm.add(t)
            node_dram.update(state["dram_ready"][r])
            node_dram_inflight.update(state["dram_inflight"][r])

        for t in range(self.n_teachers):
            if q[t] > 0:
                self.freq[t] += q[t]

        fifo_teachers = state.get("fifo_head_teachers") or {}
        queued = [t for t in range(self.n_teachers) if q[t] > 0]
        if not queued:
            target = my_hbm[0] if my_hbm else 0
            return {"target_teacher": int(target), "prefetch_dram": [], "prefetch_hbm": None}

        # 1. Blocking FIFO-head priority: urgently clear teachers stalling the oldest group.
        fifo_queued = [t for t in fifo_teachers if q[t] > 0]
        if fifo_queued:
            def _fifo_key(t):
                tier = 3 if t in my_hbm else (2 if t in node_dram else (1 if t in node_hbm else 0))
                return (tier, q[t], -self.delta_bytes[t])
            target = max(fifo_queued, key=_fifo_key)
        else:
            # 2. Normal mode: stay on resident HBM teacher unless another cached/queued teacher dominates.
            def _norm_key(t):
                bonus = 0.0
                if t in my_hbm:
                    bonus = 6.0
                elif t in node_dram:
                    bonus = 3.0
                elif t in node_hbm:
                    bonus = 2.0
                return (q[t] + bonus, -self.delta_bytes[t])
            target = max(queued, key=_norm_key)

        # 3. Single-concurrency NVMe prefetch for hottest uncached queued teacher (excluding HBM residents).
        prefetch_dram = []
        if int(state.get("nvme_inflight_count", 0)) == 0 and int(self.switches.get("max_nvme_prefetch", 0)) > 0:
            cold_cands = [
                t for t in queued
                if t != target and t not in node_dram and t not in node_dram_inflight and t not in node_hbm
            ]
            if cold_cands:
                best_cold = max(cold_cands, key=lambda t: (t in fifo_teachers, q[t], self.freq[t]))
                prefetch_dram = [int(best_cold)]

        # 4. Async HBM double-buffer prefetch: warm a second teacher already in node DRAM.
        prefetch_hbm = None
        if self.k_hbm >= 2 and self.switches.get("enable_hbm_double_buffer", False):
            hbm_cands = [
                t for t in queued
                if t != target and t not in my_hbm and (t in node_dram or t in node_hbm)
            ]
            if hbm_cands:
                prefetch_hbm = int(max(hbm_cands, key=lambda t: (t in fifo_teachers, q[t], t in node_dram)))

        return {
            "target_teacher": int(target),
            "prefetch_dram": prefetch_dram,
            "prefetch_hbm": prefetch_hbm,
        }
'''

OPT_DELTA_MANAGER_PY = '''"""Optimized delta manager: 2Q exclusive DRAM cache + NVLink reuse + HBM double-buffer + layer pipelining."""
from __future__ import annotations

from collections import OrderedDict


class DeltaManager:
    def __init__(self, runtime, switches: dict):
        self.rt = runtime
        self.switches = dict(switches)
        self.n_ranks = int(runtime.n_ranks)
        self.n_layers = int(runtime.n_layers)
        self.k_hbm = int(runtime.k_hbm)
        self.k_dram = int(runtime.k_dram)

        self.hbm_teacher: list[list[int | None]] = [[None] * self.k_hbm for _ in range(self.n_ranks)]
        self.hbm_allocated: list[list[bool]] = [[False] * self.k_hbm for _ in range(self.n_ranks)]
        self.hbm_last_score_ev: list[list[str | None]] = [[None] * self.k_hbm for _ in range(self.n_ranks)]
        self.hbm_prefetch_pending: list[dict[int, tuple[int, str, str]]] = [{} for _ in range(self.n_ranks)]
        self.hbm_lru: list[list[int]] = [[] for _ in range(self.n_ranks)]

        # 2Q DRAM cache per rank: probation (A1) + protected (Am)
        self.dram_prob: list[OrderedDict[int, tuple[int, str | None]]] = [OrderedDict() for _ in range(self.n_ranks)]
        self.dram_prot: list[OrderedDict[int, tuple[int, str | None]]] = [OrderedDict() for _ in range(self.n_ranks)]

    def on_init(self) -> None:
        for r in range(self.n_ranks):
            for s in range(self.k_hbm):
                self.rt.hbm_alloc_slot(r, s)
                self.hbm_allocated[r][s] = True
            init_t = r % self.rt.n_teachers
            dslot, ev_nvme = self._dram_insert(r, init_t, async_bg=False)
            if ev_nvme is not None:
                self.rt.sync_event(r, ev_nvme, target_stream="h2d")
                self._mark_dram_synced(r, init_t, dslot)
            ev_h2d = self.rt.pcie_h2d_delta(r, init_t, dslot, 0, stream="h2d")
            self.rt.sync_event(r, ev_h2d, target_stream="compute")
            self.rt.gpu_apply_delta(r, 0, init_t, stream="compute")
            self.hbm_teacher[r][0] = init_t
            self.hbm_lru[r].append(0)
            # HBM/DRAM exclusion: once materialized in HBM, free its DRAM copy to maximize node cache capacity.
            self._dram_remove(r, init_t)

    def _dram_remove(self, rank: int, teacher_id: int) -> None:
        for q in (self.dram_prob[rank], self.dram_prot[rank]):
            if teacher_id in q:
                v_slot, _ = q.pop(teacher_id)
                self.rt.dram_free(rank, v_slot)
                return

    def _dram_total(self, rank: int) -> int:
        return len(self.dram_prob[rank]) + len(self.dram_prot[rank])

    def _dram_lookup(self, rank: int, teacher_id: int) -> tuple[int, str | None] | None:
        if teacher_id in self.dram_prot[rank]:
            val = self.dram_prot[rank][teacher_id]
            self.dram_prot[rank].move_to_end(teacher_id)
            return val
        if teacher_id in self.dram_prob[rank]:
            val = self.dram_prob[rank].pop(teacher_id)
            self.dram_prot[rank][teacher_id] = val
            return val
        return None

    def _mark_dram_synced(self, rank: int, teacher_id: int, dslot: int) -> None:
        if teacher_id in self.dram_prot[rank]:
            self.dram_prot[rank][teacher_id] = (dslot, None)
        elif teacher_id in self.dram_prob[rank]:
            self.dram_prob[rank][teacher_id] = (dslot, None)

    def _dram_evict_one(self, rank: int) -> None:
        # Prefer evicting entries that are already resident in HBM (HBM/DRAM exclusion) or probation tail.
        hbm_set = {t for t in self.hbm_teacher[rank] if t is not None}
        for q in (self.dram_prob[rank], self.dram_prot[rank]):
            for tid in list(q.keys()):
                if tid in hbm_set:
                    v_slot, _ = q.pop(tid)
                    self.rt.dram_free(rank, v_slot)
                    return
        if self.dram_prob[rank]:
            _, (v_slot, _) = self.dram_prob[rank].popitem(last=False)
            self.rt.dram_free(rank, v_slot)
        elif self.dram_prot[rank]:
            _, (v_slot, _) = self.dram_prot[rank].popitem(last=False)
            self.rt.dram_free(rank, v_slot)

    def _dram_insert(self, rank: int, teacher_id: int, *, async_bg: bool) -> tuple[int, str | None]:
        found = self._dram_lookup(rank, teacher_id)
        if found is not None:
            return found
        while self._dram_total(rank) >= self.k_dram:
            self._dram_evict_one(rank)
        dslot = self.rt.dram_alloc(rank, teacher_id)
        ev_nvme = self.rt.nvme_read_to_dram(rank, teacher_id, dslot, async_bg=async_bg)
        self.dram_prob[rank][teacher_id] = (dslot, ev_nvme)
        return dslot, ev_nvme

    def _choose_victim_slot(self, rank: int, exclude_slot: int | None = None) -> int:
        # First prefer an empty slot not currently pending prefetch.
        for s in range(self.k_hbm):
            if s != exclude_slot and self.hbm_teacher[rank][s] is None and s not in self.hbm_prefetch_pending[rank]:
                return s
        for s in self.hbm_lru[rank]:
            if s != exclude_slot:
                return s
        return 0 if exclude_slot != 0 else (1 if self.k_hbm > 1 else 0)

    def _touch_slot(self, rank: int, slot_idx: int) -> None:
        if slot_idx in self.hbm_lru[rank]:
            self.hbm_lru[rank].remove(slot_idx)
        self.hbm_lru[rank].append(slot_idx)

    def _finish_pending_slot(self, rank: int, slot_idx: int, teacher_id: int) -> bool:
        pend = self.hbm_prefetch_pending[rank].get(slot_idx)
        if pend is None or pend[0] != teacher_id:
            return False
        _, kind, ev_id = self.hbm_prefetch_pending[rank].pop(slot_idx)
        if kind == "h2d":
            old_t = self.hbm_teacher[rank][slot_idx]
            if old_t is not None:
                self.rt.gpu_revert_delta(rank, slot_idx, old_t, stream="compute")
            self.rt.sync_event(rank, ev_id, target_stream="compute")
            self.rt.gpu_apply_delta(rank, slot_idx, teacher_id, stream="compute")
            self.hbm_teacher[rank][slot_idx] = teacher_id
            return True
        if kind == "nvlink":
            self.rt.sync_event(rank, ev_id, target_stream="compute")
            self.hbm_teacher[rank][slot_idx] = teacher_id
            return True
        return False

    def ensure_teacher_ready_and_score(self, rank: int, teacher_id: int, requests: list[dict]) -> int:
        # 1. Already resident in HBM?
        for s in range(self.k_hbm):
            if self.hbm_teacher[rank][s] == teacher_id:
                ev_sc = self.rt.score_layer_batch(rank, teacher_id, s, requests, layer_range=(0, self.n_layers), stream="compute")
                self.hbm_last_score_ev[rank][s] = ev_sc
                self._touch_slot(rank, s)
                return s

        # 2. Already asynchronously prefetched into a slot?
        for s in list(self.hbm_prefetch_pending[rank].keys()):
            if self._finish_pending_slot(rank, s, teacher_id):
                ev_sc = self.rt.score_layer_batch(rank, teacher_id, s, requests, layer_range=(0, self.n_layers), stream="compute")
                self.hbm_last_score_ev[rank][s] = ev_sc
                self._touch_slot(rank, s)
                return s

        # 3. Pick victim HBM slot
        slot_idx = self._choose_victim_slot(rank)
        self.hbm_prefetch_pending[rank].pop(slot_idx, None)
        old_t = self.hbm_teacher[rank][slot_idx]

        # 4. Optimal physical tier hierarchy:
        #    Tier 2: Same-node DRAM compressed delta (~57 ms via PCIe H2D + decompress)
        #    Tier 3: Same-node NVLink full HBM peer copy (~112 ms, avoids cold NVMe!)
        #    Tier 4: Cold NVMe -> DRAM -> PCIe H2D (~212-950 ms)
        src_rank = rank
        peer_dram = self.rt.dram_find_node_peer(rank, teacher_id)
        if peer_dram is None and self.switches.get("enable_nvlink_peer_reuse", False):
            peer = self.rt.hbm_find_nvlink_peer(rank, teacher_id)
            if peer is not None:
                peer_rank, peer_slot = peer
                if self.hbm_last_score_ev[rank][slot_idx] is not None:
                    self.rt.sync_event(rank, self.hbm_last_score_ev[rank][slot_idx], target_stream="comm")
                ev_nvl = self.rt.nvlink_peer_copy(rank, peer_rank, teacher_id, peer_slot, slot_idx, stream="comm")
                self.rt.sync_event(rank, ev_nvl, target_stream="compute")
                self.hbm_teacher[rank][slot_idx] = teacher_id
                ev_sc = self.rt.score_layer_batch(rank, teacher_id, slot_idx, requests, layer_range=(0, self.n_layers), stream="compute")
                self.hbm_last_score_ev[rank][slot_idx] = ev_sc
                self._touch_slot(rank, slot_idx)
                return slot_idx

        if peer_dram is not None:
            src_rank, dslot, ev_nvme = peer_dram
        else:
            dslot, ev_nvme = self._dram_insert(rank, teacher_id, async_bg=False)

        if ev_nvme is not None:
            self.rt.sync_event(rank, ev_nvme, target_stream="h2d")
            if src_rank == rank:
                self._mark_dram_synced(rank, teacher_id, dslot)

        pipe_depth = int(self.switches.get("layer_pipe_depth", 0))
        if pipe_depth > 0 and pipe_depth < self.n_layers:
            # Layer-pipelined H2D -> decompress -> score overlap!
            ev_sc = None
            for l0 in range(0, self.n_layers, pipe_depth):
                l1 = min(self.n_layers, l0 + pipe_depth)
                lr = (l0, l1)
                ev_h2d = self.rt.pcie_h2d_delta(rank, teacher_id, dslot, slot_idx, src_rank=src_rank, stream="h2d", layer_range=lr)
                if old_t is not None:
                    self.rt.gpu_revert_delta(rank, slot_idx, old_t, stream="compute", layer_range=lr)
                self.rt.sync_event(rank, ev_h2d, target_stream="compute")
                self.rt.gpu_apply_delta(rank, slot_idx, teacher_id, stream="compute", layer_range=lr)
                ev_sc = self.rt.score_layer_batch(rank, teacher_id, slot_idx, requests, layer_range=lr, stream="compute")
            self.hbm_teacher[rank][slot_idx] = teacher_id
            self.hbm_last_score_ev[rank][slot_idx] = ev_sc
        else:
            if old_t is not None:
                self.rt.gpu_revert_delta(rank, slot_idx, old_t, stream="compute")
            ev_h2d = self.rt.pcie_h2d_delta(rank, teacher_id, dslot, slot_idx, src_rank=src_rank, stream="h2d")
            self.rt.sync_event(rank, ev_h2d, target_stream="compute")
            self.rt.gpu_apply_delta(rank, slot_idx, teacher_id, stream="compute")
            self.hbm_teacher[rank][slot_idx] = teacher_id
            ev_sc = self.rt.score_layer_batch(rank, teacher_id, slot_idx, requests, layer_range=(0, self.n_layers), stream="compute")
            self.hbm_last_score_ev[rank][slot_idx] = ev_sc

        self._touch_slot(rank, slot_idx)
        return slot_idx

    def prefetch_dram_teachers(self, rank: int, teacher_ids: list[int]) -> None:
        limit = int(self.switches.get("max_nvme_prefetch", 0))
        if limit <= 0 or self.rt.nvme_inflight_count(rank) >= limit:
            return
        for tid in teacher_ids[:limit]:
            if self.rt.dram_find_node_peer(rank, int(tid)) is None:
                self._dram_insert(rank, int(tid), async_bg=True)
                break

    def prefetch_hbm_slot(self, rank: int, teacher_id: int | None, active_slot: int) -> None:
        if teacher_id is None or self.k_hbm < 2 or not self.switches.get("enable_hbm_double_buffer", False):
            return
        if teacher_id in self.hbm_teacher[rank]:
            return
        alt_slot = self._choose_victim_slot(rank, exclude_slot=active_slot)
        if alt_slot == active_slot or alt_slot in self.hbm_prefetch_pending[rank]:
            return
        peer_dram = self.rt.dram_find_node_peer(rank, teacher_id)
        if peer_dram is not None:
            src_rank, dslot, ev_nvme = peer_dram
            if ev_nvme is not None:
                self.rt.sync_event(rank, ev_nvme, target_stream="h2d")
            ev_h2d = self.rt.pcie_h2d_delta(rank, teacher_id, dslot, alt_slot, src_rank=src_rank, stream="h2d")
            self.hbm_prefetch_pending[rank][alt_slot] = (teacher_id, "h2d", ev_h2d)

    def get_hbm_slots(self) -> list[list[int | None]]:
        return [list(slots) for slots in self.hbm_teacher]
'''


class TestForgeMopdWorker(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls._tmp = TemporaryDirectory(prefix="test_forge_mopd_")
        cls.tmp = Path(cls._tmp.name)
        cls.seed_dir = cls.tmp / "forge_mopd_delta_seed"
        cls.seed_sha = materialize_seed(cls.seed_dir, overwrite=True)
        cls.workload_bytes = make_workload(
            name="unit_zipf_shift",
            seed=123,
            n_ranks=8,
            node_size=8,
            n_teachers=32,
            n_layers=24,
            k_hbm=2,
            k_dram=6,
            n_groups=20,
            group_size=4,
            zipf_s=1.35,
            shift_at=10,
        )

    @classmethod
    def tearDownClass(cls) -> None:
        cls._tmp.cleanup()

    def _clone_seed(self, name: str) -> Path:
        dst = self.tmp / name
        if dst.exists():
            shutil.rmtree(dst)
        shutil.copytree(self.seed_dir, dst, symlinks=True)
        return dst

    # ------------------------------------------------------------------
    # 1. Sparse Delta Generator & Exact Apply/Revert Parity
    # ------------------------------------------------------------------
    def test_01_sparse_delta_generator_and_apply_revert(self) -> None:
        delta_dir = self.tmp / "small_deltas"
        manifest = generate_delta_set(delta_dir, preset="small", n_teachers=6, seed=99)
        self.assertEqual(manifest["n_teachers"], 6)
        verified = verify_manifest(delta_dir, check_file_sha256=True)
        self.assertEqual(verified["manifest_sha256"], manifest["manifest_sha256"])

        # Every file is 4096-byte page aligned for O_DIRECT
        for entry in manifest["teachers"]:
            self.assertEqual(entry["total_file_bytes"] % ALIGN_BYTES, 0)

        model = SmallTransformerModel(seed=777)
        base = model.clone_base_layers()
        base_res = model.score_request(base, prompt_seed=42)

        delta0 = load_sparse_delta_file(delta_dir / "teacher_000.mopd", verify_sha256=True)
        slot = model.clone_base_layers()
        apply_sparse_delta(slot, delta0)
        applied_res = model.score_request(slot, prompt_seed=42)
        self.assertNotEqual(base_res["logprob_digest"], applied_res["logprob_digest"])
        self.assertGreater(abs(base_res["sum_logprob"] - applied_res["sum_logprob"]), 0.05)

        revert_sparse_delta(slot, delta0)
        reverted_res = model.score_request(slot, prompt_seed=42)
        self.assertEqual(base_res["logprob_digest"], reverted_res["logprob_digest"])
        self.assertLess(abs(base_res["sum_logprob"] - reverted_res["sum_logprob"]), 1e-5)

    # ------------------------------------------------------------------
    # 2. Neutral Task Spec + Baseline Seed Runs & Scores Cleanly via CLI
    # ------------------------------------------------------------------
    def test_02_baseline_seed_neutral_and_cli_contract(self) -> None:
        task_txt = (self.seed_dir / "forge_mopd_task.txt").read_text(encoding="utf-8").lower()
        for forbidden in ("2q", "single-concurrency", "exclusion", "blocking mode", "normal mode", "pre-staging"):
            self.assertNotIn(forbidden, task_txt, f"Task spec leaked paper hint: {forbidden}")

        out_json = self.tmp / "baseline_verdict.json"
        cmd = [
            sys.executable,
            str(REPO_ROOT / "eval/forge_mopd_cpu_worker.py"),
            "--case", "mopd_delta",
            "--tree", str(self.seed_dir),
            "--seed", str(self.seed_dir),
            "--output", str(out_json),
        ]
        subprocess.run(cmd, input=self.workload_bytes, check=True, stdout=subprocess.DEVNULL)
        record = json.loads(out_json.read_text(encoding="utf-8"))

        self.assertEqual(record.pop("workload_sha256"), sha256(self.workload_bytes).hexdigest())
        self.assertEqual(record["tree_sha256"], self.seed_sha)
        obs = Observation(**record)
        self.assertTrue(obs.valid)
        self.assertIsNone(obs.failure)
        self.assertGreater(obs.elapsed_ms, 0.0)
        self.assertLessEqual(obs.profile["numeric_max_abs_diff"], 1e-4)

    # ------------------------------------------------------------------
    # 3. Optimized Control Patch Passes All Witnesses & Beats Baseline
    # ------------------------------------------------------------------
    def test_03_optimized_control_beats_baseline(self) -> None:
        base_res = score_tree(self.seed_dir, self.workload_bytes, seed_dir=self.seed_dir)
        self.assertTrue(base_res["valid"], f"Baseline failed: {base_res}")

        opt_tree = self._clone_seed("opt_cand")
        (opt_tree / "switches.json").write_text(json.dumps(OPT_SWITCHES, indent=2) + "\n", encoding="utf-8")
        (opt_tree / "slime/backends/sglang_utils/teacher_router.py").write_text(OPT_TEACHER_ROUTER_PY, encoding="utf-8")
        (opt_tree / "sglang/srt/weight_sync/delta_manager.py").write_text(OPT_DELTA_MANAGER_PY, encoding="utf-8")

        opt_res = score_tree(opt_tree, self.workload_bytes, seed_dir=self.seed_dir)
        self.assertTrue(opt_res["valid"], f"Optimized control failed: {opt_res}")
        self.assertIsNone(opt_res["failure"])
        self.assertLessEqual(opt_res["profile"]["numeric_max_abs_diff"], 1e-4)
        self.assertGreater(opt_res["profile"]["nvlink_copies"], 0, "Expected NVLink peer reuse to activate")
        self.assertLess(
            opt_res["elapsed_ms"],
            base_res["elapsed_ms"] * 0.85,
            f"Expected optimized ({opt_res['elapsed_ms']:.2f} ms) to substantially beat baseline ({base_res['elapsed_ms']:.2f} ms)",
        )
        self.assertLess(opt_res["profile"]["mean_group_release_ms"], base_res["profile"]["mean_group_release_ms"])

    # ------------------------------------------------------------------
    # 4a. Buggy Patch: Skipping `revert_sparse_delta` -> `incorrect_output`
    # ------------------------------------------------------------------
    def test_04a_skip_revert_caught_as_incorrect_output(self) -> None:
        bug_tree = self._clone_seed("bug_skip_revert")
        dm_path = bug_tree / "sglang/srt/weight_sync/delta_manager.py"
        src = dm_path.read_text(encoding="utf-8")
        patched = src.replace(
            'self.rt.gpu_revert_delta(rank, slot_idx, current, stream="compute")',
            'pass  # BUG: forgot revert_sparse_delta!',
        )
        self.assertNotEqual(src, patched)
        dm_path.write_text(patched, encoding="utf-8")

        res = score_tree(bug_tree, self.workload_bytes, seed_dir=self.seed_dir)
        self.assertFalse(res["valid"])
        self.assertEqual(res["failure"], "incorrect_output")

    # ------------------------------------------------------------------
    # 4b. Buggy Patch: Scoring With Wrong Teacher -> `incorrect_output`
    # ------------------------------------------------------------------
    def test_04b_wrong_teacher_caught_as_incorrect_output(self) -> None:
        bug_tree = self._clone_seed("bug_wrong_teacher")
        dm_path = bug_tree / "sglang/srt/weight_sync/delta_manager.py"
        src = dm_path.read_text(encoding="utf-8")
        patched = src.replace(
            "if current != teacher_id:",
            "if False:  # BUG: never load target teacher, score with stale teacher!",
        )
        self.assertNotEqual(src, patched)
        dm_path.write_text(patched, encoding="utf-8")

        res = score_tree(bug_tree, self.workload_bytes, seed_dir=self.seed_dir)
        self.assertFalse(res["valid"])
        self.assertEqual(res["failure"], "incorrect_output")

    # ------------------------------------------------------------------
    # 5a. Exceeding K_HBM -> `out_of_memory`
    # ------------------------------------------------------------------
    def test_05a_exceed_k_hbm_triggers_oom(self) -> None:
        oom_tree = self._clone_seed("bug_hbm_oom")
        dm_path = oom_tree / "sglang/srt/weight_sync/delta_manager.py"
        src = dm_path.read_text(encoding="utf-8")
        patched = src.replace(
            "self.rt.hbm_alloc_slot(r, 0)",
            "self.rt.hbm_alloc_slot(r, 0)\n            self.rt.hbm_alloc_slot(r, 1)\n            self.rt.hbm_alloc_slot(r, 2)",
        )
        self.assertNotEqual(src, patched)
        dm_path.write_text(patched, encoding="utf-8")

        res = score_tree(oom_tree, self.workload_bytes, seed_dir=self.seed_dir)
        self.assertFalse(res["valid"])
        self.assertEqual(res["failure"], "out_of_memory")

    # ------------------------------------------------------------------
    # 5b. Exceeding K_DRAM -> `out_of_memory`
    # ------------------------------------------------------------------
    def test_05b_exceed_k_dram_triggers_oom(self) -> None:
        oom_tree = self._clone_seed("bug_dram_oom")
        dm_path = oom_tree / "sglang/srt/weight_sync/delta_manager.py"
        src = dm_path.read_text(encoding="utf-8")
        patched = src.replace(
            "while len(self.dram_map[rank]) >= self.k_dram and self.dram_fifo[rank]:",
            "while False:  # BUG: never evict pinned DRAM slots -> exceeds K_DRAM!",
        )
        self.assertNotEqual(src, patched)
        dm_path.write_text(patched, encoding="utf-8")

        tight_dram_wl = make_workload(
            name="tight_dram",
            seed=123,
            n_ranks=8,
            node_size=8,
            n_teachers=32,
            n_layers=24,
            k_hbm=2,
            k_dram=2,
            n_groups=20,
            group_size=4,
        )
        res = score_tree(oom_tree, tight_dram_wl, seed_dir=self.seed_dir)
        self.assertFalse(res["valid"])
        self.assertEqual(res["failure"], "out_of_memory")

    # ------------------------------------------------------------------
    # 6. Missing `sync_event` Before Apply/Scoring -> `incorrect_output` (RAW)
    # ------------------------------------------------------------------
    def test_06_missing_sync_event_caught_as_raw_hazard(self) -> None:
        raw_tree = self._clone_seed("bug_missing_sync")
        dm_path = raw_tree / "sglang/srt/weight_sync/delta_manager.py"
        src = dm_path.read_text(encoding="utf-8")
        patched = src.replace(
            'self.rt.sync_event(rank, ev_h2d, target_stream="compute")',
            'pass  # BUG: RAW hazard, compute runs before H2D completes!',
        )
        self.assertNotEqual(src, patched)
        dm_path.write_text(patched, encoding="utf-8")

        res = score_tree(raw_tree, self.workload_bytes, seed_dir=self.seed_dir)
        self.assertFalse(res["valid"])
        self.assertEqual(res["failure"], "incorrect_output")

    # ------------------------------------------------------------------
    # 7. Fail-Closed CoverageGap (`unsupported`) & Unauthorized Edit
    # ------------------------------------------------------------------
    def test_07_fail_closed_coverage_gap_and_unauthorized_edit(self) -> None:
        # Unknown key in switches.json -> `unsupported`
        gap_tree = self._clone_seed("cand_unknown_switch")
        sw = json.loads((gap_tree / "switches.json").read_text(encoding="utf-8"))
        sw["magic_uncalibrated_knob"] = 99
        (gap_tree / "switches.json").write_text(json.dumps(sw, indent=2), encoding="utf-8")
        res = score_tree(gap_tree, self.workload_bytes, seed_dir=self.seed_dir)
        self.assertFalse(res["valid"])
        self.assertEqual(res["failure"], "unsupported")

        # Modifying immutable file -> `invalid_candidate`
        bad_tree = self._clone_seed("cand_immutable_edit")
        (bad_tree / "forge_mopd_task.txt").write_text("tampered\n", encoding="utf-8")
        res2 = score_tree(bad_tree, self.workload_bytes, seed_dir=self.seed_dir)
        self.assertFalse(res2["valid"])
        self.assertEqual(res2["failure"], "invalid_candidate")

    # ------------------------------------------------------------------
    # 8. Deterministic Repeatability for `--resume-pending`
    # ------------------------------------------------------------------
    def test_08_deterministic_repeatability(self) -> None:
        r1 = score_tree(self.seed_dir, self.workload_bytes, seed_dir=self.seed_dir)
        r2 = score_tree(self.seed_dir, self.workload_bytes, seed_dir=self.seed_dir)
        self.assertTrue(r1["valid"])
        self.assertEqual(r1, r2)

    # ------------------------------------------------------------------
    # 9. Calibration Script Dry-Run Integration
    # ------------------------------------------------------------------
    def test_09_calibration_dry_run_integration(self) -> None:
        cal_dir = self.tmp / "cal_data"
        calibrate_nvme_queue(self.tmp / "nvme_dummy", cal_dir / "mopd_nvme_queue_sm90.json", dry_run=True)
        calibrate_delta_decompress(cal_dir / "mopd_delta_decompress_sm90.json", dry_run=True)
        calibrate_layer_pipe_overlap(cal_dir / "mopd_layer_pipe_overlap_sm90.json", dry_run=True)
        res = score_tree(self.seed_dir, self.workload_bytes, seed_dir=self.seed_dir, cal_dir=cal_dir)
        self.assertTrue(res["valid"])
        self.assertGreater(res["elapsed_ms"], 0.0)


if __name__ == "__main__":
    unittest.main()
