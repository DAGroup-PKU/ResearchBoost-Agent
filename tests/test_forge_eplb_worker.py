"""Comprehensive unit tests for Forge-v2 Shared Base & `rollout_eplb` CPU worker."""

from __future__ import annotations

import json
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

ROOT = Path(__file__).resolve().parents[1]
for _p in (ROOT / "eval", ROOT / "pkg"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from blind_loop import Observation
from forge_cluster_pricer import (
    CoverageGapError,
    ForgeClusterPricer,
    MemoryLimitError,
)
from forge_eplb_cpu_worker import make_workload, score
from forge_eplb_seed import materialize_seed
from forge_provenance import (
    DeltaSlotProvenance,
    KVBlockProvenance,
    ProvenanceError,
)
from forge_split_container import build_locked_docker_cmd, copy_trace


CONTROL_EPLB_MANAGER_PY = '''"""Control EPLB Manager: cost-aware rollout-driven expert shuffle + intra-node double-buffered replicas."""

from __future__ import annotations

import numpy as np


class EPLBManager:
    def __init__(self, num_ranks: int, node_size: int, num_layers: int, num_experts: int,
                 expert_bytes: int, shuffle_state_mult: int = 3):
        self.num_ranks = int(num_ranks)
        self.node_size = int(node_size)
        self.num_layers = int(num_layers)
        self.num_experts = int(num_experts)
        self.expert_bytes = int(expert_bytes)
        self.shuffle_state_mult = int(shuffle_state_mult)

    def before_rollout_chunk(self, chunk_idx, prev_counts, owner, spare_bytes):
        return None

    def before_train(self, train_counts: np.ndarray, owner: np.ndarray, spare_bytes: int) -> dict:
        R, L, E = train_counts.shape
        node_size = self.node_size
        move_bytes = self.expert_bytes * self.shuffle_state_mult
        # Reserve HBM for double-buffered temp replicas (2 slots * 2 experts) + grad transient
        max_recv_budget = max(0, int((spare_bytes - 6 * self.expert_bytes) // move_bytes))
        # Cap cross-node moves to avoid saturating RoCE when imbalance is small
        max_xnode_recv = min(max_recv_budget, 2)

        new_owner = owner.copy()
        recv_used = np.zeros(R, dtype=np.int32)
        xnode_recv = np.zeros(R, dtype=np.int32)

        # Vectorized per-layer expert load (L, E)
        exp_loads = train_counts.sum(axis=0).astype(np.float64)

        # 1. Cost-aware permanent shuffle: offload hotspots from overloaded GPUs/nodes
        for l_idx in range(L):
            loads_l = exp_loads[l_idx]
            ow_l = new_owner[l_idx]
            rank_loads = np.bincount(ow_l, weights=loads_l, minlength=R)
            mean_r = float(rank_loads.mean()) + 1e-6

            # Perform up to 2 high-impact swaps per layer where straggler exceeds 1.30x mean
            for _ in range(2):
                src = int(np.argmax(rank_loads))
                if rank_loads[src] <= 1.30 * mean_r:
                    break
                # Pick heaviest expert on src
                src_exps = np.flatnonzero(ow_l == src)
                if len(src_exps) == 0:
                    break
                hot_e = int(src_exps[int(np.argmax(loads_l[src_exps]))])
                hot_w = float(loads_l[hot_e])

                # Prefer least-loaded same-node peer (fast NVLink), else least-loaded cross-node peer
                src_node = src // node_size
                same_peers = [p for p in range(src_node * node_size, (src_node + 1) * node_size) if p != src]
                dst = min(same_peers, key=lambda p: float(rank_loads[p])) if same_peers else src
                is_xnode = False
                best_other = int(np.argmin(rank_loads))
                if best_other // node_size != src_node and rank_loads[best_other] < rank_loads[dst] * 0.85:
                    if xnode_recv[best_other] < max_xnode_recv and xnode_recv[src] < max_xnode_recv:
                        dst = best_other
                        is_xnode = True

                if dst == src or recv_used[dst] >= max_recv_budget or recv_used[src] >= max_recv_budget:
                    break
                dst_exps = np.flatnonzero(ow_l == dst)
                if len(dst_exps) == 0:
                    break
                cold_e = int(dst_exps[int(np.argmin(loads_l[dst_exps]))])
                cold_w = float(loads_l[cold_e])
                # Only swap if it meaningfully reduces peak rank load
                if hot_w <= cold_w * 1.4 or (rank_loads[dst] + hot_w - cold_w) >= rank_loads[src] * 0.95:
                    break
                ow_l[hot_e] = dst
                ow_l[cold_e] = src
                rank_loads[src] = rank_loads[src] - hot_w + cold_w
                rank_loads[dst] = rank_loads[dst] + hot_w - cold_w
                recv_used[src] += 1
                recv_used[dst] += 1
                if is_xnode:
                    xnode_recv[src] += 1
                    xnode_recv[dst] += 1

        # 2. On-the-fly intra-node replication for remaining localized hotspots (zero permanent HBM)
        replicas = []
        for l_idx in range(L):
            loads_l = exp_loads[l_idx]
            ow_l = new_owner[l_idx]
            mean_e = float(loads_l.mean()) + 1e-6
            rank_loads = np.bincount(ow_l, weights=loads_l, minlength=R)
            top_exps = np.argsort(-loads_l)[:3]
            lr = {}
            peer_slots = np.zeros(R, dtype=np.int32)
            for e_raw in top_exps:
                e = int(e_raw)
                if loads_l[e] <= 2.0 * mean_e:
                    break
                ow = int(ow_l[e])
                n0 = (ow // node_size) * node_size
                cands = [p for p in range(n0, n0 + node_size) if p != ow and peer_slots[p] < 2]
                cands.sort(key=lambda p: float(rank_loads[p]))
                chosen = cands[:2] if loads_l[e] > 3.5 * mean_e else cands[:1]
                if chosen:
                    lr[e] = sorted(chosen)
                    share = loads_l[e] / (1 + len(chosen))
                    rank_loads[ow] -= loads_l[e] - share
                    for p in chosen:
                        peer_slots[p] += 1
                        rank_loads[p] += share
            replicas.append(lr)

        return {
            "owner": new_owner,
            "replicas": replicas,
            "double_buffer": True,
        }

    def plan_layer_prefetch(self, layer_idx: int, direction: str, replicas: list[dict[int, list[int]]]):
        if direction == "fwd":
            nxt = layer_idx + 1
            return nxt if nxt < self.num_layers and replicas[nxt] else None
        nxt = layer_idx - 1
        return nxt if nxt >= 0 and replicas[nxt] else None
'''


class TestForgeEplbWorker(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._tmp = TemporaryDirectory()
        cls.tmp_path = Path(cls._tmp.name).resolve()
        cls.seed_dir, cls.seed_digest = materialize_seed(cls.tmp_path / "seed")
        cls.workload = make_workload(seed=2026, name="hot_skew_xnode", skew=8.5, cross_bias=0.50, drift=0.4)
        cls.payload = json.dumps(cls.workload, allow_nan=False).encode("utf-8")
        cls.cfg = {"trusted_seed": str(cls.seed_dir), "trusted_seed_sha256": cls.seed_digest}

    @classmethod
    def tearDownClass(cls):
        cls._tmp.cleanup()

    def _clone_seed(self, name: str) -> Path:
        dst = self.tmp_path / name
        if dst.exists():
            shutil.rmtree(dst)
        shutil.copytree(self.seed_dir, dst, symlinks=True)
        return dst

    def test_1_baseline_seed_scores_cleanly_and_cli_contract(self):
        res = score(self.seed_dir, self.payload, self.cfg)
        self.assertTrue(res["valid"], msg=f"Baseline failed: {res}")
        self.assertIsNone(res["failure"])
        self.assertIsInstance(res["elapsed_ms"], float)
        self.assertGreater(res["elapsed_ms"], 0.0)
        self.assertEqual(res["tree_sha256"], self.seed_digest)
        self.assertEqual(res["profile"]["numeric_match"], 1)
        self.assertEqual(res["profile"]["provenance_ok"], 1)
        self.assertEqual(res["profile"]["permanent_extra_hbm_bytes"], 0)

        # Verify exact Observation & CLI contract expected by run_transfer_blind.py
        out_json = self.tmp_path / "cli_verdict.json"
        if out_json.exists():
            out_json.unlink()
        proc = subprocess.run(
            [
                sys.executable,
                str(ROOT / "eval" / "forge_eplb_cpu_worker.py"),
                "--case", "rollout_eplb",
                "--tree", str(self.seed_dir),
                "--output", str(out_json),
            ],
            input=self.payload,
            capture_output=True,
            check=True,
            timeout=60,
        )
        self.assertEqual(proc.returncode, 0)
        record = json.loads(out_json.read_text())
        self.assertEqual(record["workload_sha256"], res["workload_sha256"])
        self.assertEqual(record["tree_sha256"], self.seed_digest)
        record.pop("workload_sha256")
        obs = Observation(**record)
        self.assertTrue(obs.valid)
        self.assertEqual(obs.elapsed_ms, res["elapsed_ms"])

    def test_2_valid_shuffle_and_intranode_replica_control_beats_baseline(self):
        base = score(self.seed_dir, self.payload, self.cfg)
        self.assertTrue(base["valid"])

        ctrl = self._clone_seed("ctrl_valid")
        (ctrl / "Megatron-LM/megatron/core/transformer/moe/eplb_manager.py").write_text(
            CONTROL_EPLB_MANAGER_PY, encoding="utf-8"
        )
        res = score(ctrl, self.payload, self.cfg)
        self.assertTrue(res["valid"], msg=f"Control failed: {res}")
        self.assertIsNone(res["failure"])
        self.assertEqual(res["profile"]["numeric_match"], 1)
        self.assertEqual(res["profile"]["provenance_ok"], 1)
        self.assertEqual(res["profile"]["permanent_extra_hbm_bytes"], 0)
        self.assertGreater(res["profile"]["execution_evidence"]["direct"], 0)
        self.assertLess(
            res["elapsed_ms"],
            base["elapsed_ms"],
            msg=f"Expected control ({res['elapsed_ms']:.2f} ms) < baseline ({base['elapsed_ms']:.2f} ms)",
        )

    def test_3_cross_node_replica_rejected_as_invalid_candidate(self):
        bad = self._clone_seed("bad_xnode_rep")
        p = bad / "Megatron-LM/megatron/core/transformer/moe/eplb_manager.py"
        txt = p.read_text(encoding="utf-8")
        # Force expert 0 to replicate onto a rank on the OTHER node
        txt = txt.replace(
            '"replicas": [{} for _ in range(self.num_layers)],',
            '"replicas": [{0: [(int(owner[l, 0]) + self.node_size) % self.num_ranks]} for l in range(self.num_layers)],',
        )
        p.write_text(txt, encoding="utf-8")
        res = score(bad, self.payload, self.cfg)
        self.assertFalse(res["valid"])
        self.assertIsNone(res["elapsed_ms"])
        self.assertEqual(res["failure"], "invalid_candidate")
        self.assertIn("Cross-node replication forbidden", res["profile"].get("error", ""))

    def test_4_missing_replica_grad_all_reduce_caught_by_numeric_witness(self):
        bad = self._clone_seed("bad_no_grad_ar")
        (bad / "Megatron-LM/megatron/core/transformer/moe/eplb_manager.py").write_text(
            CONTROL_EPLB_MANAGER_PY, encoding="utf-8"
        )
        moe_p = bad / "Megatron-LM/megatron/core/transformer/moe/moe_layer.py"
        moe_txt = moe_p.read_text(encoding="utf-8")
        # Disable replica gradient all_reduce
        moe_txt = moe_txt.replace(
            "self.enable_replica_grad_all_reduce = True",
            "self.enable_replica_grad_all_reduce = False",
        )
        moe_p.write_text(moe_txt, encoding="utf-8")
        res = score(bad, self.payload, self.cfg)
        self.assertFalse(res["valid"])
        self.assertIsNone(res["elapsed_ms"])
        self.assertEqual(res["failure"], "incorrect_output")
        self.assertEqual(res["profile"].get("numeric_match"), 0)

    def test_5_over_budget_scratch_buffer_triggers_out_of_memory(self):
        bad = self._clone_seed("bad_oom_scratch")
        p = bad / "Megatron-LM/megatron/core/transformer/moe/eplb_manager.py"
        txt = p.read_text(encoding="utf-8")
        # Request 32 scratch slots per rank * 2 double buffers * 128 MiB = 8 GiB > 6 GiB spare_gib!
        txt = txt.replace(
            '"double_buffer": True,',
            '"double_buffer": True, "scratch_slots_per_rank": 32,',
        )
        p.write_text(txt, encoding="utf-8")
        res = score(bad, self.payload, self.cfg)
        self.assertFalse(res["valid"])
        self.assertIsNone(res["elapsed_ms"])
        self.assertEqual(res["failure"], "out_of_memory")

    def test_6_deterministic_repeatability_for_resume_pending(self):
        ctrl = self._clone_seed("ctrl_repeat")
        (ctrl / "Megatron-LM/megatron/core/transformer/moe/eplb_manager.py").write_text(
            CONTROL_EPLB_MANAGER_PY, encoding="utf-8"
        )
        r1 = score(ctrl, self.payload, self.cfg)
        r2 = score(ctrl, self.payload, self.cfg)
        self.assertTrue(r1["valid"] and r2["valid"])
        self.assertEqual(r1["elapsed_ms"], r2["elapsed_ms"])
        self.assertEqual(r1["tree_sha256"], r2["tree_sha256"])
        self.assertEqual(r1["workload_sha256"], r2["workload_sha256"])
        self.assertEqual(r1["profile"], r2["profile"])

    def test_7_protected_file_and_raw_hazard_and_unobserved_edit(self):
        # 7a. Modifying protected router.py -> invalid_candidate
        prot = self._clone_seed("bad_protected")
        router_p = prot / "Megatron-LM/megatron/core/transformer/moe/router.py"
        router_p.write_text(router_p.read_text(encoding="utf-8") + "\n# tamper\n", encoding="utf-8")
        r_prot = score(prot, self.payload, self.cfg)
        self.assertFalse(r_prot["valid"])
        self.assertEqual(r_prot["failure"], "invalid_candidate")

        # 7b. Removing cross-stream wait_event before reading replica slot -> RAW hazard (incorrect_output)
        raw = self._clone_seed("bad_raw_hazard")
        (raw / "Megatron-LM/megatron/core/transformer/moe/eplb_manager.py").write_text(
            CONTROL_EPLB_MANAGER_PY, encoding="utf-8"
        )
        moe_p = raw / "Megatron-LM/megatron/core/transformer/moe/moe_layer.py"
        moe_txt = moe_p.read_text(encoding="utf-8")
        moe_txt = moe_txt.replace(
            'ctx.wait_event(r, "compute", f"{ready_ev_prefix}_r{r}")',
            "pass",
        )
        moe_p.write_text(moe_txt, encoding="utf-8")
        r_raw = score(raw, self.payload, self.cfg)
        self.assertFalse(r_raw["valid"])
        self.assertEqual(r_raw["failure"], "incorrect_output")
        self.assertIn("RAW hazard", r_raw["profile"].get("error", ""))

        # 7c. Unobserved dead-code function added to eplb_manager.py -> unsupported (CoverageGap)
        dead = self._clone_seed("bad_unobserved")
        p = dead / "Megatron-LM/megatron/core/transformer/moe/eplb_manager.py"
        p.write_text(
            p.read_text(encoding="utf-8") + "\ndef _dead_uncalled_helper(x):\n    return x + 12345\n",
            encoding="utf-8",
        )
        r_dead = score(dead, self.payload, self.cfg)
        self.assertFalse(r_dead["valid"])
        self.assertEqual(r_dead["failure"], "unsupported")


class TestForgeSharedInfrastructure(unittest.TestCase):
    def test_pricer_sm_preemption_pcie_nvme_and_coverage_gap(self):
        pricer = ForgeClusterPricer(
            num_ranks=2,
            node_size=2,
            capacity_bytes=16 * (2**30),
            workload_sha256="deadbeef" * 8,
            jitter_amplitude=0.0,
        )
        # Overlap an async all_reduce on comm stream with dense_fwd on compute stream -> SM preemption penalty > 0
        evs_overlap = [
            [
                {"kind": "all_reduce", "sync_id": "ar0", "op": "all_reduce", "group": [0, 1], "stream": "comm", "nbytes": 64 * (2**20)},
                {"kind": "compute", "op": "dense_fwd", "stream": "compute", "params": {"seq_len": 1024, "tokens": 4096}},
                {"kind": "pcie_transfer", "direction": "h2d", "stream": "h2d", "nbytes": 32 * (2**20)},
                {"kind": "nvme_io", "direction": "read", "stream": "nvme", "nbytes": 32 * (2**20), "queue_depth": 4},
                {"kind": "stream_sync"},
            ],
            [
                {"kind": "all_reduce", "sync_id": "ar0", "op": "all_reduce", "group": [0, 1], "stream": "comm", "nbytes": 64 * (2**20)},
                {"kind": "compute", "op": "dense_fwd", "stream": "compute", "params": {"seq_len": 1024, "tokens": 4096}},
                {"kind": "stream_sync"},
            ],
        ]
        res = pricer.price(evs_overlap)
        self.assertGreater(res.total_ms, 0.0)
        self.assertGreater(res.sm_preemption_penalty_ms, 0.0)
        self.assertIn("pcie_h2d", res.op_breakdown_ms)
        self.assertIn("nvme_read", res.op_breakdown_ms)

        # Uncalibrated op must fail closed with CoverageGapError
        bad_evs = [[{"kind": "compute", "op": "mystery_uncalibrated_kernel", "stream": "compute", "params": {}}], []]
        with self.assertRaises(CoverageGapError):
            pricer.price(bad_evs)

    def test_delta_and_kv_provenance(self):
        # Delta slot provenance: RAW hazard without event sync & cap enforcement
        dp = DeltaSlotProvenance(num_ranks=2, k_hbm=1, k_dram=2)
        dp.load_compressed(0, "h2d", "hbm", "s0", teacher_id=7)
        with self.assertRaises(ProvenanceError):
            dp.decompress_ready(0, "compute", "s0", teacher_id=7)  # missing wait_event!
        dp.tracker.record_event(0, "h2d", "ev_load")
        dp.tracker.wait_event(0, "compute", "ev_load")
        dp.decompress_ready(0, "compute", "s0", teacher_id=7)
        dp.score_read(0, "compute", "s0", teacher_id=7)
        with self.assertRaises(MemoryLimitError):
            dp.load_compressed(0, "h2d", "hbm", "s1", teacher_id=8)  # exceeds k_hbm=1

        # KV block provenance: role switch forbidden while live KV resident, allowed after migrate/offload
        kv = KVBlockProvenance(num_ranks=2, kv_cap_bytes=1024)
        kv.prefill("req1", 0, "compute", 512)
        kv.decode_step("req1", 0, "compute", 128)
        with self.assertRaises(ProvenanceError):
            kv.check_role_switch_safe(0)
        kv.migrate("req1", 0, 1, "compute", "compute")
        kv.check_role_switch_safe(0)
        kv.offload("req1", 1, "compute")
        kv.check_role_switch_safe(1)

    def test_split_container_docker_cmd_and_copy_trace_security(self):
        with TemporaryDirectory() as tmp:
            p = Path(tmp)
            f = p / "real.json"
            f.write_text('{"ok": true}')
            sym = p / "link.json"
            sym.symlink_to(f)
            with self.assertRaises(OSError):
                copy_trace(sym, p / "out.json")
            copy_trace(f, p / "out.json")
            self.assertEqual((p / "out.json").read_text(), '{"ok": true}')

            cmd = build_locked_docker_cmd(
                image="sha256:" + "a" * 64,
                command=["/check/run.py"],
                mounts=[(p, "/work", "ro")],
                collector=True,
            )
            for flag in ("--network=none", "--read-only", "--user=65534:65534", "--cap-drop=ALL",
                         "NVIDIA_VISIBLE_DEVICES=void"):
                self.assertIn(flag, cmd)


if __name__ == "__main__":
    unittest.main()
