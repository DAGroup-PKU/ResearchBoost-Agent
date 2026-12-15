"""Unit tests for opt-in structured profile feedback across BS8, BS128, SFT, and the RBA blind loop."""
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
for sub in ("eval", "gpu_unit", "pkg", "mem"):
    p = str(ROOT / sub)
    if p not in sys.path:
        sys.path.insert(0, p)

from blind_loop import Observation, optimize
from bs8_allocator import AllocatorOOM, run_allocator
from bs8_cpu_worker import build_bs8_profile, score as bs8_score
from bs8_split_replay import BS8MemoryError
from bs128_timing import price_layout
from decode_timeline import replay_profile
import run_transfer_blind as rtb
from score_sft_step import HBM_SAFETY_RESERVE_BYTES, score as score_sft_step
from sft_cpu_worker import build_sft_profile, score as sft_score
from transfer_revision import tree_digest

GIB = 1 << 30
MIB = 1 << 20


def _bs8_record(pre_events=(), pre_backups=None, post_events=(), final_backups=None):
    return {
        "layers": [list(range(64)) for _ in range(60)],
        "pre_pool_workspace": [],
        "pre_pool_events": list(pre_events),
        "pre_pool_backups": dict(pre_backups or {}),
        "post_pool_events": list(post_events),
        "final_backups": dict(final_backups or pre_backups or {}),
    }


class BS8ProfileExposureTest(unittest.TestCase):
    def test_allocator_normal_and_post_pool_backups(self):
        cap = 100 * GIB
        free = [cap] * 8
        storages = [20 * GIB]
        # Baseline without post-pool backups
        base_records = [_bs8_record() for _ in range(8)]
        ok, payload = run_allocator(storages, base_records, free, None)
        self.assertTrue(ok)
        s = payload["summary"]
        self.assertAlmostEqual(s["pre_pool_free_gib"], 80.0, places=2)
        self.assertAlmostEqual(s["kv_pool_gib"], 65.0, places=2)
        self.assertAlmostEqual(s["post_pool_free_gib"], 15.0, places=2)
        self.assertEqual(s["backup_gib"], 0.0)
        self.assertEqual(s["pre_pool_backup_gib"], 0.0)
        self.assertEqual(s["post_pool_backup_gib"], 0.0)
        self.assertIsNone(s["oom_stage"])
        self.assertIsNone(s["oom_rank"])
        self.assertIsNone(s["oom_requested_gib"])
        self.assertIsNone(s["oom_free_gib"])

        # With 4 GiB post-pool backups + 2 GiB temporary scratch (freed before end)
        post_records = [
            _bs8_record(
                post_events=[
                    ("malloc", "scratch", 2 * GIB),
                    ("malloc", "bkp0", 4 * GIB),
                    ("free", "scratch"),
                    ("empty_cache",),
                ],
                final_backups={"bkp0": 4 * GIB},
            )
            for _ in range(8)
        ]
        ok, payload = run_allocator(storages, post_records, free, None)
        self.assertTrue(ok)
        s = payload["summary"]
        self.assertAlmostEqual(s["pre_pool_free_gib"], 80.0, places=2)
        self.assertAlmostEqual(s["kv_pool_gib"], 65.0, places=2)
        # 15 GiB post-pool margin minus 6 GiB peak (4 GiB backup + 2 GiB scratch) = 9 GiB (>= 8.0 GiB headroom)
        self.assertAlmostEqual(s["post_pool_free_gib"], 9.0, places=2)
        self.assertAlmostEqual(s["backup_gib"], 4.0, places=2)
        self.assertEqual(s["pre_pool_backup_gib"], 0.0)
        self.assertAlmostEqual(s["post_pool_backup_gib"], 4.0, places=2)
        self.assertIsNone(s["oom_stage"])

    def test_allocator_cli_writes_oom_diagnostics_before_exit_42(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            cap = 100 * GIB
            (root / "capacity.json").write_text(json.dumps([cap] * 8))
            (root / "peers.json").write_text("null")

            # 1) Pre-pool OOM on rank 3
            (root / "storages.json").write_text(json.dumps([90 * GIB]))
            pre_oom_records = [_bs8_record() for _ in range(8)]
            pre_oom_records[3] = _bs8_record(
                pre_events=[("malloc", "big", 15 * GIB)],
                pre_backups={"big": 15 * GIB},
                final_backups={"big": 15 * GIB},
            )
            (root / "records_pre.json").write_text(json.dumps(pre_oom_records))
            out_pre = root / "out_pre.json"
            proc = subprocess.run(
                [sys.executable, str(ROOT / "gpu_unit/bs8_allocator.py"),
                 str(root / "storages.json"), str(root / "records_pre.json"),
                 str(root / "capacity.json"), str(root / "peers.json"), str(out_pre)],
                capture_output=True, text=True,
            )
            self.assertEqual(proc.returncode, 42)
            self.assertTrue(out_pre.is_file())
            diag = json.loads(out_pre.read_text())["summary"]
            self.assertEqual(diag["oom_stage"], "pre_pool")
            self.assertEqual(diag["oom_rank"], 3)
            self.assertAlmostEqual(diag["oom_requested_gib"], 15.0, places=2)
            self.assertAlmostEqual(diag["oom_free_gib"], 10.0, places=2)
            self.assertAlmostEqual(diag["backup_gib"], 15.0, places=2)
            self.assertIsNone(diag["pre_pool_free_gib"])
            self.assertIsNone(diag["kv_pool_gib"])

            # 2) Post-pool OOM on rank 5 (pre-pool fits, post-pool exceeds 15 GiB headroom)
            (root / "storages.json").write_text(json.dumps([20 * GIB]))
            post_oom_records = [_bs8_record() for _ in range(8)]
            post_oom_records[5] = _bs8_record(
                post_events=[("malloc", "huge_bkp", 20 * GIB)],
                final_backups={"huge_bkp": 20 * GIB},
            )
            (root / "records_post.json").write_text(json.dumps(post_oom_records))
            out_post = root / "out_post.json"
            proc = subprocess.run(
                [sys.executable, str(ROOT / "gpu_unit/bs8_allocator.py"),
                 str(root / "storages.json"), str(root / "records_post.json"),
                 str(root / "capacity.json"), str(root / "peers.json"), str(out_post)],
                capture_output=True, text=True,
            )
            self.assertEqual(proc.returncode, 42)
            self.assertTrue(out_post.is_file())
            diag = json.loads(out_post.read_text())["summary"]
            self.assertEqual(diag["oom_stage"], "post_pool")
            self.assertEqual(diag["oom_rank"], 5)
            self.assertAlmostEqual(diag["pre_pool_free_gib"], 80.0, places=2)
            self.assertAlmostEqual(diag["kv_pool_gib"], 65.0, places=2)
            self.assertIsNone(diag["post_pool_free_gib"])
            self.assertAlmostEqual(diag["backup_gib"], 20.0, places=2)
            self.assertAlmostEqual(diag["oom_requested_gib"], 20.0, places=2)
            self.assertAlmostEqual(diag["oom_free_gib"], 15.0, places=2)

    def test_bs8_cpu_worker_valid_and_oom_profiles(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            seed = root / "seed"
            tree = root / "tree"
            for d in (seed, tree):
                d.mkdir()
                (d / "dummy.py").write_text("x = 1\n")
            hashes_list = [f"h{i}" for i in range(4)]
            hashes_file = root / "hashes.json"
            hashes_file.write_text(json.dumps(hashes_list))
            payload = b"bs8-test-workload"
            wid = sha256(payload).hexdigest()
            config = {
                "image": "img:test",
                "expert_grid": [],
                "paths": {"seed": str(seed)},
                "workloads": {wid: {"inputs": str(root), "hashes": str(hashes_file)}},
            }

            # Synthetic 4-step replay result with known component breakdown & skew
            def make_step(step_idx, covered_us, max_load):
                # 8 ranks, 60 layers, total per layer = 80; rank 0 gets max_load, rest split remaining
                rem = 80 - max_load
                base, extra = divmod(rem, 7)
                per_rank = [max_load] + [base + (1 if j < extra else 0) for j in range(7)]
                ranks = [
                    {
                        "assignments": [per_rank[r]] * 60,
                        "events": {"sampling": 1},
                        "unpriced_calls": {},
                    }
                    for r in range(8)
                ]
                crit = {
                    "ep8_fused_experts": covered_us * 0.40,
                    "router": covered_us * 0.05,
                    "gated_gqa4": covered_us * 0.15,
                    "hopper_gdn": covered_us * 0.20,
                    "nvls_all_reduce_residual_norm": covered_us * 0.10,
                    "distributed_sharded_sample_v3_i64": covered_us * 0.07,
                    "nvls_embed_norm": covered_us * 0.03,
                }
                return {
                    "step": step_idx,
                    "workload_sha256": hashes_list[step_idx],
                    "ranks": ranks,
                    "device_timeline": {"covered_us": covered_us, "critical_path_us": crit},
                }

            fake_memory = {
                "pre_pool_free_gib": 78.5,
                "kv_pool_gib": 62.2,
                "post_pool_free_gib": 9.1,
                "backup_gib": 4.2,
                "pre_pool_backup_gib": 0.0,
                "post_pool_backup_gib": 4.2,
                "oom_stage": None,
                "oom_rank": None,
                "oom_requested_gib": None,
                "oom_free_gib": None,
            }

            def fake_replay(args):
                args.dispatch_report.write_text(json.dumps(dict(
                    workload_sha256=hashes_list, checked_steps=4, layers_per_step=60, tokens_per_layer=8, topk=10,
                )))
                return {
                    "memory": fake_memory,
                    "steps": [
                        make_step(0, 10000.0, 20),  # skew = 2.0
                        make_step(1, 12000.0, 25),  # skew = 2.5
                        make_step(2, 14000.0, 15),  # skew = 1.5
                        make_step(3, 16000.0, 20),  # skew = 2.0
                    ],
                }

            with patch("bs8_cpu_worker.replay", side_effect=fake_replay):
                res = bs8_score(tree, payload, config)
            self.assertTrue(res["valid"])
            self.assertAlmostEqual(res["elapsed_ms"], 13.0, places=6)
            p = res["profile"]
            self.assertEqual(p["pre_pool_free_gib"], 78.5)
            self.assertEqual(p["kv_pool_gib"], 62.2)
            self.assertEqual(p["post_pool_free_gib"], 9.1)
            self.assertEqual(p["backup_gib"], 4.2)
            self.assertIsNone(p["oom_stage"])
            # Median steps are 12.0ms and 14.0ms -> average = 13.0ms
            self.assertAlmostEqual(p["moe_ms"], 13.0 * 0.45, places=3)
            self.assertAlmostEqual(p["attn_ms"], 13.0 * 0.15, places=3)
            self.assertAlmostEqual(p["gdn_ms"], 13.0 * 0.20, places=3)
            self.assertAlmostEqual(p["comm_ms"], 13.0 * 0.10, places=3)
            self.assertAlmostEqual(p["sampling_ms"], 13.0 * 0.07, places=3)
            self.assertAlmostEqual(p["other_ms"], 13.0 * 0.03, places=3)
            total_ms = p["moe_ms"] + p["attn_ms"] + p["gdn_ms"] + p["comm_ms"] + p["sampling_ms"] + p["other_ms"]
            self.assertAlmostEqual(total_ms, res["elapsed_ms"], places=2)
            # Average skew across (2.0, 2.5, 1.5, 2.0) = 2.0
            self.assertAlmostEqual(p["expert_load_skew"], 2.0, places=4)

            # OOM path via BS8MemoryError
            oom_diag = {
                "pre_pool_free_gib": 78.5,
                "kv_pool_gib": 62.2,
                "post_pool_free_gib": None,
                "backup_gib": 18.0,
                "pre_pool_backup_gib": 0.0,
                "post_pool_backup_gib": 18.0,
                "oom_stage": "post_pool",
                "oom_rank": 2,
                "oom_requested_gib": 18.0,
                "oom_free_gib": 14.5,
            }
            with patch("bs8_cpu_worker.replay", side_effect=BS8MemoryError("OOM", oom_diag)):
                oom_res = bs8_score(tree, payload, config)
            self.assertFalse(oom_res["valid"])
            self.assertEqual(oom_res["failure"], "out_of_memory")
            self.assertIsNone(oom_res["elapsed_ms"])
            self.assertEqual(oom_res["profile"]["oom_stage"], "post_pool")
            self.assertEqual(oom_res["profile"]["oom_rank"], 2)
            self.assertEqual(oom_res["profile"]["oom_requested_gib"], 18.0)
            self.assertEqual(oom_res["profile"]["oom_free_gib"], 14.5)
            self.assertEqual(oom_res["profile"]["pre_pool_free_gib"], 78.5)
            self.assertEqual(oom_res["profile"]["kv_pool_gib"], 62.2)
            self.assertEqual(oom_res["profile"]["backup_gib"], 18.0)


class BS128ProfileExposureTest(unittest.TestCase):
    def test_replay_profile_comm_breakdown_and_price_layout(self):
        # 16 ranks across 2 nodes (0..7 and 8..15):
        # - 1 intra-node reduce_scatter (cost 10 us)
        # - 1 cross-node rail all_gather between (r, r^8) (cost 25 us)
        # - 1 intra-node all_gather (cost 12 us)
        traces = []
        for r in range(16):
            node = tuple(range(0, 8)) if r < 8 else tuple(range(8, 16))
            pair = (r, r + 8) if r < 8 else (r - 8, r)
            traces.append([
                ("attention_geometry", 0, ()),
                ("reduce_scatter", node, (1024, "bfloat16")),
                ("all_gather", pair, (256, "bfloat16")),
                ("all_gather", node, (1024, "bfloat16")),
            ])

        def fake_net(op, members, args):
            if op == "reduce_scatter":
                return 10.0
            if len(members) == 2:
                return 25.0
            return 12.0

        tl = replay_profile(
            traces,
            network=fake_net,
            kernel=lambda *a: ("paged_fa3", 0.0),
            attention_us=[[100.0] * 127 for _ in range(16)],
        )
        # Bit-exact step latency: 100 + 10 + 25 + 12 = 147.0 us
        self.assertEqual(tl["steps_us"], [147.0] * 127)
        self.assertEqual(tl["rank_comm_total_us"], [47.0] * 16)
        self.assertEqual(tl["rank_comm_xnode_us"], [25.0] * 16)
        self.assertEqual(tl["rank_comm_intranode_us"], [22.0] * 16)

        # Feed timeline into price_layout (dp=1, ep=8, attn_cp=2)
        orders = [list(range(128))]
        plans = [dict(mode="extend", rows=[[r, 0, 64] for r in range(128)])]
        plans.extend(dict(mode="decode", rows=[[r, 64 + j, 65 + j] for r in range(128)]) for j in range(127))
        effects = []
        for i in range(len(plans)):
            effects.extend([[k, i] for k in ("poll", "ready", "launch", "war")])
            if i:
                effects.append(["wait", i - 1])
            effects.append(["sample", i])
        effects.append(["wait", len(plans) - 1])
        trace = dict(
            replicas=[plans],
            events=[[e for e in effects if e[0] not in ("war", "sample")]],
            effects=[effects],
            topology=[2, 16, 8, 1],
            attn_cp_size=2,
            attention_mesh=[[r % 8, 8, 0, 1] for r in range(16)],
            device=dict(ranks=["a" * 64] * 16, requests=["b" * 64] * 128, orders=orders, ep=8, attn_cp=2),
        )
        ref = dict(device=trace["device"], timeline=tl)
        host = dict(dp=1, interval=1, ranks=[[[[1.0, 1.0]] * 32 for _ in range(7)] for _ in range(16)])
        out = price_layout(trace, ref, [64] * 128, host, dict(dp=1, ep=8, attn_cp=2, interval=1))

        self.assertAlmostEqual(out["covered_device_us"], 147.0, places=6)
        self.assertAlmostEqual(out["covered_steady_step_us"], 147.0, places=6)
        self.assertAlmostEqual(out["exposed_dispatch_us"], 0.0, places=6)
        self.assertAlmostEqual(out["peak_rank_kernel_us"], 100.0, places=6)
        # Both new short names and legacy names present
        self.assertEqual((out["dp"], out["attn_tp"], out["ep"], out["attn_cp"]), (1, 8, 8, 2))
        self.assertEqual((out["attention_replicas"], out["attention_tp"], out["ep_size"]), (1, 8, 8))
        # Comm breakdown
        self.assertAlmostEqual(out["comm_total_us"], 47.0, places=3)
        self.assertAlmostEqual(out["comm_xnode_us"], 25.0, places=3)
        self.assertAlmostEqual(out["comm_intranode_us"], 22.0, places=3)
        self.assertAlmostEqual(out["comm_xnode_us"] + out["comm_intranode_us"], out["comm_total_us"], places=3)
        self.assertEqual(out["comm_ops_per_step"], 3)


class SFTProfileExposureTest(unittest.TestCase):
    def test_score_sft_step_returns_per_rank_memory_breakdown(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            act = root / "activity"
            profiles = root / "profiles"
            act.mkdir()
            profiles.mkdir()
            (profiles / "ddp_bucket_collectives.json").write_text("{}")
            (profiles / "resident.json").write_text("{}")
            (root / "wire.json").write_text("{}")
            (root / "grouped.json").write_text("{}")
            (root / "elements.json").write_text(json.dumps([1000] * 16))
            # Realistic H200 raw pre-step budgets (~136.5 GiB); after 18 GiB safety reserve -> 118.5 GiB effective.
            self.assertEqual(HBM_SAFETY_RESERVE_BYTES, 18 * GIB)
            raw_s0 = 138 * GIB  # effective = 120 GiB
            raw_s1 = 136 * GIB  # effective = 118 GiB
            budgets = [raw_s0] * 8 + [raw_s1] * 8
            (root / "budgets.json").write_text(json.dumps(budgets))
            cohorts = [[{"digest": f"d-{c}-{r}"} for r in range(8)] for c in range(385)]
            (root / "routes.json").write_text(json.dumps({"records": cohorts}))

            for r in range(16):
                (act / f"activity-{r}.json").write_text("[]")
                layers = list(range(1, 25)) if r < 8 else list(range(25, 49))
                # Stage 0: 58 + 37 + 15 = 110 GiB (fits 120 GiB effective -> +10.0 GiB headroom)
                # Stage 1: rank 12 has 63 + 37 + 23 = 123 GiB (5 GiB over 118 GiB effective -> -5.0 GiB headroom!)
                #          other stage 1 ranks have 58 + 37 + 15 = 110 GiB (+8.0 GiB headroom)
                ddp = 63 * GIB if r == 12 else 58 * GIB
                opt_live = 37 * GIB
                sched_delta = 23 * GIB if r == 12 else 15 * GIB
                (act / f"optimizer-{r}.json").write_text(json.dumps({
                    "rank": r,
                    "layers": layers,
                    "microbatches": 8,
                    "optimizer_elements": 1000,
                    "optimizer_trace": [],
                    "optimizer_placement": {},
                    "ddp_buffers": {"main": ddp},
                    "optimizer_live_bytes": {"cuda": {"states": opt_live}},
                    "optimizer_step_peak": {"cuda": {"extra_peak_bytes": 1 * GIB}},
                    "schedule_peak_delta_bytes": sched_delta,
                }))

            from types import SimpleNamespace
            args = SimpleNamespace(
                activity=act, grouped=root / "grouped.json", wire=root / "wire.json",
                profiles=profiles, elements=root / "elements.json",
                budgets=root / "budgets.json", expected_routes=root / "routes.json",
            )
            with (
                patch("score_sft_step.measured_grouped_gemms", return_value={}),
                patch("score_sft_step.PrimitiveCosts", return_value=None),
                patch("score_sft_step.price", return_value=500000.0),
                patch("score_sft_step.validate_backward"),
                patch("score_sft_step.validate_attention_replay"),
                patch("score_sft_step.validate_deepep_replay"),
                patch("score_sft_step.validate_gdn_contig"),
                patch("score_sft_step.price_hybrid_optimizer", side_effect=[
                    (10000.0 + r * 100.0, {"gpu_elements": 100, "max_h2d_numel": 0, "max_streamed_batch_numel": 0})
                    for r in range(16)
                ]),
            ):
                rep = score_sft_step(args)

            ranks = rep["rank_memory_and_optimizer"]
            self.assertEqual(len(ranks), 16)
            self.assertEqual(rep["safety_reserve_bytes"], 18 * GIB)
            self.assertEqual(rep["stage0_headroom_gib"], 10.0)
            self.assertEqual(rep["stage1_headroom_gib"], -5.0)
            self.assertEqual(ranks[12]["ddp_buffers_bytes"], 63 * GIB)
            self.assertEqual(ranks[12]["optimizer_gpu_live_bytes"], 37 * GIB)
            self.assertEqual(ranks[12]["schedule_peak_delta_bytes"], 23 * GIB)
            self.assertEqual(ranks[12]["raw_budget_bytes"], 136 * GIB)
            self.assertEqual(ranks[12]["budget_bytes"], 118 * GIB)
            self.assertEqual(ranks[12]["headroom_bytes"], -5 * GIB)
            self.assertEqual(ranks[12]["over_budget_bytes"], 5 * GIB)
            self.assertEqual(ranks[0]["headroom_bytes"], 10 * GIB)
            self.assertEqual(ranks[0]["over_budget_bytes"], 0)

            prof = build_sft_profile(rep)
            self.assertEqual(prof["covered_mesh_us"], 500000.0)
            self.assertEqual(prof["min_optimizer_us"], 10000.0)
            self.assertEqual(prof["max_optimizer_us"], 11500.0)
            self.assertEqual(prof["stage0_peak_gib"], 110.0)
            self.assertEqual(prof["stage1_peak_gib"], 123.0)
            self.assertEqual(prof["stage0_headroom_gib"], 10.0)
            self.assertEqual(prof["stage1_headroom_gib"], -5.0)
            self.assertEqual(prof["ddp_buffer_gib"], 63.0)
            self.assertEqual(prof["optimizer_gpu_live_gib"], 37.0)
            self.assertEqual(prof["schedule_peak_delta_gib"], 23.0)
            self.assertEqual(prof["over_budget_rank_count"], 1)
            self.assertEqual(prof["stage0_over_budget_bytes"], 0)
            self.assertEqual(prof["stage1_over_budget_bytes"], 5 * GIB)
            # Confirm negative headroom survives Observation.public whitelist filtering.
            self.assertIn("stage0_headroom_gib", rtb.CASE_PROFILE_FIELDS["sft"])
            self.assertIn("stage1_headroom_gib", rtb.CASE_PROFILE_FIELDS["sft"])
            pub = Observation(False, None, prof, "out_of_memory").public(rtb.CASE_PROFILE_FIELDS["sft"])
            self.assertEqual(pub["profile"]["stage0_headroom_gib"], 10.0)
            self.assertEqual(pub["profile"]["stage1_headroom_gib"], -5.0)

    def test_sft_cpu_worker_exposes_profile_on_valid_and_oom(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            seed = root / "seed"
            seed.mkdir()
            (seed / "switches.json").write_text(json.dumps({"environment": {}, "train_args": []}))
            digest = tree_digest(seed)
            payload = b"sft-geometry"
            wid = sha256(payload).hexdigest()
            config = {
                "trusted_seed": str(seed),
                "trusted_seed_sha256": digest,
                "paths": {"numerical_reference": str(root)},
                "image": "unused",
                "workloads": {wid: {"paths": {}, "router_seed": 122}},
            }

            def make_report(over_rank12_gib):
                ranks = []
                headroom = []
                for r in range(16):
                    budget = 70 * GIB
                    peak = (60 + (over_rank12_gib if r == 12 else 0)) * GIB
                    ranks.append({
                        "rank": r,
                        "optimizer_us": 12000.0 + r * 50.0,
                        "modeled_live_device_peak_bytes": peak,
                        "ddp_buffers_bytes": 25 * GIB,
                        "optimizer_gpu_live_bytes": 20 * GIB,
                        "schedule_peak_delta_bytes": (15 + (over_rank12_gib if r == 12 else 0)) * GIB,
                        "budget_bytes": budget,
                        "over_budget_bytes": max(0, peak - budget),
                    })
                    headroom.append(budget - peak)
                return {
                    "covered_mesh_us": 420000.0,
                    "rank_memory_and_optimizer": ranks,
                    "capacity": {
                        "headroom_bytes": headroom,
                        "over_budget_ranks": [r for r, h in enumerate(headroom) if h < 0],
                    },
                    "execution_evidence": {"mesh": {"direct": 1}},
                }

            def fake_stage(tree, s, staged, d, sd):
                import shutil
                shutil.copytree(tree, staged)

            # 1) Valid run
            with (
                patch("sft_cpu_worker.stage_candidate", side_effect=fake_stage),
                patch("sft_cpu_worker.replay", return_value=make_report(0)),
                patch("sft_cpu_worker.numerical_match", return_value=True),
            ):
                res = sft_score(seed, payload, config)
            self.assertTrue(res["valid"])
            self.assertIsNone(res["failure"])
            self.assertAlmostEqual(res["elapsed_ms"], (420000.0 + 12750.0) / 1000.0, places=6)
            p = res["profile"]
            self.assertEqual(p["covered_mesh_us"], 420000.0)
            self.assertEqual(p["max_optimizer_us"], 12750.0)
            self.assertEqual(p["min_optimizer_us"], 12000.0)
            self.assertEqual(p["stage0_peak_gib"], 60.0)
            self.assertEqual(p["stage1_peak_gib"], 60.0)
            self.assertEqual(p["stage0_headroom_gib"], 10.0)
            self.assertEqual(p["stage1_headroom_gib"], 10.0)
            self.assertEqual(p["ddp_buffer_gib"], 25.0)
            self.assertEqual(p["optimizer_gpu_live_gib"], 20.0)
            self.assertEqual(p["schedule_peak_delta_gib"], 15.0)
            self.assertEqual(p["over_budget_rank_count"], 0)
            self.assertEqual(p["stage0_over_budget_bytes"], 0)
            self.assertEqual(p["stage1_over_budget_bytes"], 0)

            # 2) OOM run: rank 12 is 12 GiB over 70 GiB budget -> peak 72 GiB (2 GiB excess)
            with (
                patch("sft_cpu_worker.stage_candidate", side_effect=fake_stage),
                patch("sft_cpu_worker.replay", return_value=make_report(12)),
                patch("sft_cpu_worker.numerical_match", return_value=True),
            ):
                oom_res = sft_score(seed, payload, config)
            self.assertFalse(oom_res["valid"])
            self.assertEqual(oom_res["failure"], "out_of_memory")
            self.assertIsNone(oom_res["elapsed_ms"])
            p = oom_res["profile"]
            self.assertEqual(p["covered_mesh_us"], 420000.0)
            self.assertEqual(p["stage1_peak_gib"], 72.0)
            self.assertEqual(p["stage0_headroom_gib"], 10.0)
            self.assertEqual(p["stage1_headroom_gib"], -2.0)
            self.assertEqual(p["over_budget_rank_count"], 1)
            self.assertEqual(p["stage0_over_budget_bytes"], 0)
            self.assertEqual(p["stage1_over_budget_bytes"], 2 * GIB)


class BlindLoopProfileFilteringTest(unittest.TestCase):
    def test_case_profile_fields_covers_all_contracts(self):
        self.assertEqual(set(rtb.CASE_PROFILE_FIELDS), set(rtb.CONTRACTS))
        for case, fields in rtb.CASE_PROFILE_FIELDS.items():
            self.assertIsInstance(fields, tuple)
            self.assertGreater(len(fields), 0, f"Empty profile whitelist for {case}")

    def test_observation_public_allows_safe_types_and_rejects_unsafe(self):
        obs = Observation(
            False, None,
            {
                "pre_pool_free_gib": 78.5,
                "oom_stage": "post_pool",
                "oom_rank": 3,
                "post_pool_free_gib": None,
                "private_secret": "DO_NOT_LEAK",
            },
            "out_of_memory",
        )
        pub = obs.public(("pre_pool_free_gib", "oom_stage", "oom_rank", "post_pool_free_gib"))
        self.assertEqual(pub["failure"], "out_of_memory")
        self.assertEqual(pub["profile"], {
            "pre_pool_free_gib": 78.5,
            "oom_stage": "post_pool",
            "oom_rank": 3,
            "post_pool_free_gib": None,
        })
        self.assertNotIn("private_secret", pub["profile"])
        # Default empty profile_fields always yields {}
        self.assertEqual(obs.public(())["profile"], {})
        # Arbitrary string or dict even if whitelisted must still raise ValueError
        with self.assertRaises(ValueError):
            obs.public(("private_secret",))
        bad_stage = Observation(False, None, {"oom_stage": "arbitrary_trace"}, "out_of_memory")
        with self.assertRaises(ValueError):
            bad_stage.public(("oom_stage",))

    def test_select_default_preserves_resume_pending_identity_and_context_sha256(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            seed = root / "seed"
            seed.mkdir()
            (seed / "cfg.py").write_text("VAL = 1\n")
            digest = tree_digest(seed)
            pub_w, hold_w = b"public-w", b"holdout-w"
            patch_oom = "--- a/cfg.py\n+++ b/cfg.py\n@@ -1 +1 @@\n-VAL = 1\n+VAL = 2\n"
            patch_gap = "--- a/cfg.py\n+++ b/cfg.py\n@@ -1 +1 @@\n-VAL = 1\n+VAL = 3\n"
            patch_ok = "--- a/cfg.py\n+++ b/cfg.py\n@@ -1 +1 @@\n-VAL = 1\n+VAL = 4\n"

            gap_repaired = [False]

            def cpu(tree, workload):
                text = (tree / "cfg.py").read_text()
                td = tree_digest(tree)
                if "VAL = 1" in text:
                    return Observation(
                        True, 10.0,
                        {"pre_pool_free_gib": 80.0, "moe_ms": 5.0, "PRIVATE_LEAK": "secret"},
                        None, td,
                    )
                if "VAL = 2" in text:
                    return Observation(
                        False, None,
                        {"oom_stage": "post_pool", "oom_requested_gib": 18.0, "oom_free_gib": 14.0, "PRIVATE_LEAK": "secret"},
                        "out_of_memory", td,
                    )
                if "VAL = 3" in text and not gap_repaired[0]:
                    return Observation(False, None, {"PRIVATE_LEAK": "secret"}, "unsupported", td)
                return Observation(
                    True, 7.0,
                    {"pre_pool_free_gib": 79.0, "moe_ms": 3.0, "PRIVATE_LEAK": "secret"},
                    None, td,
                )

            seen_feedback_default = []
            answers = iter([patch_oom, patch_gap])

            def fake_propose(task, source, history, *, timeout):
                seen_feedback_default.append(history)
                p = next(answers, patch_ok)
                return {"hypothesis": "try", "source": json.dumps({"patch": p})}

            # First run hits CoverageGap at round 2 -> produces legacy pending record
            with self.assertRaises(rtb.CoverageGap) as ctx:
                rtb.select("bs8", seed, digest, pub_w, hold_w, cpu, rounds=2, seconds=30, proposal=fake_propose)
            pending = ctx.exception.record
            self.assertNotIn("expose_profile", pending["experiment"])
            self.assertEqual(
                set(pending["experiment"]),
                {"case", "seed_sha256", "task_sha256", "public_sha256", "holdout_sha256"},
            )
            # Verify default feedback had empty profile on BOTH baseline and OOM round
            self.assertEqual(seen_feedback_default[0][0]["baseline"]["profile"], {})
            self.assertEqual(seen_feedback_default[1][1]["observation"]["profile"], {})
            self.assertNotIn("PRIVATE_LEAK", json.dumps(seen_feedback_default))

            # Repair coverage and resume with default expose_profile=False -> MUST succeed with exact context_sha256!
            gap_repaired[0] = True
            resumed = rtb.select(
                "bs8", seed, digest, pub_w, hold_w, cpu, rounds=2, seconds=30,
                proposal=lambda *a, **kw: self.fail("Should reuse saved proposals"),
                resume=pending,
            )
            self.assertNotIn("expose_profile", resumed)
            self.assertEqual(resumed["selected"]["public"][0]["baseline"]["profile"], {})
            self.assertEqual(resumed["selected"]["public"][1]["observation"]["profile"], {})
            self.assertEqual(resumed["selected"]["public"][2]["observation"]["profile"], {})

            # Trying to resume a legacy pending checkpoint with expose_profile=True MUST be rejected
            with self.assertRaisesRegex(ValueError, "different experiment"):
                rtb.select(
                    "bs8", seed, digest, pub_w, hold_w, cpu, rounds=2, seconds=30,
                    proposal=fake_propose, resume=pending, expose_profile=True,
                )

    def test_select_expose_profile_true_exposes_whitelist_and_filters_private(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            seed = root / "seed"
            seed.mkdir()
            (seed / "cfg.py").write_text("VAL = 1\n")
            digest = tree_digest(seed)
            pub_w, hold_w = b"public-w", b"holdout-w"
            patch_oom = "--- a/cfg.py\n+++ b/cfg.py\n@@ -1 +1 @@\n-VAL = 1\n+VAL = 2\n"
            patch_ok = "--- a/cfg.py\n+++ b/cfg.py\n@@ -1 +1 @@\n-VAL = 1\n+VAL = 4\n"

            def cpu(tree, workload):
                text = (tree / "cfg.py").read_text()
                td = tree_digest(tree)
                if "VAL = 1" in text:
                    return Observation(
                        True, 10.0,
                        {"pre_pool_free_gib": 80.0, "moe_ms": 5.0, "oom_stage": None, "PRIVATE_LEAK": "secret"},
                        None, td,
                    )
                if "VAL = 2" in text:
                    return Observation(
                        False, None,
                        {"oom_stage": "post_pool", "oom_requested_gib": 18.0, "oom_free_gib": 14.0, "PRIVATE_LEAK": "secret"},
                        "out_of_memory", td,
                    )
                return Observation(
                    True, 7.0,
                    {"pre_pool_free_gib": 79.0, "moe_ms": 3.0, "oom_stage": None, "PRIVATE_LEAK": "secret"},
                    None, td,
                )

            seen_feedback = []
            answers = iter([patch_oom, patch_ok])

            def fake_propose(task, source, history, *, timeout):
                seen_feedback.append(json.loads(json.dumps(history)))
                return {"hypothesis": "try", "source": json.dumps({"patch": next(answers)})}

            result = rtb.select(
                "bs8", seed, digest, pub_w, hold_w, cpu, rounds=2, seconds=30,
                proposal=fake_propose, expose_profile=True,
            )
            self.assertTrue(result["expose_profile"])
            # Baseline profile exposed to round 1
            self.assertEqual(
                seen_feedback[0][0]["baseline"]["profile"],
                {"pre_pool_free_gib": 80.0, "moe_ms": 5.0, "oom_stage": None},
            )
            # OOM profile exposed to round 2
            self.assertEqual(
                seen_feedback[1][1]["observation"]["profile"],
                {"oom_stage": "post_pool", "oom_requested_gib": 18.0, "oom_free_gib": 14.0},
            )
            # Accepted round 2 profile recorded in public history
            self.assertEqual(
                result["selected"]["public"][2]["observation"]["profile"],
                {"pre_pool_free_gib": 79.0, "moe_ms": 3.0, "oom_stage": None},
            )
            # Private field NEVER leaks anywhere in feedback
            self.assertNotIn("PRIVATE_LEAK", json.dumps(seen_feedback))
            self.assertNotIn("PRIVATE_LEAK", json.dumps(result["selected"]["public"]))

    def test_cli_expose_profile_flag(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            seed = root / "seed"
            seed.mkdir()
            (seed / "runtime.py").write_text("value = 1\n")
            patch = "--- a/runtime.py\n+++ b/runtime.py\n@@ -1 +1 @@\n-value = 1\n+value = 2\n"

            def program(name, body):
                path = root / name
                path.write_text("#!" + sys.executable + "\n" + body)
                path.chmod(0o700)
                return path

            program("cc-gpt", 'print("ANTHROPIC_MODEL=gpt-6.3-astra")')
            program("claude", f"""
import json, sys
request = json.loads(sys.stdin.read())
assert "private-sentinel" not in json.dumps(request)
assert request["observations"][0]["baseline"]["profile"] == {{"covered_mesh_us": 420000.0, "stage0_peak_gib": 60.0}}
print(json.dumps(dict(modelUsage={{"gpt-6.3-astra": {{}}}}, result=json.dumps(dict(hypothesis="edit", source=json.dumps({{"patch": {patch!r}}}))))))
""")
            worker = program("worker", f"""
import argparse, hashlib, json, pathlib, sys
sys.path.insert(0, {str(ROOT / 'eval')!r})
from transfer_revision import tree_digest
p = argparse.ArgumentParser()
for k in ("case", "tree", "output"): p.add_argument("--" + k)
a = p.parse_args()
payload = sys.stdin.buffer.read()
tree = pathlib.Path(a.tree)
elapsed = 10.0 if "value = 1" in (tree / "runtime.py").read_text() else 6.0
pathlib.Path(a.output).write_text(json.dumps(dict(
    valid=True, elapsed_ms=elapsed,
    profile={{"covered_mesh_us": 420000.0, "stage0_peak_gib": 60.0, "private-sentinel": 999}},
    workload_sha256=hashlib.sha256(payload).hexdigest(),
    tree_sha256=tree_digest(tree),
)))
""")
            pub, hold, out = root / "pub", root / "hold", root / "frozen.json"
            pub.write_bytes(b"pub")
            hold.write_bytes(b"hold")
            env = dict(os.environ, PATH=str(root) + os.pathsep + os.environ["PATH"])
            subprocess.run(
                [sys.executable, str(ROOT / "eval/run_transfer_blind.py"), "select",
                 "--case", "sft", "--seed", str(seed), "--seed-sha256", tree_digest(seed),
                 "--public", str(pub), "--holdout", str(hold), "--cpu-worker", str(worker),
                 "--worker-timeout", "10", "--rounds", "1", "--seconds", "15",
                 "--expose-profile", "--output", str(out)],
                env=env, check=True, timeout=30,
            )
            frozen = json.loads(out.read_text())
            self.assertTrue(frozen["expose_profile"])
            self.assertEqual(
                frozen["selected"]["public"][0]["baseline"]["profile"],
                {"covered_mesh_us": 420000.0, "stage0_peak_gib": 60.0},
            )


if __name__ == "__main__":
    unittest.main()
