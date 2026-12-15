"""An unmodeled launch cannot silently shorten the reported critical path."""
from pathlib import Path
import json
import sys
from tempfile import TemporaryDirectory
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pkg"))
from decode_costs import kernel_lookup
from decode_timeline import native_network_lookup, replay, replay_profile
from unittest.mock import patch
from programmatic_launch import LaunchEdge, SideLaunch, stream_span


class TimelineCoverage(unittest.TestCase):
    def test_side_stream_waits_then_joins(self):
        kernels = [("a", 4), ("b", 2), ("c", 3)]
        edges = {("a", "b"): LaunchEdge(.5, 0), ("b", "c"): LaunchEdge(1, 0)}
        self.assertEqual(stream_span(kernels, edges), 7)
        self.assertEqual(stream_span(kernels, edges, SideLaunch(0, 2, 6)), 13)

    def test_joint_expert_time_is_shared_between_all_ranks(self):
        traces = [[("ep8_fused", 0, (21, 8, {j: 2 for j in range(5)}, "run_ep8_bkp_nvls_push")),
                   ("nvls", "poll", ("moe", r, 8, True))] for r in range(8)]
        result = replay_profile(traces, network=lambda *args: self.fail())
        expected = kernel_lookup()("nvls", "expert_and_poll", ("moe", 0, 8, True, 21, 5))[1]
        self.assertGreater(expected, 0)
        self.assertEqual(result["covered_us"], expected)
        self.assertEqual(result["critical_path_us"], {"nvls_expert_and_poll": expected})
        traces[-1].pop()
        with self.assertRaises(ValueError):
            replay_profile(traces, network=lambda *args: self.fail())

    def test_sharded_sampler_waits_for_other_ranks(self):
        name = "distributed_sharded_sample_v2_i64"
        args = (8, 31040, "torch.bfloat16", 8, 20, .95, True)
        traces = [[("test", "pre", 18 if r == 7 else 2), ("sampling", name, args),
                   ("test", "post", 10 if r == 0 else 1)] for r in range(8)]
        def cost(op, label, args):
            return label, 4 if op == "sampling" else args
        result = replay_profile(traces, network=lambda *a: self.fail(), kernel=cost)
        self.assertEqual(result["covered_us"], 32)
        self.assertEqual(result["rank_collective_wait_us"][0][name], 16)
        traces[0].pop(1)
        with self.assertRaisesRegex(ValueError, "missing participants"):
            replay_profile(traces, network=lambda *a: self.fail(), kernel=cost)

    def test_profile_counts_rendezvous_once(self):
        group = (0, 1)
        traces = [[("test", "projection", 8), ("all_reduce", group, 512)],
                  [("test", "attention", 3), ("all_reduce", group, 512)]]
        with patch("decode_timeline.kernel_lookup", return_value=lambda op, name, t: (name, t)), \
                patch("decode_timeline.network_lookup", return_value=lambda *_: 2):
            result = replay_profile(traces)
        self.assertEqual(result["covered_us"], 10)
        self.assertEqual(result["critical_path_us"], {"projection": 8, "all_reduce": 2})
        self.assertEqual(result["collectives_per_rank"], [{"all_reduce": 1}] * 2)
        self.assertEqual(result["local_start_spread"], [dict(host=0, op="all_reduce", calls=1, mean_us=5.)])
        self.assertEqual(result["rank_collective_wait_us"], [{"all_reduce": 0}, {"all_reduce": 5}])
        self.assertEqual(result["rank_collective_transfer_us"], [{"all_reduce": 2}] * 2)

    def test_typed_native_profile_requires_matching_group_and_dtype(self):
        group = tuple(range(16))
        rows = [[dict(rank=i, op="all_reduce", members=group, dtype="bfloat16", nbytes=64,
                      launches=1, median_us=i+1, samples_us=[i+1]*3)] for i in group]
        lookup = native_network_lookup({"ranks": rows}, launches=1)
        traces = [[("all_reduce", group, (64, "bfloat16"))] for _ in group]
        self.assertEqual(replay_profile(traces, network=lookup)["covered_us"], 16)
        with self.assertRaisesRegex(ValueError, "No native collective"):
            lookup("all_reduce", group, (64, "float32"))
        for i, trial in enumerate(([30, 1, 1], [1, 30, 1], [1, 1, 30])):
            rows[i][0].update(median_us=1, samples_us=trial)
        self.assertEqual(native_network_lookup({"ranks": rows}, launches=1)("all_reduce", group, (64, "bfloat16")), 30)
        rows[-1][0]["samples_us"].pop()
        with self.assertRaisesRegex(ValueError, "Unaligned"):
            native_network_lookup({"ranks": rows}, launches=1)
        rows[-1] = []
        with self.assertRaisesRegex(ValueError, "missing participants"):
            native_network_lookup({"ranks": rows}, launches=1)

    def test_ep8_collective_profile_and_fused_expert_arrival(self):
        group = tuple(range(8))
        rows = [[dict(rank=i, op="all_reduce", members=group, dtype="bfloat16", nbytes=65536,
                      launches=16, median_us=2, samples_us=[2]*3)] for i in group]
        with self.assertRaisesRegex(ValueError, "Incomplete native 16-rank"):
            native_network_lookup({"ranks": rows}, launches=16)
        lookup = native_network_lookup({"ranks": rows}, launches=16, world_size=8)
        traces = [[("ep8_fused", 0, i+1), ("all_reduce", group, (65536, "bfloat16"))] for i in group]
        with patch("decode_timeline.kernel_lookup", return_value=lambda op, name, us: (op, us)):
            result = replay_profile(traces, network=lookup)
        self.assertEqual(result["covered_us"], 10)
        self.assertEqual(result["all_reduce_start_spread_by_phase"],
                         [dict(host=0, preceding_component="expert", calls=1, mean_us=7.)])

    def test_attention_lookup_preserves_request_lengths(self):
        data = Path(__file__).resolve().parents[1] / "gpu_unit/data"
        lengths = [8192 - i % 41 for i in range(128)]
        first, second = lengths[:64], lengths[64:]
        def query(lookup, chunk):
            return lookup("attention_geometry", 0, (64, 4, 1, 256, chunk))
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            for item in data.glob("*.json"):
                if item.name != "decode_fa3_fixed_sm90.json":
                    (root / item.name).symlink_to(item)
            lookup = kernel_lookup(root)
            self.assertIsNotNone(query(lookup, first)[1])
            self.assertEqual(query(lookup, second), ("paged_fa3", None))
            row = dict(rows=64, max_length=max(second), q_heads=4, kv_heads=1,
                       sequence_lengths=second, median_us=123.45)
            (root / "decode_fa3_fixed_sm90.json").write_text(json.dumps({"entries": [row]}))
            fixed = kernel_lookup(root)
            self.assertEqual(query(fixed, first), query(lookup, first))
            self.assertEqual(query(fixed, second), ("paged_fa3", 123.45))

    def test_store_lookup_requires_matching_dispatch_layout_and_addresses(self):
        data = Path(__file__).resolve().parents[1] / "gpu_unit/data"
        filename = "decode_seed_gqa_sm90.json"
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            for item in data.glob("*.json"):
                if item.name != filename:
                    (root / item.name).symlink_to(item)
            store = dict(variant="cuda_pdl", geometry=[8, 2560], locations=[31, 63], median_us=12)
            row = dict(sequence_lengths=[32, 64], page_geometry=[64], variant="gate", median_us=45,
                       fp8_qkv_store=store)
            (root / filename).write_text(json.dumps({"entries": [row]}))
            lookup = kernel_lookup(root)
            def price(variant, stride, loc):
                return lookup("fp8_qkv_store", 0, (variant, (8, stride), (31, loc)))[1]
            self.assertEqual(price("cuda_pdl", 2560, 63), 12)
            self.assertIsNone(price("triton_pdl", 2560, 63))
            self.assertIsNone(price("cuda_pdl", 2048, 63))
            self.assertIsNone(price("cuda_pdl", 2560, 62))

    def test_projection_lookup_matches_archive_dispatch_and_layout(self):
        data = Path(__file__).resolve().parents[1] / "gpu_unit/data"
        filename = "decode_seed_projection_sm90.json"
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            for item in data.glob("*.json"):
                if item.name != filename:
                    (root / item.name).symlink_to(item)
            layout = ["torch.bfloat16", [4096, 1], "torch.bfloat16", [4096, 1], None]
            row = dict(name="router", m=8, k=4096, n=512, module="ReplicatedLinear",
                       backend="UnquantizedLinearMethod", layout=layout, branch="run_auto_prefetch_v4", median_us=11)
            (root / filename).write_text(json.dumps({"entries": [row]}))
            lookup = kernel_lookup(root)
            def price(branch, layout):
                args = (8, 4096, 512, "ReplicatedLinear", "UnquantizedLinearMethod", layout, branch)
                return lookup("projection", "router", args)[1]
            self.assertEqual(price(row["branch"], layout), 11)
            self.assertIsNone(price("run_auto_prefetch_v3", layout))
            layout[1] = [8192, 1]
            self.assertIsNone(price(row["branch"], layout))

    def test_gdn_conv_lookup_keeps_kernel_layout_and_slot_order(self):
        data = Path(__file__).resolve().parents[1] / "gpu_unit/data"
        filename = "decode_seed_gdn_sm90.json"
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            for item in data.glob("*.json"):
                if item.name != filename:
                    (root / item.name).symlink_to(item)
            args = [8, 2560, 16, 2576, 2576, 9, 1536, 3, 4608, 3, 1, 1536, 4, 4, 1,
                    "torch.bfloat16", "torch.int32", "silu", *range(1, 9)]
            record = dict(op="gdn_fused_conv", signature=args, median_us=5.3)
            state = ["indexed", 8, "torch.bfloat16", 9, 8, 128, 128, *range(1, 9)]
            (root / filename).write_text(json.dumps({"convolution": [record], "state_access": [
                dict(signature=state, median_us=6.1)]}))
            lookup = kernel_lookup(root)
            def recurrence(signature):
                return lookup("gdn_geometry", 0, (8, 2, 8, 128, 128, signature))[1]
            self.assertEqual(recurrence(state), 6.1)
            self.assertIsNone(recurrence(["gather_scatter", *state[1:]]))
            self.assertIsNone(recurrence(state[:-8] + state[-8:][::-1]))
            self.assertEqual(lookup("gdn_fused_conv", 0, args)[1], 5.3)
            self.assertIsNone(lookup("gdn_conv", 0, args)[1])
            self.assertIsNone(lookup("gdn_fused_conv", 0, args[:-8] + args[-8:][::-1])[1])
            args[3:5] = [2560, 16]
            self.assertIsNone(lookup("gdn_fused_conv", 0, args)[1])

    def test_unknown_launch(self):
        with self.assertRaisesRegex(ValueError, "Unmodeled decode operation"):
            replay([[("new_kernel", 0, ())]])

    def test_missing_kernel_after_observation(self):
        with self.assertRaisesRegex(ValueError, "Missing attention_geometry"):
            replay([[("attention", 0, (8, 16, 256))]])


if __name__ == "__main__":
    unittest.main()
