"""Check the boundary between the public trace collector and private BS8 scorer."""
import io
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/"eval"), str(ROOT/"gpu_unit")]
from bs8_split_replay import copy_trace, stage_adapter, validate_layout
from price_bs8_forward import read_traces, validate_expert_work, validate_token_dispatch


class SplitReplay(unittest.TestCase):
    def test_adapter_excludes_costs_and_benchmark_results(self):
        with TemporaryDirectory() as tmp:
            stage = Path(tmp)
            stage_adapter(stage)
            self.assertTrue((stage/"pkg/sglang_decode.py").is_file())
            self.assertTrue((stage/"pkg/sglang_ep8.py").is_file())
            self.assertFalse((stage/"pkg/decode_costs.py").exists())
            self.assertFalse((stage/"gpu_unit/price_bs8_forward.py").exists())
            self.assertTrue((stage/"gpu_unit/bs8_pool_query.py").is_file())
            self.assertFalse((stage/"gpu_unit/bs8_allocator.py").exists())
            self.assertFalse(any(stage.rglob("memgraph.py")))
            self.assertFalse(any(stage.rglob("*.json")))

    def test_placement_requires_complete_primary_coverage_on_every_layer(self):
        records = [{"layers": [list(range(64*r, 64*(r+1))) + [17] for _ in range(60)]}
                   for r in range(8)]
        validate_layout(records)
        records[7]["layers"][59][63] = 0
        with self.assertRaisesRegex(ValueError, "cover all logical experts"):
            validate_layout(records)

    def test_event_handoff(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp)
            (path/"real").write_bytes(b"events")
            (path/"link").symlink_to(path/"real")
            os.mkfifo(path/"pipe")
            with self.assertRaises(OSError):
                copy_trace(path/"link",path/"copied")
            with self.assertRaises(ValueError):
                copy_trace(path/"pipe",path/"copied")
            copy_trace(path/"real",path/"copied")
            self.assertEqual((path/"copied").read_bytes(),b"events")

    def test_expert_work_is_checked_by_logical_id_across_replicas(self):
        resident, traces = [], []
        for rank in range(8):
            # Rank one has a copy of expert zero at local slot 64.
            labels = list(range(64 * rank, 64 * (rank + 1))) + [0]
            resident.append({"layers": [labels] * 60})
            slots = {i: 8 for i in range(1, 10)} if rank == 0 else {64: 8} if rank == 1 else {}
            traces.append([("ep8_fused", i, (1, 8, slots.copy(), "run_ep8_bkp")) for i in range(60)])
        expected = [[8] * 10 + [0] * 502 for _ in range(60)]
        validate_expert_work(traces, expected, resident)
        # Moving the same eight tokens to a different expert preserves total work.
        bad = traces[1][0][2][2]
        bad[0] = bad.pop(64)
        with self.assertRaisesRegex(ValueError, "logical expert loads"):
            validate_expert_work(traces, expected, resident)

    def test_exchange_between_tokens_preserves_histogram_but_fails_dispatch(self):
        expected = [[list(range(10 * row, 10 * row + 10)) for row in range(8)] for _ in range(60)]
        layout, physical, traces = [], [], []
        for rank in range(8):
            labels = list(range(64 * rank, 64 * (rank + 1)))
            layout.append({"layers": [labels] * 60})
            physical.append([[[i % 64 if i // 64 == rank else -1 for i in row] for row in layer]
                             for layer in expected])
            traces.append([("expert_geometry", i, (None, [int(k < 80) for k in labels], True))
                           for i in range(60)])
        validate_token_dispatch(traces, physical, expected, layout)
        a, b = physical[0][0][:2]
        a[0], b[0] = b[0], a[0]
        with self.assertRaisesRegex(ValueError, "per-token routing"):
            validate_token_dispatch(traces, physical, expected, layout)

    def test_rejects_private_score_or_wrong_input_in_event_stream(self):
        row = dict(step=0, traces=[], routed_slots=[], workload_sha256="expected")
        def read(obj):
            return list(read_traces(io.StringIO(json.dumps(obj)), ["expected"]*4))
        with self.assertRaises(ValueError):
            read(dict(row, elapsed_ms=1))
        with self.assertRaises(ValueError):
            read(dict(row, workload_sha256="different"))


if __name__ == "__main__":
    unittest.main()
