"""Check which sparse label operations own a virtual weight slab."""
from pathlib import Path
import sys
import unittest
from types import SimpleNamespace

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pkg"))
from sglang_weight_loader import ExpertMatrices, LoaderAllocations, replay_w13_layout


class StorageTest(unittest.TestCase):
    def test_w13_layout_checks_row_contents_and_gather_sizes(self):
        trace = LoaderAllocations()
        layer = SimpleNamespace(w13_weight=ExpertMatrices((3, 8, 16)))
        def native(method, shadow):
            slab = shadow.w13_weight.data
            self.assertEqual(slab.shape, (3, 8, 16))
            order = torch.tensor([0, 4, 1, 5, 2, 6, 3, 7])
            for expert in range(slab.shape[0]):
                slab[expert] = slab[expert][order]
            method.w13_swiglu_interleaved = True
        replay_w13_layout(SimpleNamespace(), layer, native, trace)
        self.assertTrue(layer.w13_swiglu_interleaved)
        self.assertEqual(sum(e[0] == "malloc" and e[2] == 256 for e in trace.events), 3)
        def wrong(method, shadow):
            method.w13_swiglu_interleaved = True
        with self.assertRaisesRegex(ValueError, "W13 rows"):
            replay_w13_layout(SimpleNamespace(), layer, wrong, trace)

    def test_copy_view_and_p2p_reference_lifetimes(self):
        trace = LoaderAllocations()
        matrix = ExpertMatrices((4, 8, 16), allocations=trace)
        view = matrix[:2]
        send = view.index_select(0, torch.tensor([0, 1]))
        request_buffer = send.labels
        del matrix, send
        self.assertEqual(trace.events, [("malloc", 0, 1024), ("malloc", 1, 512)])
        del request_buffer
        self.assertEqual(trace.events[-1], ("free", 1))
        del view
        self.assertEqual(trace.events[-1], ("free", 0))


if __name__ == "__main__":
    unittest.main()
