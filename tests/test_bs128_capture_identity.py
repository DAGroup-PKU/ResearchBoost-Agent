"""Protect the row identity used to locate TP/DP numerical divergence."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import sys
import unittest

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "gpu_unit"))
from compare_bs128_aligned import compare, row_keys


class CaptureIdentity(unittest.TestCase):
    def test_matches_across_row_order_but_rejects_different_history(self):
        def capture(rids):
            return dict(rids=rids, positions=torch.tensor([4, 4]), sequence_lengths=torch.tensor([5, 5]),
                        input_ids=torch.tensor([19, 19]))
        seq = dict(prompt_length=3, generated=[4, 19], prompt_sha256="one")
        seqs = {"a": seq, "b": dict(seq, prompt_sha256="two")}
        reference = row_keys(capture(["a", "b"]), seqs)
        self.assertEqual(reference[::-1], row_keys(capture(["b", "a"]), seqs))
        changed = dict(seqs, a=dict(seq, generated=[5, 19]))
        self.assertNotEqual(reference[0], row_keys(capture(["a", "b"]), changed)[0])
        with self.assertRaisesRegex(ValueError, "served sequence"):
            row_keys(capture(["a", "b"]), dict(seqs, a=dict(seq, generated=[4, 20])))

    def test_reports_first_difference_after_row_permutation(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            for label, suffix, ids in (("tp", "rank0", ["a", "b"]), ("dp", "global", ["b", "a"])):
                path = root / label
                path.mkdir()
                seqs = {rid: dict(prompt_length=3, prompt_sha256=rid, generated=[9]*4) for rid in ids}
                (path / "sequences.json").write_text(json.dumps(seqs))
                for step in range(4):
                    layer = torch.tensor([[1.] if rid == "a" else [2.] for rid in ids])
                    scores = layer.repeat(60, 1, 1)
                    selected = torch.arange(10).repeat(60, 2, 1)
                    if label == "dp":
                        selected[11, 0, 0] = 10
                        scores[11, 0] += 1
                    torch.save(dict(rids=ids, input_ids=torch.tensor([9, 9]),
                                    positions=torch.tensor([3+step]*2), sequence_lengths=torch.tensor([4+step]*2),
                                    layer_hidden={0: layer}, scores=scores, selected=selected), path / f"router-step{step}-{suffix}.pt")
            outcome = compare(root/"tp", root/"dp")
            self.assertEqual(outcome["matched_rows"], 8)
            self.assertEqual(outcome["routing"][11], dict(layer=11, changed_top1=4, changed_expert_set=4, replaced_slots=4))
            self.assertEqual(outcome["moe_input"][0]["rows_differ"], 0)
            self.assertEqual([(s["layer"], s["rows_differ"]) for s in outcome["router_logits"]
                              if s["rows_differ"]], [(11, 4)])


if __name__ == "__main__":
    unittest.main()
