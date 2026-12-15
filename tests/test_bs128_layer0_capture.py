"""Check TP regrouping and request identity independently of CUDA."""
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "gpu_unit"))
from compare_bs128_layer0 import compare


class LayerCapture(unittest.TestCase):
    def test_reassembles_heads_and_rejects_rank_permutation(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            for dp in (1, 2):
                folder = root / str(dp)
                folder.mkdir()
                sequences = {r: dict(prompt_length=3, prompt_sha256=r, generated=[7] * 4) for r in ("a", "b")}
                (folder / "sequences.json").write_text(json.dumps(sequences))
                tp = 16 // dp
                for step in range(4):
                    for rank in range(16):
                        group = rank // tp
                        ids = ["a", "b"] if dp == 1 else [["b"], ["a"]][group]
                        lane = rank % tp
                        heads = torch.stack([torch.arange(16) + 16 * (rid == "a") for rid in ids])
                        shard = heads.chunk(tp, dim=1)[lane]
                        fields = dict(normalized=heads[:, :1], state_out=shard, gated=shard,
                                      local_output=shard.sum(1, keepdim=True))
                        torch.save(dict(rids=ids, input_ids=torch.tensor([7]*len(ids)),
                                        positions=torch.tensor([3+step]*len(ids)), sequence_lengths=torch.tensor([4+step]*len(ids)),
                                        attn_tp_rank=lane, attn_tp_size=tp, fields=fields),
                                   folder / f"attention-step{step}-rank{rank}.pt")
            result = compare(root/"1", root/"2")
            self.assertEqual(result["matched_rows"], 8)
            self.assertTrue(all(v["rms"] == 0 for v in result["stages"].values()))
            self.assertIsNone(result['first_observed_decode_difference'])
            file = root/"2/attention-step0-rank7.pt"
            capture = torch.load(file, weights_only=True)
            capture['fields']['state_out'] = capture['fields']['state_out'].clone() + 1
            torch.save(capture, file)
            changed = compare(root/'1', root/'2')['first_observed_decode_difference']
            self.assertEqual((changed['stage'], changed['rid'], changed['coordinate']), ('state_out','b',14))
            capture["attn_tp_rank"] = 0
            torch.save(capture, file)
            with self.assertRaisesRegex(ValueError, "topology"):
                compare(root/"1", root/"2")


if __name__ == "__main__":
    unittest.main()
