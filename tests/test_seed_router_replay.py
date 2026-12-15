"""Replay native unmodified BS8 router logits and compare selected IDs and weights on each rank."""
import json
import os
from pathlib import Path
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pkg"))


def check(model, switches, directory):
    os.environ.update(json.loads(switches.read_text())["environment"])
    from sglang_decode import decode_events
    torch.set_num_threads(1)
    for step in range(4):
        for rank in range(8):
            data = torch.load(directory / f"router-step{step}-rank{rank}.pt", weights_only=True, map_location="cpu")
            scores, selected, weights = (data[key] for key in ("scores", "selected", "weights"))
            assert scores.shape == (60, 8, 512) and selected.shape == weights.shape == (60, 8, 10)
            assert torch.isfinite(scores).all() and torch.isfinite(weights).all()
            visited = []
            def observe(layer, output):
                ids = output.topk_ids
                expected = selected[layer]
                if ids.shape != expected.shape or not torch.equal(ids, expected):
                    raise AssertionError((step, rank, layer, "local top-k slots differ"))
                torch.testing.assert_close(output.topk_weights.float(), weights[layer].float(), rtol=1e-4, atol=1e-5)
                visited.append(layer)

            lengths = data["sequence_lengths"].tolist()
            assert len(lengths) == 8 and min(lengths) > 0
            events = decode_events(model, 8, 8, lambda layer, rows, width: scores[layer], rank=rank,
                                   sequence_lengths=lengths, page_decode_steps=32,
                                   observe_topk=observe)
            assert visited == list(range(60))
            assert [i for op, i, _ in events if op == "expert_geometry"] == list(range(60))
            for op, layer, payload in events:
                if op == "expert_geometry":
                    ids = selected[layer]
                    counts = torch.bincount(ids[ids >= 0], minlength=64)
                    assert payload[1] == counts.tolist()
        print(f"Matched native top-k IDs, weights and rank-local expert counts for step {step}", flush=True)


if __name__ == "__main__":
    check(sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3]))
