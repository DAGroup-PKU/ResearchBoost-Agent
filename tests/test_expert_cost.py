"""Evaluate frozen expert-work features on separate GPU route seeds and active-expert limits."""
import json
from pathlib import Path
import sys

import numpy as np

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root / "pkg"))
from expert_cost import ExpertCost


def test_holdout():
    data = root / "gpu_unit/data"
    fit = json.loads((data / "decode_moe_sm90.json").read_text())
    held = json.loads((data / "decode_moe_holdout_sm90.json").read_text())
    assert fit["seed"] != held["seed"]
    model = ExpertCost(fit)
    error = [abs(model.duration(model.geometry, e["counts"]) / e["median_us"] - 1)
             for e in held["entries"]]
    assert len(error) == 20
    assert np.median(error) < 0.05 and max(error) < 0.1


if __name__ == "__main__":
    test_holdout()
