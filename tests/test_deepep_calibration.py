"""Distinguish equal-size DeepEP workloads by participant order, token routes and SM allocation."""
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pkg"))
from sft_submission import apply_slime_environment, cp_communication, dispatch_settings, recomputation
from routing_workload import deepep_num_sms, rank_route_costs, route_digest


class DeepEPCalibration(unittest.TestCase):
    def test_original_submission_controls_framework(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "switches.json"
            payload = dict(environment={"SLIME_RECOMPUTE_MOE_EVERY": "4"},
                           train_args=["--cp-comm-type", "all_gather"])
            path.write_text(json.dumps(payload))
            with patch.dict(os.environ, TRANSFER_LAW_SUBMISSION_SWITCHES=str(path), SLIME_RECOMPUTE_MOE_EVERY_S0="1"):
                apply_slime_environment()
                self.assertEqual(os.environ["SLIME_RECOMPUTE_MOE_EVERY"], "4")
                self.assertNotIn("SLIME_RECOMPUTE_MOE_EVERY_S0", os.environ)
                self.assertEqual(cp_communication(48), "all_gather")
                self.assertEqual(recomputation(["moe_act"]), ("full", None))
                self.assertEqual(dispatch_settings().recompute_method, "uniform")
                self.assertEqual(dispatch_settings().recompute_num_layers, 1)
                payload["train_args"] = ["--recompute-granularity", "selective", "--recompute-modules",
                                         "moe_act", "layernorm", *payload["train_args"]]
                path.write_text(json.dumps(payload))
                self.assertEqual(recomputation(), ("selective", ["moe_act", "layernorm"]))
                self.assertIsNone(dispatch_settings().recompute_method)
                self.assertIsNone(dispatch_settings().recompute_num_layers)
                payload["train_args"].append("p2p")
                path.write_text(json.dumps(payload))
                self.assertEqual(cp_communication(2), ["all_gather", "p2p"])
                with self.assertRaises(ValueError):
                    cp_communication(48)

    def test_submission_and_cohort(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "switches.json"
            path.write_text(json.dumps({"train_args": ["--unrelated", "x", "--moe-flex-dispatcher-num-sms", "40"]}))
            with patch.dict(os.environ, TRANSFER_LAW_SUBMISSION_SWITCHES=str(path)):
                self.assertEqual(deepep_num_sms(), 40)
        ids = torch.tensor([[0, 1], [2, 3]])
        keys = tuple(route_digest(ids + i) for i in range(8))
        times = {f"{op}_{direction}": 1.0 for op in ("dispatch", "combine", "permute", "unpermute")
                 for direction in ("forward", "backward")}
        cohort = [dict(rank=i, digest=key, received=16384, times_us=times) for i, key in enumerate(keys)]
        profile = dict(width=3072, rows=16384, topk=8, num_sms=40, records=[cohort])
        costs = rank_route_costs(profile, 2, 40)
        self.assertEqual(costs[keys]["dispatch_forward", 16384, 16384], 1.)
        self.assertNotIn(keys[::-1], costs)
        self.assertNotIn((route_digest(ids.flip(0)), *keys[1:]), costs)
        with self.assertRaises(ValueError):
            rank_route_costs(profile, 2, 20)
        with self.assertRaises(ValueError):
            rank_route_costs(dict(profile, records=[cohort[::-1]]), 2, 40)


if __name__ == "__main__":
    unittest.main()
