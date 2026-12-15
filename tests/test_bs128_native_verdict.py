"""Incomplete native telemetry must not turn into candidate feedback."""
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "gpu_unit"))
from verify_bs128_native import adjudicate


def report():
    timing = dict(valid=True, batch_size=128, unit_ms_windows=[25.0]*3, unit_ms_mean=25.0)
    meta = dict(n_req=128, n_tok=128, all_match=True, matched_count=128, errors=[])
    candidate = dict(status="OK", gate2_pass=True, timing=timing, ttft_ratio=1.0,
        forcing=dict(meta=meta.copy(), kl=dict(positions=16384, missing=[]), kl_mean_ratio=1., kl_p99_ratio=1.),
        samples_gate3=dict(meta=meta.copy(), agreement=dict(tokens=16384, missing=[], agree_abs_mean=.01,
                                                            agree_abs_p99=.02, inside_ref_top20=1.)))
    return dict(reference=dict(timing=timing), candidate=candidate, ended_utc="complete")


class NativeVerdict(unittest.TestCase):
    def test_completed_failures(self):
        r = report()
        self.assertTrue(adjudicate(r)["valid"])
        c = r["candidate"]
        c.update(gate2_pass=False, ttft_ratio=1.16)
        self.assertEqual(adjudicate(r)["failure"], "latency_limit")
        c["forcing"]["meta"].update(matched_count=127, all_match=False)
        self.assertEqual(adjudicate(r), dict(valid=False, failure="incorrect_output", elapsed_ms=None))

    def test_incomplete_observations(self):
        for phase in ("forcing", "samples_gate3"):
            r = report()
            r["candidate"][phase]["meta"]["errors"].append("request interrupted")
            with self.assertRaises(ValueError):
                adjudicate(r)
        r = report()
        r["candidate"]["forcing"]["kl"]["positions"] -= 1
        with self.assertRaises(ValueError):
            adjudicate(r)


if __name__ == "__main__":
    unittest.main()
