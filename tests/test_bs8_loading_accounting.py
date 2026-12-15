"""Check alignment of expert-loader and nested exchange memory observations."""
from pathlib import Path
import sys

import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "gpu_unit"))
from summarize_bs8_loading import summarize


def snapshot(step):
    return dict(total=10000, free=9900-10*step, allocated=step, active=3*step, reserved=6*step)


class LoadingAccountingTest(unittest.TestCase):
    def test_conservation_and_exchange_coverage(self):
        rows = [dict(phase=f"peer_{i}", layer=0, before=snapshot(i-1), after=snapshot(i))
                for i in range(1, 8)]
        rows.extend(dict(phase="expert_load", layer=i, before=snapshot(i*10), after=snapshot(i*10+8))
                    for i in range(60))
        pool = dict(queries=[dict(distributed=True, local=snapshot(600))], preload_free_gib=9900/2**30)
        summary = summarize(rows, pool, expect_exchanges=True)
        for phase, steps in (("first_exchanges", 7), ("other_expert_loading", 473),
                             ("between_loads_and_before_pool", 120)):
            assert summary[phase] == dict(torch_allocated=steps, torch_pending_free=2*steps,
                                          torch_cache=3*steps, outside_torch=4*steps)
        with self.assertRaisesRegex(ValueError, "exchange sequence"):
            summarize(rows[1:], pool, expect_exchanges=True)
        with self.assertRaisesRegex(ValueError, "expert loading trace"):
            summarize(rows[:-1], pool, expect_exchanges=True)


if __name__ == "__main__":
    unittest.main()
