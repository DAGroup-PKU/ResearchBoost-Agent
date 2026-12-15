from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "gpu_unit"))
from sft_device_capacity import compare, device_budgets


class DeviceCapacity(unittest.TestCase):
    def test_rank_local_nonallocator_memory(self):
        rows = [dict(rank=r, phase="schedule", before=dict(total=100, free=10, reserved=70+r))
                for r in range(16)]
        rows.append(dict(rank=0, phase="schedule", before=dict(total=100, free=20, reserved=61)))
        budgets = device_budgets(rows)
        self.assertEqual(budgets[:3], [81, 81, 82])
        models = [dict(rank=r, modeled_live_device_peak_bytes=82) for r in reversed(range(16))]
        self.assertEqual(compare(models, budgets)["over_budget_ranks"], [0, 1])
        # With a 2-byte safety reserve, effective budgets become [79, 79, 80, 81, 82, ...].
        res = compare(models, budgets, safety_reserve_bytes=2)
        self.assertEqual(res["over_budget_ranks"], [0, 1, 2, 3])
        self.assertEqual(res["effective_budgets_bytes"][:5], [79, 79, 80, 81, 82])
        self.assertEqual(res["headroom_bytes"][:5], [-3, -3, -2, -1, 0])
        with self.assertRaises(ValueError):
            compare(models, budgets, safety_reserve_bytes=-1)
        with self.assertRaises(ValueError):
            compare(models, budgets, safety_reserve_bytes=81)
        with self.assertRaises(ValueError):
            device_budgets(rows[2:])
        with self.assertRaises(ValueError):
            compare(models[:-1], budgets)


if __name__ == "__main__":
    unittest.main()
