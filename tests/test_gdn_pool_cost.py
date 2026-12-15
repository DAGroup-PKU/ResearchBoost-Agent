from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pkg"))
from gdn_pool_cost import GDNPoolCosts


class PoolCost(unittest.TestCase):
    def test_requires_heldout_accuracy_and_preserves_layout(self):
        def sig(n, slot=1):
            return [1, 32, 4, n, 32, 3, 96, 3, 1, "torch.bfloat16", slot]
        def measure(n, us, role):
            return role, {"convolution":[dict(op="gdn_conv", signature=sig(n), median_us=us)]}
        fit = [measure(n, 3, "fit") for n in (33, 100, 513)]
        held = [measure(n, 3.1, "holdout") for n in (75, 450)]
        curve = GDNPoolCosts(fit + held)
        self.assertEqual(curve.lookup("gdn_conv", sig(222)), 3)
        self.assertIsNone(curve.lookup("gdn_conv", sig(514)))
        self.assertIsNone(curve.lookup("gdn_conv", sig(222, 2)))
        self.assertIsNone(GDNPoolCosts(fit + held + [measure(199, 5, "holdout")]).lookup("gdn_conv", sig(222)))


if __name__ == "__main__":
    unittest.main()
