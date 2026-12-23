"""Check the hardware policy shipped in each independently built Harbor task."""
from pathlib import Path
import runpy
import sys
import tomllib
import unittest


TASKS = Path(__file__).resolve().parents[1] / "tasks"


class TestHardware(unittest.TestCase):
    def test_gpu_policy_across_tasks(self):
        for spec in TASKS.glob("*/task.toml"):
            with self.subTest(task=spec.parent.name):
                cfg = tomllib.loads(spec.read_text())["environment"]
                old_path = sys.path[:]
                previous = sys.modules.pop("prep_pack", None)
                try:
                    sys.path.insert(0, str(spec.parent / "environment"))
                    bootstrap = runpy.run_path(str(spec.parent / "environment/bootstrap.py"))
                finally:
                    sys.path[:] = old_path
                    sys.modules.pop("prep_pack", None)
                    if previous is not None:
                        sys.modules["prep_pack"] = previous
                check = bootstrap["check_gpu_model"]
                for model in cfg["gpu_types"]:
                    check([("NVIDIA " + model, (9, 0))] * cfg["gpus"])
                check([("NVIDIA L20X", [8, 9])] * cfg["gpus"])
                for rejected in ([("NVIDIA L20", (8, 9))], [("NVIDIA L20X", (8, 6))],
                                 [("NVIDIA A100", (8, 0))], [("NVIDIA B200", (10, 0))],
                                 [("NVIDIA L20X", (9, 0)), ("NVIDIA H200", (9, 0))]):
                    with self.assertRaises(RuntimeError):
                        check(rejected)
                floor = bootstrap.get("MIN_GPU_MEMORY_GIB", 0)
                self.assertEqual("H100" in cfg["gpu_types"], floor <= 80)
                self.assertIn("L20X", cfg["gpu_types"])
                self.assertIn("H200", cfg["gpu_types"])

    def test_gaussian_reference_and_candidate_build_for_both_targets(self):
        env = TASKS / "gaussian_splatting/environment"
        self.assertIn('TORCH_CUDA_ARCH_LIST="8.9;9.0"', (env / "Dockerfile").read_text())
        self.assertIn("'TORCH_CUDA_ARCH_LIST': '8.9;9.0'", (env / "workspace/bench/bench.py").read_text())
