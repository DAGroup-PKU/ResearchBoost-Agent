"""Check native hybrid placement with a resident shard that has no gradient."""
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pkg"))
from megatron_optimizer_worker import timed_hybrid_shards


def verify(path):
    for gradient_dtype in (torch.float32, torch.bfloat16):
        shards = []
        for i, size in enumerate((4096, 1024, 2048)):
            p = torch.empty(size, dtype=torch.bfloat16, device="meta")
            p.main_grad = torch.empty(size, dtype=gradient_dtype, device="meta") if i else None
            shards.append((p, 0, size))
        for fraction, cpu_master, cpu_active in ((0, 0, 0), (.5, 4096, 0), (1, 7168, 3072)):
            storage = {}
            peak = {}
            timed_hybrid_shards(path, shards, fraction, True, None, gradient_dtype,
                                gradient_attr="main_grad", storage_breakdown=storage, step_peak=peak)
            assert peak["cuda"]["live_change_bytes"] == 0, peak
            if fraction < 1 and gradient_dtype == torch.bfloat16:
                assert peak["cuda"]["extra_peak_bytes"] >= 2048 * 4, peak
            for device, master, active in (("cpu", cpu_master, cpu_active),
                                            ("cuda", 7168-cpu_master, 3072-cpu_active)):
                expected_grad = 4*active if device == "cpu" or gradient_dtype == torch.bfloat16 else 0
                for role, expected in (("master", 4*master), ("gradient", expected_grad),
                                       ("exp_avg", 4*active), ("exp_avg_sq", 4*active)):
                    assert storage[device].get(role, 0) == expected, (device, role, storage, expected)
    print("Verified hybrid storage for six precision/placement controls with an inactive leading shard.")


if __name__ == "__main__":
    verify(sys.argv[1])
