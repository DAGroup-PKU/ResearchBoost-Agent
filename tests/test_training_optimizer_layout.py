"""Check dense/EP shard coverage, then update gradients resulting from real autograd."""
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pkg"))
from megatron_optimizer_layout import local_shards
from megatron_optimizer_worker import step_local_shards, step_device_shards


def verify(base):
    torch.manual_seed(122)
    params = [torch.nn.Parameter(torch.randn(n, dtype=torch.bfloat16)) for n in (999, 333, 1400, 570)]
    params[-1].allreduce = False
    sum(p.float().square().sum() for p in params).backward()
    seen = {p: torch.zeros(p.numel(), dtype=torch.int32) for p in params}
    for rank in range(8):
        shards = local_shards(params, rank, 8, 0, 1, bucket_size=1300)
        for p, start, end in shards:
            seen[p][start:end] += 1
        for frac in (0, 0.5, 1):
            copies, updates = step_local_shards(base / "optimizer/cpu_offloading/hybrid_optimizer.py", shards, frac)
            total = sum(e - s for _, s, e in shards)
            cpu = sum(n for device, n in updates if device == "cpu")
            assert cpu == sum(src // 2 for a,b,src,dst in copies if (a,b) == ("cuda","cpu"))
            assert cpu == sum(dst // 2 for a,b,src,dst in copies if (a,b) == ("cpu","cuda"))
            assert sum(n for _, n in updates) == total
            if frac in (0, 1):
                assert cpu == frac * total
        measured = json.loads((Path(__file__).resolve().parents[1] / "gpu_unit/data/train_adam_sm90.json").read_text())
        for dtype in (torch.float32, torch.bfloat16):
            launches, state = step_device_shards(shards, dtype, dtype)
            assert sum(map(sum, launches)) == total
            gpu = next(e for e in measured["entries"] if e["moment_dtype"] == str(dtype))
            assert state == {k: total * size for k, (_, count, size) in gpu["state"].items()}
    for p in params:
        assert (seen[p] == (1 if getattr(p, "allreduce", True) else 8)).all()
    print("Eight dense shards and one expert shard per rank matched optimizer updates and copy element counts.")


if __name__ == "__main__":
    verify(Path(sys.argv[1]))
