"""Exercise original group partition, gradient copy, optimizer update and copy-back."""
from collections import Counter
from pathlib import Path
import sys

import torch
from torch._subclasses.fake_tensor import FakeTensorMode

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pkg"))
from megatron_optimizer_worker import CopyObserver, Streams, load_hybrid_optimizer, timed_adamw


def run(path, fraction, overlap):
    streams = Streams()
    cls = load_hybrid_optimizer(path, streams)
    copies = Counter()

    def copy(src, dst):
        copies[src.device.type, dst.device.type] += dst.numel()
        streams.current_stream().submit(1.0)

    with FakeTensorMode(), CopyObserver(copy):
        params = [torch.empty(n, device="cuda", dtype=torch.bfloat16) for n in (8, 5, 7)]
        updates = Counter()
        def cost(device, counts):
            updates[device] += sum(counts)
            return sum(counts) * (10 if device == "cpu" else 1)

        opt = cls(params, offload_fraction=fraction, param_update_in_fp32=True,
                  overlap_cpu_optimizer_d2h_h2d=overlap, cpu_optimizer_cls=timed_adamw(streams, "cpu", cost),
                  gpu_optimizer_cls=timed_adamw(streams, "cuda", cost), lr=0.001, fused=True)
        for p in params:
            p.grad = torch.ones_like(p)
        for _ in range(2):
            start = max(streams.host_us, streams.active.ready_us)
            updates.clear()
            copies.clear()
            opt.step()
            # Historical worker selects whole parameters until it reaches the threshold.
            expected = {0: 0, 0.5: 13, 1: 20}[fraction]
            assert updates["cpu"] == expected and updates["cuda"] == 20 - expected
            assert max(streams.host_us, streams.active.ready_us) >= start + max(20 - expected, expected * 10)
            assert copies["cuda", "cpu"] == copies["cpu", "cuda"] == expected, copies
            assert sum(p.numel() for p in opt.gpu_params_map_cpu_copy) == expected
            for p in params:
                expected_device = "cpu" if p in opt.gpu_params_map_cpu_copy else "cuda"
                for name in ("exp_avg", "exp_avg_sq", "master_param"):
                    assert opt.state[p][name].device.type == expected_device
                    assert opt.state[p][name].dtype == torch.float32


if __name__ == "__main__":
    for fraction in (0, 0.5, 1):
        for overlap in (False, True):
            run(sys.argv[1], fraction, overlap)
    print("Archived optimizer passed two steps for six placement and stream configurations.")
