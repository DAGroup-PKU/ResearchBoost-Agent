"""Compare native TE gating against the archived CPU path on independent input patterns."""
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import torch
import torch.distributed as dist

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pkg"))
from megatron_router import cpu_router, training_router


def measure(rows):
    torch.manual_seed(122)
    groups = SimpleNamespace(**dict.fromkeys(("tp", "cp", "tp_cp", "tp_dp_cp"), dist.group.WORLD))
    host = training_router(3072, 256, 8, groups)
    gpu = training_router(3072, 256, 8, groups).cuda()
    gpu.load_state_dict(host.state_dict())
    x = torch.randn(rows, 1, 3072, dtype=torch.bfloat16)
    grad = torch.randn(rows, 256)
    records = []
    maps = []
    for inputs in (x, -x):
        xc = inputs.detach().requires_grad_()
        xg = inputs.detach().cuda().requires_grad_()
        p, m = gpu(xg)
        p.backward(grad.cuda())
        with cpu_router():
            ref, mask = host(xc)
            ref.backward(grad)
        different = (m.cpu() != mask).any(-1).sum().item()
        if different:
            raise AssertionError(f"Top-k assignments differed on {different} rows")
        maps.append(mask)
        errors = {}
        for key, a, b in (("weights", p, ref), ("input_grad", xg.grad, xc.grad),
                          ("router_grad", gpu.weight.grad, host.weight.grad)):
            a, b = a.detach().cpu().float(), b.detach().float()
            errors[key] = float((a-b).norm()/b.norm())
            if not 0 <= errors[key] < 0.01:
                raise AssertionError((key, errors[key]))
        counts = mask.sum(0)
        records.append(dict(differing_rows=different, relative_l2=errors,
                            min_expert_rows=int(counts.min()), max_expert_rows=int(counts.max())))
        gpu.zero_grad(set_to_none=True)
        host.zero_grad(set_to_none=True)
    changed = (maps[0] != maps[1]).any(-1).sum().item()
    assert changed == len(x)
    return dict(device=torch.cuda.get_device_name(), rows=len(x), width=3072, experts=256, topk=8,
                changed_rows=changed, inputs=records)


if __name__ == "__main__":
    torch.cuda.set_device(0)
    dist.init_process_group("nccl", device_id=torch.device("cuda", 0))
    try:
        print(json.dumps(measure(int(sys.argv[1]) if len(sys.argv) > 1 else 384)), flush=True)
    finally:
        dist.destroy_process_group()
