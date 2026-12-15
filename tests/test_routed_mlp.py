"""Exercise the archived 122B routed experts at full rank-local geometry on CPU."""
from pathlib import Path
import sys

import torch

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root / "pkg"))
from megatron_experts import build_routed_mlp, checkpoint_device
from megatron_grouped_mm import load_grouped_linear, measured_grouped_gemms
from megatron_pipeline import SavedStorage


def run(path, recompute):
    costs = measured_grouped_gemms()
    events = []
    backend = load_grouped_linear(path, lambda *work: events.append(work))
    model = build_routed_mlp(3072, 1024, 32, backend, "meta", recompute)
    counts = [4096] * 32
    x = torch.empty(sum(counts), 3072, dtype=torch.bfloat16, device="meta", requires_grad=True)
    probs = torch.empty(sum(counts), dtype=torch.float32, device="meta", requires_grad=True)
    saved = SavedStorage(model)
    with torch.autograd.graph.saved_tensors_hooks(saved.pack, saved.unpack):
        output, _ = model(x, torch.tensor(counts), probs)
    retained = saved.live_bytes
    assert output.shape == x.shape
    output.sum().backward()
    assert [e[0] for e in events] == ["forward", "forward", "dgrad", "wgrad", "dgrad", "wgrad"]
    assert all(t.grad is not None for t in [x, probs, *model.parameters()])
    assert saved.live_bytes == 0
    print(f"122B routed MLP, checkpoint={recompute}, retained {retained} bytes, grouped GEMMs {sum(costs[e] for e in events):.1f} us")
    return retained


if __name__ == "__main__":
    with checkpoint_device():
        baseline, checkpoint = (run(sys.argv[1], value) for value in (False, True))
    assert baseline - checkpoint == 131072 * 1024 * 2
