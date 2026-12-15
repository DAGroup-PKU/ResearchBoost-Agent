"""Check archived shared expert's SwiGLU and sigmoid gate, including all gradients."""
import sys
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pkg"))
from megatron_shared import shared_expert


def check():
    torch.manual_seed(122)
    m = shared_expert(32, 16, "cpu", torch.float64, tp_group=SimpleNamespace(size=lambda: 1))
    inputs = [torch.randn(24, 1, 32, dtype=torch.float64, requires_grad=True),
              m.linear_fc1.weight, m.linear_fc2.weight, m.gate_weight]
    x, up, down, gate = [v.detach().clone().requires_grad_() for v in inputs]
    a, b = F.linear(x, up).chunk(2, dim=-1)
    reference = F.linear(F.silu(a) * b, down) * F.linear(x, gate).sigmoid()
    actual = m(inputs[0])
    grad = torch.randn_like(actual)
    for got, expected in zip([actual, *torch.autograd.grad(actual, inputs, grad)],
                             [reference, *torch.autograd.grad(reference, (x, up, down, gate), grad)]):
        torch.testing.assert_close(got, expected, atol=1e-10, rtol=1e-10)


if __name__ == "__main__":
    check()
    print("Shared expert matched reference output, input gradient and all three parameter gradients.")
