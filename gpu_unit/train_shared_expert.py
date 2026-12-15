"""Compare the archived gated shared expert with native TE projections and local TP1 linears."""
import json
from statistics import median
from pathlib import Path
import sys
from types import SimpleNamespace

import torch
import torch.distributed as dist
import torch.nn.functional as F
from megatron.core import parallel_state
from megatron.core.extensions.transformer_engine import TEColumnParallelLinear, TERowParallelLinear
from megatron.core.transformer.mlp import MLPSubmodules
from megatron.core.transformer.moe.shared_experts import SharedExpertMLP
from megatron.core.transformer.transformer_config import TransformerConfig

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pkg"))
from megatron_shared import shared_expert
from megatron_pipeline import SavedStorage


def measure():
    torch.manual_seed(122)
    width, middle = 3072, 1024
    dtype = torch.bfloat16
    tp = parallel_state.get_tensor_model_parallel_group()
    cfg = TransformerConfig(num_layers=48, hidden_size=width, num_attention_heads=32, params_dtype=dtype,
                            add_bias_linear=False, gated_linear_unit=True, activation_func=F.silu, bf16=True,
                            moe_shared_expert_intermediate_size=middle, bias_activation_fusion=True,
                            gradient_accumulation_fusion=False)
    gpu = SharedExpertMLP(cfg, MLPSubmodules(TEColumnParallelLinear, TERowParallelLinear), gate=True,
                          pg_collection=SimpleNamespace(tp=tp)).cuda()
    cpu = shared_expert(width, middle, "cpu", torch.float32, tp_group=tp)
    for name, weight in cpu.named_parameters():
        weight.data.copy_(gpu.get_parameter(name).detach().cpu().float())
    host = torch.randn(128, 1, width).to(dtype).float().requires_grad_()
    x = host.detach().to("cuda", dtype).requires_grad_()
    grad = torch.randn_like(host).to(dtype)
    out = gpu(x)
    out.backward(grad.cuda())
    ref = cpu(host)
    ref.backward(grad.float())
    pairs = [("output", out, ref), ("input_grad", x.grad, host.grad)]
    pairs.extend((name, gpu.get_parameter(name).grad, p.grad) for name, p in cpu.named_parameters())
    errors = {}
    for name, actual, expected in pairs:
        a, b = actual.detach().cpu().float(), expected.detach()
        errors[name] = float((a-b).norm()/b.norm())
        if not 0 <= errors[name] < 0.02:
            raise AssertionError((name, errors[name]))
    saved = {}
    times = []
    for device, model in (("cuda", gpu), ("meta", shared_expert(width, middle, "meta", dtype, tp_group=tp))):
        x = torch.empty(16384, 1, width, device=device, dtype=dtype, requires_grad=True)
        if device == "cuda":
            torch.nn.init.normal_(x)
        tracker = SavedStorage(model)
        with torch.autograd.graph.saved_tensors_hooks(tracker.pack, tracker.unpack):
            out = model(x)
            saved[device] = tracker.live_bytes
            out.backward(torch.ones_like(out))
        assert not tracker.live_bytes
        if device == "cuda":
            grad = torch.randn_like(x)
            for _ in range(6):
                model.zero_grad(set_to_none=True)
                x.grad = None
                start, mid, end = [torch.cuda.Event(enable_timing=True) for _ in range(3)]
                start.record()
                out = model(x)
                mid.record()
                out.backward(grad)
                end.record()
                end.synchronize()
                times.append([start.elapsed_time(mid), mid.elapsed_time(end)])
    print(json.dumps(dict(device=torch.cuda.get_device_name(), relative_l2=errors, retained_bytes=saved,
                          rows=16384, hidden=width, intermediate=middle, dtype=str(dtype),
                          samples_ms=times, median_ms=list(map(median, zip(*times))))), flush=True)
    assert saved["cuda"] == saved["meta"]


if __name__ == "__main__":
    torch.cuda.set_device(0)
    dist.init_process_group("nccl", device_id=torch.device("cuda", 0))
    parallel_state.initialize_model_parallel()
    try:
        measure()
    finally:
        parallel_state.destroy_model_parallel()
        dist.destroy_process_group()
