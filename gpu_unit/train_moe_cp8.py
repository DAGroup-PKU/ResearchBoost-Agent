"""Measure the archived EP8 training MoE, including DeepEP and optional recompute."""
from contextlib import ExitStack
import json
from unittest.mock import patch
import os
from pathlib import Path
import sys
from statistics import median

import torch
import torch.distributed as dist
import torch.nn.functional as F
from megatron.core import parallel_state
from megatron.core.models.gpt.gpt_layer_specs import get_gpt_layer_with_transformer_engine_spec
from megatron.core.process_groups_config import ProcessGroupCollection
from megatron.core.tensor_parallel.random import model_parallel_cuda_manual_seed
from megatron.core.transformer.spec_utils import ModuleSpec, build_module
from megatron.core.transformer.transformer_config import TransformerConfig

from routing_workload import route_digest
from megatron_router import router_token_indices, synthetic_router_inputs


def profile_deepep(model, x, grad):
    from megatron.core.transformer.moe import fused_a2a

    def timed(fn, name):
        def invoke(ctx, *args, **kwargs):
            a, b = (torch.cuda.Event(enable_timing=True) for _ in range(2))
            a.record()
            result = fn(ctx, *args, **kwargs)
            b.record()
            if index == 0 and name == "dispatch_forward":
                fingerprints.append(route_digest(args[1]))
            pending.append((name, args[0].shape[0], result[0].shape[0], a, b))
            return result
        return staticmethod(invoke)

    rows = []
    fingerprints = []
    model.moe_layer_recompute = False
    with ExitStack() as scope:
        for label, cls in (("dispatch", fused_a2a.FusedDispatch), ("combine", fused_a2a.FusedCombine)):
            for phase in ("forward", "backward"):
                scope.enter_context(patch.object(cls, phase, timed(getattr(cls, phase), label + "_" + phase)))
        for index in range(4):
            model.zero_grad(set_to_none=True)
            x.grad = None
            pending = []
            dist.barrier()
            out, _ = model(x)
            out.backward(grad)
            torch.cuda.synchronize()
            if index:
                rows.append({name: dict(input_rows=inputs, output_rows=outputs, us=1000*a.elapsed_time(b))
                             for name, inputs, outputs, a, b in pending})
            del out
    expected = {"dispatch_forward", "dispatch_backward", "combine_forward", "combine_backward"}
    if any(set(row) != expected for row in rows):
        raise ValueError("Incomplete native DeepEP primitive capture")
    fingerprint, = fingerprints
    return {key: dict(route_sha256=fingerprint, input_rows=rows[0][key]["input_rows"], output_rows=rows[0][key]["output_rows"],
                      median_us=median(row[key]["us"] for row in rows)) for key in sorted(expected)}


def profile_activation(rows):
    from megatron.core.fusions.fused_bias_swiglu import weighted_bias_swiglu_impl

    x = torch.randn(rows, 2048, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    prob = torch.rand(rows, 1, device="cuda", dtype=torch.float32, requires_grad=True)
    incoming = torch.ones(rows, 1024, device="cuda", dtype=x.dtype)
    samples = []
    for _ in range(5):
        a, b, c = (torch.cuda.Event(enable_timing=True) for _ in range(3))
        a.record()
        y = weighted_bias_swiglu_impl(x, None, prob, False)
        b.record()
        dx, dp = torch.autograd.grad(y, (x, prob), incoming)
        c.record()
        c.synchronize()
        samples.append((a.elapsed_time(b), b.elapsed_time(c)))
        del y, dx, dp
    return dict(rows=rows, width=2048, median_ms=list(map(median, zip(*samples[1:]))))


def profile_router(router, x):
    with torch.no_grad():
        probs, _ = router(x)
        incoming = torch.randn_like(probs)
    samples = []
    for _ in range(6):
        dist.barrier()
        torch.cuda.synchronize()
        a, b, c = (torch.cuda.Event(enable_timing=True) for _ in range(3))
        a.record()
        probs, _ = router(x)
        b.record()
        dx, dw = torch.autograd.grad(probs, (x, router.weight), incoming)
        c.record()
        c.synchronize()
        samples.append((a.elapsed_time(b), b.elapsed_time(c)))
        assert torch.isfinite(dx).all() and torch.isfinite(dw).all()
    return dict(rows=x.shape[0], hidden=x.shape[-1], experts=router.weight.shape[0],
                median_ms=list(map(median, zip(*samples[1:]))))


def measure(rank):
    from routing_workload import deepep_num_sms
    num_sms = deepep_num_sms()
    cfg = TransformerConfig(num_layers=48, hidden_size=3072, num_attention_heads=32, num_query_groups=2,
                            params_dtype=torch.bfloat16, bf16=True, add_bias_linear=False,
                            gated_linear_unit=True, activation_func=F.silu, bias_activation_fusion=True,
                            num_moe_experts=256, moe_router_dtype="fp32", moe_router_topk=8,
                            moe_grouped_gemm=True, moe_aux_loss_coeff=0., moe_ffn_hidden_size=1024,
                            moe_shared_expert_gate=True, moe_shared_expert_intermediate_size=1024,
                            moe_token_dispatcher_type="flex", moe_flex_dispatcher_backend="deepep",
                            moe_permute_fusion=True, moe_flex_dispatcher_num_sms=num_sms, expert_model_parallel_size=8, context_parallel_size=8,
                            recompute_granularity="selective", recompute_modules=["moe_act"],
                            gradient_accumulation_fusion=False)
    spec = get_gpt_layer_with_transformer_engine_spec(num_experts=256, moe_grouped_gemm=True).submodules.mlp
    groups = ProcessGroupCollection.use_mpu_process_groups()
    if isinstance(spec, ModuleSpec):
        model = build_module(spec, config=cfg, layer_number=24, pg_collection=groups)
    else:
        model = spec(config=cfg, pg_collection=groups, is_mtp_layer=False, name=None)
        model.set_layer_number(24)
    model = model.cuda().bfloat16()
    weight, prototypes = synthetic_router_inputs(24, rank, 3072, 256, torch.bfloat16)
    with torch.no_grad():
        model.router.weight.copy_(weight)
    rows = 16384
    x = prototypes[router_token_indices(24, rank, 0, rows)].cuda().requires_grad_()
    grad = torch.randn_like(x)
    result = []
    with torch.no_grad():
        probs, _ = model.router(x)
        counts = torch.bincount(probs.topk(8, dim=-1).indices.flatten(), minlength=256)
        dist.all_reduce(counts)
        expected = counts.chunk(8)[rank].cpu()
    observed = []
    def verify_counts(module, args):
        observed.append(args[1].detach().cpu())
    hook = model.experts.register_forward_pre_hook(verify_counts)
    reference = None
    for checkpointed in (False, True):
        model.moe_layer_recompute = checkpointed
        out, bias = model(x)
        assert bias is None
        out.backward(grad)
        assert torch.isfinite(out).all() and torch.isfinite(x.grad).all()
        if reference is None:
            reference = out.detach().clone(), x.grad.detach().clone()
        else:
            for actual, ref in zip((out, x.grad), reference):
                error = (actual.float()-ref.float()).norm()/ref.float().norm().clamp_min(1e-12)
                assert error < .01, error
        del out
        samples = []
        hook.remove()
        for _ in range(4):
            model.zero_grad(set_to_none=True)
            x.grad = None
            dist.barrier()
            torch.cuda.synchronize()
            initial = torch.cuda.memory_allocated()
            torch.cuda.reset_peak_memory_stats()
            a,b,c = (torch.cuda.Event(enable_timing=True) for _ in range(3))
            a.record()
            out, _ = model(x)
            b.record()
            fw = torch.cuda.max_memory_allocated()-initial
            out.backward(grad)
            c.record()
            c.synchronize()
            samples.append([a.elapsed_time(b), b.elapsed_time(c), fw, torch.cuda.max_memory_allocated()-initial])
            del out
        result.append(dict(checkpointed=checkpointed, measured=list(map(median, zip(*samples[1:])))))
        model.zero_grad(set_to_none=True)
        x.grad = None
        hook = model.experts.register_forward_pre_hook(verify_counts)
    hook.remove()
    assert len(observed) == 3 and all(torch.equal(c, expected) for c in observed)
    return dict(rank=rank, num_sms=num_sms, local_expert_counts=expected.tolist(), phases=result,
                router=profile_router(model.router, x), deepep=profile_deepep(model, x, grad))


if __name__ == "__main__":
    rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(rank)
    dist.init_process_group("nccl", device_id=torch.device("cuda", rank))
    try:
        parallel_state.initialize_model_parallel(expert_model_parallel_size=8, context_parallel_size=8)
        model_parallel_cuda_manual_seed(122)
        record = measure(rank)
        if len(sys.argv) > 1:
            layouts = list(Path(sys.argv[1]).glob("rank-*.json"))
            if not layouts:
                raise ValueError("Missing routed expert workloads")
            totals = sorted({131072} | {sum(counts) for path in layouts for counts in json.loads(path.read_text())})
            record["activations"] = [profile_activation(n) for n in totals[rank::8]]
        gathered = [None]*8 if rank == 0 else None
        dist.gather_object(record, gathered, dst=0)
        if rank == 0:
            print(json.dumps(dict(device=torch.cuda.get_device_name(), entries=gathered)), flush=True)
    finally:
        parallel_state.destroy_model_parallel()
        dist.destroy_process_group()
