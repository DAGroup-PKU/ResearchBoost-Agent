"""Run the historical BF16 routed MLP after dispatch with real or virtual expert tensors."""
from contextlib import contextmanager, nullcontext
from types import SimpleNamespace
from unittest.mock import patch

import torch
import torch.nn.functional as F
from torch.utils._python_dispatch import TorchDispatchMode


class _KeepRoutingCountsOnCPU(TorchDispatchMode):
    """Emulate the device copy of concrete offsets while expert weights are virtual."""
    def __init__(self, counts):
        super().__init__()
        self.counts = counts

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        if (func == torch.ops.aten._to_copy.default and args[0] is self.counts
                and kwargs.get("device") == torch.device("meta")):
            kwargs = dict(kwargs, device=torch.device("cpu"))
        return func(*args, **kwargs)


class GroupedLinear(torch.nn.Module):
    def __init__(self, inputs, outputs, experts, backend, device):
        super().__init__()
        self.num_gemms = experts
        self.fuse_wgrad_accumulation = False
        self.wgrad_store = None
        self.backend = backend
        weights = torch.empty((experts, outputs, inputs), dtype=torch.bfloat16, device=device)
        torch.nn.init.normal_(weights, std=inputs**-0.5)
        for i, weight in enumerate(weights.unbind()):
            param = torch.nn.Parameter(weight)
            param.allreduce = False
            param._tgmm_group_id = id(self)
            self.register_parameter(f"weight{i}", param)

    def forward(self, x, splits):
        keep_counts = (x.is_meta and isinstance(splits, torch.Tensor)
                       and splits.device.type == "cpu")
        with _KeepRoutingCountsOnCPU(splits) if keep_counts else nullcontext():
            return self.backend.run_torch_grouped_mm_linear(self, x, splits), None


def build_routed_mlp(width, intermediate, experts, backend, device, recompute_activation=False):
    from megatron.core.transformer.moe.experts import TEGroupedMLP

    model = TEGroupedMLP.__new__(TEGroupedMLP)
    torch.nn.Module.__init__(model)
    model.config = SimpleNamespace(moe_router_padding_for_quantization=False, moe_token_dispatcher_type="flex",
                                   moe_flex_dispatcher_backend="deepep", fp8=None, fp4=None,
                                   moe_apply_probs_on_input=False, delay_offload_until_cuda_graph=False,
                                   gated_linear_unit=True, moe_mlp_glu_interleave_size=None,
                                   use_te_activation_func=False, bias_activation_fusion=True, activation_func_fp8_input_store=False,
                                   activation_func_clamp_value=None, activation_func=F.silu, glu_linear_offset=0)
    model.linear_fc1 = GroupedLinear(width, 2 * intermediate, experts, backend, device)
    model.linear_fc2 = GroupedLinear(intermediate, width, experts, backend, device)
    model._with_fused_impl = model.offload_expert_fc1 = model.offload_moe_act = False
    model.activation_func = F.silu
    model.activation_recompute = recompute_activation
    return model


@contextmanager
def checkpoint_device():
    """Supply the CPU RNG and storage restore used by the archived checkpoint hooks."""
    from megatron.core.tensor_parallel import random as rng

    def restore(output, recomputed):
        if output.shape != recomputed.shape or output.stride() != recomputed.stride():
            raise ValueError("Checkpoint changed output layout")
        source, target = recomputed.untyped_storage(), output.untyped_storage()
        target.resize_(source.nbytes())
        if output.device.type != "meta":
            target.copy_(source)
    def autocast(*, enabled, fp8_recipe):
        if enabled:
            raise ValueError("The CPU checkpoint adapter supports BF16")
        return nullcontext()
    with patch.object(rng, "fp8_autocast", autocast), patch.object(rng, "_get_all_rng_states", lambda: (torch.get_rng_state(), None, None)), \
            patch.object(rng, "_set_all_rng_states", lambda state, *_: torch.set_rng_state(state)), \
            patch.object(rng, "_get_share_storage", lambda: restore):
        yield
