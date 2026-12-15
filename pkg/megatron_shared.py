"""Instantiate the archived gated SharedExpertMLP with TP1 local linear operators."""
from types import SimpleNamespace

import torch
import torch.nn.functional as F


def shared_expert(width, intermediate, device, dtype, *, tp_group):
    from megatron.core.transformer.mlp import MLPSubmodules
    from megatron.core.transformer.moe.shared_experts import SharedExpertMLP
    from megatron.core.transformer.transformer_config import TransformerConfig

    if tp_group.size() != 1:
        raise ValueError("Local linear operations require TP1")
    cfg = TransformerConfig(num_layers=1, hidden_size=width, num_attention_heads=1,
                            use_cpu_initialization=True, params_dtype=dtype,
                            add_bias_linear=False, gated_linear_unit=True, activation_func=F.silu,
                            moe_shared_expert_intermediate_size=intermediate, bias_activation_fusion=True)

    class LocalLinear(torch.nn.Linear):
        def __init__(self, inputs, outputs, *, bias, init_method, **options):
            super().__init__(inputs, outputs, bias=bias, device=device, dtype=dtype)
            with torch.no_grad():
                init_method(self.weight)

        def forward(self, x):
            return super().forward(x), None

    with torch.device(device):
        return SharedExpertMLP(cfg, MLPSubmodules(LocalLinear, LocalLinear), gate=True,
                               pg_collection=SimpleNamespace(tp=tp_group))
