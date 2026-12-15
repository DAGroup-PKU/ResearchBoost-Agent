"""Construct the archived Megatron MoE layer with CPU expert projection backends."""
import torch
import torch.nn.functional as F

from megatron_experts import build_routed_mlp
from megatron_shared import shared_expert


def cpu_moe(groups, grouped, width, intermediate, experts, topk, recompute, *, recompute_modules=None, layer_number=1):
    from megatron.core.transformer.moe.moe_layer import MoELayer, MoESubmodules
    from megatron.core.transformer.transformer_config import TransformerConfig

    cfg = TransformerConfig(num_layers=48, hidden_size=width, num_attention_heads=1,
                            params_dtype=torch.bfloat16, bf16=True, add_bias_linear=False,
                            gated_linear_unit=True, activation_func=F.silu, bias_activation_fusion=True,
                            num_moe_experts=experts, moe_router_dtype="fp32", moe_router_topk=topk,
                            moe_router_score_function="softmax", moe_aux_loss_coeff=0.0,
                            calculate_per_token_loss=True, moe_shared_expert_gate=True,
                            moe_shared_expert_intermediate_size=intermediate, moe_ffn_hidden_size=intermediate,
                            moe_token_dispatcher_type="flex", moe_flex_dispatcher_backend="deepep",
                            moe_permute_fusion=True, expert_model_parallel_size=groups.ep.size(),
                            moe_grouped_gemm=recompute_modules is not None and "moe_act" in recompute_modules,
                            recompute_granularity="selective" if recompute else None,
                            recompute_modules=(["moe"] if recompute_modules is None else recompute_modules) if recompute else None)

    def routed(count, config, **kwargs):
        return build_routed_mlp(width, intermediate, count, grouped, "cpu")

    def shared(*, config, pg_collection, gate, name):
        if not gate:
            raise ValueError("122B shared expert requires gating")
        return shared_expert(width, intermediate, "cpu", config.params_dtype, tp_group=pg_collection.tp)

    return MoELayer(cfg, MoESubmodules(routed, shared), layer_number=layer_number, pg_collection=groups)
