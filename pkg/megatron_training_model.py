"""Construct the Transfer Law text model using archived Megatron layer specs on meta tensors."""
from types import SimpleNamespace
from unittest.mock import patch

import torch
from megatron.core import parallel_state
from megatron.core.models.gpt.gpt_model import GPTModel
from megatron.core.transformer.transformer_config import TransformerConfig
from slime_plugins.models import qwen3_5 as archive

from megatron_attention import cpu_te_attention
from megatron_gdn import cpu_gdn
from sft_submission import cp_communication, dispatch_settings, recomputation, virtual_pipeline_size


def build_stage(config_dir, *, recompute_modules=None, num_sms=None, vp_stage=None):
    hf = archive._get_text_config(archive._load_hf_config(str(config_dir)))
    args = SimpleNamespace(num_experts=hf.num_experts, hf_checkpoint=str(config_dir))
    granularity, modules = recomputation(recompute_modules)
    settings = dispatch_settings()
    vpp_size = virtual_pipeline_size(settings, num_layers=hf.num_hidden_layers, pp_size=2)
    cfg = TransformerConfig(
        num_layers=hf.num_hidden_layers, hidden_size=hf.hidden_size,
        num_layers_in_first_pipeline_stage=settings.decoder_first_pipeline_num_layers,
        num_layers_in_last_pipeline_stage=settings.decoder_last_pipeline_num_layers,
        num_attention_heads=hf.num_attention_heads, num_query_groups=hf.num_key_value_heads,
        kv_channels=hf.head_dim, attention_output_gate=hf.attn_output_gate, qk_layernorm=True,
        normalization="RMSNorm", layernorm_epsilon=hf.rms_norm_eps, layernorm_zero_centered_gamma=True,
        add_bias_linear=False, activation_func=torch.nn.functional.silu, gated_linear_unit=True,
        ffn_hidden_size=hf.moe_intermediate_size, moe_ffn_hidden_size=hf.moe_intermediate_size,
        num_moe_experts=hf.num_experts, moe_router_topk=hf.num_experts_per_tok, moe_router_dtype="fp32",
        moe_grouped_gemm=True, moe_flex_dispatcher_num_sms=num_sms, moe_token_dispatcher_type="flex", moe_enable_deepep=True,
        moe_shared_expert_intermediate_size=hf.shared_expert_intermediate_size, moe_shared_expert_gate=True,
        params_dtype=torch.bfloat16, bf16=True, init_model_with_meta_device=True,
        # Megatron's core_transformer_config_from_args enables pseudo-deallocation during training.
        deallocate_pipeline_outputs=True,
        perform_initialization=False, pipeline_model_parallel_size=2, pipeline_dtype=torch.bfloat16,
        virtual_pipeline_model_parallel_size=vpp_size,
        overlap_p2p_comm=bool(vpp_size and getattr(settings, "overlap_p2p_comm", True)),
        microbatch_group_size_per_vp_stage=2 if vpp_size else 1,
        attention_dropout=0.0, hidden_dropout=0.0, cp_comm_type=cp_communication(hf.num_hidden_layers),
        recompute_granularity=granularity, recompute_modules=modules,
        recompute_method=settings.recompute_method, recompute_num_layers=settings.recompute_num_layers,
        context_parallel_size=8, expert_model_parallel_size=8,
    )
    if vpp_size is not None:
        pre_process = parallel_state.is_pipeline_first_stage(ignore_virtual=False, vp_stage=vp_stage)
        post_process = parallel_state.is_pipeline_last_stage(ignore_virtual=False, vp_stage=vp_stage)
    else:
        pre_process = parallel_state.is_pipeline_first_stage()
        post_process = parallel_state.is_pipeline_last_stage()
    # TE checks device availability even when allocating parameters on meta.
    # The optional accelerated GDN input norm only aliases the existing norm weight.
    with (
        cpu_te_attention(),
        torch.device("meta"),
        cpu_gdn(archive),
        patch.object(archive.accelerator, "current_device", return_value="meta"),
        patch.object(torch.cuda, "is_available", return_value=True),
        patch.object(archive, "_TERMSNorm", None),
        patch.object(torch.cuda, "current_device", return_value="meta"),
    ):
        spec = archive.get_qwen3_5_spec(args, cfg, vp_stage)
        gpt_kwargs = dict(
            vocab_size=hf.vocab_size, max_sequence_length=131072,
            pre_process=pre_process, post_process=post_process,
            position_embedding_type="rope", rotary_percent=.25, rotary_base=10000000,
        )
        if vp_stage is not None:
            gpt_kwargs["vp_stage"] = vp_stage
        model = GPTModel(cfg, spec, **gpt_kwargs)
    return model.bfloat16()


def build_stage_chunks(config_dir, *, recompute_modules=None, num_sms=None):
    vpp_size = virtual_pipeline_size()
    if vpp_size is None:
        return [build_stage(config_dir, recompute_modules=recompute_modules, num_sms=num_sms)]
    return [
        build_stage(config_dir, recompute_modules=recompute_modules, num_sms=num_sms, vp_stage=vp)
        for vp in range(vpp_size)
    ]
