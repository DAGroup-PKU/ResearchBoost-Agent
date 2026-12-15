"""Construct the archived 122B attention module for measured or meta-tensor execution."""
from contextlib import ExitStack, contextmanager
import json
from pathlib import Path
from unittest.mock import patch

import torch
from megatron.core.models.gpt.gpt_layer_specs import get_gpt_layer_with_transformer_engine_spec
from megatron.core.transformer.spec_utils import build_module
from megatron.core.transformer.transformer_config import TransformerConfig

from kernel_storage import replay


def build_attention(config_dir, world, communication, *, meta=False, layer_number=4,
                    recompute_granularity=None, recompute_modules=None):
    hf = json.loads((Path(config_dir) / "config.json").read_text())["text_config"]
    attn_modules = ["core_attn"] if (recompute_granularity == "selective" and recompute_modules and "core_attn" in recompute_modules) else None
    config = TransformerConfig(num_layers=hf["num_hidden_layers"], hidden_size=hf["hidden_size"],
                               num_attention_heads=hf["num_attention_heads"], num_query_groups=hf["num_key_value_heads"],
                               kv_channels=hf["head_dim"], ffn_hidden_size=hf["moe_intermediate_size"],
                               qk_layernorm=True, attention_output_gate=True, layernorm_zero_centered_gamma=True,
                               normalization="RMSNorm", layernorm_epsilon=hf["rms_norm_eps"], add_bias_linear=False,
                               hidden_dropout=0., attention_dropout=0., params_dtype=torch.bfloat16, bf16=True,
                               recompute_granularity="selective" if attn_modules else None,
                               recompute_modules=attn_modules,
                               context_parallel_size=world, init_model_with_meta_device=meta, perform_initialization=not meta)
    spec = get_gpt_layer_with_transformer_engine_spec(qk_layernorm=True).submodules.self_attention
    return build_module(spec, config=config, layer_number=layer_number, cp_comm_type=communication).bfloat16()


@contextmanager
def profiled_attention(config_dir, sample, layer_number=4, *, recompute_granularity=None, recompute_modules=None):
    from megatron.core.extensions.transformer_engine import TEDotProductAttention
    from transformer_engine.pytorch import DotProductAttention

    expected = {"linear_qkv", "q_layernorm", "k_layernorm", "core_attention", "linear_proj", "output_gate"}
    if set(sample["primitives"]) != expected:
        raise ValueError("Incomplete full-attention calibration")

    def shape_only(module, *args, **kwargs):
        torch.nn.Module.__init__(module)

    with torch.device("meta"), patch.object(torch.cuda, "current_device", return_value="meta"), \
            patch.object(torch.cuda, "is_available", return_value=True), \
            patch.object(DotProductAttention, "__init__", shape_only), patch.object(TEDotProductAttention, "cp_stream", object()):
        layer = build_attention(
            config_dir, sample["world"], sample["comm"], meta=True, layer_number=layer_number,
            recompute_granularity=recompute_granularity, recompute_modules=recompute_modules,
        )
    def invoke(name, module):
        def call(*args, **kwargs):
            count = 3 if name == "core_attention" else 1
            if name == "core_attention":
                packed = kwargs.get("packed_seq_params")
                if packed is None and len(args) > 5:
                    packed = args[5]
                if packed is None or packed.qkv_format != "thd" or any(
                    getattr(packed, field) is None or getattr(packed, field).tolist() != sample["ends"]
                    for field in ("cu_seqlens_q", "cu_seqlens_kv", "cu_seqlens_q_padded", "cu_seqlens_kv_padded")
                ):
                    raise ValueError("Packed attention layout outside calibration")
            inputs = (*args[:count], *module.parameters())
            out = replay(sample["primitives"][name], inputs, buffer_views=range(count, len(inputs)))
            return (out, None) if name in ("linear_qkv", "linear_proj") else out
        return call

    with ExitStack() as stack:
        for name in sample["primitives"]:
            if name == "output_gate":
                gate = sample["primitives"][name]
                stack.enter_context(patch.object(layer, "_apply_output_gate", lambda x, g: replay(gate, (x, g))))
                continue
            module = getattr(layer, name)
            stack.enter_context(patch.object(module, "forward", invoke(name, module)))
        yield layer
