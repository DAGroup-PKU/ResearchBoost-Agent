"""Bind the archived KV configurator's free-memory query to per-rank CPU allocators."""
from unittest.mock import patch


def resolve_pre_capture_pool(kvc, allocators, pre_load_free_bytes):
    from sglang.srt.mem_cache import kv_cache_configurator

    if not allocators or len(allocators) != len(pre_load_free_bytes):
        raise ValueError("Provide one pre-load measurement per rank allocator")
    if min(pre_load_free_bytes) <= 0:
        raise ValueError("Pre-load free memory must be positive")

    def available(device, gpu_id, distributed=False, cpu_group=None):
        group = allocators if distributed else [allocators[gpu_id]]
        for allocator in group:
            allocator.empty_cache()
        free = min(a.capacity - a.overhead - a.reserved for a in group)
        return free / (1 << 30)

    # Each worker process owns its SGLang runtime context and device observations.
    with patch.object(kv_cache_configurator, "get_available_gpu_memory", available):
        return kvc._resolve_memory_pool_config(min(pre_load_free_bytes) / (1 << 30))


def cache_configurator(args, layers):
    import torch
    from sglang.srt.configs.model_config import ModelConfig
    from sglang.srt.mem_cache.kv_cache_configurator import KVCacheConfigurator
    from sglang.srt.model_executor.model_runner_components.layer_setup import ModelLayerInfo
    from sglang.srt.model_executor.model_runner_components.spec_aux_hidden_state import SpecAuxHiddenStateConfig
    from sglang.srt.speculative.spec_info import SpeculativeAlgorithm
    model_config = ModelConfig.from_server_args(args)
    return model_config, KVCacheConfigurator(
        device="cuda", gpu_id=0, attn_dp_size=1, pp_size=1, pp_group=None,
        model=None, model_config=model_config, server_args=args,
        kv_cache_dtype=torch.float8_e4m3fn, model_dtype=torch.bfloat16,
        page_size=args.page_size, sliding_window_size=None, spec_algorithm=SpeculativeAlgorithm.NONE,
        is_draft_worker=False, post_capture_kv_active=False, spec_aux_config=SpecAuxHiddenStateConfig(),
        is_hybrid_swa=False, is_hybrid_swa_compress=False, use_mla_backend=False,
        layer_info=ModelLayerInfo(start_layer=0, end_layer=layers, num_effective_layers=layers),
        forward_stream=None, req_to_token_pool=None, token_to_kv_pool_allocator=None,
        memory_pool_config=None, kv_cache_dtype_str="fp8_e4m3")
