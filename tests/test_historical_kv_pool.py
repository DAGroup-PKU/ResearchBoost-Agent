"""Pre-capture Qwen hybrid cache sizing from the archived SGLang code, no GPU."""
try:
    from pathlib import Path
    import sys
    from types import SimpleNamespace

    from sglang.srt.runtime_context import SpawnRanks, override_platform, publish, get_parallel
    from sglang.srt.server_args import ServerArgs

    root = Path(__file__).resolve().parents[1]
    sys.path[:0] = [str(root / "pkg"), str(root / "mem")]
    from memgraph import CachingAllocator
    from sglang_kv_worker import cache_configurator, resolve_pre_capture_pool
    from sglang_model_memory import build_qwen_moe, charge_resident_storage


    def resolve(model_dir, shape, local_slots):
        ranks, layers, experts, hidden, inter = shape
        args = ServerArgs(model_path=model_dir, device="cpu", tp_size=ranks, ep_size=ranks,
                          mem_fraction_static=0.85, page_size=64, mamba_ssm_dtype="bfloat16",
                          kv_cache_dtype="fp8_e4m3", ep_num_redundant_experts=local_slots * ranks - experts)
        publish(args, role="scheduler", ranks=SpawnRanks(world_rank=0, gpu_id=0))
        model_config, kvc = cache_configurator(args, layers)
        model = build_qwen_moe(model_config.hf_config, ranks)
        allocators = [CachingAllocator(capacity=140 << 30, overhead=1 << 30) for _ in range(ranks)]
        for allocator in allocators:
            charge_resident_storage(model, allocator)
        with get_parallel().override(world_group=SimpleNamespace(cpu_group=None)):
            pool = resolve_pre_capture_pool(kvc, allocators, [139 << 30] * ranks)
        assert pool.max_total_num_tokens % 64 == 0 and pool.max_running_requests > 0
        print(f"{layers} layers, {local_slots} local expert slots: {allocators[0].allocated / (1 << 30):.2f} GiB, "
              f"{pool.max_total_num_tokens} KV tokens, {pool.max_running_requests} requests")
        return pool.max_total_num_tokens


    if __name__ == "__main__":
        if len(sys.argv) != 4:
            sys.exit("Pass three local config-only directories: Qwen3.5 35B, 122B and 397B")
        shapes = [(4, 40, 256, 2048, 512), (4, 48, 256, 3072, 1024), (8, 60, 512, 4096, 1024)]
        for directory, shape in zip(sys.argv[1:], shapes, strict=True):
            ranks, layers, experts, hidden, inter = shape
            slots = experts // ranks
            with override_platform(is_cuda=True):
                base = resolve(directory, shape, slots)
                partial = resolve(directory, shape, slots + slots // 8)
                assert 0 < partial < base
                if layers == 40:
                    full = resolve(directory, shape, experts)
                    assert 0 < full < partial
                else:
                    if layers == 48:
                        assert 0 < resolve(directory, shape, slots * 2) < partial
                    try:
                        resolve(directory, shape, experts if layers == 48 else slots * 2)
                    except MemoryError as exc:
                        assert "out of memory" in str(exc)
                    else:
                        raise AssertionError("Expected model weights to exceed the emulated device capacity")
                print(f"{layers} layers: {base} vs {partial} KV tokens in model-storage fixture")
except ModuleNotFoundError as _exc:
    if (_exc.name or "").split(".")[0] in {"sglang", "megatron", "slime_plugins", "flashinfer", "transformers"}:
        import unittest as _unittest
        raise _unittest.SkipTest(f"optional container dependency unavailable: {_exc.name}") from _exc
    raise
