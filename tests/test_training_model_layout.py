"""Validate all 16 optimizer shard owners against an independently constructed HF text model."""
try:
    from pathlib import Path
    import sys

    import torch
    import torch.distributed as dist
    from torch.testing._internal.distributed.fake_pg import FakeStore
    from transformers import AutoConfig
    from transformers.models.qwen3_5_moe.modeling_qwen3_5_moe import Qwen3_5MoeForCausalLM
    from megatron.core import parallel_state

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pkg"))
    from megatron_optimizer_layout import local_shards
    from megatron_optimizer_worker import step_device_shards, step_local_shards
    from megatron_training_model import build_stage


    def elements(module):
        return sum(p.numel() for p in module.parameters())


    def verify(config_dir, stage, hybrid_path=None):
        dist.init_process_group(backend="fake", store=FakeStore(), world_size=16, rank=stage * 8)
        try:
            parallel_state.initialize_model_parallel(pipeline_model_parallel_size=2, context_parallel_size=8,
                                                      expert_model_parallel_size=8, create_gloo_process_groups=False)
            model = build_stage(config_dir)
            with torch.device("meta"):
                reference = Qwen3_5MoeForCausalLM(AutoConfig.from_pretrained(config_dir).text_config)
            expected_layers = reference.model.layers[24 * stage:24 * (stage + 1)]
            assert len(expected_layers) == len(model.decoder.layers) == 24
            for layer, expected in zip(model.decoder.layers, expected_layers):
                global_size = sum(p.numel() * (1 if getattr(p, "allreduce", True) else 8) for p in layer.parameters())
                assert global_size == elements(expected), (layer.layer_number, global_size, elements(expected))
            stage_total = elements(expected_layers)
            if stage == 0:
                stage_total += elements(reference.model.embed_tokens)
            else:
                stage_total += elements(reference.model.norm) + elements(reference.lm_head)
            params = list(model.parameters())
            for p in params:
                assert p.device.type == "meta" and p.dtype == torch.bfloat16
                p.grad = torch.empty_like(p)
            spans = {p: [] for p in params}
            counts = []
            for rank in range(8):
                shards = local_shards(params, rank, 8, 0, 1, grad_reduce_in_fp32=True)
                counts.append(sum(end - start for _, start, end in shards))
                for p, start, end in shards:
                    spans[p].append((start, end))
                if hybrid_path and rank in (0, 7):
                    copies, updates = step_local_shards(hybrid_path, shards, 1, gradient_dtype=torch.float32)
                    assert sum(n for device, n in updates if device == "cpu") == counts[-1]
                    for direction in (("cuda", "cpu"), ("cpu", "cuda")):
                        sizes = [(a, b) for src, dst, a, b in copies if (src, dst) == direction]
                        element_bytes = (4, 4) if direction[0] == "cuda" else (4, 2)
                        assert tuple(map(sum, zip(*sizes))) == tuple(counts[-1] * b for b in element_bytes)
                    launches, state = step_device_shards(shards, torch.bfloat16, torch.bfloat16, store_param_remainders=True)
                    assert sum(map(sum, launches)) == counts[-1]
                    assert state == {key: counts[-1] * b for key, b in
                                     (("master_param", 2), ("exp_avg", 2), ("exp_avg_sq", 2))}
            for p, intervals in spans.items():
                if getattr(p, "allreduce", True):
                    cursor = 0
                    for start, end in sorted(intervals):
                        assert start == cursor and end > start
                        cursor = end
                    assert cursor == p.numel()
                else:
                    assert intervals == [(0, p.numel())] * 8
            assert sum(counts) == stage_total, (sum(counts), stage_total)
            print(f"Stage {stage}, per-rank optimizer elements {counts}, validated total {stage_total}", flush=True)
        finally:
            parallel_state.destroy_model_parallel()
            dist.destroy_process_group()


    if __name__ == "__main__":
        verify(sys.argv[1], int(sys.argv[2]), *sys.argv[3:])
except ModuleNotFoundError as _exc:
    if (_exc.name or "").split(".")[0] in {"sglang", "megatron", "slime_plugins", "flashinfer", "transformers"}:
        import unittest as _unittest
        raise _unittest.SkipTest(f"optional container dependency unavailable: {_exc.name}") from _exc
    raise
