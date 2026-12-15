"""Replay archived full attention on meta; check against the uninstrumented CUDA layer."""
try:
    import json
    from pathlib import Path
    import sys

    import torch
    import torch.distributed as dist
    from torch.distributed._tools.mem_tracker import MemTracker
    from torch.testing._internal.distributed.fake_pg import FakeStore
    from megatron.core import parallel_state
    from megatron.core.packed_seq_params import PackedSeqParams

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pkg"))
    from megatron_full_attention import profiled_attention
    from megatron_pipeline import SavedStorage


    def verify(config_dir, sample, flat_parameters=False):
        dist.init_process_group(backend="fake", store=FakeStore(), world_size=sample["world"], rank=sample["rank"])
        try:
            parallel_state.initialize_model_parallel(context_parallel_size=sample["world"], create_gloo_process_groups=False)
            with profiled_attention(config_dir, sample) as model:
                if flat_parameters:
                    params = list(model.parameters())
                    flat = torch.empty(sum(p.numel() for p in params), dtype=params[0].dtype, device="meta")
                    start = 0
                    with torch.no_grad():
                        for param in params:
                            param.set_(flat[start:start + param.numel()].view_as(param))
                            start += param.numel()
                ends = sample["ends"]
                offsets = torch.tensor(ends, dtype=torch.int32)
                packed = PackedSeqParams(qkv_format="thd", cu_seqlens_q=offsets, cu_seqlens_kv=offsets,
                                         cu_seqlens_q_padded=offsets, cu_seqlens_kv_padded=offsets,
                                         max_seqlen_q=ends[-1], max_seqlen_kv=ends[-1])
                x = torch.empty(sample["rows"], 1, model.config.hidden_size, device="meta",
                                dtype=torch.bfloat16, requires_grad=True)
                grad = torch.empty_like(x)
                rotary = torch.empty(ends[-1], 1, 1, model.config.kv_channels//4, device="meta")
                saved = SavedStorage(model)
                memory = MemTracker()
                memory.track_external(model, x, grad, rotary)
                initial = memory.get_tracker_snapshot()[x.device]["Total"]
                with memory, torch.autograd.graph.saved_tensors_hooks(saved.pack, saved.unpack):
                    y, _ = model(x, None, packed_seq_params=packed, rotary_pos_emb=rotary)
                    retained = saved.live_bytes
                    forward = memory.get_tracker_snapshot("peak")[x.device]["Total"] - initial
                    y.backward(grad)
                    peak = memory.get_tracker_snapshot("peak")[x.device]["Total"] - initial
                assert x.grad.shape == x.shape and all(p.grad is not None for p in model.parameters())
                assert saved.live_bytes == 0
                assert retained == sample["retained_bytes"], (retained, sample["retained_bytes"])
                # CUDA allocator rounding can differ from logical tensor storage sizes.
                for estimate, measured in zip((forward, peak), sample["peak_and_time"]):
                    assert abs(estimate - measured) <= 65536, (estimate, measured)
                print(json.dumps(dict(rank=sample["rank"], retained=retained, actual_retained=sample["retained_bytes"],
                                      estimated=[forward, peak], observed=sample["peak_and_time"][:2])), flush=True)
        finally:
            parallel_state.destroy_model_parallel()
            dist.destroy_process_group()


    if __name__ == "__main__":
        entries = json.loads(Path(sys.argv[2]).read_text())["entries"]
        assert sorted(s["rank"] for s in entries) == list(range(entries[0]["world"]))
        for sample in entries:
            verify(sys.argv[1], sample)
        verify(sys.argv[1], entries[0], flat_parameters=True)
except ModuleNotFoundError as _exc:
    if (_exc.name or "").split(".")[0] in {"sglang", "megatron", "slime_plugins", "flashinfer", "transformers"}:
        import unittest as _unittest
        raise _unittest.SkipTest(f"optional container dependency unavailable: {_exc.name}") from _exc
    raise
