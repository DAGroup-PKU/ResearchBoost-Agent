"""Check whole-layer saved storage independently measured on each GPU rank."""
try:
    from contextlib import nullcontext
    import json
    from statistics import median
    import os
    from pathlib import Path
    import sys
    import tempfile
    from types import SimpleNamespace

    import torch
    import torch.distributed as dist
    import torch.multiprocessing as mp
    from slime_plugins.models import qwen3_5 as archive

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pkg"))
    from megatron_gdn import profiled_cp_gdn
    from megatron_pipeline import SavedStorage


    def worker(rank, store, entries, config):
        dist.init_process_group("gloo", init_method="file://" + store, rank=rank, world_size=len(entries))
        try:
            sample = entries[rank]
            cfg = SimpleNamespace(**config)
            cfg.dtype = torch.bfloat16
            events = []
            with profiled_cp_gdn(archive, sample, events):
                with torch.device("meta"):
                    model = archive.Qwen3_5GatedDeltaNet(cfg, 0).to(dtype=torch.bfloat16)
                x = torch.empty(sample["rows"], 1, cfg.hidden_size, device="meta", dtype=cfg.dtype, requires_grad=True)
                ends = sample["ends"]
                packed = SimpleNamespace(cu_seqlens_q_cpu=ends, cu_seqlens_q=torch.tensor(ends, dtype=torch.int32))
                saved = SavedStorage(model)
                grad = torch.empty_like(x)
                measure_peak = "forward_and_step_peak_delta_bytes" in sample
                if measure_peak:
                    from torch.distributed._tools.mem_tracker import MemTracker
                    tracker = MemTracker()
                    tracker.track_external(model, x, grad)
                    device = x.device
                    initial = tracker.get_tracker_snapshot()[device]["Total"]
                with tracker if measure_peak else nullcontext():
                    with torch.autograd.graph.saved_tensors_hooks(saved.pack, saved.unpack):
                        y = model.forward_cp_seqcp(x, packed, dist.group.WORLD)
                        assert saved.live_bytes == sample["retained_bytes"], (rank, saved.live_bytes, sample["retained_bytes"])
                        if measure_peak:
                            forward = tracker.get_tracker_snapshot("peak")[device]["Total"] - initial
                        y.backward(grad)
                    if measure_peak:
                        step = tracker.get_tracker_snapshot("peak")[device]["Total"] - initial
                        actual = list(map(median, zip(*sample["forward_and_step_peak_delta_bytes"])))
                        print(json.dumps(dict(rank=rank, estimated_bytes=[forward, step], measured_bytes=actual)),
                              flush=True)
                assert saved.live_bytes == 0
                assert x.grad.shape == x.shape and events
                assert all(p.grad is not None and p.grad.shape == p.shape for p in model.parameters())
        finally:
            dist.destroy_process_group()


    if __name__ == "__main__":
        os.environ.update(SLIME_GDN_SEP_IN_PROJ="1", SLIME_FAST_CONV1D_CP="1")
        entries = json.loads(Path(sys.argv[2]).read_text())["entries"]
        config = json.loads((Path(sys.argv[1]) / "config.json").read_text())["text_config"]
        with tempfile.TemporaryDirectory() as tmp:
            mp.start_processes(worker, args=(tmp + "/store", entries, config), nprocs=len(entries), start_method="fork")
        print("Matched whole-layer retained storage on each rank, discharged it during backward, and propagated all gradients.")
except ModuleNotFoundError as _exc:
    if (_exc.name or "").split(".")[0] in {"sglang", "megatron", "slime_plugins", "flashinfer", "transformers"}:
        import unittest as _unittest
        raise _unittest.SkipTest(f"optional container dependency unavailable: {_exc.name}") from _exc
    raise
