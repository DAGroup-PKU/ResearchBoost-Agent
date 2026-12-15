"""Check post-dispatch counts against logical routing for permuted/replicated slots."""
try:
    from pathlib import Path
    import sys

    import torch

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pkg"))
    from sglang_decode import decode_events


    def verify(directory, copies):
        layers, experts, ranks, rows, topk = 40, 256, 4, 8, 8
        mapping = torch.stack([torch.randperm(experts, generator=torch.Generator().manual_seed(i))
                               for i in range(layers)]).repeat(1, copies)
        observed = torch.zeros((layers, experts), dtype=torch.long)

        def logits(layer, rows, width):
            return torch.randn(rows, width, device="cpu", generator=torch.Generator().manual_seed(layer))

        for rank in range(ranks):
            events = decode_events(directory, ranks, rows, logits, rank=rank, physical_to_logical=mapping)
            for op, layer, counts in events:
                if op == "moe":
                    labels = mapping[layer].chunk(ranks)[rank]
                    observed[layer].scatter_add_(0, labels, torch.tensor(counts))
        for i in range(layers):
            ids = logits(i, rows, experts).topk(topk, dim=1).indices.flatten()
            assert torch.equal(observed[i], torch.bincount(ids, minlength=experts))
        print(f"{copies} physical slots per logical expert: all 40 layers preserve selected expert counts")


    if __name__ == "__main__":
        torch.set_num_threads(1)
        verify(sys.argv[1], int(sys.argv[2]))
except ModuleNotFoundError as _exc:
    if (_exc.name or "").split(".")[0] in {"sglang", "megatron", "slime_plugins", "flashinfer", "transformers"}:
        import unittest as _unittest
        raise _unittest.SkipTest(f"optional container dependency unavailable: {_exc.name}") from _exc
    raise
