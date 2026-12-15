"""Check the original decoder's gather, local expert selection and layer boundary calls."""
try:
    from collections import Counter
    from pathlib import Path
    import sys

    import torch

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pkg"))
    from sglang_decode import decode_events


    def verify(directory, ranks, batch, dp):
        def logits(layer, rows, experts):
            rng = torch.Generator(device="cpu").manual_seed(layer)
            return torch.randn(rows, experts, generator=rng, device="cpu")

        assigned = Counter()
        for rank in range(ranks):
            events = decode_events(directory, ranks, batch, logits, dp_size=dp, rank=rank)
            ops = Counter(op for op, _, _ in events)
            layers = ops["moe"]
            assert layers in (40, 48, 60)
            assert ops["gdn"] == layers * 3 // 4 and ops["attention"] == layers // 4
            collectives = Counter((op, len(group)) for op, group, _ in events
                                  if op in {"all_reduce", "all_gather", "reduce_scatter"})
            if dp == 1:
                assert collectives == {("all_reduce", ranks): 2 * layers + 1}
            else:
                assert collectives == {(op, width): layers for op in ("all_gather", "reduce_scatter")
                                       for width in (ranks, ranks // dp)}
            expert_events = [(i, loads) for op, i, loads in events if op == "moe"]
            assert [i for i, _ in expert_events] == list(range(layers))
            for i, loads in expert_events:
                # Independent reference computed from the same logits for this layer.
                experts, topk = (512, 10) if layers == 60 else (256, 8)
                picked = logits(i, batch, experts).topk(topk, dim=1).indices.flatten()
                reference = torch.bincount(picked, minlength=experts).chunk(ranks)[rank]
                assert loads == reference.tolist()
                assigned[i] += sum(loads)
        assert set(assigned.values()) == {batch * topk}
        print(f"{ranks} ranks, DP{dp}, {layers} layers: {dict(collectives)}, {batch * topk} assignments/layer")


    if __name__ == "__main__":
        torch.set_num_threads(1)
        verify(sys.argv[1], *(int(x) for x in sys.argv[2:]))
except ModuleNotFoundError as _exc:
    if (_exc.name or "").split(".")[0] in {"sglang", "megatron", "slime_plugins", "flashinfer", "transformers"}:
        import unittest as _unittest
        raise _unittest.SkipTest(f"optional container dependency unavailable: {_exc.name}") from _exc
    raise
