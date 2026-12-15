"""Check the final collective in the two archived 397B serving configurations."""
try:
    from collections import Counter
    import os
    from pathlib import Path
    import sys

    import torch

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pkg"))
    from sglang_decode import decode_events
    from decode_costs import calibrated_components


    if __name__ == "__main__":
        torch.set_num_threads(1)
        dp = int(sys.argv[2])
        os.environ["SGLANG_OPT_SHARDED_SAMPLER"] = str(int(dp == 1))
        def logits(layer, rows, width):
            return torch.randn(rows, width, device="cpu", generator=torch.Generator().manual_seed(layer))
        events = decode_events(sys.argv[1], 16, 128, logits, dp_size=dp, dp_lm_head=dp > 1, include_logits=True,
                               temperature=1.0, top_k=20, top_p=0.95, capture_graph=True,
                               sequence_lengths=[8192 - (i % (128 // dp)) % 41 for i in range(128)])
        active = 0
        on_alt = Counter()
        for op, name, args in events:
            if op == "stream_switch":
                assert active == name
                active = args
            elif active == 1:
                on_alt[name if op == "projection" else op] += 1
        assert active == 0 and on_alt["expert_geometry"] == 60, on_alt
        costs = calibrated_components(events)
        assert not costs["uncalibrated_calls"], costs
        assert len(costs["serial_component_us"]) == (13 if dp == 1 else 14), costs
        lengths = tuple([8192] * (128 // dp))
        unmeasured = calibrated_components([("attention_geometry", 0, (len(lengths), 2 * dp, 1, 256, lengths))])
        assert unmeasured == {"serial_component_us": {}, "uncalibrated_calls": {"paged_fa3": 1}}
        print(costs)
        projections = Counter(name for op, name, shape in events if op == "projection")
        assert projections == {"shared_gate_up": 60, "shared_down": 60, "gdn_qkvz": 45,
                               "gdn_ba": 45, "gdn_output": 45, "attention_qkv": 15, "attention_output": 15}
        mm = [shape for op, dtype, shape in events if op == "lm_head_mm" and dtype == "torch.bfloat16"]
        assert mm == [(128 // dp, 4096, 248320 // (16 // dp))], mm
        collectives = Counter(op for op, _, _ in events if op in {"all_reduce", "reduce_scatter", "all_gather"})
        expected = {"all_reduce": 121, "all_gather": 1} if dp == 1 else {"reduce_scatter": 120, "all_gather": 121}
        assert collectives == expected, collectives
        assert [name for op, name, _ in events if op == "sampling"] == (
            ["sharded_local", "sharded_merge"] if dp == 1 else ["dense_sampling"])
        op, group, nbytes = [e for e in events if e[0] == "all_gather"][-1]
        assert op == "all_gather" and len(group) == 16 // dp
        assert nbytes == (128 * 66 * 16 * 4 if dp == 1 else 64 * 248320 * 2)
        print(f"DP{dp}: final {op}, {len(group)} ranks, {nbytes} bytes")
except ModuleNotFoundError as _exc:
    if (_exc.name or "").split(".")[0] in {"sglang", "megatron", "slime_plugins", "flashinfer", "transformers"}:
        import unittest as _unittest
        raise _unittest.SkipTest(f"optional container dependency unavailable: {_exc.name}") from _exc
    raise
