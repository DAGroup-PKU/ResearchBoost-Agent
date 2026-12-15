"""Replay the actual 16 rank-local forward traces, including capture stream waits."""
try:
    from collections import Counter
    import json
    import math
    import os
    from pathlib import Path
    import sys

    import torch

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pkg"))
    from decode_timeline import native_network_lookup, replay_profile
    from sglang_decode import decode_events


    def run(directory, dp, page=None, sequence_lengths=None):
        if sequence_lengths is None:
            sequence_lengths = [8192 - i % 41 for i in range(128)]
        def logits(layer, rows, width):
            gen = torch.Generator().manual_seed(layer)
            return torch.randn(rows, width, device="cpu", generator=gen)

        profile_path = os.environ.get("TRANSFER_LAW_DECODE_COMM_PROFILE")
        network = None
        if profile_path:
            native = json.loads(Path(profile_path).read_text())
            if native["dp"] != dp:
                raise ValueError("Native communicator profile does not match DP configuration")
            network = native_network_lookup(native, launches=1)
        traces = []
        workloads = Counter()
        def count(op, members, nbytes, dtype):
            workloads[(op, members, nbytes, dtype)] += 1

        for rank in range(16):
            traces.append(decode_events(directory, 16, 128, logits, rank=rank, dp_size=dp, dp_lm_head=dp > 1,
                                        observe_collective=count, typed_collectives=network is not None, include_logits=True, capture_graph=True, top_k=20, top_p=0.95,
                                        page_size=page or 64, page_decode_steps=32 if page else None,
                                        sequence_lengths=sequence_lengths))
        for events in traces:
            assert all(args[2] == (os.environ["SGLANG_OPT_FUSE_SWIGLU_INTERLEAVED"] == "1")
                       for op, _, args in events if op == "expert_geometry")
        if dp == 1:
            expected = "sharded_local" if os.environ["SGLANG_OPT_SHARDED_SAMPLER"] == "1" else "dense_sampling"
            assert all(any(op == "sampling" and name == expected for op, name, _ in events) for events in traces)
        profile = replay_profile(traces, network=network)
        us = profile["covered_us"]
        assert math.isclose(sum(profile["critical_path_us"].values()), us)
        signatures = []
        for (op, members, size, dtype), count_all in sorted(workloads.items()):
            assert count_all % len(members) == 0
            signatures.append(dict(op=op, members=members, nbytes=size, dtype=dtype, calls=count_all//len(members)))
        print(json.dumps(dict(dp=dp, collective_signatures=signatures, **profile)))
        assert us > 0
        sampler = os.environ["SGLANG_OPT_SHARDED_SAMPLER"]
        interleaved = os.environ["SGLANG_OPT_FUSE_SWIGLU_INTERLEAVED"]
        print(f"DP{dp}, sharded sampler={sampler}, interleaved experts={interleaved}, "
              f"page={page or 64}, {len(traces)} rank-local traces, covered critical path {us:.1f} us")


    if __name__ == "__main__":
        torch.set_num_threads(1)
        dp = int(sys.argv[2])
        os.environ["SGLANG_OPT_SHARDED_SAMPLER"] = sys.argv[3] if len(sys.argv) > 3 else str(int(dp == 1))
        os.environ["SGLANG_OPT_FUSE_SWIGLU_INTERLEAVED"] = sys.argv[4] if len(sys.argv) > 4 else "1"
        run(sys.argv[1], dp, int(sys.argv[5]) if len(sys.argv) > 5 else None)
except ModuleNotFoundError as _exc:
    if (_exc.name or "").split(".")[0] in {"sglang", "megatron", "slime_plugins", "flashinfer", "transformers"}:
        import unittest as _unittest
        raise _unittest.SkipTest(f"optional container dependency unavailable: {_exc.name}") from _exc
    raise
