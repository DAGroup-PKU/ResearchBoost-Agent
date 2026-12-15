"""Check the historical full model crosses the fused launch boundary at every 397B layer."""
try:
    import os
    from pathlib import Path
    import sys
    import torch

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pkg"))
    from sglang_decode import decode_events
    from sglang_ep8 import ArchivedEP8

    if __name__ == "__main__":
        root = Path(sys.argv[2])
        os.environ["SGLANG_OPT_SM90_BF16_FULL_MOE"] = "1"
        residents = [list(range(64*r,64*r+64)) + [64*((r-1-j%7)%8)+j for j in range(21)] for r in range(8)]
        archive = ArchivedEP8(root/"qwen2_moe.py",[residents]*60)
        def logits(layer, rows, experts):
            return torch.randn(rows, experts, device="cpu", generator=torch.Generator(device="cpu").manual_seed(layer))
        for rows in (8,9):
            events = decode_events(sys.argv[1],8,rows,logits,rank=0,archived_ep8=archive)
            kind = "ep8_fused" if rows == 8 else "moe"
            assert [i for op,i,_ in events if op == kind] == list(range(60))
        print("Archived EP8 fused at 8 rows and fell back at 9 across all 60 layers.")
except ModuleNotFoundError as _exc:
    if (_exc.name or "").split(".")[0] in {"sglang", "megatron", "slime_plugins", "flashinfer", "transformers"}:
        import unittest as _unittest
        raise _unittest.SkipTest(f"optional container dependency unavailable: {_exc.name}") from _exc
    raise
