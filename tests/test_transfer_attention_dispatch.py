"""Verify the unmodified transfer model chooses its own gated or generic attention branch."""
import argparse
from collections import Counter
import json
import os
from pathlib import Path

import torch


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("model")
    parser.add_argument("switches", type=Path)
    parser.add_argument("page", type=int)
    parser.add_argument("--disable-custom", action="store_true")
    parser.add_argument("--disable-store-pdl", action="store_true")
    parser.add_argument("--disable-prefetch-v4", action="store_true")
    parser.add_argument("--disable-smallm", action="store_true")
    parser.add_argument("--disable-packed-input", action="store_true")
    parser.add_argument("--separate-conv", action="store_true")
    parser.add_argument("--reverse-slots", action="store_true")
    parser.add_argument("--gather-state", action="store_true")
    args = parser.parse_args()
    os.environ.update(json.loads(args.switches.read_text())["environment"])
    if args.gather_state:
        os.environ["SGLANG_OPT_SM90_GDN_STATE_POOL"] = "0"
    if args.separate_conv:
        os.environ["SGLANG_ENABLE_GDN_DECODE_FUSED_PROJ_CONV"] = "0"
    if args.disable_custom:
        os.environ["SGLANG_OPT_SM90_FP8_GQA4_DECODE"] = "0"
    if args.disable_packed_input:
        os.environ["SGLANG_OPT_QWEN35_FUSED_IN_PROJ"] = "0"
    if args.disable_smallm:
        os.environ.pop("SGLANG_OPT_SM90_BF16_SMALLM_GEMM", None)
    if args.disable_prefetch_v4:
        os.environ["SGLANG_OPT_SM90_GEMM_PREFETCH_PDL_V4"] = "0"
    if args.disable_store_pdl:
        os.environ["SGLANG_OPT_SM90_FP8_QKV_CUDA_PDL"] = "0"
    from sglang_decode import decode_events

    torch.set_num_threads(1)
    lengths = [8192-i for i in range(8)]
    def routes(layer, rows, width):
        return torch.randn(rows, width, device="cpu", generator=torch.Generator().manual_seed(layer))
    custom = args.page == 64 and not args.disable_custom
    slots = list(range(8, 0, -1)) if args.reverse_slots else list(range(1, 9))
    for rank in range(8):
        events = decode_events(args.model, 8, 8, routes, rank=rank, page_size=args.page, page_decode_steps=32,
                               sequence_lengths=lengths, mamba_slots=slots)
        assert all(payload[-1] == "run_v6_ldcs_epdl" for op, _, payload in events if op == "gated_gqa4")
        stores = [payload for op, _, payload in events if op == "fp8_qkv_store"]
        variant = "cuda_pdl" if os.environ.get("SGLANG_OPT_SM90_FP8_QKV_CUDA_PDL") == "1" else "triton_pdl"
        assert all(payload[0] == variant for payload in stores), stores[:1]
        for op, _, payload in events:
            if op == "projection":
                _, k, _, _, _, layout, _ = payload
                assert layout == ("torch.bfloat16", (k, 1), "torch.bfloat16", (k, 1), None), layout
        projections = Counter((name, payload[-1]) for op, name, payload in events if op == "projection")
        smallm = "run_auto_prefetch_v3" if args.disable_prefetch_v4 else "run_auto_prefetch_v4"
        if args.disable_smallm:
            smallm = "aten_linear"
        expected = {
            ("router", smallm): 60, ("attention_qkv", smallm): 15, ("attention_output", smallm): 15,
            ("gdn_qkvz", smallm): 45, ("gdn_output", smallm): 45,
            ("shared_gate_up", "aten_linear"): 60, ("shared_down", "aten_linear"): 60,
            ("gdn_ba", "aten_linear"): 45,
        }
        if not args.disable_packed_input:
            del expected[("gdn_qkvz", smallm)], expected[("gdn_ba", "aten_linear")]
            expected[("gdn_packed_input", smallm)] = 45
        assert projections == expected, projections
        counts = Counter(op for op, _, _ in events)
        assert counts["gdn_fused_conv"] == 45 * (not args.separate_conv), counts
        assert counts["gdn_conv"] == counts["gdn_unpack"] == 45 * args.separate_conv, counts
        for op, _, signature in events:
            if op == "gdn_fused_conv":
                assert signature[-8:] == tuple(slots)
                assert signature[3:5] == ((2560, 16) if args.disable_packed_input else (2576, 2576))
        state = [payload[-1] for op, _, payload in events if op == "gdn_geometry"]
        assert len(state) == 45 and len(set(state)) == 1
        assert state[0][0] == ("gather_scatter" if args.gather_state else "indexed"), state[0]
        assert state[0][-8:] == tuple(slots)
        assert counts["fp8_qkv_store"] == 15, counts
        assert counts["gated_gqa4"] == 15 * custom, counts
        assert counts["attention_geometry"] == 15 * (not custom), counts
    print(json.dumps(dict(page=args.page, custom_enabled=not args.disable_custom, ranks=8, store=stores[0], smallm=smallm, state=state[0], per_rank=counts)))
