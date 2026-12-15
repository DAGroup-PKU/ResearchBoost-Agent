"""1-GPU H200 micro-calibration for BS128 DP=4 (batch_size=32, attn_tp=4) kernels.

Measures inside the pinned BS128 SGLang container image using the exact
CUDA-graph methodologies of decode_gemm.py, decode_gdn.py, decode_sampling.py,
and calibrate_bs128_gdn_fused_proj.py:
  1. BF16 projections (96 MiB rotating-weight CUDA graph):
     - (32, 2048, 4096)  attention_output / gdn_output
     - (32, 4096, 4608)  attention_qkv (8 q_heads*2 + 1 k_head + 1 v_head)
     - (32, 4096, 32)    gdn_ba
     - (32, 4096, 5120)  gdn_qkvz
     - (32, 4096, 5152)  gdn_packed_input (fused in_proj)
     - (32, 4096, 62080) lm_head_mm (dp_lm_head=True)
  2. GDN recurrence: FlashInferGDNKernel (rows=32, key_heads=4, value_heads=16)
  3. Dense sampling & logits layout/scatter copies for rows=32:
     - dense_sampling [32, 248320, 20, 0.95]
     - aten.clone.default [32, 4, 62080, 62080, 1986560, 1, bf16, bf16]
     - aten._to_copy.default [32, 248320, 248320, 1, bf16, fp32]
     - aten.copy_.default [32, 248320, 248320, 1, bf16, bf16]
"""
import argparse
import json
from pathlib import Path
from statistics import median
import sys

import torch

ROOT = Path(__file__).resolve().parents[1]
for sub in ("gpu_unit", "pkg"):
    p = str(ROOT / sub)
    if p not in sys.path:
        sys.path.insert(0, p)

from calibrate_bs128_gdn_fused_proj import measure_bf16_dispatch, measure_dp_scatter_copy
from decode_gdn import measure as measure_gdn
from decode_gemm import measure as measure_gemm
from decode_sampling import full as measure_dense_sampling, timed


@torch.inference_mode()
def measure_dp4_logits_layout(rows=32, shards=4, vocab=248320):
    shard_width = vocab // shards
    src = torch.randn(shards, rows, shard_width, device="cuda", dtype=torch.bfloat16)
    view = src.permute(1, 0, 2)
    full = view.reshape(rows, -1)

    def key(x, dtype):
        return [*x.shape, *x.stride(), str(x.dtype), str(dtype)]

    return [
        timed("aten.clone.default", key(view, view.dtype), lambda: view.contiguous()),
        timed("aten._to_copy.default", key(full, torch.float32), lambda: full.float()),
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model_dir", help="Directory containing model config.json")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()

    torch.cuda.set_device(0)
    torch.manual_seed(35)
    torch.set_num_threads(2)

    weight_window_bytes = 96 << 20
    gemm_shapes = [
        (32, 2048, 4096),
        (32, 4096, 4608),
        (32, 4096, 32),
        (32, 4096, 5120),
        (32, 4096, 62080),
    ]
    projections = [
        measure_gemm(m, k, n, launches=12, weight_window_bytes=weight_window_bytes)
        for m, k, n in gemm_shapes
    ]
    projections.append(
        measure_bf16_dispatch(32, 4096, 5152, launches=12, weight_window_bytes=weight_window_bytes)
    )

    from sglang.srt.layers.attention.linear.kernels.gdn_flashinfer import FlashInferGDNKernel
    gdn_entries = [measure_gdn(FlashInferGDNKernel(), 32, 4, 16)]

    torch.manual_seed(397)
    sampling_entries = measure_dense_sampling(args.model_dir, 20, 0.95, 32)
    logits_copies = measure_dp4_logits_layout(rows=32, shards=4, vocab=248320)
    logits_copies.append(measure_dp_scatter_copy(global_rows=128, local_rows=32, vocab=248320))

    props = torch.cuda.get_device_properties(0)
    report = dict(
        device=props.name,
        capability=[props.major, props.minor],
        sm_count=props.multi_processor_count,
        memory_bytes=props.total_memory,
        torch=str(torch.__version__),
        cuda=torch.version.cuda,
        weight_window_mib=96,
        projections=projections,
        gdn=gdn_entries,
        sampling=sampling_entries,
        logits_copies=logits_copies,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.output.with_suffix(".tmp")
    tmp.write_text(json.dumps(report, indent=2) + "\n")
    tmp.replace(args.output)
    print("DP4_KERNELS_CALIBRATION_DONE", args.output, flush=True)
    for r in projections:
        print(f"  proj ({r['m']}, {r['k']}, {r['n']}): {r['median_us']:.3f} us", flush=True)
    for r in gdn_entries:
        print(f"  gdn ({r['rows']}, {r['key_heads']}, {r['value_heads']}): {r['median_us']:.3f} us", flush=True)
    for r in sampling_entries + logits_copies:
        print(f"  {r['op']} {r['key']}: {r['median_us']:.3f} us", flush=True)


if __name__ == "__main__":
    main()
