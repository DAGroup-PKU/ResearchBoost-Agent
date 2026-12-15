"""Check counts of producer and normalization launches against native greedy graph inventories."""
import argparse
from collections import Counter
import json
from pathlib import Path
import re


def verify(cpu, native):
    native_ranks = native["ranks"]
    if len(native_ranks) != 8 or len(cpu["steps"]) != 4:
        raise ValueError("Incomplete rank or workload coverage")
    counts = []
    for step in cpu["steps"]:
        for rank, (trace, device) in enumerate(zip(step["ranks"], native_ranks, strict=True)):
            entries = Counter(trace["device_entries"])
            predicted = dict(embedding=entries["embed_norm/embedding"],
                             projection=entries["direct_push_n64/attention"] + entries["direct_push/attention"],
                             poll=entries["poll/attention"] + entries["poll/moe"],
                             push_poll=entries["push_poll/moe"], custom_ar=entries["all_reduce_residual_norm/custom_ar"])
            patterns = dict(embedding=r"::hopper_embed_gemma_rmsnorm", projection=r"::nvls8_gemm_.*direct_push",
                            poll=r"::nvls8_ar_poll_only_gemma_rmsnorm", push_poll=r"::nvls8_ar_bf16_push_poll_gemma_rmsnorm",
                            custom_ar=r"::moe_finalize_all_reduce_kernel")
            actual = {kind:sum(k["count"] for k in device["kernels"] if re.search(pattern, k["name"]))
                      for kind, pattern in patterns.items()}
            if predicted != actual or sum(actual[k] for k in ("poll", "push_poll", "custom_ar")) != 120:
                raise ValueError(f"Boundary counts differ for step {step['step']}, rank {rank}: {predicted}, {actual}")
            counts.append(actual)
    return dict(compared_rank_steps=len(counts), per_rank_step=counts[0],
                constant_counts=all(row == counts[0] for row in counts))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cpu", type=Path)
    parser.add_argument("native", type=Path)
    args = parser.parse_args()
    print(json.dumps(verify(json.loads(args.cpu.read_text()), json.loads(args.native.read_text()))))
