"""Collect capture-time sampler launches separately from the CPU replay's eager timing."""
import argparse
import json
from pathlib import Path

import torch

from trace_bs8_forward import add_trace_options, collect


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("model", "switches", "residency", "capture", "output"):
        parser.add_argument(name, type=Path)
    add_trace_options(parser)
    args = parser.parse_args()
    if not args.sampled_logprobs or args.sampler_request_capacity is None:
        parser.error("Supply the request pool capacity and enable sampled log probabilities")
    observations = []
    def observe(step, rank, calls, eligible):
        observations.append(dict(step=step, rank=rank, launches=calls, request_allows_captured_sampler=eligible))
    torch.set_num_threads(1)
    for _ in collect(args, graph_observer=observe):
        pass
    if [(o["step"], o["rank"]) for o in observations] != [(s, r) for s in range(4) for r in range(8)]:
        raise ValueError("Incomplete sampler capture observations")
    with args.output.open("x") as stream:
        json.dump(observations, stream)
