"""Collect raw archived SGLang decode events without loading any timing models."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pkg"))


def collect(args, *, graph_observer=None):
    os.environ.update(json.loads(args.switches.read_text())["environment"])
    from sglang.srt.models import qwen2_moe
    from sglang_decode import decode_events
    from sglang_ep8 import ArchivedEP8

    package = Path(qwen2_moe.__file__).resolve().parents[2]
    records = json.loads(args.residency.read_text())
    header = package / "kernels/jit/csrc/moe/hopper_bf16_moe_ep8_h4096.cuh"
    archive = ArchivedEP8.from_loader(package, records) if header.exists() else None
    source = 'backends' in records[0]
    service = None
    if source:
        if archive is not None:
            raise ValueError('Source replay requires the original forward')
        from bs8_device import Replay
        service = Replay(records)
        orders = service.order
    if source and 'ep8' in records[0]['backends'] and not args.device:
        raise RuntimeError('No target service configured')
    grouped = getattr(args, 'grouped_capture', False)
    if grouped and (archive is not None or not args.prepared_nvls or not args.sampled_logprobs):
        raise ValueError('Expected original grouped model with graph preparation and sampled logprobs')
    for step in range(4):
        row = torch.load(args.capture / f"router-step{step}-rank0.pt", weights_only=True, map_location="cpu")
        scores = row["scores"]
        lengths = row["sequence_lengths"].tolist()
        digest = sha256(scores.contiguous().view(torch.uint8).numpy())
        digest.update(json.dumps(lengths).encode())
        # Scores are pinned in logical checkpoint order. Model a physical
        # router row move *before* native top-k (including stable tie breaks).
        physical_scores = scores.gather(2, orders[:, None, :].expand_as(scores)) if source else scores
        def logits(layer, rows, experts):
            if physical_scores[layer].shape != (rows, experts):
                raise ValueError("Input logits differ from native gate dimensions")
            return physical_scores[layer]
        traces, routed_slots, route_weights = [], [], []
        for rank in range(8):
            placements, weights = [], []
            def observe_weights(layer, values):
                if layer != len(weights):
                    raise ValueError('Unexpected mixture coefficient order')
                weights.append(values)
            def observe(layer, rows):
                if layer != len(placements):
                    raise ValueError("Unexpected expert dispatch order")
                placements.append(rows)
            if archive is not None:
                archive.observe_dispatch = observe
            trace = decode_events(str(args.model), 8, 8, logits, rank=rank, archived_moe=archive,
                                  sequence_lengths=lengths, page_decode_steps=32, include_logits=True, temperature=1. if args.sampled_logprobs else 0.,
                                  top_k=20 if args.sampled_logprobs else 1, top_p=.95 if args.sampled_logprobs else 1.,
                                  prepared_nvls=args.prepared_nvls, sampled_logprobs=args.sampled_logprobs, sampler_multicast=args.sampler_multicast,
                                  mamba_pool_size=args.mamba_cache_slots+1, typed_collectives=True, observe_dispatch=observe,
                                  grouped_loader=service, observe_route_weights=observe_weights if source else None,
                                  sampler_request_capacity=args.sampler_request_capacity,
                                  sampler_graph_observer=(None if graph_observer is None else
                                                          lambda calls, eligible: graph_observer(step, rank, calls, eligible)))
            traces.append(trace)
            routed_slots.append(placements)
            route_weights.append(weights)
        result = dict(step=step, workload_sha256=digest.hexdigest(), traces=traces, routed_slots=routed_slots)
        if source:
            result['route_weights'] = route_weights
        yield result


def add_trace_options(parser):
    parser.add_argument("--prepared-nvls", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--sampled-logprobs", action="store_true")
    parser.add_argument("--sampler-request-capacity", type=int)
    parser.add_argument("--sampler-multicast", action="store_true")
    parser.add_argument("--mamba-cache-slots", type=int, required=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("model", "switches", "residency", "capture", "output"):
        parser.add_argument(name, type=Path)
    add_trace_options(parser)
    parser.add_argument('--device', type=Path)
    args = parser.parse_args()
    if args.device:
        os.environ['BS8_DEVICE_DIR'] = str(args.device)
    torch.set_num_threads(1)
    with args.output.open("x") as stream:
        for row in collect(args):
            print(json.dumps(row, allow_nan=False), file=stream)
