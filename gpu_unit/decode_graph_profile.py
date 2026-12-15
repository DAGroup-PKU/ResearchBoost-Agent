"""Measure native SGLang inter-launch overlap and test it on disjoint decode steps."""
import argparse
from collections import defaultdict
import gzip
import json
from pathlib import Path
from statistics import median, median_low
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pkg"))
from programmatic_launch import LaunchEdge, SideLaunch, stream_span


def graph_steps(path):
    with gzip.open(path, "rt") as source:
        events = json.load(source)["traceEvents"]
    kernels = sorted((e for e in events if e.get("cat") == "kernel"), key=lambda e: e["ts"])
    ids = {e["args"]["graph id"] for e in kernels if "hopper_embed_gemma_rmsnorm" in e["name"]}
    if len(ids) != 1 or 0 in ids:
        raise ValueError("Expected exactly one native forward graph ID")
    graph_id = ids.pop()
    launches = defaultdict(list)
    for event in kernels:
        if event["args"].get("graph id") == graph_id:
            launches[event["args"]["correlation"]].append(event)
    steps = list(launches.values())
    if len(steps) < 4:
        raise ValueError("Expected repeated forward graphs")
    result = []
    for step in steps:
        stream = step[0]["args"]["stream"]
        main = [e for e in step if e["args"]["stream"] == stream]
        side = [e for e in step if e["args"]["stream"] != stream]
        if ("hopper_embed_gemma_rmsnorm" not in main[0]["name"] or
                "hopper_sharded_sample" not in main[-1]["name"] or len(side) != 1 or
                "track_mamba_state_if_needed" not in side[0]["name"]):
            raise ValueError("Incomplete graph or unsupported stream topology")
        if result and [k["name"] for k in main] != [k["name"] for k in result[0][0]]:
            raise ValueError("Graph launch sequence changed")
        result.append((main, side[0]))
    return result


def audit(directory, world_size=4):
    releases = defaultdict(list)
    durations = defaultdict(list)
    held = []
    files = sorted(directory.glob("*-DECODE.trace.json.gz"))
    if len(files) != world_size or {int(p.name.split("-TP-")[1].split("-")[0]) for p in files} != set(range(world_size)):
        raise ValueError("Expected a single profile covering all TP ranks")
    for path in files:
        steps = graph_steps(path)
        cut = len(steps) // 2
        for step, side in steps[:cut]:
            durations[side["name"]].append(side["dur"])
            for event in step:
                durations[event["name"]].append(event["dur"])
            for a,b in zip(step, step[1:]):
                key = a["name"], b["name"]
                edge = LaunchEdge.observed(a["dur"], b["ts"] - a["ts"])
                releases[key].append((edge.release_fraction, edge.gap_us))
        held.extend(steps[cut:])
    edges = {key: LaunchEdge(*median_low(values)) for key,values in releases.items()}
    typical_us = {name: median(times) for name, times in durations.items()}
    errors, estimated_errors, serial_errors, spans = [], [], [], []
    for step, side in held:
        truth = max(e["ts"] + e["dur"] for e in [*step, side]) - step[0]["ts"]
        # The historical model waits on the last tracked GDN layer, then joins
        # the tracking stream on model return, before launching the LM head.
        after = max(i for i,e in enumerate(step) if "hopper_gdn_fused" in e["name"])
        before = next(i for i,e in enumerate(step) if "lm_head" in e["name"])
        kernels = [(e["name"], e["dur"]) for e in step]
        overlap = stream_span(kernels, edges, SideLaunch(after, before, side["dur"]))
        errors.append(abs(overlap / truth - 1))
        predicted = stream_span([(name, typical_us[name]) for name, _ in kernels], edges,
                                SideLaunch(after, before, typical_us[side["name"]]))
        estimated_errors.append(abs(predicted / truth - 1))
        serial_errors.append(abs((sum(d for _,d in kernels) + side["dur"]) / truth - 1))
        spans.append(truth)
    return dict(held_rank_steps=len(held), kernel_pairs=len(edges), median_span_us=median(spans),
                measured_duration_overlap_error=median(errors), median_serial_error=median(serial_errors),
                calibrated_duration_overlap_error=median(estimated_errors))


def compare_event_window(directory, timer_dir, world_size=4):
    """Compare the first decode steps on all ranks, reducing each step by the slowest rank."""
    profiled = []
    timed = []
    following = []
    for rank in range(world_size):
        path, = directory.glob(f"*-TP-{rank}-EP-*-DECODE.trace.json.gz")
        steps = graph_steps(path)
        spans = [(max(e["ts"] + e["dur"] for e in [*kernels, side]) - kernels[0]["ts"]) / 1000
                 for kernels, side in steps]
        times = json.loads((timer_dir / f"rank{rank}.json").read_text())
        if len(times) < len(spans) or any(t <= 0 for t in times):
            raise ValueError("Insufficient CUDA-event samples")
        profiled.append(spans)
        timed.append(times[:len(spans)])
        following.append(times[len(spans):2*len(spans)])
    if len({len(v) for v in profiled}) != 1:
        raise ValueError("Different number of graph launches across ranks")
    profile_ms = median(map(max, zip(*profiled)))
    event_ms = median(map(max, zip(*timed)))
    result = dict(steps=len(profiled[0]), profile_ms=profile_ms, event_ms=event_ms,
                  relative_difference=profile_ms / event_ms - 1)
    if all(len(window) == len(profiled[0]) for window in following):
        result["following_event_ms"] = median(map(max, zip(*following)))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("profile_dir", type=Path)
    parser.add_argument("--timer-dir", type=Path)
    parser.add_argument("--world-size", type=int, choices=(4, 8), default=4)
    args = parser.parse_args()
    result = audit(args.profile_dir, args.world_size)
    if args.timer_dir:
        result["matched_window"] = compare_event_window(args.profile_dir, args.timer_dir, args.world_size)
    print(json.dumps(result))
