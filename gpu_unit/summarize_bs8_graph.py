"""Inventory the repeated native decode graph, retaining multiplicity and streams per rank."""
import argparse
from collections import Counter, defaultdict
import gzip
import json
from pathlib import Path
from statistics import median


def complete_graph_steps(events):
    graphs = defaultdict(lambda: defaultdict(list))
    for event in events:
        if event.get("cat") != "kernel":
            continue
        args = event["args"]
        graph = args.get("graph id")
        if graph:
            graphs[graph][args["correlation"]].append(event)
    # Boundary steps can be partially recorded. Identify the forward graph by
    # its largest repeated launch, independently of kernel names and switches.
    candidates = []
    for graph, steps in graphs.items():
        patterns = Counter()
        for kernels in steps.values():
            pattern = tuple(sorted(Counter((e["name"], e["args"]["stream"]) for e in kernels).items()))
            patterns[pattern] += 1
        for pattern, repetitions in patterns.items():
            if repetitions >= 4:
                candidates.append((sum(count for _, count in pattern), graph, pattern))
    if not candidates:
        raise ValueError("Missing repeated complete graph replay")
    largest = max(size for size, _, _ in candidates)
    winners = [(graph, pattern) for size, graph, pattern in candidates if size == largest]
    if len(winners) != 1:
        raise ValueError("Ambiguous forward graph kernel inventory")
    graph, pattern = winners[0]
    included = []
    for step in graphs[graph].values():
        if Counter((e["name"], e["args"]["stream"]) for e in step) == dict(pattern):
            included.append(sorted(step, key=lambda e: e["ts"]))
    return sorted(included, key=lambda step: step[0]["ts"])


def inventory(events):
    included = complete_graph_steps(events)
    pattern = sorted(Counter((e["name"], e["args"]["stream"]) for e in included[0]).items())
    durations = defaultdict(list)
    for step in included:
        for e in step:
            durations[e["name"], e["args"]["stream"]].append(e["dur"])
    return dict(complete_steps=len(included), launches_per_step=len(included[0]),
                graph_span_us=median(max(e["ts"] + e["dur"] for e in step) - min(e["ts"] for e in step)
                                     for step in included),
                kernels=[dict(name=name, stream=stream, count=count, median_us=median(durations[name, stream]))
                         for (name, stream), count in pattern])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    ranks = []
    for rank in range(8):
        path, = args.directory.rglob(f"*-TP-{rank}-EP-*-DECODE.trace.json.gz")
        with gzip.open(path, "rt") as src:
            ranks.append(inventory(json.load(src)["traceEvents"]))
    args.output.write_text(json.dumps(dict(ranks=ranks)))
