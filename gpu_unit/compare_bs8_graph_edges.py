"""Check how far native launch timings transfer to another submitted configuration."""
import argparse
from collections import Counter, defaultdict
import gzip
import json
from pathlib import Path
from statistics import median, median_low
import sys

from summarize_bs8_graph import complete_graph_steps
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pkg"))
from programmatic_launch import LaunchEdge


def signature(event):
    args = event["args"]
    return event["name"], tuple(args["grid"]), tuple(args["block"]), args["shared memory"]


def pairs(step):
    previous = {}
    for event in step:
        stream = event["args"]["stream"]
        if stream in previous:
            prior = previous[stream]
            yield (signature(prior), signature(event)), prior["dur"], event["ts"] - prior["ts"]
        previous[stream] = event


def rank_steps(directory, rank):
    path, = directory.rglob(f"*-TP-{rank}-EP-*-DECODE.trace.json.gz")
    with gzip.open(path, "rt") as stream:
        return complete_graph_steps(json.load(stream)["traceEvents"])


def compare(reference, target):
    if reference.resolve() == target.resolve():
        raise ValueError("Use independent configuration traces")
    covered = total = steps = 0
    missing = Counter()
    evaluated = set()
    interval_error, observed = [], []
    for rank in range(8):
        samples = defaultdict(list)
        for step in rank_steps(reference, rank):
            for key, duration, interval in pairs(step):
                edge = LaunchEdge.observed(duration, interval)
                samples[key].append((edge.release_fraction, edge.gap_us))
        calibrated = {key: median_low(values) for key, values in samples.items()}
        for step in rank_steps(target, rank):
            steps += 1
            for key, duration, interval in pairs(step):
                total += 1
                if key not in calibrated:
                    missing[key] += 1
                    continue
                covered += 1
                evaluated.add(key)
                fraction, gap = calibrated[key]
                interval_error.append(abs(fraction * duration + gap - interval))
                observed.append(interval)
    return dict(target_rank_steps=steps, adjacent_launches=total, covered_adjacent_launches=covered,
                covered_fraction=covered/total, matched_pair_signatures=len(evaluated),
                unmatched_pair_signatures=len(missing),
                matched_median_absolute_interval_error_us=median(interval_error) if covered else None,
                matched_sum_absolute_error_over_sum_interval=sum(interval_error)/sum(observed) if sum(observed) else None)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("target", type=Path)
    args = parser.parse_args()
    print(json.dumps(compare(args.reference, args.target)))
