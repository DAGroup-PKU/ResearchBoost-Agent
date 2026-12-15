"""Pool synchronized repeats of identical native collective primitives across control runs."""
import argparse
import json
from math import isfinite
from pathlib import Path
from statistics import median


def combine(profiles):
    if not profiles:
        raise ValueError("Missing native collective samples")
    first = profiles[0]
    metadata = {k: v for k, v in first.items() if k != "ranks"}
    world = len(first["ranks"])
    combined = {}
    for profile in profiles:
        if {k: v for k,v in profile.items() if k != "ranks"} != metadata or len(profile["ranks"]) != world:
            raise ValueError("Different native collective environment")
        trials = {}
        for rank, rows in enumerate(profile["ranks"]):
            for row in rows:
                members = tuple(row["members"])
                key = (row["op"], members, row["nbytes"], row["dtype"], row["launches"])
                group = trials.setdefault(key, {})
                samples = row["samples_us"]
                if (rank != row["rank"] or rank not in members or rank in group or not samples or
                        any(not isfinite(t) or t <= 0 for t in samples) or median(samples) != row["median_us"]):
                    raise ValueError("Invalid native collective observation")
                group[rank] = samples
        for key, by_rank in trials.items():
            if set(by_rank) != set(key[1]) or len({len(samples) for samples in by_rank.values()}) != 1:
                raise ValueError("Incomplete synchronized collective trials")
            joined = combined.setdefault(key, {r: [] for r in by_rank})
            for rank, samples in by_rank.items():
                joined[rank].extend(samples)
    ranks = [[] for _ in range(world)]
    for (op, members, size, dtype, launches), by_rank in sorted(combined.items()):
        for rank, samples in by_rank.items():
            ranks[rank].append(dict(op=op, members=list(members), nbytes=size, dtype=dtype, launches=launches,
                                    rank=rank, median_us=median(samples), samples_us=samples))
    return dict(**metadata, ranks=ranks)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    parser.add_argument("inputs", nargs="+", type=Path)
    args = parser.parse_args()
    args.output.write_text(json.dumps(combine([json.loads(p.read_text()) for p in args.inputs]), allow_nan=False))
