"""Intersect archived scheduler CPU scopes with local device activity on each rank."""
import argparse
from collections import defaultdict
import gzip
import json
from pathlib import Path
import re
from statistics import median


def merged(intervals):
    result = []
    for start, end in sorted(intervals):
        if result and start <= result[-1][1]:
            result[-1] = result[-1][0], max(result[-1][1], end)
        else:
            result.append((start, end))
    return result


def summarize(path):
    with gzip.open(path, "rt") as f:
        events = json.load(f)["traceEvents"]
    device = []
    scopes = defaultdict(list)
    for event in events:
        if event.get("ph") != "X" or event.get("dur", 0) <= 0:
            continue
        interval = event["ts"], event["ts"] + event["dur"]
        if event.get("cat") in {"kernel", "gpu_memcpy", "gpu_memset"}:
            device.append(interval)
        elif event.get("cat") == "user_annotation" and event["name"] == "scheduler.recv_requests":
            scopes["recv_requests"].append(interval)
        elif (event.get("cat") == "python_function" and
              re.search(r"/dp_attn\.py\(\d+\): exchange_sync_rows$", event["name"])):
            scopes["exchange_sync_rows"].append(interval)
    busy = merged(device)
    if not busy or len(scopes["recv_requests"]) != 12:
        raise ValueError(f"Incomplete native decode trace in {path.name}")
    result = {}
    for name, items in scopes.items():
        durations = []
        overlap = []
        for a, b in sorted(items):
            durations.append(b-a)
            overlap.append(sum(max(0, min(b, y)-max(a, x)) for x, y in busy if y > a and x < b))
        result[name] = dict(calls=len(items), cpu_us=durations, concurrent_device_us=overlap)
    return result


def aggregate(ranks):
    summary = {}
    for stage in sorted(set.union(*(set(r) for r in ranks.values()))):
        rows = [r[stage] for r in ranks.values()]
        counts = {r["calls"] for r in rows}
        if len(counts) != 1 or min(counts) < 3:
            raise ValueError("Inconsistent scheduler traces across ranks")
        stats = dict(calls_per_rank=counts.pop(), ranks=len(rows))
        for window, selected in (("all", slice(None)), ("interior", slice(1, -1))):
            cpu = [x for r in rows for x in r["cpu_us"][selected]]
            concurrent = [x for r in rows for x in r["concurrent_device_us"][selected]]
            stats[window] = dict(median_cpu_us=median(cpu), total_cpu_us=sum(cpu),
                                 total_concurrent_device_us=sum(concurrent),
                                 concurrent_fraction=sum(concurrent)/sum(cpu))
        summary[stage] = stats
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    result = {}
    for name in ("trace_e1_tp16_cand_profile", "trace_e3_dp2_attn_ep16"):
        ranks = {}
        for path in (args.root / name).glob("*.trace.json.gz"):
            rank = int(re.search(r"-TP-(\d+)-", path.name)[1])
            if rank in ranks:
                raise ValueError("Duplicate rank")
            ranks[rank] = summarize(path)
        if set(ranks) != set(range(16)):
            raise ValueError("Incomplete rank set")
        result[name] = aggregate(ranks)
    print(json.dumps(result))
