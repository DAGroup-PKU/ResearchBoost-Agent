"""Aggregate same-host GPU launch skew in archived multirank SGLang profiler traces."""
import argparse
from collections import Counter, defaultdict
import gzip
import json
from pathlib import Path
import re
from statistics import mean, median


def summarize(directory, steps):
    if steps < 2:
        raise ValueError("At least two measured steps are required")
    hosts = defaultdict(dict)
    algorithms = Counter()
    bases = set()
    for path in directory.glob("*.trace.json.gz"):
        rank = int(re.search(r"-TP-(\d+)-", path.name)[1])
        with gzip.open(path, "rt") as f:
            trace = json.load(f)
        bases.add(trace["baseTimeNanoseconds"])
        events = defaultdict(list)
        preceding = set()
        for e in sorted(trace["traceEvents"], key=lambda event: event.get("ts", 0)):
            if e.get("cat") != "kernel" or e.get("ph") != "X":
                continue
            name = e["name"].split("(")[0]
            if "_bitexact_det_sum_kernel" in name:
                preceding.add("expert")
            if "_vocab_parallel_embedding_kernel" in name:
                preceding.add("embedding")
            if "gdn_wide" in name:
                preceding.add("gdn")
            if "flash::FlashAttnFwd" in name:
                preceding.add("full_attention")
            match = re.search(r"ncclDevKernel_(AllReduce|AllGather|ReduceScatter)_", name)
            if match:
                op = match[1]
                label = "unclassified"
                if op == "AllReduce":
                    if len(preceding) == 1:
                        label, = preceding
                    preceding.clear()
                events[op].append((e["ts"], e["dur"], name, label))
                algorithms[name] += 1
        if rank in hosts[trace["host_name"]]:
            raise ValueError("Duplicate rank trace")
        hosts[trace["host_name"]][rank] = events
    if len(bases) != 1 or sorted(sorted(h) for h in hosts.values()) != [list(range(8)), list(range(8,16))]:
        raise ValueError("Expected two complete hosts with common trace timestamp origin")
    summaries = []
    for ranks in sorted(hosts.values(), key=min):
        sample = ranks[min(ranks)]
        for op in sample:
            lanes = [sorted(ranks[i][op]) for i in sorted(ranks)]
            n = len(lanes[0])
            if n % steps or any(len(lane) != n for lane in lanes):
                raise ValueError("Unaligned rank traces")
            skews, overlaps, durations, at_last_start = [], [], [], []
            phase_spreads = defaultdict(list)
            for event in zip(*lanes):
                if len({e[2] for e in event}) != 1:
                    raise ValueError("NCCL kernel sequence differs among same-host ranks")
                starts = [e[0] for e in event]
                ends = [e[0] + e[1] for e in event]
                skews.append(max(starts) - min(starts))
                overlaps.append(max(0., min(ends) - max(starts)))
                durations.append(mean(e[1] for e in event))
                if op == "AllReduce":
                    labels = {e[3] for e in event}
                    label = labels.pop() if len(labels) == 1 else "mixed"
                    phase_spreads[label].append((skews[-1], durations[-1]))
                at_last_start.append(event[starts.index(max(starts))][1])
            after_first = durations[n//steps:]
            summaries.append(dict(ranks=sorted(ranks), op=op, calls_per_step=n//steps,
                                  kernel_ms_per_step=sum(durations)/steps/1000,
                                  kernel_ms_per_step_after_first=sum(after_first)/(steps-1)/1000,
                                  mean_kernel_us=mean(durations), median_start_spread_us=median(skews),
                                  mean_start_spread_us=mean(skews), mean_common_interval_us=mean(overlaps),
                                  mean_duration_last_arriving_local_rank_us=mean(at_last_start),
                                  nonoverlapping_calls=sum(x == 0 for x in overlaps),
                                  by_preceding_kernel={k: dict(calls=len(v), mean_start_spread_us=mean(s for s, t in v),
                                                               median_start_spread_us=median(s for s, t in v),
                                                               mean_kernel_us=mean(t for s, t in v),
                                                               kernel_ms_per_step=sum(t for s, t in v)/1000/steps,
                                                               max_start_spread_us=max(s for s, t in v),
                                                               worst_spread_index=max(range(len(v)), key=lambda i: v[i][0]),
                                                               median_kernel_us=median(t for s, t in v))
                                                       for k, v in sorted(phase_spreads.items())}))
    return dict(profile_steps=steps, ranks=16, kernel_names=dict(algorithms), groups=summaries)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--steps", type=int, required=True)
    args = parser.parse_args()
    print(json.dumps(summarize(args.directory, args.steps)))
