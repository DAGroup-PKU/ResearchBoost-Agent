"""Replay a crossed DP, polling and overlap comparison at one fixed device duration."""
import argparse
import json
from pathlib import Path
from statistics import median
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pkg"))
from sglang_scheduler_replay import replay_scheduler


def compare(directory, device_us, arrival_directory=None, profile_kind="host"):
    rows = []
    for dp in (1, 2):
        for interval in (1, 16):
            profile = json.loads((directory / f"{profile_kind}-dp{dp}-int{interval}.json").read_text())
            if (profile["dp"], profile["interval"]) != (dp, interval):
                raise ValueError("Scheduler control and profile disagree")
            arrivals = (json.loads((arrival_directory / f"arrivals-dp{dp}-int{interval}.json").read_text())
                        if arrival_directory is not None else None)
            receipt_us = None
            if arrivals is not None:
                # Use the longest rank-local call on each step that handles arrivals.
                # Apply identical step selection to the loaded and empty controls.
                steps = sorted(set(arrivals["delivered"]))
                receipt_us = median(max(rank[window][step-1][0] for rank in profile["ranks"])
                                    for window in range(7) for step in steps)
            for overlap in (False, True):
                result = replay_scheduler(profile, device_us, overlap=overlap, arrivals=arrivals)
                gaps = result["dispatch_gaps_us"]
                row = dict(dp=dp, interval=interval, overlap=overlap,
                                 median_step_us=result["covered_steady_step_us"],
                                 median_mean_gap_us=median(sum(window)/len(window) for window in gaps),
                                 gap_steps=sum(gap > 0 for window in gaps for gap in window),
                                 sampled_steps=sum(map(len, gaps)))
                if arrivals is not None:
                    waits = [v for window in result["receiver_wait_us"] for replica in window for v in replica]
                    row.update(median_max_rank_receive_us_on_delivery_steps=receipt_us,
                               median_receiver_wait_us=median(waits), max_receiver_wait_us=max(waits),
                               max_delay_steps=max(b-a for a,b in zip(arrivals["arrivals"], arrivals["delivered"])))
                rows.append(row)
    return dict(fixed_device_us=device_us, rows=rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--device-us", type=float, required=True)
    parser.add_argument("--arrival-directory", type=Path)
    parser.add_argument("--profile-kind", choices=("host", "empty", "loaded"), default="host")
    args = parser.parse_args()
    print(json.dumps(compare(args.directory, args.device_us, args.arrival_directory, args.profile_kind)))
