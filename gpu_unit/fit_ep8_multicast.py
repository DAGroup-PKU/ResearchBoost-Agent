"""Fit joint EP8 producer/poll latency and evaluate on a separately generated GPU run."""
import argparse
import json
from pathlib import Path

import numpy as np


def observations(run, write):
    samples = []
    for cohort in zip(*run["ranks"], strict=True):
        first = cohort[0]
        if first["write"] != write:
            continue
        if (len(cohort) != 8 or any((r["workload"], r["write"]) != (first["workload"], write)
                                    for r in cohort) or sum(sum(r["counts"]) for r in cohort) != 80):
            raise ValueError("Expected a synchronized eight-rank, 80-assignment measurement")
        slowest = [max(trial) for trial in zip(*(r["samples_us"] for r in cohort), strict=True)]
        samples.append((max(len(r["counts"]) for r in cohort), np.median(slowest)))
    return np.asarray(samples).T


def fit(train, test):
    if train["seed"] == test["seed"]:
        raise ValueError("Expected independent workload seeds")
    report = {"fit_seed": train["seed"], "holdout_seed": test["seed"], "entries": []}
    for write in (False, True):
        x, y = observations(train, write)
        valid_x, valid_y = observations(test, write)
        matrix = np.column_stack((np.ones_like(x), x))
        intercept, slope = np.linalg.lstsq(matrix / y[:, None], np.ones_like(y), rcond=None)[0]
        eligible = (valid_x >= min(x)) & (valid_x <= max(x))
        error = abs((intercept + slope * valid_x[eligible]) / valid_y[eligible] - 1)
        if min(intercept, slope) <= 0 or len(error) < 32 or np.quantile(error, .95) > .1:
            raise ValueError("Joint multicast model failed independent validation")
        report["entries"].append(dict(write=write, base_us=intercept, per_active_us=slope,
            min_active=int(min(x)), max_active=int(max(x)), training=len(x), heldout=len(valid_y),
            in_range=len(error), median_relative_error=np.median(error), p95_relative_error=np.quantile(error,.95)))
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fit", type=Path)
    parser.add_argument("holdout", type=Path)
    args = parser.parse_args()
    print(json.dumps(fit(json.loads(args.fit.read_text()), json.loads(args.holdout.read_text())), indent=2))
