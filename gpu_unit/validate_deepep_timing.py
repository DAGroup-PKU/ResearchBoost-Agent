"""Evaluate EP8 timing estimates on complete routing cohorts from another native run."""
import argparse
import json
from pathlib import Path

import numpy as np


def validate(train, holdout):
    identity = ("device", "width", "rows", "topk", "num_sms")
    if any(train[k] != holdout[k] for k in identity) or train.get("seed", 122) == holdout["seed"]:
        raise ValueError("Expected independent route seeds for one device configuration")

    def index(profile):
        result = {}
        for cohort in profile["records"]:
            if [r["rank"] for r in cohort] != list(range(8)):
                raise ValueError("Incomplete native cohort")
            key = tuple(r["digest"] for r in cohort)
            if key in result:
                raise ValueError("Repeated native cohort")
            result[key] = cohort
        return result

    fit, test = index(train), index(holdout)
    # The route-independent balanced control repeats on both runs.
    shared = fit.keys() & test.keys()
    if shared != {next(iter(fit))} or next(iter(test)) not in shared:
        raise ValueError("Unexpected route overlap")
    train_rows = [group for key, group in fit.items() if key not in shared]
    test_rows = [group for key, group in test.items() if key not in shared]
    if len(train_rows) < 16 or not test_rows:
        raise ValueError("Insufficient independent native observations")
    errors = {}
    accepted = 0
    for rank in range(8):
        received = np.array([group[rank]["received"] for group in train_rows])
        op_names = train_rows[0][rank]["times_us"].keys()
        durations = {op: np.array([g[rank]["times_us"][op] for g in train_rows]) for op in op_names}
        if any(not np.all(np.isfinite(y) & (y > 0)) for y in durations.values()):
            raise ValueError("Invalid calibration duration")
        medians = {op: np.median(y) for op, y in durations.items()}
        for group in test_rows:
            row = group[rank]
            if not received.min() <= row["received"] <= received.max():
                continue
            near = np.argsort(abs(received - row["received"]), kind="stable")[:16]
            accepted += 1
            if row["times_us"].keys() != op_names:
                raise ValueError("Native operation coverage differs")
            for op, target in row["times_us"].items():
                y = durations[op]
                if target <= 0 or not np.isfinite(target):
                    raise ValueError("Invalid native duration")
                error = errors.setdefault(op, {"nearest": [], "constant": []})
                error["nearest"].append(abs(np.median(y[near]) / target - 1))
                error["constant"].append(abs(medians[op] / target - 1))
    if not accepted:
        raise ValueError("No held-out workload falls inside the calibration range")
    return dict(train_cohorts=len(train_rows), held_cohorts=len(test_rows), eligible_rank_routes=accepted,
                total_rank_routes=8*len(test_rows), relative_error={op: {name: dict(
                    median=float(np.median(values)), p95=float(np.quantile(values, .95)))
                    for name, values in estimators.items()} for op, estimators in errors.items()})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("train", type=Path)
    parser.add_argument("holdout", type=Path)
    args = parser.parse_args()
    print(json.dumps(validate(json.loads(args.train.read_text()), json.loads(args.holdout.read_text())), indent=2))
