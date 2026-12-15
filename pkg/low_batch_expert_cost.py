"""Price rank-local BS8 expert work between measured sparse and dense routes at the same occupancy."""
from collections import defaultdict
from math import isfinite
from statistics import median


class LowBatchExpertCost:
    def __init__(self, record):
        self.geometry = tuple(record[k] for k in ("rows", "width", "intermediate", "slots", "topk"))
        self.interleaved = record["interleaved"]
        rows, _, _, slots, topk = self.geometry
        if rows != 8 or record["backend"] != "MoeRunnerBackend.TRITON" or type(self.interleaved) != bool:
            raise ValueError("Unsupported rank-local expert calibration")
        bins = defaultdict(lambda: defaultdict(list))
        for entry in record["entries"]:
            counts = entry["counts"]
            n, total = self._occupancy(counts)
            duration = entry["median_us"]
            if not isfinite(duration) or duration <= 0:
                raise ValueError("Invalid measured expert duration")
            bins[n][total].append(duration)
        self.grid = {}
        for n in range(min(slots, rows * topk) + 1):
            upper = rows * min(n, topk)
            if n not in bins or set(bins[n]) != {n, upper}:
                raise ValueError(f"Missing occupancy calibration for {n} active experts")
            self.grid[n] = (upper, median(bins[n][n]), median(bins[n][upper]))

    def _occupancy(self, counts):
        rows, _, _, slots, topk = self.geometry
        if (len(counts) != slots or any(type(c) != int or c < 0 or c > rows for c in counts)
                or sum(counts) > rows * topk):
            raise ValueError("Invalid per-rank expert route")
        return sum(c > 0 for c in counts), sum(counts)

    def duration(self, geometry, counts, interleaved):
        if tuple(geometry) != self.geometry or interleaved != self.interleaved:
            return None
        active, total = self._occupancy(counts)
        upper, sparse_us, dense_us = self.grid[active]
        if upper == active:
            return sparse_us
        return sparse_us + (dense_us - sparse_us) * (total - active) / (upper - active)


def validate_expert_grid(fit, held):
    for key in ("rows", "width", "intermediate", "slots", "topk", "device", "backend",
                "eviction_mib", "interleaved"):
        if fit[key] != held[key]:
            raise ValueError(f"Different calibration and holdout {key}")
    if fit["seed"] == held["seed"] or not held["entries"]:
        raise ValueError("Expected a distinct nonempty route holdout")
    curve = LowBatchExpertCost(fit)
    errors = [abs(curve.duration(curve.geometry, row["counts"], curve.interleaved) / row["median_us"] - 1)
              for row in held["entries"]]
    return dict(routes=len(errors), median_relative_error=median(errors), max_relative_error=max(errors),
                passed=median(errors) < .05 and max(errors) < .1)

