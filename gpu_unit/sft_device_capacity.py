"""Compare 16 CPU live-memory peaks with per-rank device budgets from a separate native control."""
import argparse
import json
from pathlib import Path


def device_budgets(rows):
    budgets = [[] for _ in range(16)]
    for row in rows:
        if row["phase"] != "schedule":
            continue
        rank = row["rank"]
        snap = row["before"]
        total, free, reserved = (snap[k] for k in ("total", "free", "reserved"))
        if (type(rank) is not int or not 0 <= rank < 16 or
                any(type(n) is not int or n < 0 for n in (total, free, reserved)) or
                not 0 < free + reserved <= total):
            raise ValueError("Invalid native device budget")
        # Reserved storage belongs to PyTorch and can serve future allocations.
        budgets[rank].append(free + reserved)
    if not all(budgets):
        raise ValueError("Incomplete 16-rank memory calibration")
    # Use the least restrictive observed budget for each rank. This tests whether
    # the modeled live set exceeds even that budget, before allocator fragmentation.
    return [max(samples) for samples in budgets]


def compare(models, budgets, *, safety_reserve_bytes=0):
    if len(budgets) != 16 or any(type(n) is not int or n <= 0 for n in budgets):
        raise ValueError("Expected 16 positive device budgets")
    if type(safety_reserve_bytes) is not int or safety_reserve_bytes < 0:
        raise ValueError("Expected non-negative integer safety_reserve_bytes")
    effective_budgets = [b - safety_reserve_bytes for b in budgets]
    if any(b <= 0 for b in effective_budgets):
        raise ValueError("Safety reserve exceeds rank device budget")
    margins = [None] * 16
    for row in models:
        r, peak = row["rank"], row["modeled_live_device_peak_bytes"]
        if (type(r) is not int or not 0 <= r < 16 or margins[r] is not None or
                type(peak) is not int or peak <= 0):
            raise ValueError("Invalid modeled rank peak")
        margins[r] = effective_budgets[r] - peak
    if None in margins:
        raise ValueError("Incomplete modeled rank peaks")
    return dict(
        headroom_bytes=margins,
        over_budget_ranks=[r for r, n in enumerate(margins) if n < 0],
        effective_budgets_bytes=effective_budgets,
        safety_reserve_bytes=safety_reserve_bytes,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for name in ("control_work", "cpu_report", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    if json.loads((args.control_work / "verification.json").read_text())["valid"] is not True:
        raise ValueError("Use a native control that passed the correctness gate")
    from check_allocator_run import summarize
    summarize(args.control_work)
    budgets = device_budgets(json.loads(p.read_text()) for p in (args.control_work/"allocator").glob("*.json"))
    report = compare(json.loads(args.cpu_report.read_text())["rank_memory_and_optimizer"], budgets)
    args.output.write_text(json.dumps(dict(device_budgets_bytes=budgets, **report)))
