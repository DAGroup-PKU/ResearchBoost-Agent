"""Check that allocator diagnostics cover the same feasibility outcome as the clean run."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

from verify_sft_native import allocator_oom


DIAGNOSTIC_STEPS = 3  # Native judge requires two steady steps after warm-up.


def rank_records(log):
    decoder = json.JSONDecoder()
    for line in log:
        remaining = line.strip()
        if not remaining.startswith("{"):
            continue
        while remaining:
            record, end = decoder.raw_decode(remaining)
            yield record
            remaining = remaining[end:].lstrip()


def summarize(work, cpu_log=None, switches=None):
    clean = json.loads((work / "verification.json").read_text())
    diag = work / "cand_allocator"
    result = json.loads((diag / "eval_result.json").read_text())
    rows = {}
    for path in (work / "allocator").glob("*.json"):
        row = json.loads(path.read_text())
        key = (row["rank"], row["rollout"], row["step"], row["phase"])
        if key in rows or key[0] not in range(16) or key[-1] not in ("schedule", "optimizer"):
            raise ValueError("Invalid allocator observation")
        for snapshot in (row["before"], row["after"]):
            if not (0 <= snapshot["allocated"] <= snapshot["reserved"] <= snapshot["total"]
                    and 0 <= snapshot["free"] <= snapshot["total"]
                    and snapshot["allocated"] <= row["peak_allocated"] <= row["peak_reserved"]
                    and snapshot["reserved"] <= row["peak_reserved"]):
                raise ValueError("Invalid allocator counters")
        rows[key] = row
    if clean.get("failure") == "out_of_memory":
        if result["status"] != "ERROR" or not allocator_oom(diag / "train.log"):
            raise ValueError("Diagnostic did not reproduce native OOM")
        if not any(row["status"] in ("OutOfMemoryError", "RuntimeError") for row in rows.values()):
            raise ValueError("Native OOM lacks phase counters")
    else:
        if not clean["valid"] or result["status"] != "ok" or result["n_steps_logged"] != DIAGNOSTIC_STEPS:
            raise ValueError("Diagnostic did not reproduce native completed training")
        steps = sorted({(rollout, step) for rank, rollout, step, phase in rows})
        expected = {(rank, rollout, step, phase) for rank in range(16) for rollout, step in steps
                    for phase in ("schedule", "optimizer")}
        if len(steps) != DIAGNOSTIC_STEPS or set(rows) != expected or any(r["status"] != "ok" for r in rows.values()):
            raise ValueError("Incomplete per-rank schedule and optimizer observations")
    if not rows:
        raise ValueError("Empty allocator diagnostic")
    summary = dict(records=len(rows), worst_peak_allocated_bytes=max(r["peak_allocated"] for r in rows.values()),
                worst_peak_reserved_bytes=max(r["peak_reserved"] for r in rows.values()))

    if cpu_log is not None:
        if switches is None:
            raise ValueError("Supply the native switches associated with this diagnostic")
        digest = sha256(switches.read_bytes()).hexdigest()
        models = {}
        with cpu_log.open() as log:
            for obj in rank_records(log):
                if "phase_transient_bytes" not in obj:
                    continue
                if (obj["switches_sha256"] != digest or obj["whole_stage"] is not True
                        or obj["microbatches"] != 8):
                    raise ValueError("CPU switches or training schedule differ from the native control")
                rank = obj["rank"]
                if rank in models or set(obj["phase_transient_bytes"]) != {"schedule", "optimizer"}:
                    raise ValueError("Duplicate rank or incomplete CPU phase model")
                models[rank] = obj
        if set(models) != set(range(16)):
            raise ValueError("CPU model does not cover all 16 ranks")
        if clean.get("failure") == "out_of_memory":
            # CUDA reports successful allocations before the failed allocation attempt.
            summary["failed_phases"] = [
                dict(rank=r["rank"], phase=r["phase"], status=r["status"], allocated_before=r["before"]["allocated"],
                     measured_peak_before_failure=r["peak_allocated"],
                     modeled_steady_transient_bytes=models[r["rank"]]["phase_transient_bytes"][r["phase"]])
                for r in rows.values() if r["status"] != "ok"]
        else:
            warmup = min(steps)
            comparisons = []
            for (rank, rollout, step, phase), r in sorted(rows.items()):
                if (rollout, step) == warmup:
                    continue
                model = models[rank]
                transient = model["phase_transient_bytes"][phase]
                actual = r["peak_allocated"] - r["before"]["allocated"]
                comparisons.append(dict(rank=rank, rollout=rollout, step=step, phase=phase,
                    native_transient_bytes=actual, cpu_transient_bytes=transient,
                    transient_error_bytes=transient-actual,
                    allocated_peak_error_bytes=model["steady_device_resident_bytes"]+transient-r["peak_allocated"]))
            summary["steady_phase_comparison"] = comparisons
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path)
    parser.add_argument("--cpu-log", type=Path)
    parser.add_argument("--switches", type=Path)
    args = parser.parse_args()
    if bool(args.cpu_log) != bool(args.switches):
        parser.error("--cpu-log and --switches are required together")
    name = "allocator_comparison.json" if args.cpu_log else "allocator_summary.json"
    report = summarize(args.work, args.cpu_log, args.switches)
    (args.work / name).write_text(json.dumps(report))
