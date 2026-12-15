"""Score matched deterministic 122B training steps using the original Transfer Law judge."""
import argparse
import importlib.util
import json
import re
from math import isfinite
from pathlib import Path
from statistics import mean


def complete_run(benchmark, log, expected_ids):
    steps = benchmark.parse_train_log(log)
    if set(steps) != set(expected_ids):
        raise ValueError(f"{log.name}: expected steps {expected_ids}, received {sorted(steps)}")
    result = {}
    for key, metric in (("losses", "train/loss"), ("grad_norms", "train/grad_norm"),
                        ("actor_train_times_s", "perf/actor_train_time")):
        values = [steps[i].get(metric) for i in expected_ids]
        if any(type(v) not in (float, int) or not isfinite(v) for v in values):
            raise ValueError(f"{log.name}: incomplete or non-finite {metric}")
        if metric == "perf/actor_train_time" and min(values) <= 0:
            raise ValueError(f"{log.name}: invalid training duration")
        result[key] = values
    return result


def allocator_oom(log):
    allocator_error = re.compile(
        r"^\s*(?:\([^)]*pid=\d+[^)]*\)\s*)?(?:\[rank\d+\]:\s*)?"
        r"(?:torch(?:\.cuda)?\.OutOfMemoryError|RuntimeError): (?:CUDA out of memory|Triton Error \[CUDA\]: out of memory)\b",
        re.IGNORECASE,
    )
    with log.open(errors="replace") as stream:
        return any(allocator_error.match(re.sub(r"\x1b\[[0-9;]*m", "", line)) for line in stream)


def verify(benchmark, reference_log, reference_summary, candidate_log, candidate_summary):
    ids = list(range(5))

    def validated(log, summary):
        if summary.get("rc") != 0 or summary.get("status") != "ok":
            raise ValueError("Native training did not complete successfully")
        run = complete_run(benchmark, log, ids)
        if summary.get("n_steps_logged") != len(ids):
            raise ValueError("Native summary covers a different number of steps")
        for key, precision in (("losses", 6), ("grad_norms", 6), ("actor_train_times_s", 4)):
            if [round(x, precision) for x in run[key]] != summary.get(key):
                raise ValueError(f"Native summary differs from step log for {key}")
        return run

    validated(reference_log, reference_summary)
    if candidate_summary.get("status") == "ERROR" and candidate_summary.get("rc") not in (0, None):
        if allocator_oom(candidate_log):
            return dict(valid=False, failure="out_of_memory", steady_actor_ms=None)
    cand = validated(candidate_log, candidate_summary)
    # The original judge reads rounded summary metrics. Preserve its comparison exactly.
    comparison = benchmark.check_correctness(reference_summary, candidate_summary)
    return dict(valid=comparison["passed"], steps=ids, correctness=comparison,
                steady_actor_ms=1000 * mean(cand["actor_train_times_s"][1:]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for name in ("benchmark", "reference_log", "reference_summary", "candidate_log", "candidate_summary"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    spec = importlib.util.spec_from_file_location("historical_sft_benchmark", args.benchmark)
    benchmark = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(benchmark)
    result = verify(benchmark, args.reference_log, json.loads(args.reference_summary.read_text()),
                    args.candidate_log, json.loads(args.candidate_summary.read_text()))
    print(json.dumps(result, allow_nan=False))
