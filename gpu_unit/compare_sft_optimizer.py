"""Compare CPU shard placement against native synthetic 122B optimizer controls."""
import argparse
import json
from pathlib import Path


def records(paths):
    result = {}
    for path in paths:
        with path.open() as stream:
            for line in stream:
                if not line.startswith("{"):
                    continue
                row = json.loads(line)
                if "offload_fraction" not in row:
                    continue
                key = row["rank"], row["offload_fraction"]
                if key in result:
                    raise ValueError(f"Duplicate optimizer observation {key}")
                result[key] = row
    expected = {(rank, fraction) for rank in (0, 8) for fraction in (0, 0.5, 1)}
    if set(result) != expected:
        raise ValueError("Missing full-stage placement controls")
    return result


def compare(cpu, gpu):
    results = []
    for key, expected in sorted(cpu.items()):
        actual = gpu[key]
        storage = expected["optimizer_live_bytes"]
        transient = expected["optimizer_step_peak"].get("cuda", {}).get("extra_peak_bytes", 0)
        minimum = sum(expected["buffers"].values()) + sum(storage["cuda"].values()) + transient
        row = dict(rank=key[0], fraction=key[1], modeled_peak_bytes=minimum)
        if actual.get("failure") == "out_of_memory":
            row["gpu_status"] = "out_of_memory"
        else:
            if (actual["layer_numbers"] != expected["layer_numbers"] or actual["buffers"] != expected["buffers"]
                    or actual["optimizer_elements"] != expected["optimizer_elements"]):
                raise ValueError(f"Native and CPU stage geometry disagree for {key}")
            row["gpu_status"] = "completed"
            diff = {}
            for device in ("cpu", "cuda"):
                a, b = storage[device], actual["optimizer_live_bytes"][device]
                diff[device] = {role: a.get(role, 0) - b.get(role, 0) for role in sorted(a.keys() | b.keys())}
            row["live_storage_error_bytes"] = diff
            row["transient_error_bytes"] = transient - actual["steady_update_extra_cuda_peak"]
            row["peak_error_bytes"] = minimum - actual["allocated_after_step"] - actual["steady_update_extra_cuda_peak"]
        results.append(row)
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cpu_directory", type=Path)
    parser.add_argument("gpu_log", type=Path)
    args = parser.parse_args()
    print(json.dumps(compare(records(args.cpu_directory.glob("*.log")), records([args.gpu_log]))))
