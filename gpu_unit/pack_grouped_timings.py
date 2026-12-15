"""Pack the six native GEMM medians for each measured expert-token distribution."""
import argparse
import gzip
import json
from math import isfinite
from pathlib import Path
from statistics import median


def pack(directory):
    groups = {}
    signatures = [(op, k, n) for k, n in ((3072, 2048), (1024, 3072))
                  for op in ("forward", "dgrad", "wgrad")]
    paths = sorted(directory.glob("rank-*.json"))
    device = None
    for rank, path in enumerate(paths):
        shard = json.loads(path.read_text())
        if shard["rank"] != rank or shard["workers"] != len(paths):
            raise ValueError("Incomplete native calibration workers")
        if device is not None and device != shard["device"]:
            raise ValueError("Inconsistent devices")
        device = shard["device"]
        for row in shard["entries"]:
            counts = tuple(row["counts"])
            if len(counts) != 32 or min(counts) < 0 or sum(counts) <= 0:
                raise ValueError("Invalid expert group sizes")
            key = row["op"], row["k"], row["n"]
            entries = groups.setdefault(counts, {})
            times = row["samples_us"]
            if (key in entries or len(times) != 9 or not all(isfinite(x) and x > 0 for x in times)
                    or median(times) != row["median_us"]):
                raise ValueError("Invalid native timing")
            entries[key] = row["median_us"]
    if not groups or any(set(values) != set(signatures) for values in groups.values()):
        raise ValueError("Incomplete grouped GEMM coverage")
    return dict(device=device, signatures=signatures,
                entries=[[counts, [values[s] for s in signatures]] for counts, values in sorted(groups.items())])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    record = pack(args.directory)
    with gzip.GzipFile(str(args.output), "wb", mtime=0) as stream:
        stream.write(json.dumps(record, separators=(",", ":")).encode())
