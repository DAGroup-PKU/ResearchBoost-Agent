"""Compare graph-preparation decisions on all layers and ranks against native initialization."""
import argparse
import json
from pathlib import Path


def verify(cpu, loader, native_dir):
    if len(cpu) != 8 or len(loader) != 8:
        raise ValueError("Incomplete CPU rank coverage")
    matches = 0
    for rank, (expected, weights) in enumerate(zip(cpu, loader, strict=True)):
        residency = weights["layers"]
        captures = (native_dir / f"setup-rank{rank}.jsonl").read_text().splitlines()
        if not captures or len(expected) != 60 or len(residency) != len(expected):
            raise ValueError(f"Incomplete graph setup on rank {rank}")
        for line in captures:
            actual = json.loads(line)
            for layer, (prediction, placement, observed) in enumerate(zip(expected, residency, actual, strict=True)):
                row = dict(prediction, backup_weights=len(placement) > 64)
                if row != observed:
                    mismatch = {k: (row.get(k), observed.get(k)) for k in row.keys() | observed.keys()
                                if row.get(k) != observed.get(k)}
                    raise ValueError(f"Rank {rank}, layer {layer}: {mismatch}")
        matches += len(expected)
    return matches


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cpu", type=Path)
    parser.add_argument("loader", type=Path)
    parser.add_argument("native_dir", type=Path)
    args = parser.parse_args()
    print(verify(json.loads(args.cpu.read_text()), json.loads(args.loader.read_text()), args.native_dir))
