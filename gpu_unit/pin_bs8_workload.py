"""Pin a distinct four-step native routing workload before candidate evaluation."""
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from prepare_bs8_trace_inputs import input_digest, prepare


def pin(source, excluded):
    signatures = []
    for i in range(4):
        row = torch.load(source / f"router-step{i}-rank0.pt", weights_only=True, map_location="cpu")
        if not {"selected", "weights"} <= row.keys():
            raise ValueError("Missing native selection controls")
        signatures.append(input_digest(row["scores"], row["sequence_lengths"]))
    if len(set(signatures)) != 4 or set(signatures) & set(excluded):
        raise ValueError("Repeated native workload inputs")
    with TemporaryDirectory() as tmp:
        prepare(source, signatures, Path(tmp))
    return signatures


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--disjoint-from", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    other = json.loads(args.disjoint_from.read_text()) if args.disjoint_from else []
    signatures = pin(args.source, other)
    with args.output.open("x") as out:
        json.dump(signatures, out)
