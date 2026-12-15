"""Materialize only the numerical inputs of an eight-rank BS8 replay."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import torch


def input_digest(scores, lengths):
    digest = sha256(scores.contiguous().view(torch.uint8).numpy())
    digest.update(json.dumps(lengths.tolist()).encode())
    return digest.hexdigest()


def check_native_slots(slots, selected):
    """Check the native EP8 partition for *all* token lanes, including cutoff ties."""
    if slots.shape != (8, 60, 8, 10) or slots.dtype != torch.int64:
        raise ValueError('Invalid native EP8 slot witness')
    rank = torch.arange(8)[:, None, None, None]
    expected = torch.where(selected[None] // 64 == rank, selected[None] % 64, -1)
    if not torch.equal(slots, expected):
        raise ValueError('Native EP8 token assignments disagree with the pinned router')


def prepare(source, expected, destination, *, attest=None):
    if len(expected) != 4:
        raise ValueError("Expected four pinned decode inputs")
    route_counts, route_ids, route_weights = [], [], []
    for step, signature in enumerate(expected):
        name = f"router-step{step}-rank0.pt"
        record = torch.load(source / name, weights_only=True, map_location="cpu")
        # Clone to avoid serializing unrelated elements of the original backing storage.
        scores = record["scores"].detach().clone(memory_format=torch.contiguous_format)
        lengths = record["sequence_lengths"].detach().clone(memory_format=torch.contiguous_format)
        if (scores.shape != (60, 8, 512) or not scores.is_floating_point() or not scores.isfinite().all()
                or lengths.shape != (8,) or lengths.dtype not in (torch.int32, torch.int64)
                or not (lengths > 0).all()):
            raise ValueError("Invalid BS8 model input")
        if input_digest(scores, lengths) != signature:
            raise ValueError("BS8 input differs from the trusted workload")
        selected = scores.argsort(dim=-1, descending=True, stable=True)[..., :10]
        if attest is not None:
            from bs8_prompts import witness
            responses, evidence = attest
            if witness(record, responses, step) != evidence['steps'][step]['alignment_sha256']:
                raise ValueError('Request-to-router alignment changed')
            check_native_slots(record['native_slots'], selected)
        if ("selected" in record) != ("weights" in record):
            raise ValueError("Incomplete native rank-zero observation")
        if "selected" in record:
            # The seed router records rank-zero local IDs; remote slots are -1.
            torch.testing.assert_close(record["selected"], selected.masked_fill(selected >= 64, -1),
                                       rtol=0, atol=0)
            weights = scores.float().gather(-1, selected).softmax(-1)
            torch.testing.assert_close(record["weights"], weights, rtol=1e-4, atol=1e-6)
        route_weights.append(scores.float().gather(-1, selected).softmax(-1).tolist())
        route_ids.append(selected.tolist())
        route_counts.append([torch.bincount(layer.flatten(), minlength=512).tolist() for layer in selected])
        torch.save({"scores": scores, "sequence_lengths": lengths}, destination / name)

    (destination / "expected-weights.json").write_text(json.dumps(route_weights))
    (destination / "expected-ids.json").write_text(json.dumps(route_ids))
    (destination / "expected-routes.json").write_text(json.dumps(route_counts))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("source", "hashes", "destination"):
        parser.add_argument(field, type=Path)
    parser.add_argument('--attest', nargs=2, type=Path)
    args = parser.parse_args()
    attest = [json.loads(f.read_text()) for f in args.attest] if args.attest else None
    prepare(args.source, json.loads(args.hashes.read_text()), args.destination, attest=attest)
