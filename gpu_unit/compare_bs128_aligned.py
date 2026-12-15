"""Compare eager TP16 and DP2 MoE inputs only at verified, identical request prefixes."""
import argparse
from hashlib import sha256
import json
from math import sqrt
from pathlib import Path

import torch


def row_keys(capture, sequences):
    keys = []
    fields = (capture["rids"], capture["positions"].tolist(), capture["sequence_lengths"].tolist(),
              capture["input_ids"].tolist())
    for rid, position, length, token in zip(*fields, strict=True):
        seq = sequences[rid]
        consumed = position + 1 - seq["prompt_length"]
        generated = seq["generated"]
        if length != position + 1 or not 1 <= consumed <= len(generated) or generated[consumed-1] != token:
            raise ValueError("Captured decode position or input disagrees with the served sequence")
        digest = sha256(json.dumps(generated[:consumed]).encode()).hexdigest()
        keys.append((rid, seq["prompt_sha256"], position, digest))
    return keys


def load(directory, rank):
    sequences = json.loads((directory / "sequences.json").read_text())
    steps, index = [], {}
    for step in range(4):
        record = torch.load(directory / f"router-step{step}-{rank}.pt", weights_only=True, map_location="cpu")
        for row, key in enumerate(row_keys(record, sequences)):
            if key in index:
                raise ValueError("Duplicate request prefix in diagnostic")
            index[key] = (step, row)
        steps.append(record)
    return steps, index


def compare(first, second):
    a, ix = load(first, "rank0")
    b, iy = load(second, "global")
    matches = sorted(ix.keys() & iy.keys())
    if not matches:
        raise ValueError("No identical request prefixes")
    report = {}
    for unit, layers in (("router_logits", range(60)), ("moe_input", sorted(a[0]["layer_hidden"]))):
        summaries = []
        for layer in layers:
            errors = []
            for records, index in ((a, ix), (b, iy)):
                field = "scores" if unit == "router_logits" else "layer_hidden"
                errors.append(torch.stack([records[index[k][0]][field][layer][index[k][1]] for k in matches]))
            delta = errors[0].float() - errors[1].float()
            if not torch.isfinite(delta).all():
                raise ValueError("Nonfinite activation in aligned comparison")
            summaries.append(dict(layer=layer, rows_differ=int(delta.ne(0).any(1).sum()),
                                  max_abs=float(delta.abs().max()), rms=sqrt(float(delta.square().mean()))))
        report[unit] = summaries
    routing = []
    for layer in range(60):
        paired = [torch.stack([records[index[k][0]]["selected"][layer][index[k][1]] for k in matches])
                  for records, index in ((a, ix), (b, iy))]
        first_ids, second_ids = paired
        overlap = (first_ids[:, :, None] == second_ids[:, None, :]).any(dim=2).sum(dim=1)
        routing.append(dict(layer=layer, changed_top1=int((first_ids[:, 0] != second_ids[:, 0]).sum()),
                            changed_expert_set=int((overlap < first_ids.shape[1]).sum()),
                            replaced_slots=int((first_ids.shape[1] - overlap).sum())))
    return dict(routing=routing, matched_rows=len(matches), matched_requests=len({k[0] for k in matches}),
                tp16_only=len(ix)-len(matches), dp2_only=len(iy)-len(matches), **report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for arg in ("tp16", "dp2", "output"):
        parser.add_argument(arg, type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    args.output.write_text(json.dumps(compare(args.tp16, args.dp2), indent=2, allow_nan=False))
