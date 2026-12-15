"""Reassemble head-sharded GPU tensors by request prefix and compare TP16 to the two TP8 replicas."""
import argparse
import json
from math import sqrt
from pathlib import Path

import torch

from compare_bs128_aligned import row_keys


def gather(directory, dp, weight=None):
    manifest = json.loads((directory / "sequences.json").read_text())
    records = {}
    errors, elements, maximum = 0., 0, 0.
    tp = 16 // dp
    for step in range(4):
        for group in range(dp):
            parts = []
            for lane in range(tp):
                rank = group * tp + lane
                capture = torch.load(directory / f"attention-step{step}-rank{rank}.pt",
                                     weights_only=True, map_location="cpu")
                keys = row_keys(capture, manifest)
                if capture["attn_tp_rank"] != lane or capture["attn_tp_size"] != tp:
                    raise ValueError("Wrong shard topology")
                if parts and parts[0][0] != keys:
                    raise ValueError("Tensor-parallel ranks saw different requests")
                fields = capture["fields"]
                if weight is not None:
                    prediction = torch.nn.functional.linear(fields["gated"], weight.chunk(tp, dim=1)[lane])
                    delta = prediction.float() - fields["local_output"].float()
                    if not torch.isfinite(delta).all():
                        raise ValueError("Nonfinite output projection")
                    errors += float(delta.square().sum())
                    elements += delta.numel()
                    maximum = max(maximum, float(delta.abs().max()))
                parts.append((keys, fields))
            if any(not torch.equal(parts[0][1]["normalized"], fields["normalized"]) for _, fields in parts):
                raise ValueError("Input to column-parallel linear differs across replicated TP ranks")
            full = dict(normalized=parts[0][1]["normalized"],
                        local_outputs_summed_fp32=torch.stack([f["local_output"].float() for _, f in parts]).sum(0))
            for field in parts[0][1].keys() - {"local_output", "normalized"}:
                full[field] = torch.cat([f[field] for _, f in parts], 1)
            for row, key in enumerate(keys):
                if key in records:
                    raise ValueError("Duplicate attention observation")
                records[key] = {f: t[row] for f, t in full.items()}
    return records, (dict(elements=elements, rms=sqrt(errors / elements), max_abs=maximum) if elements else None)


def compare(first, second, model=None):
    weight = None
    if model:
        from safetensors import safe_open
        key = "model.language_model.layers.0.linear_attn.out_proj.weight"
        index = json.loads((model / "model.safetensors.index.json").read_text())["weight_map"]
        with safe_open(model / index[key], framework="pt", device="cpu") as f:
            weight = f.get_tensor(key)
    a, baseline_projection = gather(first, 1, weight)
    b, replica_projection = gather(second, 2, weight)
    matched = sorted(a.keys() & b.keys())
    if not matched:
        raise ValueError("No equal request prefixes")
    manifest = json.loads((first / "sequences.json").read_text())
    other = json.loads((second / "sequences.json").read_text())
    if any(manifest[k[0]]['prompt_length'] != other[k[0]]['prompt_length'] for k in matched):
        raise ValueError('Different prompt boundary in matched history')
    initial = torch.tensor([k[2] == manifest[k[0]]["prompt_length"] for k in matched])
    first_decode = {}
    stages = {}
    witness = None
    # The incoming state sample predates this decode. It is not a full-state
    # comparison and cannot tell which internal prefill update first differed.
    order = ['rec_state_probe', 'normalized', 'proj_q', 'proj_k', 'proj_v', 'proj_z',
             'proj_a', 'proj_b', 'rec_q', 'rec_k', 'rec_v', 'rec_a', 'rec_b',
             'state_out', 'gated', 'local_outputs_summed_fp32']
    fields = a[matched[0]].keys()
    if any(record[key].keys() != fields for record in (a, b) for key in matched):
        raise ValueError('Unequal stage coverage in matched history')
    for field in sorted(fields, key=lambda f: order.index(f) if f in order else len(order)):
        if any(a[k][field].dtype != b[k][field].dtype or a[k][field].shape != b[k][field].shape for k in matched):
            raise ValueError('Different physical observation shapes or precision')
        delta = torch.stack([a[key][field].float() - b[key][field].float() for key in matched])
        if not torch.isfinite(delta).all():
            raise ValueError("Nonfinite attention observation")
        stages[field] = dict(rows_differ=int(delta.ne(0).any(1).sum()), max_abs=float(delta.abs().max()),
                             rms=float(delta.square().mean().sqrt()))
        if initial.any():
            first_delta = delta[initial]
            if witness is None and first_delta.ne(0).any():
                index = int(first_delta.ne(0).flatten().byte().argmax())
                row, coordinate = divmod(index, first_delta.shape[1])
                key = matched[int(initial.nonzero().flatten()[row])]
                witness = dict(stage=field, rid=key[0], prompt_sha256=key[1], position=key[2],
                               history_sha256=key[3], coordinate=coordinate,
                               tp16=float(a[key][field][coordinate]), dp2=float(b[key][field][coordinate]))
            first_decode[field] = dict(rows_differ=int(first_delta.ne(0).any(1).sum()),
                                       rms=float(first_delta.square().mean().sqrt()))
    return dict(first_observed_decode_difference=witness,
                first_decode_rows=int(initial.sum()), first_decode=first_decode, matched_rows=len(matched), matched_requests=len({k[0] for k in matched}), stages=stages,
                cpu_local_projection_vs_gpu=dict(tp16=baseline_projection, dp2=replica_projection))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("tp16", type=Path)
    p.add_argument("dp2", type=Path)
    p.add_argument("--model", type=Path)
    args = p.parse_args()
    torch.set_num_threads(2)
    print(json.dumps(compare(args.tp16, args.dp2, args.model), allow_nan=False))
