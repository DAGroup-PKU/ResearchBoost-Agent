"""Recompute layer zero on an actual matched generated prefix from the two synthetic GPU controls."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from random import Random
from time import perf_counter

import torch

from bs128_first_layer import parameters, layout
from compare_bs128_aligned import load


def rms(x):
    return float(x.float().square().mean().sqrt())


def check(first, second, model, prefill):
    a, ix = load(first, "rank0")
    b, iy = load(second, "global")
    rid, prompt_hash, position, history_hash = key = min(ix.keys() & iy.keys())
    probes = None
    if (first / "attention-step0-rank0.pt").is_file() and (second / "attention-step0-rank0.pt").is_file():
        from compare_bs128_layer0 import gather
        probes = [gather(path, dp)[0][key] for path, dp in ((first, 1), (second, 2))]
    records = [records[index[key][0]]["layer_hidden"][0][index[key][1]] for records, index in ((a, ix), (b, iy))]
    sequences = json.loads((first / "sequences.json").read_text())
    row = int(rid.removeprefix("synthetic-"))
    rng = Random(397128)
    for _ in range(row + 1):
        prompt = [rng.randrange(512, 100000) for _ in range(8192)]
    if sha256(json.dumps(prompt).encode()).hexdigest() != prompt_hash:
        raise ValueError("Reconstructed synthetic prompt differs")
    history = sequences[rid]["generated"][:position + 1 - len(prompt)]
    if sha256(json.dumps(history).encode()).hexdigest() != history_hash:
        raise ValueError("Reconstructed prefix differs")
    c, weights, embed = parameters(model)
    hidden = embed[torch.tensor([prompt + history])]
    outputs = []
    seconds = []
    for tp in (16, 8):
        start = perf_counter()
        outputs.append(layout(hidden, c, weights, tp, prefill_length=len(prompt) if prefill else 0))
        seconds.append(perf_counter() - start)
    a, b = (v.float() for v in records)
    stage_errors = {}
    if probes:
        for name in probes[0].keys() & outputs[0].keys():
            cpu = [record[name][0].float() for record in outputs]
            gpu = [record[name].float() for record in probes]
            stage_errors[name] = dict(tp16_cpu_native_rms=rms(cpu[0] - gpu[0]),
                                      tp8_cpu_native_rms=rms(cpu[1] - gpu[1]),
                                      gpu_layout_delta_rms=rms(gpu[0] - gpu[1]),
                                      cpu_layout_delta_rms=rms(cpu[0] - cpu[1]))
    outputs = [record["moe_input"][0].float() for record in outputs]
    pred = outputs[0] - outputs[1]
    actual = a - b
    return dict(prefill_fp32=prefill, stages=stage_errors, rows=1, request=rid, prefix_length=position+1, seconds=seconds,
                tp16_cpu_native_rms=rms(outputs[0]-a), tp8_cpu_native_rms=rms(outputs[1]-b),
                cpu_layout_delta_rms=rms(pred), gpu_layout_delta_rms=rms(actual),
                delta_error_rms=rms(pred-actual),
                delta_cosine=float(torch.nn.functional.cosine_similarity(actual, pred, dim=0)))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("tp16", "dp2", "model"):
        p.add_argument(name, type=Path)
    p.add_argument("--prefill-fp32", action="store_true")
    args = p.parse_args()
    torch.set_num_threads(2)
    print(json.dumps(check(args.tp16, args.dp2, args.model, args.prefill_fp32), allow_nan=False))
