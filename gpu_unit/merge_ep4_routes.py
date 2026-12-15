"""Validate the rank-local metadata from one full SGLang inference run on the cluster."""
import argparse
import json
from pathlib import Path
import sys
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"pkg"))
from sglang_route_trace import decode_slots

def verify_ep8(words, slots, records, policy):
    if len(words) != 8 or len(records) != 8 or len(slots) != 8:
        raise ValueError("Expected all eight expert ranks")
    layers = len(words[0])
    if layers != 60 or any(len(row["layers"]) != layers for row in records):
        raise ValueError("Incomplete EP8 model placement")
    if any(len(row) != layers for row in slots):
        raise ValueError("Incomplete GPU backup metadata")
    placement = list(zip(*(row["layers"] for row in records), strict=True))
    for layer, residents in enumerate(placement):
        if any(len(labels) != 64 + slots[rank][layer] for rank, labels in enumerate(residents)):
            raise ValueError("GPU backup dimensions disagree with replayed weight loading")
    selected = decode_slots(words, placement, 8, 10)
    for layer, residents in enumerate(placement):
        assignments = policy.assign(selected[layer].tolist(), residents)
        for rank, expected in enumerate(assignments):
            meta = words[rank][layer]
            active = int(meta[0])
            observed = dict(zip(meta[4:4+active].tolist(), meta[68:68+active].tolist(), strict=True))
            if len(observed) != active or observed != expected:
                raise ValueError(f"EP8 physical-slot assignment differs at layer {layer}, rank {rank}")
    return selected


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("directory",type=Path)
    p.add_argument("output",type=Path)
    p.add_argument("--context",type=int,required=True)
    p.add_argument("--ring",action="store_true")
    p.add_argument("--ranks",type=int,choices=(4,8),default=4)
    p.add_argument("--residency", type=Path)
    p.add_argument("--policy-header", type=Path)
    a=p.parse_args()
    if a.ranks == 8 and (a.residency or a.policy_header):
        if not a.residency or not a.policy_header:
            p.error("Physical-slot verification needs both the residency record and policy header")
        from ep8_native_policy import NativeEP8Policy
        records = json.loads(a.residency.read_text())
        policy = NativeEP8Policy(a.policy_header)
    steps=[]
    for step in range(4):
        words=[]
        slots=[]
        for rank in range(a.ranks):
            record=torch.load(a.directory/f"step{step}_rank{rank}.pt",weights_only=True)
            words.append(record["words"])
            slots.append(record.get("backup_slots", []))
            if rank==0:
                kernel=record["kernel"]
                layers=len(words[0])
            assert record["kernel"]==kernel
        if a.ranks == 8:
            if kernel != "hopper_bf16_full_moe_ep8" or any(len(row) != layers for row in slots):
                raise ValueError("Incomplete native EP8 placement metadata")
            if a.residency:
                steps.append(verify_ep8(words, slots, records, policy))
                continue
            placement = []
            for counts in zip(*slots):
                if len(set(counts)) != 1 or not 0 <= counts[0] <= 64:
                    raise ValueError("Inconsistent EP8 backup dimensions")
                placement.append([list(range(r*64, (r+1)*64)) +
                                  [((r-1-j%7)%8)*64+j for j in range(counts[r])] for r in range(8)])
            steps.append(decode_slots(words, placement, 8, 10))
            continue
        if kernel=="hopper_bf16_full_moe_rep4":
            residents=[list(range(256)) for _ in range(4)]
        elif kernel in ("hopper_bf16_full_moe_coop","hopper_bf16_full_moe_ep4_h3072"):
            residents=[[(r*64+i)%256 for i in range(128 if a.ring else 64)] for r in range(4)]
        else:
            raise ValueError("Unrecognized EP4 kernel")
        steps.append(decode_slots(words,[residents]*layers,8,8))
    selected=torch.stack(steps)
    torch.save(dict(selected=selected,context=a.context,kernel=kernel,physical_assignments_verified=bool(a.ranks == 8 and a.residency)),a.output)
    print(f"Decoded {selected.shape} routed IDs from {a.ranks} concurrent SGLang ranks, {kernel}.")
