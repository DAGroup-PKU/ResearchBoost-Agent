"""Capture decode router selections from a local Qwen checkpoint on synthetic token IDs."""
import argparse
import json
from pathlib import Path

import torch
from transformers import AutoModelForImageTextToText


@torch.inference_mode()
def capture(directory, output, rows, context, steps, seed):
    model = AutoModelForImageTextToText.from_pretrained(
        directory, local_files_only=True, device_map="balanced" if torch.cuda.device_count()>1 else "cuda", dtype=torch.bfloat16,
        attn_implementation="sdpa", experts_implementation="eager").eval()
    text = model.config.text_config
    gates = [module for module in model.modules() if type(module).__name__ == "Qwen3_5MoeTopKRouter"]
    if len(gates) != text.num_hidden_layers:
        raise ValueError("Could not identify every decoder router")
    gen = torch.Generator().manual_seed(seed)
    tokens = torch.randint(512, text.vocab_size//2,(rows,context),generator=gen).cuda()
    first = model(input_ids=tokens,use_cache=True,logits_to_keep=1)
    cache = first.past_key_values
    next_ids = first.logits[:,-1].argmax(-1,keepdim=True)
    selected = []
    handles = []
    def save(layer):
        def hook(module, args, result):
            if len(selected) != layer:
                raise ValueError("Unexpected decoder execution order")
            selected.append(result[2].detach().cpu().clone())
        return hook
    try:
        for i,gate in enumerate(gates):
            handles.append(gate.register_forward_hook(save(i)))
        snapshots = []
        for _ in range(steps):
            selected.clear()
            out = model(input_ids=next_ids,past_key_values=cache,use_cache=True,logits_to_keep=1)
            cache = out.past_key_values
            next_ids = out.logits[:,-1].argmax(-1,keepdim=True)
            snap = torch.stack(selected).cpu().long()
            if snap.shape != (len(gates),rows,text.num_experts_per_tok) or snap.min()<0 or snap.max()>=text.num_experts:
                raise ValueError("Incomplete learned routing trace")
            snapshots.append(snap)
    finally:
        for handle in handles:
            handle.remove()
    result = torch.stack(snapshots)
    torch.save(dict(selected=result, context=context, synthetic_seed=seed, model=Path(directory).name),output)
    return dict(shape=list(result.shape), changed_across_steps=float((result[1:]!=result[:-1]).any(-1).float().mean()),
                checkpoint=Path(directory).name, prefill=context, peak_gib=[torch.cuda.max_memory_allocated(i)/2**30 for i in range(torch.cuda.device_count())])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("checkpoint")
    p.add_argument("output")
    p.add_argument("--context",type=int,default=64)
    p.add_argument("--steps",type=int,default=4)
    p.add_argument("--seed",type=int,default=122)
    a=p.parse_args()
    print(json.dumps(capture(a.checkpoint,a.output,8,a.context,a.steps,a.seed)),flush=True)
