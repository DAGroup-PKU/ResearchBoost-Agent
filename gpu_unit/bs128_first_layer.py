"""Compare attention TP16 and two TP8 replicas on identical synthetic Qwen GDN prefixes."""
import argparse
import json
from pathlib import Path
import sys
from time import perf_counter

import torch
import torch.nn.functional as F
from safetensors import safe_open

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pkg"))
from gdn_reference import decode


def normalize(x, weight, eps):
    y = x.float()
    return y * torch.rsqrt(y.square().mean(-1, keepdim=True) + eps) * weight.float()


def parameters(model):
    config = json.loads((model / "config.json").read_text())["text_config"]
    index = json.loads((model / "model.safetensors.index.json").read_text())["weight_map"]

    def get(name):
        key = "model.language_model." + name
        with safe_open(model / index[key], framework="pt", device="cpu") as f:
            return f.get_tensor(key)
    weights = {name: get("layers.0.linear_attn." + name) for name in
               ("in_proj_qkv.weight", "in_proj_z.weight", "in_proj_a.weight", "in_proj_b.weight",
                "conv1d.weight", "A_log", "dt_bias", "norm.weight", "out_proj.weight")}
    for name in ("input_layernorm.weight", "post_attention_layernorm.weight", "mlp.gate.weight"):
        weights[name] = get("layers.0." + name)
    return config, weights, get("embed_tokens.weight")


def layout(embedded, c, w, tp, prefill_length=0):
    """Run head-sharded operators on CPU, materializing each BF16 row-parallel partial."""
    rows = len(embedded)
    kdim, vdim = c["linear_key_head_dim"], c["linear_value_head_dim"]
    kh, vh = c["linear_num_key_heads"] // tp, c["linear_num_value_heads"] // tp
    width = kh * kdim, kh * kdim, vh * vdim
    eps = c["rms_norm_eps"]
    x = normalize(embedded, 1 + w["input_layernorm.weight"].float(), eps).bfloat16()
    proj = w["in_proj_qkv.weight"].split([n * tp for n in width])
    conv = w["conv1d.weight"].squeeze(1).split([n * tp for n in width])
    observed = dict(normalized=x[:, -1])
    stages = ["query_proj", "conv_query", "state_out", "gated",
              *(f"proj_{x}" for x in ("q", "k", "v", "z", "a", "b")),
              *(f"rec_{x}" for x in ("q", "k", "v", "a", "b", "state_probe"))]
    stage = {s: [] for s in stages}
    partials = []
    fp32_partials = []
    for rank in range(tp):
        def shard(tensor):
            return tensor.chunk(tp, dim=0)[rank]
        q, k, v = [F.linear(x, shard(mat)) for mat in proj]
        stage["query_proj"].append(q[:, -1])
        z = F.linear(x, shard(w["in_proj_z.weight"])).reshape(rows, -1, vh, vdim)
        a, b = [F.linear(x, shard(w[f"in_proj_{name}.weight"])) for name in ("a", "b")]
        for name, tensor in (("q", q), ("k", k), ("v", v), ("z", z), ("a", a), ("b", b)):
            stage[f"proj_{name}"].append(tensor[:, -1].reshape(rows, -1))
        qkv = torch.cat((q, k, v), dim=-1).transpose(1, 2).float()
        filt = torch.cat([shard(t) for t in conv]).unsqueeze(1).float()
        qkv = F.conv1d(F.pad(qkv, (filt.shape[-1]-1, 0)), filt, groups=len(filt))
        q, k, v = F.silu(qkv).bfloat16().transpose(1, 2).split(width, dim=-1)
        stage["conv_query"].append(q[:, -1])
        for name, tensor in (("q", q), ("k", k), ("v", v), ("a", a), ("b", b)):
            stage[f"rec_{name}"].append(tensor[:, -1].reshape(rows, -1))
        state = torch.zeros(rows, vh, vdim, kdim, dtype=torch.bfloat16)
        if prefill_length:
            # The SM90 FlashInfer extend wrapper normalizes to BF16, passes a float
            # state to the prefill kernel, and casts back once at the chunk boundary.
            state32 = state.float()
            keys = k[:, :prefill_length].reshape(rows, prefill_length, kh, kdim).float()
            keys = (keys * torch.rsqrt(keys.square().sum(-1, keepdim=True) + 1e-6)).bfloat16()
            keys = keys.float().repeat_interleave(vh // kh, 2)
            values = v[:, :prefill_length].reshape(rows, prefill_length, vh, vdim).float()
            alpha = torch.exp(-torch.exp(shard(w["A_log"]).float()) *
                              F.softplus(a[:, :prefill_length].float() + shard(w["dt_bias"]).float()))
            beta = torch.sigmoid(b[:, :prefill_length].float()).bfloat16().float()
            for pos in range(prefill_length):
                key = keys[:, pos].unsqueeze(-1)
                state32.mul_(alpha[:, pos, :, None, None])
                update = (values[:, pos] - (state32 @ key).squeeze(-1)) * beta[:, pos, :, None]
                state32.add_(update.unsqueeze(-1) * key.transpose(-1, -2))
            state.copy_(state32)
        for pos in range(prefill_length, x.shape[1]):
            def view(t, heads, dim):
                return t[:, pos].reshape(1, rows, heads, dim)
            if pos == x.shape[1] - 1:
                stage["rec_state_probe"].append(state[:, :, ::16, ::16].reshape(rows, -1).clone())
            result = decode(view(q, kh, kdim), view(k, kh, kdim), view(v, vh, vdim),
                            a[:, pos], b[:, pos], A_log=shard(w["A_log"]), dt_bias=shard(w["dt_bias"]),
                            ssm_states=state, cache_indices=torch.arange(rows))
        stage["state_out"].append(result.reshape(rows, -1))
        gated = (normalize(result[0], w["norm.weight"], eps) * F.silu(z[:, -1].float())).bfloat16()
        columns = w["out_proj.weight"].chunk(tp, dim=1)[rank]
        flat = gated.flatten(1)
        stage["gated"].append(flat)
        partials.append(F.linear(flat, columns))
        fp32_partials.append(F.linear(flat.float(), columns.float()))
    observed.update({s: torch.cat(parts, dim=-1) for s, parts in stage.items()})
    # Explicit BF16 local GEMM rounding, then an FP32 sum and a BF16 store. This is one
    # reduction model, independent of proprietary collective kernel accumulation order.
    local_sum = torch.stack(partials).float().sum(0)
    observed["local_outputs_summed_fp32"] = local_sum
    out = local_sum.bfloat16()
    observed["out_proj_reduced"] = out
    observed["out_proj_fp32_local_control"] = torch.stack(fp32_partials).sum(0).bfloat16()
    moe = normalize((out.float() + embedded[:, -1].float()).bfloat16(),
                    1 + w["post_attention_layernorm.weight"].float(), eps).bfloat16()
    observed["moe_input"] = moe
    observed["router"] = F.linear(moe, w["mlp.gate.weight"])
    return observed


def run(model, rows, length, threads):
    torch.set_num_threads(threads)
    config, weights, embed = parameters(model)
    rng = torch.Generator().manual_seed(397128)
    tokens = torch.randint(512, 100000, (rows, length), generator=rng)
    inputs = F.embedding(tokens, embed)
    start = perf_counter()
    first = layout(inputs, config, weights, 16)
    t1 = perf_counter() - start
    start = perf_counter()
    halves = [layout(group, config, weights, 8) for group in inputs.chunk(2)]
    t2 = perf_counter() - start
    results = {}
    for name, a in first.items():
        b = torch.cat([half[name] for half in halves])
        err = a.float() - b.float()
        results[name] = dict(rows_differ=int(err.ne(0).any(1).sum()),
                             rms=float(err.square().mean().sqrt()), max_abs=float(err.abs().max()))
    return dict(rows=rows, prefix_length=length, threads=threads, wall_seconds_tp16=t1,
                wall_seconds_dp2=t2, stages=results)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", type=Path)
    p.add_argument("--rows", type=int, default=128)
    p.add_argument("--length", type=int, default=4)
    p.add_argument("--threads", type=int, default=2)
    args = p.parse_args()
    if args.rows < 2 or args.rows % 2 or args.length < 1:
        p.error("Expected even positive batch and nonempty prefix")
    print(json.dumps(run(args.model, args.rows, args.length, args.threads), allow_nan=False))
