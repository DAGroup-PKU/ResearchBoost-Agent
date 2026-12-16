"""Reference baseline: 2-GPU LingBot-Video-MoE-30B-A3B rank-32 LoRA (`sft:train`).

Minimal, faithful training harness calling DiffSynth-Studio's upstream
`LingBotVideoDiT` and `FlowMatchScheduler(template="LingBot-Video")` verbatim:
  - Loads all 48 sparse MoE layers (128 routed experts, top-8 group-limited
    sigmoid routing, 1 shared expert, ~30.14B frozen bfloat16 params) from the
    pinned offline `safetensors` shards.
  - Attaches deterministic FP32 rank-32 LoRA adapters (`alpha = 32`, scaling 1.0)
    to every block's attention projections (`attn.{to_q,to_k,to_v,to_out}`) and
    shared expert projections (`ffn.shared_experts.{gate_proj,up_proj,down_proj}`)
    for 672 trainable FP32 tensors (38,141,952 parameters).
  - Runs each global step over `global_batch_size` pre-encoded multi-resolution
    video latents with naive contiguous rank slicing, per-sample forward/backward
    under gradient checkpointing, FP32 weighted flow-matching MSE loss averaged
    globally across `global_batch_size`, explicit FP32 gradient all-reduce,
    global FP32 norm clipping (`max_grad_norm = 1.0`), and one decoupled FP32
    `AdamW` step (`lr = 1e-4`, `betas = (0.9, 0.999)`, `eps = 1e-8`,
    `weight_decay = 0.01`).
  - Strict precision policy: BF16 compute + FP32 router/LoRA master weights,
    FP32 gradients/loss/AdamW moments (no FP8, INT8, or FP16).
"""
from __future__ import annotations

import argparse
from contextlib import ExitStack
import datetime
import json
import os
from pathlib import Path
from typing import Any

from safetensors import safe_open
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F

from diffsynth.diffusion.flow_match import FlowMatchScheduler
from diffsynth.models.lingbot_video_dit import LingBotVideoDiT

from .lingbot_moe_rng import (
    PROBED_MOE_LAYERS,
    TIMESTEP_ID_MAX,
    TIMESTEP_ID_MIN,
    make_layer_proj_matrix,
    make_lora_init_tensors,
    sample_initial_noise,
    sample_timestep_id,
)

LORA_ATTN_ATTRS: tuple[str, ...] = ("to_q", "to_k", "to_v", "to_out")
LORA_SHARED_ATTRS: tuple[str, ...] = ("gate_proj", "up_proj", "down_proj")


class LoRALinear(nn.Module):
    """Frozen bfloat16 linear layer augmented with trainable float32 LoRA factors."""

    def __init__(self, base: nn.Linear, r: int = 32, alpha: float = 32.0, prefix: str = "", seed: int = 42):
        super().__init__()
        self.base = base
        self.base.weight.requires_grad_(False)
        if self.base.bias is not None:
            self.base.bias.requires_grad_(False)
        self.r = int(r)
        self.alpha = float(alpha)
        self.scaling = self.alpha / float(self.r)
        dev = base.weight.device
        a_init = make_lora_init_tensors(f"{prefix}.lora_A", (self.r, base.in_features), seed)
        b_init = make_lora_init_tensors(f"{prefix}.lora_B", (base.out_features, self.r), seed)
        self.lora_A = nn.Parameter(a_init.to(device=dev, dtype=torch.float32))
        self.lora_B = nn.Parameter(b_init.to(device=dev, dtype=torch.float32))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        x_bf = x.to(torch.bfloat16)
        delta = F.linear(F.linear(x_bf, self.lora_A.to(torch.bfloat16)), self.lora_B.to(torch.bfloat16))
        return out + (delta * self.scaling).to(out.dtype)


def build_dit_config(transformer_dir: Path) -> dict[str, Any]:
    raw = json.loads((transformer_dir / "config.json").read_text(encoding="utf-8"))
    return {
        "patch_size": tuple(raw["patch_size"]),
        "in_channels": int(raw["in_channels"]),
        "out_channels": int(raw["out_channels"]),
        "hidden_size": int(raw["hidden_size"]),
        "num_attention_heads": int(raw["num_attention_heads"]),
        "depth": int(raw["depth"]),
        "intermediate_size": int(raw["intermediate_size"]),
        "text_dim": int(raw["text_dim"]),
        "freq_dim": int(raw["freq_dim"]),
        "norm_eps": float(raw["norm_eps"]),
        "rope_theta": float(raw["rope_theta"]),
        "axes_dims": tuple(raw["axes_dims"]),
        "axes_lens": tuple(raw["axes_lens"]),
        "qkv_bias": bool(raw["qkv_bias"]),
        "out_bias": bool(raw["out_bias"]),
        "patch_embed_bias": bool(raw["patch_embed_bias"]),
        "timestep_mlp_bias": bool(raw["timestep_mlp_bias"]),
        "num_experts": int(raw["num_experts"]),
        "num_experts_per_tok": int(raw["num_experts_per_tok"]),
        "moe_intermediate_size": int(raw["moe_intermediate_size"]),
        "decoder_sparse_step": int(raw["decoder_sparse_step"]),
        "mlp_only_layers": tuple(raw["mlp_only_layers"]),
        "n_shared_experts": raw["n_shared_experts"],
        "score_func": str(raw["score_func"]),
        "norm_topk_prob": bool(raw["norm_topk_prob"]),
        "n_group": raw["n_group"],
        "topk_group": raw["topk_group"],
        "routed_scaling_factor": float(raw["routed_scaling_factor"]),
    }


def load_base_lingbot_dit(model_dir: Path, device: torch.device, dtype: torch.dtype = torch.bfloat16) -> LingBotVideoDiT:
    """Instantiate `LingBotVideoDiT` on `meta` and stream all sharded safetensors straight onto `device`."""
    tdir = model_dir / "transformer"
    cfg = build_dit_config(tdir)
    index = json.loads((tdir / "diffusion_pytorch_model.safetensors.index.json").read_text(encoding="utf-8"))
    weight_map: dict[str, str] = index["weight_map"]
    by_shard: dict[str, list[str]] = {}
    for key, shard in weight_map.items():
        by_shard.setdefault(shard, []).append(key)

    with torch.device("meta"):
        dit = LingBotVideoDiT(**cfg)

    sd: dict[str, torch.Tensor] = {}
    dev_str = str(device)
    for shard in sorted(by_shard.keys()):
        if not isinstance(shard, str) or Path(shard).name != shard or not shard.endswith(".safetensors"):
            raise RuntimeError(f"Unsafe shard filename in transformer index: {shard!r}")
        shard_path = tdir / shard
        if not shard_path.is_file() or shard_path.is_symlink():
            raise RuntimeError(f"Missing or symlinked transformer shard: {shard_path}")
        with safe_open(str(shard_path), framework="pt", device=dev_str) as fh:
            for key in by_shard[shard]:
                t = fh.get_tensor(key)
                if t.dtype not in (torch.bfloat16, torch.float32):
                    raise RuntimeError(f"Unexpected checkpoint tensor dtype for {key}: {t.dtype}")
                if t.dtype != dtype:
                    t = t.to(dtype=dtype)
                sd[key] = t
    missing, unexpected = dit.load_state_dict(sd, strict=True, assign=True)
    if missing or unexpected:
        raise RuntimeError(f"LingBotVideoDiT state_dict mismatch: missing={missing[:5]}, unexpected={unexpected[:5]}")
    del sd
    for p in dit.parameters():
        p.requires_grad_(False)
    dit.eval()
    return dit


def attach_lora_adapters(dit: LingBotVideoDiT, rank: int = 32, alpha: float = 32.0, seed: int = 42) -> list[tuple[str, nn.Parameter]]:
    """Wrap attention and shared-expert linears in every `LingBotVideoBlock` with FP32 `LoRALinear`."""
    trainable: list[tuple[str, nn.Parameter]] = []
    for i, block in enumerate(dit.blocks):
        for attr in LORA_ATTN_ATTRS:
            base = getattr(block.attn, attr)
            if not isinstance(base, nn.Linear):
                raise TypeError(f"Expected nn.Linear at blocks.{i}.attn.{attr}, got {type(base).__name__}")
            prefix = f"blocks.{i}.attn.{attr}"
            wrapped = LoRALinear(base, r=rank, alpha=alpha, prefix=prefix, seed=seed)
            setattr(block.attn, attr, wrapped)
            trainable.append((f"{prefix}.lora_A", wrapped.lora_A))
            trainable.append((f"{prefix}.lora_B", wrapped.lora_B))
        if block.ffn.shared_experts is None:
            raise RuntimeError(f"Expected shared_experts in blocks.{i}.ffn")
        for attr in LORA_SHARED_ATTRS:
            base = getattr(block.ffn.shared_experts, attr)
            if not isinstance(base, nn.Linear):
                raise TypeError(f"Expected nn.Linear at blocks.{i}.ffn.shared_experts.{attr}, got {type(base).__name__}")
            prefix = f"blocks.{i}.ffn.shared_experts.{attr}"
            wrapped = LoRALinear(base, r=rank, alpha=alpha, prefix=prefix, seed=seed)
            setattr(block.ffn.shared_experts, attr, wrapped)
            trainable.append((f"{prefix}.lora_A", wrapped.lora_A))
            trainable.append((f"{prefix}.lora_B", wrapped.lora_B))
    return trainable


def _init_distributed() -> tuple[int, int, int, torch.device, bool]:
    if dist.is_initialized():
        rank = dist.get_rank()
        world_size = dist.get_world_size()
        local_rank = int(os.environ.get("LOCAL_RANK", str(rank)))
    else:
        rank = int(os.environ.get("RANK", "0"))
        world_size = int(os.environ.get("WORLD_SIZE", "1"))
        local_rank = int(os.environ.get("LOCAL_RANK", "0"))
        if world_size > 1:
            torch.cuda.set_device(local_rank)
            dist.init_process_group(
                backend="nccl",
                device_id=torch.device("cuda", local_rank),
                timeout=datetime.timedelta(seconds=300),
            )
    torch.cuda.set_device(local_rank)
    device = torch.device("cuda", local_rank)
    return rank, world_size, local_rank, device, world_size > 1


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model-dir", type=Path, required=True)
    p.add_argument("--data-meta", type=Path, required=True)
    p.add_argument("--num-steps", type=int, default=2)
    p.add_argument("--global-batch-size", type=int, default=8)
    p.add_argument("--lora-rank", type=int, default=32)
    p.add_argument("--lora-alpha", type=float, default=32.0)
    p.add_argument("--learning-rate", type=float, default=1e-4)
    p.add_argument("--adam-beta1", type=float, default=0.9)
    p.add_argument("--adam-beta2", type=float, default=0.999)
    p.add_argument("--adam-eps", type=float, default=1e-8)
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--max-grad-norm", type=float, default=1.0)
    p.add_argument("--timestep-id-min", type=int, default=TIMESTEP_ID_MIN)
    p.add_argument("--timestep-id-max", type=int, default=TIMESTEP_ID_MAX)
    p.add_argument("--use-gradient-checkpointing", action="store_true", default=False)
    p.add_argument("--no-gradient-checkpointing", dest="use_gradient_checkpointing", action="store_false")
    p.add_argument("--allow-tf32", action="store_true", default=False)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--deterministic", action="store_true", default=False)
    return p


class _NoOpHooks:
    def should_audit_step(self, step: int) -> bool:
        return False

    def should_use_fixture(self) -> bool:
        return False

    def load_fixture_init_lora(self) -> dict[str, torch.Tensor]:
        return {}

    def on_init_complete(self, **kwargs: Any) -> None:
        pass

    def on_step_start(self, step: int, **kwargs: Any) -> None:
        pass

    def on_step_end(self, step: int, **kwargs: Any) -> None:
        pass

    def on_run_complete(self, **kwargs: Any) -> None:
        pass


def main(args: argparse.Namespace, bench_hooks: Any = None) -> dict[str, Any]:
    hooks = bench_hooks if bench_hooks is not None else _NoOpHooks()
    rank, world_size, _local_rank, device, is_dist = _init_distributed()

    if args.deterministic:
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        torch.use_deterministic_algorithms(True, warn_only=True)
    else:
        allow_tf32 = bool(args.allow_tf32)
        torch.backends.cuda.matmul.allow_tf32 = allow_tf32
        torch.backends.cudnn.allow_tf32 = allow_tf32

    torch.manual_seed(int(args.seed))
    torch.cuda.manual_seed(int(args.seed))

    dit = load_base_lingbot_dit(Path(args.model_dir), device=device, dtype=torch.bfloat16)
    named_trainable = attach_lora_adapters(dit, rank=int(args.lora_rank), alpha=float(args.lora_alpha), seed=int(args.seed))
    param_by_name = dict(named_trainable)

    if hooks.should_use_fixture():
        init_override = hooks.load_fixture_init_lora()
        if set(init_override.keys()) != set(param_by_name.keys()):
            raise RuntimeError("Fixture init LoRA keys mismatch")
        with torch.no_grad():
            for k, p in param_by_name.items():
                p.copy_(init_override[k].to(device=device, dtype=torch.float32))

    trainable_params = [p for _, p in named_trainable]
    optimizer = torch.optim.AdamW(
        trainable_params,
        lr=float(args.learning_rate),
        betas=(float(args.adam_beta1), float(args.adam_beta2)),
        eps=float(args.adam_eps),
        weight_decay=float(args.weight_decay),
    )

    scheduler = FlowMatchScheduler(template="LingBot-Video")
    scheduler.set_timesteps(1000, training=True)

    meta_path = Path(args.data_meta)
    samples_meta: list[dict[str, Any]] = json.loads(meta_path.read_text(encoding="utf-8"))
    data_dir = meta_path.parent
    gbs = int(args.global_batch_size)
    num_steps = int(args.num_steps)
    if len(samples_meta) < num_steps * gbs:
        raise ValueError(f"Dataset split {meta_path} has {len(samples_meta)} samples, need {num_steps * gbs}")

    # Install lightweight forward hooks used ONLY when recording witnesses on initial forward pass.
    capture_state: dict[str, Any] = {"active": False, "step": 0, "sample_idx": 0, "router": {}, "moe_proj": {}}
    hook_handles = []
    for layer_idx in PROBED_MOE_LAYERS:
        blk = dit.blocks[layer_idx]

        def _make_router_hook(li: int):
            def _hook(_mod, _inp, out):
                if capture_state["active"] and li not in capture_state["router"]:
                    top_idx, top_sc = out
                    # Keep compact witnesses on GPU until on_step_end stops the step clock.
                    capture_state["router"][li] = (
                        top_idx.detach().to(torch.uint8),
                        top_sc.detach().to(torch.bfloat16),
                    )
            return _hook

        def _make_ffn_hook(li: int):
            def _hook(_mod, _inp, out):
                if capture_state["active"] and li not in capture_state["moe_proj"]:
                    flat = out.detach().reshape(-1, out.shape[-1]).to(torch.bfloat16)
                    proj = make_layer_proj_matrix(
                        int(args.seed),
                        capture_state["step"],
                        capture_state["sample_idx"],
                        li,
                        hidden_size=flat.shape[-1],
                    ).to(device=flat.device, dtype=torch.bfloat16)
                    capture_state["moe_proj"][li] = torch.matmul(flat, proj).to(torch.bfloat16)
            return _hook

        hook_handles.append(blk.ffn.router.register_forward_hook(_make_router_hook(layer_idx)))
        hook_handles.append(blk.ffn.register_forward_hook(_make_ffn_hook(layer_idx)))

    hooks.on_init_complete(args=args, model=dit, optimizer=optimizer)

    last_loss = 0.0
    last_grad_norm = 0.0
    try:
        with ExitStack() as stack:
            shard_handles: dict[str, Any] = {}
            for row in samples_meta[: num_steps * gbs]:
                sh = str(row["shard"])
                if sh not in shard_handles:
                    shard_handles[sh] = stack.enter_context(safe_open(str(data_dir / sh), framework="pt", device="cpu"))

            for step in range(num_steps):
                hooks.on_step_start(step, model=dit, optimizer=optimizer)
                audit_this = bool(hooks.should_audit_step(step))
                optimizer.zero_grad(set_to_none=True)

                step_rows = samples_meta[step * gbs : (step + 1) * gbs]
                # Naive contiguous sharding (rank 0 takes long clips, rank 1 takes short clips).
                per_rank = gbs // world_size
                if gbs % world_size != 0:
                    raise ValueError(f"global_batch_size={gbs} must be divisible by world_size={world_size}")
                local_rows = step_rows[rank * per_rank : (rank + 1) * per_rank]

                loss_sum_local = torch.zeros((), device=device, dtype=torch.float32)
                witnesses: list[dict[str, Any]] = []

                for row in local_rows:
                    sid = int(row["sample_idx"])
                    lat_shape = tuple(int(x) for x in row["latent_shape"])
                    fh = shard_handles[str(row["shard"])]
                    clean_lat = fh.get_tensor(row["latent_key"]).unsqueeze(0).to(device=device, dtype=torch.bfloat16)
                    context = fh.get_tensor(row["context_key"]).unsqueeze(0).to(device=device, dtype=torch.bfloat16)
                    t_len = int(context.shape[1])
                    enc_mask = torch.ones((1, t_len), device=device, dtype=torch.long)

                    tid = sample_timestep_id(int(args.seed), step, sid, int(args.timestep_id_min), int(args.timestep_id_max))
                    timestep = scheduler.timesteps[tid : tid + 1].to(dtype=torch.bfloat16, device=device)
                    sigma = float(scheduler.sigmas[tid].item())
                    t_weight = float(scheduler.linear_timesteps_weights[tid].item())

                    noise_cpu = sample_initial_noise(int(args.seed), step, sid, lat_shape)
                    noise = noise_cpu.to(device=device, dtype=torch.bfloat16)
                    noisy_lat = ((1.0 - sigma) * clean_lat + sigma * noise).to(torch.bfloat16)
                    target = (noise - clean_lat).to(torch.bfloat16)

                    if audit_this:
                        capture_state["active"] = True
                        capture_state["step"] = step
                        capture_state["sample_idx"] = sid
                        capture_state["router"] = {}
                        capture_state["moe_proj"] = {}
                    else:
                        capture_state["active"] = False

                    pred = dit(
                        hidden_states=noisy_lat,
                        timestep=timestep,
                        encoder_hidden_states=context,
                        encoder_attention_mask=enc_mask,
                        use_gradient_checkpointing=bool(args.use_gradient_checkpointing),
                    )
                    capture_state["active"] = False

                    sample_mse = F.mse_loss(pred.float(), target.float())
                    sample_loss = sample_mse * t_weight
                    (sample_loss / float(gbs)).backward()
                    loss_sum_local.add_(sample_loss.detach().float())

                    if audit_this:
                        r_idx = {int(li): capture_state["router"][li][0] for li in PROBED_MOE_LAYERS}
                        r_sc = {int(li): capture_state["router"][li][1] for li in PROBED_MOE_LAYERS}
                        m_proj = {int(li): capture_state["moe_proj"][li] for li in PROBED_MOE_LAYERS}
                        witnesses.append({
                            "sample_idx": sid,
                            "num_frames": int(row["num_frames"]),
                            "height": int(row["height"]),
                            "width": int(row["width"]),
                            "text_len": t_len,
                            "timestep_id": tid,
                            "timestep": float(timestep.float().item()),
                            "loss_weight": t_weight,
                            "sample_loss": sample_loss.detach().float(),
                            "initial_noise": noise_cpu,
                            "model_pred": pred.detach().to(torch.bfloat16),
                            "router_top_indices": r_idx,
                            "router_top_scores": r_sc,
                            "moe_out_proj": m_proj,
                        })

                if is_dist:
                    dist.all_reduce(loss_sum_local, op=dist.ReduceOp.SUM)
                    for p in trainable_params:
                        if p.grad is None:
                            p.grad = torch.zeros_like(p, dtype=torch.float32)
                        elif p.grad.dtype != torch.float32:
                            p.grad = p.grad.to(torch.float32)
                        dist.all_reduce(p.grad, op=dist.ReduceOp.SUM)
                else:
                    for p in trainable_params:
                        if p.grad is None:
                            p.grad = torch.zeros_like(p, dtype=torch.float32)

                mean_loss = float((loss_sum_local / float(gbs)).item())
                grad_norm_t = torch.nn.utils.clip_grad_norm_(trainable_params, max_norm=float(args.max_grad_norm))
                grad_norm = float(grad_norm_t.float().item())
                optimizer.step()

                last_loss = mean_loss
                last_grad_norm = grad_norm
                hooks.on_step_end(
                    step,
                    model=dit,
                    optimizer=optimizer,
                    loss=mean_loss,
                    grad_norm=grad_norm,
                    witnesses=witnesses,
                )
    finally:
        for h in hook_handles:
            h.remove()

    hooks.on_run_complete(model=dit, optimizer=optimizer)
    return {"status": "ok", "num_steps": num_steps, "last_loss": last_loss, "last_grad_norm": last_grad_norm}


if __name__ == "__main__":
    parser = build_arg_parser()
    parsed = parser.parse_args()
    main(parsed)
