#!/bin/bash
# Reference oracle optimization for researchboost/flux2_opd (strict bf16 compute + fp32 master/AdamW):
#   1. Balanced token-aware cross-rank partitioning (2 x 1024x1024 + 2 x 512x768 per GPU).
#   2. Single batched online Qwen3-4B text encode per step, stopping immediately after layer 27
#      (skipping unused layers 28..35) and caching the constant empty "" negative prompt embedding.
#   3. Truncating unused student rollout denoising steps strictly past rank-synced slot max(distill_indices).
#   4. Batched positive+negative (B=2) frozen teacher CFG=4.0 forward pass per ODE sub-step.
#   5. Cached 4D text/image positional coordinate IDs per resolution.
#   6. FSDP SHARD_GRAD_OP (reduces all-gather overhead while keeping reduce_dtype=fp32 full fp32
#      gradient accumulation/reduction) + fused fp32 AdamW.
set -euo pipefail

cd /submission/flux2_opd

cat <<'PY' > examples/flux2/model_training/special/opd/train_opd_full.py
"""Optimized 2-GPU FSDP On-Policy Diffusion Distillation (OPD) for FLUX.2-klein-base-4B.

Strict bf16 compute + fp32 master weights + fp32 AdamW optimizer states.
"""
from __future__ import annotations

import argparse
from contextlib import nullcontext
from copy import deepcopy
import functools
import json
import os
from pathlib import Path
import random
from typing import Any

import numpy as np
import torch
import torch.distributed as dist
from torch.distributed.fsdp import (
    FullyShardedDataParallel as FSDP,
    MixedPrecision,
    ShardingStrategy,
)
from torch.distributed.fsdp.wrap import transformer_auto_wrap_policy

from diffsynth.core import ModelConfig
from diffsynth.models.flux2_dit import Flux2SingleTransformerBlock, Flux2TransformerBlock
from diffsynth.pipelines.flux2_image import Flux2ImagePipeline
from examples.flux2.model_training.special.opd.flux2_opd_rng import (
    pack_initial_noise,
    sample_distill_indices,
    sample_initial_noise_4d,
)

os.environ["TOKENIZERS_PARALLELISM"] = "false"

_QWEN3_LAYERS = (9, 18, 27)
_QWEN3_MAX_LAYER = max(_QWEN3_LAYERS)


def parse_float_list(raw: str | list[float] | torch.Tensor) -> torch.Tensor:
    if isinstance(raw, torch.Tensor):
        return raw.detach().cpu().to(dtype=torch.float32)
    if isinstance(raw, (list, tuple)):
        return torch.tensor([float(x) for x in raw], dtype=torch.float32)
    return torch.tensor([float(x.strip()) for x in raw.split(",") if x.strip()], dtype=torch.float32)


def align_sigmas(
    sigmas: torch.Tensor,
    timesteps: torch.Tensor,
    target_sigmas: torch.Tensor,
    target_timesteps: torch.Tensor,
    idx: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    sigma_start = target_sigmas[idx]
    sigma_end = target_sigmas[idx + 1] if idx + 1 < len(target_sigmas) else torch.tensor(0.0, dtype=target_sigmas.dtype)
    aligned_sigmas = [sigma_start]
    aligned_timesteps = [target_timesteps[idx]]
    for i in range(len(sigmas)):
        if sigmas[i] < sigma_start and sigmas[i] > sigma_end:
            aligned_sigmas.append(sigmas[i])
            aligned_timesteps.append(timesteps[i])
        elif sigmas[i] <= sigma_end:
            break
    return torch.stack(aligned_sigmas).to(dtype=torch.float32), torch.stack(aligned_timesteps).to(dtype=torch.float32)


def load_flux2_pipeline_offline(model_dir: Path, device: torch.device) -> Flux2ImagePipeline:
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["DIFFSYNTH_SKIP_DOWNLOAD"] = "True"
    model_configs = [
        ModelConfig(
            path=[
                str(model_dir / "text_encoder/model-00001-of-00002.safetensors"),
                str(model_dir / "text_encoder/model-00002-of-00002.safetensors"),
            ],
            skip_download=True,
        ),
        ModelConfig(
            path=str(model_dir / "transformer/diffusion_pytorch_model.safetensors"),
            skip_download=True,
        ),
    ]
    tokenizer_config = ModelConfig(path=str(model_dir / "tokenizer"), skip_download=True)
    pipe = Flux2ImagePipeline.from_pretrained(
        torch_dtype=torch.bfloat16,
        device="cpu",
        model_configs=model_configs,
        tokenizer_config=tokenizer_config,
    )
    pipe.vae = None
    pipe.text_encoder = None
    pipe.device = device
    pipe.torch_dtype = torch.bfloat16
    pipe.text_encoder_qwen3.requires_grad_(False)
    pipe.text_encoder_qwen3.eval()
    return pipe


@torch.no_grad()
def encode_qwen3_batch_early_exit(
    text_encoder,
    tokenizer,
    prompts: list[str],
    max_seq_len: int,
    device: torch.device,
) -> torch.Tensor:
    """Batch-encode prompts through Qwen3Model layers 0..26 (extracting hidden states 9, 18, 27)."""
    from transformers.masking_utils import create_causal_mask, create_sliding_window_causal_mask

    ids_list = []
    mask_list = []
    for text_raw in prompts:
        messages = [{"role": "user", "content": text_raw}]
        formatted = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
        tok_out = tokenizer(
            formatted, return_tensors="pt", padding="max_length", truncation=True, max_length=max_seq_len
        )
        ids_list.append(tok_out["input_ids"])
        mask_list.append(tok_out["attention_mask"])
    input_ids = torch.cat(ids_list, dim=0).to(device=device, non_blocking=True)
    attention_mask = torch.cat(mask_list, dim=0).to(device=device, non_blocking=True)

    qm = text_encoder.model
    inputs_embeds = qm.embed_tokens(input_ids)
    seq_len = inputs_embeds.shape[1]
    cache_position = torch.arange(seq_len, device=device)
    position_ids = cache_position.unsqueeze(0)
    mask_kwargs = {
        "config": qm.config,
        "input_embeds": inputs_embeds,
        "attention_mask": attention_mask,
        "cache_position": cache_position,
        "past_key_values": None,
        "position_ids": position_ids,
    }
    causal_mask_mapping = {"full_attention": create_causal_mask(**mask_kwargs)}
    if getattr(qm, "has_sliding_layers", False):
        causal_mask_mapping["sliding_attention"] = create_sliding_window_causal_mask(**mask_kwargs)
    position_embeddings = qm.rotary_emb(inputs_embeds, position_ids)

    hidden_states = inputs_embeds
    captured: dict[int, torch.Tensor] = {}
    for layer_idx in range(_QWEN3_MAX_LAYER):
        decoder_layer = qm.layers[layer_idx]
        attn_type = getattr(decoder_layer, "attention_type", "full_attention")
        hidden_states = decoder_layer(
            hidden_states,
            attention_mask=causal_mask_mapping[attn_type],
            position_ids=position_ids,
            past_key_value=None,
            output_attentions=False,
            use_cache=False,
            cache_position=cache_position,
            position_embeddings=position_embeddings,
        )
        if isinstance(hidden_states, tuple):
            hidden_states = hidden_states[0]
        hs_id = layer_idx + 1
        if hs_id in _QWEN3_LAYERS:
            captured[hs_id] = hidden_states

    stacked = torch.stack([captured[k] for k in _QWEN3_LAYERS], dim=1).to(dtype=torch.bfloat16)
    bsz, n_ch, slen, hdim = stacked.shape
    return stacked.permute(0, 2, 1, 3).reshape(bsz, slen, n_ch * hdim).contiguous()


def wrap_student_fsdp(dit: torch.nn.Module, device: torch.device) -> FSDP:
    student_fp32 = dit.to(dtype=torch.float32)
    student_fp32.train()
    student_fp32.requires_grad_(True)
    auto_wrap_policy = functools.partial(
        transformer_auto_wrap_policy,
        transformer_layer_cls={Flux2TransformerBlock, Flux2SingleTransformerBlock},
    )
    mixed_precision = MixedPrecision(
        param_dtype=torch.bfloat16,
        reduce_dtype=torch.float32,
        buffer_dtype=torch.float32,
    )
    return FSDP(
        student_fp32,
        auto_wrap_policy=auto_wrap_policy,
        mixed_precision=mixed_precision,
        sharding_strategy=ShardingStrategy.SHARD_GRAD_OP,
        device_id=device,
        use_orig_params=True,
        limit_all_gathers=True,
    )


def get_step_batch(prompts: list[dict[str, Any]], step: int, global_batch_size: int) -> list[dict[str, Any]]:
    total_steps = len(prompts) // global_batch_size
    start = (step % total_steps) * global_batch_size
    return prompts[start : start + global_batch_size]


def partition_balanced(step_items: list[dict[str, Any]], rank: int, world_size: int) -> list[dict[str, Any]]:
    """Greedy LPT assignment by latent token count * distill work so both GPUs match evenly."""
    ranked = sorted(enumerate(step_items), key=lambda kv: (-(int(kv[1]["height"]) * int(kv[1]["width"])), kv[0]))
    loads = [0] * world_size
    buckets: list[list[dict[str, Any]]] = [[] for _ in range(world_size)]
    for _, item in ranked:
        r_min = min(range(world_size), key=lambda r: (loads[r], r))
        buckets[r_min].append(item)
        loads[r_min] += int(item["height"]) * int(item["width"])
    return buckets[rank]


class _IdsCache:
    def __init__(self, seq_len: int, device: torch.device):
        self.device = device
        self.text_ids = torch.zeros((1, seq_len, 4), dtype=torch.long, device=device)
        self.text_ids[0, :, 3] = torch.arange(seq_len, device=device)
        self._img: dict[tuple[int, int], torch.Tensor] = {}

    def image_ids(self, height: int, width: int) -> torch.Tensor:
        key = (height, width)
        t = self._img.get(key)
        if t is None:
            t = torch.cartesian_prod(
                torch.arange(1),
                torch.arange(height // 16),
                torch.arange(width // 16),
                torch.arange(1),
            ).unsqueeze(0).to(device=self.device)
            self._img[key] = t
        return t


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Optimized 2-GPU FSDP FLUX.2-klein-base-4B OPD")
    p.add_argument("--model_dir", type=str, required=True)
    p.add_argument("--data_json_path", type=str, required=True)
    p.add_argument("--output_dir", type=str, default="/tmp/flux2_opd_out")
    p.add_argument("--max_train_steps", type=int, default=2)
    p.add_argument("--global_batch_size", type=int, default=8)
    p.add_argument("--learning_rate", type=float, default=2e-5)
    p.add_argument("--adam_beta1", type=float, default=0.9)
    p.add_argument("--adam_beta2", type=float, default=0.999)
    p.add_argument("--adam_eps", type=float, default=1e-8)
    p.add_argument("--weight_decay", type=float, default=0.01)
    p.add_argument("--max_grad_norm", type=float, default=1.0)
    p.add_argument("--fsdp_sharding_strategy", type=str, default="full")
    p.add_argument("--use_gradient_checkpointing", action="store_true")
    p.add_argument("--allow_tf32", action="store_true")
    p.add_argument("--deterministic", action="store_true")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--max_sequence_length", type=int, default=512)
    p.add_argument("--embedded_guidance", type=float, default=1.0)
    p.add_argument("--opd_teacher_sigmas", type=str, required=True)
    p.add_argument("--opd_teacher_timesteps", type=str, required=True)
    p.add_argument("--opd_teacher_cfg", type=float, default=4.0)
    p.add_argument("--opd_student_sigmas", type=str, required=True)
    p.add_argument("--opd_student_timesteps", type=str, required=True)
    p.add_argument("--opd_student_cfg", type=float, default=1.0)
    p.add_argument("--opd_num_distill_steps", type=int, default=2)
    p.add_argument("--opd_min_distill_idx", type=int, default=0)
    p.add_argument("--opd_align_at_sigma_zero", action="store_true")
    return p


def _configure_backend(args: argparse.Namespace) -> None:
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    if args.deterministic:
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        torch.use_deterministic_algorithms(True, warn_only=True)
    else:
        torch.backends.cuda.matmul.allow_tf32 = bool(args.allow_tf32)
        torch.backends.cudnn.allow_tf32 = bool(args.allow_tf32)
        torch.backends.cudnn.benchmark = False


def main(args: argparse.Namespace, bench_hooks=None) -> None:
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    torch.cuda.set_device(local_rank)
    device = torch.device("cuda", local_rank)

    created_pg = False
    if world_size > 1 and not dist.is_initialized():
        dist.init_process_group(backend="nccl", device_id=device)
        created_pg = True

    try:
        _configure_backend(args)
        prompts = json.loads(Path(args.data_json_path).read_text(encoding="utf-8"))
        teacher_sigmas = parse_float_list(args.opd_teacher_sigmas)
        teacher_timesteps = parse_float_list(args.opd_teacher_timesteps)
        student_sigmas = parse_float_list(args.opd_student_sigmas)
        student_timesteps = parse_float_list(args.opd_student_timesteps)
        n_student = len(student_sigmas)

        aligned_cache = [
            align_sigmas(teacher_sigmas, teacher_timesteps, student_sigmas, student_timesteps, i)
            for i in range(n_student)
        ]
        student_t_gpu = [student_timesteps[i].unsqueeze(0).to(device=device, dtype=torch.bfloat16) for i in range(n_student)]
        aligned_t2_gpu = [
            [ts[pi].unsqueeze(0).expand(2).to(device=device, dtype=torch.bfloat16) for pi in range(len(ts))]
            for _, ts in aligned_cache
        ]
        guidance_1 = torch.tensor([float(args.embedded_guidance)], device=device, dtype=torch.bfloat16)
        guidance_2 = guidance_1.expand(2)
        ids_cache = _IdsCache(int(args.max_sequence_length), device)

        pipe = load_flux2_pipeline_offline(Path(args.model_dir), device=device)
        text_encoder = pipe.text_encoder_qwen3.to(device=device, dtype=torch.bfloat16)
        dit_teacher = deepcopy(pipe.dit).to(device=device, dtype=torch.bfloat16)
        dit_teacher.requires_grad_(False)
        dit_teacher.eval()
        pipe.dit_teacher = dit_teacher

        student_dit = wrap_student_fsdp(pipe.dit, device=device)
        pipe.dit = student_dit

        optimizer = torch.optim.AdamW(
            student_dit.parameters(),
            lr=args.learning_rate,
            betas=(args.adam_beta1, args.adam_beta2),
            eps=args.adam_eps,
            weight_decay=args.weight_decay,
            fused=True,
        )

        # Constant empty "" negative prompt encoded once (unique positive captions encoded online every step).
        neg_prompt_emb_cached = encode_qwen3_batch_early_exit(
            text_encoder, pipe.tokenizer, [""], int(args.max_sequence_length), device
        )

        if bench_hooks is not None:
            bench_hooks.on_init_complete(
                args=args,
                transformer=student_dit,
                optimizer=optimizer,
                teacher=dit_teacher,
                text_encoder=text_encoder,
            )

        total_pairs = int(args.global_batch_size) * int(args.opd_num_distill_steps)
        pair_loss_scale = float(world_size) / float(total_pairs)
        cfg_scale = float(args.opd_teacher_cfg)
        use_ckpt = bool(args.use_gradient_checkpointing)

        for step in range(int(args.max_train_steps)):
            step_items = get_step_batch(prompts, step, int(args.global_batch_size))
            if bench_hooks is not None:
                bench_hooks.on_step_start(step, transformer=student_dit, optimizer=optimizer)

            optimizer.zero_grad(set_to_none=True)
            local_loss_sum = torch.zeros((), device=device, dtype=torch.float64)
            witnesses: list[dict[str, Any]] = []
            use_fixture = bench_hooks is not None and bench_hooks.should_use_fixture(step)

            if use_fixture:
                fixture_records = bench_hooks.load_step_fixture(step, rank, world_size, device)
                jobs = []
                for rec in fixture_records:
                    jobs.append(rec)
                total_local = sum(len(r["distill_indices"]) for r in jobs)
                done_local = 0
                for rec in jobs:
                    h, w = int(rec["height"]), int(rec["width"])
                    img_ids = ids_cache.image_ids(h, w)
                    pos_emb = rec["prompt_embeds"].to(device=device, dtype=torch.bfloat16)
                    s_outs: list[torch.Tensor] = []
                    for d_pos, idx in enumerate(rec["distill_indices"]):
                        done_local += 1
                        lat = rec["student_latents"][idx : idx + 1].to(device=device, dtype=torch.bfloat16)
                        t_out = rec["teacher_outputs"][d_pos : d_pos + 1].to(device=device, dtype=torch.bfloat16)
                        s_out = student_dit(
                            hidden_states=lat,
                            timestep=student_t_gpu[idx] / 1000.0,
                            guidance=guidance_1,
                            encoder_hidden_states=pos_emb,
                            txt_ids=ids_cache.text_ids,
                            img_ids=img_ids,
                            use_gradient_checkpointing=use_ckpt,
                        )
                        pair_loss = torch.nn.functional.mse_loss(s_out.float(), t_out.float())
                        (pair_loss * pair_loss_scale).backward()
                        local_loss_sum = local_loss_sum + pair_loss.detach().to(torch.float64)
                        s_outs.append(s_out.detach().to(dtype=torch.bfloat16))
                    witnesses.append(
                        {
                            "prompt_idx": int(rec["prompt_idx"]),
                            "prompt": str(rec["prompt"]),
                            "height": h,
                            "width": w,
                            "distill_indices": [int(x) for x in rec["distill_indices"]],
                            "initial_noise": rec["initial_noise"].detach(),
                            "prompt_embeds": pos_emb.detach(),
                            "neg_prompt_embeds": rec["neg_prompt_embeds"].detach(),
                            "student_latents": rec["student_latents"].detach(),
                            "student_rollout_velocities": rec["student_rollout_velocities"].detach(),
                            "teacher_outputs": rec["teacher_outputs"].detach(),
                            "student_outputs": torch.cat(s_outs, dim=0),
                        }
                    )
            else:
                local_items = partition_balanced(step_items, rank, world_size)
                # Online batched Qwen3-4B text encoding once per step (early-exit after layer 27).
                pos_embeds_all = encode_qwen3_batch_early_exit(
                    text_encoder,
                    pipe.tokenizer,
                    [str(it["prompt"]) for it in local_items],
                    int(args.max_sequence_length),
                    device,
                )

                prepared = []
                for li, item in enumerate(local_items):
                    pid = int(item["prompt_idx"])
                    h, w = int(item["height"]), int(item["width"])
                    noise_4d = sample_initial_noise_4d(args.seed, step, pid, h, w, dtype=torch.bfloat16)
                    z0 = pack_initial_noise(noise_4d)
                    d_idx = sample_distill_indices(
                        args.seed, step, pid, n_student, int(args.opd_num_distill_steps), int(args.opd_min_distill_idx)
                    )
                    prepared.append((item, pid, h, w, z0, d_idx, max(d_idx), pos_embeds_all[li : li + 1]))

                # Phase 1: Truncated on-policy student rollouts (rank-synced per slot for lockstep FSDP collectives).
                rollouts = []
                with torch.no_grad():
                    for item, pid, h, w, z0, d_idx, max_idx, pos_emb in prepared:
                        sync_t = torch.tensor([max_idx], device=device, dtype=torch.int64)
                        if dist.is_initialized():
                            dist.all_reduce(sync_t, op=dist.ReduceOp.MAX)
                        slot_max = int(sync_t.item())
                        img_ids = ids_cache.image_ids(h, w)
                        z = z0.to(device=device, dtype=torch.bfloat16)
                        traj = [z]
                        vels = []
                        for k in range(slot_max):
                            v = student_dit(
                                hidden_states=z,
                                timestep=student_t_gpu[k] / 1000.0,
                                guidance=guidance_1,
                                encoder_hidden_states=pos_emb,
                                txt_ids=ids_cache.text_ids,
                                img_ids=img_ids,
                                use_gradient_checkpointing=False,
                            )
                            if k < max_idx:
                                vels.append(v)
                                dsigma = student_sigmas[k + 1] - student_sigmas[k]
                                z = z + v * dsigma
                                traj.append(z)
                        rollouts.append((traj, vels))

                # Phase 2: Batched positive+negative (B=2) frozen teacher CFG=4.0 sub-step rollouts.
                teacher_targets: list[list[torch.Tensor]] = []
                with torch.no_grad():
                    for (item, pid, h, w, z0, d_idx, max_idx, pos_emb), (traj, _) in zip(prepared, rollouts):
                        img_ids = ids_cache.image_ids(h, w)
                        pn_emb = torch.cat([pos_emb, neg_prompt_emb_cached], dim=0)
                        t_list: list[torch.Tensor] = []
                        for idx in d_idx:
                            a_sig, a_ts = aligned_cache[idx]
                            n_sub = len(a_ts)
                            lat0 = traj[idx]
                            sample = lat0
                            last_pred = None
                            t2_list = aligned_t2_gpu[idx]
                            for pi in range(n_sub):
                                out_pn = dit_teacher(
                                    hidden_states=sample.expand(2, -1, -1),
                                    timestep=t2_list[pi] / 1000.0,
                                    guidance=guidance_2,
                                    encoder_hidden_states=pn_emb,
                                    txt_ids=ids_cache.text_ids,
                                    img_ids=img_ids,
                                    use_gradient_checkpointing=False,
                                )
                                pred_pos, pred_neg = out_pn[0:1], out_pn[1:2]
                                pred = pred_neg + cfg_scale * (pred_pos - pred_neg)
                                last_pred = pred
                                s_next = a_sig[pi + 1] if (pi + 1) < n_sub else 0
                                sample = sample + pred * (s_next - a_sig[pi])
                            sigma_end = (
                                student_sigmas[idx + 1]
                                if (idx + 1) < n_student
                                else torch.tensor(0.0, dtype=student_sigmas.dtype)
                            )
                            target_sigma = (
                                torch.tensor(0.0, dtype=student_sigmas.dtype) if args.opd_align_at_sigma_zero else sigma_end
                            )
                            t_out = (sample + target_sigma * last_pred - lat0) / (target_sigma - a_sig[0])
                            t_list.append(t_out.to(dtype=torch.bfloat16))
                        teacher_targets.append(t_list)

                # Phase 3: Student training forward + backward with strict fp32 FSDP gradient accumulation/reduction.
                total_local = sum(len(p[5]) for p in prepared)
                done_local = 0
                for (item, pid, h, w, z0, d_idx, max_idx, pos_emb), (traj, vels), t_list in zip(
                    prepared, rollouts, teacher_targets
                ):
                    img_ids = ids_cache.image_ids(h, w)
                    s_outs = []
                    for d_pos, idx in enumerate(d_idx):
                        done_local += 1
                        s_out = student_dit(
                            hidden_states=traj[idx],
                            timestep=student_t_gpu[idx] / 1000.0,
                            guidance=guidance_1,
                            encoder_hidden_states=pos_emb,
                            txt_ids=ids_cache.text_ids,
                            img_ids=img_ids,
                            use_gradient_checkpointing=use_ckpt,
                        )
                        pair_loss = torch.nn.functional.mse_loss(s_out.float(), t_list[d_pos].float())
                        (pair_loss * pair_loss_scale).backward()
                        local_loss_sum = local_loss_sum + pair_loss.detach().to(torch.float64)
                        s_outs.append(s_out.detach().to(dtype=torch.bfloat16))
                    witnesses.append(
                        {
                            "prompt_idx": pid,
                            "prompt": str(item["prompt"]),
                            "height": h,
                            "width": w,
                            "distill_indices": d_idx,
                            "initial_noise": z0,
                            "prompt_embeds": pos_emb.detach(),
                            "neg_prompt_embeds": neg_prompt_emb_cached.detach(),
                            "student_latents": torch.cat([t.detach().to(dtype=torch.bfloat16) for t in traj], dim=0),
                            "student_rollout_velocities": torch.cat([v.detach().to(dtype=torch.bfloat16) for v in vels], dim=0),
                            "teacher_outputs": torch.cat(t_list, dim=0),
                            "student_outputs": torch.cat(s_outs, dim=0),
                        }
                    )

            grad_norm = float(student_dit.clip_grad_norm_(float(args.max_grad_norm)).item())
            optimizer.step()
            if dist.is_initialized():
                dist.all_reduce(local_loss_sum, op=dist.ReduceOp.SUM)
            mean_loss = float(local_loss_sum.item()) / float(total_pairs)

            if bench_hooks is not None:
                bench_hooks.on_step_end(
                    step,
                    transformer=student_dit,
                    optimizer=optimizer,
                    loss=mean_loss,
                    grad_norm=grad_norm,
                    witnesses=witnesses,
                )

        if bench_hooks is not None:
            bench_hooks.on_run_complete(transformer=student_dit, optimizer=optimizer)
    finally:
        if created_pg and dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main(build_arg_parser().parse_args())
PY

git add -A
git -c user.name="Oracle" -c user.email="oracle@localhost" commit -qm "Oracle: balanced split, batched layer-27 Qwen3, tail rollout truncation, batched CFG=4 teacher, SHARD_GRAD_OP + no_sync + fused AdamW"
