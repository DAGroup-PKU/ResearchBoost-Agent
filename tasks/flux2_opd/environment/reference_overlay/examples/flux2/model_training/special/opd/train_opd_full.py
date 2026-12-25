"""Reference 2-GPU FSDP On-Policy Diffusion Distillation (OPD) for FLUX.2-klein-base-4B.

Minimally adapted from upstream ``modelscope/DiffSynth-Studio``
``examples/flux2/model_training/special/opd/train_opd_full.py`` (pinned commit
``040ba98b3769726bb0df9f6ad253b901b9362af8``) for deterministic offline 2 x H100
benchmarking with:
  - Strict bf16 compute + fp32 master weights + fp32 AdamW optimizer states.
  - Online frozen Qwen3-4B text encoding of raw prompts + empty negative prompt.
  - Deterministic logical per-sample RNG keyed on ``(seed, step, prompt_idx)``.
  - Frozen judge hooks (``bench_hooks``) owning timing and out-of-clock witnesses.
  - Faithful unoptimized baseline structure (naive strided rank split causing
    heterogeneous 1024x1024 vs 512x768 imbalance, upstream ``deepcopy(inputs)``
    re-running pipeline units per rollout/teacher/student call, full 8-step
    student rollout, serial CFG=4.0 teacher sub-step ODE rollout, FSDP
    FULL_SHARD without ``no_sync()`` accumulation skipping, full gradient
    checkpointing across all dual and single transformer blocks).
"""
from __future__ import annotations

import argparse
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
    """Match upstream OPDTrainingModule.align_sigmas exactly."""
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


def model_fn_teacher(
    pipe: Flux2ImagePipeline,
    cfg_scale: float,
    inputs_shared: dict[str, Any],
    inputs_posi: dict[str, Any],
    inputs_nega: dict[str, Any],
    timestep: torch.Tensor,
) -> torch.Tensor:
    models = {"dit": pipe.dit_teacher}
    return pipe.cfg_guided_model_fn(
        pipe.model_fn,
        cfg_scale,
        inputs_shared,
        inputs_posi,
        inputs_nega,
        **models,
        timestep=timestep,
    )


def model_fn_student(
    pipe: Flux2ImagePipeline,
    cfg_scale: float,
    inputs_shared: dict[str, Any],
    inputs_posi: dict[str, Any],
    inputs_nega: dict[str, Any],
    timestep: torch.Tensor,
) -> torch.Tensor:
    models = {"dit": pipe.dit}
    return pipe.cfg_guided_model_fn(
        pipe.model_fn,
        cfg_scale,
        inputs_shared,
        inputs_posi,
        inputs_nega,
        **models,
        timestep=timestep,
    )


def fetch_trajectory(
    pipe: Flux2ImagePipeline,
    model_fn,
    inputs: tuple[dict[str, Any], dict[str, Any], dict[str, Any]],
    sigmas: torch.Tensor,
    timesteps: torch.Tensor,
    cfg_scale: float,
    latents: torch.Tensor | None = None,
    final_progress_id: int | None = None,
    use_gradient_checkpointing: bool = False,
):
    """Run pipeline units and Euler flow-matching denoising loop (upstream OPD semantics)."""
    inputs_shared, inputs_posi, inputs_nega = inputs
    inputs_shared["cfg_scale"] = cfg_scale
    inputs_shared["use_gradient_checkpointing"] = use_gradient_checkpointing
    for unit in pipe.units:
        inputs_shared, inputs_posi, inputs_nega = pipe.unit_runner(unit, pipe, inputs_shared, inputs_posi, inputs_nega)
    if latents is not None:
        inputs_shared["latents"] = latents
    pipe.scheduler.sigmas = sigmas
    pipe.scheduler.timesteps = timesteps

    trajectory: list[torch.Tensor] = []
    velocities: list[torch.Tensor] = []
    pipe.load_models_to_device(pipe.in_iteration_models)
    noise_pred = None
    for progress_id, timestep in enumerate(pipe.scheduler.timesteps):
        trajectory.append(inputs_shared["latents"])
        t_tensor = timestep.unsqueeze(0).to(dtype=pipe.torch_dtype, device=pipe.device)
        noise_pred = model_fn(pipe, cfg_scale, inputs_shared, inputs_posi, inputs_nega, t_tensor)
        if final_progress_id is not None and progress_id == final_progress_id:
            return trajectory, velocities, noise_pred, (inputs_shared, inputs_posi, inputs_nega)
        velocities.append(noise_pred)
        inputs_shared["latents"] = pipe.step(
            pipe.scheduler,
            progress_id=progress_id,
            noise_pred=noise_pred,
            **inputs_shared,
        )
    trajectory.append(inputs_shared["latents"])
    return trajectory, velocities, noise_pred, (inputs_shared, inputs_posi, inputs_nega)


def build_pipeline_inputs(
    item: dict[str, Any],
    initial_noise_4d: torch.Tensor,
    device: torch.device,
    embedded_guidance: float,
    use_gradient_checkpointing: bool,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    inputs_posi: dict[str, Any] = {"prompt": str(item["prompt"])}
    inputs_nega: dict[str, Any] = {"negative_prompt": ""}
    inputs_shared: dict[str, Any] = {
        "input_image": None,
        "height": int(item["height"]),
        "width": int(item["width"]),
        "initial_noise": initial_noise_4d.to(device=device, dtype=torch.bfloat16),
        "embedded_guidance": float(embedded_guidance),
        "cfg_scale": 1.0,
        "rand_device": device,
        "use_gradient_checkpointing": bool(use_gradient_checkpointing),
        "use_gradient_checkpointing_offload": False,
    }
    return inputs_shared, inputs_posi, inputs_nega


def load_flux2_pipeline_offline(model_dir: Path, device: torch.device) -> Flux2ImagePipeline:
    """Strictly offline load of FLUX.2-klein-base-4B transformer, Qwen3-4B text encoder, and tokenizer."""
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["DIFFSYNTH_SKIP_DOWNLOAD"] = "True"

    te_shards = [
        str(model_dir / "text_encoder/model-00001-of-00002.safetensors"),
        str(model_dir / "text_encoder/model-00002-of-00002.safetensors"),
    ]
    dit_path = str(model_dir / "transformer/diffusion_pytorch_model.safetensors")
    tok_path = str(model_dir / "tokenizer")

    model_configs = [
        ModelConfig(path=te_shards, skip_download=True),
        ModelConfig(path=dit_path, skip_download=True),
    ]
    tokenizer_config = ModelConfig(path=tok_path, skip_download=True)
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
    if pipe.text_encoder_qwen3 is None or pipe.dit is None or pipe.tokenizer is None:
        raise RuntimeError(f"Incomplete FLUX.2-klein-base-4B offline load from {model_dir}")
    pipe.text_encoder_qwen3.requires_grad_(False)
    pipe.text_encoder_qwen3.eval()
    return pipe


def wrap_student_fsdp(dit: torch.nn.Module, strategy_name: str, device: torch.device) -> FSDP:
    strategy_map = {
        "full": ShardingStrategy.FULL_SHARD,
        "shard_grad_op": ShardingStrategy.SHARD_GRAD_OP,
        "no_shard": ShardingStrategy.NO_SHARD,
    }
    if strategy_name not in strategy_map:
        raise ValueError(f"Unsupported fsdp_sharding_strategy: {strategy_name!r}")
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
        sharding_strategy=strategy_map[strategy_name],
        device_id=device,
        use_orig_params=True,
        limit_all_gathers=True,
    )


def get_step_batch(prompts: list[dict[str, Any]], step: int, global_batch_size: int) -> list[dict[str, Any]]:
    total_steps = len(prompts) // global_batch_size
    if total_steps <= 0:
        raise ValueError(f"Dataset has {len(prompts)} prompts < global_batch_size={global_batch_size}")
    s_mod = step % total_steps
    start = s_mod * global_batch_size
    return prompts[start : start + global_batch_size]


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="2-GPU FSDP FLUX.2-klein-base-4B On-Policy Diffusion Distillation")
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


def run_opd_step(
    *,
    step: int,
    pipe: Flux2ImagePipeline,
    student_dit: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    step_items: list[dict[str, Any]],
    teacher_sigmas: torch.Tensor,
    teacher_timesteps: torch.Tensor,
    student_sigmas: torch.Tensor,
    student_timesteps: torch.Tensor,
    args: argparse.Namespace,
    rank: int,
    world_size: int,
    device: torch.device,
    bench_hooks=None,
) -> tuple[float, float, list[dict[str, Any]]]:
    optimizer.zero_grad(set_to_none=True)
    total_pairs = int(args.global_batch_size) * int(args.opd_num_distill_steps)
    # FSDP reduce-scatter averages gradients across world_size ranks.
    pair_loss_scale = float(world_size) / float(total_pairs)
    local_loss_sum = torch.zeros((), device=device, dtype=torch.float64)
    witnesses: list[dict[str, Any]] = []

    use_fixture = bench_hooks is not None and bench_hooks.should_use_fixture(step)
    if use_fixture:
        fixture_records = bench_hooks.load_step_fixture(step, rank, world_size, device)
        for rec in fixture_records:
            prompt_embeds = rec["prompt_embeds"].to(device=device, dtype=torch.bfloat16)
            neg_prompt_embeds = rec["neg_prompt_embeds"].to(device=device, dtype=torch.bfloat16)
            h, w = int(rec["height"]), int(rec["width"])
            text_ids = torch.zeros((1, prompt_embeds.shape[1], 4), dtype=torch.long, device=device)
            text_ids[0, :, 3] = torch.arange(prompt_embeds.shape[1], device=device)
            image_ids = torch.cartesian_prod(
                torch.arange(1),
                torch.arange(h // 16),
                torch.arange(w // 16),
                torch.arange(1),
            ).unsqueeze(0).to(device=device)
            distill_indices = [int(x) for x in rec["distill_indices"]]
            student_latents = rec["student_latents"]
            teacher_outputs = rec["teacher_outputs"]
            student_outputs_list: list[torch.Tensor] = []
            for d_pos, idx in enumerate(distill_indices):
                t_tensor = student_timesteps[idx].unsqueeze(0).to(dtype=torch.bfloat16, device=device)
                latents = student_latents[idx : idx + 1].to(device=device, dtype=torch.bfloat16)
                teacher_out = teacher_outputs[d_pos : d_pos + 1].to(device=device, dtype=torch.bfloat16)
                student_out = pipe.model_fn(
                    dit=student_dit,
                    latents=latents,
                    timestep=t_tensor,
                    embedded_guidance=float(args.embedded_guidance),
                    prompt_embeds=prompt_embeds,
                    text_ids=text_ids,
                    image_ids=image_ids,
                    use_gradient_checkpointing=bool(args.use_gradient_checkpointing),
                    use_gradient_checkpointing_offload=False,
                )
                pair_loss = torch.nn.functional.mse_loss(student_out.float(), teacher_out.float())
                (pair_loss * pair_loss_scale).backward()
                local_loss_sum = local_loss_sum + pair_loss.detach().to(torch.float64)
                student_outputs_list.append(student_out.detach().to(dtype=torch.bfloat16))
            witnesses.append(
                {
                    "prompt_idx": int(rec["prompt_idx"]),
                    "prompt": str(rec["prompt"]),
                    "height": h,
                    "width": w,
                    "distill_indices": distill_indices,
                    "initial_noise": rec["initial_noise"].detach(),
                    "prompt_embeds": prompt_embeds.detach(),
                    "neg_prompt_embeds": neg_prompt_embeds.detach(),
                    "student_latents": student_latents.detach(),
                    "student_rollout_velocities": rec["student_rollout_velocities"].detach(),
                    "teacher_outputs": teacher_outputs.detach(),
                    "student_outputs": torch.cat(student_outputs_list, dim=0),
                }
            )
    else:
        # Naive strided partition: rank 0 gets even indices (1024x1024), rank 1 gets odd indices (512x768).
        local_items = [item for i, item in enumerate(step_items) if i % world_size == rank]
        for item in local_items:
            prompt_idx = int(item["prompt_idx"])
            height = int(item["height"])
            width = int(item["width"])
            noise_4d = sample_initial_noise_4d(
                seed=args.seed,
                step=step,
                prompt_idx=prompt_idx,
                height=height,
                width=width,
                dtype=torch.bfloat16,
            )
            initial_noise_packed = pack_initial_noise(noise_4d)
            distill_indices = sample_distill_indices(
                seed=args.seed,
                step=step,
                prompt_idx=prompt_idx,
                num_student_steps=len(student_sigmas),
                num_distill_steps=int(args.opd_num_distill_steps),
                min_distill_idx=int(args.opd_min_distill_idx),
            )
            max_idx = max(distill_indices)
            inputs = build_pipeline_inputs(
                item=item,
                initial_noise_4d=noise_4d,
                device=device,
                embedded_guidance=float(args.embedded_guidance),
                use_gradient_checkpointing=bool(args.use_gradient_checkpointing),
            )

            # 1. On-policy student trajectory rollout (faithful unoptimized full 8-step pass).
            with torch.no_grad():
                trajectory, velocities, _, (_, roll_posi, _) = fetch_trajectory(
                    pipe,
                    model_fn_student,
                    deepcopy(inputs),
                    student_sigmas,
                    student_timesteps,
                    float(args.opd_student_cfg),
                    use_gradient_checkpointing=False,
                )

            prompt_embeds_witness = roll_posi["prompt_embeds"].detach()
            neg_prompt_embeds_witness = None
            teacher_outputs_list: list[torch.Tensor] = []
            student_outputs_list = []

            # 2. Distill selected student indices against frozen teacher multi-step CFG ODE.
            for idx in distill_indices:
                aligned_sigmas, aligned_timesteps = align_sigmas(
                    teacher_sigmas, teacher_timesteps, student_sigmas, student_timesteps, idx
                )
                latents = trajectory[idx].detach()

                with torch.no_grad():
                    teacher_traj, _, last_model_output, (_, _, teach_nega) = fetch_trajectory(
                        pipe,
                        model_fn_teacher,
                        deepcopy(inputs),
                        aligned_sigmas,
                        aligned_timesteps,
                        float(args.opd_teacher_cfg),
                        latents=latents,
                        use_gradient_checkpointing=False,
                    )
                if neg_prompt_embeds_witness is None:
                    neg_prompt_embeds_witness = teach_nega["prompt_embeds"].detach()

                sigma_end = (
                    student_sigmas[idx + 1]
                    if idx + 1 < len(student_sigmas)
                    else torch.tensor(0.0, dtype=student_sigmas.dtype)
                )
                target_sigma = (
                    torch.tensor(0.0, dtype=student_sigmas.dtype) if args.opd_align_at_sigma_zero else sigma_end
                )
                teacher_output = (
                    teacher_traj[-1] + target_sigma * last_model_output - latents
                ) / (target_sigma - aligned_sigmas[0])
                teacher_output = teacher_output.detach()

                _, _, student_output, _ = fetch_trajectory(
                    pipe,
                    model_fn_student,
                    deepcopy(inputs),
                    aligned_sigmas,
                    aligned_timesteps,
                    float(args.opd_student_cfg),
                    latents=latents,
                    final_progress_id=0,
                    use_gradient_checkpointing=bool(args.use_gradient_checkpointing),
                )

                pair_loss = torch.nn.functional.mse_loss(student_output.float(), teacher_output.float())
                (pair_loss * pair_loss_scale).backward()
                local_loss_sum = local_loss_sum + pair_loss.detach().to(torch.float64)
                teacher_outputs_list.append(teacher_output.to(dtype=torch.bfloat16))
                student_outputs_list.append(student_output.detach().to(dtype=torch.bfloat16))

            witnesses.append(
                {
                    "prompt_idx": prompt_idx,
                    "prompt": str(item["prompt"]),
                    "height": height,
                    "width": width,
                    "distill_indices": distill_indices,
                    "initial_noise": initial_noise_packed,
                    "prompt_embeds": prompt_embeds_witness,
                    "neg_prompt_embeds": neg_prompt_embeds_witness,
                    "student_latents": torch.cat([t.detach().to(dtype=torch.bfloat16) for t in trajectory[: max_idx + 1]], dim=0),
                    "student_rollout_velocities": torch.cat([v.detach().to(dtype=torch.bfloat16) for v in velocities[:max_idx]], dim=0),
                    "teacher_outputs": torch.cat(teacher_outputs_list, dim=0),
                    "student_outputs": torch.cat(student_outputs_list, dim=0),
                }
            )

    if isinstance(student_dit, FSDP):
        grad_norm = float(student_dit.clip_grad_norm_(float(args.max_grad_norm)).item())
    else:
        grad_norm = float(torch.nn.utils.clip_grad_norm_(student_dit.parameters(), float(args.max_grad_norm)).item())

    optimizer.step()

    if dist.is_initialized():
        dist.all_reduce(local_loss_sum, op=dist.ReduceOp.SUM)
    mean_loss = float(local_loss_sum.item()) / float(total_pairs)
    return mean_loss, grad_norm, witnesses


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

        pipe = load_flux2_pipeline_offline(Path(args.model_dir), device=device)
        pipe.text_encoder_qwen3.to(device=device, dtype=torch.bfloat16)
        pipe.dit_teacher = deepcopy(pipe.dit).to(device=device, dtype=torch.bfloat16)
        pipe.dit_teacher.requires_grad_(False)
        pipe.dit_teacher.eval()

        student_dit = wrap_student_fsdp(pipe.dit, args.fsdp_sharding_strategy, device=device)
        pipe.dit = student_dit

        optimizer = torch.optim.AdamW(
            student_dit.parameters(),
            lr=args.learning_rate,
            betas=(args.adam_beta1, args.adam_beta2),
            eps=args.adam_eps,
            weight_decay=args.weight_decay,
        )

        if bench_hooks is not None:
            bench_hooks.on_init_complete(
                args=args,
                transformer=student_dit,
                optimizer=optimizer,
                teacher=pipe.dit_teacher,
                text_encoder=pipe.text_encoder_qwen3,
            )

        for step in range(int(args.max_train_steps)):
            step_items = get_step_batch(prompts, step, int(args.global_batch_size))
            if bench_hooks is not None:
                bench_hooks.on_step_start(step, transformer=student_dit, optimizer=optimizer)

            loss, grad_norm, witnesses = run_opd_step(
                step=step,
                pipe=pipe,
                student_dit=student_dit,
                optimizer=optimizer,
                step_items=step_items,
                teacher_sigmas=teacher_sigmas,
                teacher_timesteps=teacher_timesteps,
                student_sigmas=student_sigmas,
                student_timesteps=student_timesteps,
                args=args,
                rank=rank,
                world_size=world_size,
                device=device,
                bench_hooks=bench_hooks,
            )

            if bench_hooks is not None:
                bench_hooks.on_step_end(
                    step,
                    transformer=student_dit,
                    optimizer=optimizer,
                    loss=loss,
                    grad_norm=grad_norm,
                    witnesses=witnesses,
                )
            elif rank == 0:
                print(f"[step {step}] loss={loss:.6f} grad_norm={grad_norm:.6f}", flush=True)

        if bench_hooks is not None:
            bench_hooks.on_run_complete(transformer=student_dit, optimizer=optimizer)
    finally:
        if created_pg and dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main(build_arg_parser().parse_args())
