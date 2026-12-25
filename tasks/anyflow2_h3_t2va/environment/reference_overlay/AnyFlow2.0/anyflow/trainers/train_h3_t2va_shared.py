"""Reference baseline: 2-GPU MiniMax-H3 AnyFlow 2.0 data-free T2VA dual-LoRA (r=256).

Implements NVlabs AnyFlow 2.0's `MinMaxH3AnyFlow2Trainer` (data-free bidirectional
audio-video flow-map distributional trajectory distillation) on 2 x H100 80 GiB GPUs
with a single shared frozen 33B `MiniMaxH3AnyFlow2Transformer3DModel` base sharded via
PyTorch FSDP2 (`FULL_SHARD`, BF16 compute with upstream `_keep_in_fp32_modules` kept in
FP32), mathematically equivalent to maintaining separate `transformer`, `teacher`, and
`discriminator` copies of the frozen 33B backbone:

  - Generator (`gen` adapter): FP32 PEFT LoRA (`r=256, alpha=256`, targeting
    `["attn", "ff", "proj_out"]`, 314 linear layers = 628 tensors = 1,390,542,848 params)
    over the frozen 128-basis `Anyflow2CurvatureHead` outputs.
  - Discriminator (`disc` adapter): independent FP32 PEFT LoRA (`r=256, alpha=256`,
    628 tensors = 1,390,542,848 params) sharing the identical frozen base weights and
    frozen repeated 128-basis output heads (`param_names_to_optimize = ["lora_A", "lora_B"]`).
  - Teacher (frozen base): adapters disabled + original single-head frozen FP32
    `teacher_proj_out` and `teacher_audio_proj_out` linear projections.

Iteration order is `D-step -> G-step` (`dm_warmup_iters = 0`,
`discriminator_update_ratio = 1`, `regression_mirror_raw = True`,
`rollout_step_choices = [4]`) so discriminator `lora_B` moves off zero on iteration 0
and the FP64 DMD `distribution_loss` surrogate is strictly non-zero and audited from step 0.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import json
import math
import os
from pathlib import Path
from typing import Any, Iterator

from peft import LoraConfig, get_peft_model
from peft.tuners.tuners_utils import BaseTunerLayer
from safetensors import safe_open
import torch
import torch.distributed as dist
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.fsdp import MixedPrecisionPolicy, fully_shard
from torch.distributed.tensor import Replicate, Shard
import torch.nn as nn
import torch.nn.functional as F

from anyflow.models.transformer_minimax_h3_anyflow2_model import (
    Anyflow2CurvatureHead,
    MiniMaxH3AnyFlow2Transformer3DModel,
)
from anyflow.schedulers.scheduling_h3_flowmap_euler_discrete import H3FlowMapDiscreteScheduler
from anyflow.trainers.h3_anyflow2_rng import (
    cpu_generator,
    make_fixture_nonzero_lora,
    sample_randn,
    sample_uniform_scalar,
)
from anyflow.utils.lora_util import filter_learnable_module
from diffusers.modular_pipelines.minimax_h3.before_denoise import (
    MiniMaxH3PrepareLayoutStep,
    patchify_video_latents,
)
from diffusers.modular_pipelines.minimax_h3.modular_pipeline import audio_latent_num_frames

LORA_TARGETS = ["attn", "ff", "proj_out"]
EXPECTED_LORA_LINEAR_COUNT = 314
EXPECTED_ADAPTER_TENSORS = 628
EXPECTED_ADAPTER_PARAMS = 1_390_542_848
VIDEO_SHIFT = 12.0
AUDIO_SHIFT = 3.0
FINAL_STEP_SIZE_SCALE = 0.5
NUM_HORIZON_BASIS = 128
AUDIO_FPS = 24
AUDIO_CHANNELS = 2
AUDIO_LATENTS_PER_SECOND = 40
ROLLOUT_STEPS = 4


def strip_wrapper_prefix(name: str) -> str:
    for pfx in ("_orig_mod.", "module."):
        while name.startswith(pfx):
            name = name[len(pfx) :]
    return name


def latent_frames_to_num_frames(latent_frames: int, vae_cfg: dict[str, Any]) -> int:
    """Exact upstream `MinMaxH3AnyFlow2Trainer._train_step` frame-count mapping."""
    lf = int(latent_frames)
    if lf == 1:
        return 1
    clip_length = int(vae_cfg["clip_length"])
    token_drop = int(vae_cfg["token_drop"])
    t_factor = 1
    for f in vae_cfg["temporal_downsample_factors"]:
        t_factor *= int(f)
    clip_tokens = (clip_length - 1) // t_factor + 1
    token_overlap = clip_tokens - token_drop
    tokens_chunk_size = clip_tokens
    frame_overlap = (token_overlap - 1) * t_factor + 1
    if lf < token_overlap or (lf - token_overlap) % tokens_chunk_size != 0:
        raise ValueError(
            f"Illegal MiniMax-H3 latent_frames={lf}: expected 1 or {token_overlap} + k*{tokens_chunk_size}"
        )
    return (lf - token_overlap) // tokens_chunk_size * clip_length + frame_overlap


def _copy_full_tensor_into_param(param: torch.Tensor, full_cpu: torch.Tensor) -> None:
    """Copy a full CPU tensor slice matching `param`'s local FSDP2 DTensor placement."""
    if hasattr(param, "_local_tensor") and hasattr(param, "placements"):
        local = param._local_tensor  # type: ignore[attr-defined]
        placements = tuple(param.placements)  # type: ignore[attr-defined]
        if len(placements) != 1:
            raise RuntimeError(f"Expected 1-D DTensor placement, got {placements}")
        pl = placements[0]
        if isinstance(pl, Shard):
            dim = int(pl.dim)
            mesh = param.device_mesh  # type: ignore[attr-defined]
            coord = int(mesh.get_local_rank(0))
            size = int(mesh.size(0))
            dim_len = int(full_cpu.shape[dim])
            chunk = math.ceil(dim_len / size)
            lo = min(coord * chunk, dim_len)
            hi = min(lo + chunk, dim_len)
            slc = full_cpu.narrow(dim, lo, hi - lo)
            if tuple(slc.shape) != tuple(local.shape):
                raise RuntimeError(
                    f"DTensor shard shape mismatch: slice {tuple(slc.shape)} != local {tuple(local.shape)} "
                    f"(global={tuple(full_cpu.shape)}, dim={dim}, coord={coord}/{size})"
                )
            local.copy_(slc.to(device=local.device, dtype=local.dtype))
            return
        if isinstance(pl, Replicate):
            local.copy_(full_cpu.to(device=local.device, dtype=local.dtype))
            return
        raise RuntimeError(f"Unsupported DTensor placement: {pl}")
    param.copy_(full_cpu.to(device=param.device, dtype=param.dtype))


def _read_sliced_from_safetensors(
    shard_fh: Any,
    key: str,
    param: torch.Tensor,
) -> torch.Tensor:
    """Read only the local shard slab of a frozen checkpoint tensor from mmap'd safetensors."""
    t_slice = shard_fh.get_slice(key)
    full_shape = tuple(int(s) for s in t_slice.get_shape())
    if hasattr(param, "_local_tensor") and hasattr(param, "placements"):
        local = param._local_tensor  # type: ignore[attr-defined]
        placements = tuple(param.placements)  # type: ignore[attr-defined]
        if len(placements) == 1 and isinstance(placements[0], Shard):
            dim = int(placements[0].dim)
            mesh = param.device_mesh  # type: ignore[attr-defined]
            coord = int(mesh.get_local_rank(0))
            size = int(mesh.size(0))
            dim_len = full_shape[dim]
            chunk = math.ceil(dim_len / size)
            lo = min(coord * chunk, dim_len)
            hi = min(lo + chunk, dim_len)
            idx = [slice(None)] * len(full_shape)
            idx[dim] = slice(lo, hi)
            arr = t_slice[tuple(idx)]
            if tuple(arr.shape) != tuple(local.shape):
                raise RuntimeError(
                    f"Shard slice shape mismatch for {key}: {tuple(arr.shape)} != {tuple(local.shape)}"
                )
            return arr
    return shard_fh.get_tensor(key)


def _checkpoint_key_for_base_param(norm_name: str) -> tuple[str, int]:
    """Map normalized PEFT+AnyFlow2 parameter name -> `(hf_checkpoint_key, repeat_dim0)`."""
    k = norm_name
    if k.startswith("base_model.model."):
        k = k[len("base_model.model.") :]
    if k == "teacher_proj_out.weight":
        return "proj_out.weight", 1
    if k == "teacher_proj_out.bias":
        return "proj_out.bias", 1
    if k == "teacher_audio_proj_out.weight":
        return "audio_proj_out.weight", 1
    if k == "teacher_audio_proj_out.bias":
        return "audio_proj_out.bias", 1
    k = k.replace(".base_layer.", ".")
    if k == "proj_out.basis_proj.weight":
        return "proj_out.weight", NUM_HORIZON_BASIS
    if k == "proj_out.basis_proj.bias":
        return "proj_out.bias", NUM_HORIZON_BASIS
    if k == "audio_proj_out.basis_proj.weight":
        return "audio_proj_out.weight", NUM_HORIZON_BASIS
    if k == "audio_proj_out.basis_proj.bias":
        return "audio_proj_out.bias", NUM_HORIZON_BASIS
    return k, 1


def _init_lora_local_shard(norm_name: str, param: torch.Tensor, seed: int) -> None:
    """Populate `lora_A` (kaiming_uniform_ on canonical CPU seed) or `lora_B` (zeros)."""
    if ".gen." in norm_name:
        role = "generator"
        canonical = norm_name.replace(".gen.", ".real.")
    elif ".disc." in norm_name:
        role = "fake"
        canonical = norm_name.replace(".disc.", ".real.")
    else:
        raise RuntimeError(f"Unexpected LoRA parameter name: {norm_name}")
    if not canonical.startswith("base_model.model."):
        canonical = f"base_model.model.{canonical}"
    with torch.no_grad():
        if "lora_B" in norm_name:
            if hasattr(param, "_local_tensor"):
                param._local_tensor.zero_()  # type: ignore[attr-defined]
            else:
                param.zero_()
            return
        gen = cpu_generator(seed, "initialization", role, canonical)
        full_buf = torch.empty(tuple(int(s) for s in param.shape), device="cpu", dtype=torch.float32)
        nn.init.kaiming_uniform_(full_buf, a=math.sqrt(5), generator=gen)
        _copy_full_tensor_into_param(param, full_buf)


def load_dual_lora_state_into_model(
    model: nn.Module,
    lora_state: dict[str, torch.Tensor],
    *,
    adapter: str | None = None,
) -> None:
    """Load full CPU FP32 LoRA state dict into the (possibly FSDP2-sharded) model."""
    wanted_tag = f".{adapter}." if adapter is not None else None
    loaded: set[str] = set()
    with torch.no_grad():
        for raw_name, p in model.named_parameters():
            if not p.requires_grad:
                continue
            name = strip_wrapper_prefix(raw_name)
            if wanted_tag is not None and wanted_tag not in name:
                continue
            if name not in lora_state:
                raise RuntimeError(f"Missing LoRA tensor in state dict: {name}")
            src = lora_state[name]
            if tuple(int(s) for s in src.shape) != tuple(int(s) for s in p.shape):
                raise RuntimeError(f"Shape mismatch loading {name}: {tuple(src.shape)} != {tuple(p.shape)}")
            _copy_full_tensor_into_param(p, src.detach().contiguous().cpu().to(torch.float32))
            loaded.add(name)
    expected_keys = {k for k in lora_state.keys() if wanted_tag is None or wanted_tag in k}
    if loaded != expected_keys:
        extra = sorted(expected_keys - loaded)[:5]
        raise RuntimeError(f"Unexpected LoRA tensors in state dict (adapter={adapter}): {extra}")


def collect_adapter_full_state_cpu(model: nn.Module, adapter: str, rank: int) -> dict[str, torch.Tensor]:
    """Gather all FP32 LoRA tensors for `adapter` (`'gen'` or `'disc'`) onto CPU on rank 0."""
    tag = f".{adapter}."
    items = sorted(
        (strip_wrapper_prefix(n), p)
        for n, p in model.named_parameters()
        if p.requires_grad and tag in strip_wrapper_prefix(n)
    )
    out: dict[str, torch.Tensor] = {}
    for name, p in items:
        t = p.full_tensor() if hasattr(p, "full_tensor") else p  # type: ignore[operator]
        if rank == 0:
            out[name] = t.detach().contiguous().cpu().to(torch.float32)
    return out


def build_shared_h3_model(
    model_dir: str | Path,
    *,
    lora_rank: int,
    lora_alpha: float,
    num_horizon_basis: int,
    video_shift: float,
    audio_shift: float,
    enable_gradient_checkpointing: bool,
    seed: int,
    device: torch.device,
    world_size: int,
    attn_backend: str | None = None,
) -> tuple[nn.Module, list[tuple[str, nn.Parameter]], list[tuple[str, nn.Parameter]], list[BaseTunerLayer]]:
    """Construct the FSDP2-sharded single-base dual-LoRA MiniMax-H3 AnyFlow2 model with minimal CPU RAM."""
    model_root = Path(model_dir)
    t_dir = model_root / "transformer"
    tcfg = json.loads((t_dir / "config.json").read_text(encoding="utf-8"))
    tcfg.pop("_class_name", None)
    tcfg.pop("_diffusers_version", None)

    # Materialize tiny non-persistent buffers (e.g., RoPE tables) via a 0-block CPU reference instance.
    ref_rope_cfg = dict(tcfg)
    ref_rope_cfg["num_layers"] = 0
    ref_rope_cfg["num_refiner_layers"] = 0
    with torch.no_grad():
        tiny_cpu = MiniMaxH3AnyFlow2Transformer3DModel(**ref_rope_cfg)
        rope_buffers = {k: v.detach().clone().cpu() for k, v in tiny_cpu.named_buffers()}
        del tiny_cpu

    with torch.device("meta"):
        base_model = MiniMaxH3AnyFlow2Transformer3DModel(**tcfg)
        base_model.teacher_proj_out = nn.Linear(
            base_model.proj_out.in_features,
            base_model.proj_out.out_features,
            bias=base_model.proj_out.bias is not None,
            dtype=torch.float32,
            device="meta",
        )
        base_model.teacher_audio_proj_out = nn.Linear(
            base_model.audio_proj_out.in_features,
            base_model.audio_proj_out.out_features,
            bias=base_model.audio_proj_out.bias is not None,
            dtype=torch.float32,
            device="meta",
        )
        base_model.setup_continuous_basis_model(
            num_horizon_basis=int(num_horizon_basis),
            video_shift=float(video_shift),
            audio_shift=float(audio_shift),
        )

    if attn_backend:
        from anyflow.models import set_model_attention_backend

        set_model_attention_backend(base_model, attn_backend)

    targets = sorted(
        name
        for name in filter_learnable_module(base_model, list(LORA_TARGETS))
        if not name.startswith("teacher_")
    )
    if len(targets) != EXPECTED_LORA_LINEAR_COUNT:
        raise RuntimeError(f"Expected {EXPECTED_LORA_LINEAR_COUNT} LoRA targets, found {len(targets)}")

    lora_cfg = LoraConfig(
        r=int(lora_rank),
        lora_alpha=float(lora_alpha),
        target_modules=targets,
        lora_dropout=0.0,
        bias="none",
    )
    with torch.device("meta"):
        peft_model = get_peft_model(base_model, lora_cfg, adapter_name="gen")
        peft_model.add_adapter("disc", lora_cfg)

    # Set dtypes matching upstream fsdp2_wrap: BF16 dense backbone, FP32 _keep_in_fp32_modules, FP32 LoRA.
    peft_model.to(dtype=torch.bfloat16)
    inner = peft_model.get_base_model()
    fp32_names = set(getattr(inner, "_keep_in_fp32_modules", None) or ()) | {
        "teacher_proj_out",
        "teacher_audio_proj_out",
    }
    fp32_modules: dict[str, nn.Module] = {}
    for name, mod in inner.named_modules():
        if name and (name in fp32_names or name.rsplit(".", 1)[-1] in fp32_names):
            if not any(name.startswith(parent + ".") for parent in fp32_modules):
                mod.to(dtype=torch.float32)
                fp32_modules[name] = mod
    fp32_children = {child for mod in fp32_modules.values() for child in mod.modules()}

    tuner_layers: list[BaseTunerLayer] = []
    for mod in peft_model.modules():
        if isinstance(mod, BaseTunerLayer):
            tuner_layers.append(mod)
            for adapter_name in ("gen", "disc"):
                if adapter_name in mod.lora_A:
                    mod.lora_A[adapter_name].to(dtype=torch.float32)
                if adapter_name in mod.lora_B:
                    mod.lora_B[adapter_name].to(dtype=torch.float32)

    # Freeze entire base + curvature heads; keep BOTH `gen` and `disc` FP32 LoRA trainable permanently
    # so FSDP2 never observes mid-run `requires_grad` mutations when switching active adapter.
    peft_model.requires_grad_(False)
    for raw_name, p in peft_model.named_parameters():
        if ("lora_A" in raw_name or "lora_B" in raw_name) and (".gen." in raw_name or ".disc." in raw_name):
            p.requires_grad_(True)

    if enable_gradient_checkpointing:
        inner.enable_gradient_checkpointing()
        inner._gradient_checkpointing_func = lambda fn, *a, **kw: torch.utils.checkpoint.checkpoint(
            fn, *a, use_reentrant=False, **kw
        )

    # Apply FSDP2 FULL_SHARD across all ranks (fp32 submodules first, then transformer blocks, then root).
    mesh = init_device_mesh("cuda", (world_size,))
    fp32_policy = MixedPrecisionPolicy(
        param_dtype=torch.float32,
        reduce_dtype=torch.float32,
        cast_forward_inputs=False,
    )
    bf16_policy = MixedPrecisionPolicy(
        param_dtype=torch.bfloat16,
        reduce_dtype=torch.float32,
        cast_forward_inputs=False,
    )
    for name in sorted(fp32_modules.keys()):
        mod = fp32_modules[name]
        if next(mod.parameters(), None) is not None:
            fully_shard(mod, mesh=mesh, reshard_after_forward=True, mp_policy=fp32_policy)
    for mod in inner.transformer_blocks:
        if mod not in fp32_children:
            fully_shard(mod, mesh=mesh, reshard_after_forward=True, mp_policy=bf16_policy)
    fully_shard(peft_model, mesh=mesh, reshard_after_forward=True, mp_policy=bf16_policy)

    # Allocate local GPU shard storage and copy sliced weights straight from mmap'd safetensors.
    peft_model.to_empty(device=device)
    with torch.no_grad():
        for bname, buf in inner.named_buffers():
            if bname not in rope_buffers:
                raise RuntimeError(f"Unhandled non-weight buffer after to_empty: {bname}")
            src_b = rope_buffers[bname]
            buf.copy_(src_b.to(device=buf.device, dtype=buf.dtype))

    idx_obj = json.loads((t_dir / "diffusion_pytorch_model.safetensors.index.json").read_text(encoding="utf-8"))
    weight_map: dict[str, str] = idx_obj["weight_map"]
    by_shard: dict[str, list[tuple[str, nn.Parameter, str, int]]] = {}
    lora_items: list[tuple[str, nn.Parameter]] = []

    for raw_name, p in sorted(peft_model.named_parameters(), key=lambda kv: strip_wrapper_prefix(kv[0])):
        norm = strip_wrapper_prefix(raw_name)
        if p.requires_grad:
            lora_items.append((norm, p))
            continue
        hf_key, rep = _checkpoint_key_for_base_param(norm)
        if hf_key not in weight_map:
            raise RuntimeError(f"Model parameter {norm!r} mapped to missing checkpoint key {hf_key!r}")
        by_shard.setdefault(weight_map[hf_key], []).append((norm, p, hf_key, rep))

    loaded_names: set[str] = set()
    with torch.no_grad():
        for shard_name in sorted(by_shard.keys()):
            shard_path = t_dir / shard_name
            with safe_open(str(shard_path), framework="pt", device="cpu") as fh:
                for norm, p, hf_key, rep in by_shard[shard_name]:
                    if rep > 1:
                        base_t = fh.get_tensor(hf_key).to(torch.float32)
                        reps = [rep] + [1] * (base_t.ndim - 1)
                        full_rep = base_t.repeat(*reps)
                        _copy_full_tensor_into_param(p, full_rep)
                    else:
                        slc = _read_sliced_from_safetensors(fh, hf_key, p)
                        target = p._local_tensor if hasattr(p, "_local_tensor") else p  # type: ignore[attr-defined]
                        target.copy_(slc.to(device=target.device, dtype=target.dtype))
                    loaded_names.add(norm)

        for norm, p in lora_items:
            _init_lora_local_shard(norm, p, seed=seed)
            loaded_names.add(norm)

    all_names = {strip_wrapper_prefix(n) for n, _ in peft_model.named_parameters()}
    if loaded_names != all_names:
        raise RuntimeError(f"Uninitialized parameters remain: {sorted(all_names - loaded_names)[:5]}")

    gen_params = sorted([(n, p) for n, p in lora_items if ".gen." in n], key=lambda kv: kv[0])
    disc_params = sorted([(n, p) for n, p in lora_items if ".disc." in n], key=lambda kv: kv[0])
    if len(gen_params) != EXPECTED_ADAPTER_TENSORS or len(disc_params) != EXPECTED_ADAPTER_TENSORS:
        raise RuntimeError(
            f"Unexpected adapter tensor counts: gen={len(gen_params)}, disc={len(disc_params)}"
        )

    return peft_model, gen_params, disc_params, tuner_layers


def _set_active_mode(peft_model: nn.Module, tuner_layers: list[BaseTunerLayer], mode: str) -> None:
    """Switch active role (`'gen'`, `'disc'`, or `'teacher'`) without mutating `requires_grad`."""
    if mode == "teacher":
        for layer in tuner_layers:
            layer._disable_adapters = True
        peft_model.eval()
    elif mode in ("gen", "disc"):
        target = [mode]
        for layer in tuner_layers:
            layer._disable_adapters = False
            layer._active_adapter = target
    else:
        raise ValueError(f"Unknown adapter mode: {mode!r}")


@contextmanager
def _teacher_heads(inner: nn.Module) -> Iterator[None]:
    """Temporarily point `proj_out`/`audio_proj_out` at the frozen single-head teacher layers."""
    orig_v, orig_a = inner.proj_out, inner.audio_proj_out
    inner._modules["proj_out"] = inner.teacher_proj_out
    inner._modules["audio_proj_out"] = inner.teacher_audio_proj_out
    try:
        yield
    finally:
        inner._modules["proj_out"] = orig_v
        inner._modules["audio_proj_out"] = orig_a


def row_timestep_plan(
    layout: dict[str, Any],
    video_timestep: torch.Tensor,
    audio_timestep: torch.Tensor,
    device: torch.device,
    video_r_timestep: torch.Tensor | None = None,
    audio_r_timestep: torch.Tensor | None = None,
    video_query_timesteps: torch.Tensor | None = None,
    audio_query_timesteps: torch.Tensor | None = None,
    video_query_r_timesteps: torch.Tensor | None = None,
    audio_query_r_timesteps: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None, torch.Tensor]:
    """Verbatim upstream `MinMaxH3AnyFlow2Trainer.row_timestep_plan`."""
    video_r_timestep = video_timestep if video_r_timestep is None else video_r_timestep
    audio_r_timestep = audio_timestep if audio_r_timestep is None else audio_r_timestep
    sequence_length = int(layout["position_ids"].shape[0])

    vt = torch.as_tensor(video_timestep, dtype=torch.float32, device=device)
    at = torch.as_tensor(audio_timestep, dtype=torch.float32, device=device)
    vr = torch.as_tensor(video_r_timestep, dtype=torch.float32, device=device)
    ar = torch.as_tensor(audio_r_timestep, dtype=torch.float32, device=device)

    row_t = vt.expand(sequence_length).clone()
    row_r = vr.expand(sequence_length).clone()
    row_t[layout["audio_indices"]] = at
    row_r[layout["audio_indices"]] = ar

    if video_query_timesteps is None:
        unique_pairs, timestep_indices = torch.unique(
            torch.stack((row_t, row_r), dim=-1), sorted=True, return_inverse=True, dim=0
        )
        return unique_pairs[:, 0], unique_pairs[:, 1], None, None, timestep_indices

    vqt = torch.as_tensor(video_query_timesteps, dtype=torch.float32, device=device)
    aqt = torch.as_tensor(audio_query_timesteps, dtype=torch.float32, device=device)
    vqr = torch.as_tensor(video_query_r_timesteps, dtype=torch.float32, device=device)
    aqr = torch.as_tensor(audio_query_r_timesteps, dtype=torch.float32, device=device)

    row_qt = vqt.expand(sequence_length, -1).clone()
    row_qr = vqr.expand(sequence_length, -1).clone()
    row_qt[layout["audio_indices"]] = aqt
    row_qr[layout["audio_indices"]] = aqr

    unique_rows, timestep_indices = torch.unique(
        torch.cat([row_t[:, None], row_r[:, None], row_qt, row_qr], dim=-1),
        sorted=True,
        return_inverse=True,
        dim=0,
    )
    nq = int(row_qt.shape[1])
    return unique_rows[:, 0], unique_rows[:, 1], unique_rows[:, 2 : 2 + nq], unique_rows[:, 2 + nq :], timestep_indices


class SharedH3AnyFlow2Runner:
    """Single-base dual-LoRA runner matching upstream `MinMaxH3AnyFlow2Trainer` math."""

    def __init__(
        self,
        peft_model: nn.Module,
        tuner_layers: list[BaseTunerLayer],
        scheduler: H3FlowMapDiscreteScheduler,
        audio_scheduler: H3FlowMapDiscreteScheduler,
        *,
        latent_shape: tuple[int, int, int, int],
        num_frames: int,
        seed: int,
        device: torch.device,
        trajectory_loss_weight: float = 1.0,
        distribution_loss_weight: float = 2.0,
        audio_loss_weight: float = 1.0,
        regression_mirror_raw: bool = True,
        rollout_steps: int = ROLLOUT_STEPS,
    ) -> None:
        self.model = peft_model
        self.inner = peft_model.get_base_model()
        self.tuner_layers = tuner_layers
        self.scheduler = scheduler
        self.audio_scheduler = audio_scheduler
        self.patch_size = tuple(int(x) for x in self.inner.config.patch_size)
        self.audio_in_channels = int(self.inner.config.audio_in_channels)
        self.audio_channels = AUDIO_CHANNELS
        self.audio_latents_per_second = AUDIO_LATENTS_PER_SECOND
        self.latent_shape = tuple(int(x) for x in latent_shape)
        self.num_frames = int(num_frames)
        self.seed = int(seed)
        self.device = device
        self.trajectory_loss_weight = float(trajectory_loss_weight)
        self.distribution_loss_weight = float(distribution_loss_weight)
        self.audio_loss_weight = float(audio_loss_weight)
        self.regression_mirror_raw = bool(regression_mirror_raw)
        self.rollout_steps = int(rollout_steps)
        self.raw_timesteps = self.scheduler.get_raw_timesteps(self.rollout_steps, device=device)
        # Keyed by role ('fake' | 'generator') -> slot (int in 0..gbs-1).
        self.rollout_states: dict[str, dict[int, dict[str, Any]]] = {"fake": {}, "generator": {}}

    def build_condition(self, sample: dict[str, Any]) -> tuple[dict[str, Any], tuple[int, int], tuple[int, int]]:
        prompt_embeds = sample["prompt_embeds"].to(device=self.device, dtype=torch.bfloat16)
        if prompt_embeds.ndim == 2:
            prompt_embeds = prompt_embeds.unsqueeze(0)
        text_token_tags_cpu = sample["text_token_tags"].detach().to(device="cpu", dtype=torch.long)
        _, num_lf, lh, lw = self.latent_shape
        num_audio_latents = int(
            audio_latent_num_frames(self.num_frames, fps=AUDIO_FPS, latents_per_second=self.audio_latents_per_second)
        )
        pos_ids, tok_tags, v_idx, a_idx, t_idx, n_cond_v, n_cond_a = (
            MiniMaxH3PrepareLayoutStep.build_packed_sequence(
                text_token_tags_cpu,
                num_lf,
                lh,
                lw,
                num_audio_latents,
                self.patch_size,
                self.audio_channels,
                2,
                0,
            )
        )
        dummy_latents = torch.empty((1, *self.latent_shape), device="meta", dtype=torch.float32)
        v_shape = tuple(int(s) for s in patchify_video_latents(dummy_latents, self.patch_size).shape)
        a_shape = (num_audio_latents * self.audio_channels, self.audio_in_channels)
        cond = {
            "sample_idx": int(sample["sample_idx"]),
            "text_len": int(text_token_tags_cpu.shape[0]),
            "num_frames": self.num_frames,
            "prompt_embeds": prompt_embeds,
            "text_token_tags": text_token_tags_cpu.to(self.device),
            "position_ids": pos_ids.to(self.device),
            "token_tags": tok_tags.to(self.device),
            "video_indices": v_idx.to(self.device),
            "audio_indices": a_idx.to(self.device),
            "text_indices": t_idx.to(self.device),
            "num_condition_video_rows": int(n_cond_v),
            "num_condition_audio_rows": int(n_cond_a),
            "num_audio_latents": num_audio_latents,
        }
        return cond, v_shape, a_shape

    def predict_velocity(
        self,
        mode: str,
        training: bool,
        video_rows: torch.Tensor,
        audio_rows: torch.Tensor,
        condition: dict[str, Any],
        video_timestep: torch.Tensor,
        audio_timestep: torch.Tensor,
        video_r_timestep: torch.Tensor | None = None,
        audio_r_timestep: torch.Tensor | None = None,
        video_query_timesteps: torch.Tensor | None = None,
        audio_query_timesteps: torch.Tensor | None = None,
        video_query_r_timesteps: torch.Tensor | None = None,
        audio_query_r_timesteps: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        ut, ur, uqt, uqr, t_idx = row_timestep_plan(
            condition,
            video_timestep,
            audio_timestep,
            self.device,
            video_r_timestep=video_r_timestep,
            audio_r_timestep=audio_r_timestep,
            video_query_timesteps=video_query_timesteps,
            audio_query_timesteps=audio_query_timesteps,
            video_query_r_timesteps=video_query_r_timesteps,
            audio_query_r_timesteps=audio_query_r_timesteps,
        )
        mt = self.scheduler.convert_h3_timesteps(ut)
        mr = self.scheduler.convert_h3_timesteps(ur)
        mqt = self.scheduler.convert_h3_timesteps(uqt) if uqt is not None else None
        mqr = self.scheduler.convert_h3_timesteps(uqr) if uqr is not None else None
        kwargs: dict[str, Any] = {
            "hidden_states": video_rows[None],
            "audio_hidden_states": audio_rows[None],
            "encoder_hidden_states": condition["prompt_embeds"],
            "timestep": mt,
            "timestep_indices": t_idx,
            "token_tags": condition["token_tags"],
            "position_ids": condition["position_ids"],
            "video_indices": condition["video_indices"],
            "audio_indices": condition["audio_indices"],
            "text_indices": condition["text_indices"],
            "return_dict": False,
        }
        if video_r_timestep is not None or audio_r_timestep is not None:
            kwargs["r_timestep"] = mr
        if mqt is not None:
            kwargs["r_timestep"] = mr
            kwargs["query_timesteps"] = mqt
            kwargs["query_r_timesteps"] = mqr

        _set_active_mode(self.model, self.tuner_layers, mode)
        if mode == "teacher":
            with _teacher_heads(self.inner):
                return self.model(**kwargs)
        self.model.train(training)
        return self.model(**kwargs)

    def construct_state(self, step: int, role: str, slot: int, sample: dict[str, Any]) -> dict[str, Any]:
        step_idx = int(step) % self.rollout_steps
        carry = self.rollout_states[role].get(int(slot))
        if carry is None or step_idx == 0:
            cond, v_shape, a_shape = self.build_condition(sample)
            sid = cond["sample_idx"]
            video_rows = sample_randn(
                v_shape,
                device=self.device,
                dtype=torch.float32,
                seed=self.seed,
                parts=("step", step, role, f"slot{slot}", f"s{sid}", "initial_noise", "video"),
            )
            audio_rows = sample_randn(
                a_shape,
                device=self.device,
                dtype=torch.float32,
                seed=self.seed,
                parts=("step", step, role, f"slot{slot}", f"s{sid}", "initial_noise", "audio"),
            )
        else:
            if int(carry["step_idx"]) != step_idx:
                raise RuntimeError(
                    f"Rollout carry step_idx mismatch for ({role}, slot={slot}): {carry['step_idx']} != {step_idx}"
                )
            video_rows = carry["video_rows"].detach().to(device=self.device, dtype=torch.float32)
            audio_rows = carry["audio_rows"].detach().to(device=self.device, dtype=torch.float32)
            cond = carry["condition"]
        return {
            "step": int(step),
            "slot": int(slot),
            "role": role,
            "step_idx": step_idx,
            "r_step_idx": (step_idx + 1) % self.rollout_steps,
            "t": self.raw_timesteps[step_idx],
            "r": self.raw_timesteps[step_idx + 1],
            "video_rows": video_rows,
            "audio_rows": audio_rows,
            "condition": cond,
        }

    def compute_student_curve(self, state: dict[str, Any], *, train_generator: bool) -> tuple[dict[str, Any], dict[str, Any]]:
        video_rows = state["video_rows"].detach()
        audio_rows = state["audio_rows"].detach()
        cond = state["condition"]
        t, r = state["t"], state["r"]
        u_q = sample_uniform_scalar(
            device=self.device,
            seed=self.seed,
            parts=("step", state["step"], state["role"], f"slot{state['slot']}", f"s{cond['sample_idx']}", "query"),
        )
        q = (r + u_q * (t - r)).clamp(min=torch.nextafter(r, t), max=torch.nextafter(t, r))
        vt, vq, vr = [self.scheduler.apply_shift(v) for v in (t, q, r)]
        at, aq, ar = [self.audio_scheduler.apply_shift(v) for v in (t, q, r)]
        vq = vq.clamp(min=vr, max=vt)
        aq = aq.clamp(min=ar, max=at)
        v_dtq, v_dtr = vt - vq, vt - vr
        a_dtq, a_dtr = at - aq, at - ar

        vqt = torch.stack([vt, vt, vq])
        vqr = torch.stack([vr, vq, vq])
        aqt = torch.stack([at, at, aq])
        aqr = torch.stack([ar, aq, aq])
        mirror_reg = bool(train_generator and self.regression_mirror_raw)
        mirror_vt = mirror_at = None
        if mirror_reg:
            mq = (t + r - q).clamp(min=torch.nextafter(r, t), max=torch.nextafter(t, r))
            mirror_vt = self.scheduler.apply_shift(mq).clamp(min=vr, max=vt)
            mirror_at = self.audio_scheduler.apply_shift(mq).clamp(min=ar, max=at)
            vqt = torch.cat([vqt, torch.stack([vt, mirror_vt])])
            vqr = torch.cat([vqr, mirror_vt.expand(2)])
            aqt = torch.cat([aqt, torch.stack([at, mirror_at])])
            aqr = torch.cat([aqr, mirror_at.expand(2)])

        with torch.set_grad_enabled(train_generator):
            vp, ap = self.predict_velocity(
                "gen",
                train_generator,
                video_rows,
                audio_rows,
                cond,
                vt,
                at,
                vr,
                ar,
                video_query_timesteps=vqt,
                audio_query_timesteps=aqt,
                video_query_r_timesteps=vqr,
                audio_query_r_timesteps=aqr,
            )
        vp, ap = vp[0], ap[0]
        v_to_r, a_to_r = vp[0], ap[0]
        v_to_q, a_to_q = vp[1], ap[1]
        v_q_pred, a_q_pred = vp[2], ap[2]
        with torch.set_grad_enabled(train_generator):
            q_v_rows = video_rows.float() + v_dtq.float() * v_to_q.float()
            q_a_rows = audio_rows.float() + a_dtq.float() * a_to_q.float()
        curve: dict[str, Any] = {
            "raw_timestep": q,
            "video_rows": q_v_rows,
            "audio_rows": q_a_rows,
            "video_velocity": v_q_pred.float(),
            "audio_velocity": a_q_pred.float(),
            "video_to_q": v_to_q.detach().float(),
            "audio_to_q": a_to_q.detach().float(),
            "video_timestep": vq,
            "audio_timestep": aq,
        }
        if mirror_reg:
            assert mirror_vt is not None and mirror_at is not None
            with torch.no_grad():
                mv_rows = video_rows.float() + (vt - mirror_vt).float() * vp[3].float()
                ma_rows = audio_rows.float() + (at - mirror_at).float() * ap[3].float()
            curve["mirror"] = {
                "video_rows": mv_rows,
                "audio_rows": ma_rows,
                "video_velocity": vp[4].float(),
                "audio_velocity": ap[4].float(),
                "video_timestep": mirror_vt,
                "audio_timestep": mirror_at,
            }
        distill_state = {
            "video_pred": v_to_r.detach().float(),
            "audio_pred": a_to_r.detach().float(),
            "video_delta": v_dtr.detach().float(),
            "audio_delta": a_dtr.detach().float(),
        }
        with torch.set_grad_enabled(train_generator):
            curve["video_clean"] = curve["video_rows"] + curve["video_timestep"].float() * v_to_q.float()
            curve["audio_clean"] = curve["audio_rows"] + curve["audio_timestep"].float() * a_to_q.float()
        return curve, distill_state

    @torch.no_grad()
    def prepare_distribution_inputs(self, state: dict[str, Any], curve: dict[str, Any]) -> dict[str, Any]:
        lower, upper = state["r"], state["t"]
        cond = state["condition"]
        u_tau = sample_uniform_scalar(
            device=self.device,
            seed=self.seed,
            parts=(
                "step",
                state["step"],
                state["role"],
                f"slot{state['slot']}",
                f"s{cond['sample_idx']}",
                "distribution_time",
            ),
        )
        tau = (lower + u_tau * (upper - lower)).clamp(
            min=torch.nextafter(lower, upper), max=torch.nextafter(upper, lower)
        )
        inputs: dict[str, Any] = {"raw_timestep": tau}
        for name, sched in (("video", self.scheduler), ("audio", self.audio_scheduler)):
            start, end = sched.apply_shift(upper), sched.apply_shift(lower)
            ts = sched.apply_shift(tau).clamp(min=torch.nextafter(end, start), max=torch.nextafter(start, end))
            clean = curve[f"{name}_clean"].detach()
            noise = sample_randn(
                tuple(int(s) for s in clean.shape),
                device=self.device,
                dtype=torch.float32,
                seed=self.seed,
                parts=(
                    "step",
                    state["step"],
                    state["role"],
                    f"slot{state['slot']}",
                    f"s{cond['sample_idx']}",
                    "distribution_noise",
                    name,
                ),
            )
            inputs[f"{name}_rows"] = sched.scale_local_noise(clean, torch.zeros_like(ts), ts, noise)
            inputs[f"{name}_timestep"] = ts
            inputs[f"{name}_noise"] = noise
            inputs[f"{name}_query_r_timestep"] = curve[f"{name}_timestep"].detach()
        return inputs

    def predict_fake_velocity(
        self, state: dict[str, Any], inputs: dict[str, Any], *, training: bool
    ) -> tuple[torch.Tensor, torch.Tensor]:
        vt = self.scheduler.apply_shift(state["t"])
        at = self.audio_scheduler.apply_shift(state["t"])
        zero = torch.zeros_like(inputs["raw_timestep"])
        v, a = self.predict_velocity(
            "disc",
            training,
            inputs["video_rows"],
            inputs["audio_rows"],
            state["condition"],
            inputs["video_timestep"],
            inputs["audio_timestep"],
            zero,
            zero,
            video_query_timesteps=vt.reshape(-1),
            audio_query_timesteps=at.reshape(-1),
            video_query_r_timesteps=inputs["video_query_r_timestep"].reshape(-1),
            audio_query_r_timesteps=inputs["audio_query_r_timestep"].reshape(-1),
        )
        return v[0, 0].float(), a[0, 0].float()

    @torch.no_grad()
    def predict_teacher_velocity(self, state: dict[str, Any], target: dict[str, Any]) -> tuple[torch.Tensor, torch.Tensor]:
        v, a = self.predict_velocity(
            "teacher",
            False,
            target["video_rows"],
            target["audio_rows"],
            state["condition"],
            target["video_timestep"],
            target["audio_timestep"],
        )
        return v[0].float(), a[0].float()

    def update_rollout_state(self, state: dict[str, Any], distill_state: dict[str, Any]) -> tuple[torch.Tensor, torch.Tensor]:
        v_next = (state["video_rows"].float() + distill_state["video_delta"].float() * distill_state["video_pred"].float()).detach()
        a_next = (state["audio_rows"].float() + distill_state["audio_delta"].float() * distill_state["audio_pred"].float()).detach()
        if state["r_step_idx"] == 0:
            self.rollout_states[state["role"]].pop(state["slot"], None)
        else:
            self.rollout_states[state["role"]][state["slot"]] = {
                "step_idx": int(state["r_step_idx"]),
                "video_rows": v_next,
                "audio_rows": a_next,
                "condition": state["condition"],
            }
        return v_next, a_next

    def run_d_microbatch(
        self,
        step: int,
        slot: int,
        sample: dict[str, Any],
        grad_scale: float,
        *,
        record_witness: bool,
    ) -> tuple[dict[str, torch.Tensor], dict[str, Any] | None]:
        state = self.construct_state(step, "fake", slot, sample)
        curve, distill_state = self.compute_student_curve(state, train_generator=False)
        inputs = self.prepare_distribution_inputs(state, curve)
        v_fake, a_fake = self.predict_fake_velocity(state, inputs, training=True)
        v_target = curve["video_clean"].detach().float() - inputs["video_noise"].detach().float()
        a_target = curve["audio_clean"].detach().float() - inputs["audio_noise"].detach().float()
        v_loss = F.mse_loss(v_fake, v_target)
        a_loss = self.audio_loss_weight * F.mse_loss(a_fake, a_target)
        total = v_loss + a_loss
        _set_active_mode(self.model, self.tuner_layers, "disc")
        self.model.train(True)
        (total * float(grad_scale)).backward()
        v_next, a_next = self.update_rollout_state(state, distill_state)
        metrics = {
            "d_video_fake_loss": v_loss.detach().float(),
            "d_audio_fake_loss": a_loss.detach().float(),
            "d_total_loss": total.detach().float(),
        }
        witness: dict[str, Any] | None = None
        if record_witness:
            cond = state["condition"]
            witness = {
                "slot": int(slot),
                "d_sample_idx": int(cond["sample_idx"]),
                "d_step_idx": int(state["step_idx"]),
                "d_text_len": int(cond["text_len"]),
                "latent_shape": list(self.latent_shape),
                "num_frames": int(self.num_frames),
                "num_audio_latents": int(cond["num_audio_latents"]),
                "d_q": curve["raw_timestep"].detach().float(),
                "d_tau": inputs["raw_timestep"].detach().float(),
                "d_video_fake_loss": v_loss.detach().float(),
                "d_audio_fake_loss": a_loss.detach().float(),
                "d_student_v_to_r": distill_state["video_pred"].detach().float(),
                "d_student_a_to_r": distill_state["audio_pred"].detach().float(),
                "d_fake_v_pred": v_fake.detach().float(),
                "d_fake_a_pred": a_fake.detach().float(),
                "d_carry_v_after": v_next.detach().float(),
                "d_carry_a_after": a_next.detach().float(),
            }
        return metrics, witness

    def run_g_microbatch(
        self,
        step: int,
        slot: int,
        sample: dict[str, Any],
        grad_scale: float,
        *,
        record_witness: bool,
    ) -> tuple[dict[str, torch.Tensor], dict[str, Any] | None]:
        state = self.construct_state(step, "generator", slot, sample)
        curve, distill_state = self.compute_student_curve(state, train_generator=True)
        tv_q, ta_q = self.predict_teacher_velocity(state, curve)
        v_loss_primary = F.mse_loss(curve["video_velocity"], tv_q)
        a_loss_primary = self.audio_loss_weight * F.mse_loss(curve["audio_velocity"], ta_q)
        v_loss = v_loss_primary
        a_loss = a_loss_primary
        tv_mq = ta_mq = None
        v_loss_mirror = torch.zeros((), device=self.device, dtype=torch.float32)
        a_loss_mirror = torch.zeros((), device=self.device, dtype=torch.float32)
        if "mirror" in curve:
            tv_mq, ta_mq = self.predict_teacher_velocity(state, curve["mirror"])
            v_loss_mirror = F.mse_loss(curve["mirror"]["video_velocity"], tv_mq)
            a_loss_mirror = self.audio_loss_weight * F.mse_loss(curve["mirror"]["audio_velocity"], ta_mq)
            v_loss = 0.5 * (v_loss_primary + v_loss_mirror)
            a_loss = 0.5 * (a_loss_primary + a_loss_mirror)
        v_reg = self.trajectory_loss_weight * v_loss
        a_reg = self.trajectory_loss_weight * a_loss
        loss = v_reg + a_reg

        inputs = self.prepare_distribution_inputs(state, curve)
        with torch.no_grad():
            fv_d, fa_d = self.predict_fake_velocity(state, inputs, training=False)
            tv_d, ta_d = self.predict_teacher_velocity(state, inputs)
            grads: list[torch.Tensor] = []
            for name, sched, v_fake, v_real in (
                ("video", self.scheduler, fv_d, tv_d),
                ("audio", self.audio_scheduler, fa_d, ta_d),
            ):
                rows = inputs[f"{name}_rows"]
                ts = inputs[f"{name}_timestep"]
                real_score = sched.velocity_to_score(rows, ts, v_real.float()).float()
                fake_score = sched.velocity_to_score(rows, ts, v_fake.float()).float()
                cond_score = sched.noise_to_score(inputs[f"{name}_noise"], torch.zeros_like(ts), ts).float()
                normalizer = (cond_score - real_score).abs().mean().clamp_min(1e-6)
                grads.append(torch.nan_to_num((fake_score - real_score) / normalizer))

        d_v_loss = (
            0.5
            * self.distribution_loss_weight
            * F.mse_loss(curve["video_clean"].double(), (curve["video_clean"].double() - grads[0].double()).detach())
        )
        d_a_loss = (
            0.5
            * self.distribution_loss_weight
            * self.audio_loss_weight
            * F.mse_loss(curve["audio_clean"].double(), (curve["audio_clean"].double() - grads[1].double()).detach())
        )
        loss = loss + d_v_loss + d_a_loss
        _set_active_mode(self.model, self.tuner_layers, "gen")
        self.model.train(True)
        (loss * float(grad_scale)).backward()
        v_next, a_next = self.update_rollout_state(state, distill_state)

        metrics = {
            "g_video_reg_loss": v_reg.detach().float(),
            "g_audio_reg_loss": a_reg.detach().float(),
            "g_video_dist_loss": d_v_loss.detach().float(),
            "g_audio_dist_loss": d_a_loss.detach().float(),
            "g_total_loss": loss.detach().float(),
        }
        witness: dict[str, Any] | None = None
        if record_witness:
            cond = state["condition"]
            witness = {
                "g_sample_idx": int(cond["sample_idx"]),
                "g_step_idx": int(state["step_idx"]),
                "g_text_len": int(cond["text_len"]),
                "g_q": curve["raw_timestep"].detach().float(),
                "g_tau": inputs["raw_timestep"].detach().float(),
                "g_video_reg_loss": v_reg.detach().float(),
                "g_audio_reg_loss": a_reg.detach().float(),
                "g_video_mirror_loss": v_loss_mirror.detach().float(),
                "g_audio_mirror_loss": a_loss_mirror.detach().float(),
                "g_video_dist_loss": d_v_loss.detach().float(),
                "g_audio_dist_loss": d_a_loss.detach().float(),
                "g_student_v_q": curve["video_velocity"].detach().float(),
                "g_student_a_q": curve["audio_velocity"].detach().float(),
                "g_student_v_to_q": curve["video_to_q"].detach().float(),
                "g_student_a_to_q": curve["audio_to_q"].detach().float(),
                "g_teacher_v_q": tv_q.detach().float(),
                "g_teacher_a_q": ta_q.detach().float(),
                "g_fake_v_dist": fv_d.detach().float(),
                "g_fake_a_dist": fa_d.detach().float(),
                "g_teacher_v_dist": tv_d.detach().float(),
                "g_teacher_a_dist": ta_d.detach().float(),
                "g_carry_v_after": v_next.detach().float(),
                "g_carry_a_after": a_next.detach().float(),
            }
            if "mirror" in curve and tv_mq is not None and ta_mq is not None:
                witness["g_student_v_mq"] = curve["mirror"]["video_velocity"].detach().float()
                witness["g_student_a_mq"] = curve["mirror"]["audio_velocity"].detach().float()
                witness["g_teacher_v_mq"] = tv_mq.detach().float()
                witness["g_teacher_a_mq"] = ta_mq.detach().float()
        return metrics, witness


def load_prompt_split(meta_json: str | Path) -> list[dict[str, Any]]:
    meta_path = Path(meta_json)
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    split = str(meta["split"])
    shard_path = meta_path.parent / f"{split}.safetensors"
    out: list[dict[str, Any]] = []
    with safe_open(str(shard_path), framework="pt", device="cpu") as fh:
        for row in meta["samples"]:
            li = int(row["split_index"])
            embeds = fh.get_tensor(f"s{li:02d}_prompt_embeds").contiguous()
            tags = fh.get_tensor(f"s{li:02d}_text_token_tags").contiguous()
            out.append({
                "split_index": li,
                "sample_idx": int(row["global_index"]),
                "num_tokens": int(row["num_tokens"]),
                "prompt_embeds": embeds,
                "text_token_tags": tags,
            })
    return out


def _grad_norm_to_tensor(gn: torch.Tensor) -> torch.Tensor:
    if hasattr(gn, "full_tensor"):
        return gn.full_tensor().detach().float()  # type: ignore[operator]
    return gn.detach().float()


def _clip_grad_norm_fp32(params: list[nn.Parameter], max_norm: float) -> torch.Tensor:
    return torch.nn.utils.clip_grad_norm_(params, max_norm=float(max_norm))


def export_rollout_snapshot(runner: SharedH3AnyFlow2Runner) -> dict[str, dict[int, dict[str, Any]]]:
    snap: dict[str, dict[int, dict[str, Any]]] = {"fake": {}, "generator": {}}
    for role in ("fake", "generator"):
        for slot, entry in runner.rollout_states[role].items():
            snap[role][int(slot)] = {
                "step_idx": int(entry["step_idx"]),
                "sample_idx": int(entry["condition"]["sample_idx"]),
                "video_rows": entry["video_rows"].detach().contiguous().cpu().to(torch.float32),
                "audio_rows": entry["audio_rows"].detach().contiguous().cpu().to(torch.float32),
            }
    return snap


def restore_rollout_snapshot(
    runner: SharedH3AnyFlow2Runner,
    snap: dict[str, dict[int, dict[str, Any]]],
    samples_by_global_idx: dict[int, dict[str, Any]],
) -> None:
    runner.rollout_states = {"fake": {}, "generator": {}}
    for role in ("fake", "generator"):
        for raw_slot, entry in (snap.get(role) or {}).items():
            slot = int(raw_slot)
            sid = int(entry["sample_idx"])
            cond, _, _ = runner.build_condition(samples_by_global_idx[sid])
            runner.rollout_states[role][slot] = {
                "step_idx": int(entry["step_idx"]),
                "video_rows": entry["video_rows"].detach().to(device=runner.device, dtype=torch.float32),
                "audio_rows": entry["audio_rows"].detach().to(device=runner.device, dtype=torch.float32),
                "condition": cond,
            }


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model-dir", type=str, required=True)
    ap.add_argument("--data-json", type=str, required=True)
    ap.add_argument("--num-steps", type=int, default=2)
    ap.add_argument("--global-batch-size", type=int, default=2)
    ap.add_argument("--latent-frames", type=int, default=12)
    ap.add_argument("--latent-height", type=int, default=30)
    ap.add_argument("--latent-width", type=int, default=52)
    ap.add_argument("--lora-rank", type=int, default=256)
    ap.add_argument("--lora-alpha", type=float, default=256.0)
    ap.add_argument("--num-horizon-basis", type=int, default=NUM_HORIZON_BASIS)
    ap.add_argument("--learning-rate-g", type=float, default=5e-5)
    ap.add_argument("--learning-rate-d", type=float, default=5e-5)
    ap.add_argument("--adam-beta1", type=float, default=0.9)
    ap.add_argument("--adam-beta2", type=float, default=0.95)
    ap.add_argument("--adam-eps", type=float, default=1e-8)
    ap.add_argument("--weight-decay", type=float, default=0.0)
    ap.add_argument("--max-grad-norm", type=float, default=10.0)
    ap.add_argument("--trajectory-loss-weight", type=float, default=1.0)
    ap.add_argument("--distribution-loss-weight", type=float, default=2.0)
    ap.add_argument("--audio-loss-weight", type=float, default=1.0)
    ap.add_argument("--rollout-steps", type=int, default=ROLLOUT_STEPS)
    ap.add_argument("--regression-mirror-raw", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--use-gradient-checkpointing", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--allow-tf32", action=argparse.BooleanOptionalAction, default=False)
    ap.add_argument("--attn-backend", type=str, default=None)
    ap.add_argument("--deterministic", action="store_true", default=False)
    ap.add_argument("--seed", type=int, default=42)
    return ap


def main(args: argparse.Namespace, bench_hooks: Any = None) -> None:
    os.environ.setdefault("OMP_NUM_THREADS", "4")
    os.environ.setdefault("MKL_NUM_THREADS", "4")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")
    torch.set_num_threads(4)

    allow_tf32 = bool(args.allow_tf32)
    torch.backends.cuda.matmul.allow_tf32 = allow_tf32
    torch.backends.cudnn.allow_tf32 = allow_tf32
    if bool(args.deterministic):
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        torch.use_deterministic_algorithms(True, warn_only=False)

    rank = int(os.environ.get("RANK", "0"))
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    torch.cuda.set_device(local_rank)
    device = torch.device("cuda", local_rank)

    created_pg = False
    if world_size > 1 and not dist.is_initialized():
        dist.init_process_group(backend="nccl", device_id=device)
        created_pg = True

    try:
        gbs = int(args.global_batch_size)
        if gbs <= 0 or gbs % world_size != 0:
            raise ValueError(f"global_batch_size={gbs} must be a positive multiple of world_size={world_size}")
        per_rank = gbs // world_size

        model_dir = Path(args.model_dir)
        vae_cfg = json.loads((model_dir / "vae/config.json").read_text(encoding="utf-8"))
        num_frames = latent_frames_to_num_frames(int(args.latent_frames), vae_cfg)
        latent_shape = (24, int(args.latent_frames), int(args.latent_height), int(args.latent_width))

        scheduler = H3FlowMapDiscreteScheduler.from_pretrained(
            str(model_dir),
            subfolder="scheduler",
            shift=VIDEO_SHIFT,
            final_step_size_scale=FINAL_STEP_SIZE_SCALE,
            local_files_only=True,
        )
        audio_scheduler = H3FlowMapDiscreteScheduler.from_pretrained(
            str(model_dir),
            subfolder="audio_scheduler",
            shift=AUDIO_SHIFT,
            final_step_size_scale=FINAL_STEP_SIZE_SCALE,
            local_files_only=True,
        )

        peft_model, gen_named, disc_named, tuner_layers = build_shared_h3_model(
            model_dir,
            lora_rank=int(args.lora_rank),
            lora_alpha=float(args.lora_alpha),
            num_horizon_basis=int(args.num_horizon_basis),
            video_shift=VIDEO_SHIFT,
            audio_shift=AUDIO_SHIFT,
            enable_gradient_checkpointing=bool(args.use_gradient_checkpointing),
            seed=int(args.seed),
            device=device,
            world_size=world_size,
            attn_backend=args.attn_backend,
        )

        if bench_hooks is not None and bench_hooks.should_use_fixture():
            fixture_spec = bench_hooks.get_fixture_spec()
            fix_seed = int(fixture_spec["fixture_init_seed"])
            fix_std = float(fixture_spec["fixture_nonzero_b_std"])
            with torch.no_grad():
                for adapter_name, named_list in (("gen", gen_named), ("disc", disc_named)):
                    for norm, p in named_list:
                        if "lora_B" in norm:
                            gen_cpu = cpu_generator(fix_seed, "fixture_lora_B", norm)
                            noise = (
                                torch.randn(tuple(int(s) for s in p.shape), generator=gen_cpu, device="cpu", dtype=torch.float32)
                                * fix_std
                            )
                            _copy_full_tensor_into_param(p, noise)

        gen_params = [p for _, p in gen_named]
        disc_params = [p for _, p in disc_named]
        optimizer_g = torch.optim.AdamW(
            gen_params,
            lr=float(args.learning_rate_g),
            betas=(float(args.adam_beta1), float(args.adam_beta2)),
            eps=float(args.adam_eps),
            weight_decay=float(args.weight_decay),
        )
        optimizer_d = torch.optim.AdamW(
            disc_params,
            lr=float(args.learning_rate_d),
            betas=(float(args.adam_beta1), float(args.adam_beta2)),
            eps=float(args.adam_eps),
            weight_decay=float(args.weight_decay),
        )

        runner = SharedH3AnyFlow2Runner(
            peft_model,
            tuner_layers,
            scheduler,
            audio_scheduler,
            latent_shape=latent_shape,
            num_frames=num_frames,
            seed=int(args.seed),
            device=device,
            trajectory_loss_weight=float(args.trajectory_loss_weight),
            distribution_loss_weight=float(args.distribution_loss_weight),
            audio_loss_weight=float(args.audio_loss_weight),
            regression_mirror_raw=bool(args.regression_mirror_raw),
            rollout_steps=int(args.rollout_steps),
        )

        samples = load_prompt_split(args.data_json)
        needed = int(args.num_steps) * 2 * gbs
        if len(samples) < needed:
            raise ValueError(f"Split {args.data_json} has {len(samples)} samples, need >= {needed}")

        if bench_hooks is not None:
            bench_hooks.on_init_complete(
                args=args,
                model=peft_model,
                optimizer_d=optimizer_d,
                optimizer_g=optimizer_g,
                runner=runner,
            )

        grad_scale = 1.0 / float(per_rank)
        local_slots = list(range(rank * per_rank, (rank + 1) * per_rank))

        for step in range(int(args.num_steps)):
            rec_wit = bool(bench_hooks is not None and bench_hooks.should_audit_step(step))
            if bench_hooks is not None:
                bench_hooks.on_step_start(
                    step,
                    model=peft_model,
                    optimizer_d=optimizer_d,
                    optimizer_g=optimizer_g,
                    runner=runner,
                )

            base_offset = step * 2 * gbs
            d_metrics_sum = torch.zeros(3, device=device, dtype=torch.float32)
            g_metrics_sum = torch.zeros(5, device=device, dtype=torch.float32)
            step_witnesses: dict[int, dict[str, Any]] = {}

            # 1. Discriminator update (D-step) runs first so disc.lora_B moves off zero on step 0.
            optimizer_d.zero_grad(set_to_none=True)
            for idx_in_rank, slot in enumerate(local_slots):
                if hasattr(peft_model, "set_requires_gradient_sync"):
                    peft_model.set_requires_gradient_sync(idx_in_rank == len(local_slots) - 1)
                dm, dw = runner.run_d_microbatch(
                    step, slot, samples[base_offset + slot], grad_scale, record_witness=rec_wit
                )
                d_metrics_sum[0].add_(dm["d_video_fake_loss"])
                d_metrics_sum[1].add_(dm["d_audio_fake_loss"])
                d_metrics_sum[2].add_(dm["d_total_loss"])
                if dw is not None:
                    step_witnesses[slot] = dw
            if hasattr(peft_model, "set_requires_gradient_sync"):
                peft_model.set_requires_gradient_sync(True)
            d_grad_norm_t = _grad_norm_to_tensor(_clip_grad_norm_fp32(disc_params, float(args.max_grad_norm)))
            optimizer_d.step()
            optimizer_d.zero_grad(set_to_none=True)

            # 2. Generator update (G-step) with active trajectory + mirror + FP64 DMD losses.
            optimizer_g.zero_grad(set_to_none=True)
            for idx_in_rank, slot in enumerate(local_slots):
                if hasattr(peft_model, "set_requires_gradient_sync"):
                    peft_model.set_requires_gradient_sync(idx_in_rank == len(local_slots) - 1)
                gm, gw = runner.run_g_microbatch(
                    step, slot, samples[base_offset + gbs + slot], grad_scale, record_witness=rec_wit
                )
                g_metrics_sum[0].add_(gm["g_video_reg_loss"])
                g_metrics_sum[1].add_(gm["g_audio_reg_loss"])
                g_metrics_sum[2].add_(gm["g_video_dist_loss"])
                g_metrics_sum[3].add_(gm["g_audio_dist_loss"])
                g_metrics_sum[4].add_(gm["g_total_loss"])
                if gw is not None:
                    step_witnesses[slot].update(gw)
            if hasattr(peft_model, "set_requires_gradient_sync"):
                peft_model.set_requires_gradient_sync(True)
            g_grad_norm_t = _grad_norm_to_tensor(_clip_grad_norm_fp32(gen_params, float(args.max_grad_norm)))
            optimizer_g.step()
            optimizer_g.zero_grad(set_to_none=True)

            packed_metrics = torch.cat([d_metrics_sum, g_metrics_sum]) / float(per_rank)
            if dist.is_initialized() and world_size > 1:
                dist.all_reduce(packed_metrics, op=dist.ReduceOp.SUM)
                packed_metrics.div_(float(world_size))

            wlist = [step_witnesses[s] for s in sorted(step_witnesses.keys())] if rec_wit else None
            if bench_hooks is not None:
                bench_hooks.on_step_end(
                    step,
                    model=peft_model,
                    optimizer_d=optimizer_d,
                    optimizer_g=optimizer_g,
                    runner=runner,
                    packed_metrics=packed_metrics,
                    d_grad_norm=d_grad_norm_t,
                    g_grad_norm=g_grad_norm_t,
                    witnesses=wlist,
                )
            elif rank == 0:
                mv = packed_metrics.detach().cpu().tolist()
                print(
                    f"[step {step}] d_total={mv[2]:.5f} (v={mv[0]:.5f} a={mv[1]:.5f}) d_gn={d_grad_norm_t.item():.4f} | "
                    f"g_total={mv[7]:.5f} (v_reg={mv[3]:.5f} a_reg={mv[4]:.5f} v_dist={mv[5]:.5e} a_dist={mv[6]:.5e}) "
                    f"g_gn={g_grad_norm_t.item():.4f}",
                    flush=True,
                )

        if bench_hooks is not None:
            bench_hooks.on_run_complete(
                model=peft_model,
                optimizer_d=optimizer_d,
                optimizer_g=optimizer_g,
                runner=runner,
            )
    finally:
        if created_pg and dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main(build_arg_parser().parse_args())
