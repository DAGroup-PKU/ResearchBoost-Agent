"""Deterministic logical per-sample RNG for FLUX.2-klein-base-4B OPD.

Every random draw is keyed solely on ``(seed, step, prompt_idx, tag)`` using a
CPU ``torch.Generator`` so initial Gaussian noise and selected distillation
timestep indices are completely invariant to cross-rank sample sharding,
reordering, micro-batching, or dynamic load balancing.
"""
from __future__ import annotations

import hashlib
import torch


def _derive_seed(seed: int, step: int, prompt_idx: int, tag: str) -> int:
    msg = f"flux2_opd:v1:{int(seed)}:{int(step)}:{int(prompt_idx)}:{tag}".encode("utf-8")
    digest = hashlib.sha256(msg).digest()
    return int.from_bytes(digest[:8], byteorder="little", signed=False) & 0x7FFFFFFFFFFFFFFF


def sample_initial_noise_4d(
    seed: int,
    step: int,
    prompt_idx: int,
    height: int,
    width: int,
    latent_channels: int = 128,
    dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    """Return deterministic CPU noise shaped ``(1, C, H//16, W//16)`` matching Flux2Unit_NoiseInitializer."""
    if height % 16 != 0 or width % 16 != 0:
        raise ValueError(f"height and width must be divisible by 16, got ({height}, {width})")
    gen = torch.Generator(device="cpu")
    gen.manual_seed(_derive_seed(seed, step, prompt_idx, "initial_noise"))
    return torch.randn(
        (1, latent_channels, height // 16, width // 16),
        generator=gen,
        device="cpu",
        dtype=dtype,
    )


def pack_initial_noise(noise_4d: torch.Tensor) -> torch.Tensor:
    """Convert ``(1, C, H_lat, W_lat)`` noise into Flux2 sequence layout ``(1, H_lat * W_lat, C)``."""
    b, c, h_lat, w_lat = noise_4d.shape
    return noise_4d.reshape(b, c, h_lat * w_lat).permute(0, 2, 1).contiguous()


def sample_initial_noise(
    seed: int,
    step: int,
    prompt_idx: int,
    height: int,
    width: int,
    latent_channels: int = 128,
    dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    """Return deterministic packed CPU noise shaped ``(1, (H//16)*(W//16), C)``."""
    return pack_initial_noise(
        sample_initial_noise_4d(
            seed=seed,
            step=step,
            prompt_idx=prompt_idx,
            height=height,
            width=width,
            latent_channels=latent_channels,
            dtype=dtype,
        )
    )


def sample_distill_indices(
    seed: int,
    step: int,
    prompt_idx: int,
    num_student_steps: int,
    num_distill_steps: int,
    min_distill_idx: int = 0,
) -> list[int]:
    """Sample ``num_distill_steps`` unique student step indices without replacement."""
    span = int(num_student_steps) - int(min_distill_idx)
    if num_distill_steps <= 0 or num_distill_steps > span:
        raise ValueError(
            f"num_distill_steps={num_distill_steps} out of range for span={span} "
            f"(num_student_steps={num_student_steps}, min_distill_idx={min_distill_idx})"
        )
    gen = torch.Generator(device="cpu")
    gen.manual_seed(_derive_seed(seed, step, prompt_idx, "distill_indices"))
    perm = torch.randperm(span, generator=gen) + int(min_distill_idx)
    return [int(x) for x in perm[:num_distill_steps].tolist()]
