"""Deterministic logical CPU RNG contract for researchboost/lingbot_video_moe.

All per-sample randomness (flow-matching timestep index and Gaussian noise),
initial rank-32 LoRA weight generation, and per-layer random witness projection
matrices are derived strictly on CPU from integer keys so distribution strategy
(DDP, FSDP2, EP=2, SP=2, packed batching, sample reordering across ranks) never
changes the mathematical training step.
"""
from __future__ import annotations

import hashlib
import math
import torch

PROBED_MOE_LAYERS: tuple[int, ...] = (0, 9, 19, 28, 38, 47)
WITNESS_PROJ_DIM: int = 16
TIMESTEP_ID_MIN: int = 50
TIMESTEP_ID_MAX: int = 950  # exclusive; avoids zero bsmntw weight at extreme sigma endpoints


def derive_seed(tag: str, *ints: int) -> int:
    payload = f"lingbot_video_moe:{tag}:" + ":".join(str(int(v)) for v in ints)
    digest = hashlib.sha256(payload.encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "little") & 0x7FFF_FFFF_FFFF_FFFF


def sample_timestep_id(
    seed: int,
    step: int,
    sample_idx: int,
    t_min: int = TIMESTEP_ID_MIN,
    t_max: int = TIMESTEP_ID_MAX,
) -> int:
    g = torch.Generator(device="cpu").manual_seed(derive_seed("timestep_id", seed, step, sample_idx))
    return int(torch.randint(int(t_min), int(t_max), (1,), generator=g).item())


def sample_initial_noise(
    seed: int,
    step: int,
    sample_idx: int,
    latent_shape: tuple[int, int, int, int],
) -> torch.Tensor:
    """Return `(1, C, T, H, W)` bfloat16 Gaussian noise keyed on `(seed, step, sample_idx)`."""
    c, t, h, w = (int(x) for x in latent_shape)
    g = torch.Generator(device="cpu").manual_seed(derive_seed("noise", seed, step, sample_idx))
    return torch.randn((1, c, t, h, w), generator=g, dtype=torch.float32).to(torch.bfloat16)


def make_lora_init_tensors(
    param_name: str,
    shape: tuple[int, int],
    seed: int,
    *,
    nonzero_b_std: float = 0.0,
) -> torch.Tensor:
    """Deterministic FP32 LoRA init keyed solely on canonical parameter name & seed."""
    rows, cols = int(shape[0]), int(shape[1])
    tag_int = int.from_bytes(hashlib.sha256(param_name.encode("utf-8")).digest()[:8], "little")
    g = torch.Generator(device="cpu").manual_seed(derive_seed("lora_init", seed, tag_int, rows, cols))
    if param_name.endswith(".lora_A"):
        bound = 1.0 / math.sqrt(float(cols))
        return torch.empty((rows, cols), dtype=torch.float32).uniform_(-bound, bound, generator=g)
    if param_name.endswith(".lora_B"):
        if nonzero_b_std > 0.0:
            return torch.randn((rows, cols), generator=g, dtype=torch.float32) * float(nonzero_b_std)
        return torch.zeros((rows, cols), dtype=torch.float32)
    raise ValueError(f"Unexpected LoRA parameter name: {param_name!r}")


def make_layer_proj_matrix(
    seed: int,
    step: int,
    sample_idx: int,
    layer_idx: int,
    hidden_size: int = 2048,
    proj_dim: int = WITNESS_PROJ_DIM,
) -> torch.Tensor:
    """Deterministic `(hidden_size, proj_dim)` bfloat16 Gaussian sketch scaled by `1/sqrt(hidden_size)`."""
    g = torch.Generator(device="cpu").manual_seed(derive_seed("moe_proj", seed, step, sample_idx, layer_idx))
    mat = torch.randn((int(hidden_size), int(proj_dim)), generator=g, dtype=torch.float32)
    mat.mul_(1.0 / math.sqrt(float(hidden_size)))
    return mat.to(torch.bfloat16)
