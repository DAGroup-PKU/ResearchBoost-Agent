"""Deterministic CPU-sourced RNG helpers for MiniMax-H3 AnyFlow 2.0 data-free T2VA training.

All random draws are keyed explicitly on `(seed, step, role, slot, sample_idx, stream)`
using SHA-256 -> little-endian 63-bit integer seed and drawn via an explicit CPU
`torch.Generator`. Keying on the logical `(slot, sample_idx)` pair (never CUDA RNG call
order or device state) makes per-sample initial latent noise, query timestamp `q`,
distribution timestamp `tau`, and re-noising Gaussian noise bit-invariant across rank
ownership and CUDA generator implementations (note: moving a sample to a different logical
batch slot changes its derived stream, so keep logical slot indices aligned).
"""
from __future__ import annotations

import hashlib
import math
from typing import Sequence

import torch


def derive_seed(seed: int, *parts: object) -> int:
    """Return a deterministic non-negative 63-bit seed from `(seed, *parts)`."""
    payload = ":".join(str(p) for p in (int(seed), *parts)).encode("utf-8")
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "little") % (1 << 63)


def cpu_generator(seed: int, *parts: object) -> torch.Generator:
    """Construct a fresh CPU `torch.Generator` seeded from `derive_seed(seed, *parts)`."""
    gen = torch.Generator(device="cpu")
    gen.manual_seed(derive_seed(seed, *parts))
    return gen


def sample_randn(
    shape: Sequence[int],
    *,
    device: torch.device,
    dtype: torch.dtype,
    seed: int,
    parts: Sequence[object],
) -> torch.Tensor:
    """Generate a deterministic standard normal tensor on CPU and cast/move to target."""
    gen = cpu_generator(seed, *parts)
    out = torch.randn(tuple(int(s) for s in shape), generator=gen, device="cpu", dtype=torch.float32)
    return out.to(device=device, dtype=dtype, non_blocking=False)


def sample_uniform_scalar(
    *,
    device: torch.device,
    seed: int,
    parts: Sequence[object],
) -> torch.Tensor:
    """Generate a deterministic FP32 scalar uniform sample in `[0, 1)`."""
    gen = cpu_generator(seed, *parts)
    val = torch.rand((), generator=gen, device="cpu", dtype=torch.float32)
    return val.to(device=device, dtype=torch.float32, non_blocking=False)


def initialize_dual_lora(model: torch.nn.Module, seed: int) -> None:
    """Deterministically initialize FP32 PEFT dual adapters (`gen` and `disc`) on CPU.

    Matches upstream `anyflow.utils.random_util.initialize_lora` semantics (`kaiming_uniform_`
    with `a = sqrt(5)` for `lora_A`, exact zeros for `lora_B`), normalizing adapter key names
    to upstream's `.real.weight` under `'generator'` (`gen`) and `'fake'` (`disc`) seed
    namespaces so initialization is independent of module traversal order, device placement,
    and FSDP2 sharding.
    """
    with torch.no_grad():
        for name, param in sorted(model.named_parameters(), key=lambda kv: kv[0]):
            if ".gen." in name:
                role = "generator"
                canonical = name.replace(".gen.", ".real.")
            elif ".disc." in name:
                role = "fake"
                canonical = name.replace(".disc.", ".real.")
            else:
                continue
            for pfx in ("_orig_mod.", "module."):
                while canonical.startswith(pfx):
                    canonical = canonical[len(pfx) :]
            if not canonical.startswith("base_model.model."):
                canonical = f"base_model.model.{canonical}"
            if "lora_A" in name:
                gen = cpu_generator(seed, "initialization", role, canonical)
                buf = torch.empty(tuple(param.shape), device="cpu", dtype=torch.float32)
                torch.nn.init.kaiming_uniform_(buf, a=math.sqrt(5), generator=gen)
                param.copy_(buf.to(device=param.device, dtype=param.dtype))
            elif "lora_B" in name:
                param.zero_()


def make_fixture_nonzero_lora(
    reference_lora_state: dict[str, torch.Tensor],
    *,
    fixture_seed: int,
    b_std: float,
) -> dict[str, torch.Tensor]:
    """Perturb zero-initialized `lora_B` tensors with small deterministic Gaussian noise.

    Ensures held-out fixture evaluation exercises non-zero LoRA residuals for both `gen`
    and `disc` adapters immediately from the forward pass of step 0.
    """
    out: dict[str, torch.Tensor] = {}
    for name in sorted(reference_lora_state.keys()):
        base = reference_lora_state[name].detach().contiguous().cpu().to(torch.float32)
        if "lora_B" in name:
            gen = cpu_generator(fixture_seed, "fixture_lora_B", name)
            noise = torch.randn(tuple(base.shape), generator=gen, device="cpu", dtype=torch.float32) * float(b_std)
            out[name] = (base + noise).contiguous()
        else:
            out[name] = base.clone()
    return out
