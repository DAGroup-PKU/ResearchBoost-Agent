"""Frozen smooth, Lipschitz-continuous, content-dependent deterministic reward for MiniMax-H3 judge.

Unlike SHA256 hashing of a single pixel (which flips chaotically on 1e-6 BF16 reordering),
this scorer computes a smooth, bounded function of spatial-temporal region means and stds
of the generated video tensor. Equivalent N1/N2 numerical changes (e.g. benign BF16 reduction
or kernel reordering) perturb the score smoothly by O(eps), while corrupted outputs diverge sharply.
"""
from __future__ import annotations

import math
import numpy as np
import torch


def compute_score(solution_image, *_, **__) -> float:
    if isinstance(solution_image, torch.Tensor):
        x = solution_image.detach().to(torch.float32)
    else:
        x = torch.from_numpy(np.asarray(solution_image, dtype=np.float32))
    if x.numel() == 0:
        return 0.0
    if not torch.isfinite(x).all().item():
        return float("nan")
    max_abs = float(x.abs().max().item())
    if max_abs > 2.0:
        x = x / 255.0
    flat = x.reshape(-1)
    chunks = torch.tensor_split(flat, 8)
    means = [float(c.mean().item()) for c in chunks if c.numel() > 0]
    stds = [float(c.std(unbiased=False).item()) for c in chunks if c.numel() > 0]
    w_m = [1.7, -1.3, 2.1, -0.9, 1.5, -1.8, 0.8, -1.1]
    w_s = [2.5, 1.8, -1.2, 2.2, -1.5, 1.9, -0.8, 1.4]
    z = sum(w * m for w, m in zip(w_m, means)) + sum(w * s for w, s in zip(w_s, stds))
    z_clamped = max(-20.0, min(20.0, 2.0 * z))
    return float(0.05 + 0.90 / (1.0 + math.exp(-z_clamped)))
