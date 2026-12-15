"""Tensor reference for the historical dense, temperature-scaled joint Top-K/Top-P sampler."""
import torch


def joint_sample(logits, temperatures, ks, ps, uniforms):
    scores = logits.float() / temperatures.view(-1, 1)
    probs = scores.softmax(-1)
    sorted_probs = probs.sort(dim=-1, descending=True).values
    k_index = (ks.long() - 1).clamp(0, logits.shape[-1] - 1)
    p_index = (sorted_probs.cumsum(-1) < ps.view(-1, 1)).sum(-1).clamp_max(logits.shape[-1] - 1)
    cutoff = sorted_probs.gather(1, torch.minimum(k_index, p_index)[:, None])
    weights = torch.where(probs >= cutoff, probs, 0.0)
    cumulative = weights.cumsum(-1)
    masses = cumulative[:, -1:] * uniforms.view(-1, 1)
    masses = torch.minimum(masses, torch.nextafter(cumulative[:, -1:], torch.zeros_like(masses)))
    return (cumulative <= masses).sum(-1).int()
