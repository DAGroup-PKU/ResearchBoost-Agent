"""CPU routing metadata for DeepEP normal dispatch, using physical expert IDs.

The caller maps logical experts to physical slots before computing this layout.
The output counts tokens once per destination rank and once per selected expert.
"""
from dataclasses import dataclass

import torch


@dataclass
class DispatchLayout:
    tokens_per_rank: torch.Tensor
    tokens_per_expert: torch.Tensor
    token_in_rank: torch.Tensor
    tokens_per_node: torch.Tensor


def dispatch_layout(topk_ids, num_experts, rank_to_node):
    ranks = len(rank_to_node)
    if not ranks or num_experts <= 0 or num_experts % ranks:
        raise ValueError("Physical expert slots must divide evenly across EP ranks")
    if topk_ids.device.type != "cpu" or topk_ids.ndim != 2:
        raise ValueError("Routing metadata must be a two-dimensional CPU tensor")
    if topk_ids.dtype not in (torch.int32, torch.int64):
        raise TypeError("Physical expert IDs must be integers")
    if any(node < 0 for node in rank_to_node):
        raise ValueError("Node IDs must be nonnegative")
    ids = topk_ids.to(torch.int64)
    if torch.any((ids < -1) | (ids >= num_experts)):
        raise ValueError("Invalid expert ID")
    tokens, lanes = torch.where(ids >= 0)
    experts = ids[tokens, lanes]
    owners = experts // (num_experts // ranks)
    mask = torch.zeros((len(ids), ranks), dtype=torch.bool)
    mask[tokens, owners] = True
    nodes = sorted(set(rank_to_node))
    node_counts = [mask[:, [r for r, n in enumerate(rank_to_node) if n == node]]
                   .any(dim=1).sum() for node in nodes]
    return DispatchLayout(mask.sum(dim=0, dtype=torch.int32),
                          torch.bincount(experts, minlength=num_experts).to(torch.int32),
                          mask, torch.stack(node_counts).to(torch.int32))
