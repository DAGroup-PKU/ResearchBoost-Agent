"""Rank-local weights and intermediate ranges used by the archived EP4 H3072 kernel."""
from collections import Counter
import os

from sglang_small_moe import ArchivedSmallMoE


def _count(selected):
    if not 1 <= len(selected) <= 8 or any(len(row) != 8 or len(set(row)) != 8 for row in selected):
        raise ValueError("Expected one to eight rows of eight distinct experts")
    counts = Counter(g for row in selected for g in row)
    if min(counts) < 0 or max(counts) >= 256:
        raise ValueError("Expert ID outside EP4 model")
    return counts


def assign_quarters(selected, ring):
    counts = _count(selected)
    shards = [[g for g in sorted(counts) if g//64 == rank] for rank in range(4)]
    delegated = [0]*4
    if ring:
        quarters = [4*len(shard) for shard in shards]
        limit = max(len(counts), max((q+1)//2 for q in quarters),
                    max((q+quarters[(r+1)%4]+2)//3 for r,q in enumerate(quarters)))
        delegated = quarters.copy()
        for _ in range(4):
            for r, q in enumerate(quarters):
                neighbor = (r+1)%4
                delegated[neighbor] = min(delegated[neighbor], delegated[r]+limit-q)
    work = [{} for _ in shards]
    for r, shard in enumerate(shards):
        for index, expert in enumerate(shard):
            split = min(4, max(0, delegated[r] - index*4))
            slot = expert % 64
            if split < 4:
                work[r][slot] = (split, 4, counts[expert])
            if split:
                work[(r-1)%4][64+slot] = (0, split, counts[expert])
    return work


def assign_replicated(selected, split_remainder):
    counts = _count(selected)
    complete = len(counts)//4*4
    work = [{} for _ in range(4)]
    for pos, g in enumerate(sorted(counts)):
        if split_remainder and pos >= complete:
            for rank in range(4):
                work[rank][g] = (rank, rank+1, counts[g])
        else:
            work[pos%4][g] = (0,4,counts[g])
    return work


class ArchivedEP4(ArchivedSmallMoE):
    def __init__(self, source, placements, *, run_isolated=None):
        super().__init__(source, placements)
        self.header = source.with_name("hopper_bf16_moe_smallm.cuh")
        if not self.header.exists() and source.parent.name == "models":
            self.header = source.parents[2] / "kernels/jit/csrc/moe" / self.header.name
        self.run_isolated = run_isolated
        self.policies = {}

    def bind(self, stack, block, layer, rank, logits, calls):
        from unittest.mock import patch
        import torch
        from sglang_route_trace import selected_ids
        owners = self.placements[layer][rank]
        n = len(owners)
        width = block.gate.weight.shape[1]
        primary = [(rank*64+i)%256 for i in range(64)]
        replicas = list(range(256)) if width == 2048 else [(rank*64+i)%256 for i in range(128)]
        if width not in (2048,3072) or list(owners) not in (primary,replicas):
            raise ValueError("Invalid resident expert weight layout for EP4")
        stack.enter_context(patch.object(block.experts.quant_method,"w13_swiglu_interleaved",True,create=True))
        if n != 64:
            suffix = "rep_full" if width == 2048 else "ring2"
            for prefix,weight in (("w13",block.experts.w13_weight),("w2",block.experts.w2_weight)):
                stack.enter_context(patch.object(block.experts,f"_{prefix}_{suffix}",
                                                 weight.new_empty((n,*weight.shape[1:])),create=True))

        def fused(x, router, w13, w2, shared_up, shared_down, gate, start, end=None, *,
                  num_token_non_padded, skip_cast, nvls_direct_push=False):
            replicated = len(w13) == 256
            bounds_match = (start == rank and end is None) if replicated else (start == 64*rank and end == start+64)
            if not bounds_match or len(w13)!=len(w2) or num_token_non_padded is not None or nvls_direct_push:
                raise ValueError("Unsupported EP4 launch")
            ids = selected_ids(logits, layer, len(x), len(router), 8)
            if replicated:
                split = any(os.environ.get(flag) == "1" for flag in
                            ("SGLANG_OPT_SM90_MOE_K34_V12_CPASYNC","SGLANG_OPT_SM90_MOE_REP4_REMSPLIT"))
            if (replicated and split) or len(w13) == 128:
                from ep4_native_policy import NativeEP4Routing
                if replicated not in self.policies:
                    self.policies[replicated] = NativeEP4Routing(
                        self.header, replicated=replicated, run_isolated=self.run_isolated)
                work = self.policies[replicated].assign(tuple(map(tuple, ids)))[rank]
            elif replicated:
                work = assign_replicated(ids,False)[rank]
            else:
                work = assign_quarters(ids,False)[rank]
            variant = ("split" if split else "round_robin") if replicated else ("ring" if len(w13)==128 else "primary")
            if replicated and split and os.environ.get("SGLANG_OPT_SM90_MOE_K34_V12_CPASYNC") != "1":
                variant = "split_remsplit"
            calls.append(("ep4_fused",layer,work))
            calls.append(("ep4_geometry",variant,(width,len(x),tuple(sorted((slot,*v) for slot,v in work.items())))))
            return x.new_empty(x.shape,dtype=torch.float32 if skip_cast else x.dtype)
        kernel = "hopper_bf16_full_moe_ep4_h3072"
        if width == 2048:
            kernel = "hopper_bf16_full_moe_rep4" if n == 256 else "hopper_bf16_full_moe_coop"
        self.install(stack,block,kernel,fused)
