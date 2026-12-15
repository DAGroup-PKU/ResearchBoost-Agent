"""CPU active-expert assignment for the archived EP8 single-backup fused decode kernel."""
from collections import Counter

from sglang_small_moe import ArchivedSmallMoE


def assign(selected, resident):
    """Return physical-slot -> token count on each rank, using the actual loaded labels."""
    if len(resident) != 8:
        raise ValueError("EP8 requires eight sets of local weights")
    count = Counter(g for row in selected for g in row)
    if len(selected) > 8 or any(len(row) != 10 or len(set(row)) != 10 for row in selected):
        raise ValueError("Expected up to eight tokens with ten unique experts each")
    locations = {g: [] for g in count}
    for rank, labels in enumerate(resident):
        for slot, g in enumerate(labels):
            if g in locations:
                locations[g].append((rank, slot))
    load = [0]*8
    assignment = {}
    flexible = []
    for g in sorted(count):
        candidates = sorted(locations[g], key=lambda loc: loc[1] >= 64)
        if not candidates or len(candidates) > 2 or candidates[0][1] >= 64:
            raise ValueError("Expected a primary and at most one loaded backup per active expert")
        if len(candidates) == 1:
            primary, = candidates
            assignment[g] = primary
            load[primary[0]] += 1
        else:
            flexible.append((g, *candidates))
    for g, primary, backup in flexible:
        choice = primary if load[primary[0]] <= load[backup[0]] else backup
        assignment[g] = choice
        load[choice[0]] += 1
    for g, primary, backup in flexible:
        current = assignment[g]
        other = backup if current == primary else primary
        if load[other[0]]+1 < load[current[0]]:
            load[current[0]] -= 1
            load[other[0]] += 1
            assignment[g] = other
    result = [{} for _ in resident]
    for g, (rank,slot) in assignment.items():
        result[rank][slot] = count[g]
    return result




class ArchivedEP8(ArchivedSmallMoE):
    def __init__(self, source, placements, *, run_isolated=None, reference_header=None,
                 header=None, interleaved=None, launch_backend=None, nvls_states=None):
        from ep8_native_policy import NativeEP8Policy
        if run_isolated is not None:
            if reference_header is None or source.read_bytes() != reference_header.with_name("qwen2_moe.py").read_bytes():
                raise ValueError("Isolated EP8 replay needs a matching trusted framework forward")
            source_forward = reference_header.with_name("qwen2_moe.py")
        else:
            source_forward = source
        super().__init__(source_forward, placements)
        self.observe_dispatch = None
        self.interleaved = interleaved
        self.launch_backend = launch_backend
        self.nvls_states = {} if nvls_states is None else nvls_states
        self.policy = NativeEP8Policy(header or source.with_name("hopper_bf16_moe_ep8_h4096.cuh"),
                                      run_isolated=run_isolated, reference_header=reference_header)

    @classmethod
    def from_loader(cls, package, records, *, nvls_states=None):
        if len(records) != 8 or any(len(r["layers"]) != 60 or len(r["w13_interleaved"]) != 60 for r in records):
            raise ValueError("Expected the complete EP8 weight-loader record")
        layouts = list(zip(*(r["w13_interleaved"] for r in records), strict=True))
        if any(type(v) is not bool for layer in layouts for v in layer):
            raise ValueError("Invalid weight layout in loader record")
        from sglang.kernels.ops.moe import hopper_bf16_moe_smallm
        return cls(package / "srt/models/qwen2_moe.py", list(zip(*(r["layers"] for r in records), strict=True)),
                   header=package / "kernels/jit/csrc/moe/hopper_bf16_moe_ep8_h4096.cuh", interleaved=layouts,
                   launch_backend=hopper_bf16_moe_smallm, nvls_states=nvls_states)

    def bind(self, stack, block, layer, rank, logits, calls):
        from unittest.mock import patch
        import torch
        from sglang_route_trace import selected_ids
        residents = self.placements[layer]
        slots = len(residents[rank]) - 64
        if slots < 0:
            raise ValueError("Missing primary expert weights")
        layout = self.interleaved[layer][rank] if self.interleaved is not None else True
        stack.enter_context(patch.object(block.experts.quant_method, "w13_swiglu_interleaved", layout, create=True))
        if slots:
            for key, w in (("_w13_ep8_backup",block.experts.w13_weight),("_w2_ep8_backup",block.experts.w2_weight)):
                stack.enter_context(patch.object(block.experts,key,w.new_empty((slots,*w.shape[1:])),create=True))
        # The vendor import is shared across layers. Bind the layer identity at the
        # model call, so repeated or out-of-order layer execution uses its own map.
        def fused(x, router, w13, w2, shared_up, shared_down, shared_gate, ep_start, ep_end,
                  *, num_token_non_padded, skip_cast, nvls_direct_push, w13_backup, w2_backup):
            if ep_start != rank*64 or ep_end != ep_start+64 or num_token_non_padded is not None:
                raise ValueError("Unsupported EP8 launch arguments")
            if (w13_backup is None) != (slots == 0) or (w2_backup is None) != (slots == 0):
                raise ValueError("Fused launch disagrees with loaded backup weights")
            ids = selected_ids(logits, layer, len(x), len(router), 10)
            counts = self.policy.assign(ids, residents)[rank]
            if self.observe_dispatch is not None:
                to_slot = {residents[rank][slot]: slot for slot in counts}
                self.observe_dispatch(layer, [[to_slot.get(expert, -1) for expert in token] for token in ids])
            if self.launch_backend is not None:
                from sglang_ep8_launch import dispatch
                output, variant = dispatch(self.launch_backend,
                    (x, router, w13, w2, shared_up, shared_down, shared_gate, ep_start, ep_end),
                    dict(skip_cast=skip_cast, nvls_direct_push=nvls_direct_push, w13_backup=w13_backup,
                         w2_backup=w2_backup, num_token_non_padded=num_token_non_padded),
                    self.nvls_states.get(rank))
                calls.append(("ep8_fused", layer, (slots, len(x), counts, variant)))
                return output
            if nvls_direct_push or skip_cast:
                raise ValueError("Historical EP8 handoff requires the submitted launch wrapper")
            calls.append(("ep8_fused", layer, (slots, len(x), counts)))
            return x.new_empty(x.shape, dtype=torch.float32 if skip_cast else x.dtype)
        self.install(stack, block, "hopper_bf16_full_moe_ep8", fused)
