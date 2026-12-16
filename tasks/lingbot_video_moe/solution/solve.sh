#!/usr/bin/env bash
# Reference oracle optimization for researchboost/lingbot_video_moe (strict BF16/FP32).
#
# Applies clean, semantics-preserving systems optimizations on branch `opt`:
#   1. Interleaved token-balanced rank sharding (`step_rows[rank::world_size]`:
#      2x 49f + 2x 21f per GPU instead of 4x 49f on rank 0 vs 4x 21f on rank 1).
#   2. Pure-GPU zero-`.item()` `_reorder_tokens`, `_pad_grouped_tokens`, and
#      `_unpad_grouped_tokens` in `LingBotVideoSparseMoeBlock` (eliminates
#      36,864 blocking GPU-CPU synchronizations per microbatch under checkpointing).
#   3. In-place startup fusion of frozen `experts.w1` and `experts.w3` into
#      `experts.w13` (`[E, 2*I, H]`), cutting Hopper `torch._grouped_mm` calls
#      from 3 to 2 per MoE layer with identical frozen parameter count & VRAM.
#   4. Per-sample `time_modulation` and `norm_out_modulation` computed on `(B, D)`
#      and broadcast across sequence length `(B, 1, 6D)` in `LingBotVideoBlock`.
#   5. Fused `F.rms_norm` in `LingBotVideoRMSNorm` and cached 3D RoPE `freqs_cis`
#      keyed on `(text_len, grid_t, grid_h, grid_w, device)` without `.tolist()`.
#   6. Single-buffer flattened FP32 gradient all-reduce and fused FP32 `AdamW`.
set -euo pipefail

REPO="/submission/lingbot_video_moe"
cd "$REPO"

REF_COMMIT="$(cat /opt/researchboost/reference-commit.txt)"
git checkout -B opt "$REF_COMMIT"

/opt/candidate-env/bin/python - <<'PY'
from pathlib import Path

repo = Path("/submission/lingbot_video_moe")

# 1. Patch diffsynth/models/lingbot_video_dit.py
dit_p = repo / "diffsynth/models/lingbot_video_dit.py"
dit = dit_p.read_text(encoding="utf-8")

def replace_once(src: str, old: str, new: str, label: str) -> str:
    cnt = src.count(old)
    if cnt != 1:
        raise RuntimeError(f"Expected 1 occurrence of {label}, found {cnt}")
    return src.replace(old, new, 1)

# 1a. Fused float32 RMSNorm kernel.
dit = replace_once(
    dit,
    """    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        input_dtype = hidden_states.dtype
        hidden_states = hidden_states.to(torch.float32)
        variance = hidden_states.pow(2).mean(-1, keepdim=True)
        hidden_states = hidden_states * torch.rsqrt(variance + self.variance_epsilon)
        return (self.weight * hidden_states).to(input_dtype)""",
    """    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        input_dtype = hidden_states.dtype
        w = self.weight if self.weight.dtype == torch.float32 else self.weight.float()
        out = F.rms_norm(hidden_states.float(), (hidden_states.shape[-1],), w, self.variance_epsilon)
        return out.to(input_dtype)""",
    "LingBotVideoRMSNorm.forward",
)

# 1b. Cached 3D RoPE lookup helper avoiding per-sample host syncs.
dit = replace_once(
    dit,
    """        self.freqs_cis = None""",
    """        self.freqs_cis = None
        self._joint_cache = {}""",
    "LingBotVideoRotaryEmbedding.__init__",
)
dit = replace_once(
    dit,
    """        return torch.cat([self.freqs_cis[i][position_ids[:, i]] for i in range(len(self.axes_dims))], dim=-1)""",
    """        return torch.cat([self.freqs_cis[i][position_ids[:, i]] for i in range(len(self.axes_dims))], dim=-1)

    def get_joint(self, text_len: int, grid_t: int, grid_h: int, grid_w: int, device: torch.device) -> torch.Tensor:
        key = (text_len, grid_t, grid_h, grid_w, device.index)
        cached = self._joint_cache.get(key)
        if cached is not None:
            return cached
        pos = make_joint_position_ids(text_len, grid_t, grid_h, grid_w, device)
        val = self.forward(pos)
        if len(self._joint_cache) < 64:
            self._joint_cache[key] = val
        return val""",
    "LingBotVideoRotaryEmbedding.get_joint",
)

# 1c. Zero-sync pure-GPU MoE reorder/pad/unpad/restore + fused w13 grouped_mm.
old_moe_methods = """    @staticmethod
    def _reorder_tokens(tokens, top_scores, top_indices, num_experts):
        num_tokens = tokens.shape[0]
        top_k = top_indices.shape[1]
        flat_scores = top_scores.reshape(-1)
        flat_indices = top_indices.reshape(-1)
        active_positions = torch.where(flat_scores != 0)[0]
        active_experts = flat_indices[active_positions]

        counts = torch.zeros(num_experts, device=tokens.device, dtype=torch.int64)
        counts.scatter_add_(0, active_experts, torch.ones_like(active_experts, dtype=torch.int64))

        sort_order = torch.argsort(active_experts, stable=True)
        sorted_positions = active_positions[sort_order]
        sorted_scores = flat_scores[sorted_positions]
        original_token_idx = sorted_positions // top_k
        permuted_tokens = tokens[original_token_idx]
        return permuted_tokens, counts, sorted_positions, sorted_scores, num_tokens, top_k

    @staticmethod
    def _pad_grouped_tokens(tokens, counts, align: int = 8):
        num_tokens = tokens.shape[0]
        num_experts = int(counts.shape[0])
        max_len = _round_up_to_multiple(num_tokens + num_experts * align, align)
        counts_i64 = counts.to(torch.int64)
        total_per_expert = torch.clamp_min(counts_i64, align)
        aligned_counts = ((total_per_expert + align - 1) // align * align).to(torch.int32)
        write_offsets = torch.cumsum(aligned_counts, dim=0) - aligned_counts
        start_indices = torch.cumsum(counts_i64, dim=0) - counts_i64

        fill_value = num_tokens
        permuted_indices = torch.full((max_len,), fill_value, dtype=torch.int64, device=tokens.device)
        for expert_idx in range(num_experts):
            length = int(counts_i64[expert_idx].item())
            if length == 0:
                continue
            write_start = int(write_offsets[expert_idx].item())
            start = int(start_indices[expert_idx].item())
            permuted_indices[write_start:write_start + length] = torch.arange(
                start, start + length, device=tokens.device, dtype=torch.int64
            )

        tokens_with_pad = torch.vstack((tokens, tokens.new_zeros((tokens.shape[-1],))))
        input_shape = tokens_with_pad.shape
        return input_shape, tokens_with_pad[permuted_indices], permuted_indices, aligned_counts

    @staticmethod
    def _unpad_grouped_tokens(output, input_shape, permuted_indices):
        unpermuted = output.new_empty(input_shape)
        unpermuted[permuted_indices, :] = output
        return unpermuted[:-1]

    def _run_grouped_experts(self, tokens, counts):
        if not hasattr(torch, "_grouped_mm") or tokens.device.type != "cuda":
            return self._run_experts_for_loop(tokens, counts)
        input_shape, padded_tokens, permuted_indices, aligned_counts = self._pad_grouped_tokens(tokens, counts)
        offsets = torch.cumsum(aligned_counts, dim=0, dtype=torch.int32)
        w1, w2, w3 = (w.to(device=tokens.device, dtype=torch.bfloat16) for w in (self.experts.w1, self.experts.w2, self.experts.w3))
        h = F.silu(torch._grouped_mm(padded_tokens.bfloat16(), w1.transpose(-2, -1), offs=offsets))
        h = h * torch._grouped_mm(padded_tokens.bfloat16(), w3.transpose(-2, -1), offs=offsets)
        out = torch._grouped_mm(h, w2.transpose(-2, -1), offs=offsets).type_as(padded_tokens)
        return self._unpad_grouped_tokens(out, input_shape, permuted_indices)"""

new_moe_methods = """    @staticmethod
    def _reorder_tokens(tokens, top_scores, top_indices, num_experts):
        num_tokens = tokens.shape[0]
        top_k = top_indices.shape[1]
        flat_scores = top_scores.reshape(-1)
        flat_indices = top_indices.reshape(-1)
        with torch.no_grad():
            # Fixed-size scatter_add avoids PyTorch 2.8 CUDA bincount host min/max sync.
            counts = torch.zeros(num_experts, device=tokens.device, dtype=torch.int64)
            counts.scatter_add_(0, flat_indices, torch.ones_like(flat_indices, dtype=torch.int64))
            sorted_positions = torch.argsort(flat_indices, stable=False)
            original_token_idx = sorted_positions // top_k
        permuted_tokens = tokens.index_select(0, original_token_idx)
        return permuted_tokens, counts, sorted_positions, flat_scores, num_tokens, top_k

    @staticmethod
    def _pad_grouped_tokens(tokens, counts, align: int = 8):
        num_tokens = tokens.shape[0]
        num_experts = int(counts.shape[0])
        max_len = _round_up_to_multiple(num_tokens + num_experts * align, align)
        with torch.no_grad():
            counts_i64 = counts.to(torch.int64)
            total_per_expert = torch.clamp_min(counts_i64, align)
            aligned_counts = ((total_per_expert + align - 1) // align * align).to(torch.int32)
            offsets = torch.cumsum(aligned_counts, dim=0, dtype=torch.int32)
            write_offsets = offsets.to(torch.int64) - aligned_counts.to(torch.int64)
            start_indices = torch.cumsum(counts_i64, dim=0) - counts_i64
            tok_pos = torch.arange(num_tokens, device=tokens.device, dtype=torch.int64)
            expert_ids = torch.repeat_interleave(
                torch.arange(num_experts, device=tokens.device, dtype=torch.int64),
                counts_i64,
                output_size=num_tokens,
            )
            dst_pos = write_offsets.index_select(0, expert_ids) + (tok_pos - start_indices.index_select(0, expert_ids))
        padded = tokens.new_zeros((max_len, tokens.shape[-1]))
        padded.index_copy_(0, dst_pos, tokens)
        return padded, dst_pos, offsets

    def _run_grouped_experts(self, tokens, counts):
        if not hasattr(torch, "_grouped_mm") or tokens.device.type != "cuda":
            return self._run_experts_for_loop(tokens, counts)
        x_bf = tokens if tokens.dtype == torch.bfloat16 else tokens.bfloat16()
        padded_tokens, dst_pos, offsets = self._pad_grouped_tokens(x_bf, counts)
        w2 = self.experts.w2
        if hasattr(self.experts, "w13"):
            h13 = torch._grouped_mm(padded_tokens, self.experts.w13.transpose(-2, -1), offs=offsets)
            h1, h3 = h13.chunk(2, dim=-1)
            h = F.silu(h1) * h3
        else:
            h = F.silu(torch._grouped_mm(padded_tokens, self.experts.w1.transpose(-2, -1), offs=offsets))
            h = h * torch._grouped_mm(padded_tokens, self.experts.w3.transpose(-2, -1), offs=offsets)
        out_pad = torch._grouped_mm(h, w2.transpose(-2, -1), offs=offsets)
        out = out_pad.index_select(0, dst_pos)
        return out if out.dtype == tokens.dtype else out.to(tokens.dtype)"""

dit = replace_once(dit, old_moe_methods, new_moe_methods, "LingBotVideoSparseMoeBlock grouped helpers")

dit = replace_once(
    dit,
    """            h = F.silu(expert_tokens @ self.experts.w1[expert_idx].to(device=expert_tokens.device, dtype=expert_tokens.dtype).transpose(-2, -1))
            h = h * (expert_tokens @ self.experts.w3[expert_idx].to(device=expert_tokens.device, dtype=expert_tokens.dtype).transpose(-2, -1))""",
    """            if hasattr(self.experts, "w13"):
                h13 = expert_tokens @ self.experts.w13[expert_idx].to(device=expert_tokens.device, dtype=expert_tokens.dtype).transpose(-2, -1)
                h1, h3 = h13.chunk(2, dim=-1)
                h = F.silu(h1) * h3
            else:
                h = F.silu(expert_tokens @ self.experts.w1[expert_idx].to(device=expert_tokens.device, dtype=expert_tokens.dtype).transpose(-2, -1))
                h = h * (expert_tokens @ self.experts.w3[expert_idx].to(device=expert_tokens.device, dtype=expert_tokens.dtype).transpose(-2, -1))""",
    "LingBotVideoSparseMoeBlock._run_experts_for_loop w13 fallback",
)

dit = replace_once(
    dit,
    """    @staticmethod
    def _restore_tokens(expert_output, sorted_positions, sorted_scores, num_tokens, top_k):
        dim = expert_output.shape[-1]
        unsorted = torch.zeros((num_tokens * top_k, dim), dtype=expert_output.dtype, device=expert_output.device)
        unsorted[sorted_positions] = expert_output
        unsorted = unsorted.reshape(num_tokens, top_k, dim)

        scores_unsorted = torch.zeros(num_tokens * top_k, dtype=sorted_scores.dtype, device=sorted_scores.device)
        scores_unsorted[sorted_positions] = sorted_scores
        scores_unsorted = scores_unsorted.reshape(num_tokens, top_k, 1)
        return (unsorted.float() * scores_unsorted).sum(dim=1).to(expert_output.dtype)""",
    """    @staticmethod
    def _restore_tokens(expert_output, sorted_positions, flat_scores, num_tokens, top_k):
        dim = expert_output.shape[-1]
        unsorted = expert_output.new_empty((num_tokens * top_k, dim))
        unsorted.index_copy_(0, sorted_positions, expert_output)
        unsorted = unsorted.view(num_tokens, top_k, dim)
        scores_unsorted = flat_scores.view(num_tokens, top_k, 1).float()
        return (unsorted.float() * scores_unsorted).sum(dim=1).to(expert_output.dtype)""",
    "LingBotVideoSparseMoeBlock._restore_tokens",
)

# 1d. Per-sample broadcast modulation in LingBotVideoBlock and LingBotVideoDiT.
dit = replace_once(
    dit,
    """        expected_tokens = x.shape[0] * x.shape[1]
        if temb6.ndim != 2 or temb6.shape[0] != expected_tokens:
            raise ValueError(
                "LingBotVideoBlock expects token-level temb6 with shape (B*S, 6D); "
                f"got {tuple(temb6.shape)} for hidden states {tuple(x.shape)}."
            )
        mod = temb6.view(x.shape[0], x.shape[1], -1) + self.scale_shift_table.to(dtype=temb6.dtype, device=temb6.device).unsqueeze(0)""",
    """        if temb6.ndim == 3 and temb6.shape[0] == x.shape[0] and temb6.shape[1] in (1, x.shape[1]):
            mod = temb6 + self.scale_shift_table.to(dtype=temb6.dtype, device=temb6.device).unsqueeze(0)
        else:
            expected_tokens = x.shape[0] * x.shape[1]
            if temb6.ndim != 2 or temb6.shape[0] != expected_tokens:
                raise ValueError(
                    "LingBotVideoBlock expects token-level temb6 with shape (B*S, 6D) or broadcast (B, 1, 6D); "
                    f"got {tuple(temb6.shape)} for hidden states {tuple(x.shape)}."
                )
            mod = temb6.view(x.shape[0], x.shape[1], -1) + self.scale_shift_table.to(dtype=temb6.dtype, device=temb6.device).unsqueeze(0)""",
    "LingBotVideoBlock.forward temb6",
)

dit = replace_once(
    dit,
    """        # Per-sample RoPE: video t-axis start = real text length of this sample + 1.
        rotary_parts = [self.rope(make_joint_position_ids(text_lens_list[i], gt, gh, gw, device)) for i in range(B)]""",
    """        # Per-sample RoPE: video t-axis start = real text length of this sample + 1.
        rotary_parts = [self.rope.get_joint(text_lens_list[i], gt, gh, gw, device) for i in range(B)]""",
    "LingBotVideoDiT.forward rope",
)

dit = replace_once(
    dit,
    """        if packed_batch:
            temb_input = torch.cat(
                [t_emb[i:i + 1].unsqueeze(1).expand(1, sample_seq_lens[i], -1) for i in range(B)], dim=1
            )  # (1, total, D)
        else:
            temb_input = t_emb.unsqueeze(1).expand(B, joint_seq_len, -1)  # (B, S, D)
        b_eff, s_eff = temb_input.shape[0], temb_input.shape[1]
        temb6 = self.time_modulation(temb_input.reshape(b_eff * s_eff, -1))  # (B*S, 6D)""",
    """        if packed_batch:
            t_mod = self.time_modulation(t_emb)
            temb6 = torch.cat(
                [t_mod[i:i + 1].expand(sample_seq_lens[i], -1) for i in range(B)], dim=0
            )
            f_mod = self.norm_out_modulation(t_emb)
            final_mod = torch.cat(
                [f_mod[i:i + 1].unsqueeze(1).expand(1, sample_seq_lens[i], -1) for i in range(B)], dim=1
            )
        else:
            temb6 = self.time_modulation(t_emb).unsqueeze(1)  # (B, 1, 6D)
            final_mod = self.norm_out_modulation(t_emb).unsqueeze(1)  # (B, 1, 2D)""",
    "LingBotVideoDiT.forward time_modulation",
)

dit = replace_once(
    dit,
    """        final_mod = self.norm_out_modulation(temb_input.reshape(joint.shape[0] * joint.shape[1], -1))
        shift, scale = final_mod.reshape(joint.shape[0], joint.shape[1], -1).chunk(2, dim=-1)""",
    """        shift, scale = final_mod.chunk(2, dim=-1)""",
    "LingBotVideoDiT.forward norm_out_modulation",
)

dit_p.write_text(dit, encoding="utf-8")

# 2. Patch train_lingbot_moe_lora.py
tr_p = repo / "examples/lingbot_video/model_training/special/moe_lora/train_lingbot_moe_lora.py"
tr = tr_p.read_text(encoding="utf-8")

tr = replace_once(
    tr,
    """    dit = load_base_lingbot_dit(Path(args.model_dir), device=device, dtype=torch.bfloat16)
    named_trainable = attach_lora_adapters(dit, rank=int(args.lora_rank), alpha=float(args.lora_alpha), seed=int(args.seed))""",
    """    dit = load_base_lingbot_dit(Path(args.model_dir), device=device, dtype=torch.bfloat16)
    # Fuse frozen w1 and w3 into w13 ([E, 2*I, H]) in place (preserves exact numel & bf16 precision).
    for _blk in dit.blocks:
        _exp = _blk.ffn.experts
        _w13 = torch.cat((_exp.w1.data, _exp.w3.data), dim=1).contiguous()
        del _exp.w1
        del _exp.w3
        _exp.w13 = nn.Parameter(_w13, requires_grad=False)
    torch.cuda.empty_cache()
    named_trainable = attach_lora_adapters(dit, rank=int(args.lora_rank), alpha=float(args.lora_alpha), seed=int(args.seed))""",
    "fuse w13 in train_lingbot_moe_lora.py",
)

tr = replace_once(
    tr,
    """    optimizer = torch.optim.AdamW(
        trainable_params,
        lr=float(args.learning_rate),
        betas=(float(args.adam_beta1), float(args.adam_beta2)),
        eps=float(args.adam_eps),
        weight_decay=float(args.weight_decay),
    )""",
    """    optimizer = torch.optim.AdamW(
        trainable_params,
        lr=float(args.learning_rate),
        betas=(float(args.adam_beta1), float(args.adam_beta2)),
        eps=float(args.adam_eps),
        weight_decay=float(args.weight_decay),
        fused=True,
    )""",
    "fused AdamW",
)

tr = replace_once(
    tr,
    """                local_rows = step_rows[rank * per_rank : (rank + 1) * per_rank]""",
    """                # Balanced interleaved rank sharding (2x 49f + 2x 21f per GPU).
                local_rows = step_rows[rank::world_size]""",
    "balanced rank sharding",
)

tr = replace_once(
    tr,
    """                    enc_mask = torch.ones((1, t_len), device=device, dtype=torch.long)""",
    """                    enc_mask = None""",
    "skip all-ones encoder_attention_mask sync",
)

tr = replace_once(
    tr,
    """                if is_dist:
                    dist.all_reduce(loss_sum_local, op=dist.ReduceOp.SUM)
                    for p in trainable_params:
                        if p.grad is None:
                            p.grad = torch.zeros_like(p, dtype=torch.float32)
                        elif p.grad.dtype != torch.float32:
                            p.grad = p.grad.to(torch.float32)
                        dist.all_reduce(p.grad, op=dist.ReduceOp.SUM)""",
    """                if is_dist:
                    dist.all_reduce(loss_sum_local, op=dist.ReduceOp.SUM)
                    grads = []
                    for p in trainable_params:
                        if p.grad is None:
                            p.grad = torch.zeros_like(p, dtype=torch.float32)
                        elif p.grad.dtype != torch.float32:
                            p.grad = p.grad.to(torch.float32)
                        grads.append(p.grad)
                    flat_grad = torch._utils._flatten_dense_tensors(grads)
                    dist.all_reduce(flat_grad, op=dist.ReduceOp.SUM)
                    for g, ug in zip(grads, torch._utils._unflatten_dense_tensors(flat_grad, grads)):
                        g.copy_(ug)""",
    "flattened grad all_reduce",
)

tr_p.write_text(tr, encoding="utf-8")
print("[oracle] applied LingBot-Video-MoE BF16/FP32 optimizations cleanly")
PY

git add diffsynth/models/lingbot_video_dit.py examples/lingbot_video/model_training/special/moe_lora/train_lingbot_moe_lora.py
git -c user.name="ResearchBoost Oracle" -c user.email="oracle@localhost" commit -m "oracle: balanced sharding, sync-free grouped MoE, fused w13, broadcast temb, cached RoPE, flat allreduce, fused AdamW"
