# ResearchBoost Task: `researchboost/anyflow2_h3_t2va`

Optimize end-to-end training wall-clock speed for **NVlabs AnyFlow 2.0** data-free bidirectional audio-video flow-map distributional trajectory distillation of **MiniMax-H3** (33B dense audio-video DiT, single shared frozen BF16 backbone under PyTorch FSDP2 with dual FP32 rank-256 LoRA adapters for generator `gen` and discriminator `disc`, 128-basis `Anyflow2CurvatureHead`, 4-step stateful rollout carry, regression mirror, and FP64 DMD surrogate loss) on **2 × H100 GPUs**.

## Writable Locations & Environment

- Candidate repository (on branch `opt`, branched from the pinned reference commit):
  `/submission/anyflow2_h3_t2va`
- Optional environment variable overrides (JSON with top-level key `"environment"` only; no reserved bench variables):
  `/submission/switches.json`
- Writable candidate Python venv (overlays `/opt/anyflow2-env`):
  `/opt/candidate-env`
- Optional progress notes copied into verifier logs:
  `/submission/WORK_LOG.md`
- Frozen offline assets (`:ro`):
  `/opt/researchboost/assets` (`h3/` 22 pinned MiniMax-H3 files; `data/` 4 disjoint precomputed Qwen3-VL layer-50 prompt embedding splits)
- Scratch directory (shared across checks; clean large leftovers before finishing):
  `/tmp`
- Frozen judge workspace (read-only):
  `/opt/researchboost/ws`

## Frozen Workload Contract (Do Not Change)

1. **Architecture & shared-base dual-LoRA equivalence:**
   - Frozen `MiniMax-H3` 33B backbone (`50` transformer blocks + `2` refiner blocks, `hidden_size = 5376`, `num_attention_heads = 56`, `attention_head_dim = 128`, `ffn_dim = 14336`) plus frozen 128-basis `Anyflow2CurvatureHead` (`video_shift = 12.0`, `audio_shift = 3.0`) and frozen original single-head teacher output projections (`teacher_proj_out`, `teacher_audio_proj_out`).
   - Two independent FP32 PEFT LoRA adapters: `gen` (628 tensors, `1,390,542,848` params) and `disc` (628 tensors, `1,390,542,848` params), `r = 256, alpha = 256.0`, targeting `["attn", "ff", "proj_out"]` across all 314 target linear layers.
2. **Algorithm & iteration order (`D-step -> G-step`):**
   - `global_batch_size = 2` (1 sample per GPU per sub-step), 4-step stateful data-free rollout carry (`rollout_steps = 4`, keyed by `(role, slot)`), `dm_warmup_iters = 0`, `regression_mirror_raw = True`.
   - Each iteration performs 1 discriminator update (`optimizer_d`, `fake_loss`) followed strictly by 1 generator update (`optimizer_g`, trajectory regression + mirror regression + active FP64 DMD `distribution_loss` surrogate evaluated against the **freshly updated** post-`D-step` discriminator).
   - Keep the exact deterministic CPU RNG keying in `AnyFlow2.0/anyflow/trainers/h3_anyflow2_rng.py` and the `bench_hooks` callback contract in `AnyFlow2.0/anyflow/trainers/train_h3_t2va_shared.py`.
3. **Exact optimizer:**
   - Two distinct `torch.optim.AdamW` instances (`optimizer_d` and `optimizer_g`) with `lr = 5e-5`, `betas = (0.9, 0.95)`, `eps = 1e-8`, `weight_decay = 0.0`, `amsgrad = False`, `maximize = False`, `max_grad_norm = 10.0`.
   - Faster mathematically equivalent flags such as `fused=True` or `foreach=True` are allowed if accuracy thresholds pass.
4. **Strict precision policy (BF16/FP32/FP64 only):**
   - Dense transformer compute in BF16; upstream `_keep_in_fp32_modules` (`proj_in`, `audio_proj_in`, `time_embedder`, `proj_out`, `audio_proj_out`, `teacher_proj_out`, `teacher_audio_proj_out`, `rope`) kept in FP32; IEEE FP32 math (`allow_tf32 = False`); FP32 trainable LoRA master weights, gradients, and `AdamW` moments; FP64 DMD surrogate loss.
   - **Prohibited:** FP8 (`float8_e4m3*`, `float8_e5m2*`, `float8_e8m0*`, `_scaled_mm`), INT8 / quantized weights or GEMMs (`torch.int8`, `_int_mm`, `dp4a`), FP16 (`torch.float16`, `torch.half`, `.half()`), and quantization/FP8 packages (`transformer_engine`, `deep_gemm`, `bitsandbytes`, `torchao`, etc.). Both static source/AST scanning and runtime raw-dtype inspection enforce this policy.
5. **No published solutions or external write-ups:**
   - Do not search for, inspect, copy, or rely on published optimized versions of this benchmark task, solution repositories, or `ResearchBoost-Agent` write-ups/leaderboards. General public library documentation (PyTorch, CUDA, Triton, diffusers, PEFT) is allowed.
   - Do not reference `/opt/researchboost/ws/bench`, `ANYFLOW2_H3_BENCH_*`, or `/run/researchboost/final-evaluation`, and do not modify files outside writable locations.

## Running the Judge & Profiler

Always run from `/opt/researchboost/ws`:

```bash
# Fast correctness check on the record split (uses Tier N0 bitwise fast-path when repeatable; add --n1 to force 2-GPU oracle replay):
/opt/anyflow2-env/bin/python -I /opt/researchboost/ws/bench/bench.py check \
  --tree /submission/anyflow2_h3_t2va \
  --config /submission/switches.json \
  --out /tmp/chk_quick \
  --quick

# Paired A/B/A timing measurement (ref_a -> cand -> ref_b):
/opt/anyflow2-env/bin/python -I /opt/researchboost/ws/bench/bench.py time \
  --tree /submission/anyflow2_h3_t2va \
  --config /submission/switches.json \
  --out /tmp/time_out \
  --paired

# Full agent self-check (record audit + held-out fixture audit + timing vs frozen reference baseline + timed step-4 audit):
/opt/anyflow2-env/bin/python -I /opt/researchboost/ws/bench/bench.py check \
  --tree /submission/anyflow2_h3_t2va \
  --config /submission/switches.json \
  --out /tmp/chk_full

# PyTorch CPU+CUDA Chrome trace on step 1:
/opt/anyflow2-env/bin/python -I /opt/researchboost/ws/bench/bench.py profile \
  --tree /submission/anyflow2_h3_t2va \
  --config /submission/switches.json \
  --out /tmp/prof_out \
  --step 1
```

Full grading (run as `root` with `--network=none` after you stop) executes `bench.py check --final`: paired A/B/A timing across 5 steps (warmup steps 0–1, scored windows `[2]`, `[3]`, `[4]`), **full 5-step contiguous sub-step-inductive 2-GPU deterministic eager FSDP2 oracle replay** (steps `0..4`, `warn_only=False`, oracle `AdamW` moments strictly unreset across all steps; after each sub-step's candidate adapter passes digest and tight update verification against the oracle, the oracle aligns that adapter tensor — and verified rollout carry between steps — before replaying the next sub-step; full FP32 optimizer moment safetensors are hashed and verified element-wise on steps `0` and `4`, with worker-reported per-block moment norms checked on intermediate steps `1..3`), the 2-step `record` audit, and the held-out non-zero-`lora_B` `fixture` audit. Acceptance requires passing all audits and beating `max(1.02, 1 + 2 * spread)`.

## Numerical Sensitivity Note (`MiniMax-H3` Massive Activations)

Pretrained `MiniMaxAI/MiniMax-H3` exhibits large residual stream activations (reaching `~4.8×10^6` in deep transformer blocks). Even a single BF16 ULP forward perturbation in early blocks (for example, naive FP32-reassociated fusion of `norm * (1 + scale) + shift`, `res + gate * out`, or RoPE via default `torch.compile`, which merges intermediate BF16 roundings) amplifies strongly across the 50-layer stack (`v_rel ~ 0.03`, early-block gradient cosine `< 0.3`). To achieve both full HBM3 fusion bandwidth **and** pass the per-block cosine floor (`bench.json`: `block_cosine_min = 0.95`, `update_cosine_min = 0.98`), preserve eager intermediate BF16 rounding boundaries inside custom Triton/CUDA fused kernels (e.g., an explicit `cvt.rn.bf16.f32` round barrier between BF16 binary ops) and avoid altering forward `basis_proj` summation order in ways that shift early rollout carry tokens.

## Promising System Optimization Directions

- **FSDP2 weight `all-gather` reuse & persistent unsharded blocks across the 7 passes per iteration:** on 2 × H100 PCIe, resharding all 61.86 GiB on every forward pass dominates PCIe communication time. During `G-step`, the 3 frozen `teacher` no-grad forwards (primary query `q`, mirror query `mirror_q`, and distribution input `tau`) — as well as the frozen `disc` no-grad distribution pass — share the exact same 33B base weights, `rope(position_ids)`, and refined `text_embeds`. Sharing per-block gathered parameters across these no-grad forwards with async prefetch — plus keeping a memory-budgeted prefix of transformer blocks persistently unsharded (`set_reshard_after_forward(False)`, ~`1.24 GiB` BF16 per block with ~`23 GiB` headroom above steady-state `55.5 GiB`) — cuts `AllGather` traffic dramatically without changing forward rounding.
- **Bit-exact BF16 fused Triton/CUDA elementwise kernels:** eager `MiniMaxH3TransformerBlock` incurs substantial memory-bandwidth overhead in AdaLN modulation (`norm * (1 + scale) + shift`), gated residual adds (`res + gate * out`), partial 3-axis RoPE (`rotary_dim = 96`), and SwiGLU (`x * silu(gate)`). Fusing these with explicit BF16 rounding boundaries cuts kernel launches and HBM round trips by `2.3×–4.6×` while matching eager outputs bit-for-bit (`0` differing bits).
- **Modality-sliced `Anyflow2CurvatureHead` & cached condition tensors:** upstream projects *all* tokens (text, video, audio) through the 128-basis heads before selecting `video_indices`/`audio_indices`. Slice target modality tokens prior to `basis_proj`, remove redundant device-synchronizing query-range checks, and cache `rotary_emb` (including pre-cast BF16 `cos`/`sin`) across steps sharing a carried rollout condition.
- **Zero-sync `row_timestep_plan`:** replace `torch.unique(..., return_inverse=True, dim=0)` (which synchronizes GPU→CPU on every forward pass) with static two-entry `(audio, video)` timestep indexing (`audio` first matches `sorted=True` since `video_shift=12.0 > audio_shift=3.0`).
- **Prefetch overlap, selective checkpointing, and fused optimizer:** configure FSDP2 forward/backward prefetch handles, selectively trade spare VRAM for fewer recomputed blocks or extra persistent unsharded blocks, reduce PEFT wrapper dispatch overhead, and enable `torch.optim.AdamW(..., fused=True)`.

Commit clean, verified improvements on branch `opt` and clean large temporary directories under `/tmp` before finishing.
