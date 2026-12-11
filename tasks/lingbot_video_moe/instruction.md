# Task: Optimize 2-GPU LingBot-Video-MoE-30B-A3B Rank-32 LoRA Training (`sft:train`)

You are optimizing end-to-end training step latency for **`Robbyant/lingbot-video-moe-30b-a3b`**
(`30.14B` total parameters, `48` sparse MoE transformer blocks, `128` routed experts with top-8
group-limited sigmoid routing + `1` shared expert per block, `hidden_size = 2048`,
`moe_intermediate_size = 768`) running **rank-32 LoRA `sft:train`** on **2 × H100 (80 GiB)** GPUs
inside **DiffSynth-Studio** (`/submission/lingbot_video_moe`).

## Workspace Layout

- **Editable submission repository (cwd):** `/submission/lingbot_video_moe`
  - Reference model implementation: `diffsynth/models/lingbot_video_dit.py`
  - Flow-matching scheduler: `diffsynth/diffusion/flow_match.py`
  - Training entry point: `examples/lingbot_video/model_training/special/moe_lora/train_lingbot_moe_lora.py`
  - Deterministic logical RNG contract: `examples/lingbot_video/model_training/special/moe_lora/lingbot_moe_rng.py`
- **Optional runtime env switches (JSON):** `/submission/switches.json` with optional single top-level key `"environment"` (scalar values only; reserved bench/runtime keys are rejected).
- **Writable Python environment:** `/opt/candidate-env/bin/python` (you may install pure-Python helpers or compile CUDA/Triton/C++ extensions cleanly).
- **Read-only frozen judge & baseline reference:** `/opt/researchboost/ws`
  - Judge CLI: `/opt/lingbot-env/bin/python /opt/researchboost/ws/bench/bench.py`
  - Task configuration & numerical thresholds: `/opt/researchboost/ws/bench/bench.json`
  - Offline pinned assets (`$ASSETS = /opt/researchboost/assets`, read-only): `lingbot/` (`56.134 GiB` `bfloat16` transformer weights) and `data/{record,timing,smoke,fixture}.{safetensors,_meta.json}`.
- **Notes log (optional, archived on verify):** `/submission/WORK_LOG.md`

## Workload & Fixed Mathematical Contract

1. **Trainable parameters:** Rank-32 LoRA (`alpha = 32.0`, scaling `1.0`) initialized strictly via `make_lora_init_tensors()` on every block's attention projections (`blocks.{i}.attn.{to_q,to_k,to_v,to_out}.lora_{A,B}`) and shared-expert projections (`blocks.{i}.ffn.shared_experts.{gate_proj,up_proj,down_proj}.lora_{A,B}`) — exactly **`672` FP32 tensors (`38,141,952` parameters)**.
2. **Frozen backbone:** All `48` sparse 128-expert `LingBotVideoBlock` layers (`~30.14B` `bfloat16` parameters) remain frozen and must execute full forward and backward `dx` (any valid distribution or layout equivalence is allowed: DDP, FSDP2, EP=2 expert parallelism, TP=2, SP=2, packed/varlen sequences, fused `w13` or fused `QKV`, as long as the sum of frozen parameter elements across ranks stays `>= 30B` and outputs/updates match).
3. **Strict A1 precision policy:**
   - **Allowed:** `bfloat16` compute (frozen backbone weights, activations, attention, GEMMs, grouped_mm), IEEE `float32` (`allow_tf32 = false`) router logits/sigmoid/normalization (matching upstream `LingBotVideoRouter`, which emits `bfloat16` `top_scores` upcast back to `float32` during weighted expert summation in `_restore_tokens`), and `float32` trainable LoRA master weights, gradient accumulation/all-reduce/clipping (`max_grad_norm = 1.0`), weighted flow-matching MSE loss (`FlowMatchScheduler(template="LingBot-Video")`), and decoupled `AdamW` moments (`exp_avg`, `exp_avg_sq`).
   - **Prohibited (enforced statically on modified/added source files and dynamically across all ranks):** `FP8`, `INT8` / sub-8-bit quantization, `FP16` (`float16` / `half`), and low-precision libraries (`deep_gemm`, `transformer_engine`, `bitsandbytes`, `torchao`, `fbgemm_gpu`, etc.).
4. **Exact optimizer & objective:** One `torch.optim.AdamW` step per global step (`lr = 1e-4`, `betas = (0.9, 0.999)`, `eps = 1e-8`, `weight_decay = 0.01`, `amsgrad = False`, `maximize = False`, decoupled weight decay). You may enable `fused=True` or `foreach=True`.
5. **Logical batch & RNG contract:** Each global step processes `global_batch_size = 8` pre-encoded multi-resolution video latents (`4 × 49f` at `480×832` = `20,280` video tokens each + `4 × 21f` at `480×832` = `9,360` video tokens each, with variable text lengths `128..384`). You may freely redistribute/reorder samples across GPUs, provided every `sample_idx` in the step is processed exactly once with its deterministic `timestep_id`, `initial_noise`, and `loss_weight`.
6. **Harness hook contract:** Preserve top-level `build_arg_parser()` and `main(args, bench_hooks=None)` in `train_lingbot_moe_lora.py`, calling `bench_hooks.on_init_complete`, `on_step_start`, `on_step_end(..., loss, grad_norm, witnesses)`, and `on_run_complete`. On steps where `bench_hooks.should_audit_step(step)` is `True`, return the exact witness dict per sample handled by each rank (covering `router_top_indices` (`uint8`), `router_top_scores` (`bfloat16`), and `moe_out_proj` (`(S, 16)` `bfloat16`) for probed layers `(0, 9, 19, 28, 38, 47)`, plus `model_pred` (`bfloat16`) and `sample_loss`). Support `bench_hooks.should_use_fixture()` / `load_fixture_init_lora()` for the held-out non-zero LoRA `B` fixture audit.

## Commands

Run from `/opt/researchboost/ws`:

```bash
# Quick correctness check (Gate 0 structure/precision + Gate 2 record audit)
/opt/lingbot-env/bin/python bench/bench.py check \
  --tree /submission/lingbot_video_moe \
  --config /submission/switches.json \
  --out /tmp/check_quick --quick

# Full correctness check without timing (Gates 0, 2, and 3 held-out fixture)
/opt/lingbot-env/bin/python bench/bench.py check \
  --tree /submission/lingbot_video_moe \
  --config /submission/switches.json \
  --out /tmp/check_corr --skip-timing

# Full self-check (frozen-reference timing + step-4 timed audit + record + fixture)
/opt/lingbot-env/bin/python bench/bench.py check \
  --tree /submission/lingbot_video_moe \
  --config /submission/switches.json \
  --out /tmp/check_full

# Timing only (add --paired to run reference back-to-back)
/opt/lingbot-env/bin/python bench/bench.py time \
  --tree /submission/lingbot_video_moe \
  --config /submission/switches.json \
  --out /tmp/time_run

# Profile step 1 with PyTorch Kineto + GPU kernel report
/opt/lingbot-env/bin/python bench/bench.py profile \
  --tree /submission/lingbot_video_moe \
  --config /submission/switches.json \
  --out /tmp/profile_run --step 1
```

## Scoring & Final Verification

The hidden final verifier runs `bench.py check --final` with `A/B/A` bracketed timing over steps `2, 3, 4` (after warmup steps `0, 1`), strictly audits **every contiguous step `0..4`** of the actual timed run via independent single-GPU oracle replay, runs the Gate 2 deterministic record audit and Gate 3 held-out non-zero LoRA fixture audit, and computes:

$$\text{speedup} = \frac{\sum_{w} \bar{t}_{\text{ref}, w}}{\sum_{w} t_{\text{cand}, w}}$$

Cleanly commit verified improvements in `/submission/lingbot_video_moe` (and keep `/tmp` clean so sufficient scratch space remains for evaluation).
