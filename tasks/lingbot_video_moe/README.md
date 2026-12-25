# `researchboost/lingbot_video_moe`

Harbor `0.24.0` (`schema_version = "1.3"`) end-to-end systems optimization task following
[ResearchBoost-Agent/bench](https://github.com/DAGroup-PKU/ResearchBoost-Agent/tree/bench).

## Overview

- **Workload:** 2 × H100 (80 GiB) rank-32 LoRA `sft:train` on
  [`Robbyant/lingbot-video-moe-30b-a3b`](https://huggingface.co/Robbyant/lingbot-video-moe-30b-a3b)
  (`30.14B` frozen `bfloat16` parameters, `48` sparse 128-expert top-8 MoE layers + shared expert,
  `672` trainable FP32 LoRA tensors / `38,141,952` parameters), pinned at revision
  `f2e538f64afe00cc4ae674db2aeb52e2945edfd5` (`Apache-2.0`, ungated).
- **Upstream codebase:** [`modelscope/DiffSynth-Studio`](https://github.com/modelscope/DiffSynth-Studio)
  pinned at commit `040ba98b3769726bb0df9f6ad253b901b9362af8` (`Apache-2.0`).
- **Offline assets (`56.134 GiB` + `~184 MiB` frozen splits):** Only the 18 files required for
  `sft:train` (`transformer/` 13 safetensors shards + configs/index) plus 4 disjoint deterministic
  multi-resolution latent/text splits (`record`, `timing`, `smoke`, `fixture`). Unused `refiner/`,
  `text_encoder/`, and `vae/` directories are excluded.
- **Precision policy (A1):** Strict `bfloat16` compute + IEEE `float32` (`allow_tf32 = false`)
  router logits/sigmoid/normalization (upstream `LingBotVideoRouter` emits `bfloat16` `top_scores`
  upcast to `float32` in `_restore_tokens`), trainable LoRA master weights, gradient
  accumulation/reduction/clipping, weighted flow-matching MSE loss, and decoupled `AdamW` moments.
  `FP8`, `INT8`/quantized, and `FP16` are disallowed statically on modified/added source files and
  audited via cross-rank runtime boundary checks (parameters, buffers, pre-step gradients, and
  optimizer moments).

## Real Upstream Optimization Headroom

The baseline invokes upstream `LingBotVideoDiT` and `FlowMatchScheduler(template="LingBot-Video")`
verbatim and intentionally leaves real production MoE bottlenecks intact:

- 128-expert host-sync `.item()` loop inside `LingBotVideoSparseMoeBlock._pad_grouped_tokens`
  (`36,864` blocking syncs per microbatch with gradient checkpointing) and `torch.where` sync in
  `_reorder_tokens`.
- Separate `w1` and `w3` `torch._grouped_mm` invocations, unfused SwiGLU, and redundant permute/pad
  buffers (also open to Triton fused scatter/gather/SwiGLU, **EP=2** expert parallelism cutting
  backbone VRAM from `56.1 GiB` to `29.0 GiB`/GPU and eliminating checkpointing on selected blocks,
  or `torch.compile`).
- `2.17×` token-count load imbalance (`4 × 49f` vs `4 × 21f` clips across ranks 0 and 1 under naive
  contiguous sharding).
- Sequence-expanded `time_modulation` / `norm_out_modulation` computed across all `~20,664` tokens
  instead of once per sample, per-call RoPE `.max().tolist()` sync, unfused RMSNorm / RoPE,
  per-tensor FP32 gradient all-reduce (672 collectives), and unfused `AdamW`.

## Threat-Model Scope

Verification enforces process and privilege separation matching `researchboost/dancegrpo_wan` and
`researchboost/flux2_opd`: candidate workers execute as unprivileged `agent` with isolated `/tmp`
scratch and an allowlisted environment, while the judge controller, monotonic `AF_UNIX` step clock
(`SO_PEERCRED`, authenticating the candidate UID across worker-delimited intervals; final `A/B/A` matches in-step witness hooks across all three legs and defers D2H transfers past the stop signal; agent self-check uses a `local_transition` audit on step 4 while `--final` enforces a `full_contiguous_trajectory` audit over steps `0..4`), `A/B/A` reference runs, and single-GPU `oracle_audit.py` run as `root` with
`O_NOFOLLOW` single-descriptor artifact reads and `weights_only=True` witness loading. Because the
in-process `bench_hooks` shim executes inside the candidate worker process (standard upstream
ResearchBoost-Agent Harbor contract), defenses are complemented by independent oracle verified step-chained replay (step 0 starts from
immutable `W_0` with empty `AdamW`; contiguous step `s >= 1` starts strictly from the preceding
step's SHA-256-verified and threshold-audited `state_step{s-1}_after` and `optim_step{s-1}_after`
so benign Hopper atomic backward flips do not bifurcate across 48 discrete top-8 MoE layers),
covering forward, router top-8 / score / unmatched-mass / MoE output sketch, velocity prediction,
two-clip weight freshness, backward `grad_norm`, global and per-block `delta_W`, per-step `AdamW`
moment state, and held-out non-zero LoRA `B` fixture replay.

<!-- Anti-contamination canary: researchboost:lingbot_video_moe:canary:8f3c2d91-7a4b-4e65-9c12-b0e4d6f8a213 -->
