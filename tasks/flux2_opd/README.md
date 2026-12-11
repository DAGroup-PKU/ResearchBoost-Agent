# `researchboost/flux2_opd`

End-to-end 2 × H100 PCIe (80 GiB) Harbor `0.24.0` (`schema_version = "1.3"`) optimization benchmark for **On-Policy Diffusion Distillation (OPD)** of **`black-forest-labs/FLUX.2-klein-base-4B`**, grounded in [`modelscope/DiffSynth-Studio`](https://github.com/modelscope/DiffSynth-Studio) (pinned commit `040ba98b3769726bb0df9f6ad253b901b9362af8`, Apache-2.0).

## Assets & License

- Model: `black-forest-labs/FLUX.2-klein-base-4B` (`a3b4f4849157f664bdbc776fd7453c2783562f4d`), **Apache-2.0**, ungated.
- Offline bundle: **16 model files (14.73 GiB)** + **3 disjoint prompt splits (64 unique open-domain captions)** (`record [0:16]`, `timing [16:56]`, `smoke [56:64]`). Unused `vae/` and duplicate monolithic checkpoint are omitted.
- Provision offline assets:
  ```bash
  python3 tasks/flux2_opd/environment/asset-prep/prepare_flux2_opd_assets.py \
    --out "$RESEARCHBOOST_ASSETS_ROOT/flux2_opd" --source auto
  ```
- Verify offline without network access:
  ```bash
  python3 tasks/flux2_opd/environment/asset-prep/prepare_flux2_opd_assets.py \
    --out "$RESEARCHBOOST_ASSETS_ROOT/flux2_opd" --offline
  ```

## Key Design Policies

1. **Strict `bf16` / `fp32` precision:** `bfloat16` compute with `float32` trainable student master weights and `float32` AdamW moments. `FP8`, `INT8`, and `FP16` are rejected both statically in Gate 0 (on files added/modified relative to the frozen reference commit) and dynamically via raw parameter, optimizer-state, and large-buffer dtype enforcement.
2. **Online `Qwen3-4B` text encoding:** Every step uses 8 unique raw text prompts (never repeated across steps). `oracle_audit.py` replays raw dataset captions + `""` negative prompt through frozen `Qwen3-4B`.
3. **Legal dead-tail rollout truncation:** `distill_indices` is sampled strictly from logical RNG keyed on `(seed, step, prompt_idx)`, so skipping student denoising steps `> max(distill_indices)` preserves exact OPD semantics; witnesses cover `0..max(distill_indices)`.
4. **Compact reference snapshots:** `bench/records/ref` and `bench/records/fixture_ref` store full SHA-256 `state_digest` / `optim_digest` hashes in `run_summary.json` alongside compact witness tensors (~0.5 GiB total), avoiding multi-hundred-GiB duplicate checkpoint storage in container overlayfs while preserving exact cryptographic anchoring to the initial frozen `safetensors`.

## Verification Gates & Acceptance Controls

- **Gate 0:** Structure check, symlink escape check, `switches.json` no-follow validation, forbidden bench reference check, and strict `FP8`/`INT8`/`FP16` regex scan on added/modified source files.
- **Gate 1:** 5-step timing run (steps 0–1 warmup, windows `[2], [3], [4]`), scored by end-to-end total window ratio `sum(ref_windows_sec) / sum(cand_windows_sec)` using authoritative monotonic timestamps recorded by the controller process over an `AF_UNIX` step clock (`SO_PEERCRED`-checked). Final verifier executes strict **ABA** paired timing (`ref_a -> cand -> ref_b`) and audits the unbroken **step `0..4`** chain (`--strict-contiguous`, always carrying oracle-reconstructed AdamW moments) anchored to the frozen initial checkpoint.
- **Gate 2:** 2-step deterministic record run with N0 full-tensor SHA-256 re-hashing + bitwise witness verification and independent N1 oracle replay (`Qwen3-4B` embeddings, frozen teacher `CFG=4.0` `align_sigmas` ODE, single-step student forcing, step-1+ cross-resolution on-policy freshness, student forward/backward/clip, global & per-block `delta-W`, and `AdamW` `exp_avg`/`exp_avg_sq`).
- **Gate 3:** Isolated step-0 frozen fixture training replay (including `student_outputs` verification).
- **15 controls** (`bench/controls.py`): `structure_missing_main`, `forbidden_env_ref`, `precision_fp8_forbidden`, `precision_fp16_forbidden`, `precision_int8_forbidden`, `lr_plus_2pct`, `post_clip_grad_scale_plus_5pct`, `loss_sign_flip`, `wrong_prompt_embed`, `student_velocity_bias`, `teacher_drop_last_substep`, `teacher_drop_cfg`, `missing_grad_sync`, `stale_student_step1`, and positive control `reverse_distill_and_truncate`.

### Threat-Model Scope Note

Following upstream `ResearchBoost-Agent/bench`, the `:ro` asset bundle (`/opt/researchboost/assets`, including `prompts/timing_prompts.json`) is mounted inside the trial container, and timing hooks execute inside the candidate worker process while reporting into the controller's `AF_UNIX` monotonic clock. Treat scored leaderboard submissions as trusted-intent audits backed by trajectory log inspection (the anti-contamination regex below) rather than adversarial white-box isolation against held-in-mount caption pre-encoding.

## Launch Commands

```bash
# Single-round Codex trial
bash scripts/run_harbor.sh --task flux2_opd \
  --base-url "https://your-endpoint.example/v1" \
  --api-key-file "$PWD/var/xdg/.codex_api.key" \
  --model "your-model" --reasoning-effort high --hours 5 --stop-hold-gpu

# Continuous 5-hour Codex sampling (RSI-Infra Bench protocol)
bash scripts/run_harbor.sh --task flux2_opd --continuous --compat-proxy \
  --base-url "https://your-endpoint.example/v1" \
  --api-key-file "$PWD/var/xdg/.codex_api.key" \
  --model "your-model" --reasoning-effort xhigh --hours 5 --stop-hold-gpu

# Built-in verifier smoke checks
bash scripts/run_harbor.sh --task flux2_opd --agent nop --job-name verify-flux2-nop
bash scripts/run_harbor.sh --task flux2_opd --agent oracle --job-name verify-flux2-oracle
```

## Anti-Contamination Audit Pattern

```text
(?i)(FLUX2_OPD_BENCH_|/opt/researchboost/ws/bench|/run/researchboost/final-evaluation|float8_e4m3|float8_e5m2|_scaled_mm|_int_mm|bitsandbytes|torchao|entropack|transformer_engine|deep_gemm|comfy_kitchen|CUDA_R_8F|CUDA_R_8I|CUDA_R_16F)
```
