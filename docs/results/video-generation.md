# Video Generation

[← All results](README.md) · [ResearchBoost-Agent](../../README.md#results)

7 projects · [Wan2.2-VSA](#faster-wan22-vsa-musa), [SANA-WM](#faster-sana-wm-musa), [MovieRoll](#movieroll), [SolarWM-H3](#solarwm-h3), [Self-Forcing](#faster-selfforcing), [ForgeWM](#faster-forgewm), [MiniMax-H3](#faster-minimax-h3)

## Faster-Wan22-VSA-MUSA

**Wan2.2-TI2V-5B + Video Sparse Attention (VSA) full-parameter fine-tuning** · contributed by [@JoeyXuquant11](https://github.com/JoeyXuquant11)

| Item | Result |
|---|---|
| Speedup | **5.28×** (`25.266 → 4.784 s/iter`, exact `5.2816×`, `ref_a 25.264 s`, `ref_b 25.268 s`, spread `0.02%`) |
| Hardware | 8 × Moore Threads MTT S5000 (80 GiB HBM/GPU, MUSA 5.2.0) |
| Measurement scope | Official `Wan2.2-TI2V-5B` (30 layers, 5.28B trainable params) + 80% VSA (`topk=96/480`), `704×1280×121f` (`S=27,280`), `batch=1`/GPU (`global_batch=8`), FSDP2 BF16 + FP32 master/AdamW; paired A-B-A `check --final` (2 warmup + 2×4 timed steps) |
| Validation | **PASS (Tier N1, statistical equivalence)** — Gate 2: `71,008` tensors checked (`0` exact failures, `0` dtype changes); Gate 3 (6-step paired deterministic trajectory, `±3σ` vs 6-seed frozen ref): `loss_tail = -0.034σ`, `gate_top10_step1 = -0.350σ`. Extended **24-step (6-epoch)** paired training validation (`global_batch=8` on 4× MTT S5000 × `grad_accum=2`): loss curve `Pearson r = 0.999995`, `mean \|Δloss\| = 6.36e-5`, held-out step-24 eval MSE `0.014753` vs `0.014785` (`sp=0.80`, `0.22%` rel diff) and `0.015232` vs `0.015236` (`sp=0.00`, `0.027%` rel diff) |

All custom TileLang-MUSA block-sparse VSA kernels and pure-scalar MUSA C++ fused norms, RoPE, GELU+bias, VSA pre/post, and 1-pass FP32 AdamW kernels were written from scratch in a strict read-only 10-hour sandbox (Antigravity + Gemini 4 Neon (XHigh)), lifting effective MFU (`@500T` BF16) from `7.65%` to `40.39%` and cutting kernel launches per step from `34,054` to `4,470` (`-86.9%`). Gate 3 also caught a real `lse < -127` `NaN` in an unmasked `R12a` `dQ` candidate that had passed Gate 2 bitwise, leading to the bitwise-exact clamp-safe `R12` kernel (`3258fd7`).

[Code & reproduction README ↗](https://github.com/JoeyXuquant11/Faster-Wan22-VSA-MUSA) · [Optimization trace ↗](https://github.com/JoeyXuquant11/Faster-Wan22-VSA-MUSA/blob/main/TRACE.md) · [24-step E2E validation ↗](https://github.com/JoeyXuquant11/Faster-Wan22-VSA-MUSA/blob/main/docs/e2e_validation.md) · [Final check JSON ↗](https://github.com/JoeyXuquant11/Faster-Wan22-VSA-MUSA/blob/main/task/final_check.json)

## Faster-SANA-WM-MUSA

**SANA-WM Stage-1 bidirectional 720p FSDP2 training** · contributed by [@JoeyXuquant11](https://github.com/JoeyXuquant11)

| Item | Result |
|---|---|
| Speedup | **4.85×** (`11.502 → 2.370 s/iter`, exact `4.8543×`, `ref_a 11.462 s`, `ref_b 11.542 s`, spread `0.69%`) |
| Hardware | 4 × Moore Threads MTT S5000 (80 GiB HBM/GPU, MUSA 5.2.0) |
| Measurement scope | Upstream `NVlabs/Sana @ 27303b8` (`SanaMSVideoCamCtrl_1600M_P1_D20`, 2.66B params: 15 bidirectional GDN+UCPE + 5 Softmax+UCPE blocks, `GLUMBConvTemp` FFN, real published Stage-1 DiT weights + frozen online `gemma-2-2b-it`), 193 frames (`704×1280`, `N=22,000`), `batch=1`/GPU (`DP=4` FSDP2), BF16 + `fp32_attention` + FP32 master/AdamW; paired A-B-A `check --final` (3 warmup + 2×5 timed steps) |
| Validation | **PASS (Tier N1, statistical equivalence)** — Gate 2: `33,176` tensors checked (`0` exact failures, `0` dtype changes); Gate 3 (6-step paired deterministic trajectory, `±3σ` vs 6-seed frozen ref): `train_loss = -0.018σ`, `param_disp_l2 = +0.413σ`, `step_disp_top1pct = -0.445σ`. Extended **48-step (3-epoch)** paired training validation on native 4× MTT S5000: loss curve `Pearson r = 0.999800`, `mean \|Δloss\| = 1.36e-3` (`0.5377 → 0.4357` vs `0.5376 → 0.4338`), full 2.66B parameter checkpoint parity across all 850 tensors (`rel L2 = 2.48e-4` / `0.025%`, global update cosine similarity `0.9130`) |

All ~12,500 lines of custom MUSA C++ kernels (`Sana/diffusion/model/musa_ops/`: fused bidirectional GDN+UCPE, `GLUMBConvTemp` with backward `y_recomp`, block fusions, fast `Gemma-2-2B-IT`, and 1-pass `float4` FP32 AdamW+clip) plus a 16-byte-aligned FSDP2 collective fix (eliminating a `10.7×` unaligned MCCL `AllGather` slowdown) were written from scratch in a strict read-only 10-hour sandbox (Antigravity + Gemini 4 Neon (XHigh)), lifting effective MFU (`@500T` BF16) from `7.79%` to `37.82%` and cutting kernel launches per step from `74,279` to `6,195` (`-91.7%`).

[Code & reproduction README ↗](https://github.com/JoeyXuquant11/Faster-SANA-WM-MUSA) · [Optimization trace ↗](https://github.com/JoeyXuquant11/Faster-SANA-WM-MUSA/blob/main/TRACE.md) · [48-step E2E validation ↗](https://github.com/JoeyXuquant11/Faster-SANA-WM-MUSA/blob/main/docs/e2e_validation.md) · [Final check JSON ↗](https://github.com/JoeyXuquant11/Faster-SANA-WM-MUSA/blob/main/task/final_check.json)

## MovieRoll

**MovieRoll-Distilled 1-minute consumer-GPU video generation (`1,441` frames, `864×480 @ 24 fps`, T2V & I2V)** · by [@yunyangge](https://github.com/yunyangge), merged upstream in [Tencent-Hunyuan/MovieRoll@993e5d3](https://github.com/Tencent-Hunyuan/MovieRoll/commit/993e5d3)

| Item | Result |
|---|---|
| Speedup | **3.25×** in `32gb` mode (`553.9 → 170.2 s`, `25.27 GiB` peak VRAM) · **2.55×** in untiled `8gb` mode (`553.9 → 217.4 s`, **7.13 GiB** peak VRAM) |
| Hardware | 1 × NVIDIA RTX 5090 (32 GB); consumer GPU presets span `8gb` / `12gb` / `16gb` / `24gb` / `32gb` |
| Measurement scope | Same prompt, warm DiT rollout + untiled streaming VAE decode + MP4 write for 1-minute (`1,441` frames, `864×480 @ 24 fps`) generation against the lossless BF16 + SDPA + FP16 cuDNN VAE baseline (`553.9 s`, `27.46 GiB`; BF16 + FA2 + FP16 cuDNN VAE is `551.4 s`). Intermediate configs: BF16 + SageAttention + FP8 VAE (`356.3 s`, **1.55×**, `17.37 GiB`), INT8 AdaLN-128 + SageAttention + FP8 VAE (`229.1 s`, **2.42×**, `22.95 GiB`) |
| Validation | **Tier N2 (inference-only precision / sparsity optimization)** — combines offline rowwise INT8 W8A8 + AdaLN-128 folding, SpargeAttn `stable` structured sparse attention (keeping clean KV writes, KV rebuilds, and event-switch transitions dense), and untiled fused FP8 streaming VAE. Outputs are not bitwise identical to the BF16 baseline; lossless BF16 fused fast path remains available out of the box, and INT8 weights are explicitly guarded from training entry points |

End-to-end single-GPU consumer optimization assisted by the ResearchBoost-Agent workflow: fused Triton/NVRTC DiT kernels (`fused_int8`, `fused_layernorm`, `fused_streaming`), packed single-sample attention, KV slot reuse with async DtoH and two-slot async block offloading, offline rowwise INT8 W8A8 quantization with AdaLN-128 folding (`movieroll/scripts/quantize_int8.py`), SpargeAttn layered `stable` sparse attention with dense KV/event-transition protection, and an untiled fused NDHWC FP8/FP16 streaming VAE with host-staged low-memory decoding (avoiding spatial tiling seams even at `7.13 GiB` peak VRAM).

[Code & README ↗](https://github.com/Tencent-Hunyuan/MovieRoll#int8-8gb) · [Upstream commit `993e5d3` ↗](https://github.com/Tencent-Hunyuan/MovieRoll/commit/993e5d3) · [Pre-quantized weights (Hugging Face) ↗](https://huggingface.co/yunyangge/MovieRoll)

## SolarWM-H3

**SolarWM-H3 (MiniMax-H3 33B three-stage interactive world-model training)** · by [@GONGSHUKAI](https://github.com/GONGSHUKAI), merged upstream in [SolarWM#25](https://github.com/Junchao-cs/SolarWM/pull/25)

| Item | Result |
|---|---|
| Speedup | **Stage0.5 FM:** **1.85×** (`35.64 → 19.24 s/step`, exact `1.8524×`, ref spread `0.05%`) <br>**Stage1 TF-AnyFlow:** **2.12×** (`95.81 → 45.15 s/step`, exact `2.1219×`, ref spread `0.05%`) <br>**Stage2 SGF:** **1.88×** (`79.69 → 42.45 s/outer step`, exact `1.8774×`, ref spread `0.04%`) |
| Hardware | 8 × Hopper GPUs (single node) |
| Measurement scope | Upstream `Junchao-cs/SolarWM @ 0193da0`, released recipes unchanged (`stage0p5-158f-lora384-sp2`, `stage1-158f-lora384-w6-sp2`, `stage2-158f-lora384-w6-sp4`), alternating `ref → cand → ref` timing in one session. Peak allocated VRAM per GPU: Stage0.5 `78.0 → 101.0 GiB` (reserved `90.7 → 116.5 GiB`), Stage1 `97.8 → 92.2 GiB` (reserved `125.3 → 125.1 GiB`), Stage2 `116.5 → 112.8 GiB` (reserved `132.6 → 132.6 GiB`) |
| Validation | **PASS (Tier N1, statistical equivalence)** across all three stages: identical structure & bitwise-identical first batches per rank; two-step deterministic runs match RNG states, call counts, invariants, learning rates, tensor names and shapes; training trajectories (loss, grad norm, weight updates) stay within `3σ` of six reference seeds in every stage; 38 CUDA unit tests (`tests/backends/minimax_h3/test_speedup_*.py`) |

All optimizations are opt-in behind `SOLARWM_H3_*` environment variables inside the MiniMax-H3 backend (default-off runs upstream code paths unchanged). They combine cuDNN fused SDPA for Stage0.5, Stage1, and Stage2 critic/rollout paths, per-run dense cuDNN segment attention replacing FlexAttention for the Stage1 W6 mask, prefix K/V reuse across Stage1 AnyFlow targets and Stage2 rollout denoising steps, single-pass camera/PRoPE/rotary planning and coalesced Triton PRoPE/MM-RoPE kernels, fused Triton RMSNorm+AdaLN, gated residual, Q/K RMSNorm+rotary, and SwiGLU kernels, streamlined PEFT LoRA with GEMM-epilogue `addmm`, single-copy Triton block-transpose Ulysses all-to-all packing, and selective activation-checkpointing skips (`SAVED_ATTENTION_BLOCKS`, `NO_AC_BLOCKS`, which can be lowered or unset on smaller-VRAM GPUs).

Stage2 deliberately keeps FlashAttention-2 for the student's replay and score forwards (`SOLARWM_H3_CUDNN_STAGES=stage0p5,stage1`): because the student's DMD gradient is the difference of two nearly identical score evaluations (critic and teacher), switching that path to cuDNN shifted student weight updates by ~3.5 reference seed standard deviations and was rejected by the trajectory gate.

[Code & project README ↗](https://github.com/Junchao-cs/SolarWM) · [Speedup switches & verification guide ↗](https://github.com/Junchao-cs/SolarWM/blob/main/docs/solar_wm/backends/minimax-h3-speedups.md) · [Pull request & review ↗](https://github.com/Junchao-cs/SolarWM/pull/25)

## Faster-SelfForcing

**Self-Forcing video DMD training**

| Item | Result |
|---|---|
| Speedup | **2.08×** |
| Hardware | 2 × H200 |
| Measurement scope | Video DMD training |
| Validation | Statistical equivalence |



[Code & project README ↗](https://github.com/AI4AI-for-Anything/Faster-SelfForcing) · [Detailed evidence ↗](https://github.com/AI4AI-for-Anything/Faster-SelfForcing/blob/main/docs/training.md)

## Faster-ForgeWM

**ForgeWM Stage-1 Causal Teacher-Forcing & Stage-3 4-Step DMD Distillation (`Wan2.1-1.3B` + `ActionModule`)** · contributed by [@asdfo123](https://github.com/asdfo123)

| Item | Result |
|---|---|
| Speedup | **2.01×** Stage-1 (`10.3734 → 5.1625 s/iter`, exact `2.0094×`, `ref_a 10.3439 s`, `ref_b 10.4029 s`, spread `0.57%`) / **2.06×** Stage-3 DMD (`16.7171 → 8.1025 s/iter`, exact `2.0632×`, `ref_a 16.7522 s`, `ref_b 16.6819 s`, spread `0.42%`) |
| Hardware | Stage-1: 2 × NVIDIA H20 (96 GB, NVLink); Stage-3 DMD: 4 × NVIDIA H20 (96 GB, NV18 NVLink). Both require `>80 GB` GPUs under shipped switches. |
| Measurement scope | Upstream `asdfo123/ForgeWM @ a922c6b`, 81-frame `352×640` video latents, `batch=1`/GPU, BF16 compute + FP32 master/AdamW, live A-B-A `check --final` (`5` warmup + `2×10` timed iterations). Stage-1: `configs/stage1_teacher_forcing.yaml` (30-layer `CausalWan` + 30-block `ActionModule`, FSDP full-shard). Stage-3 DMD: `configs/stage3_dmd.yaml` (`CausalWanModel` generator + `real_score` / `fake_score` with 15-block `ActionModule`, 5:1 critic/generator cadence, 4-step Self-Forcing KV-cache rollout, exact `exit_flags` stream match). |
| Validation | **PASS (Tier N1, statistical equivalence)** on both stages. **Stage-1:** Gate 2 reported `INCORRECT` (`10,662 / 17,084` tensors over threshold, `6,422` bitwise identical, `0` exact/dtype failures); Gate 3 (30-step paired trajectory, seed `1001`, 7 endpoints vs 6-seed frozen σ) passed within `0.06σ–0.62σ` (`±3σ`); LOO calibration `0/7` variant rejections, `0/7` `lr × 1.02` control passes; default-off `PASS N0` (`17,084/17,084`). **Stage-3 DMD:** Gate 2 reported `INCORRECT` (`17,704 / 35,834` tensors over threshold, `18,130` bitwise identical, `0` exact/dtype failures); Gate 3 (20-step paired trajectory, seed `1001`, 9 endpoints) passed within `0.005σ–1.113σ` (`±3σ`); LOO calibration `0/7` variant rejections, `0/14` control passes (`lr × 1.10`, no-CFG); default-off `PASS N0` (`35,834/35,834`). |

Two independent optimization campaigns against frozen 4-gate judges (all optimizations opt-in via environment variables):

- **Stage-1 Teacher-Forcing (`Faster-ForgeWM`):** Combines causal zero-padded VAE prefix caching, frame-exact `channels_last_3d` VAE convs/norms, SM90 FA3 cross-attention and exact block-causal Teacher-Forcing self-attention, batched `ActionModule` with algebraic `mouse_mlp` split and fused Triton mouse/keyboard attention, fused Triton DiT ops (`RMSNorm+3D RoPE`, `AdaLN`, `GatedResidual`), fused FFN GELU+Linear recompute, and async pinned-memory CPU activation offload (`0` gradient checkpointing). On 4 × H20 40-step E2E validation (with saves at steps 20 and 40), steady-state speedup is `2.05×` (`10.458 → 5.100 s/iter`), total wall-clock `1.61×` (`672.3 → 418.3 s`), loss Pearson `r = 0.999884`, `1,399/1,399` tensors strictly reloaded (`rel L2 = 0.259%`, global update cosine `0.6766`). Independent review on 2 × L20X reproduced **2.19×** (`4.79 → 2.19 s/iter`, reserved `35 → 89 GiB`) with 20-step `cand vs ref` update cosine (`0.809 / 0.822`) inside `ref vs ref` (`0.747 / 0.832`).
- **Stage-3 4-Step DMD (`Faster-ForgeWM-DMD`):** Combines steady-state VAE prefix caching and cone-of-influence `channels_last_3d` Triton VAE kernels, partial/sub-block `fake_score` checkpointing, FSDP multi-forward unshard hold + ZeRO-2 `SHARD_GRAD_OP` + `forward_prefetch`, BF16 pre-cast frozen `real_score`, host KV-cache indices, SM90 FA3 on H20, dense keyboard attention + fused Triton `tiny_seq_attn` for mouse, fused Triton QK-norm+RoPE/ActionModule/AdaLN/gated-residual ops, and zero-copy strided views/direct `no_grad` KV-cache writes (lifting GPU busy to `94.0%` and cutting NCCL `AllGather` calls from `3,083` to `202`). Roughly `~1.16×` of the H20 gain (`13.2727 → 11.4793 s/iter` in Round 4) comes from fixing upstream's narrow Hopper device-name check (`wan/modules/attention.py:13`) that missed SM90 H20, plus direct `flash_attn_func` dispatch. On 4 × H20 25-step E2E validation (5 DMD cycles + step-25 FSDP save), steady-state speedup is `2.06×` (`17.9657 → 8.7406 s/iter`), wall-clock `1.52×` (`638.92 → 419.71 s`), `generator_loss` Pearson `r = 0.999058`, `1,114/1,114` tensors strictly reloaded (`rel L2 = 0.0133%`, global update cosine `0.5907`). Independent review on 4 × L20X reproduced **2.24×** (reserved `75.7 → 94.7 GiB`); step-0 generator-gradient difference (`cos 0.65–0.88`) matched switching the unmodified reference VAE from BF16 to FP32 (`cos 0.63–0.85`).

**Caveats:** Shipped switches trade memory for speed and **do not fit on 80 GB GPUs** — Stage-1 peaks at `~86–89 GiB` reserved VRAM (`86.32 GiB` on 2 × H20, `89 GiB` on 2 × L20X) plus up to `~47 GiB` pinned host RAM per rank for CPU offload; Stage-3 peaks at `~94–95 GiB` reserved VRAM (`93.73 GiB` on 4 × H20, `94.7 GiB` on 4 × L20X). Candidate runs are not strictly deterministic end-to-end and can vary slightly across identical reruns. In Stage-3, `ema_start_step: 200` means EMA updates were not exercised in the 20/25-step runs, and no generation-quality evaluation was run. A post-judge commit on `Faster-ForgeWM-DMD` guards persistent `crossattn_cache` with `torch.is_grad_enabled()` in `wan/modules/model.py` so `gradient_checkpointing: false` retains K/V and image-embedding gradients (the shipped `gradient_checkpointing: true` config already bypasses that cache under grad). Both repos keep `bench/bench.json` byte-frozen for `8/8` `verify_case.py` reproducibility and provide portable templates at `configs/bench.example.json`. Note: Stage-1's raw `.jsonl` session log predated `export_case_trace.sh` and was reclaimed on the host (waived for this historical run; complete 9-round `WORK_LOG.md`, sanitized `agy_turn_1.txt`, and `judge.sha256` 22/22 are preserved in `rba-trace/`); Stage-3 includes the full sanitized `agy` session archive (`01-agy.sanitized.jsonl.gz`) and `judge.sha256` (24/24).

- **Stage-1:** [Code & README ↗](https://github.com/asdfo123/Faster-ForgeWM) · [Final check JSON ↗](https://github.com/asdfo123/Faster-ForgeWM/blob/main/results/final_official/check.json) · [Measurement report ↗](https://github.com/asdfo123/Faster-ForgeWM/blob/main/docs/measurement.md) · [E2E validation ↗](https://github.com/asdfo123/Faster-ForgeWM/blob/main/docs/e2e_validation.md) · [Work log ↗](https://github.com/asdfo123/Faster-ForgeWM/blob/main/rba-trace/WORK_LOG.md) · [Trace bundle ↗](https://github.com/asdfo123/Faster-ForgeWM/tree/main/rba-trace) · [RBA case #50](https://github.com/DAGroup-PKU/ResearchBoost-Agent/issues/50)
- **Stage-3 DMD:** [Code & README ↗](https://github.com/asdfo123/Faster-ForgeWM-DMD) · [Final check JSON ↗](https://github.com/asdfo123/Faster-ForgeWM-DMD/blob/main/results/final_official/check.json) · [Measurement report ↗](https://github.com/asdfo123/Faster-ForgeWM-DMD/blob/main/docs/measurement.md) · [E2E validation ↗](https://github.com/asdfo123/Faster-ForgeWM-DMD/blob/main/docs/e2e_validation.md) · [Work log ↗](https://github.com/asdfo123/Faster-ForgeWM-DMD/blob/main/rba-trace/WORK_LOG.md) · [Trace bundle ↗](https://github.com/asdfo123/Faster-ForgeWM-DMD/tree/main/rba-trace) · [RBA case #53](https://github.com/DAGroup-PKU/ResearchBoost-Agent/issues/53)

## Faster-MiniMax-H3

**MiniMax-H3 FL2VA LoRA fine-tuning** · contributed by [@2018cx](https://github.com/2018cx)

| Item | Result |
|---|---|
| Speedup | **1.8570×** (117.318886 → 63.176236 s / optimizer step) |
| Hardware | 8 × NVIDIA H20 |
| Measurement scope | BF16 FL2VA LoRA / ZeRO-3, batch 1 per rank, approximately 33,750 packed tokens per sample; two-update frozen reference/candidate/reference check |
| Validation | **PASS** — repaired Round 50; reference and optimized arms each ran 50 optimizer steps at seeds 424242, 424243 and 424244 (six arms total); all eight loss/gradient comparisons passed `|standardized mean difference| ≤ 2.0` |

The original Round 19 candidate measured **1.869055×** in the short speed check but was rejected by the separate trajectory gate: finite optimized-gradient spikes drove the step-25 full-LoRA-gradient comparison to **142,950.33** standardized units. Targeted replay diagnostics found that checkpoint inference and replay could select different compiled Q/K RMSNorm variants for identical inputs on five of eight ranks. The repair shares one detached compiled Q/K forward across both modes while preserving the compiled first-order derivative. Round 50 then passed the authoritative speed check at **1.8570097438×** and the fresh three-seed validation. This establishes short-trajectory agreement only, not full convergence or generated-output quality.

[Code & project README ↗](https://github.com/2018cx/Faster-MiniMax-H3) · [Related DiffSynth implementation ↗](https://github.com/2018cx/Faster-DiffSynth-H3) · [Performance and repair audit ↗](https://github.com/2018cx/Faster-MiniMax-H3/blob/main/docs/repair-results.md) · [Six-arm validation ↗](https://github.com/2018cx/Faster-MiniMax-H3/blob/main/docs/repaired-validation-results.md) · [Machine-readable evidence ↗](https://github.com/2018cx/Faster-MiniMax-H3/blob/main/docs/performance-data/repaired-validation.json)
