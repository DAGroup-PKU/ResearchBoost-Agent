# MLLM

[← All results](README.md) · [ResearchBoost-Agent](../../README.md#results)

7 projects · [LLaVA](#faster-llava) · [BAGEL](#faster-bagel) · [R3](#faster-r3) · [LLaVA-OneVision-2](#llava-onevision-2) · [LLaVA-OV-2.5](#llava-onevision-25) · [MetaQuery](#faster-metaquery) · [Qwen3-VL](#faster-qwen3vl)

## Faster-LLaVA

**LLaVA-1.5-7B stage-2 fine-tuning**

| Item | Result |
|---|---|
| Speedup | **3.12×** [bench run](https://ai4ai-for-anything.github.io/blog/rsi-infra-bench/leaderboard/t-llava-gneon.html) · **2.39×** released code |
| Hardware | 2 × H200 (bench) · 4 × H20 (released code) |
| Measurement scope | Stage-2 fine-tuning |
| Validation | Statistical equivalence |

The bench run is the best judged result on [RSI-Infra Bench](https://ai4ai-for-anything.github.io/blog/rsi-infra-bench/leaderboard/index.html) so far, by Gemini 4 Neon in ten hours (tier N1).



### Further results

After one epoch of fine-tuning, scores on four benchmarks differ from the released official weights by **−0.50 to +0.44 points**.

[Code & project README ↗](https://github.com/AI4AI-for-Anything/Faster-LLaVA) · [Detailed evidence ↗](https://github.com/AI4AI-for-Anything/Faster-LLaVA/blob/main/docs/h20-results.md)

## Faster-BAGEL

**7B-MoT SFT · BF16 compute, no FP8**

| Item | Result |
|---|---|
| Speedup | **2.50×** [bench run](https://ai4ai-for-anything.github.io/blog/rsi-infra-bench/leaderboard/t-bagel_sft-gneon.html) · **1.82×** released code |
| Hardware | 4 × H200 (bench) · 8 × Hopper 80GB (released code) |
| Measurement scope | Bench: 10,240 packed tokens per GPU · Released code: about 4,096 packed tokens per GPU, 1.4367 → 0.7873 s/step |
| Validation | Statistical equivalence |

The bench run is the best judged result on [RSI-Infra Bench](https://ai4ai-for-anything.github.io/blog/rsi-infra-bench/leaderboard/index.html) so far, by Gemini 4 Neon in ten hours (tier N1).

The released code was validated over 2,000 steps × 4 seeds, with 2σ trajectory checks and held-out VLM cross-entropy evaluation.

[Code & project README ↗](https://github.com/AI4AI-for-Anything/Faster-BAGEL) · [Detailed evidence ↗](https://github.com/AI4AI-for-Anything/Faster-BAGEL/blob/main/docs/judge.md)

## Faster-R3

**BAGEL 7B-MoT Tree-RL**

| Item | Result |
|---|---|
| Speedup | **2.41×** [bench run](https://ai4ai-for-anything.github.io/blog/rsi-infra-bench/leaderboard/t-r3-opus.html) · **2.08×** released code |
| Hardware | 4 × H200 (bench) · 8 × H100 80GB (released code) |
| Measurement scope | One RL step: rollout, GenEval reward service and optimizer · Released code: 24.72 → 11.87 s/RL step |
| Validation | Bitwise identical · Released code: 14 deterministic steps on 8 ranks |

The bench run is the best judged result on [RSI-Infra Bench](https://ai4ai-for-anything.github.io/blog/rsi-infra-bench/leaderboard/index.html) so far, by Claude Opus 5.5 in ten hours (tier N0).

The released code was measured over 16 steps, with 10 warmup steps and three paired timing windows. Recorded training items match bitwise over 14 deterministic steps on all eight ranks.

### Further results

The **2.08×** result includes GenEval reward-service improvements. With the optimized reward service on both sides, the training code alone achieves **1.88×**.

[Code & project README ↗](https://github.com/AI4AI-for-Anything/Faster-R3) · [Detailed evidence ↗](https://github.com/AI4AI-for-Anything/Faster-R3/blob/main/docs/judge.md)

## LLaVA-OneVision-2

**LLaVA-OneVision-2-4B quick-start SFT · one epoch** · by [@GONGSHUKAI](https://github.com/GONGSHUKAI), merged upstream in [LLaVA-OneVision-2#205](https://github.com/EvolvingLMMs-Lab/LLaVA-OneVision-2/pull/205)

| Item | Result |
|---|---|
| Speedup | **3.0×** on Blackwell · **2.2×** on Hopper |
| Hardware | 8 Blackwell GPUs (`blackwell` preset) · 4 Hopper GPUs (`hopper_80g` preset) |
| Measurement scope | One epoch of the quick-start recipe against the original `main`; MFU 11.6% → 32.5% on Blackwell and 22.1% → 45.5% on Hopper |
| Validation | Statistical equivalence |

The speedups are opt-in switches covering activation recomputation, FlashAttention-4 attention, Triton-fused kernels, host-sync removal and cross-rank load balancing; `OV2_PRESET` loads the preset for each GPU architecture. Each change was kept only if training stayed bitwise identical to `main` or within its seed-to-seed variation. With no switch set, training is bitwise identical to `main` (28,260 tensors over the first three iterations). After one epoch, loss on a fixed evaluation batch was 0.5782 (Blackwell) and 0.5781 (Hopper) with the presets, against 0.5788 and 0.5783 for `main` on the same GPUs. Multi-node training with tensor and pipeline parallelism also runs with the speedups.

The `hopper_80g` preset keeps peak memory at 74.8 GiB per GPU; it was timed on Hopper GPUs with more than 80 GB and has not yet run on 80 GB cards. The `blackwell` preset peaks at 157.6 GiB per GPU.

[Code & project README ↗](https://github.com/EvolvingLMMs-Lab/LLaVA-OneVision-2#training-acceleration) · [Switches & presets ↗](https://github.com/EvolvingLMMs-Lab/LLaVA-OneVision-2/blob/main/docs/faster_training.md) · [Pull request & review ↗](https://github.com/EvolvingLMMs-Lab/LLaVA-OneVision-2/pull/205)

## LLaVA-OneVision-2.5

**LLaVA-OneVision-2.5 (4B Dense 131k & 35B-A3B MoE 102k SFT)** · by [@GONGSHUKAI](https://github.com/GONGSHUKAI), merged upstream in [LLaVA-OneVision-2.5#217](https://github.com/EvolvingLMMs-Lab/LLaVA-OneVision-2.5/pull/217)

| Item | Result |
|---|---|
| Speedup | **OV2.5-4B Dense:** **2.61×** bench (`24.05 → 9.23 s/it`) · **2.37×** 1,000-iter E2E (`18.51 → 7.81 s/it`; 24-node est. **3.14×**) <br>**OV2.5-35B-A3B MoE:** **2.53×** bench (`17.425 → 6.898 s/it`) · **2.55×** 1,000-iter E2E (`16.545 → 6.476 s/it`; 64-GPU est. **2.89×**) |
| Hardware | 8 × NVIDIA B200 (180 GiB HBM, Blackwell `sm100`) |
| Measurement scope | Hybrid-attention Qwen3.5 GatedDeltaNet + full attention + ViT + Muon recipes on production stage-3 packed fixtures: 4B Dense (`TP=4 + SP + GDN head-parallel, DP=2, GBS=4, seq=131,072`, MFU `2.94% → 6.96%`, peak allocated HBM `48.2 → 45.8 GiB`, reserved `50.3 → 47.8 GiB`, NVML `55.0 → 52.0 GiB`) and 35B-A3B MoE (`TP=1, EP=8, DP=8, GBS=8`, 256 experts top-8, `seq=102,400`, MFU `5.58% → 14.26%`, peak allocated HBM `146.12 → 141.16 GiB`, cross-rank arrival excess `E[max8]` `4.02 → 0.118 s`) |
| Validation | Statistical equivalence — 1,000-iteration E2E runs match baseline `lm_loss`, MoE `load_balancing_loss`, and `grad_norm` inside run-to-run variance with zero skipped or NaN steps; default-off runs baseline unchanged |

Every optimization sits behind opt-in `OV_2_5_OPT_*` environment variables (strictly isolated from OV2.0's `OV2_OPT_*` switches) and is loaded via `OV_2_5_PRESET=ov25_4b` or `OV_2_5_PRESET=ov25_35b_a3b`:

- **Shared infrastructure & Blackwell kernels:** host-sync-free batch metadata and device-side fp64 grad-norm clipping, deferred logging all-reduces, Blackwell (`sm100`) TMA Triton varlen causal GQA `head_dim=256` attention with branchless 3-phase `dKdV` backward, detached `(o, lse)` caching across activation checkpointing, parameterized coalesced Triton GDN QKVZ/conv/gate-beta layout kernels, vocab-parallel masked chunked bf16 linear + fp32 online-softmax CE on active labels only, bitwise-exact Triton ViT RoPE, and deterministic quadratic-cost (`n + n^2/C`) LPT vision DP balancing.
- **4B Dense (`ov25_4b`):** hybrid Local-TP / TP4-no-SP ViT execution (eliminating per-layer ViT TP collectives on normal chunks), Blackwell TMA Triton non-causal `head_dim=64` ViT attention, fused ViT QKV unpack + interleaved RoPE, and cuBLAS row-bias epilogue fusion; also achieves **2.80× / 2.37×** at GBS 2 / 8.
- **35B-A3B MoE (`ov25_35b_a3b`):** batched all-to-all distributed Muon with chunked Newton-Schulz, `sm100`-tuned FLA GDN configs, single-pass Triton zero-centered RMSNorm, sync-free `nonzero_static` + deterministic atomic-free gather-sum MoE permute/unpermute, fused Triton `E=256, K=8` top-k softmax router, `L^2` LPT LM-attention DP balancing across 8 GQA slices (cutting `E[max8]` / `E[max64]` arrival excess by ~34–44×), and budgeted bitwise-exact detached GDN checkpoint caching.

[Code & project README ↗](https://github.com/EvolvingLMMs-Lab/LLaVA-OneVision-2.5#training-acceleration) · [OV2.5 speedup guide & switches ↗](https://github.com/EvolvingLMMs-Lab/LLaVA-OneVision-2.5/blob/main/docs/faster_training_ov25.md) · [Pull request & review ↗](https://github.com/EvolvingLMMs-Lab/LLaVA-OneVision-2.5/pull/217)

## Faster-MetaQuery

**MetaQuery-B text-to-image pretraining · LLaVA-OneVision-0.5B + Sana-1.6B** · by [@RuiyangSi](https://github.com/RuiyangSi)

| Item | Result |
|---|---|
| Speedup | **2.62×** |
| Hardware | 2 × NVIDIA B300 (Blackwell, sm_103) |
| Measurement scope | 4.826 → 1.843 s per optimizer step, steady state (reference → candidate → reference) · upstream `llavaov0p5_sana` recipe, 64 images per GPU, gradient accumulation 4 |
| Validation | Statistical judge PASS (tier N1) · 200-step paired trajectory, all 7 endpoints within 0.09–1.81σ |

The final check timed original → optimized → original as independent `torchrun` processes with cold compile caches: 5 warm-up steps, then two 10-step windows; the two original runs differ by 0.06%. Gate 3 trained 200 steps from the first frozen seed, and its seven endpoints (loss, mean and top-1% parameter update) lie 0.09–1.81σ from the original, where σ is the original's spread over six seeds. The judge's evaluator hash is the same in the acceptance runs before optimization and in the final check. Measured with PyTorch 2.9.1 and CUDA 13.0; upstream pins PyTorch 2.3, which has no kernels for this GPU.

Twelve commits change four files and leave the recipe unchanged. They compile the frozen VAE encoder and every activation-checkpointed layer together with its checkpoint (Sana blocks, connector, MLLM decoder layers), keep GEMM and attention outputs under selective activation checkpointing, use cuDNN attention for the fixed-shape layers and mask-free causal FlashAttention for left-padded text prompts (by rotating padding to the right while preserving original `position_ids`), remove host syncs, and tune the compiled kernels with Inductor's coordinate descent. Compilation accounts for 2.58 s of the 2.98 s saved per step. Peak allocated memory rises from 51.0 to 65.9 GiB per GPU.

The correctness gates run with deterministic algorithms, under which PyTorch does not select cuDNN attention and the code skips coordinate-descent tuning. These two changes, about 0.11 s per step, are in the timing but were not exercised by gate 3. cuDNN attention was compared separately with an fp64 reference: its output error equals the original kernels' and its gradient error is 2.4e-3 against 2.9e-3. No training run longer than the 200-step trajectory was made.

[Code & project README ↗](https://github.com/RuiyangSi/Faster-MetaQuery) · [Detailed evidence ↗](https://github.com/RuiyangSi/Faster-MetaQuery/blob/main/rba/README.md)

## Faster-qwen3vl

**Full-parameter supervised fine-tuning of Qwen3-VL-2B-Instruct on ALLaVA** · by [@Lau-pq](https://github.com/Lau-pq)

| Item | Result |
|---|---|
| Speedup | **11.05×** |
| Hardware | 1 × NVIDIA L20 (48 GB) |
| Measurement scope | Steady-state optimizer updates, 2.8134 → 0.2546 s (reference → candidate → reference, 20 warm-up updates and three 32-update windows per run) |
| Validation | Harbor PASS / N2 on both required seeds. All 625 gradient tensors matched synchronized execution in the multi-group regression. |

The 11.051× speedup is relative to the case reference with micro-batch size 1, eight accumulation steps and gradient checkpointing enabled. The optimized trainer retains activations, fuses CUDA kernels, pairs compatible operations across examples and overlaps vision work with the decoder. It preserves per-example loss weighting. Grouping weight-gradient sums in FP32 changes BF16 rounding points (N2). Packing all eight examples together changed the loss and was rejected.

After the 10-hour Opus 5.5 run, review uncovered a race across groups and a cuBLASLt accumulation bug. The reported replay includes both fixes and requires both seeds to pass. On shorter sequences on L20X, reviewers separately measured about 1.8× over upstream batch size 8 with checkpointing disabled and slightly different loss normalization. End-to-end training time and downstream quality were not measured.

[Code & project README ↗](https://github.com/Lau-pq/Faster-qwen3vl) · [Work log ↗](https://github.com/Lau-pq/Faster-qwen3vl/blob/main/rba-trace/WORK_LOG.md) · [Optimization trace ↗](https://github.com/Lau-pq/Faster-qwen3vl/tree/main/rba-trace) · [Harbor verdict](https://github.com/Lau-pq/Faster-qwen3vl/blob/main/rba-trace/final_check.json) · [Judged source](https://github.com/Lau-pq/Faster-qwen3vl/tree/004c6df5f7ad0fe3e22873f46b7ea8dc92862e0a) · [Regression tests and controls](https://github.com/Lau-pq/Faster-qwen3vl/tree/main/audit) · [RBA case #48](https://github.com/DAGroup-PKU/ResearchBoost-Agent/issues/48)
