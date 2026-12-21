# MLLM

[← All results](README.md) · [ResearchBoost-Agent](../../README.md#results)

6 projects · [LLaVA](#faster-llava) · [BAGEL](#faster-bagel) · [R3](#faster-r3) · [LLaVA-OneVision-2](#llava-onevision-2) · [MetaQuery](#faster-metaquery) · [Qwen3-VL](#faster-qwen3vl)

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
| Speedup | **11.051×** |
| Hardware | 1 × NVIDIA L20 (48 GB) |
| Measurement scope | Steady-state optimizer updates, 2.8134 → 0.2546 s (reference → candidate → reference, 20 warm-up updates and three 32-update windows per run) |
| Validation | Harbor PASS / N2 on both required seeds. All 625 gradient tensors matched synchronized execution in the multi-group regression. |

The 11.051× speedup is relative to the case reference with micro-batch size 1, eight accumulation steps and gradient checkpointing enabled. The optimized trainer retains activations, fuses CUDA kernels, pairs compatible operations across examples and overlaps vision work with the decoder. It preserves per-example loss weighting. Grouping weight-gradient sums in FP32 changes BF16 rounding points (N2). Packing all eight examples together changed the loss and was rejected.

After the 10-hour Opus 5.5 run, review uncovered a race across groups and a cuBLASLt accumulation bug. The reported replay includes both fixes and requires both seeds to pass. On shorter sequences on L20X, reviewers separately measured about 1.8× over upstream batch size 8 with checkpointing disabled and slightly different loss normalization. End-to-end training time and downstream quality were not measured.

[Code & project README ↗](https://github.com/Lau-pq/Faster-qwen3vl) · [Work log ↗](https://github.com/Lau-pq/Faster-qwen3vl/blob/main/rba-trace/WORK_LOG.md) · [Optimization trace ↗](https://github.com/Lau-pq/Faster-qwen3vl/tree/main/rba-trace) · [Harbor verdict](https://github.com/Lau-pq/Faster-qwen3vl/blob/main/rba-trace/final_check.json) · [Judged source](https://github.com/Lau-pq/Faster-qwen3vl/tree/004c6df5f7ad0fe3e22873f46b7ea8dc92862e0a) · [Regression tests and controls](https://github.com/Lau-pq/Faster-qwen3vl/tree/main/audit) · [RBA case #48](https://github.com/DAGroup-PKU/ResearchBoost-Agent/issues/48)
