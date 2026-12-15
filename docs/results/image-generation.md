# Image Generation

[← All results](README.md) · [ResearchBoost-Agent](../../README.md#results)

4 projects · [G-STAR](#g-star) · [RAE](#faster-rae) · [DMD2](#faster-dmd) · [JiT](#faster-jit)

## G-STAR

**Text-to-image inference with the public code and weights: G-STAR-Pro-8B (32× compression) and G-STAR-Flash-1.7B (effective 64×), refiner included** · merged upstream in [G-STAR#2](https://github.com/DAGroup-PKU/G-STAR/pull/2)

| Item | Result |
|---|---|
| Speedup | **6.18×** Pro-8B + one-step SR2x refiner (the default) · **2.73×** Pro-8B + 52-step SR2x refiner · **2.72×** Flash-1.7B + g8 refiner |
| Hardware | 1 × H200 |
| Measurement scope | Seconds per image with the model loaded (language model, refiner and VAE decode; loading and the first warm-up image excluded), batch 1, 1024 × 1024 codes, two timed images after one warm-up; reference → optimized → reference in fresh processes: 65.07 → 10.53 s, 138.56 → 50.76 s, 33.25 → 12.21 s |
| Validation | Image codes bit-identical to the reference; refiner pixels within PSNR ≥ 48 dB of the reference (measured 57–59 dB) |

The language model and the DSpark image head run CUDA graphs, fused kernels and Triton replicas of cuBLAS's decode GEMMs that reproduce the reference arithmetic bit for bit, so the image codes are unchanged. The refiner gets a single-sample DiT path, FlashInfer's sm90 attention, large-tile cuBLASLt GEMMs and fused norm kernels; only floating-point rounding changes there. One code path serves both models and is on by default, with automatic fallbacks and a `GSTAR_FAST=0` opt-out. Running `python -m gstar.infer` once for a single image, including model loading, is 2.50× / 2.12× / 1.36× faster with a warm compile cache.

[Code ↗](https://github.com/DAGroup-PKU/G-STAR) · [Pull request ↗](https://github.com/DAGroup-PKU/G-STAR/pull/2)

## Faster-RAE

**Stage-1 decoder + GAN training**

| Item | Result |
|---|---|
| Speedup | **5.41×** |
| Hardware | 2 × H200 |
| Measurement scope | Decoder + GAN step time, weighted 6:2:8 over the training phases: 8,381.01 → 1,547.90 ms per effective iteration · global batch 512 |
| Validation | Statistical equivalence |



### Further results

The earlier optimization run at global batch 128 measured **5.32×** (345.13 ms per step after optimization). On **8 × H20** at global batch 512, step timing improves **3.22×**; a completed 16-epoch run achieves rFID **0.541**, compared with **0.569** for the public checkpoint.

[Code & project README ↗](https://github.com/AI4AI-for-Anything/Faster-RAE) · [Detailed evidence ↗](https://github.com/AI4AI-for-Anything/Faster-RAE/blob/main/docs/h20-results.md)

## Faster-DMD

**DMD2 one-step SD1.5 distillation + GAN**

| Item | Result |
|---|---|
| Speedup | **1.67×** |
| Hardware | 8 × H20 |
| Measurement scope | 29.497 → 17.627 s per iteration, averaged over a 2,000-iteration continuation from the official 39k checkpoint · global batch 2,048 · 16.39 → 9.79 h in total, excluding checkpoint writes |
| Validation | Statistical equivalence (frozen judge, 4 × H20) · FID-30k **8.7030** vs **8.6536** for the baseline (one run each, seed 10) |



### Further results

The frozen judge’s final check on **4 × H20**, global batch 128, measured **1.72×** (3.7368 → 2.1704 s per iteration).

[Code & project README ↗](https://github.com/AI4AI-for-Anything/Faster-DMD) · [Detailed evidence ↗](https://github.com/AI4AI-for-Anything/Faster-DMD/blob/main/docs/h20-results.md)

## Faster-JiT

**JiT-B/16 · ImageNet 256 training**

| Item | Result |
|---|---|
| Speedup | **1.56×** |
| Hardware | 2 × H200-class |
| Measurement scope | 100.02 → 64.04 ms/step |
| Validation | Statistical equivalence |

A separate 40-epoch run on 8 × H100 achieved FID-50K 39.24, compared with baseline 39.07 (one seed per arm).

[Code & project README ↗](https://github.com/AI4AI-for-Anything/Faster-JiT) · [Detailed evidence ↗](https://github.com/AI4AI-for-Anything/Faster-JiT/blob/main/docs/training.md#validation)
