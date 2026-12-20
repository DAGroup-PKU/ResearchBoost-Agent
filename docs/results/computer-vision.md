# Computer Vision

[← All results](README.md) · [ResearchBoost-Agent](../../README.md#results)

6 projects · [TransMorph](#faster-transmorph) · [M3D-CLIP](#faster-m3d-clip) · [fastMRI](#faster-fastmri) · [RF-DETR-Seg](#faster-rf-detr-seg) · [CoTracker3](#faster-cotracker3) · [nnU-Net](#faster-nnunet)

## Faster-TransMorph

**TransMorph 3D brain MRI deformable registration training on IXI** · by [@cai114514](https://github.com/cai114514)

| Item | Result |
|---|---|
| Speedup | **7.28×** (631.04 → 86.72 ms/iteration) vs default upstream on A800; **4.39×** (380.58 → 86.72 ms/iteration) fair speedup vs working FP32-NCC upstream; **5.87×** whole 10-epoch E2E wall speedup (2591.4 → 441.3 s, incl. compilation). Final check `ref_a → cand → ref_b`: 631.09 / 86.72 / 630.99 ms, reference spread 0.01%. Peak memory: 12.09 → 5.59 GiB allocated (−53.7%), 15.73 → 6.74 GiB reserved (−57.2%). |
| Hardware | 1 × NVIDIA A800-SXM4-80GB, CUDA 12.8, PyTorch 2.8.0+cu128, cuDNN 9.10, Triton 3.4.0 |
| Measurement scope | Unsupervised 3D deformable registration (`TransMorph`, 46.8M params) on IXI (`160 × 192 × 224`, batch 1, `NCC_vxm` 9×9×9 + `Grad3d` L2 loss, `Adam(lr=1e-4, amsgrad=True)`). Each sandwich arm ran in a fresh process with cold caches, 10 warmup steps and two 20-step timing windows. |
| Validation | **N2** (statistical; judge records measured tier N1, classified N2 due to `TM_BF16=1` BF16 encoder/decoder/flow autocast and `extra_cuda_cflags=["-O3", "--use_fast_math"]` in `fast_cuda_ext.py`, while master weights, Adam state, `SpatialTransformer`, `NCC_vxm`, and `Grad3d` stay in FP32/FP64). Equivalence and convergence parity are against **working (TF32-off / FP32-NCC) upstream** rather than the broken Ampere TF32 default. Gate 2: 0 violations / 1,884 tensors. Gate 3 (20-step deterministic trajectory at seed 101 vs 6-seed frozen σ, frozen `sigma_k = 4.0`): all 5 endpoints within 3σ, max \|z\| = 2.43σ. Independent reviewer verification on L20X confirmed step-0 gradient alignment vs FP64-NCC (`cos 0.99998`) and 3-epoch multi-seed Dice parity (`0.552–0.588` vs `0.569–0.593`), measuring 17.14× vs default and ~6.2–6.4× vs FP32-NCC upstream. |

Nine optimization rounds (all gated behind off-by-default `TM_*` flags) replaced upstream's 9×9×9 `F.conv3d` `NCC_vxm` (40.6% of baseline time) with a 3-pass separable FP32/FP64 Triton box-sum (`144×` kernel speedup), added multi-block fused `InstanceNorm3d + LeakyReLU`, selective BF16 autocast with `channels_last_3d` and fused `NDHWC` trilinear upsample + skip concatenation, fused `SpatialTransformer` grid-norm/flip and 7-point Laplacian `Grad3d`, custom Triton Tensor Core / CUDA 3D convolutions for small-channel layers, and a unified lazy-compiled CUDA extension (`fast_cuda_ext.py`, `-O3 --use_fast_math`) for Swin V2 and vectorized `uint4` decoder ops.

On Ampere (A800), PyTorch's default `cudnn.allow_tf32=True` causes catastrophic cancellation in upstream `NCC_vxm` (`cos = 0.0951` vs FP64), stalling default upstream near affine raw Dice (`0.279–0.301`). In a 5-arm 10-epoch E2E run (4,030 steps, all checkpoints evaluated with `TM_*` flags OFF in unmodified upstream FP32 inference across 58 IXI Val subjects), `opt` matched/slightly edged working strict-FP32 (`allow_tf32=False`) upstream (`Dice46 0.4945` vs `0.4860`, `VOI30 0.6594` vs `0.6505`, folding `1.52%` vs `1.81%`) at 19.68× steady / 15.83× whole-wall speedup, while BF16 autocast alone gave only 1.17× steady (custom kernels delivered 6.22× on top of BF16).

[Code and reproduction](https://github.com/cai114514/Faster-TransMorph) · [External judge record](https://github.com/cai114514/Faster-TransMorph/blob/main/results/final_check.json) · [Optimization log](https://github.com/cai114514/Faster-TransMorph/blob/main/rba-trace/WORK_LOG.md) · [Agent trace](https://github.com/cai114514/Faster-TransMorph/tree/main/rba-trace) · [End-to-end summary](https://github.com/cai114514/Faster-TransMorph/blob/main/results/e2e_summary.json)

Judged commit `dc02661` (`rba-final-verified`); `judge.sha256` 39/39, `evaluator_sha256`, `source_digest`, and lossless `agy` trace (`rba-trace/`, 495 records) verified by `scripts/verify_case.py` (`calibration` `sigma_k = 4.0` warning waived after manual audit and independent L20X verification). [RBA case #45](https://github.com/DAGroup-PKU/ResearchBoost-Agent/issues/45).

## Faster-M3D-CLIP

**M3D-CLIP 3D CT-report contrastive pretraining on M3D-Cap** · by [@cai114514](https://github.com/cai114514)

| Item | Result |
|---|---|
| Speedup | **4.26×** (438.27 → 102.89 ms/iteration). Final check `ref_a → cand → ref_b`: 438.00 / 102.89 / 438.53 ms, reference spread 0.12%. Peak reserved GPU memory (headline): 41.77 → 9.25 GiB (−77.9%). |
| Hardware | 1 × NVIDIA A800-SXM4-80GB, CUDA 12.8, PyTorch 2.8.0+cu128, cuDNN 9.10, Triton 3.4.0, MONAI 1.3.2, Transformers 4.44.2 |
| Measurement scope | 198.1M-param M3D-CLIP (12-layer MONAI 3D ViT on `32 × 256 × 256` CT volumes = 2,049 tokens + `bert-base-uncased`, `max_length = 512`), BF16 autocast, `batch_size = 8`, `AdamW(lr=1e-4, wd=0.1)` cosine schedule on the committed M3D-Cap `ct_quizze_06` subset (`rba/data/M3D_Cap_subset.json`: 1,379 train / 158 val). Each sandwich arm ran in a fresh process with cold caches, 10 warmup steps and two 25-step timing windows. |
| Validation | N1 measured / **N2** logical (statistical; `M3D_*_BF16_RESIDUAL=1` keeps residual streams in BF16 while LayerNorm stats, master weights, and AdamW state remain FP32). Gate 2: 0 exact failures / 3,406 tensors (368 diagnostic-only exceedances vs zero-noise N0 thresholds; `loss/loss` rel diff 0.047%). Gate 3 (40-step deterministic trajectory at seed 101 vs 6-seed frozen σ, frozen `sigma_k = 4.0`): all 5 endpoints within 3σ, max \|z\| = 1.08σ. All switches off (`config: null`): 3,406/3,406 bitwise N0. Independent reviewer probes on L20X measured 4.56× (`41.0 → 9.28 GiB` reserved) and verified the timed Flash/cuDNN path (`cos 0.9998 / 0.9921` step-0 grads and 8-seed `lr=1e-5` 400-step trainability within the reference's own SDPA backend noise band). |

Five optimization rounds touched only two upstream files (`LaMed/src/model/CLIP.py`, `LaMed/src/model/multimodal_encoder/vit.py`; `+405 / −7` lines behind off-by-default `M3D_*` flags): zero-copy FlashAttention-2 SDPA replacing MONAI's eager 2,049-token attention (78.3% of baseline GPU time), RNG-invariant CLS-only tail pruning in ViT block 11 and projection heads, `torch.compile(mode="reduce-overhead")` on ViT plus 6 RNG-free compiled BERT regions and BF16 residual streams, cuDNN Flash SDPA priority + cross-layer fused `LN(i)+QKV(i+1)` + dual-stream ViT/BERT overlap, and Inductor coordinate-descent tuning.

A 20-epoch sandwich run (`ref_a → opt → ref_b`, 3,440 steps) confirmed steady-state E2E speedup of 4.222× (`76.49 → 18.12 s/epoch`, spread 0.12%), 2.195× whole 20-epoch wall speedup including ~334 s cold Inductor compile (3.57× amortized over 100 epochs on this 1,379-scan subset), and clean checkpoint loading via unmodified upstream `encode_image()` / `encode_text()`. Because both arms finish 20 epochs at chance-level validation loss (`2.0685`) at `bs=8, lr=1e-4` on this subset, the E2E run validates throughput, memory savings, and checkpoint compatibility rather than downstream retrieval convergence.

[Code and reproduction](https://github.com/cai114514/Faster-M3D-CLIP) · [External judge record](https://github.com/cai114514/Faster-M3D-CLIP/blob/main/rba/results/final_check.json) · [Optimization log](https://github.com/cai114514/Faster-M3D-CLIP/blob/main/rba-trace/WORK_LOG.md) · [Agent trace](https://github.com/cai114514/Faster-M3D-CLIP/tree/main/rba-trace) · [End-to-end summary](https://github.com/cai114514/Faster-M3D-CLIP/blob/main/rba/results/e2e_summary.json)

Judged commit `ff5ea8d` (`rba-final-verified`); `rba/judge.sha256` 39/39, `evaluator_sha256`, `source_digest`, and lossless `agy` trace (`rba-trace/`, 339 records) verified by `scripts/verify_case.py` (`calibration` `sigma_k = 4.0` warning waived after manual audit and independent L20X timed-path verification). [RBA case #46](https://github.com/DAGroup-PKU/ResearchBoost-Agent/issues/46).

## Faster-fastMRI

**E2E-VarNet multi-coil knee MRI reconstruction training on MRIData-Stanford-Knee-3D-FSE** · by [@cai114514](https://github.com/cai114514)

| Item | Result |
|---|---|
| Speedup | **3.63×** (446.98 → 123.18 ms/iteration). Final check `ref_a → cand → ref_b`: 446.32 / 123.18 / 447.64 ms, reference spread 0.30%. Peak reserved GPU memory: 19.13 → 7.95 GiB (−58.4%). |
| Hardware | 1 × NVIDIA A800-SXM4-80GB, CUDA 12.8, PyTorch 2.8.0+cu128, cuDNN 9.10, Triton 3.4.0 |
| Measurement scope | Complete official MRIData-Stanford-Knee-3D-FSE benchmark (14 train / 2 val / 3 test 3D FSE volumes, 8-coil `320 × 256` slices, 4× equispaced undersampling, `VarNet` 12 cascades / 29.94M params, `SSIMLoss(win_size=7)`, `Adam(lr=3e-4)` + `StepLR`, `batch_size = 8`). Each sandwich arm ran in a fresh process with cold caches, 10 warmup steps and two 20-step timing windows. |
| Validation | N1 measured / **N2** logical (statistical; FP16 U-Net forward/backward with exact power-of-two `2^13` backward gradient scaling across the U-Net boundary, while master weights, Adam state, k-space/FFT, `NormUnet` stats, and `SSIMLoss` remain FP32). Gate 2: 0 exact failures and 0 loss violations / 3,242 tensors (59 diagnostic-only entries vs N0 zero-noise thresholds). Gate 3 (25-step deterministic trajectory at seed 101 vs 6-seed frozen σ, `sigma_k = 3.0`): all 5 endpoints within 3σ, max \|z\| = 0.129σ. Leave-one-out calibration (`k = 3.0`): 0/42 variants rejected, 0/42 controls passed. All switches off (`config: null`): 3,242/3,242 bitwise N0. |

Six optimization rounds (all behind off-by-default `FASTMRI_OPT_*` flags) combined a unitary T-space involution (eliminating 48+ `fftshift`/`ifftshift` copies and 28 CUDA syncs/iter, 1.20× pure FP32), selective low-precision U-Net compute (1.54× with BF16 autocast alone), 8-channel-aligned `NHWC` vectorized CUDA U-Net ops + CUDA Graph capture (`make_graphed_callables`, 2.89×), fused k-space / sensitivity / DC / unnormalized cuFFT / direct `Ci=2` 3×3 conv / separable 7×7 CUDA `SSIMLoss` + FP16 `2^13`-scaled U-Net (3.54×), and linear `d_sens` chaining + fused weight cast/pad (3.63×; custom kernels and graph capture deliver 2.35× on top of mixed precision).

In a 5-epoch sandwich run over all 14 official training volumes (2,800 steps, evaluated on all 640 official validation slices in unmodified upstream FP32 `VarNet` with all flags OFF), `opt` achieved 3.6727× steady-state epoch speedup (`254.24 → 69.22 s/epoch`, spread 0.086%), 3.4457× whole 5-epoch wall speedup including 22 s compilation (`1267.8 → 367.9 s`), −59.4% peak reserved VRAM (`19.60 → 7.95 GiB`), and matching/slightly higher reconstruction quality (`Val SSIM 0.9754` vs `0.9745 / 0.9749`, `PSNR 44.70 dB` vs `44.60 / 44.62 dB`, `NMSE 0.01064` vs `0.01087 / 0.01083`).

[Code and reproduction](https://github.com/cai114514/Faster-fastMRI) · [External judge record](https://github.com/cai114514/Faster-fastMRI/blob/main/results/final_check.json) · [Optimization log](https://github.com/cai114514/Faster-fastMRI/blob/main/rba-trace/WORK_LOG.md) · [Agent trace](https://github.com/cai114514/Faster-fastMRI/tree/main/rba-trace) · [End-to-end summary](https://github.com/cai114514/Faster-fastMRI/blob/main/results/e2e_summary.json)

Judged commit `1bf42b9` (`rba-final-verified`); `scripts/verify_case.py` 9/9 PASS (`judge.sha256` 40/40, `evaluator_sha256`, `source_digest`, `gate 3`, `calibration`, and lossless `agy` trace `rba-trace/`, 477 records). [RBA case #49](https://github.com/DAGroup-PKU/ResearchBoost-Agent/issues/49).

## Faster-RF-DETR-Seg

**RFDETRSegLarge box and instance-mask training on COCO 2017** · by [@moonight3547](https://github.com/moonight3547)

| Item | Result |
|---|---|
| Speedup | **3.16×** after 40 warmup steps (369.63 → 116.82 ms/step). Frozen 10-warmup judge: **3.47×** (407.0 → 117.1 ms/step). |
| Hardware | 1 × NVIDIA A100-SXM4-80GB |
| Measurement scope | Eight GPU-preloaded real images per step, 408–624 pixels. Native BF16 with full box/mask matching and losses, backward, AdamW and EMA. In the frozen judge each A-B-A arm used a fresh process, ten warmup steps and two 15-step timing windows. |
| Validation | N0 in the deterministic audit. Two backward operators used deterministic ATen CPU implementations in the audit. Timed training used native CUDA. The disabled tree matched 3,499 tensor signatures on each of two steps. Six paired 20-step deterministic trajectories tested the enabled candidate. A fresh reference process strictly reloaded the checkpoint from eight public training updates and evaluated 16 held-out images. |

The timing evidence covers training steps on the specified input bank. In the extended A-B-A, each of three identical 30-step windows included every scale three times. The reference means differed by 0.354%. A faster experimental candidate exceeded the 1% reference-spread limit in both external checks (1.515% and 1.593%). Both measurements were excluded. [Second-sprint records](https://github.com/moonight3547/Faster-RF-DETR-Seg-RBA/blob/main/results/phase2/rfseg-rba-02-unqualified/REPORT.md). Short held-out validation and its per-run variability are reported separately.

[Code and reproduction](https://github.com/moonight3547/Faster-RF-DETR-Seg-RBA) · [External judge record](https://github.com/moonight3547/Faster-RF-DETR-Seg-RBA/blob/main/results/phase2/rfseg-rba-01/official.json) · [Independent review](https://github.com/moonight3547/Faster-RF-DETR-Seg-RBA/blob/main/results/review/REPORT.md)

An anonymous checkout repeated the complete external judge at 3.4546×. [Public-clone result](https://github.com/moonight3547/Faster-RF-DETR-Seg-RBA/blob/main/results/review/public-replay-summary.json). The same checkout repeated the 40-warmup measurement at 3.1647× with 0.214% reference spread. [Public timing windows](https://github.com/moonight3547/Faster-RF-DETR-Seg-RBA/blob/main/results/review/public-extended.json). [RBA case #29](https://github.com/DAGroup-PKU/ResearchBoost-Agent/issues/29).

## Faster-CoTracker3

**CoTracker3 Offline point-tracking training on Kubric** · by [@moonight3547](https://github.com/moonight3547)

| Item | Result |
|---|---|
| Speedup | **3.07×** (885.7 → 288.1 ms/step) |
| Hardware | 1 × NVIDIA A100-SXM4-80GB |
| Measurement scope | One CPU-preloaded sequence per step, 60 frames at 384×512, 512 points and four refinement iterations. BF16 model, FP32 objectives, AdamW and scheduler. In the frozen judge each A-B-A arm used a fresh process, ten warmup steps and two 15-step timing windows. |
| Validation | N1 (statistical). A 24-step candidate trajectory at one paired seed against six calibrated reference seeds. Strict upstream checkpoint reload after 16 updates, followed by evaluation on four held-out Kubric sequences. |

The timing evidence covers training steps on the specified input bank. A later configuration produced a larger raw ratio and failed the independent 2% LR-control qualification. [Excluded R47 control](https://github.com/moonight3547/Faster-CoTracker3-RBA/blob/main/results/phase2/r47-split-tail/lr-control.json). Short held-out validation and its per-run variability are reported separately.

[Code and reproduction](https://github.com/moonight3547/Faster-CoTracker3-RBA) · [External judge record](https://github.com/moonight3547/Faster-CoTracker3-RBA/blob/main/results/phase2/followup-dbb9ddb/aba/check.json) · [Independent review](https://github.com/moonight3547/Faster-CoTracker3-RBA/blob/main/results/review/REPORT.md)

An anonymous checkout repeated the complete external judge at 3.0782×. [Public-clone result](https://github.com/moonight3547/Faster-CoTracker3-RBA/blob/main/results/review/public-replay-summary.json). [RBA case #28](https://github.com/DAGroup-PKU/ResearchBoost-Agent/issues/28).

## Faster-nnUNet

**nnU-Net v2 3d_fullres medical image segmentation training on MSD Dataset009_Spleen, fold 0** · by [@cai114514](https://github.com/cai114514)

| Item | Result |
|---|---|
| Speedup | **1.42×** (81.70 → 57.52 ms/iteration). Final check `ref_a → cand → ref_b`: 81.58 / 57.52 / 81.82 ms, reference spread 0.29%. |
| Hardware | 1 × NVIDIA A800-SXM4-80GB, CUDA 12.8, PyTorch 2.8.0, cuDNN 9.10 |
| Measurement scope | One training iteration of the default `nnUNetPlans` recipe: `PlainConvUNet` (6 stages), patch `[64, 192, 160]`, batch 2, AMP FP16 with `GradScaler`, deep-supervision Dice + CE, fused SGD and the real multi-threaded dataloader. The baseline is upstream's default fast path with `torch.compile` on (`nnUNet_compile=true`), not eager. Each arm ran in a fresh process with cold compiler caches, 15 warmup steps and two 50-step timing windows. |
| Validation | N1 (statistical). Gate 2 compared 638 tensors over two steps on a real CT case. Gate 3 ran a 40-step deterministic trajectory at seed 101 against σ frozen from six reference seeds: all six endpoints within 3σ, max \|z\| = 0.015σ. The `lr × 1.02` control (+4990σ) and a detached-Dice candidate (−10.05σ) failed. A leave-one-out over the reference seeds rejected the legitimate variant in 0 of 7 judgments and passed a control in 0 of 14. |

The agent kept activations in `channels_last_3d` while leaving convolution weights in `NCDHW`, which removed the 247 per-step 5D layout transposes that took 27% of GPU kernel time. It added fused Triton kernels for InstanceNorm3d + LeakyReLU, the skip-connection concatenation and the deep-supervision Dice + CE loss, plus a zero-padded two-channel stem convolution that unlocks cuDNN's `NDHWC` path for single-channel CT. Every optimization is behind an off-by-default environment switch in three files; inference is unchanged. After these changes the 22 cuDNN convolutions are 73% of the remaining GPU kernel time. The fused loss covers the two-class, `batch_dice=True`, no-ignore-label setting of this task.

The timing evidence covers training steps of this configuration. A 10-epoch run of the upstream `nnUNetTrainer_10epochs` (2,500 iterations with online augmentation and validation, `ref_a → opt → ref_b`) took 196.24 s against 314.53 / 291.40 s (1.54×). The steady epoch went from 22.79 to 16.54 s (1.38×) and peak allocated memory from 4.79 to 4.50 GiB. Mean Dice of the unmodified upstream predictor on the nine validation cases was 0.718, within the run-to-run range of the two references (0.698 / 0.617); this is not a convergence claim.

[Code and reproduction](https://github.com/cai114514/Faster-nnUNet) · [External judge record](https://github.com/cai114514/Faster-nnUNet/blob/main/results/final_check.json) · [Optimization log](https://github.com/cai114514/Faster-nnUNet/blob/main/WORK_LOG.md) · [End-to-end summary](https://github.com/cai114514/Faster-nnUNet/blob/main/results/e2e_summary.json)

Judged commit `035dd614`; `judge.sha256` 39/39, `evaluator_sha256` and `source_digest` reproduced by `scripts/verify_case.py`. [RBA case #42](https://github.com/DAGroup-PKU/ResearchBoost-Agent/issues/42).
