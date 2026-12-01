# Computer Vision

[← All results](README.md) · [ResearchBoost-Agent](../../README.md#results)

3 projects · [RF-DETR-Seg](#faster-rf-detr-seg) · [CoTracker3](#faster-cotracker3) · [nnU-Net](#faster-nnunet)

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
