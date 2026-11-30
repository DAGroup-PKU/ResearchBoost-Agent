# Computer Vision

[← All results](README.md) · [ResearchBoost-Agent](../../README.md#results)

2 projects · [RF-DETR-Seg](#faster-rf-detr-seg) · [CoTracker3](#faster-cotracker3)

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
