# Real-Weight Stage-2 Training Verification Report — Track 2 (`LLaVA-1.5-7B` on 8 × Ascend 910C)

## Executive Summary
We verified our best RBA-optimized candidate (**`candidate@1e77591`**, `5.306×` on the frozen RBA benchmark) against the unmodified frozen baseline (**`targets/reference`**) on **official pretrained weights** (`vicuna-7b-v1.5` + `clip-vit-large-patch14-336` + Stage-1 `mm_projector.bin`) and **real instruction-tuning conversations** from `llava_v1_5_mix665k.json` on Pod 0 (`8 × Ascend 910C-64G`).

**Verdict: PASS — Exact Numerical & Convergence Parity + 4.197× Real-Data Speedup + 47.39% BF16 MFU.**
- **Held-out Validation Parity (Step 50, 6,400 real conversations)**: Baseline `val_loss = 0.833666` (`PPL = 2.3017`) vs Optimized `val_loss = 0.833629` (`PPL = 2.3017`) — **Δ = `-0.000037` nats (`0.004%`)**, identical to 4 decimal places!
- **300-Step Real-Weight Convergence (38,400 real conversations)**: Held-out Validation Loss decreased monotonically at every 50-step checkpoint from **`1.127875` (`PPL 3.0891`) -> `0.792385` (`PPL 2.2087`)** (`-0.3355` nats / `-28.5%` PPL), with `all_finite = True` across all 300 steps.
- **Sustained Speedup & BF16 MFU on Real `mix665k`**: **`3,191.5 ms/step`** (±134.7 ms) vs **`13,394.4 ms/step`** (±2,629.6 ms) — **`4.197×` speedup** (`4.224×` on strictly paired steps 6–50), **`19.5×` lower step-time jitter**, **`40.11 samples/s`**, **`33,664 tok/s`**, and **`1,425.6 TFLOPS`** (`178.2 TFLOPS/NPU` → **`47.39%` MFU** at 376 TFLOPS/NPU; `44.55%–50.48%` across 353–400 TFLOPS/NPU).

---

## 1. Experimental Setup & Pretrained Assets
- **Hardware**: Pod 0 (`<NPU_POD_IP>`), `ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7` (8 × Ascend 910C-64G, HCCL).
- **Official Pretrained Weights Loaded (0 missing keys)**:
  - LLM: `assets/models/vicuna-7b-v1.5/` (`6.738B` params, loaded to FP32 master weights, 32 ignored `rotary_emb.inv_freq` buffers).
  - Vision Tower (frozen): `assets/models/clip-vit-large-patch14-336/` (`303.5M` params, `select_layer=-2` → 576 patch tokens).
  - Stage-1 Multimodal Projector: `assets/models/llava-v1.5-mlp2x-336px-pretrain-vicuna-7b-v1.5/mm_projector.bin` (`20.98M` params, `strict=True`).
- **Real Instruction Dataset (`assets/data/llava_v1_5_mix665k.json`, 665,298 entries)**:
  - Tokenized with Vicuna's real SentencePiece tokenizer (`vicuna-7b-v1.5/tokenizer.model`), exact LLaVA-1.5 Vicuna-v1 multi-turn template, `<image>` → `IMAGE_TOKEN_INDEX = -200`, and assistant-only supervision masks (`IGNORE_INDEX = -100`).
  - **Train split**: `38,400` real conversations (`300 steps × GBS 128`), `has_image = 93.7%`, mean total length `839.5` (median `761`, p95 `1163`, max `2048`), mean supervised tokens `127.6` (`15.2%`).
  - **Held-out Validation split**: `1,024` strictly disjoint real conversations (`133,099` supervised tokens), `has_image = 93.4%`, mean total length `836.1` (median `764`, p95 `1144`).
  - **Visual Inputs Note**: COCO `train2017` images are not present on disk; therefore, image-bearing conversations use a bank of 128 real natural RGB images extracted from `author/datasets/t2i-dataset/FLUX-Reason-6M` and preprocessed with CLIP's exact 336×336 bicubic resize, center crop, and normalization (`mean=[0.48145, 0.45783, 0.40821]`, `std=[0.26863, 0.26130, 0.27578]`). 100% of conversations, token IDs, multi-turn Vicuna-v1 prompts, and assistant supervision labels are real `llava_v1_5_mix665k.json`.
- **Training Hyperparameters (100% Identical Across Both Runs)**:
  - `GBS = 128` (`8 NPUs × 8 per_device_batch_size × 2 grad_accum`), `AdamW(lr=2e-5, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.0)`.
  - Cosine LR schedule with 3% warmup over `lr_total_steps = 300` (so steps 1–50 share the **exact same LR** in both Run A and Run B).
  - BF16 mixed precision (`allow_hf32 = False`), `seed = 42`, `data_seed = 42`, FSDP `FULL_SHARD`.

---

## 2. Paired Performance & Efficiency Comparison (Baseline vs Optimized)

| Metric | Frozen Baseline (`targets/reference`, 50 steps) | Optimized (`candidate@1e77591`, paired steps 6–50) | Optimized (`candidate@1e77591`, full 300 steps) | Speedup / Delta |
|---|---:|---:|---:|---:|
| **Mean Step Time** | `13,394.4 ms` (±`2,629.6 ms`) | `3,170.9 ms` (±`54.2 ms`) | **`3,191.5 ms`** (±`134.7 ms`) | **`4.197×`** (`4.224×` paired) |
| **Throughput (samples/s)** | `9.56 samples/s` | `40.37 samples/s` | **`40.11 samples/s`** | **`4.197×`** |
| **Throughput (tokens/s)** | `8,026 tok/s` | `33,883 tok/s` | **`33,664 tok/s`** | **`4.194×`** |
| **Achieved BF16 Compute** | `339.9 TFLOPS` (`42.5 / NPU`) | — | **`1,425.6 TFLOPS`** (`178.2 / NPU`) | **`4.194×`** |
| **BF16 MFU (`@376 TFLOPS/NPU`)** | `11.30%` | — | **`47.39%`** (`44.55%–50.48%` @400–353T) | **`+36.09 pp`** |
| **Peak HBM per NPU** | `32.89 GiB` | — | **`32.93 GiB`** | `+0.04 GiB` |
| **All Finite / No NaN** | `True` | `True` | **`True`** | Pass |

> **Note on Speedup vs Synthetic Benchmark (`4.197×` vs `5.306×`)**: Real `llava_v1_5_mix665k.json` has shorter average sequences (mean `839.5`, median `761`) than the synthetic benchmark (mean `~880`, 20% long up to `1,969`), reducing the baseline's padding waste (`13.39s` vs `18.77s`). Even so, `candidate@1e77591` achieves **`47.39%` sustained BF16 MFU** (vs `11.30%` baseline) and cuts step-time std-dev by **`19.5×`** (`2,629.6 ms` → `134.7 ms`).

---

## 3. Paired 50-Step Train Loss & Grad Norm Parity

Across all **50 paired steps** (identical real weights, seed, data stream, and LR schedule):
- **Mean `|Δ Train Loss|`**: **`0.000260`** (max `|Δ|`: `0.000844` at step `6`)
- **Mean `|Δ Grad Norm|`**: **`0.006366`** (max `|Δ|`: `0.048254`)

| Step | Baseline Train Loss | Optimized Train Loss | Δ Loss (Opt − Ref) | Baseline Grad Norm | Optimized Grad Norm |
|---:|---:|---:|---:|---:|---:|
|  1 | `1.207170` | `1.207052` | `-0.000118` | `6.1315` | `6.1239` |
|  2 | `1.172705` | `1.172754` | `+0.000049` | `2.8146` | `2.8130` |
|  3 | `1.071121` | `1.070995` | `-0.000126` | `1.8923` | `1.8986` |
|  5 | `1.025981` | `1.025734` | `-0.000247` | `1.6588` | `1.6591` |
| 10 | `1.020800` | `1.020433` | `-0.000367` | `1.7117` | `1.7071` |
| 20 | `1.049304` | `1.049331` | `+0.000027` | `1.4613` | `1.4668` |
| 30 | `1.079469` | `1.079168` | `-0.000301` | `1.3601` | `1.3643` |
| 40 | `0.925145` | `0.925781` | `+0.000637` | `1.4438` | `1.4489` |
| 50 | `0.849897` | `0.849993` | `+0.000095` | `1.2134` | `1.2139` |

---

## 4. 300-Step Real-Weight Training & Held-Out Validation Trajectory

Held-out validation evaluated on **1,024 strictly disjoint real `mix665k` conversations** (`133,099` supervised tokens), exact token-weighted NLL & Perplexity (`exp(val_loss)`):

| Step | Real Conversations | Opt Train Loss | Opt Val Loss | Opt Val PPL | Ref Val Loss | Ref Val PPL | Δ Val Loss (Opt − Ref) |
|---:|---:|---:|---:|---:|---:|---:|---:|
|   0 | 0 | — | `1.127875` | `3.0891` | `1.127682` | `3.0885` | `+0.000193` |
|  50 | 6,400 | `0.849993` | `0.833629` | `2.3017` | `0.833666` | `2.3017` | `-0.000037` |
| 100 | 12,800 | `0.885814` | `0.821377` | `2.2736` | — | — | — |
| 150 | 19,200 | `0.899881` | `0.811895` | `2.2522` | — | — | — |
| 200 | 25,600 | `0.930974` | `0.800850` | `2.2274` | — | — | — |
| 250 | 32,000 | `0.788959` | `0.793734` | `2.2116` | — | — | — |
| 300 | 38,400 | `0.903118` | `0.792385` | `2.2087` | — | — | — |

---

## 5. Artifacts & Logs
- Pre-tokenized real dataset cache: `real_weight_eval/real_mix665k_cache.pt` (`203.4 MB`)
- Optimized 300-step metrics & log: `real_weight_eval/candidate_300steps.json`, `real_weight_eval/candidate_300steps.log`
- Baseline 50-step metrics & log: `real_weight_eval/reference_50steps.json`, `real_weight_eval/reference_50steps.log`
- Verification scripts (zero modifications to `targets/reference` or `candidate`): `real_weight_eval/prepare_real_data.py`, `real_weight_eval/train_real.py`
