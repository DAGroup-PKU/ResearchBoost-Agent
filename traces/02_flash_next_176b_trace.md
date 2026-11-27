# Track 5B RBA Work Log — REAL Qwen3.8-Flash-Next (176.7B / 6.03B Active) on Ascend 910C

## Stage 1 — HDFS Checkpoint Pull & Exact Architecture Inspection
- Pulled all 131 safetensors shards (360.00 GB) + tokenizer + config from `<HDFS_MODEL_DIR>` via parallel `hdfs dfs -get` on Pod 5.
- Verified exact `Qwen4ExpForConditionalGeneration` math against HuggingFace `modeling_qwen4_exp.py`.

## Stage 2 — Frozen Baseline (`targets/reference/qwen4_exp_npu.py`)
- Run 1 (`baseline_run1.json`): Real coherent greedy generation verified; L1024=828.4 tok/s, L2048=1128.1 tok/s, L4096=117.7 tok/s, Decode B=1=1.97 tok/s (507.1ms), Decode B=32=36.65 tok/s (873.2ms), Peak HBM=44.89 GiB.
- Run 2 (`baseline_run2.json`): Confirmed **`N0_BITWISE`** repeatability (`max_abs=0.00000`, `exact_tok=True`).

## Round 1 — Zero-Sync `npu_grouped_matmul` EP=8 MoE + FP32 `npu_moe_gating_top_k_softmax` + `npu_swiglu`
- Replaced 64-expert Python loop + 3,072 CPU-NPU syncs with static-shape AiCore `argsort(flat_e.float())` + `npu_grouped_matmul` + `npu_swiglu` + NaN-safe tail masking + fused shared expert.
- Results (8 × 910C): Prefill L1024 `1236.1 → 429.9 ms` (**2.88×**, 2382 tok/s, MFU 0.956%), L2048 `1815.4 → 567.5 ms` (**3.20×**, 3609 tok/s, MFU 1.448%), Decode B=1 `507.1 → 125.4 ms` (**4.04×**, 7.97 tok/s), Decode B=32 `873.2 → 122.7 ms` (**7.12×**, 260.9 tok/s, MFU 0.105%), Peak HBM 45.21 GiB.
- Numerical check: `all_greedy_exact=True` on all 3 prompts (france, math, needle_2k), `min_cos=0.9928` (`N1_BOUNDED`).

## Round 2 — GDN Schur-Complement Block Inv64 + Fused Projections + QSA FIA + AiCore Float32 Scatter
- Replaced 63-step serial GDN WY inverse with overflow-free Schur-complement recursive block inversion (`125×` faster, `7e-7` accuracy even on correlated keys).
- Fused GDN `in_proj_{qkv,z,b,a}` -> single `in_proj_all` (4->1 GEMM); optimized single-step GDN decode with in-place `matmul`.
- Replaced QSA SDPA with `torch_npu.npu_fused_infer_attention_score` (native GQA), fused `qkv_proj` (3->1 GEMM), replaced `einsum` with batched `matmul`, and fixed the `2,513 ms/layer` bool-scatter AiCPU bottleneck using AiCore `float32` scatter + `expand` (`1.30 ms/layer`, `1,933×` faster!).
- Results (8 × 910C): Prefill L1024 `262.45 ms` (3902 tok/s, **4.71×**, MFU 1.565%), L2048 `426.32 ms` (4804 tok/s, **4.26×**, MFU 1.927%), **L4096 `34,803.6 → 831.17 ms` (4928 tok/s, 41.87× speedup!, MFU 1.977%)**, Decode B=1 `124.74 ms` (8.02 tok/s, **4.07×**), Decode B=32 `122.57 ms` (261.1 tok/s, **7.12×**), Peak HBM 45.27 GiB.
- Numerical check: `france` & `needle_2k` (2483 tokens) exact greedy match (`cos=0.9945 / 0.9921`), `math` coherent `' 2.\n2 + 2 = 4.'`.

## Round 3 — Fused `npu_rms_norm` + Fused HC `down_and_inj` + Precomputed RoPE Cache + `HCCL_OP_EXPANSION_MODE=AIV`
- Replaced eager Gemma RMSNorm & RMSNormGated with `torch_npu.npu_rms_norm` (precomputed `1+weight`).
- Fused HC `input_mix_weight_down` + `block_inject_weight` -> single `down_and_inj` GEMM (saves 96 GEMMs/step).
- Precomputed RoPE cos/sin table on NPU + enabled `HCCL_OP_EXPANSION_MODE=AIV`.
- Results (8 × 910C): Prefill L1024 `243.76 ms` (4201 tok/s, **5.07×**, MFU 1.685%), L2048 `405.03 ms` (5057 tok/s, **4.48×**, MFU 2.028%), L4096 `770.67 ms` (5315 tok/s, **45.16×**, MFU 2.132%), Decode B=1 `107.97 ms` (9.26 tok/s, **4.70×**), Decode B=32 `110.12 ms` (290.6 tok/s, **7.93×**), Peak HBM 45.28 GiB.
- Numerical check: `math` & `needle_2k` exact greedy match, `cos = 0.9956 / 0.9886 / 0.9939` (`N1_BOUNDED`).

## Round 4 — Full-Model `torch.npu.NPUGraph` Decode Capture (`B=1` & `B=32`)
- Captured the entire 48-layer decode step (Embed -> PLE -> 36 GDN + 12 QSA + 48 MoE + 97 HC + 97 HCCL AllReduces -> LM Head) into `torch.npu.NPUGraph` using static `pos_buf`, `index_copy_` KV/indexer updates, and `[B, 1, 1, max_seq_len]` FIA mask.
- Results (8 × 910C):
  - Prefill L1024: `268.78 ms` (3810 tok/s, **4.60×**)
  - Prefill L2048: `405.03 ms` (5056 tok/s, **4.48×**, MFU 2.028% / 2.242%)
  - Prefill L4096: `767.96 ms` (5334 tok/s, **45.32×**, MFU 2.139% / 2.365%)
  - **Decode B=1**: `507.10 → 31.43 ms/tok` (**31.82 tok/s, 16.13× speedup!**)
  - **Decode B=32**: `873.24 → 57.83 ms/step` (**553.4 tok/s, 15.10× speedup!**, MFU 0.222% / 0.245%)
  - **Peak HBM**: `45.28 GiB / 64.00 GiB`
- Numerical check: **`all_greedy_exact=True`** across all 3 real prompts (`france`, `math`, `needle_2k`), `cos = 0.9938 / 0.9736 / 0.9939` (`N1_BOUNDED`).

## Final 2-Pod (32 × Ascend 910C-64G = 2 TB HBM) Scaling — Pod 4 + Pod 5
- Configuration: 4 simultaneous TP=8/EP=8 replicas (`pod4_r0` NPUs 0-7, `pod4_r1` NPUs 8-15, `pod5_r2` NPUs 0-7, `pod5_r3` NPUs 8-15) running our verified R4 engine (`NPUGraph` + `npu_grouped_matmul` + `Schur inv64` + `FIA` + `npu_rms_norm` + `HCCL_OP_EXPANSION_MODE=AIV`).
- Aggregate 32-NPU Results:
  - Prefill `L=1024`: **15,907.8 tok/s**
  - Prefill `L=2048`: **20,091.1 tok/s** (MFU bb 2.015% / tot 2.227%)
  - Prefill `L=4096`: **21,280.4 tok/s** (MFU bb 2.134% / tot 2.359%, 3.99× linear scaling over 1 replica)
  - Decode `B=1`: **29.51 tok/s/replica** (Pod 4: 31.65 / 31.59, Pod 5: 27.34 / 27.47) -> **118.05 tok/s** aggregate
  - Decode `B=32` (128 concurrent streams): **2,109.0 tok/s** aggregate (MFU bb 0.212% / tot 0.234%)
  - Max Peak HBM: **45.28 GiB / 64.00 GiB** across all 32 NPUs
