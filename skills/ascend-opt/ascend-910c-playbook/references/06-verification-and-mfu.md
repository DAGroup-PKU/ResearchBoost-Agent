# 06 — Honest BF16 MFU, STREAM MBU & Multi-Tier Numerical Verification

## 1. Empirical Hardware Ceilings (`Ascend910_9382`, CANN 8.5.1)
Always report both theoretical-peak utilization and empirical roofline saturation:
- **BF16 Cube Peak**: `376 TFLOPS/die` (`3,008 TFLOPS` per 8-NPU node); empirical `4096³` / `8192³` GEMM = **`319.2` / `294.8 TFLOPS`** (`84.9%` / `78.4%`).
- **HBM Bandwidth Peak**: `1,600 GB/s/die` (`12,800 GB/s` per 8-NPU node); empirical STREAM Copy / Triad = **`1,269.5` / `1,194.1 GB/s`** (`79.3%` / `74.6%`).
- **FP32 Vector Peak (48 AIV cores)**: `11.06 TFLOPS` (ridge point `8.71 FLOPs/Byte`).

## 2. Honest MFU & MBU Formulas
- **Exclude Lookup-Only Embeddings**: Always use `num_matmul_params()` (excluding `wte`, `value_embeds`, PLE N-gram tables) and never count padding, activation recompute, or wasted reference ops.
  - **Training (compute-bound → MFU)**: report both **Strict Matmul MFU** (`6 * N_matmul * tokens`) and **Unified MFU** (`6 * N_matmul * tokens + exact causal attention FLOPs`, noting whether sliding-window causal pairs are halved).
  - **Small-Batch / MoE Decode (memory-bound → MBU)**: arithmetic intensity is orders of magnitude below the `~252 FLOPs/Byte` ridge point; report **achieved HBM bytes / step** divided by both `N_npu * 1,600 GB/s` (datasheet MBU) and `N_npu * 1,269.5 GB/s` (empirical STREAM MBU). For MoE decode, compute unique active experts per layer `E_unique = E * (1 - ((E - k)/E)^B)`.

## 3. Three-Tier Verification Protocol
1. **Tier 1 — Kernel Golden Reference (FP32)**:
   - Compare every custom Ascend C kernel against a simple FP32 mathematical reference across edge shapes (short, 64K, partial blocks, causal tails `0..3`, Split-K vs non-Split-K).
   - Target: BF16 `cos_sim > 0.9995`, `rel_L2 < 5e-3` (FP32 3DGS: `rel_L2 < 1e-5`, `cos_sim >= 0.9999998`).
2. **Tier 2 — Frozen Judge (`bench.py check`)**:
   - Check `N0` (bitwise exact) or `N1` (bounded BF16 noise) against untouched `targets/reference`, verifying `all_finite=True`, matching loss/probe-loss trajectory, and zero drift.
3. **Tier 3 — End-to-End Real Workload Parity**:
   - **Pretraining / SFT**: Paired ref vs opt on real data (`ClimbMix-400B` / `mix665k`) verifying Held-Out Val Loss / PPL / BPB parity.
   - **RL Rollout**: Mandatory **Token-Forcing Logprob Parity** + `actor_train_vs_infer` check (`0.0` max diff) and `same_ver_approx_kl`.
   - **Long-Context (64K)**: Real-weight **Needle-in-a-Haystack** (`L ≈ 65,536`) verifying exact secret recall + `100%` greedy token match.
   - **3DGS**: Full-scale 30K-iter `train.py` verifying Held-Out Test PSNR & SSIM match or exceed baseline.
