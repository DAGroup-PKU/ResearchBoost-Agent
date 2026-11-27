# 06 — Exact BF16 MFU & Multi-Tier Numerical Verification

## 1. Honest BF16 MFU Formula on Ascend 910C
- **Hardware Peak**: `376 TFLOPS/die` BF16 (`3,008 TFLOPS` per 8-NPU node; `12,032 TFLOPS` per 32-NPU 2-pod cluster).
- **Exclude Lookup-Only Embeddings**: Always use `num_matmul_params()` (excluding `wte`, `value_embeds`, PLE N-gram tables) so MFU is never artificially inflated!
  - Training: `FLOPs/tok = 6 * N_matmul + attention_flops(L, window)`
  - Inference (MoE): `FLOPs/tok = 2 * N_active_linear` (report both `backbone_active` and `total_active` incl. `lm_head`).

## 2. Three-Tier Verification Protocol
1. **Tier 1 — Kernel Golden Reference (FP32)**:
   - Compare every custom Ascend C kernel against a simple FP32 mathematical reference across edge shapes (short, 64K, partial blocks, causal tails `0..3`, Split-K vs non-Split-K).
   - Target: BF16 `cos_sim > 0.9995`, `rel_L2 < 5e-3` (FP32 3DGS: `rel_L2 < 1e-5`, `cos_sim = 1.000000`).
2. **Tier 2 — Frozen Judge (`bench.py check`)**:
   - Check `N0` (bitwise exact) or `N1` (bounded BF16 noise) against untouched `targets/reference`, verifying `all_finite=True`, matching loss/probe-loss trajectory, and zero drift.
3. **Tier 3 — End-to-End Real Workload Parity**:
   - **Pretraining / SFT**: Paired ref vs opt on real data (`ClimbMix-400B` / `mix665k`) verifying Held-Out Val Loss / PPL / BPB parity.
   - **RL Rollout**: Mandatory **Token-Forcing Logprob Parity** on real trajectories (`step_0.pt`), comparing `abs_p50/p95/p99`, `max_abs`, and Schulman `k3_kl` against unmodified reference controls.
   - **Long-Context (64K)**: Real-weight **Needle-in-a-Haystack** (`L ≈ 65,536`) verifying exact secret recall + `all_greedy_exact=True`.
   - **3DGS**: From-scratch `train.py` verifying Held-Out Test PSNR & SSIM match or exceed baseline.
