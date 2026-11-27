# Faster-Qwen38-27B-RL-Ascend

End-to-end **vLLM 256K Rollout** + **Megatron 256K Actor GDN** optimization patches (`patches/01..03*.patch`) and **Token-Forcing Logprob Parity** verifier (`bench/bench_token_forcing.py`) for **Qwen3.8-27B 256K TIS+GRPO RL** on **Ascend 910C**.

## What Was Optimized
1. **vLLM 256K Rollout (`01_vllm_aclgraph_runner.patch`, `02_vllm_gdn_and_fused_norm.patch`)**:
   - Enabled `ACLGraph` decode capture on 910C + exact `F.conv1d` + `allow_hf32=False` exact row-by-row 8×8 `solve_tril` + `M=64 NPUGraph` GDN + fused norms + `b=16384` (TP=4) / `DP=64×TP=2` (`b=8192`).
   - TP=4: `bs1` Decode **`2.66×–2.74×`**, 64K Prefill **`3.13×–3.15×`**, `bs8` Wall **`6.88×–6.98×`** (`167.7 → 24.0 s`).
   - TP=2 (`2×` replicas): **`4.10×`** cluster `bs1` decode, **`3.87×`** cluster 64K prefill.
2. **Megatron 256K Actor GDN (`03_megatron_actor_gdn_npugraph.patch`)**:
   - Diagnosed `fla`'s `ChunkGatedDeltaRuleFunction.backward` recomputing the entire `fwd_h` recurrence (`48.1%` of runtime).
   - Zero-recompute `(h, v_new, w)` cache + `M=64 NPUGraph` + BF16 outer buffers: **256K (`T=262,144`) `9,971.6 → 2,646.5 ms` (`3.77×`)**, Peak HBM `-4.39 GiB` (`24.25 → 19.87 GiB`), **`max_abs = 0.0, rel_l2 = 0.0` (N0 Bit-for-Bit Exact)**.
3. **Mandatory Token-Forcing Logprob Parity (`33,020` Real Tokens from `step_0.pt`)**:
   - `ACLGraph` decode alone: **`0.000000` bitwise exact** across all 33,020 tokens.
   - Final Opt TP=4 (`2.86×` scoring, `k3_kl = 0.190`) & TP=2 (`4.08×` cluster, `k3_kl = 0.220`): `nonfinite = 0`, **`50×` lower KL** than unmodified `REF (b=8192)` (`k3_kl = 11.24`).
