# Open-Sourced Agent Optimization Traces (`traces/`)

Following the **RSI-Infra-Bench** transparency standard, we open-source the complete, sanitized round-by-round engineering traces for every track — including profiling tables, hypotheses, code changes, verified speedups, **and rejected dead ends** (e.g., MC2 `EZ1001`, nilpotent GDN instability, `torchair` fwd+bwd grad bug, `chunk_size=128` accuracy degradation).

| Trace File | Track | Agent | Highlights & Dead Ends Documented |
|---|---|---|---|
| [`01_flash_qsa_64k_trace.md`](./01_flash_qsa_64k_trace.md) | **Flash-QSA-Ascend (64K)** | Neon | CANN 8.2.RC1 native sparse op audit, Ascend C v1→v3 UB/Split-K evolution, `cos_sim=1.000000`, `needle_64k` exact recall |
| [`02_flash_next_176b_trace.md`](./02_flash_next_176b_trace.md) | **Faster-Qwen38-Next-Flash (176.7B)** | Neon | R1–R4 progression (`45.32×` L4096, `16.13×` B1 Decode), `bool.scatter_` `1,933×` AiCPU fix, 32-NPU 2.0 TB HBM scaling |
| [`03_faster_3dgs_trace.md`](./03_faster_3dgs_trace.md) | **Faster-3DGS (CUDA → Ascend C)** | Neon | R1–R4 (`32.01×` iter, `74.1×` Fwd, `7.08×` HBM↓), 1K paired + 3.5K from-scratch `30.51 dB` PSNR |
| [`04_qwen38_27b_rl_trace.md`](./04_qwen38_27b_rl_trace.md) | **Qwen3.8-27B 256K TIS+GRPO RL** | Neon | R1–R11, MC2 `EZ1001` & AIV GDN dead ends, `3.77×` N0-exact Actor GDN, 33,020-token Token-Forcing parity |
| [`05_faster_llava_real_train_trace.md`](./05_faster_llava_real_train_trace.md) | **Faster-LLaVA (Real Weights + `mix665k`)** | Neon | Official `vicuna-7b-v1.5` + `CLIP-L/336` + 38,400 real conversations, `4.20×`, `47.39%` BF16 MFU, `ΔVal Loss = -0.000037` |
| [`06_faster_nanochat_real_train_trace.md`](./06_faster_nanochat_real_train_trace.md) | **Faster-NanoChat (Real `ClimbMix-400B`)** | Neon | 200-step paired (`1.621×`, `ΔVal Loss = -0.00045`) + 500-step (`524.3M` tok) convergence trace |
| [`07_glm54_nanochat_trace.md`](./07_glm54_nanochat_trace.md) | **NanoChat D24 Head-to-Head** | **GLM-5.4** | Full R0–R6 (`1.699×`, `38.01%` MFU, `38.56 GB` HBM), `_foreach_copy_` `_version` bug catch, rejected `torchair` Muon/fwd+bwd |
