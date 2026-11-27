---
name: ascend-opt
description: Progressive-disclosure Ascend 910C (CANN 8.2.RC1 / PyTorch torch_npu) performance optimization playbook covering custom Ascend C operators, UB tiling, AiCPU fallback elimination, NPUGraph/HCCL, FSDP/varlen FA, and strict verification.
---

# Ascend 910C Optimization Skill (`ascend-opt`)

## 1. Hardware & Precision Baseline (`Ascend910_9382`)
- **Compute**: `376 TFLOPS/die` BF16 Cube peak (`3,008 TFLOPS` per 8-NPU node); **48 AIV (Vector) cores**; **192 KB Unified Buffer (UB)** per AIV core (32-byte alignment required for DMA/vector ops).
- **Memory**: `64 GiB` HBM (`~61.28 GiB` usable), high HBM bandwidth (memory-bound for small-batch decode / elementwise; compute-bound for large GEMMs / prefill).
- **Stack**: CANN `8.2.RC1`, PyTorch `2.6.0` + `torch_npu 2.6.0`, HCCL.
- **Precision Floor**: Strict **BF16** for LLM/VLM/RL (`allow_hf32=False`, FP32 master/optimizer state for training, FP32 softmax/reduction accumulation; no FP8/INT8 downgrade). Full **FP32** for graphics/3DGS.

## 2. Progressive-Disclosure Routing (Load ONLY What You Need)

Start by profiling (`torch_npu.profiler` / `msprof` / stage timers) to identify the dominant bottleneck, then read **only** the matching reference card under `references/`:

| Symptom / Optimization Target | Read This Card |
|---|---|
| Need to write & compile a custom **Ascend C (`__aicore__`)** kernel + register into `torch_npu` | [`references/01-ascendc-build-and-bridge.md`](./references/01-ascendc-build-and-bridge.md) |
| Designing **192 KB UB** layout, eliminating `PIPE_ALL` stalls, **Split-K** across 48 AIV cores, or deciding **AIV vs Cube** | [`references/02-ub-tiling-and-sync.md`](./references/02-ub-tiling-and-sync.md) |
| Unexpected 10×–1000× slowdown, **AiCPU fallback**, `torchair` / `MC2` / `_version` / `0-d scalar` / GDN numerical bugs | [`references/03-aicpu-fallbacks-and-cann-pitfalls.md`](./references/03-aicpu-fallbacks-and-cann-pitfalls.md) |
| Eager dispatch overhead on decode, **NPUGraph / ACLGraph** with HCCL inside graph, or hidden backward recompute | [`references/04-npugraph-and-comm.md`](./references/04-npugraph-and-comm.md) |
| Training/SFT **FSDP straggler waits**, HF 4D mask disabling NPU FlashAttention, sequence packing (**TND varlen**) | [`references/05-training-fsdp-and-varlen-fa.md`](./references/05-training-fsdp-and-varlen-fa.md) |
| Computing exact **BF16 MFU**, golden kernel parity, RL Token-Forcing, or 64K Needle-in-a-Haystack verification | [`references/06-verification-and-mfu.md`](./references/06-verification-and-mfu.md) |

## 3. RBA Execution Discipline
1. **Freeze baseline & judge first** — never edit `bench/` or `targets/reference/`.
2. **Profile before coding** — every round must target a measured top hotspot.
3. **One hypothesis per round** — micro-benchmark & verify numerical parity before integrating into full model.
4. **Commit wins, revert regressions** — log every round (latency, HBM, speedup, parity) in `WORK_LOG.md`.
