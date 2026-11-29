---
name: ascend-910c-playbook
description: Hardware-verified Ascend 910C (CANN 8.5.1 / torch_npu) progressive-disclosure optimization router covering Ascend C build chains, 192 KB UB tiling, AiCPU fallback elimination, NPUGraph/HCCL, TND varlen FA/FSDP, and honest MFU/MBU verification.
---

# Ascend 910C Optimization Playbook (`ascend-910c-playbook`)

Use this skill as the **primary starting router** on Ascend 910C (`Ascend910_9382`). It encodes patterns verified on real hardware across LLM pretraining, VLM SFT, 3DGS, 64K sparse attention, and 64-NPU 256K RL — keeping startup context minimal (~40 lines) and loading **only** the reference card matching your measured hotspot.

## 1. Hardware & Precision Baseline (`Ascend910_9382`, CANN 8.5.1)
- **Compute**: `376 TFLOPS/die` BF16 Cube peak (`319.2 TFLOPS` empirical `4096³` GEMM on CANN 8.5.1); **48 AIV (Vector) cores** (`11.06 TFLOPS` FP32 vector peak); **192 KB Unified Buffer (UB)** per AIV core (32-byte alignment required for DMA/vector ops).
- **Memory**: `64 GiB` HBM (`~61.28 GiB` usable), `1,600 GB/s` peak (`1,269.5 GB/s` empirical STREAM Copy, `1,194.1 GB/s` Triad; empirical BF16 ridge point `~252 FLOPs/Byte`).
- **Precision Floor**: Strict **BF16** for LLM/VLM/RL (`allow_hf32=False`, FP32 master/optimizer/softmax accumulation; no FP8/INT8 downgrade). Full **FP32** for graphics/3DGS.

## 2. Progressive-Disclosure Routing (Load ONLY What You Need)

Profile first (`torch_npu.profiler` / `msprof` / stage timers) to identify the dominant bottleneck, then read **only** the matching card under `references/`:

| Measured Bottleneck / Task | Read This Card |
|---|---|
| Writing & compiling a custom **Ascend C (`__aicore__`)** kernel + registering into `torch_npu` | [`references/01-ascendc-build-and-bridge.md`](references/01-ascendc-build-and-bridge.md) |
| Designing **192 KB UB** static layout, eliminating `PIPE_ALL` stalls, **48-core Split-K**, or choosing **AIV vs Cube** | [`references/02-ub-tiling-and-sync.md`](references/02-ub-tiling-and-sync.md) |
| Unexpected 10×–1000× slowdown (**AiCPU fallbacks**), `torchair` / `MC2` / `_version` / `Sort32` / GDN numerical bugs | [`references/03-aicpu-fallbacks-and-cann-pitfalls.md`](references/03-aicpu-fallbacks-and-cann-pitfalls.md) |
| Decode dispatch overhead, **NPUGraph / ACLGraph** with HCCL inside graph, offload leaks, or hidden backward recompute | [`references/04-npugraph-and-comm.md`](references/04-npugraph-and-comm.md) |
| Training/SFT **FSDP straggler waits**, HF 4D mask silently disabling NPU FlashAttention, **TND varlen** packing | [`references/05-training-fsdp-and-varlen-fa.md`](references/05-training-fsdp-and-varlen-fa.md) |
| Computing honest **BF16 MFU / STREAM MBU**, Golden FP32 kernel parity, RL Token-Forcing, or 64K Needle verification | [`references/06-verification-and-mfu.md`](references/06-verification-and-mfu.md) |

For deeper vendor API reference, `msOpProf`/`npu-objdump` binary disassembly, or ACLNN `xops` wheel packaging, consult the sibling specialized cards in `skills/ascend-opt/`.

## 3. Execution Discipline
1. **Freeze baseline & evaluator first** — never edit `targets/reference/` or `bench/`.
2. **Profile before coding** — every round must target a measured top hotspot.
3. **One hypothesis per round** — micro-benchmark & verify numerical parity before integrating into the full model.
4. **Commit wins, revert regressions** — log every round (latency, HBM, speedup, parity) in `WORK_LOG.md`.
