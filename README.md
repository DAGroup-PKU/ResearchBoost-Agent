<div align="center">

<h1>Transfer Law &amp; Real-Framework CPU Emulation for RSI-Infra</h1>

<h3>Pure-CPU operator, collective, and HBM emulation for SGLang, Megatron-LM, and cluster-scale RL —<br>calibrated on H200 hardware and verified end-to-end on multi-node H200 clusters</h3>

<p>
<a href="https://ai4ai-for-anything.github.io/blog/transfer-law/"><img alt="Blog (EN)" src="https://img.shields.io/badge/Blog-Transfer_Law-DC2626?style=flat-square"></a>
<a href="https://ai4ai-for-anything.github.io/blog/transfer-law/?lang=zh"><img alt="Blog (中文)" src="https://img.shields.io/badge/博客-中文版-991B1B?style=flat-square"></a>
<a href="#key-results"><img alt="Key Results" src="https://img.shields.io/badge/H200_Verified-1.46×–2.88×-1D4ED8?style=flat-square"></a>
<a href="docs/TUTORIAL.md"><img alt="Tutorial" src="https://img.shields.io/badge/docs-Tutorial-0D9488?style=flat-square"></a>
<a href="docs/CALIBRATION.md"><img alt="Calibration" src="https://img.shields.io/badge/docs-Calibration_%26_Boundaries-7C3AED?style=flat-square"></a>
<a href="patches/forge_v2"><img alt="Forge-v2 Patches" src="https://img.shields.io/badge/patches-Forge--v2-D97706?style=flat-square"></a>
<a href="https://github.com/DAGroup-PKU/ResearchBoost-Agent/tree/bench"><img alt="RSI-Infra Bench" src="https://img.shields.io/badge/RSI--Infra-Bench-241B1C?style=flat-square"></a>
<a href="https://github.com/DAGroup-PKU/ResearchBoost-Agent/tree/main"><img alt="RBA Home" src="https://img.shields.io/badge/RBA-main-0891B2?style=flat-square"></a>
</p>

</div>

<br>

> **Technical Blog**: Read the full interactive write-up in [**English**](https://ai4ai-for-anything.github.io/blog/transfer-law/) or [**中文**](https://ai4ai-for-anything.github.io/blog/transfer-law/?lang=zh).

> **Overview** · Local kernel optimizations often transfer cleanly from small proxy models to 100B–400B deployments, whereas **macro framework bottlenecks**—cross-node collective topology, pipeline/expert memory capacity, hybrid CPU-GPU optimizer streaming, and disaggregated RL cluster scheduling—undergo sharp phase transitions with scale and hardware topology. Following the frozen-judge protocol of [RSI-Infra Bench](https://github.com/DAGroup-PKU/ResearchBoost-Agent/tree/bench), this repository enables coding agents to optimize unmodified production framework trees (**SGLang**, **Megatron-LM**, and **Slime / Forge-v2**) **entirely on CPUs** using H200-calibrated operator, SM-preemption, collective, PCIe/NVMe, and `CUDACachingAllocator` mocks—then verifies the frozen winning patches directly on multi-node **H200** GPU clusters.

## Key Results

### 1. Production Framework Pure-CPU Mock → Real Multi-GPU Speedups (H200)

| Track | Production Framework & Model | Cluster Scale | Real H200 Speedup | Latency / Step Time (`Base → Opt`) |
|---|---|---|---:|---|
| **BS128 Decode** | SGLang · `Qwen3.5-397B-A17B` | 2-node 16×H200 (RoCE + NVLink) | **`1.46×`** | `36.10 → 24.70 ms` / token |
| **128K Full-Param SFT** | Megatron-LM + Slime · `Qwen3.5-122B-A10B` | 2-node 16×H200 (CP8 / EP8 / PP2) | **`2.88×`** | `115.67 → 40.20 s` / step |
| **BS8 Low-Batch Decode** | SGLang · `Qwen3.5-397B-A17B` | 1-node 8×H200 (EP8 CUDA Graph) | **`1.30×`** | `8.58 → 6.62 ms` / token |

### 2. Scaled Cluster-RL Scheduling (`Forge-v2` Pure-CPU Search → Real H200 Verification)

| Task | Cluster-RL Subsystem (`Slime` + `SGLang` / `Megatron-LM`) | Real Hardware Verification | Real H200 Speedup | Patch |
|---|---|---|---:|---|
| **`mopd_delta`** | Multi-teacher sparse delta hot-swap over NVMe + PCIe + HBM LRU | 1-node 8×H200 + NVMe | **`1.33×–2.58×`** | [`mopd_delta.patch`](patches/forge_v2/mopd_delta.patch) |
| **`pd_switch`** | 35B in-place P/D/F role hot-switching + Mooncake P2P KV migration | 1-node 8×H200 (`Qwen3.5-35B-A3B`) | **`1.26×–1.27×`** | [`pd_switch.patch`](patches/forge_v2/pd_switch.patch) |
| **`rollout_eplb`** | Rollout-driven MoE EPLB & transient P2P replication (`0 B` extra permanent HBM) | 2×4×H200 (2-node RoCE + NVLink) | **`1.01×–1.06×`** | [`rollout_eplb.patch`](patches/forge_v2/rollout_eplb.patch) |

## Repository Layout

```text
.
├── pkg/        # Core Python/C++ simulator (emu.py, emu_cpp.py, torch_mock.py) & framework adapters (SGLang, Megatron-LM, Forge-v2)
├── cpp/        # C++17 simulation core (emu_core.cpp) with SM-preemption, fluid all-to-all & shared-link contention
├── mem/        # FakeTensor + PyTorch autograd + CachingAllocator zero-GPU peak memory predictor (memgraph.py)
├── gpu_unit/   # H200 SM90 micro-calibration harnesses, verifiers, and frozen empirical lookup tables (gpu_unit/data/)
├── gpu_code/   # Dual-mode PyTorch programs running identically under pure-CPU torch_mock and real multi-GPU torchrun
├── eval/       # Split-container blind optimization loop, real-framework CPU/GPU workers, and hidden-seed graders
├── tasks/      # 11 standalone multi-GPU systems tasks (ep2, eplb2, cp2, pp2, vit2, offload, xnode, ckpt + 3 Forge-v2 tasks)
├── refs/       # Verified reference optimizations across all tasks
├── patches/    # Clean git diff patches discovered via pure-CPU framework emulation (patches/forge_v2/)
├── tests/      # Offline CPU unit & parity test suite covering framework workers, allocator bounds, and C++/Python exactness
└── docs/       # Simulator API tutorial (TUTORIAL.md) and H200 calibration accuracy & boundaries (CALIBRATION.md)
```

## Quickstart (Pure CPU — No GPUs Required)

Requirements: Python 3.10+, a C++17 compiler (`clang++` or `g++`), `numpy`, and `torch` (CPU build is sufficient).

```bash
# 1. Build the C++17 simulation core (libemu_cpp) and run the offline unit test suite
bash cpp/build.sh
python3 -m unittest discover -s tests

# 2. Run standalone multi-GPU simulator tasks (baseline vs. reference on hidden seed 7141)
python3 eval/run_local.py ep2 tasks/ep2/solution.py 7141
python3 eval/run_local.py ep2 refs/ep2_real.py 7141
python3 eval/grade_v2.py

# 3. Materialize a real-framework Forge-v2 seed tree, score baseline on pure CPU, and replay a winning patch
python3 eval/forge_pd_seed.py --dest /tmp/pd_seed --write-workloads /tmp/pd_wl --overwrite
python3 eval/forge_pd_cpu_worker.py --case pd_switch --tree /tmp/pd_seed \
  --output /tmp/pd_base.json < /tmp/pd_wl/holdout.json
patch -p1 -d /tmp/pd_seed < patches/forge_v2/pd_switch.patch
python3 eval/forge_pd_cpu_worker.py --case pd_switch --tree /tmp/pd_seed \
  --output /tmp/pd_opt.json < /tmp/pd_wl/holdout.json

# 4. Run dual-mode PyTorch GPU programs under transparent 16-GPU H200 emulation on CPU
python3 gpu_code/mopd_delta_gpu.py --mode mock --world-size 16 --node-size 8
```

## Documentation

- **Technical Blog (Interactive Figures & Full Analysis)**: [Transfer Law for RSI-Infra (EN)](https://ai4ai-for-anything.github.io/blog/transfer-law/) · [中文版](https://ai4ai-for-anything.github.io/blog/transfer-law/?lang=zh)
- **Simulator Tutorial & PyTorch API Mapping**: [`docs/TUTORIAL.md`](docs/TUTORIAL.md)
- **H200 Calibration Validation, Pitfalls & Known Boundaries**: [`docs/CALIBRATION.md`](docs/CALIBRATION.md)
- **Frozen 2-Node 122B SFT Verification Protocol**: [`eval/SFT_NATIVE.md`](eval/SFT_NATIVE.md)
