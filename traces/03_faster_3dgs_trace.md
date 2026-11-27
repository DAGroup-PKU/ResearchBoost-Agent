# Track 4 Work Log — Faster-3DGS: CUDA → CANN / Ascend C (Ascend 910C)

- **Hardware**: Pod 3 (`<NPU_POD_IP>`), Ascend 910C (`Ascend910_9382`, 64 GB HBM, 48 AIV cores, 192 KB UB/core)
- **Software**: CANN `8.2.RC1` (`bisheng` / `ccec`), PyTorch `2.6.0` + `torch_npu 2.6.0+git78c4871`
- **Scene**: Offline COLMAP multi-view scene (`data/scene_colmap`), 56 views (`400x400`, 49 train + 7 held-out test under `--eval`), 4,700 initial 3D points.

---

## RBA Optimization Progression (`bench_baseline.py`, P=4,700, 400x400, 40 iters / 10 warmup, FP32)

| Round | Description | Median Iter (ms) | Forward (ms) | Backward (ms) | Peak HBM (MB) | Speedup vs Baseline | Equiv Check (Fwd Max / Bwd Rel-L2) |
|---|---|---:|---:|---:|---:|---:|---|
| **Baseline** | `targets/reference` (vectorized `pytorch_npu`) | **430.15** | 352.64 | 71.82 | 1,299.93 | 1.00x | Reference |
| **Round 1–2** | Custom Ascend C `rasterize_fwd` + `rasterize_bwd` (16x16 tile in UB, 256-pixel SIMD, Faster-3DGS tile-level gradient reduction) + Ascend C `bin_expand` (contiguous per-core partition + MTE3 `DataCopyPad` eliminating D-cache false sharing & AICPU `repeat_interleave`/`ArgSort(int64)`) | **17.48** | 6.93 | 7.33 | 184.28 | **24.61x** | `2.98e-7` / `2.3e-7–8.1e-7` (`cos=1.0000000`) |
| **Round 3** | Ascend C kernel micro-optimizations: precomputed `-px/-py` per tile, `Axpy` FMA fusion for quadratic form `power`, scalar `VSEL` for `n_contrib`, batched 9-gradient `ReduceSum` with single `HardEvent::V_S` sync in `rasterize_bwd` (eliminating 8/9 `PipeBarrier<PIPE_ALL>()` stalls/Gaussian) | **17.59** (micro: `fwd_kern` -12–13%, `bwd_kern` -9%) | 7.29 | 7.07 | 184.28 | **24.46x** | `2.98e-7` / `2.4e-7–6.8e-7` (`cos=1.0000000`) |
| **Round 4** | Fused Ascend C `preprocess_fwd` + `preprocess_bwd` (`gs3d_preprocess_kernel.cpp`) replacing ~140 eager PyTorch ops (projection, 3D/2D covariance, conic, tile rects, SH deg 0–3 fwd+bwd) + direct `g_params(P, 16)` packing + single-sync `bg` | **13.44** | **4.76** | **5.39** | **183.55** | **32.01x** | `7.15e-7` / `4.7e-7–1.5e-6` (`cos=1.0000000`) |

### Kernel Microbenchmark (Ascend 910C, 48 AIV cores, 400x400)
| Kernel | P=4,700 (M=23.7k pairs) R2 → R3 | P=20,000 (M=101.7k pairs) R2 → R3 |
|---|---|---|
| `gs3d_rasterize_fwd_kernel` | 0.431 ms → **0.379 ms (-12.1%)** | 1.576 ms → **1.368 ms (-13.2%)** |
| `gs3d_rasterize_bwd_kernel` | 1.083 ms → **0.989 ms (-8.7%)** | 4.408 ms → **4.022 ms (-8.8%)** |

---

## End-to-End From-Scratch 3DGS Training (`train.py`, `--eval`, COLMAP 56 views, 400x400)

### 1. Matched 1,000-Iteration Head-to-Head Comparison (densify 300→800, opacity reset 600, SH upgrade 1000)

| Metric | Baseline (`pytorch_npu`, NPU 0) | **CANN / Ascend C** (`candidate`, NPU 1) | Comparison / Speedup |
|---|---:|---:|---:|
| **Total Wall Time** (incl. startup, I/O, PLY save) | **770.71 s** (12m 51s) | **49.68 s** | **15.51x faster** |
| **Training Loop Time** (1,000 iters) | **738 s** (`00:38:02 → 00:50:20`) | **23 s** (`00:38:01 → 00:38:24`) | **32.09x faster** |
| **Final Gaussian Count** (from 4,700) | **14,343** | **14,274** | -0.48% (matched) |
| **Iter 500 Test PSNR** | `21.00 dB` | `21.10 dB` | +0.10 dB |
| **Iter 1000 Held-Out Test PSNR (7 views)** | **26.08 dB** | **26.15 dB** | **+0.06 dB** |
| **Iter 1000 Held-Out Test SSIM (7 views)** | **0.9172** | **0.9182** | **+0.0010** |
| **Saved Test Renders** | `renders/ref1k_test_00..06.png` | `renders/cand1k_test_00..06.png` | GT: `renders/gt_test_00..06.png` |

### 2. Full 3,500-Iteration Convergence Run (SH 0→3, densify 500→2500, opacity reset 1500 & 3000)
- **CANN / Ascend C (`candidate/train.py`, NPU 1)**:
  - **Total Wall Time**: **161.21 s** (training loop **135 s**)
  - **Final Gaussians**: **76,562** (16.3x growth from 4,700)
  - **Test PSNR Progression**: Iter 1000 `26.02 dB` → Iter 2000 `29.28 dB` → Iter 3000 `30.22 dB` → Iter 3500 **`30.59 dB`**
  - **Final Held-Out Test Eval (7 views)**: **Mean PSNR = `30.51 dB`** (`29.88–31.69 dB`), **Mean SSIM = `0.9693`** (`0.9665–0.9737`)
  - **Saved Test Renders**: `renders/cand_test_00..06.png`
