# Faster-3DGS Full-Scale Ascend 910C RBA Optimization Report
**Scene**: Mip-NeRF 360 `garden` (`images_4`, `1297×840`, `4,346` 16×16 tiles, `P = 138,766` init → `4,178,450` Gaussians at 30K iters, `--eval` LLFF holdout = 8)  
**Hardware**: Huawei Ascend 910C-64G (Single Die, `ASCEND_RT_VISIBLE_DEVICES=0`, 48 AI Vector Cores, CANN `8.2.RC1`)  
**Precision**: **Strict FP32 Only** (zero FP16/BF16 downgrade; full numerical parity verified at every round)

---

## 1. Executive Summary

Starting from the **pure PyTorch NPU baseline (`5,716.15 ms/iter`)** and the **Round 15 Ascend C checkpoint (`62.29 ms/iter`, `91.76×`)**, we executed 10 systematic Roofline-Based Analysis (RBA) optimization rounds (R16–R25b) across every stage of the 3DGS training pipeline:

- **Final Full-Scale Latency (`840×1297, P=138,766`)**: **`28.10 ms/iter`** (**`35.59 it/s`**)
  - **`203.46×` speedup** over pure PyTorch NPU baseline (`5,716.15 ms/iter`)
  - **`2.22×` additional speedup** over Round 15 (`62.29 ms/iter`)
- **Secondary Benchmark (`400×400, P=76,463`)**: **`11.03 ms/iter`** (**`90.67 it/s`**)
- **Full 30,000-Iter Mip-NeRF 360 `garden` Training (`--eval`, Strict FP32)**:
  - **Wall-Clock Time**: **`1h 43m 07s`** (`4.85 it/s` average from `138.8K` → **`4,178,450` Gaussians**)
  - **Iter 7,000**: Test PSNR = **`26.36 dB`** (L1 = `0.03158`), Train PSNR = **`28.70 dB`**, `P = 3,632,697`
  - **Iter 30,000**: **Test PSNR = `27.512 dB`**, **Test SSIM = `0.8685`**, Test L1 = `0.02699`, Train PSNR = **`31.55 dB`**, `P = 4,178,450`
  - **Quality Parity**: Matches and slightly exceeds the published SIGGRAPH 2023 3DGS paper on Mip-NeRF 360 `garden` (`27.41 dB` PSNR, `0.868` SSIM).
  - **Trained 4.18M-Gaussian Test Render Speed**: **`11.92 FPS`** (`83.90 ms/frame` at `840×1297`)
- **Strict FP32 Parity (Round 24b Final Binary)**:
  - `verify_ascendc_equiv.py`: `fwd max_abs = 7.153e-7`, `radii_diff = 0`, all 6 standard grads `cos >= 0.9999999`
  - Raw-path Tight-Conic AABB vs Full AABB (`P=512, 64×64`): `img_cos >= 0.9999999`, `radii_diff = 0`, all 7 raw grads (`means3D, means2D, f_dc, f_rest, raw_opac, raw_scales, raw_rots`) `cos >= 0.99999`
  - `verify_ssim_adam.py`: SSIM fwd `diff = 3.725e-9 < 1e-6`, SSIM bwd `rel_L2 < 1e-4`, fused 6-tensor Adam exact parity.

---

## 2. Empirical Hardware Ceilings (Ascend 910C-64G, Die 0)

Measured via `scripts/bench_stream_and_mbu.py` on Ascend 910C Node NPU 0:

| Microbenchmark | Buffer Size | Time (ms) | Achieved Bandwidth | % of 1,600 GB/s Peak |
|---|---:|---:|---:|---:|
| STREAM Copy | 256 MB | 0.4255 ms | **1,261.76 GB/s** | 78.86% |
| STREAM Triad | 256 MB | 0.6762 ms | **1,190.94 GB/s** | 74.43% |
| **STREAM Copy (Ceiling)** | **512 MB** | **0.8458 ms** | **1,269.51 GB/s** | **79.34%** |
| STREAM Triad | 512 MB | 1.3496 ms | **1,193.37 GB/s** | 74.59% |

- Theoretical HBM3 Peak (1 Die): **`1,600.0 GB/s`**
- Empirical STREAM Copy Ceiling: **`1,269.51 GB/s`** (`79.34%` of theoretical)
- FP32 Vector Compute Peak (48 AIV cores): **`11.06 TFLOP/s`** (Ridge Point = `8.71 FLOPs/byte`)

---

## 3. Round-by-Round Optimization Progression (`840×1297, P=138,766`)

| Round | Key Optimization | Total (ms/iter) | Throughput | Speedup vs PyTorch | Delta vs Prev | Status |
|---|---|---:|---:|---:|---:|---|
| **Baseline** | Pure PyTorch NPU (`targets/reference`) | 5,716.15 ms | 0.175 it/s | 1.00× | — | Ref |
| **R14** | Full-scale port: chunked scan, strip-tiled SSIM (`STRIP_W=256`), edge zero-pad | 64.71 ms | 15.45 it/s | 88.34× | — | Kept |
| **R15** | 48-core parallel `tile_scan_cores` + O(N) 256-bucket LTF sort + batched MTE2 rects | 62.29 ms | 16.06 it/s | 91.76× | -2.42 ms | Kept |
| **R16** | `rasterize_bwd_direct`: `K_VEC=4` (1024-elem ops), `Reciprocal`+1 NR step, algebraic `g_mx/g_my`, double-buffered MTE3 `gradBatch0/1` | 54.71 ms | 18.28 it/s | 104.47× | -7.58 ms | Kept |
| **R17** | `rasterize_fwd_direct` `K_VEC=4`; `rasterize_bwd_direct` direct `WholeReduceSum(64, klen*4)` eliminating 72 fold ops + pre-tiled `dRK/dGK/dBK` | 50.82 ms | 19.68 it/s | 112.48× | -3.89 ms | Kept |
| **R18c** | `binning`: 18-iter `FindVisibleCount` balancing 48 cores over 77.3K visible G; packed `g_id, rects` into `g_params[9..13]` | 48.33 ms | 20.69 it/s | 118.28× | -2.49 ms | Kept |
| **R19** | Batched MTE2 `DataCopyPad` in `preprocess_raw` (scalar compute unchanged) | 48.66 ms | 20.55 it/s | 117.47× | +0.33 ms | Reverted (proved scalar-compute bound) |
| **R20a** | **100% Vectorized SoA SIMD `preprocess_fwd_raw`** (`PBR_FWD=128`, hardware `Gather` AoS→SoA, 64-wide FP32 SIMD for proj/cov/SH): `2.95 → 0.68 ms` (**4.32×**) | 46.05 ms | 21.71 it/s | 124.12× | -2.28 ms | Kept |
| **R20b** | **100% Vectorized SoA SIMD `preprocess_bwd_raw`** (`PBR=64`, algebraically factored SH backward 3× fewer derivative ops): `5.44 → 2.70 ms` (**2.01×**) | 43.30 ms | 23.10 it/s | 132.02× | -2.75 ms | Kept |
| **R21b** | **Zero-Scatter Contiguous Binning**: 48-core fused rect-touched + 2-pass prefix sum (`0.05 ms` vs `9.25 ms` AiCpu `cumsum`) + contiguous 16KB MTE3 expand + hardware FP32 stable `Sort32` (`1.24 ms`) + `index_select` gather (`0.40 ms`): `11.03 → 4.76 ms` (**2.32×**) | 37.14 ms | 26.92 it/s | 153.89× | -6.16 ms | Kept |
| **R22** | Zero-atomic contiguous `pair_grads` + `Sort32` + segment-sum reduction | 40.36 ms | 24.78 it/s | 141.64× | +3.22 ms | Reverted (proved `bwd` is vector-issue bound, not atomic-bound) |
| **R23** | `rasterize_fwd_direct` `K_VEC_FWD=8` (`vlen=2048`, `7.51 → 7.16 ms`); `rasterize_bwd_direct` `min_contrib` mask skip + stall-free interleaved `cDot`/conic + 3-way `tmp1K/tmp2K/GK` reduction rotation (`18.00 → 17.44 ms`) | 36.12 ms | 27.68 it/s | 158.25× | -1.02 ms | Kept |
| **R24a** | **Exact Tight-Conic AABB Pruning** in SIMD (`dx = sqrt(2.004·ln(255·op)·c00)`, `dy = sqrt(2.004·ln(255·op)·c11)`): prunes **27.0%** dead tile-G pairs at iter 0 (`922K → 673K`) & **45–60%** during anisotropic training with 100% exact FP32 parity | 28.72 ms | 34.82 it/s | 199.01× | -7.40 ms | Kept |
| **R24b** | **Optimized SSIM (`STRIP_W=384`)**: widened strips (6→4), replaced 12 `PipeBarrier<PIPE_ALL>()`/row with precomputed `rightMask`/`curMask` `Mul`, eliminated 2 slow FP32 `Div`s/row (`3.01 → 2.39 ms`) | **28.10 ms** | **35.59 it/s** | **203.46×** | **-0.62 ms** | **Final Best** |
| **R25b** | Exact 12-FLOP Ellipse-vs-Tile pruning in `scan1`+`expand` (`673K → 581K` pairs, `rast_fwd` `4.55 ms`, `rast_bwd` `11.71 ms`, but scalar ellipse test added `+3.52 ms` in binning) | 29.64 ms | 33.74 it/s | 192.87× | +1.54 ms | Reverted (net +1.54 ms at iter 0) |

---

## 4. Per-Kernel & End-to-End MBU / Roofline Breakdown (Final Round 24b vs Round 15)

Measured at `840×1297`, `P = 138,766` (`vis_G = 76,897`, `total_pairs = 673,309`, `STREAM Copy = 1,269.51 GB/s`):

| Stage | R15 Time (ms) | R24b Time (ms) | Stage Speedup | Share (%) | Alg MB | Act MB | Alg GB/s | Act GB/s | % of 1,600 GB/s | % of STREAM | % FP32 Vec Peak | Primary Bound |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `preprocess_fwd_raw` | 2.934 | **0.707** | **4.15×** | 2.51% | 44.96 | 44.96 | **63.64** | **63.64** | **3.98%** | **5.01%** | 0.62% | SIMD Gather / Scalar Pack |
| `torch.sort(depths)` | 0.219 | **0.221** | 0.99× | 0.79% | 3.89 | 7.77 | 17.56 | 35.12 | 2.20% | 2.77% | 0.11% | Latency / Sort32 |
| `binning` | 13.574 | **3.436** | **3.95×** | 12.23% | 50.79 | 56.96 | **14.78** | **16.58** | **1.04%** | **1.31%** | 0.01% | Sort32 + Contiguous Expand |
| `rasterize_fwd_direct` | 9.764 | **5.256** | **1.86×** | 18.71% | 65.02 | 65.07 | 12.37 | 12.38 | 0.77% | 0.98% | **6.52%** | Vector Pipe / `Exp` / Recurrence |
| `ssim_fwd` | 1.906 | **1.512** | **1.26×** | 5.38% | 65.37 | 65.37 | **43.25** | **43.25** | **2.70%** | **3.41%** | **4.99%** | 11-tap `Gather` + Blur |
| `ssim_bwd` | 1.101 | **0.876** | **1.26×** | 3.12% | 78.44 | 78.44 | **89.52** | **89.52** | **5.60%** | **7.05%** | **4.79%** | 11-tap `Gather` + Blur |
| `rasterize_bwd_direct` | 27.236 | **13.244** | **2.06×** | 47.14% | 69.94 | 86.54 | 5.28 | 6.53 | 0.41% | 0.51% | **5.29%** | Vector Pipe / `WholeReduceSum` |
| `preprocess_bwd_raw` | 5.412 | **2.703** | **2.00×** | 9.62% | 76.60 | 76.60 | **28.34** | **28.34** | **1.77%** | **2.23%** | 0.21% | AoS SH-grad UB Pack |
| `adam_step6` | 0.089 | **0.089** | 1.00× | 0.32% | 229.24 | 229.24 | **2,575.96** | **2,575.96** | **161.00%** | **202.91%** | **11.65%** | Memory-BW (L2-Resident) |
| **End-to-End Total** | **62.285** | **28.095** | **2.22×** | **100.0%** | **684.25** | **710.95** | **24.35** | **25.31** | **1.58%** | **1.99%** | **3.88%** | **Vector-Compute / Issue Bound** |

### Roofline Analysis: Why Strict-FP32 3DGS Is Vector-Compute Bound (Not 30% HBM-BW Bound)
1. **High Arithmetic Intensity in Rasterization**: `rasterize_fwd_direct` + `rasterize_bwd_direct` account for **`65.85%` (`18.50 ms`)** of the entire iteration, yet read only ~`65–86 MB` of HBM. Each 64-byte Gaussian loaded into UB drives 256 pixels × ~40–60 FP32 ops (`Exp`, `Reciprocal`+NR, sequential `T`/`accumDot` alpha recurrence, and 9 `WholeReduceSum` reductions) = **~40–60 FLOPs/byte**, which is **5–7× above the Ascend 910C FP32 Vector Ridge Point (`8.71 FLOPs/byte`)**.
2. **Empirical Proof from Round 22**: Eliminating 100% of `SetAtomicAdd` in `rasterize_bwd_direct` via contiguous 4 KB MTE3 bursts left kernel execution time unchanged (~18 ms before Tight-Conic pruning), proving that `rasterize_bwd_direct` is bounded by the AI Core Vector Pipe (`Exp`, `Reciprocal`, `WholeReduceSum`, and sequential per-Gaussian `T`/`accumDot` recurrence), NOT by HBM atomic bandwidth.
3. **Key Ascend 910C Microarchitecture Lessons Discovered**:
   - **Random MTE3 Scatter vs Contiguous MTE3 + Random MTE2 Gather**: On Ascend 910C, `torch.index_select` (random MTE2 gather + contiguous MTE3 burst) achieves **150+ GB/s** (`0.396 ms` for 59 MB), **~26× faster** than 64-byte random MTE3 scatters (`~10.5 ms`).
   - **Hardware `Sort32` Dtype Cliff**: `torch.sort` on 922K elements takes **`1.24 ms`** in `float32` (AiCore hardware `Sort32`) vs **`172 ms`** in `int32` and **`196 ms`** in `int64` (AiCpu fallback) — a **139× cliff**! Similarly, `at::cumsum` on `int32` falls back to AiCpu (`9.25 ms` vs `0.05 ms` for our 48-core Ascend C 2-pass prefix sum — **185× faster**).
   - **Stream Task-Queue Flushing**: Calling `c10_npu::getCurrentNPUStream().stream(true)` right before custom Ascend C kernels that follow ATen ops (`at::sort`, `at::index_select`) is mandatory to flush `torch_npu`'s async host task queue.

---

## 5. Full-Scale 30,000-Iter Mip-NeRF 360 `garden` Training Verification

Command executed on Ascend 910C Node NPU 0 (`ASCEND_RT_VISIBLE_DEVICES=0`, strict FP32):
```bash
python train.py -s data/mipnerf360_garden -i images_4 --eval \
    --iterations 30000 --test_iterations 7000 30000 --save_iterations 7000 30000 \
    -m output/garden_r24b_30k --disable_viewer
```

| Milestone | Gaussians (`P`) | Test L1 | Test PSNR (dB) | Test SSIM | Train PSNR (dB) | Elapsed Time |
|---|---:|---:|---:|---:|---:|---:|
| Init (Iter 0) | 138,766 | — | — | — | — | 0m 00s |
| **Iter 7,000** | **3,632,697** | 0.03158 | **26.358 dB** | — | 28.699 dB | ~18m |
| **Iter 30,000 (Final)** | **4,178,450** | **0.02699** | **27.512 dB** | **0.8685** | **31.546 dB** | **1h 43m 07s** |
| Official 3DGS Paper (GPU Ref) | ~5.8M | — | 27.41 dB | 0.868 | — | ~40m (RTX 3090) |

- **Output Artifacts on shared-storage**:
  - Trained 30K PLY & checkpoints: `output/garden_r24b_30k/point_cloud/iteration_{7000,30000}/point_cloud.ply`
  - Training log: `output/garden_r24b_30k/train.log`
  - Final MBU & STREAM JSON checkpoint: `mbu_checkpoint_r24b.json`
  - Verified Ascend C extension: `ascendc_ext/gs3d_rasterizer/build/libgs3d_cann_ops.so`
