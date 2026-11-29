# Faster-3DGS-Ascend

Native **CANN `8.2.RC1` / Ascend C++** port of 3D Gaussian Splatting (`diff-gaussian-rasterization` CUDA → Ascend C `libgs3d_cann_ops.so`, registered via `TORCH_LIBRARY(gs3d_cann, PrivateUse1)`) on **Ascend 910C** (FP32).

## What Was Optimized (5 Hand-Written Ascend C Kernels)
1. **`gs3d_preprocess_fwd_kernel` & `gs3d_preprocess_bwd_kernel` (`gs3d_preprocess_kernel.cpp`)**: Fuses 3D→2D projection, 3D/2D covariance, conic, tile bounding rects, direct 16-float `g_params` packing, and SH degree 0–3 forward & analytical backward (replacing ~140 eager PyTorch NPU ops).
2. **`gs3d_bin_expand_kernel` (`gs3d_rasterizer_kernel.cpp`)**: Contiguous per-core partitioning + UB staging + MTE3 `DataCopyPad` + AI Core FP32 sorting (eliminated AiCPU `repeat_interleave` and `int64 ArgSort` fallbacks).
3. **`gs3d_rasterize_fwd_kernel` & `gs3d_rasterize_bwd_kernel` (`gs3d_rasterizer_kernel.cpp`)**: 16×16 tile resident in 192 KB UB, 256-pixel SIMD alpha-blending (`Axpy` FMA, scalar `VSEL` `n_contrib`), Faster-3DGS tile-level UB gradient reduction, and single `HardEvent::V_S` batched 9-gradient sync (eliminating 8/9 `PIPE_ALL` barriers per Gaussian).

## Key Results (Ascend 910C, FP32, COLMAP 56-View `400×400` `--eval`)
- **Per-Iteration Benchmark**: `430.15 → 13.44 ms` (**`32.01×`**; Forward `74.1×`, Backward `13.3×`), Peak HBM `1,299.93 → 183.55 MB` (**`7.08×`↓**).
- **FP32 Numerical Parity**: Forward `max_abs = 7.15e-7` (`radii_diff = 0`); all 6 backward gradients `rel_L2 = 4.7e-7 ~ 1.5e-6`, `cos_sim = 1.000000`.
- **From-Scratch Training (`train.py`, 7 Held-Out Test Views)**:
  - **1,000-iter Paired**: Training loop **`738 s → 23 s`** (**`32.09×`**), Wall time `770.7 → 49.7 s` (`15.51×`), Test PSNR **`26.15 vs 26.08 dB`**, SSIM `0.9182 vs 0.9172`.
  - **3,500-iter Full Convergence** (`4,700 → 76,562` Gaussians): **`135 s`** training loop, **Test PSNR = `30.51 dB`**, **SSIM = `0.9693`**.

---

## Update (2026-11-29): Full-Scale Mip-NeRF 360 `garden` (`1297×840`, R14–R24b: `203.46×` & 30K `27.512 dB` PSNR)

Synced the complete R14–R24b Ascend C++ sources into [`ascendc_ext/gs3d_rasterizer/`](./ascendc_ext/gs3d_rasterizer/) (100% SoA SIMD `gs3d_preprocess_raw_kernel.cpp`, zero-scatter contiguous `gs3d_binning_kernel.cpp`, Exact Tight-Conic AABB pruning, `K_VEC_FWD=8` `gs3d_rasterizer_direct.cpp`, `STRIP_W=384` `gs3d_ssim_kernel.cpp`), achieving **`28.10 ms/iter` (`203.46×` vs PyTorch)** at `1297×840` and full **30,000-iter `garden` (`4.18M` G)** convergence in **`1h 43m`** with **Test PSNR `27.512 dB` / SSIM `0.8685`**.
- Full trace: [`../traces/08_faster_3dgs_fullscale_30k_trace.md`](../traces/08_faster_3dgs_fullscale_30k_trace.md)
