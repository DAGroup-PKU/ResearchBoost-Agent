#include "kernel_operator.h"

constexpr float SH_C0 = 0.28209479177387814f;
constexpr float SH_C1 = 0.4886025119029199f;
constexpr float SH_C2_0 = 1.0925484305920792f;
constexpr float SH_C2_1 = -1.0925484305920792f;
constexpr float SH_C2_2 = 0.31539156525252005f;
constexpr float SH_C2_3 = -1.0925484305920792f;
constexpr float SH_C2_4 = 0.5462742152960396f;
constexpr float SH_C3_0 = -0.5900435899266435f;
constexpr float SH_C3_1 = 2.890611442640554f;
constexpr float SH_C3_2 = -0.4570457994644658f;
constexpr float SH_C3_3 = 0.3731763325901154f;
constexpr float SH_C3_4 = -0.4570457994644658f;
constexpr float SH_C3_5 = 1.445305721320277f;
constexpr float SH_C3_6 = -0.5900435899266435f;

template <typename T>
__aicore__ inline AscendC::LocalTensor<T> UbAllocP(
    AscendC::TBuf<AscendC::TPosition::VECCALC>& buf, uint32_t n, uint32_t& off)
{
    auto t = buf.GetWithOffset<T>(n, off);
    off += ((n * static_cast<uint32_t>(sizeof(T)) + 31u) / 32u) * 32u;
    return t;
}

__aicore__ inline float fast_sqrt(float x) {
    if (x <= 0.0f) return 0.0f;
    union { float f; uint32_t u; } v;
    v.f = x;
    v.u = (v.u >> 1) + 0x1fc00000u;
    float y = v.f;
    y = 0.5f * (y + x / y);
    y = 0.5f * (y + x / y);
    y = 0.5f * (y + x / y);
    y = 0.5f * (y + x / y);
    return y;
}

__aicore__ inline int32_t my_floori(float x) {
    int32_t i = static_cast<int32_t>(x);
    return (x < static_cast<float>(i)) ? (i - 1) : i;
}

__aicore__ inline int32_t my_ceili(float x) {
    int32_t i = static_cast<int32_t>(x);
    return (x > static_cast<float>(i)) ? (i + 1) : i;
}

// ============================================================================
// Round 4: Fused Ascend C Preprocess Forward Kernel
//   Replaces ~60 eager PyTorch NPU ops with a single 48-core Ascend C kernel.
//   Contiguous per-core partitioning + UB staging + MTE3 DataCopyPad.
// ============================================================================
extern "C" __global__ __aicore__ void gs3d_preprocess_fwd_kernel(
    GM_ADDR means3D_gm,
    GM_ADDR means2D_gm,
    GM_ADDR sh_gm,
    GM_ADDR opacities_gm,
    GM_ADDR scales_gm,
    GM_ADDR rotations_gm,
    GM_ADDR viewmatrix_gm,
    GM_ADDR projmatrix_gm,
    GM_ADDR campos_gm,
    GM_ADDR out_g_params_gm,
    GM_ADDR out_depths_gm,
    GM_ADDR out_radii_gm,
    GM_ADDR out_rects_gm,
    uint32_t P,
    uint32_t K,
    int32_t H,
    int32_t W,
    int32_t sh_degree,
    float tan_fovx,
    float tan_fovy,
    float scale_modifier)
{
    uint32_t blockIdx = AscendC::GetBlockIdx();
    uint32_t blockNum = AscendC::GetBlockNum();

    uint32_t chunk = (P + blockNum - 1) / blockNum;
    uint32_t p_start = blockIdx * chunk;
    uint32_t p_end = p_start + chunk;
    if (p_start >= P) return;
    if (p_end > P) p_end = P;

    constexpr uint32_t PB = 64;
    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> ubBuf;
    pipe.InitBuffer(ubBuf, 32 * 1024);

    uint32_t off = 0;
    auto gpUb     = UbAllocP<float>(ubBuf, PB * 16, off);    // 4096 B
    auto depthUb  = UbAllocP<float>(ubBuf, PB, off);         // 256 B
    auto radiiUb  = UbAllocP<int32_t>(ubBuf, PB, off);       // 256 B
    auto rectsUb  = UbAllocP<int32_t>(ubBuf, PB * 4, off);   // 1024 B

    AscendC::GlobalTensor<float> m3dGm, m2dGm, shGm, opGm, scGm, rotGm, viewGm, projGm, camGm;
    m3dGm.SetGlobalBuffer((__gm__ float*)means3D_gm);
    m2dGm.SetGlobalBuffer((__gm__ float*)means2D_gm);
    shGm.SetGlobalBuffer((__gm__ float*)sh_gm);
    opGm.SetGlobalBuffer((__gm__ float*)opacities_gm);
    scGm.SetGlobalBuffer((__gm__ float*)scales_gm);
    rotGm.SetGlobalBuffer((__gm__ float*)rotations_gm);
    viewGm.SetGlobalBuffer((__gm__ float*)viewmatrix_gm);
    projGm.SetGlobalBuffer((__gm__ float*)projmatrix_gm);
    camGm.SetGlobalBuffer((__gm__ float*)campos_gm);

    AscendC::GlobalTensor<float> gpGm, depGm;
    AscendC::GlobalTensor<int32_t> radGm, rectGm;
    gpGm.SetGlobalBuffer((__gm__ float*)out_g_params_gm);
    depGm.SetGlobalBuffer((__gm__ float*)out_depths_gm);
    radGm.SetGlobalBuffer((__gm__ int32_t*)out_radii_gm);
    rectGm.SetGlobalBuffer((__gm__ int32_t*)out_rects_gm);

    float V[16], PM[16], cam[3];
    for (int i = 0; i < 16; ++i) {
        V[i] = viewGm.GetValue(i);
        PM[i] = projGm.GetValue(i);
    }
    cam[0] = camGm.GetValue(0);
    cam[1] = camGm.GetValue(1);
    cam[2] = camGm.GetValue(2);

    float Hf = static_cast<float>(H);
    float Wf = static_cast<float>(W);
    float focal_x = Wf / (2.0f * tan_fovx);
    float focal_y = Hf / (2.0f * tan_fovy);
    float limx = 1.3f * tan_fovx;
    float limy = 1.3f * tan_fovy;
    int32_t grid_x = (W + 15) / 16;
    int32_t grid_y = (H + 15) / 16;

    for (uint32_t b0 = p_start; b0 < p_end; b0 += PB) {
        uint32_t curB = (b0 + PB <= p_end) ? PB : (p_end - b0);
        AscendC::Duplicate(gpUb, 0.0f, curB * 16);
        AscendC::PipeBarrier<PIPE_ALL>();

        for (uint32_t j = 0; j < curB; ++j) {
            uint32_t p = b0 + j;
            float x = m3dGm.GetValue(p * 3 + 0);
            float y = m3dGm.GetValue(p * 3 + 1);
            float z = m3dGm.GetValue(p * 3 + 2);

            float vx = x * V[0] + y * V[4] + z * V[8]  + V[12];
            float vy = x * V[1] + y * V[5] + z * V[9]  + V[13];
            float vz = x * V[2] + y * V[6] + z * V[10] + V[14];
            depthUb.SetValue(j, vz);
            bool in_frustum = (vz > 0.2f);

            float cx = x * PM[0] + y * PM[4] + z * PM[8]  + PM[12];
            float cy = x * PM[1] + y * PM[5] + z * PM[9]  + PM[13];
            float cw = x * PM[3] + y * PM[7] + z * PM[11] + PM[15];
            float pw = 1.0f / (cw + 1e-7f);
            float px_ndc = cx * pw + m2dGm.GetValue(p * 3 + 0);
            float py_ndc = cy * pw + m2dGm.GetValue(p * 3 + 1);
            float mx = ((px_ndc + 1.0f) * Wf - 1.0f) * 0.5f;
            float my = ((py_ndc + 1.0f) * Hf - 1.0f) * 0.5f;

            // Cov3D from scales & rotations
            float s0 = scGm.GetValue(p * 3 + 0) * scale_modifier;
            float s1 = scGm.GetValue(p * 3 + 1) * scale_modifier;
            float s2 = scGm.GetValue(p * 3 + 2) * scale_modifier;
            float q0 = rotGm.GetValue(p * 4 + 0);
            float q1 = rotGm.GetValue(p * 4 + 1);
            float q2 = rotGm.GetValue(p * 4 + 2);
            float q3 = rotGm.GetValue(p * 4 + 3);
            float inv_qn = 1.0f / fast_sqrt(q0 * q0 + q1 * q1 + q2 * q2 + q3 * q3 + 1e-12f);
            float qr = q0 * inv_qn, qx = q1 * inv_qn, qy = q2 * inv_qn, qz = q3 * inv_qn;

            float r00 = 1.0f - 2.0f * (qy * qy + qz * qz);
            float r01 = 2.0f * (qx * qy - qr * qz);
            float r02 = 2.0f * (qx * qz + qr * qy);
            float r10 = 2.0f * (qx * qy + qr * qz);
            float r11 = 1.0f - 2.0f * (qx * qx + qz * qz);
            float r12 = 2.0f * (qy * qz - qr * qx);
            float r20 = 2.0f * (qx * qz - qr * qy);
            float r21 = 2.0f * (qy * qz + qr * qx);
            float r22 = 1.0f - 2.0f * (qx * qx + qy * qy);

            float l00 = r00 * s0, l01 = r01 * s1, l02 = r02 * s2;
            float l10 = r10 * s0, l11 = r11 * s1, l12 = r12 * s2;
            float l20 = r20 * s0, l21 = r21 * s1, l22 = r22 * s2;

            float m00 = l00 * l00 + l01 * l01 + l02 * l02;
            float m01 = l00 * l10 + l01 * l11 + l02 * l12;
            float m02 = l00 * l20 + l01 * l21 + l02 * l22;
            float m11 = l10 * l10 + l11 * l11 + l12 * l12;
            float m12 = l10 * l20 + l11 * l21 + l12 * l22;
            float m22 = l20 * l20 + l21 * l21 + l22 * l22;

            float tz = (vz > 0.2f) ? vz : 0.2f;
            float rx = vx / tz;
            if (rx < -limx) rx = -limx; else if (rx > limx) rx = limx;
            float ry = vy / tz;
            if (ry < -limy) ry = -limy; else if (ry > limy) ry = limy;
            float tx = rx * tz;
            float ty = ry * tz;

            float inv_tz = 1.0f / tz;
            float inv_tz2 = inv_tz * inv_tz;
            float j00 = focal_x * inv_tz;
            float j02 = -(focal_x * tx) * inv_tz2;
            float j11 = focal_y * inv_tz;
            float j12 = -(focal_y * ty) * inv_tz2;

            // T = J @ viewmatrix[:3,:3].T
            float t00 = j00 * V[0] + j02 * V[2];
            float t01 = j00 * V[4] + j02 * V[6];
            float t02 = j00 * V[8] + j02 * V[10];
            float t10 = j11 * V[1] + j12 * V[2];
            float t11 = j11 * V[5] + j12 * V[6];
            float t12 = j11 * V[9] + j12 * V[10];

            float u0 = t00 * m00 + t01 * m01 + t02 * m02;
            float u1 = t00 * m01 + t01 * m11 + t02 * m12;
            float u2 = t00 * m02 + t01 * m12 + t02 * m22;
            float v0 = t10 * m00 + t11 * m01 + t12 * m02;
            float v1 = t10 * m01 + t11 * m11 + t12 * m12;
            float v2 = t10 * m02 + t11 * m12 + t12 * m22;

            float c00 = u0 * t00 + u1 * t01 + u2 * t02 + 0.3f;
            float c01 = u0 * t10 + u1 * t11 + u2 * t12;
            float c11 = v0 * t10 + v1 * t11 + v2 * t12 + 0.3f;

            float det = c00 * c11 - c01 * c01;
            bool valid_det = (det > 1e-12f);
            float inv_det = valid_det ? (1.0f / det) : 1.0f;
            float conA = c11 * inv_det;
            float conB = -c01 * inv_det;
            float conC = c00 * inv_det;

            float mid = 0.5f * (c00 + c11);
            float disc_arg = mid * mid - det;
            if (disc_arg < 0.1f) disc_arg = 0.1f;
            float disc = fast_sqrt(disc_arg);
            float lam = mid + disc;
            if (lam < 0.0f) lam = 0.0f;
            int32_t my_rad = my_ceili(3.0f * fast_sqrt(lam));

            int32_t bx_min = my_floori((mx - static_cast<float>(my_rad)) * 0.0625f);
            int32_t bx_max = my_floori((mx + static_cast<float>(my_rad) + 16.0f) * 0.0625f);
            int32_t by_min = my_floori((my - static_cast<float>(my_rad)) * 0.0625f);
            int32_t by_max = my_floori((my + static_cast<float>(my_rad) + 16.0f) * 0.0625f);
            if (bx_min < 0) bx_min = 0; else if (bx_min > grid_x) bx_min = grid_x;
            if (bx_max < 0) bx_max = 0; else if (bx_max > grid_x) bx_max = grid_x;
            if (by_min < 0) by_min = 0; else if (by_min > grid_y) by_min = grid_y;
            if (by_max < 0) by_max = 0; else if (by_max > grid_y) by_max = grid_y;

            int32_t touched = (bx_max - bx_min) * (by_max - by_min);
            bool valid = in_frustum && valid_det && (my_rad > 0) && (touched > 0);
            radiiUb.SetValue(j, valid ? my_rad : 0);
            depthUb.SetValue(j, valid ? vz : 1e30f);
            rectsUb.SetValue(j * 4 + 0, valid ? bx_min : 0);
            rectsUb.SetValue(j * 4 + 1, valid ? bx_max : 0);
            rectsUb.SetValue(j * 4 + 2, valid ? by_min : 0);
            rectsUb.SetValue(j * 4 + 3, valid ? by_max : 0);

            // SH evaluation
            float dx = x - cam[0], dy = y - cam[1], dz = z - cam[2];
            float inv_dn = 1.0f / (fast_sqrt(dx * dx + dy * dy + dz * dz) + 1e-8f);
            float nx = dx * inv_dn, ny = dy * inv_dn, nz = dz * inv_dn;

            uint32_t sh_base = p * K * 3;
            float col[3];
            for (int c = 0; c < 3; ++c) {
                float res = SH_C0 * shGm.GetValue(sh_base + 0 * 3 + c);
                if (sh_degree > 0) {
                    res = res
                        - SH_C1 * ny * shGm.GetValue(sh_base + 1 * 3 + c)
                        + SH_C1 * nz * shGm.GetValue(sh_base + 2 * 3 + c)
                        - SH_C1 * nx * shGm.GetValue(sh_base + 3 * 3 + c);
                    if (sh_degree > 1) {
                        float xx = nx * nx, yy = ny * ny, zz = nz * nz;
                        float xy = nx * ny, yz = ny * nz, xz = nx * nz;
                        res = res
                            + SH_C2_0 * xy * shGm.GetValue(sh_base + 4 * 3 + c)
                            + SH_C2_1 * yz * shGm.GetValue(sh_base + 5 * 3 + c)
                            + SH_C2_2 * (2.0f * zz - xx - yy) * shGm.GetValue(sh_base + 6 * 3 + c)
                            + SH_C2_3 * xz * shGm.GetValue(sh_base + 7 * 3 + c)
                            + SH_C2_4 * (xx - yy) * shGm.GetValue(sh_base + 8 * 3 + c);
                        if (sh_degree > 2) {
                            res = res
                                + SH_C3_0 * ny * (3.0f * xx - yy) * shGm.GetValue(sh_base + 9 * 3 + c)
                                + SH_C3_1 * xy * nz * shGm.GetValue(sh_base + 10 * 3 + c)
                                + SH_C3_2 * ny * (4.0f * zz - xx - yy) * shGm.GetValue(sh_base + 11 * 3 + c)
                                + SH_C3_3 * nz * (2.0f * zz - 3.0f * xx - 3.0f * yy) * shGm.GetValue(sh_base + 12 * 3 + c)
                                + SH_C3_4 * nx * (4.0f * zz - xx - yy) * shGm.GetValue(sh_base + 13 * 3 + c)
                                + SH_C3_5 * nz * (xx - yy) * shGm.GetValue(sh_base + 14 * 3 + c)
                                + SH_C3_6 * nx * (xx - 3.0f * yy) * shGm.GetValue(sh_base + 15 * 3 + c);
                        }
                    }
                }
                res += 0.5f;
                col[c] = (res > 0.0f) ? res : 0.0f;
            }

            uint32_t gb = j * 16;
            gpUb.SetValue(gb + 0, mx);
            gpUb.SetValue(gb + 1, my);
            gpUb.SetValue(gb + 2, conA);
            gpUb.SetValue(gb + 3, conB);
            gpUb.SetValue(gb + 4, conC);
            gpUb.SetValue(gb + 5, opGm.GetValue(p));
            gpUb.SetValue(gb + 6, col[0]);
            gpUb.SetValue(gb + 7, col[1]);
            gpUb.SetValue(gb + 8, col[2]);
            auto gpUbI32 = gpUb.ReinterpretCast<int32_t>();
            gpUbI32.SetValue(gb + 9,  static_cast<int32_t>(p));
            gpUbI32.SetValue(gb + 10, bx_min);
            gpUbI32.SetValue(gb + 11, bx_max);
            gpUbI32.SetValue(gb + 12, by_min);
            gpUbI32.SetValue(gb + 13, by_max);
        }

        AscendC::PipeBarrier<PIPE_ALL>();
        AscendC::DataCopyExtParams cp_gp{1, static_cast<uint32_t>(curB * 16 * 4), 0, 0, 0};
        AscendC::DataCopyExtParams cp_1{1, static_cast<uint32_t>(curB * 4), 0, 0, 0};
        AscendC::DataCopyExtParams cp_4{1, static_cast<uint32_t>(curB * 4 * 4), 0, 0, 0};
        AscendC::DataCopyPad(gpGm[b0 * 16], gpUb, cp_gp);
        AscendC::DataCopyPad(depGm[b0], depthUb, cp_1);
        AscendC::DataCopyPad(radGm[b0], radiiUb, cp_1);
        AscendC::DataCopyPad(rectGm[b0 * 4], rectsUb, cp_4);
        AscendC::PipeBarrier<PIPE_ALL>();
    }
}

// ============================================================================
// Round 4: Fused Ascend C Preprocess Backward Kernel
//   Exact analytical reverse-mode AD matching preprocess_gaussians to <1e-6.
// ============================================================================
extern "C" __global__ __aicore__ void gs3d_preprocess_bwd_kernel(
    GM_ADDR means3D_gm,
    GM_ADDR sh_gm,
    GM_ADDR scales_gm,
    GM_ADDR rotations_gm,
    GM_ADDR radii_gm,
    GM_ADDR grad_g_gm,
    GM_ADDR viewmatrix_gm,
    GM_ADDR projmatrix_gm,
    GM_ADDR campos_gm,
    GM_ADDR out_grad_m3d_gm,
    GM_ADDR out_grad_m2d_gm,
    GM_ADDR out_grad_sc_gm,
    GM_ADDR out_grad_rot_gm,
    GM_ADDR out_grad_sh_gm,
    uint32_t P,
    uint32_t K,
    int32_t H,
    int32_t W,
    int32_t sh_degree,
    float tan_fovx,
    float tan_fovy,
    float scale_modifier)
{
    uint32_t blockIdx = AscendC::GetBlockIdx();
    uint32_t blockNum = AscendC::GetBlockNum();

    uint32_t chunk = (P + blockNum - 1) / blockNum;
    uint32_t p_start = blockIdx * chunk;
    uint32_t p_end = p_start + chunk;
    if (p_start >= P) return;
    if (p_end > P) p_end = P;

    constexpr uint32_t PB = 32;
    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> ubBuf;
    pipe.InitBuffer(ubBuf, 32 * 1024);

    uint32_t off = 0;
    auto gm3dUb = UbAllocP<float>(ubBuf, PB * 3, off);
    auto gm2dUb = UbAllocP<float>(ubBuf, PB * 3, off);
    auto gscUb  = UbAllocP<float>(ubBuf, PB * 3, off);
    auto grotUb = UbAllocP<float>(ubBuf, PB * 4, off);
    auto gshUb  = UbAllocP<float>(ubBuf, PB * 16 * 3, off); // max K=16 -> 6144 B

    AscendC::GlobalTensor<float> m3dGm, shGm, scGm, rotGm, ggGm, viewGm, projGm, camGm;
    AscendC::GlobalTensor<int32_t> radGm;
    m3dGm.SetGlobalBuffer((__gm__ float*)means3D_gm);
    shGm.SetGlobalBuffer((__gm__ float*)sh_gm);
    scGm.SetGlobalBuffer((__gm__ float*)scales_gm);
    rotGm.SetGlobalBuffer((__gm__ float*)rotations_gm);
    radGm.SetGlobalBuffer((__gm__ int32_t*)radii_gm);
    ggGm.SetGlobalBuffer((__gm__ float*)grad_g_gm);
    viewGm.SetGlobalBuffer((__gm__ float*)viewmatrix_gm);
    projGm.SetGlobalBuffer((__gm__ float*)projmatrix_gm);
    camGm.SetGlobalBuffer((__gm__ float*)campos_gm);

    AscendC::GlobalTensor<float> om3dGm, om2dGm, oscGm, orotGm, oshGm;
    om3dGm.SetGlobalBuffer((__gm__ float*)out_grad_m3d_gm);
    om2dGm.SetGlobalBuffer((__gm__ float*)out_grad_m2d_gm);
    oscGm.SetGlobalBuffer((__gm__ float*)out_grad_sc_gm);
    orotGm.SetGlobalBuffer((__gm__ float*)out_grad_rot_gm);
    oshGm.SetGlobalBuffer((__gm__ float*)out_grad_sh_gm);

    float V[16], PM[16], cam[3];
    for (int i = 0; i < 16; ++i) {
        V[i] = viewGm.GetValue(i);
        PM[i] = projGm.GetValue(i);
    }
    cam[0] = camGm.GetValue(0);
    cam[1] = camGm.GetValue(1);
    cam[2] = camGm.GetValue(2);

    float Hf = static_cast<float>(H);
    float Wf = static_cast<float>(W);
    float focal_x = Wf / (2.0f * tan_fovx);
    float focal_y = Hf / (2.0f * tan_fovy);
    float limx = 1.3f * tan_fovx;
    float limy = 1.3f * tan_fovy;

    for (uint32_t b0 = p_start; b0 < p_end; b0 += PB) {
        uint32_t curB = (b0 + PB <= p_end) ? PB : (p_end - b0);
        AscendC::Duplicate(gm3dUb, 0.0f, curB * 3);
        AscendC::Duplicate(gm2dUb, 0.0f, curB * 3);
        AscendC::Duplicate(gscUb,  0.0f, curB * 3);
        AscendC::Duplicate(grotUb, 0.0f, curB * 4);
        AscendC::Duplicate(gshUb,  0.0f, curB * K * 3);
        AscendC::PipeBarrier<PIPE_ALL>();

        for (uint32_t j = 0; j < curB; ++j) {
            uint32_t p = b0 + j;
            if (radGm.GetValue(p) <= 0) continue;

            float d_mx   = ggGm.GetValue(p * 16 + 0);
            float d_my   = ggGm.GetValue(p * 16 + 1);
            float d_conA = ggGm.GetValue(p * 16 + 2);
            float d_conB = ggGm.GetValue(p * 16 + 3);
            float d_conC = ggGm.GetValue(p * 16 + 4);
            float d_cr   = ggGm.GetValue(p * 16 + 6);
            float d_cg   = ggGm.GetValue(p * 16 + 7);
            float d_cb   = ggGm.GetValue(p * 16 + 8);

            float x = m3dGm.GetValue(p * 3 + 0);
            float y = m3dGm.GetValue(p * 3 + 1);
            float z = m3dGm.GetValue(p * 3 + 2);

            float g_x = 0.0f, g_y = 0.0f, g_z = 0.0f;

            // --- Path 1: means2D_px -> p_proj_xy -> p_clip -> means3D & means2D ---
            float d_px_ndc = d_mx * (0.5f * Wf);
            float d_py_ndc = d_my * (0.5f * Hf);
            gm2dUb.SetValue(j * 3 + 0, d_px_ndc);
            gm2dUb.SetValue(j * 3 + 1, d_py_ndc);

            float cx = x * PM[0] + y * PM[4] + z * PM[8]  + PM[12];
            float cy = x * PM[1] + y * PM[5] + z * PM[9]  + PM[13];
            float cw = x * PM[3] + y * PM[7] + z * PM[11] + PM[15];
            float pw = 1.0f / (cw + 1e-7f);
            float d_cx = d_px_ndc * pw;
            float d_cy = d_py_ndc * pw;
            float d_cw = -(d_px_ndc * cx + d_py_ndc * cy) * (pw * pw);

            g_x += d_cx * PM[0] + d_cy * PM[1] + d_cw * PM[3];
            g_y += d_cx * PM[4] + d_cy * PM[5] + d_cw * PM[7];
            g_z += d_cx * PM[8] + d_cy * PM[9] + d_cw * PM[11];

            // --- Path 2: conic -> cov2D -> (T_mat, cov3D) -> (p_view, scales, rotations) ---
            float vx = x * V[0] + y * V[4] + z * V[8]  + V[12];
            float vy = x * V[1] + y * V[5] + z * V[9]  + V[13];
            float vz = x * V[2] + y * V[6] + z * V[10] + V[14];

            float s0_raw = scGm.GetValue(p * 3 + 0);
            float s1_raw = scGm.GetValue(p * 3 + 1);
            float s2_raw = scGm.GetValue(p * 3 + 2);
            float s0 = s0_raw * scale_modifier;
            float s1 = s1_raw * scale_modifier;
            float s2 = s2_raw * scale_modifier;

            float q0 = rotGm.GetValue(p * 4 + 0);
            float q1 = rotGm.GetValue(p * 4 + 1);
            float q2 = rotGm.GetValue(p * 4 + 2);
            float q3 = rotGm.GetValue(p * 4 + 3);
            float q_norm = fast_sqrt(q0 * q0 + q1 * q1 + q2 * q2 + q3 * q3 + 1e-12f);
            float inv_qn = 1.0f / q_norm;
            float qr = q0 * inv_qn, qx = q1 * inv_qn, qy = q2 * inv_qn, qz = q3 * inv_qn;

            float r00 = 1.0f - 2.0f * (qy * qy + qz * qz);
            float r01 = 2.0f * (qx * qy - qr * qz);
            float r02 = 2.0f * (qx * qz + qr * qy);
            float r10 = 2.0f * (qx * qy + qr * qz);
            float r11 = 1.0f - 2.0f * (qx * qx + qz * qz);
            float r12 = 2.0f * (qy * qz - qr * qx);
            float r20 = 2.0f * (qx * qz - qr * qy);
            float r21 = 2.0f * (qy * qz + qr * qx);
            float r22 = 1.0f - 2.0f * (qx * qx + qy * qy);

            float l00 = r00 * s0, l01 = r01 * s1, l02 = r02 * s2;
            float l10 = r10 * s0, l11 = r11 * s1, l12 = r12 * s2;
            float l20 = r20 * s0, l21 = r21 * s1, l22 = r22 * s2;

            float m00 = l00 * l00 + l01 * l01 + l02 * l02;
            float m01 = l00 * l10 + l01 * l11 + l02 * l12;
            float m02 = l00 * l20 + l01 * l21 + l02 * l22;
            float m11 = l10 * l10 + l11 * l11 + l12 * l12;
            float m12 = l10 * l20 + l11 * l21 + l12 * l22;
            float m22 = l20 * l20 + l21 * l21 + l22 * l22;

            bool tz_clamped = (vz <= 0.2f);
            float tz = tz_clamped ? 0.2f : vz;
            float rx_raw = vx / tz;
            float rx = rx_raw;
            bool rx_clamped = false;
            if (rx < -limx) { rx = -limx; rx_clamped = true; }
            else if (rx > limx) { rx = limx; rx_clamped = true; }
            float ry_raw = vy / tz;
            float ry = ry_raw;
            bool ry_clamped = false;
            if (ry < -limy) { ry = -limy; ry_clamped = true; }
            else if (ry > limy) { ry = limy; ry_clamped = true; }
            float tx = rx * tz;
            float ty = ry * tz;

            float inv_tz = 1.0f / tz;
            float inv_tz2 = inv_tz * inv_tz;
            float j00 = focal_x * inv_tz;
            float j02 = -(focal_x * tx) * inv_tz2;
            float j11 = focal_y * inv_tz;
            float j12 = -(focal_y * ty) * inv_tz2;

            float t00 = j00 * V[0] + j02 * V[2];
            float t01 = j00 * V[4] + j02 * V[6];
            float t02 = j00 * V[8] + j02 * V[10];
            float t10 = j11 * V[1] + j12 * V[2];
            float t11 = j11 * V[5] + j12 * V[6];
            float t12 = j11 * V[9] + j12 * V[10];

            float u0 = t00 * m00 + t01 * m01 + t02 * m02;
            float u1 = t00 * m01 + t01 * m11 + t02 * m12;
            float u2 = t00 * m02 + t01 * m12 + t02 * m22;
            float v0 = t10 * m00 + t11 * m01 + t12 * m02;
            float v1 = t10 * m01 + t11 * m11 + t12 * m12;
            float v2 = t10 * m02 + t11 * m12 + t12 * m22;

            float c00 = u0 * t00 + u1 * t01 + u2 * t02 + 0.3f;
            float c01 = u0 * t10 + u1 * t11 + u2 * t12;
            float c11 = v0 * t10 + v1 * t11 + v2 * t12 + 0.3f;
            float det = c00 * c11 - c01 * c01;

            if (det > 1e-12f) {
                float inv_det = 1.0f / det;
                float d_inv_det = d_conA * c11 - d_conB * c01 + d_conC * c00;
                float d_det = -d_inv_det * (inv_det * inv_det);
                float d_c00 = d_conC * inv_det + d_det * c11;
                float d_c11 = d_conA * inv_det + d_det * c00;
                float d_c01 = -d_conB * inv_det - 2.0f * d_det * c01;

                // cov2D = T M T^T
                // d_T = 2 * [d_c00, 0.5*d_c01; 0.5*d_c01, d_c11] @ T @ M
                //     = [2*d_c00*u + d_c01*v; d_c01*u + 2*d_c11*v]
                float d_t00 = 2.0f * d_c00 * u0 + d_c01 * v0;
                float d_t01 = 2.0f * d_c00 * u1 + d_c01 * v1;
                float d_t02 = 2.0f * d_c00 * u2 + d_c01 * v2;
                float d_t10 = d_c01 * u0 + 2.0f * d_c11 * v0;
                float d_t11 = d_c01 * u1 + 2.0f * d_c11 * v1;
                float d_t12 = d_c01 * u2 + 2.0f * d_c11 * v2;

                // d_J from d_T = d_J @ W_rot
                float d_j00 = d_t00 * V[0] + d_t01 * V[4] + d_t02 * V[8];
                float d_j02 = d_t00 * V[2] + d_t01 * V[6] + d_t02 * V[10];
                float d_j11 = d_t10 * V[1] + d_t11 * V[5] + d_t12 * V[9];
                float d_j12 = d_t10 * V[2] + d_t11 * V[6] + d_t12 * V[10];

                float d_tx = -d_j02 * focal_x * inv_tz2;
                float d_ty = -d_j12 * focal_y * inv_tz2;
                float d_tz = -d_j00 * focal_x * inv_tz2 - d_j11 * focal_y * inv_tz2
                             + 2.0f * d_j02 * focal_x * tx * inv_tz2 * inv_tz
                             + 2.0f * d_j12 * focal_y * ty * inv_tz2 * inv_tz;

                float d_vx = 0.0f, d_vy = 0.0f, d_vz = 0.0f;
                if (rx_clamped) { d_tz += d_tx * rx; } else { d_vx += d_tx; }
                if (ry_clamped) { d_tz += d_ty * ry; } else { d_vy += d_ty; }
                if (!tz_clamped) { d_vz += d_tz; }

                g_x += d_vx * V[0] + d_vy * V[1] + d_vz * V[2];
                g_y += d_vx * V[4] + d_vy * V[5] + d_vz * V[6];
                g_z += d_vx * V[8] + d_vy * V[9] + d_vz * V[10];

                // d_M (symmetric) = T^T @ [d_c00, 0.5*d_c01; 0.5*d_c01, d_c11] @ T
                // Wait: d(tr(A M)) where A = T^T G T, G = [d_c00, 0.5*d_c01; 0.5*d_c01, d_c11]
                // For symmetric M = L L^T: d_L = 2 * A @ L!
                float gt00 = d_c00 * t00 + 0.5f * d_c01 * t10;
                float gt01 = d_c00 * t01 + 0.5f * d_c01 * t11;
                float gt02 = d_c00 * t02 + 0.5f * d_c01 * t12;
                float gt10 = 0.5f * d_c01 * t00 + d_c11 * t10;
                float gt11 = 0.5f * d_c01 * t01 + d_c11 * t11;
                float gt12 = 0.5f * d_c01 * t02 + d_c11 * t12;

                float a00 = t00 * gt00 + t10 * gt10;
                float a01 = t00 * gt01 + t10 * gt11;
                float a02 = t00 * gt02 + t10 * gt12;
                float a11 = t01 * gt01 + t11 * gt11;
                float a12 = t01 * gt02 + t11 * gt12;
                float a22 = t02 * gt02 + t12 * gt12;

                // d_L = 2 * A @ L
                float dl00 = 2.0f * (a00 * l00 + a01 * l10 + a02 * l20);
                float dl01 = 2.0f * (a00 * l01 + a01 * l11 + a02 * l21);
                float dl02 = 2.0f * (a00 * l02 + a01 * l12 + a02 * l22);
                float dl10 = 2.0f * (a01 * l00 + a11 * l10 + a12 * l20);
                float dl11 = 2.0f * (a01 * l01 + a11 * l11 + a12 * l21);
                float dl12 = 2.0f * (a01 * l02 + a11 * l12 + a12 * l22);
                float dl20 = 2.0f * (a02 * l00 + a12 * l10 + a22 * l20);
                float dl21 = 2.0f * (a02 * l01 + a12 * l11 + a22 * l21);
                float dl22 = 2.0f * (a02 * l02 + a12 * l12 + a22 * l22);

                // d_scales
                gscUb.SetValue(j * 3 + 0, (dl00 * r00 + dl10 * r10 + dl20 * r20) * scale_modifier);
                gscUb.SetValue(j * 3 + 1, (dl01 * r01 + dl11 * r11 + dl21 * r21) * scale_modifier);
                gscUb.SetValue(j * 3 + 2, (dl02 * r02 + dl12 * r12 + dl22 * r22) * scale_modifier);

                // d_R
                float dr00 = dl00 * s0, dr01 = dl01 * s1, dr02 = dl02 * s2;
                float dr10 = dl10 * s0, dr11 = dl11 * s1, dr12 = dl12 * s2;
                float dr20 = dl20 * s0, dr21 = dl21 * s1, dr22 = dl22 * s2;

                // d_qnorm (qr, qx, qy, qz)
                float d_qr = 2.0f * (qz * (dr10 - dr01) + qy * (dr02 - dr20) + qx * (dr21 - dr12));
                float d_qx = 2.0f * (-2.0f * qx * (dr11 + dr22) + qy * (dr01 + dr10) + qz * (dr02 + dr20) + qr * (dr21 - dr12));
                float d_qy = 2.0f * (-2.0f * qy * (dr00 + dr22) + qx * (dr01 + dr10) + qz * (dr12 + dr21) + qr * (dr02 - dr20));
                float d_qz = 2.0f * (-2.0f * qz * (dr00 + dr11) + qx * (dr02 + dr20) + qy * (dr12 + dr21) + qr * (dr10 - dr01));

                // Through q_norm = sqrt(|q|^2 + 1e-12)
                float dot_q = d_qr * qr + d_qx * qx + d_qy * qy + d_qz * qz;
                grotUb.SetValue(j * 4 + 0, (d_qr - dot_q * qr) * inv_qn);
                grotUb.SetValue(j * 4 + 1, (d_qx - dot_q * qx) * inv_qn);
                grotUb.SetValue(j * 4 + 2, (d_qy - dot_q * qy) * inv_qn);
                grotUb.SetValue(j * 4 + 3, (d_qz - dot_q * qz) * inv_qn);
            }

            // --- Path 3: SH -> colors (and dirs -> means3D) ---
            float dx = x - cam[0], dy = y - cam[1], dz = z - cam[2];
            float d_len = fast_sqrt(dx * dx + dy * dy + dz * dz);
            float inv_dn = 1.0f / (d_len + 1e-8f);
            float nx = dx * inv_dn, ny = dy * inv_dn, nz = dz * inv_dn;

            float xx = nx * nx, yy = ny * ny, zz = nz * nz;
            float xy = nx * ny, yz = ny * nz, xz = nx * nz;

            float b[16];
            b[0] = SH_C0;
            if (sh_degree > 0) {
                b[1] = -SH_C1 * ny;
                b[2] =  SH_C1 * nz;
                b[3] = -SH_C1 * nx;
                if (sh_degree > 1) {
                    b[4] = SH_C2_0 * xy;
                    b[5] = SH_C2_1 * yz;
                    b[6] = SH_C2_2 * (2.0f * zz - xx - yy);
                    b[7] = SH_C2_3 * xz;
                    b[8] = SH_C2_4 * (xx - yy);
                    if (sh_degree > 2) {
                        b[9]  = SH_C3_0 * ny * (3.0f * xx - yy);
                        b[10] = SH_C3_1 * xy * nz;
                        b[11] = SH_C3_2 * ny * (4.0f * zz - xx - yy);
                        b[12] = SH_C3_3 * nz * (2.0f * zz - 3.0f * xx - 3.0f * yy);
                        b[13] = SH_C3_4 * nx * (4.0f * zz - xx - yy);
                        b[14] = SH_C3_5 * nz * (xx - yy);
                        b[15] = SH_C3_6 * nx * (xx - 3.0f * yy);
                    }
                }
            }
            int num_sh = (sh_degree == 0) ? 1 : ((sh_degree == 1) ? 4 : ((sh_degree == 2) ? 9 : 16));
            uint32_t sh_base = p * K * 3;
            uint32_t gsh_base = j * K * 3;
            float d_col[3] = {d_cr, d_cg, d_cb};

            float d_nx = 0.0f, d_ny = 0.0f, d_nz = 0.0f;
            for (int c = 0; c < 3; ++c) {
                float raw = 0.5f;
                for (int k = 0; k < num_sh; ++k) {
                    raw += b[k] * shGm.GetValue(sh_base + k * 3 + c);
                }
                if (raw <= 0.0f) continue;
                float dc = d_col[c];
                for (int k = 0; k < num_sh; ++k) {
                    gshUb.SetValue(gsh_base + k * 3 + c, dc * b[k]);
                }
                if (sh_degree > 0) {
                    float s1c = shGm.GetValue(sh_base + 1 * 3 + c);
                    float s2c = shGm.GetValue(sh_base + 2 * 3 + c);
                    float s3c = shGm.GetValue(sh_base + 3 * 3 + c);
                    d_nx += dc * (-SH_C1 * s3c);
                    d_ny += dc * (-SH_C1 * s1c);
                    d_nz += dc * ( SH_C1 * s2c);
                    if (sh_degree > 1) {
                        float s4c = shGm.GetValue(sh_base + 4 * 3 + c);
                        float s5c = shGm.GetValue(sh_base + 5 * 3 + c);
                        float s6c = shGm.GetValue(sh_base + 6 * 3 + c);
                        float s7c = shGm.GetValue(sh_base + 7 * 3 + c);
                        float s8c = shGm.GetValue(sh_base + 8 * 3 + c);
                        d_nx += dc * (SH_C2_0 * ny * s4c - 2.0f * SH_C2_2 * nx * s6c + SH_C2_3 * nz * s7c + 2.0f * SH_C2_4 * nx * s8c);
                        d_ny += dc * (SH_C2_0 * nx * s4c + SH_C2_1 * nz * s5c - 2.0f * SH_C2_2 * ny * s6c - 2.0f * SH_C2_4 * ny * s8c);
                        d_nz += dc * (SH_C2_1 * ny * s5c + 4.0f * SH_C2_2 * nz * s6c + SH_C2_3 * nx * s7c);
                        if (sh_degree > 2) {
                            float s9c  = shGm.GetValue(sh_base + 9 * 3 + c);
                            float s10c = shGm.GetValue(sh_base + 10 * 3 + c);
                            float s11c = shGm.GetValue(sh_base + 11 * 3 + c);
                            float s12c = shGm.GetValue(sh_base + 12 * 3 + c);
                            float s13c = shGm.GetValue(sh_base + 13 * 3 + c);
                            float s14c = shGm.GetValue(sh_base + 14 * 3 + c);
                            float s15c = shGm.GetValue(sh_base + 15 * 3 + c);
                            d_nx += dc * (
                                SH_C3_0 * 6.0f * xy * s9c
                                + SH_C3_1 * yz * s10c
                                + SH_C3_2 * (-2.0f * xy) * s11c
                                + SH_C3_3 * (-6.0f * xz) * s12c
                                + SH_C3_4 * (4.0f * zz - 3.0f * xx - yy) * s13c
                                + SH_C3_5 * (2.0f * xz) * s14c
                                + SH_C3_6 * (3.0f * xx - 3.0f * yy) * s15c);
                            d_ny += dc * (
                                SH_C3_0 * (3.0f * xx - 3.0f * yy) * s9c
                                + SH_C3_1 * xz * s10c
                                + SH_C3_2 * (4.0f * zz - xx - 3.0f * yy) * s11c
                                + SH_C3_3 * (-6.0f * yz) * s12c
                                + SH_C3_4 * (-2.0f * xy) * s13c
                                + SH_C3_5 * (-2.0f * yz) * s14c
                                + SH_C3_6 * (-6.0f * xy) * s15c);
                            d_nz += dc * (
                                SH_C3_1 * xy * s10c
                                + SH_C3_2 * (8.0f * yz) * s11c
                                + SH_C3_3 * (6.0f * zz - 3.0f * xx - 3.0f * yy) * s12c
                                + SH_C3_4 * (8.0f * xz) * s13c
                                + SH_C3_5 * (xx - yy) * s14c);
                        }
                    }
                }
            }
            if (sh_degree > 0 && d_len > 1e-12f) {
                float dot_n = d_nx * nx + d_ny * ny + d_nz * nz;
                float scale_d = (dot_n * inv_dn) / d_len;
                g_x += d_nx * inv_dn - dx * scale_d;
                g_y += d_ny * inv_dn - dy * scale_d;
                g_z += d_nz * inv_dn - dz * scale_d;
            }

            gm3dUb.SetValue(j * 3 + 0, g_x);
            gm3dUb.SetValue(j * 3 + 1, g_y);
            gm3dUb.SetValue(j * 3 + 2, g_z);
        }

        AscendC::PipeBarrier<PIPE_ALL>();
        AscendC::DataCopyExtParams cp_3{1, static_cast<uint32_t>(curB * 3 * 4), 0, 0, 0};
        AscendC::DataCopyExtParams cp_4{1, static_cast<uint32_t>(curB * 4 * 4), 0, 0, 0};
        AscendC::DataCopyExtParams cp_sh{1, static_cast<uint32_t>(curB * K * 3 * 4), 0, 0, 0};
        AscendC::DataCopyPad(om3dGm[b0 * 3], gm3dUb, cp_3);
        AscendC::DataCopyPad(om2dGm[b0 * 3], gm2dUb, cp_3);
        AscendC::DataCopyPad(oscGm[b0 * 3], gscUb, cp_3);
        AscendC::DataCopyPad(orotGm[b0 * 4], grotUb, cp_4);
        AscendC::DataCopyPad(oshGm[b0 * K * 3], gshUb, cp_sh);
        AscendC::PipeBarrier<PIPE_ALL>();
    }
}

void gs3d_preprocess_fwd_do(
    uint32_t blockDim, void* stream,
    uint8_t* means3D, uint8_t* means2D, uint8_t* sh, uint8_t* opacities,
    uint8_t* scales, uint8_t* rotations,
    uint8_t* viewmatrix, uint8_t* projmatrix, uint8_t* campos,
    uint8_t* out_g_params, uint8_t* out_depths, uint8_t* out_radii, uint8_t* out_rects,
    uint32_t P, uint32_t K, int32_t H, int32_t W, int32_t sh_degree,
    float tan_fovx, float tan_fovy, float scale_modifier)
{
    gs3d_preprocess_fwd_kernel<<<blockDim, nullptr, stream>>>(
        means3D, means2D, sh, opacities, scales, rotations,
        viewmatrix, projmatrix, campos,
        out_g_params, out_depths, out_radii, out_rects,
        P, K, H, W, sh_degree, tan_fovx, tan_fovy, scale_modifier);
}

void gs3d_preprocess_bwd_do(
    uint32_t blockDim, void* stream,
    uint8_t* means3D, uint8_t* sh, uint8_t* scales, uint8_t* rotations,
    uint8_t* radii, uint8_t* grad_g,
    uint8_t* viewmatrix, uint8_t* projmatrix, uint8_t* campos,
    uint8_t* out_grad_m3d, uint8_t* out_grad_m2d, uint8_t* out_grad_sc,
    uint8_t* out_grad_rot, uint8_t* out_grad_sh,
    uint32_t P, uint32_t K, int32_t H, int32_t W, int32_t sh_degree,
    float tan_fovx, float tan_fovy, float scale_modifier)
{
    gs3d_preprocess_bwd_kernel<<<blockDim, nullptr, stream>>>(
        means3D, sh, scales, rotations, radii, grad_g,
        viewmatrix, projmatrix, campos,
        out_grad_m3d, out_grad_m2d, out_grad_sc, out_grad_rot, out_grad_sh,
        P, K, H, W, sh_degree, tan_fovx, tan_fovy, scale_modifier);
}
