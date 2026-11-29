#include "kernel_operator.h"

constexpr uint32_t PBR     = 64;   // For bwd_raw
constexpr uint32_t PBR_FWD = 128;  // 128 Gaussians per SIMD batch (2 vector repeats)

template <typename T>
__aicore__ inline AscendC::LocalTensor<T> UbAllocR(
    AscendC::TBuf<AscendC::TPosition::VECCALC>& buf, uint32_t n, uint32_t& off)
{
    auto t = buf.GetWithOffset<T>(n, off);
    off += ((n * static_cast<uint32_t>(sizeof(T)) + 31u) / 32u) * 32u;
    return t;
}

__aicore__ inline float fast_sqrt_r(float x) {
    if (x <= 0.0f) return 0.0f;
    union { float f; uint32_t i; } u;
    u.f = x;
    u.i = (u.i >> 1) + 0x1fc00000u;
    float y = u.f;
    y = 0.5f * (y + x / y);
    y = 0.5f * (y + x / y);
    y = 0.5f * (y + x / y);
    return y;
}

constexpr float R_SH_C0   = 0.28209479177387814f;
constexpr float R_SH_C1   = 0.4886025119029199f;
constexpr float R_SH_C2_0 =  1.0925484305920792f;
constexpr float R_SH_C2_1 = -1.0925484305920792f;
constexpr float R_SH_C2_2 =  0.31539156525252005f;
constexpr float R_SH_C2_3 = -1.0925484305920792f;
constexpr float R_SH_C2_4 =  0.5462742152960396f;
constexpr float R_SH_C3_0 = -0.5900435899266435f;
constexpr float R_SH_C3_1 =  2.890611442640554f;
constexpr float R_SH_C3_2 = -0.4570457994644658f;
constexpr float R_SH_C3_3 =  0.3731763325901154f;
constexpr float R_SH_C3_4 = -0.4570457994644658f;
constexpr float R_SH_C3_5 =  1.445305721320277f;
constexpr float R_SH_C3_6 = -0.5900435899266435f;

// ============================================================================
// Round 20a: Fully Vectorized SoA Fused Raw Preprocess Forward (PBR_FWD=128)
//   - Contiguous MTE2 bursts + Hardware Gather AoS->SoA
//   - 100% 64-wide FP32 SIMD for projection, quaternion->R->cov3D->cov2D->conic,
//     eigenvalue radius, and full degree-3 SH evaluation!
// ============================================================================
extern "C" __global__ __aicore__ void gs3d_preprocess_fwd_raw_kernel(
    GM_ADDR means3D_gm,
    GM_ADDR f_dc_gm,
    GM_ADDR f_rest_gm,
    GM_ADDR raw_opac_gm,
    GM_ADDR raw_scales_gm,
    GM_ADDR raw_rots_gm,
    GM_ADDR viewmatrix_gm,
    GM_ADDR projmatrix_gm,
    GM_ADDR campos_gm,
    GM_ADDR out_g_params_gm,
    GM_ADDR out_depths_gm,
    GM_ADDR out_radii_gm,
    GM_ADDR out_rects_gm,
    uint32_t P,
    uint32_t K_rest,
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
    if (p_end > P) p_end = P;
    if (p_start >= p_end) return;

    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> ubBuf;
    pipe.InitBuffer(ubBuf, 96 * 1024);

    constexpr uint32_t N = PBR_FWD; // 128
    uint32_t off = 0;

    // Output AoS buffers (~11 KB)
    auto gpUb    = UbAllocR<float>(ubBuf, N * 16, off);
    auto depthUb = UbAllocR<float>(ubBuf, N, off);
    auto radiiUb = UbAllocR<int32_t>(ubBuf, N, off);
    auto rectsUb = UbAllocR<int32_t>(ubBuf, N * 4, off);

    // Input raw AoS buffers (~29.5 KB)
    auto opUb    = UbAllocR<float>(ubBuf, N, off);
    auto scUb    = UbAllocR<float>(ubBuf, N * 3, off);
    auto m3dUb   = UbAllocR<float>(ubBuf, N * 3, off);
    auto rotUb   = UbAllocR<float>(ubBuf, N * 4, off);
    auto fdcUb   = UbAllocR<float>(ubBuf, N * 3, off);
    auto frestUb = UbAllocR<float>(ubBuf, N * 15 * 3, off);

    // Gather byte-offset tables (1.5 KB)
    auto off3    = UbAllocR<uint32_t>(ubBuf, N, off);
    auto off4    = UbAllocR<uint32_t>(ubBuf, N, off);
    auto offRest = UbAllocR<uint32_t>(ubBuf, N, off);

    // SoA working vectors (512B each; 52 * 512B = 26 KB; total ~68 KB <= 96 KB!)
    auto onesV   = UbAllocR<float>(ubBuf, N, off);
    auto xV      = UbAllocR<float>(ubBuf, N, off);
    auto yV      = UbAllocR<float>(ubBuf, N, off);
    auto zV      = UbAllocR<float>(ubBuf, N, off);
    auto vxV     = UbAllocR<float>(ubBuf, N, off);
    auto vyV     = UbAllocR<float>(ubBuf, N, off);
    auto vzV     = UbAllocR<float>(ubBuf, N, off);
    auto mxV     = UbAllocR<float>(ubBuf, N, off);
    auto myV     = UbAllocR<float>(ubBuf, N, off);
    auto s0V     = UbAllocR<float>(ubBuf, N, off);
    auto s1V     = UbAllocR<float>(ubBuf, N, off);
    auto s2V     = UbAllocR<float>(ubBuf, N, off);
    auto qrV     = UbAllocR<float>(ubBuf, N, off);
    auto qxV     = UbAllocR<float>(ubBuf, N, off);
    auto qyV     = UbAllocR<float>(ubBuf, N, off);
    auto qzV     = UbAllocR<float>(ubBuf, N, off);

    auto l00V    = UbAllocR<float>(ubBuf, N, off);
    auto l01V    = UbAllocR<float>(ubBuf, N, off);
    auto l02V    = UbAllocR<float>(ubBuf, N, off);
    auto l10V    = UbAllocR<float>(ubBuf, N, off);
    auto l11V    = UbAllocR<float>(ubBuf, N, off);
    auto l12V    = UbAllocR<float>(ubBuf, N, off);
    auto l20V    = UbAllocR<float>(ubBuf, N, off);
    auto l21V    = UbAllocR<float>(ubBuf, N, off);
    auto l22V    = UbAllocR<float>(ubBuf, N, off);

    auto m00V    = UbAllocR<float>(ubBuf, N, off);
    auto m01V    = UbAllocR<float>(ubBuf, N, off);
    auto m02V    = UbAllocR<float>(ubBuf, N, off);
    auto m11V    = UbAllocR<float>(ubBuf, N, off);
    auto m12V    = UbAllocR<float>(ubBuf, N, off);
    auto m22V    = UbAllocR<float>(ubBuf, N, off);

    auto t00V    = UbAllocR<float>(ubBuf, N, off);
    auto t01V    = UbAllocR<float>(ubBuf, N, off);
    auto t02V    = UbAllocR<float>(ubBuf, N, off);
    auto t10V    = UbAllocR<float>(ubBuf, N, off);
    auto t11V    = UbAllocR<float>(ubBuf, N, off);
    auto t12V    = UbAllocR<float>(ubBuf, N, off);

    auto c00V    = UbAllocR<float>(ubBuf, N, off);
    auto c01V    = UbAllocR<float>(ubBuf, N, off);
    auto c11V    = UbAllocR<float>(ubBuf, N, off);
    auto detV    = UbAllocR<float>(ubBuf, N, off);
    auto conAV   = UbAllocR<float>(ubBuf, N, off);
    auto conBV   = UbAllocR<float>(ubBuf, N, off);
    auto conCV   = UbAllocR<float>(ubBuf, N, off);
    auto radFV   = UbAllocR<float>(ubBuf, N, off);

    auto colRV   = UbAllocR<float>(ubBuf, N, off);
    auto colGV   = UbAllocR<float>(ubBuf, N, off);
    auto colBV   = UbAllocR<float>(ubBuf, N, off);

    auto tmp1    = UbAllocR<float>(ubBuf, N, off);
    auto tmp2    = UbAllocR<float>(ubBuf, N, off);
    auto tmp3    = UbAllocR<float>(ubBuf, N, off);
    auto tmp4    = UbAllocR<float>(ubBuf, N, off);

    for (uint32_t j = 0; j < N; ++j) {
        off3.SetValue(j, j * 3u * 4u);
        off4.SetValue(j, j * 4u * 4u);
        offRest.SetValue(j, j * K_rest * 3u * 4u);
    }
    AscendC::Duplicate(onesV, 1.0f, N);
    AscendC::PipeBarrier<PIPE_ALL>();

    AscendC::GlobalTensor<float> m3dGm, fdcGm, frestGm, opGm, scGm, rotGm, viewGm, projGm, camGm;
    m3dGm.SetGlobalBuffer((__gm__ float*)means3D_gm);
    fdcGm.SetGlobalBuffer((__gm__ float*)f_dc_gm);
    frestGm.SetGlobalBuffer((__gm__ float*)f_rest_gm);
    opGm.SetGlobalBuffer((__gm__ float*)raw_opac_gm);
    scGm.SetGlobalBuffer((__gm__ float*)raw_scales_gm);
    rotGm.SetGlobalBuffer((__gm__ float*)raw_rots_gm);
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

    AscendC::DataCopyPadExtParams<float> padCp{false, 0, 0, 0.0f};
    auto gpUbI32 = gpUb.ReinterpretCast<int32_t>();

    for (uint32_t b0 = p_start; b0 < p_end; b0 += N) {
        uint32_t curB = (b0 + N <= p_end) ? N : (p_end - b0);
        uint32_t curB_al = ((curB + 7u) / 8u) * 8u;
        uint32_t curB3_al = ((curB * 3u + 7u) / 8u) * 8u;

        // 1. Contiguous MTE2 burst loads for all inputs
        AscendC::DataCopyExtParams cp1{1, curB * 4u, 0, 0, 0};
        AscendC::DataCopyExtParams cp3{1, curB * 3u * 4u, 0, 0, 0};
        AscendC::DataCopyExtParams cp4{1, curB * 4u * 4u, 0, 0, 0};
        AscendC::DataCopyPad(opUb,  opGm[b0], cp1, padCp);
        AscendC::DataCopyPad(scUb,  scGm[b0 * 3u], cp3, padCp);
        AscendC::DataCopyPad(m3dUb, m3dGm[b0 * 3u], cp3, padCp);
        AscendC::DataCopyPad(rotUb, rotGm[b0 * 4u], cp4, padCp);
        AscendC::DataCopyPad(fdcUb, fdcGm[b0 * 3u], cp3, padCp);
        if (K_rest > 0u && sh_degree > 0) {
            AscendC::DataCopyExtParams cpr{1, curB * K_rest * 3u * 4u, 0, 0, 0};
            AscendC::DataCopyPad(frestUb, frestGm[b0 * K_rest * 3u], cpr, padCp);
        }
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(0);

        // 2. Vectorized raw activations: sigmoid(opac), exp(scaling) * scale_modifier
        AscendC::Muls(opUb, opUb, -1.0f, curB_al);
        AscendC::Exp(opUb, opUb, curB_al);
        AscendC::Adds(opUb, opUb, 1.0f, curB_al);
        AscendC::Div(opUb, onesV, opUb, curB_al);

        AscendC::Exp(scUb, scUb, curB3_al);
        AscendC::Muls(scUb, scUb, scale_modifier, curB3_al);

        // 3. Hardware Gather AoS -> SoA
        AscendC::Gather(xV,  m3dUb, off3, 0u, curB_al);
        AscendC::Gather(yV,  m3dUb, off3, 4u, curB_al);
        AscendC::Gather(zV,  m3dUb, off3, 8u, curB_al);
        AscendC::Gather(s0V, scUb,  off3, 0u, curB_al);
        AscendC::Gather(s1V, scUb,  off3, 4u, curB_al);
        AscendC::Gather(s2V, scUb,  off3, 8u, curB_al);
        AscendC::Gather(qrV, rotUb, off4, 0u, curB_al);
        AscendC::Gather(qxV, rotUb, off4, 4u, curB_al);
        AscendC::Gather(qyV, rotUb, off4, 8u, curB_al);
        AscendC::Gather(qzV, rotUb, off4, 12u, curB_al);

        // 4. View transform: vx, vy, vz
        AscendC::Muls(vxV, xV, V[0], curB_al);
        AscendC::Axpy(vxV, yV, V[4], curB_al);
        AscendC::Axpy(vxV, zV, V[8], curB_al);
        AscendC::Adds(vxV, vxV, V[12], curB_al);

        AscendC::Muls(vyV, xV, V[1], curB_al);
        AscendC::Axpy(vyV, yV, V[5], curB_al);
        AscendC::Axpy(vyV, zV, V[9], curB_al);
        AscendC::Adds(vyV, vyV, V[13], curB_al);

        AscendC::Muls(vzV, xV, V[2], curB_al);
        AscendC::Axpy(vzV, yV, V[6], curB_al);
        AscendC::Axpy(vzV, zV, V[10], curB_al);
        AscendC::Adds(vzV, vzV, V[14], curB_al);

        // 5. Clip projection -> mx, my
        AscendC::Muls(tmp1, xV, PM[3], curB_al);
        AscendC::Axpy(tmp1, yV, PM[7], curB_al);
        AscendC::Axpy(tmp1, zV, PM[11], curB_al);
        AscendC::Adds(tmp1, tmp1, PM[15] + 1e-7f, curB_al);
        AscendC::Div(tmp2, onesV, tmp1, curB_al); // pw

        AscendC::Muls(mxV, xV, PM[0], curB_al);
        AscendC::Axpy(mxV, yV, PM[4], curB_al);
        AscendC::Axpy(mxV, zV, PM[8], curB_al);
        AscendC::Adds(mxV, mxV, PM[12], curB_al);
        AscendC::Mul(mxV, mxV, tmp2, curB_al);
        AscendC::Adds(mxV, mxV, 1.0f, curB_al);
        AscendC::Muls(mxV, mxV, 0.5f * Wf, curB_al);
        AscendC::Adds(mxV, mxV, -0.5f, curB_al);

        AscendC::Muls(myV, xV, PM[1], curB_al);
        AscendC::Axpy(myV, yV, PM[5], curB_al);
        AscendC::Axpy(myV, zV, PM[9], curB_al);
        AscendC::Adds(myV, myV, PM[13], curB_al);
        AscendC::Mul(myV, myV, tmp2, curB_al);
        AscendC::Adds(myV, myV, 1.0f, curB_al);
        AscendC::Muls(myV, myV, 0.5f * Hf, curB_al);
        AscendC::Adds(myV, myV, -0.5f, curB_al);

        // 6. Quaternion normalize -> R * S = L -> M = L * L^T
        AscendC::Mul(tmp1, qrV, qrV, curB_al);
        AscendC::Mul(tmp2, qxV, qxV, curB_al); AscendC::Add(tmp1, tmp1, tmp2, curB_al);
        AscendC::Mul(tmp2, qyV, qyV, curB_al); AscendC::Add(tmp1, tmp1, tmp2, curB_al);
        AscendC::Mul(tmp2, qzV, qzV, curB_al); AscendC::Add(tmp1, tmp1, tmp2, curB_al);
        AscendC::Adds(tmp1, tmp1, 1e-12f, curB_al);
        AscendC::Sqrt(tmp1, tmp1, curB_al);
        AscendC::Div(tmp1, onesV, tmp1, curB_al);
        AscendC::Mul(qrV, qrV, tmp1, curB_al);
        AscendC::Mul(qxV, qxV, tmp1, curB_al);
        AscendC::Mul(qyV, qyV, tmp1, curB_al);
        AscendC::Mul(qzV, qzV, tmp1, curB_al);

        // Precompute qx2, qy2, qz2 in tmp1, tmp2, tmp3
        AscendC::Mul(tmp1, qxV, qxV, curB_al);
        AscendC::Mul(tmp2, qyV, qyV, curB_al);
        AscendC::Mul(tmp3, qzV, qzV, curB_al);

        // Diagonal R*S: l00, l11, l22
        AscendC::Add(tmp4, tmp2, tmp3, curB_al); AscendC::Muls(tmp4, tmp4, -2.0f, curB_al); AscendC::Adds(tmp4, tmp4, 1.0f, curB_al); AscendC::Mul(l00V, tmp4, s0V, curB_al);
        AscendC::Add(tmp4, tmp1, tmp3, curB_al); AscendC::Muls(tmp4, tmp4, -2.0f, curB_al); AscendC::Adds(tmp4, tmp4, 1.0f, curB_al); AscendC::Mul(l11V, tmp4, s1V, curB_al);
        AscendC::Add(tmp4, tmp1, tmp2, curB_al); AscendC::Muls(tmp4, tmp4, -2.0f, curB_al); AscendC::Adds(tmp4, tmp4, 1.0f, curB_al); AscendC::Mul(l22V, tmp4, s2V, curB_al);

        // Off-diagonal R*S
        AscendC::Mul(tmp1, qxV, qyV, curB_al); AscendC::Mul(tmp2, qrV, qzV, curB_al);
        AscendC::Sub(tmp3, tmp1, tmp2, curB_al); AscendC::Muls(tmp3, tmp3, 2.0f, curB_al); AscendC::Mul(l01V, tmp3, s1V, curB_al);
        AscendC::Add(tmp3, tmp1, tmp2, curB_al); AscendC::Muls(tmp3, tmp3, 2.0f, curB_al); AscendC::Mul(l10V, tmp3, s0V, curB_al);

        AscendC::Mul(tmp1, qxV, qzV, curB_al); AscendC::Mul(tmp2, qrV, qyV, curB_al);
        AscendC::Add(tmp3, tmp1, tmp2, curB_al); AscendC::Muls(tmp3, tmp3, 2.0f, curB_al); AscendC::Mul(l02V, tmp3, s2V, curB_al);
        AscendC::Sub(tmp3, tmp1, tmp2, curB_al); AscendC::Muls(tmp3, tmp3, 2.0f, curB_al); AscendC::Mul(l20V, tmp3, s0V, curB_al);

        AscendC::Mul(tmp1, qyV, qzV, curB_al); AscendC::Mul(tmp2, qrV, qxV, curB_al);
        AscendC::Sub(tmp3, tmp1, tmp2, curB_al); AscendC::Muls(tmp3, tmp3, 2.0f, curB_al); AscendC::Mul(l12V, tmp3, s2V, curB_al);
        AscendC::Add(tmp3, tmp1, tmp2, curB_al); AscendC::Muls(tmp3, tmp3, 2.0f, curB_al); AscendC::Mul(l21V, tmp3, s1V, curB_al);

        // Cov3D symmetric M = L * L^T
        AscendC::Mul(m00V, l00V, l00V, curB_al); AscendC::Mul(tmp1, l01V, l01V, curB_al); AscendC::Add(m00V, m00V, tmp1, curB_al); AscendC::Mul(tmp1, l02V, l02V, curB_al); AscendC::Add(m00V, m00V, tmp1, curB_al);
        AscendC::Mul(m01V, l00V, l10V, curB_al); AscendC::Mul(tmp1, l01V, l11V, curB_al); AscendC::Add(m01V, m01V, tmp1, curB_al); AscendC::Mul(tmp1, l02V, l12V, curB_al); AscendC::Add(m01V, m01V, tmp1, curB_al);
        AscendC::Mul(m02V, l00V, l20V, curB_al); AscendC::Mul(tmp1, l01V, l21V, curB_al); AscendC::Add(m02V, m02V, tmp1, curB_al); AscendC::Mul(tmp1, l02V, l22V, curB_al); AscendC::Add(m02V, m02V, tmp1, curB_al);
        AscendC::Mul(m11V, l10V, l10V, curB_al); AscendC::Mul(tmp1, l11V, l11V, curB_al); AscendC::Add(m11V, m11V, tmp1, curB_al); AscendC::Mul(tmp1, l12V, l12V, curB_al); AscendC::Add(m11V, m11V, tmp1, curB_al);
        AscendC::Mul(m12V, l10V, l20V, curB_al); AscendC::Mul(tmp1, l11V, l21V, curB_al); AscendC::Add(m12V, m12V, tmp1, curB_al); AscendC::Mul(tmp1, l12V, l22V, curB_al); AscendC::Add(m12V, m12V, tmp1, curB_al);
        AscendC::Mul(m22V, l20V, l20V, curB_al); AscendC::Mul(tmp1, l21V, l21V, curB_al); AscendC::Add(m22V, m22V, tmp1, curB_al); AscendC::Mul(tmp1, l22V, l22V, curB_al); AscendC::Add(m22V, m22V, tmp1, curB_al);

        // 7. Jacobian J * W = T (clamp tz >= 0.2f for safe division on culled Gaussians)
        AscendC::Maxs(tmp1, vzV, 0.2f, curB_al);      // tz_safe
        AscendC::Div(tmp2, onesV, tmp1, curB_al);     // inv_tz
        AscendC::Mul(tmp3, vxV, tmp2, curB_al);       // rx = vx / tz
        AscendC::Maxs(tmp3, tmp3, -limx, curB_al);
        AscendC::Mins(tmp3, tmp3,  limx, curB_al);
        AscendC::Mul(tmp3, tmp3, tmp1, curB_al);      // tx = rx * tz

        AscendC::Mul(tmp4, vyV, tmp2, curB_al);       // ry = vy / tz
        AscendC::Maxs(tmp4, tmp4, -limy, curB_al);
        AscendC::Mins(tmp4, tmp4,  limy, curB_al);
        AscendC::Mul(tmp4, tmp4, tmp1, curB_al);      // ty = ry * tz

        // Reuse l00V=j00, l01V=j02, l10V=j11, l11V=j12
        AscendC::Mul(l20V, tmp2, tmp2, curB_al);      // inv_tz2
        AscendC::Muls(l00V, tmp2, focal_x, curB_al);
        AscendC::Mul(l01V, tmp3, l20V, curB_al); AscendC::Muls(l01V, l01V, -focal_x, curB_al);
        AscendC::Muls(l10V, tmp2, focal_y, curB_al);
        AscendC::Mul(l11V, tmp4, l20V, curB_al); AscendC::Muls(l11V, l11V, -focal_y, curB_al);

        AscendC::Muls(t00V, l00V, V[0], curB_al); AscendC::Axpy(t00V, l01V, V[2],  curB_al);
        AscendC::Muls(t01V, l00V, V[4], curB_al); AscendC::Axpy(t01V, l01V, V[6],  curB_al);
        AscendC::Muls(t02V, l00V, V[8], curB_al); AscendC::Axpy(t02V, l01V, V[10], curB_al);
        AscendC::Muls(t10V, l10V, V[1], curB_al); AscendC::Axpy(t10V, l11V, V[2],  curB_al);
        AscendC::Muls(t11V, l10V, V[5], curB_al); AscendC::Axpy(t11V, l11V, V[6],  curB_al);
        AscendC::Muls(t12V, l10V, V[9], curB_al); AscendC::Axpy(t12V, l11V, V[10], curB_al);

        // u = T0 * M, v = T1 * M (reuse l00..l02 = u0..u2, l10..l12 = v0..v2)
        AscendC::Mul(l00V, t00V, m00V, curB_al); AscendC::Mul(tmp1, t01V, m01V, curB_al); AscendC::Add(l00V, l00V, tmp1, curB_al); AscendC::Mul(tmp1, t02V, m02V, curB_al); AscendC::Add(l00V, l00V, tmp1, curB_al);
        AscendC::Mul(l01V, t00V, m01V, curB_al); AscendC::Mul(tmp1, t01V, m11V, curB_al); AscendC::Add(l01V, l01V, tmp1, curB_al); AscendC::Mul(tmp1, t02V, m12V, curB_al); AscendC::Add(l01V, l01V, tmp1, curB_al);
        AscendC::Mul(l02V, t00V, m02V, curB_al); AscendC::Mul(tmp1, t01V, m12V, curB_al); AscendC::Add(l02V, l02V, tmp1, curB_al); AscendC::Mul(tmp1, t02V, m22V, curB_al); AscendC::Add(l02V, l02V, tmp1, curB_al);

        AscendC::Mul(l10V, t10V, m00V, curB_al); AscendC::Mul(tmp1, t11V, m01V, curB_al); AscendC::Add(l10V, l10V, tmp1, curB_al); AscendC::Mul(tmp1, t12V, m02V, curB_al); AscendC::Add(l10V, l10V, tmp1, curB_al);
        AscendC::Mul(l11V, t10V, m01V, curB_al); AscendC::Mul(tmp1, t11V, m11V, curB_al); AscendC::Add(l11V, l11V, tmp1, curB_al); AscendC::Mul(tmp1, t12V, m12V, curB_al); AscendC::Add(l11V, l11V, tmp1, curB_al);
        AscendC::Mul(l12V, t10V, m02V, curB_al); AscendC::Mul(tmp1, t11V, m12V, curB_al); AscendC::Add(l12V, l12V, tmp1, curB_al); AscendC::Mul(tmp1, t12V, m22V, curB_al); AscendC::Add(l12V, l12V, tmp1, curB_al);

        // Cov2D: c00, c01, c11
        AscendC::Mul(c00V, l00V, t00V, curB_al); AscendC::Mul(tmp1, l01V, t01V, curB_al); AscendC::Add(c00V, c00V, tmp1, curB_al); AscendC::Mul(tmp1, l02V, t02V, curB_al); AscendC::Add(c00V, c00V, tmp1, curB_al); AscendC::Adds(c00V, c00V, 0.3f, curB_al);
        AscendC::Mul(c01V, l00V, t10V, curB_al); AscendC::Mul(tmp1, l01V, t11V, curB_al); AscendC::Add(c01V, c01V, tmp1, curB_al); AscendC::Mul(tmp1, l02V, t12V, curB_al); AscendC::Add(c01V, c01V, tmp1, curB_al);
        AscendC::Mul(c11V, l10V, t10V, curB_al); AscendC::Mul(tmp1, l11V, t11V, curB_al); AscendC::Add(c11V, c11V, tmp1, curB_al); AscendC::Mul(tmp1, l12V, t12V, curB_al); AscendC::Add(c11V, c11V, tmp1, curB_al); AscendC::Adds(c11V, c11V, 0.3f, curB_al);

        // det, conic, radius
        AscendC::Mul(detV, c00V, c11V, curB_al);
        AscendC::Mul(tmp1, c01V, c01V, curB_al);
        AscendC::Sub(detV, detV, tmp1, curB_al);

        AscendC::Maxs(tmp1, detV, 1e-12f, curB_al);
        AscendC::Div(tmp2, onesV, tmp1, curB_al); // safe inv_det
        AscendC::Mul(conAV, c11V, tmp2, curB_al);
        AscendC::Mul(conBV, c01V, tmp2, curB_al); AscendC::Muls(conBV, conBV, -1.0f, curB_al);
        AscendC::Mul(conCV, c00V, tmp2, curB_al);

        // mid = 0.5*(c00+c11), disc = max(mid^2 - det, 0.1), max_lam = max(mid + sqrt(disc), 0), r_f = 3*sqrt(max_lam)
        AscendC::Add(tmp1, c00V, c11V, curB_al); AscendC::Muls(tmp1, tmp1, 0.5f, curB_al); // mid
        AscendC::Mul(tmp2, tmp1, tmp1, curB_al); AscendC::Sub(tmp2, tmp2, detV, curB_al);
        AscendC::Maxs(tmp2, tmp2, 0.1f, curB_al);
        AscendC::Sqrt(tmp2, tmp2, curB_al);
        AscendC::Add(tmp3, tmp1, tmp2, curB_al); // lam1 (always >= lam2 since sdisc >= 0)
        AscendC::Maxs(tmp3, tmp3, 0.0f, curB_al);
        AscendC::Sqrt(radFV, tmp3, curB_al);
        AscendC::Muls(radFV, radFV, 3.0f, curB_al);

        // Round 24a: Exact Tight-Conic AABB half-widths (100% mathematically conservative!)
        //   alpha = op * exp(-Q) >= 1/255  <=>  Q <= ln(255 * op) = T
        //   max |dx| = sqrt(2 * T * c00), max |dy| = sqrt(2 * T * c11)
        //   Store dx_tight in c00V, dy_tight in c11V (c00V/c11V are dead after conic+radF!)
        AscendC::Muls(tmp1, opUb, 255.0f, curB_al);
        AscendC::Maxs(tmp1, tmp1, 1.0f, curB_al);
        AscendC::Ln(tmp1, tmp1, curB_al);
        AscendC::Muls(tmp1, tmp1, 2.004f, curB_al); // 2 * T with +0.2% FP32 safety margin
        AscendC::Mul(c00V, c00V, tmp1, curB_al); AscendC::Maxs(c00V, c00V, 0.0f, curB_al); AscendC::Sqrt(c00V, c00V, curB_al);
        AscendC::Mul(c11V, c11V, tmp1, curB_al); AscendC::Maxs(c11V, c11V, 0.0f, curB_al); AscendC::Sqrt(c11V, c11V, curB_al);

        // 8. Fully Vectorized SH Evaluation (degree 0..3) directly into colRV, colGV, colBV!
        AscendC::Gather(colRV, fdcUb, off3, 0u, curB_al); AscendC::Muls(colRV, colRV, R_SH_C0, curB_al);
        AscendC::Gather(colGV, fdcUb, off3, 4u, curB_al); AscendC::Muls(colGV, colGV, R_SH_C0, curB_al);
        AscendC::Gather(colBV, fdcUb, off3, 8u, curB_al); AscendC::Muls(colBV, colBV, R_SH_C0, curB_al);

        if (sh_degree > 0 && K_rest > 0u) {
            // Reuse qrV=nx, qxV=ny, qyV=nz
            AscendC::Adds(qrV, xV, -cam[0], curB_al);
            AscendC::Adds(qxV, yV, -cam[1], curB_al);
            AscendC::Adds(qyV, zV, -cam[2], curB_al);
            AscendC::Mul(tmp1, qrV, qrV, curB_al);
            AscendC::Mul(tmp2, qxV, qxV, curB_al); AscendC::Add(tmp1, tmp1, tmp2, curB_al);
            AscendC::Mul(tmp2, qyV, qyV, curB_al); AscendC::Add(tmp1, tmp1, tmp2, curB_al);
            AscendC::Sqrt(tmp1, tmp1, curB_al);
            AscendC::Adds(tmp1, tmp1, 1e-8f, curB_al);
            AscendC::Div(tmp1, onesV, tmp1, curB_al);
            AscendC::Mul(qrV, qrV, tmp1, curB_al); // nx
            AscendC::Mul(qxV, qxV, tmp1, curB_al); // ny
            AscendC::Mul(qyV, qyV, tmp1, curB_al); // nz

            // Helper macro for 1 SH rest term: colRGB += basis * frest[slot, c]
            #define SH_ACC(SLOT, BVEC) do { \
                uint32_t _bo = static_cast<uint32_t>((SLOT) * 3) * 4u; \
                AscendC::Gather(tmp1, frestUb, offRest, _bo + 0u, curB_al); AscendC::Mul(tmp1, tmp1, BVEC, curB_al); AscendC::Add(colRV, colRV, tmp1, curB_al); \
                AscendC::Gather(tmp1, frestUb, offRest, _bo + 4u, curB_al); AscendC::Mul(tmp1, tmp1, BVEC, curB_al); AscendC::Add(colGV, colGV, tmp1, curB_al); \
                AscendC::Gather(tmp1, frestUb, offRest, _bo + 8u, curB_al); AscendC::Mul(tmp1, tmp1, BVEC, curB_al); AscendC::Add(colBV, colBV, tmp1, curB_al); \
            } while (0)

            // Degree 1 (slots 0, 1, 2)
            AscendC::Muls(tmp2, qxV, -R_SH_C1, curB_al); SH_ACC(0, tmp2);
            AscendC::Muls(tmp2, qyV,  R_SH_C1, curB_al); SH_ACC(1, tmp2);
            AscendC::Muls(tmp2, qrV, -R_SH_C1, curB_al); SH_ACC(2, tmp2);

            if (sh_degree > 1) {
                // Reuse l00V=xx, l01V=yy, l02V=zz, l10V=xy, l11V=yz, l12V=xz
                AscendC::Mul(l00V, qrV, qrV, curB_al);
                AscendC::Mul(l01V, qxV, qxV, curB_al);
                AscendC::Mul(l02V, qyV, qyV, curB_al);
                AscendC::Mul(l10V, qrV, qxV, curB_al);
                AscendC::Mul(l11V, qxV, qyV, curB_al);
                AscendC::Mul(l12V, qrV, qyV, curB_al);

                AscendC::Muls(tmp2, l10V, R_SH_C2_0, curB_al); SH_ACC(3, tmp2);
                AscendC::Muls(tmp2, l11V, R_SH_C2_1, curB_al); SH_ACC(4, tmp2);
                // 2*zz - xx - yy
                AscendC::Muls(tmp2, l02V, 2.0f, curB_al); AscendC::Sub(tmp2, tmp2, l00V, curB_al); AscendC::Sub(tmp2, tmp2, l01V, curB_al);
                AscendC::Muls(tmp2, tmp2, R_SH_C2_2, curB_al); SH_ACC(5, tmp2);
                AscendC::Muls(tmp2, l12V, R_SH_C2_3, curB_al); SH_ACC(6, tmp2);
                AscendC::Sub(tmp2, l00V, l01V, curB_al); AscendC::Muls(tmp2, tmp2, R_SH_C2_4, curB_al); SH_ACC(7, tmp2);

                if (sh_degree > 2) {
                    // slot 8: C3_0 * ny * (3*xx - yy)
                    AscendC::Muls(tmp2, l00V, 3.0f, curB_al); AscendC::Sub(tmp2, tmp2, l01V, curB_al);
                    AscendC::Mul(tmp2, tmp2, qxV, curB_al); AscendC::Muls(tmp2, tmp2, R_SH_C3_0, curB_al); SH_ACC(8, tmp2);
                    // slot 9: C3_1 * xy * nz
                    AscendC::Mul(tmp2, l10V, qyV, curB_al); AscendC::Muls(tmp2, tmp2, R_SH_C3_1, curB_al); SH_ACC(9, tmp2);
                    // l20V = 4*zz - xx - yy
                    AscendC::Muls(l20V, l02V, 4.0f, curB_al); AscendC::Sub(l20V, l20V, l00V, curB_al); AscendC::Sub(l20V, l20V, l01V, curB_al);
                    // slot 10: C3_2 * ny * (4*zz - xx - yy)
                    AscendC::Mul(tmp2, qxV, l20V, curB_al); AscendC::Muls(tmp2, tmp2, R_SH_C3_2, curB_al); SH_ACC(10, tmp2);
                    // slot 11: C3_3 * nz * (2*zz - 3*xx - 3*yy)
                    AscendC::Add(tmp3, l00V, l01V, curB_al); AscendC::Muls(tmp3, tmp3, -3.0f, curB_al);
                    AscendC::Axpy(tmp3, l02V, 2.0f, curB_al);
                    AscendC::Mul(tmp2, qyV, tmp3, curB_al); AscendC::Muls(tmp2, tmp2, R_SH_C3_3, curB_al); SH_ACC(11, tmp2);
                    // slot 12: C3_4 * nx * (4*zz - xx - yy)
                    AscendC::Mul(tmp2, qrV, l20V, curB_al); AscendC::Muls(tmp2, tmp2, R_SH_C3_4, curB_al); SH_ACC(12, tmp2);
                    // slot 13: C3_5 * nz * (xx - yy)
                    AscendC::Sub(tmp3, l00V, l01V, curB_al);
                    AscendC::Mul(tmp2, qyV, tmp3, curB_al); AscendC::Muls(tmp2, tmp2, R_SH_C3_5, curB_al); SH_ACC(13, tmp2);
                    // slot 14: C3_6 * nx * (xx - 3*yy)
                    AscendC::Muls(tmp3, l01V, -3.0f, curB_al); AscendC::Add(tmp3, l00V, tmp3, curB_al);
                    AscendC::Mul(tmp2, qrV, tmp3, curB_al); AscendC::Muls(tmp2, tmp2, R_SH_C3_6, curB_al); SH_ACC(14, tmp2);
                }
            }
            #undef SH_ACC
        }

        AscendC::Adds(colRV, colRV, 0.5f, curB_al); AscendC::Maxs(colRV, colRV, 0.0f, curB_al);
        AscendC::Adds(colGV, colGV, 0.5f, curB_al); AscendC::Maxs(colGV, colGV, 0.0f, curB_al);
        AscendC::Adds(colBV, colBV, 0.5f, curB_al); AscendC::Maxs(colBV, colBV, 0.0f, curB_al);

        AscendC::Duplicate(gpUb, 0.0f, curB * 16u);
        AscendC::SetFlag<AscendC::HardEvent::V_S>(0);
        AscendC::WaitFlag<AscendC::HardEvent::V_S>(0);

        // 9. Lightweight scalar integer tile-rect clamping + AoS packing (100% UB!)
        for (uint32_t j = 0; j < curB; ++j) {
            uint32_t p = b0 + j;
            float vz = vzV.GetValue(j);
            float det = detV.GetValue(j);
            if (vz <= 0.2f || det <= 1e-12f) {
                radiiUb.SetValue(j, 0);
                depthUb.SetValue(j, 1e30f);
                rectsUb.SetValue(j * 4u + 0u, 0);
                rectsUb.SetValue(j * 4u + 1u, 0);
                rectsUb.SetValue(j * 4u + 2u, 0);
                rectsUb.SetValue(j * 4u + 3u, 0);
                continue;
            }
            float r_f = radFV.GetValue(j);
            int32_t my_rad = static_cast<int32_t>(r_f);
            if (static_cast<float>(my_rad) < r_f) my_rad += 1;

            float mx = mxV.GetValue(j);
            float my = myV.GetValue(j);
            float radf = static_cast<float>(my_rad);
            float dx_t = c00V.GetValue(j);
            float dy_t = c11V.GetValue(j);
            float rx_ext = (dx_t < radf) ? dx_t : radf;
            float ry_ext = (dy_t < radf) ? dy_t : radf;

            int32_t bx_min = static_cast<int32_t>((mx - rx_ext) * 0.0625f);
            if (mx - rx_ext < 0.0f) bx_min = 0;
            if (bx_min < 0) bx_min = 0; else if (bx_min > grid_x) bx_min = grid_x;

            int32_t bx_max = static_cast<int32_t>((mx + rx_ext + 16.0f) * 0.0625f);
            if (bx_max < 0) bx_max = 0; else if (bx_max > grid_x) bx_max = grid_x;

            int32_t by_min = static_cast<int32_t>((my - ry_ext) * 0.0625f);
            if (my - ry_ext < 0.0f) by_min = 0;
            if (by_min < 0) by_min = 0; else if (by_min > grid_y) by_min = grid_y;

            int32_t by_max = static_cast<int32_t>((my + ry_ext + 16.0f) * 0.0625f);
            if (by_max < 0) by_max = 0; else if (by_max > grid_y) by_max = grid_y;

            int32_t touched = (bx_max - bx_min) * (by_max - by_min);
            if (my_rad <= 0 || touched <= 0) {
                radiiUb.SetValue(j, 0);
                depthUb.SetValue(j, 1e30f);
                rectsUb.SetValue(j * 4u + 0u, 0);
                rectsUb.SetValue(j * 4u + 1u, 0);
                rectsUb.SetValue(j * 4u + 2u, 0);
                rectsUb.SetValue(j * 4u + 3u, 0);
                continue;
            }

            radiiUb.SetValue(j, my_rad);
            depthUb.SetValue(j, vz);
            rectsUb.SetValue(j * 4u + 0u, bx_min);
            rectsUb.SetValue(j * 4u + 1u, bx_max);
            rectsUb.SetValue(j * 4u + 2u, by_min);
            rectsUb.SetValue(j * 4u + 3u, by_max);

            uint32_t gb = j * 16u;
            gpUb.SetValue(gb + 0u, mx);
            gpUb.SetValue(gb + 1u, my);
            gpUb.SetValue(gb + 2u, conAV.GetValue(j));
            gpUb.SetValue(gb + 3u, conBV.GetValue(j));
            gpUb.SetValue(gb + 4u, conCV.GetValue(j));
            gpUb.SetValue(gb + 5u, opUb.GetValue(j));
            gpUb.SetValue(gb + 6u, colRV.GetValue(j));
            gpUb.SetValue(gb + 7u, colGV.GetValue(j));
            gpUb.SetValue(gb + 8u, colBV.GetValue(j));
            gpUbI32.SetValue(gb + 9u,  static_cast<int32_t>(p));
            gpUbI32.SetValue(gb + 10u, bx_min);
            gpUbI32.SetValue(gb + 11u, bx_max);
            gpUbI32.SetValue(gb + 12u, by_min);
            gpUbI32.SetValue(gb + 13u, by_max);
        }

        AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(0);
        AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(0);
        AscendC::DataCopyExtParams cp_gp{1, static_cast<uint32_t>(curB * 16u * 4u), 0, 0, 0};
        AscendC::DataCopyExtParams cp_1{1, static_cast<uint32_t>(curB * 4u), 0, 0, 0};
        AscendC::DataCopyExtParams cp_4{1, static_cast<uint32_t>(curB * 4u * 4u), 0, 0, 0};
        AscendC::DataCopyPad(gpGm[b0 * 16u], gpUb, cp_gp);
        AscendC::DataCopyPad(depGm[b0], depthUb, cp_1);
        AscendC::DataCopyPad(radGm[b0], radiiUb, cp_1);
        AscendC::DataCopyPad(rectGm[b0 * 4u], rectsUb, cp_4);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(0);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(0);
    }
}

// ============================================================================
// Round 20b: Fully Vectorized SoA Fused Raw Preprocess Backward (PBR=64)
//   - Contiguous MTE2 bursts + Hardware Gather AoS->SoA
//   - 100% 64-wide FP32 SIMD for Path 1 (proj), Path 2 (cov2D->cov3D->scales/rots),
//     and Path 3 (algebraically factored SH backward, 3x fewer derivative ops!)
//   - Total UB ~58 KB <= 96 KB
// ============================================================================
extern "C" __global__ __aicore__ void gs3d_preprocess_bwd_raw_kernel(
    GM_ADDR means3D_gm,
    GM_ADDR f_dc_gm,
    GM_ADDR f_rest_gm,
    GM_ADDR raw_opac_gm,
    GM_ADDR raw_scales_gm,
    GM_ADDR raw_rots_gm,
    GM_ADDR radii_gm,
    GM_ADDR grad_g_gm,
    GM_ADDR viewmatrix_gm,
    GM_ADDR projmatrix_gm,
    GM_ADDR campos_gm,
    GM_ADDR out_grad_m3d_gm,
    GM_ADDR out_grad_m2d_gm,
    GM_ADDR out_grad_fdc_gm,
    GM_ADDR out_grad_frest_gm,
    GM_ADDR out_grad_opac_gm,
    GM_ADDR out_grad_sc_gm,
    GM_ADDR out_grad_rot_gm,
    uint32_t P,
    uint32_t K_rest,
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
    if (p_end > P) p_end = P;
    if (p_start >= p_end) return;

    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> ubBuf;
    pipe.InitBuffer(ubBuf, 96 * 1024);

    constexpr uint32_t N = PBR; // 64 (1 full FP32 vector repeat = 256B)
    uint32_t off = 0;

    // Input AoS buffers (~19 KB)
    auto radUb   = UbAllocR<int32_t>(ubBuf, N, off);
    auto opUb    = UbAllocR<float>(ubBuf, N, off);
    auto scUb    = UbAllocR<float>(ubBuf, N * 3, off);
    auto m3dUb   = UbAllocR<float>(ubBuf, N * 3, off);
    auto rotUb   = UbAllocR<float>(ubBuf, N * 4, off);
    auto fdcUb   = UbAllocR<float>(ubBuf, N * 3, off);
    auto frestUb = UbAllocR<float>(ubBuf, N * 15 * 3, off);
    auto ggUb    = UbAllocR<float>(ubBuf, N * 16, off);

    // Output AoS buffers (~15.5 KB)
    auto gm3dUb  = UbAllocR<float>(ubBuf, N * 3, off);
    auto gm2dUb  = UbAllocR<float>(ubBuf, N * 3, off);
    auto gdcUb   = UbAllocR<float>(ubBuf, N * 3, off);
    auto grestUb = UbAllocR<float>(ubBuf, N * 15 * 3, off);
    auto gopUb   = UbAllocR<float>(ubBuf, N, off);
    auto gscUb   = UbAllocR<float>(ubBuf, N * 3, off);
    auto grotUb  = UbAllocR<float>(ubBuf, N * 4, off);

    // Gather byte-offset tables (1 KB)
    auto off3    = UbAllocR<uint32_t>(ubBuf, N, off);
    auto off4    = UbAllocR<uint32_t>(ubBuf, N, off);
    auto off16   = UbAllocR<uint32_t>(ubBuf, N, off);
    auto offRest = UbAllocR<uint32_t>(ubBuf, N, off);

    // SoA working vectors (256B each; 90 * 256B = 22.5 KB; total ~58 KB <= 96 KB)
    auto onesV   = UbAllocR<float>(ubBuf, N, off);
    auto xV      = UbAllocR<float>(ubBuf, N, off);
    auto yV      = UbAllocR<float>(ubBuf, N, off);
    auto zV      = UbAllocR<float>(ubBuf, N, off);
    auto gxV     = UbAllocR<float>(ubBuf, N, off);
    auto gyV     = UbAllocR<float>(ubBuf, N, off);
    auto gzV     = UbAllocR<float>(ubBuf, N, off);

    auto dmxV    = UbAllocR<float>(ubBuf, N, off);
    auto dmyV    = UbAllocR<float>(ubBuf, N, off);
    auto dconAV  = UbAllocR<float>(ubBuf, N, off);
    auto dconBV  = UbAllocR<float>(ubBuf, N, off);
    auto dconCV  = UbAllocR<float>(ubBuf, N, off);
    auto dopV    = UbAllocR<float>(ubBuf, N, off);
    auto dcrV    = UbAllocR<float>(ubBuf, N, off);
    auto dcgV    = UbAllocR<float>(ubBuf, N, off);
    auto dcbV    = UbAllocR<float>(ubBuf, N, off);

    auto s0V     = UbAllocR<float>(ubBuf, N, off);
    auto s1V     = UbAllocR<float>(ubBuf, N, off);
    auto s2V     = UbAllocR<float>(ubBuf, N, off);
    auto qrV     = UbAllocR<float>(ubBuf, N, off);
    auto qxV     = UbAllocR<float>(ubBuf, N, off);
    auto qyV     = UbAllocR<float>(ubBuf, N, off);
    auto qzV     = UbAllocR<float>(ubBuf, N, off);
    auto invqnV  = UbAllocR<float>(ubBuf, N, off);

    auto r00V    = UbAllocR<float>(ubBuf, N, off);
    auto r01V    = UbAllocR<float>(ubBuf, N, off);
    auto r02V    = UbAllocR<float>(ubBuf, N, off);
    auto r10V    = UbAllocR<float>(ubBuf, N, off);
    auto r11V    = UbAllocR<float>(ubBuf, N, off);
    auto r12V    = UbAllocR<float>(ubBuf, N, off);
    auto r20V    = UbAllocR<float>(ubBuf, N, off);
    auto r21V    = UbAllocR<float>(ubBuf, N, off);
    auto r22V    = UbAllocR<float>(ubBuf, N, off);

    auto l00V    = UbAllocR<float>(ubBuf, N, off);
    auto l01V    = UbAllocR<float>(ubBuf, N, off);
    auto l02V    = UbAllocR<float>(ubBuf, N, off);
    auto l10V    = UbAllocR<float>(ubBuf, N, off);
    auto l11V    = UbAllocR<float>(ubBuf, N, off);
    auto l12V    = UbAllocR<float>(ubBuf, N, off);
    auto l20V    = UbAllocR<float>(ubBuf, N, off);
    auto l21V    = UbAllocR<float>(ubBuf, N, off);
    auto l22V    = UbAllocR<float>(ubBuf, N, off);

    auto m00V    = UbAllocR<float>(ubBuf, N, off);
    auto m01V    = UbAllocR<float>(ubBuf, N, off);
    auto m02V    = UbAllocR<float>(ubBuf, N, off);
    auto m11V    = UbAllocR<float>(ubBuf, N, off);
    auto m12V    = UbAllocR<float>(ubBuf, N, off);
    auto m22V    = UbAllocR<float>(ubBuf, N, off);

    auto t00V    = UbAllocR<float>(ubBuf, N, off);
    auto t01V    = UbAllocR<float>(ubBuf, N, off);
    auto t02V    = UbAllocR<float>(ubBuf, N, off);
    auto t10V    = UbAllocR<float>(ubBuf, N, off);
    auto t11V    = UbAllocR<float>(ubBuf, N, off);
    auto t12V    = UbAllocR<float>(ubBuf, N, off);

    auto u0V     = UbAllocR<float>(ubBuf, N, off);
    auto u1V     = UbAllocR<float>(ubBuf, N, off);
    auto u2V     = UbAllocR<float>(ubBuf, N, off);
    auto v0V     = UbAllocR<float>(ubBuf, N, off);
    auto v1V     = UbAllocR<float>(ubBuf, N, off);
    auto v2V     = UbAllocR<float>(ubBuf, N, off);

    auto c00V    = UbAllocR<float>(ubBuf, N, off);
    auto c01V    = UbAllocR<float>(ubBuf, N, off);
    auto c11V    = UbAllocR<float>(ubBuf, N, off);
    auto detV    = UbAllocR<float>(ubBuf, N, off);
    auto vxV     = UbAllocR<float>(ubBuf, N, off);
    auto vyV     = UbAllocR<float>(ubBuf, N, off);
    auto vzV     = UbAllocR<float>(ubBuf, N, off);
    auto tzV     = UbAllocR<float>(ubBuf, N, off);
    auto invtzV  = UbAllocR<float>(ubBuf, N, off);
    auto rxV     = UbAllocR<float>(ubBuf, N, off);
    auto ryV     = UbAllocR<float>(ubBuf, N, off);

    auto mVisV   = UbAllocR<float>(ubBuf, N, off);
    auto mDetV   = UbAllocR<float>(ubBuf, N, off);
    auto mTzV    = UbAllocR<float>(ubBuf, N, off);
    auto mRxV    = UbAllocR<float>(ubBuf, N, off);
    auto mRyV    = UbAllocR<float>(ubBuf, N, off);

    auto gsc0V   = UbAllocR<float>(ubBuf, N, off);
    auto gsc1V   = UbAllocR<float>(ubBuf, N, off);
    auto gsc2V   = UbAllocR<float>(ubBuf, N, off);
    auto grot0V  = UbAllocR<float>(ubBuf, N, off);
    auto grot1V  = UbAllocR<float>(ubBuf, N, off);
    auto grot2V  = UbAllocR<float>(ubBuf, N, off);
    auto grot3V  = UbAllocR<float>(ubBuf, N, off);
    auto gm2d0V  = UbAllocR<float>(ubBuf, N, off);
    auto gm2d1V  = UbAllocR<float>(ubBuf, N, off);

    auto tmp1    = UbAllocR<float>(ubBuf, N, off);
    auto tmp2    = UbAllocR<float>(ubBuf, N, off);
    auto tmp3    = UbAllocR<float>(ubBuf, N, off);
    auto tmp4    = UbAllocR<float>(ubBuf, N, off);
    auto tmp5    = UbAllocR<float>(ubBuf, N, off);
    auto tmp6    = UbAllocR<float>(ubBuf, N, off);

    for (uint32_t j = 0; j < N; ++j) {
        off3.SetValue(j, j * 3u * 4u);
        off4.SetValue(j, j * 4u * 4u);
        off16.SetValue(j, j * 16u * 4u);
        offRest.SetValue(j, j * K_rest * 3u * 4u);
    }
    AscendC::Duplicate(onesV, 1.0f, N);
    AscendC::PipeBarrier<PIPE_ALL>();

    AscendC::GlobalTensor<float> m3dGm, fdcGm, frestGm, opGm, scGm, rotGm, ggGm, viewGm, projGm, camGm;
    AscendC::GlobalTensor<int32_t> radGm;
    m3dGm.SetGlobalBuffer((__gm__ float*)means3D_gm);
    fdcGm.SetGlobalBuffer((__gm__ float*)f_dc_gm);
    frestGm.SetGlobalBuffer((__gm__ float*)f_rest_gm);
    opGm.SetGlobalBuffer((__gm__ float*)raw_opac_gm);
    scGm.SetGlobalBuffer((__gm__ float*)raw_scales_gm);
    rotGm.SetGlobalBuffer((__gm__ float*)raw_rots_gm);
    radGm.SetGlobalBuffer((__gm__ int32_t*)radii_gm);
    ggGm.SetGlobalBuffer((__gm__ float*)grad_g_gm);
    viewGm.SetGlobalBuffer((__gm__ float*)viewmatrix_gm);
    projGm.SetGlobalBuffer((__gm__ float*)projmatrix_gm);
    camGm.SetGlobalBuffer((__gm__ float*)campos_gm);

    AscendC::GlobalTensor<float> om3dGm, om2dGm, ofdcGm, ofrestGm, oopGm, oscGm, orotGm;
    om3dGm.SetGlobalBuffer((__gm__ float*)out_grad_m3d_gm);
    om2dGm.SetGlobalBuffer((__gm__ float*)out_grad_m2d_gm);
    ofdcGm.SetGlobalBuffer((__gm__ float*)out_grad_fdc_gm);
    ofrestGm.SetGlobalBuffer((__gm__ float*)out_grad_frest_gm);
    oopGm.SetGlobalBuffer((__gm__ float*)out_grad_opac_gm);
    oscGm.SetGlobalBuffer((__gm__ float*)out_grad_sc_gm);
    orotGm.SetGlobalBuffer((__gm__ float*)out_grad_rot_gm);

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

    AscendC::DataCopyPadExtParams<float> padCp{false, 0, 0, 0.0f};
    AscendC::DataCopyPadExtParams<int32_t> padCpI{false, 0, 0, 0};

    for (uint32_t b0 = p_start; b0 < p_end; b0 += N) {
        uint32_t curB = (b0 + N <= p_end) ? N : (p_end - b0);
        uint32_t curB_al = ((curB + 7u) / 8u) * 8u;
        uint32_t curB3_al = ((curB * 3u + 7u) / 8u) * 8u;

        // 1. Contiguous MTE2 burst loads for all inputs
        AscendC::DataCopyExtParams cp1{1, curB * 4u, 0, 0, 0};
        AscendC::DataCopyExtParams cp3{1, curB * 3u * 4u, 0, 0, 0};
        AscendC::DataCopyExtParams cp4{1, curB * 4u * 4u, 0, 0, 0};
        AscendC::DataCopyExtParams cp16{1, curB * 16u * 4u, 0, 0, 0};
        AscendC::DataCopyPad(radUb, radGm[b0], cp1, padCpI);
        AscendC::DataCopyPad(opUb,  opGm[b0], cp1, padCp);
        AscendC::DataCopyPad(scUb,  scGm[b0 * 3u], cp3, padCp);
        AscendC::DataCopyPad(m3dUb, m3dGm[b0 * 3u], cp3, padCp);
        AscendC::DataCopyPad(rotUb, rotGm[b0 * 4u], cp4, padCp);
        AscendC::DataCopyPad(fdcUb, fdcGm[b0 * 3u], cp3, padCp);
        AscendC::DataCopyPad(ggUb,  ggGm[b0 * 16u], cp16, padCp);
        if (K_rest > 0u) {
            AscendC::DataCopyExtParams cpr{1, curB * K_rest * 3u * 4u, 0, 0, 0};
            AscendC::DataCopyPad(frestUb, frestGm[b0 * K_rest * 3u], cpr, padCp);
        }

        // Zero output AoS buffers while MTE2 is running
        AscendC::Duplicate(gm3dUb,  0.0f, curB3_al);
        AscendC::Duplicate(gm2dUb,  0.0f, curB3_al);
        AscendC::Duplicate(gdcUb,   0.0f, curB3_al);
        if (K_rest > 0u) {
            uint32_t curBR_al = ((curB * K_rest * 3u + 7u) / 8u) * 8u;
            AscendC::Duplicate(grestUb, 0.0f, curBR_al);
        }
        AscendC::Duplicate(gopUb,   0.0f, curB_al);
        AscendC::Duplicate(gscUb,   0.0f, curB3_al);
        AscendC::Duplicate(grotUb,  0.0f, ((curB * 4u + 7u) / 8u) * 8u);

        AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(0);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(0);

        // Build visibility mask mVisV (1.0f if rad > 0 else 0.0f) and check if any visible
        bool any_vis = false;
        for (uint32_t j = 0; j < curB; ++j) {
            if (radUb.GetValue(j) > 0) {
                mVisV.SetValue(j, 1.0f);
                any_vis = true;
            } else {
                mVisV.SetValue(j, 0.0f);
            }
        }
        for (uint32_t j = curB; j < curB_al; ++j) mVisV.SetValue(j, 0.0f);

        if (!any_vis) {
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(0);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(0);
            AscendC::DataCopyExtParams cp_3{1, curB * 3u * 4u, 0, 0, 0};
            AscendC::DataCopyExtParams cp_4{1, curB * 4u * 4u, 0, 0, 0};
            AscendC::DataCopyExtParams cp_1{1, curB * 4u, 0, 0, 0};
            AscendC::DataCopyPad(om3dGm[b0 * 3u], gm3dUb, cp_3);
            AscendC::DataCopyPad(om2dGm[b0 * 3u], gm2dUb, cp_3);
            AscendC::DataCopyPad(ofdcGm[b0 * 3u], gdcUb, cp_3);
            if (K_rest > 0u) {
                AscendC::DataCopyExtParams cp_rest{1, curB * K_rest * 3u * 4u, 0, 0, 0};
                AscendC::DataCopyPad(ofrestGm[b0 * K_rest * 3u], grestUb, cp_rest);
            }
            AscendC::DataCopyPad(oopGm[b0], gopUb, cp_1);
            AscendC::DataCopyPad(oscGm[b0 * 3u], gscUb, cp_3);
            AscendC::DataCopyPad(orotGm[b0 * 4u], grotUb, cp_4);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(0);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(0);
            continue;
        }
        AscendC::SetFlag<AscendC::HardEvent::S_V>(0);
        AscendC::WaitFlag<AscendC::HardEvent::S_V>(0);

        // 2. Vectorized raw activations: sigmoid(opac), exp(scaling)*scale_modifier
        AscendC::Muls(opUb, opUb, -1.0f, curB_al);
        AscendC::Exp(opUb, opUb, curB_al);
        AscendC::Adds(opUb, opUb, 1.0f, curB_al);
        AscendC::Div(opUb, onesV, opUb, curB_al);

        AscendC::Exp(scUb, scUb, curB3_al);
        AscendC::Muls(scUb, scUb, scale_modifier, curB3_al);

        // 3. Hardware Gather AoS -> SoA
        AscendC::Gather(xV,  m3dUb, off3, 0u, curB_al);
        AscendC::Gather(yV,  m3dUb, off3, 4u, curB_al);
        AscendC::Gather(zV,  m3dUb, off3, 8u, curB_al);
        AscendC::Gather(s0V, scUb,  off3, 0u, curB_al);
        AscendC::Gather(s1V, scUb,  off3, 4u, curB_al);
        AscendC::Gather(s2V, scUb,  off3, 8u, curB_al);
        AscendC::Gather(qrV, rotUb, off4, 0u, curB_al);
        AscendC::Gather(qxV, rotUb, off4, 4u, curB_al);
        AscendC::Gather(qyV, rotUb, off4, 8u, curB_al);
        AscendC::Gather(qzV, rotUb, off4, 12u, curB_al);

        AscendC::Gather(dmxV,   ggUb, off16, 0u,  curB_al); AscendC::Mul(dmxV,   dmxV,   mVisV, curB_al);
        AscendC::Gather(dmyV,   ggUb, off16, 4u,  curB_al); AscendC::Mul(dmyV,   dmyV,   mVisV, curB_al);
        AscendC::Gather(dconAV, ggUb, off16, 8u,  curB_al); AscendC::Mul(dconAV, dconAV, mVisV, curB_al);
        AscendC::Gather(dconBV, ggUb, off16, 12u, curB_al); AscendC::Mul(dconBV, dconBV, mVisV, curB_al);
        AscendC::Gather(dconCV, ggUb, off16, 16u, curB_al); AscendC::Mul(dconCV, dconCV, mVisV, curB_al);
        AscendC::Gather(dopV,   ggUb, off16, 20u, curB_al); AscendC::Mul(dopV,   dopV,   mVisV, curB_al);
        AscendC::Gather(dcrV,   ggUb, off16, 24u, curB_al); AscendC::Mul(dcrV,   dcrV,   mVisV, curB_al);
        AscendC::Gather(dcgV,   ggUb, off16, 28u, curB_al); AscendC::Mul(dcgV,   dcgV,   mVisV, curB_al);
        AscendC::Gather(dcbV,   ggUb, off16, 32u, curB_al); AscendC::Mul(dcbV,   dcbV,   mVisV, curB_al);

        // Sigmoid backward for raw opacity directly into gopUb!
        AscendC::Sub(tmp1, onesV, opUb, curB_al);
        AscendC::Mul(tmp1, opUb, tmp1, curB_al);
        AscendC::Mul(gopUb, dopV, tmp1, curB_al);

        // ====================================================================
        // Path 1: means2D_px -> p_proj_xy -> p_clip -> means3D & means2D
        // ====================================================================
        AscendC::Muls(gm2d0V, dmxV, 0.5f * Wf, curB_al); // d_px_ndc
        AscendC::Muls(gm2d1V, dmyV, 0.5f * Hf, curB_al); // d_py_ndc

        AscendC::Muls(tmp1, xV, PM[0], curB_al); AscendC::Axpy(tmp1, yV, PM[4], curB_al); AscendC::Axpy(tmp1, zV, PM[8],  curB_al); AscendC::Adds(tmp1, tmp1, PM[12], curB_al); // cx
        AscendC::Muls(tmp2, xV, PM[1], curB_al); AscendC::Axpy(tmp2, yV, PM[5], curB_al); AscendC::Axpy(tmp2, zV, PM[9],  curB_al); AscendC::Adds(tmp2, tmp2, PM[13], curB_al); // cy
        AscendC::Muls(tmp3, xV, PM[3], curB_al); AscendC::Axpy(tmp3, yV, PM[7], curB_al); AscendC::Axpy(tmp3, zV, PM[11], curB_al); AscendC::Adds(tmp3, tmp3, PM[15] + 1e-7f, curB_al); // cw + 1e-7
        AscendC::Div(tmp4, onesV, tmp3, curB_al); // pw

        AscendC::Mul(tmp5, gm2d0V, tmp4, curB_al); // d_cx
        AscendC::Mul(tmp6, gm2d1V, tmp4, curB_al); // d_cy
        AscendC::Mul(tmp1, gm2d0V, tmp1, curB_al);
        AscendC::Mul(tmp2, gm2d1V, tmp2, curB_al);
        AscendC::Add(tmp1, tmp1, tmp2, curB_al);
        AscendC::Mul(tmp2, tmp4, tmp4, curB_al);
        AscendC::Mul(tmp1, tmp1, tmp2, curB_al);
        AscendC::Muls(tmp1, tmp1, -1.0f, curB_al); // d_cw

        AscendC::Muls(gxV, tmp5, PM[0], curB_al); AscendC::Axpy(gxV, tmp6, PM[1], curB_al); AscendC::Axpy(gxV, tmp1, PM[3],  curB_al);
        AscendC::Muls(gyV, tmp5, PM[4], curB_al); AscendC::Axpy(gyV, tmp6, PM[5], curB_al); AscendC::Axpy(gyV, tmp1, PM[7],  curB_al);
        AscendC::Muls(gzV, tmp5, PM[8], curB_al); AscendC::Axpy(gzV, tmp6, PM[9], curB_al); AscendC::Axpy(gzV, tmp1, PM[11], curB_al);

        // ====================================================================
        // Path 2: conic -> cov2D -> J, W, cov3D -> scales, rotations, means3D
        // ====================================================================
        AscendC::Muls(vxV, xV, V[0], curB_al); AscendC::Axpy(vxV, yV, V[4], curB_al); AscendC::Axpy(vxV, zV, V[8],  curB_al); AscendC::Adds(vxV, vxV, V[12], curB_al);
        AscendC::Muls(vyV, xV, V[1], curB_al); AscendC::Axpy(vyV, yV, V[5], curB_al); AscendC::Axpy(vyV, zV, V[9],  curB_al); AscendC::Adds(vyV, vyV, V[13], curB_al);
        AscendC::Muls(vzV, xV, V[2], curB_al); AscendC::Axpy(vzV, yV, V[6], curB_al); AscendC::Axpy(vzV, zV, V[10], curB_al); AscendC::Adds(vzV, vzV, V[14], curB_al);

        // Quaternion normalize
        AscendC::Mul(tmp1, qrV, qrV, curB_al);
        AscendC::Mul(tmp2, qxV, qxV, curB_al); AscendC::Add(tmp1, tmp1, tmp2, curB_al);
        AscendC::Mul(tmp2, qyV, qyV, curB_al); AscendC::Add(tmp1, tmp1, tmp2, curB_al);
        AscendC::Mul(tmp2, qzV, qzV, curB_al); AscendC::Add(tmp1, tmp1, tmp2, curB_al);
        AscendC::Adds(tmp1, tmp1, 1e-12f, curB_al);
        AscendC::Sqrt(tmp1, tmp1, curB_al);
        AscendC::Div(invqnV, onesV, tmp1, curB_al);
        AscendC::Mul(qrV, qrV, invqnV, curB_al);
        AscendC::Mul(qxV, qxV, invqnV, curB_al);
        AscendC::Mul(qyV, qyV, invqnV, curB_al);
        AscendC::Mul(qzV, qzV, invqnV, curB_al);

        // R matrix (r00..r22)
        AscendC::Mul(tmp1, qxV, qxV, curB_al);
        AscendC::Mul(tmp2, qyV, qyV, curB_al);
        AscendC::Mul(tmp3, qzV, qzV, curB_al);
        AscendC::Add(r00V, tmp2, tmp3, curB_al); AscendC::Muls(r00V, r00V, -2.0f, curB_al); AscendC::Adds(r00V, r00V, 1.0f, curB_al);
        AscendC::Add(r11V, tmp1, tmp3, curB_al); AscendC::Muls(r11V, r11V, -2.0f, curB_al); AscendC::Adds(r11V, r11V, 1.0f, curB_al);
        AscendC::Add(r22V, tmp1, tmp2, curB_al); AscendC::Muls(r22V, r22V, -2.0f, curB_al); AscendC::Adds(r22V, r22V, 1.0f, curB_al);

        AscendC::Mul(tmp1, qxV, qyV, curB_al); AscendC::Mul(tmp2, qrV, qzV, curB_al);
        AscendC::Sub(r01V, tmp1, tmp2, curB_al); AscendC::Muls(r01V, r01V, 2.0f, curB_al);
        AscendC::Add(r10V, tmp1, tmp2, curB_al); AscendC::Muls(r10V, r10V, 2.0f, curB_al);

        AscendC::Mul(tmp1, qxV, qzV, curB_al); AscendC::Mul(tmp2, qrV, qyV, curB_al);
        AscendC::Add(r02V, tmp1, tmp2, curB_al); AscendC::Muls(r02V, r02V, 2.0f, curB_al);
        AscendC::Sub(r20V, tmp1, tmp2, curB_al); AscendC::Muls(r20V, r20V, 2.0f, curB_al);

        AscendC::Mul(tmp1, qyV, qzV, curB_al); AscendC::Mul(tmp2, qrV, qxV, curB_al);
        AscendC::Sub(r12V, tmp1, tmp2, curB_al); AscendC::Muls(r12V, r12V, 2.0f, curB_al);
        AscendC::Add(r21V, tmp1, tmp2, curB_al); AscendC::Muls(r21V, r21V, 2.0f, curB_al);

        // L = R * S
        AscendC::Mul(l00V, r00V, s0V, curB_al); AscendC::Mul(l01V, r01V, s1V, curB_al); AscendC::Mul(l02V, r02V, s2V, curB_al);
        AscendC::Mul(l10V, r10V, s0V, curB_al); AscendC::Mul(l11V, r11V, s1V, curB_al); AscendC::Mul(l12V, r12V, s2V, curB_al);
        AscendC::Mul(l20V, r20V, s0V, curB_al); AscendC::Mul(l21V, r21V, s1V, curB_al); AscendC::Mul(l22V, r22V, s2V, curB_al);

        // M = L * L^T
        AscendC::Mul(m00V, l00V, l00V, curB_al); AscendC::Mul(tmp1, l01V, l01V, curB_al); AscendC::Add(m00V, m00V, tmp1, curB_al); AscendC::Mul(tmp1, l02V, l02V, curB_al); AscendC::Add(m00V, m00V, tmp1, curB_al);
        AscendC::Mul(m01V, l00V, l10V, curB_al); AscendC::Mul(tmp1, l01V, l11V, curB_al); AscendC::Add(m01V, m01V, tmp1, curB_al); AscendC::Mul(tmp1, l02V, l12V, curB_al); AscendC::Add(m01V, m01V, tmp1, curB_al);
        AscendC::Mul(m02V, l00V, l20V, curB_al); AscendC::Mul(tmp1, l01V, l21V, curB_al); AscendC::Add(m02V, m02V, tmp1, curB_al); AscendC::Mul(tmp1, l02V, l22V, curB_al); AscendC::Add(m02V, m02V, tmp1, curB_al);
        AscendC::Mul(m11V, l10V, l10V, curB_al); AscendC::Mul(tmp1, l11V, l11V, curB_al); AscendC::Add(m11V, m11V, tmp1, curB_al); AscendC::Mul(tmp1, l12V, l12V, curB_al); AscendC::Add(m11V, m11V, tmp1, curB_al);
        AscendC::Mul(m12V, l10V, l20V, curB_al); AscendC::Mul(tmp1, l11V, l21V, curB_al); AscendC::Add(m12V, m12V, tmp1, curB_al); AscendC::Mul(tmp1, l12V, l22V, curB_al); AscendC::Add(m12V, m12V, tmp1, curB_al);
        AscendC::Mul(m22V, l20V, l20V, curB_al); AscendC::Mul(tmp1, l21V, l21V, curB_al); AscendC::Add(m22V, m22V, tmp1, curB_al); AscendC::Mul(tmp1, l22V, l22V, curB_al); AscendC::Add(m22V, m22V, tmp1, curB_al);

        // tz, rx, ry clamping
        AscendC::Maxs(tzV, vzV, 0.2f, curB_al);
        AscendC::Div(invtzV, onesV, tzV, curB_al);
        AscendC::Mul(tmp5, vxV, invtzV, curB_al); // rx_raw
        AscendC::Mul(tmp6, vyV, invtzV, curB_al); // ry_raw
        AscendC::Maxs(rxV, tmp5, -limx, curB_al); AscendC::Mins(rxV, rxV, limx, curB_al);
        AscendC::Maxs(ryV, tmp6, -limy, curB_al); AscendC::Mins(ryV, ryV, limy, curB_al);

        AscendC::Mul(tmp1, rxV, tzV, curB_al); // tx
        AscendC::Mul(tmp2, ryV, tzV, curB_al); // ty
        AscendC::Mul(tmp3, invtzV, invtzV, curB_al); // inv_tz2

        // j00, j02, j11, j12
        AscendC::Muls(c00V, invtzV, focal_x, curB_al);                                            // j00
        AscendC::Mul(c01V, tmp1, tmp3, curB_al); AscendC::Muls(c01V, c01V, -focal_x, curB_al);    // j02
        AscendC::Muls(c11V, invtzV, focal_y, curB_al);                                            // j11
        AscendC::Mul(detV, tmp2, tmp3, curB_al); AscendC::Muls(detV, detV, -focal_y, curB_al);    // j12

        AscendC::Muls(t00V, c00V, V[0], curB_al); AscendC::Axpy(t00V, c01V, V[2],  curB_al);
        AscendC::Muls(t01V, c00V, V[4], curB_al); AscendC::Axpy(t01V, c01V, V[6],  curB_al);
        AscendC::Muls(t02V, c00V, V[8], curB_al); AscendC::Axpy(t02V, c01V, V[10], curB_al);
        AscendC::Muls(t10V, c11V, V[1], curB_al); AscendC::Axpy(t10V, detV, V[2],  curB_al);
        AscendC::Muls(t11V, c11V, V[5], curB_al); AscendC::Axpy(t11V, detV, V[6],  curB_al);
        AscendC::Muls(t12V, c11V, V[9], curB_al); AscendC::Axpy(t12V, detV, V[10], curB_al);

        // u = T0*M, v = T1*M
        AscendC::Mul(u0V, t00V, m00V, curB_al); AscendC::Mul(tmp4, t01V, m01V, curB_al); AscendC::Add(u0V, u0V, tmp4, curB_al); AscendC::Mul(tmp4, t02V, m02V, curB_al); AscendC::Add(u0V, u0V, tmp4, curB_al);
        AscendC::Mul(u1V, t00V, m01V, curB_al); AscendC::Mul(tmp4, t01V, m11V, curB_al); AscendC::Add(u1V, u1V, tmp4, curB_al); AscendC::Mul(tmp4, t02V, m12V, curB_al); AscendC::Add(u1V, u1V, tmp4, curB_al);
        AscendC::Mul(u2V, t00V, m02V, curB_al); AscendC::Mul(tmp4, t01V, m12V, curB_al); AscendC::Add(u2V, u2V, tmp4, curB_al); AscendC::Mul(tmp4, t02V, m22V, curB_al); AscendC::Add(u2V, u2V, tmp4, curB_al);

        AscendC::Mul(v0V, t10V, m00V, curB_al); AscendC::Mul(tmp4, t11V, m01V, curB_al); AscendC::Add(v0V, v0V, tmp4, curB_al); AscendC::Mul(tmp4, t12V, m02V, curB_al); AscendC::Add(v0V, v0V, tmp4, curB_al);
        AscendC::Mul(v1V, t10V, m01V, curB_al); AscendC::Mul(tmp4, t11V, m11V, curB_al); AscendC::Add(v1V, v1V, tmp4, curB_al); AscendC::Mul(tmp4, t12V, m12V, curB_al); AscendC::Add(v1V, v1V, tmp4, curB_al);
        AscendC::Mul(v2V, t10V, m02V, curB_al); AscendC::Mul(tmp4, t11V, m12V, curB_al); AscendC::Add(v2V, v2V, tmp4, curB_al); AscendC::Mul(tmp4, t12V, m22V, curB_al); AscendC::Add(v2V, v2V, tmp4, curB_al);

        // c00, c01, c11, det
        AscendC::Mul(c00V, u0V, t00V, curB_al); AscendC::Mul(tmp4, u1V, t01V, curB_al); AscendC::Add(c00V, c00V, tmp4, curB_al); AscendC::Mul(tmp4, u2V, t02V, curB_al); AscendC::Add(c00V, c00V, tmp4, curB_al); AscendC::Adds(c00V, c00V, 0.3f, curB_al);
        AscendC::Mul(c01V, u0V, t10V, curB_al); AscendC::Mul(tmp4, u1V, t11V, curB_al); AscendC::Add(c01V, c01V, tmp4, curB_al); AscendC::Mul(tmp4, u2V, t12V, curB_al); AscendC::Add(c01V, c01V, tmp4, curB_al);
        AscendC::Mul(c11V, v0V, t10V, curB_al); AscendC::Mul(tmp4, v1V, t11V, curB_al); AscendC::Add(c11V, c11V, tmp4, curB_al); AscendC::Mul(tmp4, v2V, t12V, curB_al); AscendC::Add(c11V, c11V, tmp4, curB_al); AscendC::Adds(c11V, c11V, 0.3f, curB_al);

        AscendC::Mul(detV, c00V, c11V, curB_al);
        AscendC::Mul(tmp4, c01V, c01V, curB_al);
        AscendC::Sub(detV, detV, tmp4, curB_al);

        // Build clamping/det masks on UB (64 scalar ops)
        AscendC::SetFlag<AscendC::HardEvent::V_S>(0);
        AscendC::WaitFlag<AscendC::HardEvent::V_S>(0);
        for (uint32_t j = 0; j < curB; ++j) {
            bool vd = (detV.GetValue(j) > 1e-12f) && (radUb.GetValue(j) > 0);
            mDetV.SetValue(j, vd ? 1.0f : 0.0f);
            mTzV.SetValue(j, (vzV.GetValue(j) > 0.2f) ? 1.0f : 0.0f);
            float rxr = tmp5.GetValue(j);
            float ryr = tmp6.GetValue(j);
            mRxV.SetValue(j, (rxr >= -limx && rxr <= limx) ? 1.0f : 0.0f);
            mRyV.SetValue(j, (ryr >= -limy && ryr <= limy) ? 1.0f : 0.0f);
        }
        for (uint32_t j = curB; j < curB_al; ++j) {
            mDetV.SetValue(j, 0.0f); mTzV.SetValue(j, 0.0f); mRxV.SetValue(j, 0.0f); mRyV.SetValue(j, 0.0f);
        }
        AscendC::SetFlag<AscendC::HardEvent::S_V>(0);
        AscendC::WaitFlag<AscendC::HardEvent::S_V>(0);

        // Mask dconA, dconB, dconC by mDetV
        AscendC::Mul(dconAV, dconAV, mDetV, curB_al);
        AscendC::Mul(dconBV, dconBV, mDetV, curB_al);
        AscendC::Mul(dconCV, dconCV, mDetV, curB_al);

        // inv_det = 1 / max(det, 1e-12)
        AscendC::Maxs(detV, detV, 1e-12f, curB_al);
        AscendC::Div(tmp4, onesV, detV, curB_al); // inv_det

        // d_inv_det = d_conA*c11 - d_conB*c01 + d_conC*c00
        AscendC::Mul(tmp5, dconAV, c11V, curB_al);
        AscendC::Mul(tmp6, dconBV, c01V, curB_al); AscendC::Sub(tmp5, tmp5, tmp6, curB_al);
        AscendC::Mul(tmp6, dconCV, c00V, curB_al); AscendC::Add(tmp5, tmp5, tmp6, curB_al);
        // d_det = -d_inv_det * inv_det^2
        AscendC::Mul(tmp6, tmp4, tmp4, curB_al);
        AscendC::Mul(tmp5, tmp5, tmp6, curB_al);
        AscendC::Muls(tmp5, tmp5, -1.0f, curB_al); // d_det

        // d_c00, d_c11, d_c01 (reuse dconAV=d_c00, dconBV=d_c01, dconCV=d_c11)
        AscendC::Mul(tmp6, dconCV, tmp4, curB_al); AscendC::Mul(detV, tmp5, c11V, curB_al); AscendC::Add(c11V, tmp6, detV, curB_al); // d_c00 in c11V
        AscendC::Mul(tmp6, dconAV, tmp4, curB_al); AscendC::Mul(detV, tmp5, c00V, curB_al); AscendC::Add(c00V, tmp6, detV, curB_al); // d_c11 in c00V
        AscendC::Mul(tmp6, dconBV, tmp4, curB_al); AscendC::Muls(tmp6, tmp6, -1.0f, curB_al);
        AscendC::Mul(detV, tmp5, c01V, curB_al);   AscendC::Muls(detV, detV, -2.0f, curB_al);
        AscendC::Add(c01V, tmp6, detV, curB_al); // d_c01 in c01V
        // Now: c11V = d_c00, c00V = d_c11, c01V = d_c01!
        // Let's alias via local refs for clarity:
        auto& dc00V = c11V;
        auto& dc11V = c00V;
        auto& dc01V = c01V;

        // d_t00..d_t12 (reuse m00..m22 since M is no longer needed!)
        auto& dt00V = m00V; auto& dt01V = m01V; auto& dt02V = m02V;
        auto& dt10V = m11V; auto& dt11V = m12V; auto& dt12V = m22V;
        AscendC::Mul(tmp4, dc00V, u0V, curB_al); AscendC::Muls(tmp4, tmp4, 2.0f, curB_al); AscendC::Mul(tmp5, dc01V, v0V, curB_al); AscendC::Add(dt00V, tmp4, tmp5, curB_al);
        AscendC::Mul(tmp4, dc00V, u1V, curB_al); AscendC::Muls(tmp4, tmp4, 2.0f, curB_al); AscendC::Mul(tmp5, dc01V, v1V, curB_al); AscendC::Add(dt01V, tmp4, tmp5, curB_al);
        AscendC::Mul(tmp4, dc00V, u2V, curB_al); AscendC::Muls(tmp4, tmp4, 2.0f, curB_al); AscendC::Mul(tmp5, dc01V, v2V, curB_al); AscendC::Add(dt02V, tmp4, tmp5, curB_al);
        AscendC::Mul(tmp4, dc11V, v0V, curB_al); AscendC::Muls(tmp4, tmp4, 2.0f, curB_al); AscendC::Mul(tmp5, dc01V, u0V, curB_al); AscendC::Add(dt10V, tmp4, tmp5, curB_al);
        AscendC::Mul(tmp4, dc11V, v1V, curB_al); AscendC::Muls(tmp4, tmp4, 2.0f, curB_al); AscendC::Mul(tmp5, dc01V, u1V, curB_al); AscendC::Add(dt11V, tmp4, tmp5, curB_al);
        AscendC::Mul(tmp4, dc11V, v2V, curB_al); AscendC::Muls(tmp4, tmp4, 2.0f, curB_al); AscendC::Mul(tmp5, dc01V, u2V, curB_al); AscendC::Add(dt12V, tmp4, tmp5, curB_al);

        // d_j00, d_j02, d_j11, d_j12 (reuse u0V, u1V, u2V, v0V)
        AscendC::Muls(u0V, dt00V, V[0], curB_al); AscendC::Axpy(u0V, dt01V, V[4], curB_al); AscendC::Axpy(u0V, dt02V, V[8],  curB_al); // d_j00
        AscendC::Muls(u1V, dt00V, V[2], curB_al); AscendC::Axpy(u1V, dt01V, V[6], curB_al); AscendC::Axpy(u1V, dt02V, V[10], curB_al); // d_j02
        AscendC::Muls(u2V, dt10V, V[1], curB_al); AscendC::Axpy(u2V, dt11V, V[5], curB_al); AscendC::Axpy(u2V, dt12V, V[9],  curB_al); // d_j11
        AscendC::Muls(v0V, dt10V, V[2], curB_al); AscendC::Axpy(v0V, dt11V, V[6], curB_al); AscendC::Axpy(v0V, dt12V, V[10], curB_al); // d_j12

        // tmp1=tx, tmp2=ty, tmp3=inv_tz2 are STILL LIVE!
        // d_tx = -d_j02 * focal_x * inv_tz2 (into v1V)
        // d_ty = -d_j12 * focal_y * inv_tz2 (into v2V)
        AscendC::Mul(v1V, u1V, tmp3, curB_al); AscendC::Muls(v1V, v1V, -focal_x, curB_al); // d_tx
        AscendC::Mul(v2V, v0V, tmp3, curB_al); AscendC::Muls(v2V, v2V, -focal_y, curB_al); // d_ty

        // d_tz into tmp4
        AscendC::Mul(tmp4, u0V, tmp3, curB_al); AscendC::Muls(tmp4, tmp4, -focal_x, curB_al);
        AscendC::Mul(tmp5, u2V, tmp3, curB_al); AscendC::Axpy(tmp4, tmp5, -focal_y, curB_al);
        AscendC::Mul(tmp5, tmp3, invtzV, curB_al); // inv_tz3
        AscendC::Mul(tmp6, u1V, tmp1, curB_al); AscendC::Mul(tmp6, tmp6, tmp5, curB_al); AscendC::Axpy(tmp4, tmp6, 2.0f * focal_x, curB_al);
        AscendC::Mul(tmp6, v0V, tmp2, curB_al); AscendC::Mul(tmp6, tmp6, tmp5, curB_al); AscendC::Axpy(tmp4, tmp6, 2.0f * focal_y, curB_al);

        // Clamping: d_vx = d_tx * mRxV; d_tz += d_tx * rx * (1 - mRxV)
        AscendC::Mul(vxV, v1V, mRxV, curB_al); // d_vx
        AscendC::Sub(tmp5, onesV, mRxV, curB_al); AscendC::Mul(tmp5, tmp5, v1V, curB_al); AscendC::Mul(tmp5, tmp5, rxV, curB_al); AscendC::Add(tmp4, tmp4, tmp5, curB_al);
        AscendC::Mul(vyV, v2V, mRyV, curB_al); // d_vy
        AscendC::Sub(tmp5, onesV, mRyV, curB_al); AscendC::Mul(tmp5, tmp5, v2V, curB_al); AscendC::Mul(tmp5, tmp5, ryV, curB_al); AscendC::Add(tmp4, tmp4, tmp5, curB_al);
        AscendC::Mul(vzV, tmp4, mTzV, curB_al); // d_vz

        // Accumulate into gxV, gyV, gzV
        AscendC::Axpy(gxV, vxV, V[0], curB_al); AscendC::Axpy(gxV, vyV, V[1], curB_al); AscendC::Axpy(gxV, vzV, V[2],  curB_al);
        AscendC::Axpy(gyV, vxV, V[4], curB_al); AscendC::Axpy(gyV, vyV, V[5], curB_al); AscendC::Axpy(gyV, vzV, V[6],  curB_al);
        AscendC::Axpy(gzV, vxV, V[8], curB_al); AscendC::Axpy(gzV, vyV, V[9], curB_al); AscendC::Axpy(gzV, vzV, V[10], curB_al);

        // d_m00..d_m12 (reuse m00V..m22V!)
        auto& dm00V = m00V; auto& dm11V = m01V; auto& dm22V = m02V;
        auto& dm01V = m11V; auto& dm02V = m12V; auto& dm12V = m22V;
        AscendC::Mul(tmp1, t00V, t00V, curB_al); AscendC::Mul(dm00V, dc00V, tmp1, curB_al);
        AscendC::Mul(tmp1, t00V, t10V, curB_al); AscendC::Mul(tmp1, dc01V, tmp1, curB_al); AscendC::Add(dm00V, dm00V, tmp1, curB_al);
        AscendC::Mul(tmp1, t10V, t10V, curB_al); AscendC::Mul(tmp1, dc11V, tmp1, curB_al); AscendC::Add(dm00V, dm00V, tmp1, curB_al);

        AscendC::Mul(tmp1, t01V, t01V, curB_al); AscendC::Mul(dm11V, dc00V, tmp1, curB_al);
        AscendC::Mul(tmp1, t01V, t11V, curB_al); AscendC::Mul(tmp1, dc01V, tmp1, curB_al); AscendC::Add(dm11V, dm11V, tmp1, curB_al);
        AscendC::Mul(tmp1, t11V, t11V, curB_al); AscendC::Mul(tmp1, dc11V, tmp1, curB_al); AscendC::Add(dm11V, dm11V, tmp1, curB_al);

        AscendC::Mul(tmp1, t02V, t02V, curB_al); AscendC::Mul(dm22V, dc00V, tmp1, curB_al);
        AscendC::Mul(tmp1, t02V, t12V, curB_al); AscendC::Mul(tmp1, dc01V, tmp1, curB_al); AscendC::Add(dm22V, dm22V, tmp1, curB_al);
        AscendC::Mul(tmp1, t12V, t12V, curB_al); AscendC::Mul(tmp1, dc11V, tmp1, curB_al); AscendC::Add(dm22V, dm22V, tmp1, curB_al);

        AscendC::Mul(tmp1, t00V, t01V, curB_al); AscendC::Mul(dm01V, dc00V, tmp1, curB_al); AscendC::Muls(dm01V, dm01V, 2.0f, curB_al);
        AscendC::Mul(tmp1, t00V, t11V, curB_al); AscendC::Mul(tmp2, t01V, t10V, curB_al); AscendC::Add(tmp1, tmp1, tmp2, curB_al); AscendC::Mul(tmp1, dc01V, tmp1, curB_al); AscendC::Add(dm01V, dm01V, tmp1, curB_al);
        AscendC::Mul(tmp1, t10V, t11V, curB_al); AscendC::Mul(tmp1, dc11V, tmp1, curB_al); AscendC::Axpy(dm01V, tmp1, 2.0f, curB_al);

        AscendC::Mul(tmp1, t00V, t02V, curB_al); AscendC::Mul(dm02V, dc00V, tmp1, curB_al); AscendC::Muls(dm02V, dm02V, 2.0f, curB_al);
        AscendC::Mul(tmp1, t00V, t12V, curB_al); AscendC::Mul(tmp2, t02V, t10V, curB_al); AscendC::Add(tmp1, tmp1, tmp2, curB_al); AscendC::Mul(tmp1, dc01V, tmp1, curB_al); AscendC::Add(dm02V, dm02V, tmp1, curB_al);
        AscendC::Mul(tmp1, t10V, t12V, curB_al); AscendC::Mul(tmp1, dc11V, tmp1, curB_al); AscendC::Axpy(dm02V, tmp1, 2.0f, curB_al);

        AscendC::Mul(tmp1, t01V, t02V, curB_al); AscendC::Mul(dm12V, dc00V, tmp1, curB_al); AscendC::Muls(dm12V, dm12V, 2.0f, curB_al);
        AscendC::Mul(tmp1, t01V, t12V, curB_al); AscendC::Mul(tmp2, t02V, t11V, curB_al); AscendC::Add(tmp1, tmp1, tmp2, curB_al); AscendC::Mul(tmp1, dc01V, tmp1, curB_al); AscendC::Add(dm12V, dm12V, tmp1, curB_al);
        AscendC::Mul(tmp1, t11V, t12V, curB_al); AscendC::Mul(tmp1, dc11V, tmp1, curB_al); AscendC::Axpy(dm12V, tmp1, 2.0f, curB_al);

        // d_l00..d_l22 (reuse t00..t12 + u0..u2 = 9 vectors!)
        auto& dl00V = t00V; auto& dl01V = t01V; auto& dl02V = t02V;
        auto& dl10V = t10V; auto& dl11V = t11V; auto& dl12V = t12V;
        auto& dl20V = u0V;  auto& dl21V = u1V;  auto& dl22V = u2V;

        AscendC::Mul(dl00V, dm00V, l00V, curB_al); AscendC::Muls(dl00V, dl00V, 2.0f, curB_al); AscendC::Mul(tmp1, dm01V, l10V, curB_al); AscendC::Add(dl00V, dl00V, tmp1, curB_al); AscendC::Mul(tmp1, dm02V, l20V, curB_al); AscendC::Add(dl00V, dl00V, tmp1, curB_al);
        AscendC::Mul(dl01V, dm00V, l01V, curB_al); AscendC::Muls(dl01V, dl01V, 2.0f, curB_al); AscendC::Mul(tmp1, dm01V, l11V, curB_al); AscendC::Add(dl01V, dl01V, tmp1, curB_al); AscendC::Mul(tmp1, dm02V, l21V, curB_al); AscendC::Add(dl01V, dl01V, tmp1, curB_al);
        AscendC::Mul(dl02V, dm00V, l02V, curB_al); AscendC::Muls(dl02V, dl02V, 2.0f, curB_al); AscendC::Mul(tmp1, dm01V, l12V, curB_al); AscendC::Add(dl02V, dl02V, tmp1, curB_al); AscendC::Mul(tmp1, dm02V, l22V, curB_al); AscendC::Add(dl02V, dl02V, tmp1, curB_al);

        AscendC::Mul(dl10V, dm11V, l10V, curB_al); AscendC::Muls(dl10V, dl10V, 2.0f, curB_al); AscendC::Mul(tmp1, dm01V, l00V, curB_al); AscendC::Add(dl10V, dl10V, tmp1, curB_al); AscendC::Mul(tmp1, dm12V, l20V, curB_al); AscendC::Add(dl10V, dl10V, tmp1, curB_al);
        AscendC::Mul(dl11V, dm11V, l11V, curB_al); AscendC::Muls(dl11V, dl11V, 2.0f, curB_al); AscendC::Mul(tmp1, dm01V, l01V, curB_al); AscendC::Add(dl11V, dl11V, tmp1, curB_al); AscendC::Mul(tmp1, dm12V, l21V, curB_al); AscendC::Add(dl11V, dl11V, tmp1, curB_al);
        AscendC::Mul(dl12V, dm11V, l12V, curB_al); AscendC::Muls(dl12V, dl12V, 2.0f, curB_al); AscendC::Mul(tmp1, dm01V, l02V, curB_al); AscendC::Add(dl12V, dl12V, tmp1, curB_al); AscendC::Mul(tmp1, dm12V, l22V, curB_al); AscendC::Add(dl12V, dl12V, tmp1, curB_al);

        AscendC::Mul(dl20V, dm22V, l20V, curB_al); AscendC::Muls(dl20V, dl20V, 2.0f, curB_al); AscendC::Mul(tmp1, dm02V, l00V, curB_al); AscendC::Add(dl20V, dl20V, tmp1, curB_al); AscendC::Mul(tmp1, dm12V, l10V, curB_al); AscendC::Add(dl20V, dl20V, tmp1, curB_al);
        AscendC::Mul(dl21V, dm22V, l21V, curB_al); AscendC::Muls(dl21V, dl21V, 2.0f, curB_al); AscendC::Mul(tmp1, dm02V, l01V, curB_al); AscendC::Add(dl21V, dl21V, tmp1, curB_al); AscendC::Mul(tmp1, dm12V, l11V, curB_al); AscendC::Add(dl21V, dl21V, tmp1, curB_al);
        AscendC::Mul(dl22V, dm22V, l22V, curB_al); AscendC::Muls(dl22V, dl22V, 2.0f, curB_al); AscendC::Mul(tmp1, dm02V, l02V, curB_al); AscendC::Add(dl22V, dl22V, tmp1, curB_al); AscendC::Mul(tmp1, dm12V, l12V, curB_al); AscendC::Add(dl22V, dl22V, tmp1, curB_al);

        // gsc0, gsc1, gsc2 = (dl0c*r0c + dl1c*r1c + dl2c*r2c) * sc
        AscendC::Mul(gsc0V, dl00V, r00V, curB_al); AscendC::Mul(tmp1, dl10V, r10V, curB_al); AscendC::Add(gsc0V, gsc0V, tmp1, curB_al); AscendC::Mul(tmp1, dl20V, r20V, curB_al); AscendC::Add(gsc0V, gsc0V, tmp1, curB_al); AscendC::Mul(gsc0V, gsc0V, s0V, curB_al);
        AscendC::Mul(gsc1V, dl01V, r01V, curB_al); AscendC::Mul(tmp1, dl11V, r11V, curB_al); AscendC::Add(gsc1V, gsc1V, tmp1, curB_al); AscendC::Mul(tmp1, dl21V, r21V, curB_al); AscendC::Add(gsc1V, gsc1V, tmp1, curB_al); AscendC::Mul(gsc1V, gsc1V, s1V, curB_al);
        AscendC::Mul(gsc2V, dl02V, r02V, curB_al); AscendC::Mul(tmp1, dl12V, r12V, curB_al); AscendC::Add(gsc2V, gsc2V, tmp1, curB_al); AscendC::Mul(tmp1, dl22V, r22V, curB_al); AscendC::Add(gsc2V, gsc2V, tmp1, curB_al); AscendC::Mul(gsc2V, gsc2V, s2V, curB_al);

        // d_r = d_l * s (in-place on dl00V..dl22V!)
        AscendC::Mul(dl00V, dl00V, s0V, curB_al); AscendC::Mul(dl01V, dl01V, s1V, curB_al); AscendC::Mul(dl02V, dl02V, s2V, curB_al);
        AscendC::Mul(dl10V, dl10V, s0V, curB_al); AscendC::Mul(dl11V, dl11V, s1V, curB_al); AscendC::Mul(dl12V, dl12V, s2V, curB_al);
        AscendC::Mul(dl20V, dl20V, s0V, curB_al); AscendC::Mul(dl21V, dl21V, s1V, curB_al); AscendC::Mul(dl22V, dl22V, s2V, curB_al);

        // d_qr, d_qx, d_qy, d_qz -> grot0..3
        // d_qr = 2 * ((dr10 - dr01)*qz + (dr02 - dr20)*qy + (dr21 - dr12)*qx)
        AscendC::Sub(tmp1, dl10V, dl01V, curB_al); AscendC::Mul(grot0V, tmp1, qzV, curB_al);
        AscendC::Sub(tmp1, dl02V, dl20V, curB_al); AscendC::Mul(tmp1, tmp1, qyV, curB_al); AscendC::Add(grot0V, grot0V, tmp1, curB_al);
        AscendC::Sub(tmp1, dl21V, dl12V, curB_al); AscendC::Mul(tmp1, tmp1, qxV, curB_al); AscendC::Add(grot0V, grot0V, tmp1, curB_al);
        AscendC::Muls(grot0V, grot0V, 2.0f, curB_al);

        // d_qx = 2 * ((dr01 + dr10)*qy + (dr02 + dr20)*qz + (dr21 - dr12)*qr - 2*(dr11 + dr22)*qx)
        AscendC::Add(tmp1, dl01V, dl10V, curB_al); AscendC::Mul(grot1V, tmp1, qyV, curB_al);
        AscendC::Add(tmp1, dl02V, dl20V, curB_al); AscendC::Mul(tmp1, tmp1, qzV, curB_al); AscendC::Add(grot1V, grot1V, tmp1, curB_al);
        AscendC::Sub(tmp1, dl21V, dl12V, curB_al); AscendC::Mul(tmp1, tmp1, qrV, curB_al); AscendC::Add(grot1V, grot1V, tmp1, curB_al);
        AscendC::Add(tmp1, dl11V, dl22V, curB_al); AscendC::Mul(tmp1, tmp1, qxV, curB_al); AscendC::Axpy(grot1V, tmp1, -2.0f, curB_al);
        AscendC::Muls(grot1V, grot1V, 2.0f, curB_al);

        // d_qy = 2 * ((dr01 + dr10)*qx + (dr02 - dr20)*qr + (dr12 + dr21)*qz - 2*(dr00 + dr22)*qy)
        AscendC::Add(tmp1, dl01V, dl10V, curB_al); AscendC::Mul(grot2V, tmp1, qxV, curB_al);
        AscendC::Sub(tmp1, dl02V, dl20V, curB_al); AscendC::Mul(tmp1, tmp1, qrV, curB_al); AscendC::Add(grot2V, grot2V, tmp1, curB_al);
        AscendC::Add(tmp1, dl12V, dl21V, curB_al); AscendC::Mul(tmp1, tmp1, qzV, curB_al); AscendC::Add(grot2V, grot2V, tmp1, curB_al);
        AscendC::Add(tmp1, dl00V, dl22V, curB_al); AscendC::Mul(tmp1, tmp1, qyV, curB_al); AscendC::Axpy(grot2V, tmp1, -2.0f, curB_al);
        AscendC::Muls(grot2V, grot2V, 2.0f, curB_al);

        // d_qz = 2 * ((dr10 - dr01)*qr + (dr02 + dr20)*qx + (dr12 + dr21)*qy - 2*(dr00 + dr11)*qz)
        AscendC::Sub(tmp1, dl10V, dl01V, curB_al); AscendC::Mul(grot3V, tmp1, qrV, curB_al);
        AscendC::Add(tmp1, dl02V, dl20V, curB_al); AscendC::Mul(tmp1, tmp1, qxV, curB_al); AscendC::Add(grot3V, grot3V, tmp1, curB_al);
        AscendC::Add(tmp1, dl12V, dl21V, curB_al); AscendC::Mul(tmp1, tmp1, qyV, curB_al); AscendC::Add(grot3V, grot3V, tmp1, curB_al);
        AscendC::Add(tmp1, dl00V, dl11V, curB_al); AscendC::Mul(tmp1, tmp1, qzV, curB_al); AscendC::Axpy(grot3V, tmp1, -2.0f, curB_al);
        AscendC::Muls(grot3V, grot3V, 2.0f, curB_al);

        // Normalize projection: grot = (dq - q * dot(dq, q)) * inv_qn
        AscendC::Mul(tmp1, grot0V, qrV, curB_al);
        AscendC::Mul(tmp2, grot1V, qxV, curB_al); AscendC::Add(tmp1, tmp1, tmp2, curB_al);
        AscendC::Mul(tmp2, grot2V, qyV, curB_al); AscendC::Add(tmp1, tmp1, tmp2, curB_al);
        AscendC::Mul(tmp2, grot3V, qzV, curB_al); AscendC::Add(tmp1, tmp1, tmp2, curB_al); // dot_dq

        AscendC::Mul(tmp2, qrV, tmp1, curB_al); AscendC::Sub(grot0V, grot0V, tmp2, curB_al); AscendC::Mul(grot0V, grot0V, invqnV, curB_al);
        AscendC::Mul(tmp2, qxV, tmp1, curB_al); AscendC::Sub(grot1V, grot1V, tmp2, curB_al); AscendC::Mul(grot1V, grot1V, invqnV, curB_al);
        AscendC::Mul(tmp2, qyV, tmp1, curB_al); AscendC::Sub(grot2V, grot2V, tmp2, curB_al); AscendC::Mul(grot2V, grot2V, invqnV, curB_al);
        AscendC::Mul(tmp2, qzV, tmp1, curB_al); AscendC::Sub(grot3V, grot3V, tmp2, curB_al); AscendC::Mul(grot3V, grot3V, invqnV, curB_al);

        // ====================================================================
        // Path 3: Vectorized SH Backward (reusing dead r/l/m/t/u/v/c/q vecs!)
        // ====================================================================
        // Reuse qrV=nx, qxV=ny, qyV=nz, qzV=inv_dn
        AscendC::Adds(qrV, xV, -cam[0], curB_al);
        AscendC::Adds(qxV, yV, -cam[1], curB_al);
        AscendC::Adds(qyV, zV, -cam[2], curB_al);
        AscendC::Mul(tmp1, qrV, qrV, curB_al);
        AscendC::Mul(tmp2, qxV, qxV, curB_al); AscendC::Add(tmp1, tmp1, tmp2, curB_al);
        AscendC::Mul(tmp2, qyV, qyV, curB_al); AscendC::Add(tmp1, tmp1, tmp2, curB_al);
        AscendC::Sqrt(tmp1, tmp1, curB_al);
        AscendC::Adds(tmp1, tmp1, 1e-8f, curB_al);
        AscendC::Div(qzV, onesV, tmp1, curB_al); // inv_dn
        AscendC::Mul(qrV, qrV, qzV, curB_al);    // nx
        AscendC::Mul(qxV, qxV, qzV, curB_al);    // ny
        AscendC::Mul(qyV, qyV, qzV, curB_al);    // nz

        // Reuse r00..r22, l00..l12 for b1..b15 (15 vectors!)
        AscendC::LocalTensor<float> bV[15] = {
            r00V, r01V, r02V,
            r10V, r11V, r12V, r20V, r21V,
            r22V, l00V, l01V, l02V, l10V, l11V, l12V
        };
        // Reuse s0, s1, s2, vx, vy, vz for xx, yy, zz, xy, yz, xz
        auto& xxV = s0V; auto& yyV = s1V; auto& zzV = s2V;
        auto& xyV = vxV; auto& yzV = vyV; auto& xzV = vzV;
        // Reuse c00V, c01V, c11V for rawR, rawG, rawB
        auto& rawRV = c00V; auto& rawGV = c01V; auto& rawBV = c11V;
        AscendC::Gather(rawRV, fdcUb, off3, 0u, curB_al); AscendC::Muls(rawRV, rawRV, R_SH_C0, curB_al); AscendC::Adds(rawRV, rawRV, 0.5f, curB_al);
        AscendC::Gather(rawGV, fdcUb, off3, 4u, curB_al); AscendC::Muls(rawGV, rawGV, R_SH_C0, curB_al); AscendC::Adds(rawGV, rawGV, 0.5f, curB_al);
        AscendC::Gather(rawBV, fdcUb, off3, 8u, curB_al); AscendC::Muls(rawBV, rawBV, R_SH_C0, curB_al); AscendC::Adds(rawBV, rawBV, 0.5f, curB_al);

        int num_rest = (sh_degree == 0) ? 0 : ((sh_degree == 1) ? 3 : ((sh_degree == 2) ? 8 : 15));
        if (K_rest == 0u) num_rest = 0;

        if (num_rest >= 3) {
            AscendC::Muls(bV[0], qxV, -R_SH_C1, curB_al);
            AscendC::Muls(bV[1], qyV,  R_SH_C1, curB_al);
            AscendC::Muls(bV[2], qrV, -R_SH_C1, curB_al);
        }
        if (num_rest >= 8) {
            AscendC::Mul(xxV, qrV, qrV, curB_al);
            AscendC::Mul(yyV, qxV, qxV, curB_al);
            AscendC::Mul(zzV, qyV, qyV, curB_al);
            AscendC::Mul(xyV, qrV, qxV, curB_al);
            AscendC::Mul(yzV, qxV, qyV, curB_al);
            AscendC::Mul(xzV, qrV, qyV, curB_al);

            AscendC::Muls(bV[3], xyV, R_SH_C2_0, curB_al);
            AscendC::Muls(bV[4], yzV, R_SH_C2_1, curB_al);
            AscendC::Muls(tmp1, zzV, 2.0f, curB_al); AscendC::Sub(tmp1, tmp1, xxV, curB_al); AscendC::Sub(tmp1, tmp1, yyV, curB_al);
            AscendC::Muls(bV[5], tmp1, R_SH_C2_2, curB_al);
            AscendC::Muls(bV[6], xzV, R_SH_C2_3, curB_al);
            AscendC::Sub(tmp1, xxV, yyV, curB_al); AscendC::Muls(bV[7], tmp1, R_SH_C2_4, curB_al);
        }
        if (num_rest >= 15) {
            AscendC::Muls(tmp1, xxV, 3.0f, curB_al); AscendC::Sub(tmp1, tmp1, yyV, curB_al);
            AscendC::Mul(tmp1, tmp1, qxV, curB_al); AscendC::Muls(bV[8], tmp1, R_SH_C3_0, curB_al);
            AscendC::Mul(tmp1, xyV, qyV, curB_al); AscendC::Muls(bV[9], tmp1, R_SH_C3_1, curB_al);
            AscendC::Muls(tmp2, zzV, 4.0f, curB_al); AscendC::Sub(tmp2, tmp2, xxV, curB_al); AscendC::Sub(tmp2, tmp2, yyV, curB_al);
            AscendC::Mul(tmp1, qxV, tmp2, curB_al); AscendC::Muls(bV[10], tmp1, R_SH_C3_2, curB_al);
            AscendC::Add(tmp3, xxV, yyV, curB_al); AscendC::Muls(tmp3, tmp3, -3.0f, curB_al); AscendC::Axpy(tmp3, zzV, 2.0f, curB_al);
            AscendC::Mul(tmp1, qyV, tmp3, curB_al); AscendC::Muls(bV[11], tmp1, R_SH_C3_3, curB_al);
            AscendC::Mul(tmp1, qrV, tmp2, curB_al); AscendC::Muls(bV[12], tmp1, R_SH_C3_4, curB_al);
            AscendC::Sub(tmp3, xxV, yyV, curB_al); AscendC::Mul(tmp1, qyV, tmp3, curB_al); AscendC::Muls(bV[13], tmp1, R_SH_C3_5, curB_al);
            AscendC::Muls(tmp3, yyV, -3.0f, curB_al); AscendC::Add(tmp3, xxV, tmp3, curB_al);
            AscendC::Mul(tmp1, qrV, tmp3, curB_al); AscendC::Muls(bV[14], tmp1, R_SH_C3_6, curB_al);
        }

        // Accumulate rawR, rawG, rawB across all rest terms
        for (int k = 0; k < num_rest; ++k) {
            uint32_t bo = static_cast<uint32_t>(k * 3) * 4u;
            AscendC::Gather(tmp1, frestUb, offRest, bo + 0u, curB_al); AscendC::Mul(tmp1, tmp1, bV[k], curB_al); AscendC::Add(rawRV, rawRV, tmp1, curB_al);
            AscendC::Gather(tmp1, frestUb, offRest, bo + 4u, curB_al); AscendC::Mul(tmp1, tmp1, bV[k], curB_al); AscendC::Add(rawGV, rawGV, tmp1, curB_al);
            AscendC::Gather(tmp1, frestUb, offRest, bo + 8u, curB_al); AscendC::Mul(tmp1, tmp1, bV[k], curB_al); AscendC::Add(rawBV, rawBV, tmp1, curB_al);
        }

        // Mask dcrV, dcgV, dcbV by (raw > 0.0f) on UB
        AscendC::SetFlag<AscendC::HardEvent::V_S>(0);
        AscendC::WaitFlag<AscendC::HardEvent::V_S>(0);
        for (uint32_t j = 0; j < curB; ++j) {
            if (rawRV.GetValue(j) <= 0.0f) dcrV.SetValue(j, 0.0f);
            if (rawGV.GetValue(j) <= 0.0f) dcgV.SetValue(j, 0.0f);
            if (rawBV.GetValue(j) <= 0.0f) dcbV.SetValue(j, 0.0f);
        }
        AscendC::SetFlag<AscendC::HardEvent::S_V>(0);
        AscendC::WaitFlag<AscendC::HardEvent::S_V>(0);

        // Compute d_nx, d_ny, d_nz (into l20V, l21V, l22V) via algebraically factored w_k!
        auto& dnxV = l20V; auto& dnyV = l21V; auto& dnzV = l22V;
        AscendC::Duplicate(dnxV, 0.0f, curB_al);
        AscendC::Duplicate(dnyV, 0.0f, curB_al);
        AscendC::Duplicate(dnzV, 0.0f, curB_al);

        if (num_rest >= 3) {
            // Reuse m00..m22, t00..t12, u0..u2 for w[0..14] (15 vectors!)
            AscendC::LocalTensor<float> wV[15] = {
                m00V, m01V, m02V, m11V, m12V, m22V,
                t00V, t01V, t02V, t10V, t11V, t12V,
                u0V,  u1V,  u2V
            };
            for (int k = 0; k < num_rest; ++k) {
                uint32_t bo = static_cast<uint32_t>(k * 3) * 4u;
                AscendC::Gather(tmp1, frestUb, offRest, bo + 0u, curB_al); AscendC::Mul(wV[k], dcrV, tmp1, curB_al);
                AscendC::Gather(tmp1, frestUb, offRest, bo + 4u, curB_al); AscendC::Mul(tmp1, dcgV, tmp1, curB_al); AscendC::Add(wV[k], wV[k], tmp1, curB_al);
                AscendC::Gather(tmp1, frestUb, offRest, bo + 8u, curB_al); AscendC::Mul(tmp1, dcbV, tmp1, curB_al); AscendC::Add(wV[k], wV[k], tmp1, curB_al);
            }

            // Degree 1
            AscendC::Axpy(dnxV, wV[2], -R_SH_C1, curB_al);
            AscendC::Axpy(dnyV, wV[0], -R_SH_C1, curB_al);
            AscendC::Axpy(dnzV, wV[1],  R_SH_C1, curB_al);

            if (num_rest >= 8) {
                // Degree 2
                AscendC::Mul(tmp1, qxV, wV[3], curB_al); AscendC::Axpy(dnxV, tmp1,  R_SH_C2_0, curB_al);
                AscendC::Mul(tmp1, qrV, wV[5], curB_al); AscendC::Axpy(dnxV, tmp1, -2.0f * R_SH_C2_2, curB_al);
                AscendC::Mul(tmp1, qyV, wV[6], curB_al); AscendC::Axpy(dnxV, tmp1,  R_SH_C2_3, curB_al);
                AscendC::Mul(tmp1, qrV, wV[7], curB_al); AscendC::Axpy(dnxV, tmp1,  2.0f * R_SH_C2_4, curB_al);

                AscendC::Mul(tmp1, qrV, wV[3], curB_al); AscendC::Axpy(dnyV, tmp1,  R_SH_C2_0, curB_al);
                AscendC::Mul(tmp1, qyV, wV[4], curB_al); AscendC::Axpy(dnyV, tmp1,  R_SH_C2_1, curB_al);
                AscendC::Mul(tmp1, qxV, wV[5], curB_al); AscendC::Axpy(dnyV, tmp1, -2.0f * R_SH_C2_2, curB_al);
                AscendC::Mul(tmp1, qxV, wV[7], curB_al); AscendC::Axpy(dnyV, tmp1, -2.0f * R_SH_C2_4, curB_al);

                AscendC::Mul(tmp1, qxV, wV[4], curB_al); AscendC::Axpy(dnzV, tmp1,  R_SH_C2_1, curB_al);
                AscendC::Mul(tmp1, qyV, wV[5], curB_al); AscendC::Axpy(dnzV, tmp1,  4.0f * R_SH_C2_2, curB_al);
                AscendC::Mul(tmp1, qrV, wV[6], curB_al); AscendC::Axpy(dnzV, tmp1,  R_SH_C2_3, curB_al);
            }
            if (num_rest >= 15) {
                // Degree 3: d_nx
                AscendC::Mul(tmp1, xyV, wV[8],  curB_al); AscendC::Axpy(dnxV, tmp1,  6.0f * R_SH_C3_0, curB_al);
                AscendC::Mul(tmp1, yzV, wV[9],  curB_al); AscendC::Axpy(dnxV, tmp1,  R_SH_C3_1, curB_al);
                AscendC::Mul(tmp1, xyV, wV[10], curB_al); AscendC::Axpy(dnxV, tmp1, -2.0f * R_SH_C3_2, curB_al);
                AscendC::Mul(tmp1, xzV, wV[11], curB_al); AscendC::Axpy(dnxV, tmp1, -6.0f * R_SH_C3_3, curB_al);
                AscendC::Muls(tmp2, zzV, 4.0f, curB_al); AscendC::Axpy(tmp2, xxV, -3.0f, curB_al); AscendC::Sub(tmp2, tmp2, yyV, curB_al);
                AscendC::Mul(tmp1, tmp2, wV[12], curB_al); AscendC::Axpy(dnxV, tmp1, R_SH_C3_4, curB_al);
                AscendC::Mul(tmp1, xzV, wV[13], curB_al); AscendC::Axpy(dnxV, tmp1,  2.0f * R_SH_C3_5, curB_al);
                AscendC::Sub(tmp2, xxV, yyV, curB_al); AscendC::Mul(tmp1, tmp2, wV[14], curB_al); AscendC::Axpy(dnxV, tmp1, 3.0f * R_SH_C3_6, curB_al);

                // Degree 3: d_ny
                AscendC::Mul(tmp1, tmp2, wV[8], curB_al); AscendC::Axpy(dnyV, tmp1,  3.0f * R_SH_C3_0, curB_al); // tmp2 = xx - yy
                AscendC::Mul(tmp1, xzV, wV[9],  curB_al); AscendC::Axpy(dnyV, tmp1,  R_SH_C3_1, curB_al);
                AscendC::Muls(tmp3, zzV, 4.0f, curB_al); AscendC::Sub(tmp3, tmp3, xxV, curB_al); AscendC::Axpy(tmp3, yyV, -3.0f, curB_al);
                AscendC::Mul(tmp1, tmp3, wV[10], curB_al); AscendC::Axpy(dnyV, tmp1, R_SH_C3_2, curB_al);
                AscendC::Mul(tmp1, yzV, wV[11], curB_al); AscendC::Axpy(dnyV, tmp1, -6.0f * R_SH_C3_3, curB_al);
                AscendC::Mul(tmp1, xyV, wV[12], curB_al); AscendC::Axpy(dnyV, tmp1, -2.0f * R_SH_C3_4, curB_al);
                AscendC::Mul(tmp1, yzV, wV[13], curB_al); AscendC::Axpy(dnyV, tmp1, -2.0f * R_SH_C3_5, curB_al);
                AscendC::Mul(tmp1, xyV, wV[14], curB_al); AscendC::Axpy(dnyV, tmp1, -6.0f * R_SH_C3_6, curB_al);

                // Degree 3: d_nz
                AscendC::Mul(tmp1, xyV, wV[9],  curB_al); AscendC::Axpy(dnzV, tmp1,  R_SH_C3_1, curB_al);
                AscendC::Mul(tmp1, yzV, wV[10], curB_al); AscendC::Axpy(dnzV, tmp1,  8.0f * R_SH_C3_2, curB_al);
                AscendC::Muls(tmp3, zzV, 6.0f, curB_al); AscendC::Axpy(tmp3, xxV, -3.0f, curB_al); AscendC::Axpy(tmp3, yyV, -3.0f, curB_al);
                AscendC::Mul(tmp1, tmp3, wV[11], curB_al); AscendC::Axpy(dnzV, tmp1, R_SH_C3_3, curB_al);
                AscendC::Mul(tmp1, xzV, wV[12], curB_al); AscendC::Axpy(dnzV, tmp1,  8.0f * R_SH_C3_4, curB_al);
                AscendC::Mul(tmp1, tmp2, wV[13], curB_al); AscendC::Axpy(dnzV, tmp1, R_SH_C3_5, curB_al);
            }

            // g_xyz += (dn - n * dot(dn, n)) * inv_dn
            AscendC::Mul(tmp1, dnxV, qrV, curB_al);
            AscendC::Mul(tmp2, dnyV, qxV, curB_al); AscendC::Add(tmp1, tmp1, tmp2, curB_al);
            AscendC::Mul(tmp2, dnzV, qyV, curB_al); AscendC::Add(tmp1, tmp1, tmp2, curB_al); // dot_dn

            AscendC::Mul(tmp2, qrV, tmp1, curB_al); AscendC::Sub(dnxV, dnxV, tmp2, curB_al); AscendC::Mul(dnxV, dnxV, qzV, curB_al); AscendC::Add(gxV, gxV, dnxV, curB_al);
            AscendC::Mul(tmp2, qxV, tmp1, curB_al); AscendC::Sub(dnyV, dnyV, tmp2, curB_al); AscendC::Mul(dnyV, dnyV, qzV, curB_al); AscendC::Add(gyV, gyV, dnyV, curB_al);
            AscendC::Mul(tmp2, qyV, tmp1, curB_al); AscendC::Sub(dnzV, dnzV, tmp2, curB_al); AscendC::Mul(dnzV, dnzV, qzV, curB_al); AscendC::Add(gzV, gzV, dnzV, curB_al);
        }

        // Wait for vector pipe before UB-only AoS packing
        AscendC::SetFlag<AscendC::HardEvent::V_S>(0);
        AscendC::WaitFlag<AscendC::HardEvent::V_S>(0);

        for (uint32_t j = 0; j < curB; ++j) {
            if (radUb.GetValue(j) <= 0) continue;
            uint32_t j3 = j * 3u;
            uint32_t j4 = j * 4u;
            gm3dUb.SetValue(j3 + 0u, gxV.GetValue(j));
            gm3dUb.SetValue(j3 + 1u, gyV.GetValue(j));
            gm3dUb.SetValue(j3 + 2u, gzV.GetValue(j));
            gm2dUb.SetValue(j3 + 0u, gm2d0V.GetValue(j));
            gm2dUb.SetValue(j3 + 1u, gm2d1V.GetValue(j));
            gscUb.SetValue(j3 + 0u, gsc0V.GetValue(j));
            gscUb.SetValue(j3 + 1u, gsc1V.GetValue(j));
            gscUb.SetValue(j3 + 2u, gsc2V.GetValue(j));
            grotUb.SetValue(j4 + 0u, grot0V.GetValue(j));
            grotUb.SetValue(j4 + 1u, grot1V.GetValue(j));
            grotUb.SetValue(j4 + 2u, grot2V.GetValue(j));
            grotUb.SetValue(j4 + 3u, grot3V.GetValue(j));

            float dcr = dcrV.GetValue(j);
            float dcg = dcgV.GetValue(j);
            float dcb = dcbV.GetValue(j);
            gdcUb.SetValue(j3 + 0u, dcr * R_SH_C0);
            gdcUb.SetValue(j3 + 1u, dcg * R_SH_C0);
            gdcUb.SetValue(j3 + 2u, dcb * R_SH_C0);

            if (num_rest > 0) {
                uint32_t grb = j * K_rest * 3u;
                for (int k = 0; k < num_rest; ++k) {
                    float bk = bV[k].GetValue(j);
                    grestUb.SetValue(grb + k * 3u + 0u, dcr * bk);
                    grestUb.SetValue(grb + k * 3u + 1u, dcg * bk);
                    grestUb.SetValue(grb + k * 3u + 2u, dcb * bk);
                }
            }
        }

        AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(0);
        AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(0);
        AscendC::DataCopyExtParams cp_3{1, curB * 3u * 4u, 0, 0, 0};
        AscendC::DataCopyExtParams cp_4{1, curB * 4u * 4u, 0, 0, 0};
        AscendC::DataCopyExtParams cp_1{1, curB * 4u, 0, 0, 0};
        AscendC::DataCopyPad(om3dGm[b0 * 3u], gm3dUb, cp_3);
        AscendC::DataCopyPad(om2dGm[b0 * 3u], gm2dUb, cp_3);
        AscendC::DataCopyPad(ofdcGm[b0 * 3u], gdcUb, cp_3);
        if (K_rest > 0u) {
            AscendC::DataCopyExtParams cp_rest{1, curB * K_rest * 3u * 4u, 0, 0, 0};
            AscendC::DataCopyPad(ofrestGm[b0 * K_rest * 3u], grestUb, cp_rest);
        }
        AscendC::DataCopyPad(oopGm[b0], gopUb, cp_1);
        AscendC::DataCopyPad(oscGm[b0 * 3u], gscUb, cp_3);
        AscendC::DataCopyPad(orotGm[b0 * 4u], grotUb, cp_4);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(0);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(0);
    }
}

void gs3d_preprocess_fwd_raw_do(
    uint32_t blockDim, void* stream,
    uint8_t* means3D, uint8_t* f_dc, uint8_t* f_rest,
    uint8_t* raw_opac, uint8_t* raw_scales, uint8_t* raw_rots,
    uint8_t* viewmatrix, uint8_t* projmatrix, uint8_t* campos,
    uint8_t* out_g_params, uint8_t* out_depths, uint8_t* out_radii, uint8_t* out_rects,
    uint32_t P, uint32_t K_rest, int32_t H, int32_t W, int32_t sh_degree,
    float tan_fovx, float tan_fovy, float scale_modifier)
{
    gs3d_preprocess_fwd_raw_kernel<<<blockDim, nullptr, stream>>>(
        means3D, f_dc, f_rest, raw_opac, raw_scales, raw_rots,
        viewmatrix, projmatrix, campos,
        out_g_params, out_depths, out_radii, out_rects,
        P, K_rest, H, W, sh_degree, tan_fovx, tan_fovy, scale_modifier);
}

void gs3d_preprocess_bwd_raw_do(
    uint32_t blockDim, void* stream,
    uint8_t* means3D, uint8_t* f_dc, uint8_t* f_rest,
    uint8_t* raw_opac, uint8_t* raw_scales, uint8_t* raw_rots,
    uint8_t* radii, uint8_t* grad_g,
    uint8_t* viewmatrix, uint8_t* projmatrix, uint8_t* campos,
    uint8_t* out_grad_m3d, uint8_t* out_grad_m2d,
    uint8_t* out_grad_fdc, uint8_t* out_grad_frest,
    uint8_t* out_grad_opac, uint8_t* out_grad_sc, uint8_t* out_grad_rot,
    uint32_t P, uint32_t K_rest, int32_t H, int32_t W, int32_t sh_degree,
    float tan_fovx, float tan_fovy, float scale_modifier)
{
    gs3d_preprocess_bwd_raw_kernel<<<blockDim, nullptr, stream>>>(
        means3D, f_dc, f_rest, raw_opac, raw_scales, raw_rots,
        radii, grad_g, viewmatrix, projmatrix, campos,
        out_grad_m3d, out_grad_m2d, out_grad_fdc, out_grad_frest,
        out_grad_opac, out_grad_sc, out_grad_rot,
        P, K_rest, H, W, sh_degree, tan_fovx, tan_fovy, scale_modifier);
}
