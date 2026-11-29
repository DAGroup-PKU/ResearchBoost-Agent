#include <cstdint>
#include <tuple>
#include "acl/acl.h"
#include <torch/extension.h>
#include <torch/library.h>
#include "torch_npu/csrc/core/npu/NPUStream.h"

extern void fused_qkv_rope_norm_fwd_do(
    uint32_t blockDim, void* stream,
    uint8_t* qkv, uint8_t* cos, uint8_t* sin,
    uint8_t* q_out, uint8_t* k_out, uint8_t* v_out, uint8_t* q_rstd, uint8_t* k_rstd,
    uint32_t B, uint32_t T, uint32_t H, float eps);

extern void fused_qkv_rope_norm_bwd_do(
    uint32_t blockDim, void* stream,
    uint8_t* q_out, uint8_t* k_out, uint8_t* dq_in, uint8_t* dk_in, uint8_t* dv_in,
    uint8_t* q_rstd, uint8_t* k_rstd, uint8_t* cos, uint8_t* sin, uint8_t* dqkv,
    uint32_t B, uint32_t T, uint32_t H);

extern void fused_relu2_fwd_do(
    uint32_t blockDim, void* stream,
    uint8_t* x, uint8_t* r, uint8_t* h, uint64_t total_el);

extern void fused_mul_bf16_do(
    uint32_t blockDim, void* stream,
    uint8_t* a, uint8_t* b, uint8_t* out, uint64_t total_el);

extern void fused_rmsnorm_bwd_1536_do(
    uint32_t blockDim, void* stream,
    uint8_t* y, uint8_t* g, uint8_t* rstd, uint8_t* dx, uint32_t n_rows);

extern void fused_softcap_fwd_do(
    uint32_t blockDim, void* stream,
    uint8_t* x, uint8_t* capped, uint8_t* th, uint64_t total_el, float cap);

extern void fused_softcap_bwd_do(
    uint32_t blockDim, void* stream,
    uint8_t* g, uint8_t* th, uint8_t* dx, uint64_t total_el, float scale);

extern void fused_resmix_fwd_do(
    uint32_t blockDim, void* stream,
    uint8_t* x, uint8_t* x0, uint8_t* out, uint64_t total_el, float rl, float xl);

extern void fused_resmix_bwd_do(
    uint32_t blockDim, void* stream,
    uint8_t* g, uint8_t* x, uint8_t* x0, uint8_t* gx, uint8_t* gx0, uint8_t* part,
    uint64_t total_el, float rl, float xl);

std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor> fused_qkv_rope_norm_fwd_torch(
    const at::Tensor& qkv, const at::Tensor& cos, const at::Tensor& sin, int64_t H, double eps)
{
    auto qc = qkv.contiguous();
    auto cc = cos.contiguous();
    auto sc = sin.contiguous();
    int64_t B = qc.size(0), T = qc.size(1), D = 128;
    auto q_out = at::empty({B, T, H, D}, qc.options());
    auto k_out = at::empty({B, T, H, D}, qc.options());
    auto v_out = at::empty({B, T, H, D}, qc.options());
    auto q_rstd = at::empty({B, T, H}, qc.options().dtype(at::kFloat));
    auto k_rstd = at::empty({B, T, H}, qc.options().dtype(at::kFloat));
    auto stream = c10_npu::getCurrentNPUStream().stream(true);
    fused_qkv_rope_norm_fwd_do(
        48, stream,
        (uint8_t*)qc.data_ptr(), (uint8_t*)cc.data_ptr(), (uint8_t*)sc.data_ptr(),
        (uint8_t*)q_out.data_ptr(), (uint8_t*)k_out.data_ptr(), (uint8_t*)v_out.data_ptr(),
        (uint8_t*)q_rstd.data_ptr(), (uint8_t*)k_rstd.data_ptr(),
        (uint32_t)B, (uint32_t)T, (uint32_t)H, (float)eps);
    return {q_out, k_out, v_out, q_rstd, k_rstd};
}

at::Tensor fused_qkv_rope_norm_bwd_torch(
    const at::Tensor& q_out, const at::Tensor& k_out,
    const at::Tensor& dq_in, const at::Tensor& dk_in, const at::Tensor& dv_in,
    const at::Tensor& q_rstd, const at::Tensor& k_rstd,
    const at::Tensor& cos, const at::Tensor& sin)
{
    auto qoc = q_out.contiguous();
    auto koc = k_out.contiguous();
    auto dqc = dq_in.contiguous();
    auto dkc = dk_in.contiguous();
    auto dvc = dv_in.contiguous();
    auto qrc = q_rstd.contiguous();
    auto krc = k_rstd.contiguous();
    auto cc = cos.contiguous();
    auto sc = sin.contiguous();
    int64_t B = qoc.size(0), T = qoc.size(1), H = qoc.size(2), D = qoc.size(3);
    auto dqkv = at::empty({B, T, 3 * H * D}, qoc.options());
    auto stream = c10_npu::getCurrentNPUStream().stream(true);
    fused_qkv_rope_norm_bwd_do(
        48, stream,
        (uint8_t*)qoc.data_ptr(), (uint8_t*)koc.data_ptr(),
        (uint8_t*)dqc.data_ptr(), (uint8_t*)dkc.data_ptr(), (uint8_t*)dvc.data_ptr(),
        (uint8_t*)qrc.data_ptr(), (uint8_t*)krc.data_ptr(),
        (uint8_t*)cc.data_ptr(), (uint8_t*)sc.data_ptr(),
        (uint8_t*)dqkv.data_ptr(),
        (uint32_t)B, (uint32_t)T, (uint32_t)H);
    return dqkv;
}

std::tuple<at::Tensor, at::Tensor> fused_relu2_fwd_torch(const at::Tensor& x)
{
    auto xc = x.contiguous();
    auto r = at::empty_like(xc);
    auto h = at::empty_like(xc);
    auto stream = c10_npu::getCurrentNPUStream().stream(true);
    fused_relu2_fwd_do(48, stream, (uint8_t*)xc.data_ptr(), (uint8_t*)r.data_ptr(), (uint8_t*)h.data_ptr(), (uint64_t)xc.numel());
    return {r, h};
}

at::Tensor fused_mul_bf16_torch(const at::Tensor& a, const at::Tensor& b)
{
    auto ac = a.contiguous();
    auto bc = b.contiguous();
    auto out = at::empty_like(ac);
    auto stream = c10_npu::getCurrentNPUStream().stream(true);
    fused_mul_bf16_do(48, stream, (uint8_t*)ac.data_ptr(), (uint8_t*)bc.data_ptr(), (uint8_t*)out.data_ptr(), (uint64_t)ac.numel());
    return out;
}

at::Tensor fused_rmsnorm_bwd_1536_torch(const at::Tensor& y, const at::Tensor& g, const at::Tensor& rstd)
{
    auto yc = y.contiguous();
    auto gc = g.contiguous();
    auto rc = rstd.contiguous();
    auto dx = at::empty_like(yc);
    uint32_t n_rows = static_cast<uint32_t>(yc.numel() / 1536);
    auto stream = c10_npu::getCurrentNPUStream().stream(true);
    fused_rmsnorm_bwd_1536_do(48, stream, (uint8_t*)yc.data_ptr(), (uint8_t*)gc.data_ptr(), (uint8_t*)rc.data_ptr(), (uint8_t*)dx.data_ptr(), n_rows);
    return dx;
}

std::tuple<at::Tensor, at::Tensor> fused_softcap_fwd_torch(const at::Tensor& x, double cap)
{
    auto xc = x.contiguous();
    auto capped = at::empty(xc.sizes(), xc.options().dtype(at::kFloat));
    auto th = at::empty(xc.sizes(), xc.options().dtype(at::kFloat));
    auto stream = c10_npu::getCurrentNPUStream().stream(true);
    fused_softcap_fwd_do(48, stream, (uint8_t*)xc.data_ptr(), (uint8_t*)capped.data_ptr(), (uint8_t*)th.data_ptr(), (uint64_t)xc.numel(), (float)cap);
    return {capped, th};
}

at::Tensor fused_softcap_bwd_torch(const at::Tensor& g, const at::Tensor& th, double scale)
{
    auto gc = g.contiguous();
    auto tc = th.contiguous();
    auto dx = at::empty(gc.sizes(), gc.options().dtype(at::kBFloat16));
    auto stream = c10_npu::getCurrentNPUStream().stream(true);
    fused_softcap_bwd_do(48, stream, (uint8_t*)gc.data_ptr(), (uint8_t*)tc.data_ptr(), (uint8_t*)dx.data_ptr(), (uint64_t)gc.numel(), (float)scale);
    return dx;
}

at::Tensor fused_resmix_fwd_torch(const at::Tensor& x, const at::Tensor& x0, double rl, double xl)
{
    auto xc = x.contiguous();
    auto x0c = x0.contiguous();
    auto out = at::empty_like(xc);
    auto stream = c10_npu::getCurrentNPUStream().stream(true);
    fused_resmix_fwd_do(48, stream, (uint8_t*)xc.data_ptr(), (uint8_t*)x0c.data_ptr(), (uint8_t*)out.data_ptr(), (uint64_t)xc.numel(), (float)rl, (float)xl);
    return out;
}

std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor> fused_resmix_bwd_torch(
    const at::Tensor& g, const at::Tensor& x, const at::Tensor& x0, double rl, double xl)
{
    auto gc = g.contiguous();
    auto xc = x.contiguous();
    auto x0c = x0.contiguous();
    auto gx = at::empty_like(xc);
    auto gx0 = at::empty_like(x0c);
    auto part = at::empty({48, 16}, gc.options().dtype(at::kFloat));
    auto stream = c10_npu::getCurrentNPUStream().stream(true);
    fused_resmix_bwd_do(48, stream, (uint8_t*)gc.data_ptr(), (uint8_t*)xc.data_ptr(), (uint8_t*)x0c.data_ptr(),
                        (uint8_t*)gx.data_ptr(), (uint8_t*)gx0.data_ptr(), (uint8_t*)part.data_ptr(),
                        (uint64_t)xc.numel(), (float)rl, (float)xl);
    auto g_rl = part.select(1, 0).sum();
    auto g_xl = part.select(1, 1).sum();
    return {gx, gx0, g_rl, g_xl};
}

extern void fused_add_rmsnorm_fwd_do(uint32_t blockDim, void* stream, uint8_t* a, uint8_t* b, uint8_t* sum_out, uint8_t* norm_out, uint8_t* rstd, uint32_t n_rows, float eps);
extern void fused_add_rmsnorm_bwd_do(uint32_t blockDim, void* stream, uint8_t* gsum, uint8_t* gnorm, uint8_t* ynorm, uint8_t* rstd, uint8_t* gout, uint32_t n_rows);
extern void fused_resmix_rmsnorm_fwd_do(uint32_t blockDim, void* stream, uint8_t* x, uint8_t* x0, uint8_t* mix_out, uint8_t* norm_out, uint8_t* rstd, uint32_t n_rows, float rl, float xl, float eps);
extern void fused_resmix_rmsnorm_bwd_do(uint32_t blockDim, void* stream, uint8_t* gmix, uint8_t* gnorm, uint8_t* ynorm, uint8_t* rstd, uint8_t* x, uint8_t* x0, uint8_t* gx, uint8_t* gx0, uint8_t* part, uint32_t n_rows, float rl, float xl);

std::tuple<at::Tensor, at::Tensor, at::Tensor> fused_add_rmsnorm_fwd_torch(const at::Tensor& a, const at::Tensor& b, double eps) {
    auto ac = a.contiguous(), bc = b.contiguous();
    auto s_out = at::empty_like(ac), n_out = at::empty_like(ac);
    uint32_t n_rows = static_cast<uint32_t>(ac.numel() / 1536);
    auto rstd = at::empty({n_rows}, ac.options().dtype(at::kFloat));
    auto stream = c10_npu::getCurrentNPUStream().stream(true);
    fused_add_rmsnorm_fwd_do(48, stream, (uint8_t*)ac.data_ptr(), (uint8_t*)bc.data_ptr(), (uint8_t*)s_out.data_ptr(), (uint8_t*)n_out.data_ptr(), (uint8_t*)rstd.data_ptr(), n_rows, (float)eps);
    return {s_out, n_out, rstd};
}

at::Tensor fused_add_rmsnorm_bwd_torch(const at::Tensor& gsum, const at::Tensor& gnorm, const at::Tensor& ynorm, const at::Tensor& rstd) {
    auto gsc = gsum.contiguous(), gnc = gnorm.contiguous(), ync = ynorm.contiguous(), rc = rstd.contiguous();
    auto gout = at::empty_like(gsc);
    uint32_t n_rows = static_cast<uint32_t>(gsc.numel() / 1536);
    auto stream = c10_npu::getCurrentNPUStream().stream(true);
    fused_add_rmsnorm_bwd_do(48, stream, (uint8_t*)gsc.data_ptr(), (uint8_t*)gnc.data_ptr(), (uint8_t*)ync.data_ptr(), (uint8_t*)rc.data_ptr(), (uint8_t*)gout.data_ptr(), n_rows);
    return gout;
}

std::tuple<at::Tensor, at::Tensor, at::Tensor> fused_resmix_rmsnorm_fwd_torch(const at::Tensor& x, const at::Tensor& x0, double rl, double xl, double eps) {
    auto xc = x.contiguous(), x0c = x0.contiguous();
    auto m_out = at::empty_like(xc), n_out = at::empty_like(xc);
    uint32_t n_rows = static_cast<uint32_t>(xc.numel() / 1536);
    auto rstd = at::empty({n_rows}, xc.options().dtype(at::kFloat));
    auto stream = c10_npu::getCurrentNPUStream().stream(true);
    fused_resmix_rmsnorm_fwd_do(48, stream, (uint8_t*)xc.data_ptr(), (uint8_t*)x0c.data_ptr(), (uint8_t*)m_out.data_ptr(), (uint8_t*)n_out.data_ptr(), (uint8_t*)rstd.data_ptr(), n_rows, (float)rl, (float)xl, (float)eps);
    return {m_out, n_out, rstd};
}

std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor> fused_resmix_rmsnorm_bwd_torch(
    const at::Tensor& gmix, const at::Tensor& gnorm, const at::Tensor& ynorm, const at::Tensor& rstd,
    const at::Tensor& x, const at::Tensor& x0, double rl, double xl) {
    auto gmc = gmix.contiguous(), gnc = gnorm.contiguous(), ync = ynorm.contiguous(), rc = rstd.contiguous();
    auto xc = x.contiguous(), x0c = x0.contiguous();
    auto gx = at::empty_like(xc), gx0 = at::empty_like(x0c);
    auto part = at::empty({48, 16}, gmc.options().dtype(at::kFloat));
    uint32_t n_rows = static_cast<uint32_t>(xc.numel() / 1536);
    auto stream = c10_npu::getCurrentNPUStream().stream(true);
    fused_resmix_rmsnorm_bwd_do(48, stream, (uint8_t*)gmc.data_ptr(), (uint8_t*)gnc.data_ptr(), (uint8_t*)ync.data_ptr(), (uint8_t*)rc.data_ptr(),
                                (uint8_t*)xc.data_ptr(), (uint8_t*)x0c.data_ptr(), (uint8_t*)gx.data_ptr(), (uint8_t*)gx0.data_ptr(), (uint8_t*)part.data_ptr(),
                                n_rows, (float)rl, (float)xl);
    return {gx, gx0, part.select(1, 0).sum(), part.select(1, 1).sum()};
}

extern void fused_ve_gate_fwd_do(uint32_t bd, void* s, uint8_t* v, uint8_t* ve, uint8_t* gr, uint8_t* vo, uint8_t* s2, uint32_t nr);
extern void fused_ve_gate_bwd_do(uint32_t bd, void* s, uint8_t* dv, uint8_t* ve, uint8_t* s2, uint8_t* dve, uint8_t* dgr, uint32_t nr);

std::tuple<at::Tensor, at::Tensor> fused_ve_gate_fwd_torch(const at::Tensor& v, const at::Tensor& ve, const at::Tensor& gr) {
    auto vc = v.contiguous(), vec = ve.contiguous(), grc = gr.contiguous();
    auto vo = at::empty_like(vc);
    auto s2 = at::empty(grc.sizes(), grc.options().dtype(at::kFloat));
    uint32_t nr = static_cast<uint32_t>(grc.numel());
    auto stream = c10_npu::getCurrentNPUStream().stream(true);
    fused_ve_gate_fwd_do(48, stream, (uint8_t*)vc.data_ptr(), (uint8_t*)vec.data_ptr(), (uint8_t*)grc.data_ptr(), (uint8_t*)vo.data_ptr(), (uint8_t*)s2.data_ptr(), nr);
    return {vo, s2};
}

std::tuple<at::Tensor, at::Tensor> fused_ve_gate_bwd_torch(const at::Tensor& dv, const at::Tensor& ve, const at::Tensor& s2) {
    auto dvc = dv.contiguous(), vec = ve.contiguous(), s2c = s2.contiguous();
    auto dve = at::empty_like(vec);
    auto dgr = at::empty(s2c.sizes(), dvc.options());
    uint32_t nr = static_cast<uint32_t>(s2c.numel());
    auto stream = c10_npu::getCurrentNPUStream().stream(true);
    fused_ve_gate_bwd_do(48, stream, (uint8_t*)dvc.data_ptr(), (uint8_t*)vec.data_ptr(), (uint8_t*)s2c.data_ptr(), (uint8_t*)dve.data_ptr(), (uint8_t*)dgr.data_ptr(), nr);
    return {dve, dgr};
}

extern void fused_softcap_ce_fwd_bwd_do(uint32_t bd, void* s, uint8_t* logits, uint8_t* targets, uint8_t* dlogits, uint8_t* losses, uint32_t N, uint32_t V, float cap, float scale_n);
extern void fused_relu2_h_only_fwd_do(uint32_t bd, void* s, uint8_t* x, uint8_t* h, uint64_t el);
extern void fused_add_resmix_rmsnorm_fwd_do(uint32_t, void*, uint8_t*, uint8_t*, uint8_t*, uint8_t*, uint8_t*, uint8_t*, uint8_t*, uint32_t, float, float, float);
void fused_embedding_bwd_accum_do(uint32_t, void*, uint8_t*, uint8_t*, uint8_t*, uint32_t, uint32_t);
void fast_bnsd_to_bsnd_do(uint32_t, void*, uint8_t*, uint8_t*, uint32_t, uint32_t, uint32_t);
void fast_bsnd_to_bnsd_do(uint32_t, void*, uint8_t*, uint8_t*, uint32_t, uint32_t, uint32_t);
void fused_qkv_rope_norm_fwd_bnsd_do(uint32_t, void*, uint8_t*, uint8_t*, uint8_t*, uint8_t*, uint8_t*, uint8_t*, uint8_t*, uint8_t*, uint32_t, uint32_t, uint32_t, float);
void fused_qkv_rope_norm_bwd_bnsd_do(uint32_t, void*, uint8_t*, uint8_t*, uint8_t*, uint8_t*, uint8_t*, uint8_t*, uint8_t*, uint8_t*, uint8_t*, uint8_t*, uint32_t, uint32_t, uint32_t);
void fused_resmix_rmsnorm_bwd_accum_do(uint32_t, void*, uint8_t*, uint8_t*, uint8_t*, uint8_t*, uint8_t*, uint8_t*, uint8_t*, uint8_t*, uint8_t*, uint32_t, float, float);
void fused_relu2_from_h_bwd_do(uint32_t bd, void* s, uint8_t* g, uint8_t* h, uint8_t* gx, uint64_t el);

std::tuple<at::Tensor, at::Tensor> fused_softcap_ce_fwd_bwd_torch(
    const at::Tensor& logits, const at::Tensor& targets, double cap, double scale_n) {
    auto lc = logits.contiguous();
    auto tc = targets.to(at::kInt).contiguous();
    uint32_t N = static_cast<uint32_t>(lc.size(0)), V = static_cast<uint32_t>(lc.size(1));
    auto dl = at::empty_like(lc);
    auto losses = at::empty({48, 8}, lc.options().dtype(at::kFloat));
    auto stream = c10_npu::getCurrentNPUStream().stream(true);
    fused_softcap_ce_fwd_bwd_do(48, stream, (uint8_t*)lc.data_ptr(), (uint8_t*)tc.data_ptr(), (uint8_t*)dl.data_ptr(), (uint8_t*)losses.data_ptr(), N, V, (float)cap, (float)scale_n);
    return {losses.select(1, 0).sum(), dl};
}

at::Tensor fused_relu2_h_only_fwd_torch(const at::Tensor& x) {
    auto xc = x.contiguous();
    auto h = at::empty_like(xc);
    auto stream = c10_npu::getCurrentNPUStream().stream(true);
    fused_relu2_h_only_fwd_do(48, stream, (uint8_t*)xc.data_ptr(), (uint8_t*)h.data_ptr(), (uint64_t)xc.numel());
    return h;
}

at::Tensor fused_relu2_from_h_bwd_torch(const at::Tensor& g, const at::Tensor& h) {
    auto gc = g.contiguous(), hc = h.contiguous();
    auto gx = at::empty_like(gc);
    auto stream = c10_npu::getCurrentNPUStream().stream(true);
    fused_relu2_from_h_bwd_do(48, stream, (uint8_t*)gc.data_ptr(), (uint8_t*)hc.data_ptr(), (uint8_t*)gx.data_ptr(), (uint64_t)gc.numel());
    return gx;
}


std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor> fused_add_resmix_rmsnorm_fwd(
    const at::Tensor& a, const at::Tensor& b, const at::Tensor& x0,
    double rl, double xl, double eps)
{
    auto ac = a.contiguous();
    auto bc = b.contiguous();
    auto x0c = x0.contiguous();
    int64_t n_rows = ac.numel() / 1536;
    auto xnew = at::empty_like(ac);
    auto mix  = at::empty_like(ac);
    auto norm = at::empty_like(ac);
    auto rstd = at::empty({n_rows}, ac.options().dtype(at::kFloat));
    auto stream = c10_npu::getCurrentNPUStream().stream(true);
    fused_add_resmix_rmsnorm_fwd_do(48, stream,
        (uint8_t*)ac.data_ptr(), (uint8_t*)bc.data_ptr(), (uint8_t*)x0c.data_ptr(),
        (uint8_t*)xnew.data_ptr(), (uint8_t*)mix.data_ptr(), (uint8_t*)norm.data_ptr(),
        (uint8_t*)rstd.data_ptr(), (uint32_t)n_rows, (float)rl, (float)xl, (float)eps);
    return {xnew, mix, norm, rstd};
}

void fused_embedding_bwd_accum(const at::Tensor& dy, const at::Tensor& idx_i32, at::Tensor wgrad)
{
    auto dyc = dy.contiguous();
    auto idxc = idx_i32.contiguous();
    int64_t n_rows = dyc.numel() / 1536;
    int64_t V = wgrad.size(0);
    auto stream = c10_npu::getCurrentNPUStream().stream(true);
    fused_embedding_bwd_accum_do(48, stream,
        (uint8_t*)dyc.data_ptr(), (uint8_t*)idxc.data_ptr(), (uint8_t*)wgrad.data_ptr(),
        (uint32_t)n_rows, (uint32_t)V);
}


at::Tensor fast_bnsd_to_bsnd(const at::Tensor& x) {
    auto xc = x.contiguous();
    int64_t B = xc.size(0), H = xc.size(1), T = xc.size(2), D = xc.size(3);
    auto out = at::empty({B, T, H, D}, xc.options());
    auto stream = c10_npu::getCurrentNPUStream().stream(true);
    fast_bnsd_to_bsnd_do(48, stream, (uint8_t*)xc.data_ptr(), (uint8_t*)out.data_ptr(), (uint32_t)B, (uint32_t)T, (uint32_t)H);
    return out;
}
at::Tensor fast_bsnd_to_bnsd(const at::Tensor& x) {
    auto xc = x.contiguous();
    int64_t B = xc.size(0), T = xc.size(1), H = xc.size(2), D = xc.size(3);
    auto out = at::empty({B, H, T, D}, xc.options());
    auto stream = c10_npu::getCurrentNPUStream().stream(true);
    fast_bsnd_to_bnsd_do(48, stream, (uint8_t*)xc.data_ptr(), (uint8_t*)out.data_ptr(), (uint32_t)B, (uint32_t)T, (uint32_t)H);
    return out;
}
std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor> fused_qkv_rope_norm_fwd_bnsd(
    const at::Tensor& qkv, const at::Tensor& cos, const at::Tensor& sin, int64_t H, double eps) {
    auto qkvc = qkv.contiguous();
    auto cosc = cos.contiguous();
    auto sinc = sin.contiguous();
    int64_t B = qkvc.size(0), T = qkvc.size(1), D = 128;
    auto qo = at::empty({B, H, T, D}, qkvc.options());
    auto ko = at::empty({B, H, T, D}, qkvc.options());
    auto vo = at::empty({B, H, T, D}, qkvc.options());
    auto qr = at::empty({B, T, H}, qkvc.options().dtype(at::kFloat));
    auto kr = at::empty({B, T, H}, qkvc.options().dtype(at::kFloat));
    auto stream = c10_npu::getCurrentNPUStream().stream(true);
    fused_qkv_rope_norm_fwd_bnsd_do(48, stream, (uint8_t*)qkvc.data_ptr(), (uint8_t*)cosc.data_ptr(), (uint8_t*)sinc.data_ptr(),
        (uint8_t*)qo.data_ptr(), (uint8_t*)ko.data_ptr(), (uint8_t*)vo.data_ptr(),
        (uint8_t*)qr.data_ptr(), (uint8_t*)kr.data_ptr(), (uint32_t)B, (uint32_t)T, (uint32_t)H, (float)eps);
    return {qo, ko, vo, qr, kr};
}
at::Tensor fused_qkv_rope_norm_bwd_bnsd(
    const at::Tensor& q, const at::Tensor& k,
    const at::Tensor& dq, const at::Tensor& dk, const at::Tensor& dv,
    const at::Tensor& qr, const at::Tensor& kr,
    const at::Tensor& cos, const at::Tensor& sin) {
    auto qc = q.contiguous(), kc = k.contiguous();
    auto dqc = dq.contiguous(), dkc = dk.contiguous(), dvc = dv.contiguous();
    auto qrc = qr.contiguous(), krc = kr.contiguous();
    auto cosc = cos.contiguous(), sinc = sin.contiguous();
    int64_t B = qc.size(0), H = qc.size(1), T = qc.size(2), D = 128;
    auto dqkv = at::empty({B, T, 3 * H * D}, qc.options());
    auto stream = c10_npu::getCurrentNPUStream().stream(true);
    fused_qkv_rope_norm_bwd_bnsd_do(48, stream, (uint8_t*)qc.data_ptr(), (uint8_t*)kc.data_ptr(),
        (uint8_t*)dqc.data_ptr(), (uint8_t*)dkc.data_ptr(), (uint8_t*)dvc.data_ptr(),
        (uint8_t*)qrc.data_ptr(), (uint8_t*)krc.data_ptr(),
        (uint8_t*)cosc.data_ptr(), (uint8_t*)sinc.data_ptr(), (uint8_t*)dqkv.data_ptr(),
        (uint32_t)B, (uint32_t)T, (uint32_t)H);
    return dqkv;
}


std::tuple<at::Tensor, at::Tensor, at::Tensor> fused_resmix_rmsnorm_bwd_accum(
    const at::Tensor& gmix, const at::Tensor& gnorm, const at::Tensor& ynorm,
    const at::Tensor& rstd, const at::Tensor& x, const at::Tensor& x0,
    at::Tensor gx0_accum, double rl, double xl)
{
    auto gmc = gmix.contiguous(), gnc = gnorm.contiguous(), ync = ynorm.contiguous();
    auto rc = rstd.contiguous(), xc = x.contiguous(), x0c = x0.contiguous();
    int64_t n_rows = gmc.numel() / 1536;
    auto gx = at::empty_like(gmc);
    auto part = at::empty({48, 16}, gmc.options().dtype(at::kFloat));
    auto stream = c10_npu::getCurrentNPUStream().stream(true);
    fused_resmix_rmsnorm_bwd_accum_do(48, stream,
        (uint8_t*)gmc.data_ptr(), (uint8_t*)gnc.data_ptr(), (uint8_t*)ync.data_ptr(),
        (uint8_t*)rc.data_ptr(), (uint8_t*)xc.data_ptr(), (uint8_t*)x0c.data_ptr(),
        (uint8_t*)gx.data_ptr(), (uint8_t*)gx0_accum.data_ptr(), (uint8_t*)part.data_ptr(),
        (uint32_t)n_rows, (float)rl, (float)xl);
    return {gx, part.select(1, 0).sum(), part.select(1, 1).sum()};
}

TORCH_LIBRARY(nanochat_ascendc, m) {
    m.def("fused_qkv_rope_norm_fwd(Tensor qkv, Tensor cos, Tensor sin, int H, float eps) -> (Tensor, Tensor, Tensor, Tensor, Tensor)");
    m.def("fused_qkv_rope_norm_bwd(Tensor q_out, Tensor k_out, Tensor dq_in, Tensor dk_in, Tensor dv_in, Tensor q_rstd, Tensor k_rstd, Tensor cos, Tensor sin) -> Tensor");
    m.def("fused_relu2_fwd(Tensor x) -> (Tensor, Tensor)");
    m.def("fused_mul_bf16(Tensor a, Tensor b) -> Tensor");
    m.def("fused_rmsnorm_bwd_1536(Tensor y, Tensor g, Tensor rstd) -> Tensor");
    m.def("fused_softcap_fwd(Tensor x, float cap) -> (Tensor, Tensor)");
    m.def("fused_softcap_bwd(Tensor g, Tensor th, float scale) -> Tensor");
    m.def("fused_resmix_fwd(Tensor x, Tensor x0, float rl, float xl) -> Tensor");
    m.def("fused_resmix_bwd(Tensor g, Tensor x, Tensor x0, float rl, float xl) -> (Tensor, Tensor, Tensor, Tensor)");
    m.def("fused_add_rmsnorm_fwd(Tensor a, Tensor b, float eps) -> (Tensor, Tensor, Tensor)");
    m.def("fused_add_rmsnorm_bwd(Tensor gsum, Tensor gnorm, Tensor ynorm, Tensor rstd) -> Tensor");
    m.def("fused_resmix_rmsnorm_fwd(Tensor x, Tensor x0, float rl, float xl, float eps) -> (Tensor, Tensor, Tensor)");
    m.def("fused_softcap_ce_fwd_bwd(Tensor logits, Tensor targets, float cap, float scale_n) -> (Tensor, Tensor)");
    m.def("fused_relu2_h_only_fwd(Tensor x) -> Tensor");
    m.def("fused_add_resmix_rmsnorm_fwd(Tensor a, Tensor b, Tensor x0, float rl, float xl, float eps) -> (Tensor, Tensor, Tensor, Tensor)");
    m.def("fused_embedding_bwd_accum(Tensor dy, Tensor idx_i32, Tensor(a!) wgrad) -> ()");
    m.def("fast_bnsd_to_bsnd(Tensor x) -> Tensor");
    m.def("fast_bsnd_to_bnsd(Tensor x) -> Tensor");
    m.def("fused_qkv_rope_norm_fwd_bnsd(Tensor qkv, Tensor cos, Tensor sin, int H, float eps) -> (Tensor, Tensor, Tensor, Tensor, Tensor)");
    m.def("fused_qkv_rope_norm_bwd_bnsd(Tensor q, Tensor k, Tensor dq, Tensor dk, Tensor dv, Tensor qr, Tensor kr, Tensor cos, Tensor sin) -> Tensor");
    m.def("fused_resmix_rmsnorm_bwd_accum(Tensor gmix, Tensor gnorm, Tensor ynorm, Tensor rstd, Tensor x, Tensor x0, Tensor(a!) gx0_accum, float rl, float xl) -> (Tensor, Tensor, Tensor)");
    m.def("fused_relu2_from_h_bwd(Tensor g, Tensor h) -> Tensor");
    m.def("fused_ve_gate_fwd(Tensor v, Tensor ve, Tensor gr) -> (Tensor, Tensor)");
    m.def("fused_ve_gate_bwd(Tensor dv, Tensor ve, Tensor s2) -> (Tensor, Tensor)");
    m.def("fused_resmix_rmsnorm_bwd(Tensor gmix, Tensor gnorm, Tensor ynorm, Tensor rstd, Tensor x, Tensor x0, float rl, float xl) -> (Tensor, Tensor, Tensor, Tensor)");
}

TORCH_LIBRARY_IMPL(nanochat_ascendc, PrivateUse1, m) {
    m.impl("fused_qkv_rope_norm_fwd", TORCH_FN(fused_qkv_rope_norm_fwd_torch));
    m.impl("fused_qkv_rope_norm_bwd", TORCH_FN(fused_qkv_rope_norm_bwd_torch));
    m.impl("fused_relu2_fwd", TORCH_FN(fused_relu2_fwd_torch));
    m.impl("fused_mul_bf16", TORCH_FN(fused_mul_bf16_torch));
    m.impl("fused_rmsnorm_bwd_1536", TORCH_FN(fused_rmsnorm_bwd_1536_torch));
    m.impl("fused_softcap_fwd", TORCH_FN(fused_softcap_fwd_torch));
    m.impl("fused_softcap_bwd", TORCH_FN(fused_softcap_bwd_torch));
    m.impl("fused_resmix_fwd", TORCH_FN(fused_resmix_fwd_torch));
    m.impl("fused_resmix_bwd", TORCH_FN(fused_resmix_bwd_torch));
    m.impl("fused_add_rmsnorm_fwd", TORCH_FN(fused_add_rmsnorm_fwd_torch));
    m.impl("fused_add_rmsnorm_bwd", TORCH_FN(fused_add_rmsnorm_bwd_torch));
    m.impl("fused_resmix_rmsnorm_fwd", TORCH_FN(fused_resmix_rmsnorm_fwd_torch));
    m.impl("fused_softcap_ce_fwd_bwd", TORCH_FN(fused_softcap_ce_fwd_bwd_torch));
    m.impl("fused_relu2_h_only_fwd", TORCH_FN(fused_relu2_h_only_fwd_torch));
    m.impl("fused_add_resmix_rmsnorm_fwd", fused_add_resmix_rmsnorm_fwd);
    m.impl("fused_embedding_bwd_accum", fused_embedding_bwd_accum);
    m.impl("fast_bnsd_to_bsnd", fast_bnsd_to_bsnd);
    m.impl("fast_bsnd_to_bnsd", fast_bsnd_to_bnsd);
    m.impl("fused_qkv_rope_norm_fwd_bnsd", fused_qkv_rope_norm_fwd_bnsd);
    m.impl("fused_qkv_rope_norm_bwd_bnsd", fused_qkv_rope_norm_bwd_bnsd);
    m.impl("fused_resmix_rmsnorm_bwd_accum", fused_resmix_rmsnorm_bwd_accum);
    m.impl("fused_relu2_from_h_bwd", TORCH_FN(fused_relu2_from_h_bwd_torch));
    m.impl("fused_ve_gate_fwd", TORCH_FN(fused_ve_gate_fwd_torch));
    m.impl("fused_ve_gate_bwd", TORCH_FN(fused_ve_gate_bwd_torch));
    m.impl("fused_resmix_rmsnorm_bwd", TORCH_FN(fused_resmix_rmsnorm_bwd_torch));
}
