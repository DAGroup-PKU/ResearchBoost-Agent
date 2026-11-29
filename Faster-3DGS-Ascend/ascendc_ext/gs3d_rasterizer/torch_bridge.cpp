#include <cstdint>
#include <tuple>
#include "acl/acl.h"
#include <torch/extension.h>
#include <torch/library.h>
#include "torch_npu/csrc/core/npu/NPUStream.h"

extern void gs3d_rasterize_fwd_do(
    uint32_t blockDim, void* stream,
    uint8_t* sorted_params, uint8_t* active_tiles, uint8_t* active_ranges,
    uint8_t* out_tile_rgb, uint8_t* out_final_T, uint8_t* out_n_contrib,
    uint32_t num_active, uint32_t grid_x,
    float bg_r, float bg_g, float bg_b);

extern void gs3d_rasterize_bwd_do(
    uint32_t blockDim, void* stream,
    uint8_t* sorted_params, uint8_t* active_tiles, uint8_t* active_ranges,
    uint8_t* final_T, uint8_t* n_contrib, uint8_t* dL_dtile_rgb,
    uint8_t* out_pair_grads,
    uint32_t num_active, uint32_t grid_x,
    float bg_r, float bg_g, float bg_b);

extern void gs3d_bin_expand_do(
    uint32_t blockDim, void* stream,
    uint8_t* valid_idx_sorted, uint8_t* rects, uint8_t* offsets,
    uint8_t* out_keys_f32, uint8_t* out_tile_ids, uint8_t* out_g_ids,
    uint32_t N, uint32_t grid_x);

extern void gs3d_preprocess_fwd_do(
    uint32_t blockDim, void* stream,
    uint8_t* means3D, uint8_t* means2D, uint8_t* sh, uint8_t* opacities,
    uint8_t* scales, uint8_t* rotations,
    uint8_t* viewmatrix, uint8_t* projmatrix, uint8_t* campos,
    uint8_t* out_g_params, uint8_t* out_depths, uint8_t* out_radii, uint8_t* out_rects,
    uint32_t P, uint32_t K, int32_t H, int32_t W, int32_t sh_degree,
    float tan_fovx, float tan_fovy, float scale_modifier);

extern void gs3d_preprocess_bwd_do(
    uint32_t blockDim, void* stream,
    uint8_t* means3D, uint8_t* sh, uint8_t* scales, uint8_t* rotations,
    uint8_t* radii, uint8_t* grad_g,
    uint8_t* viewmatrix, uint8_t* projmatrix, uint8_t* campos,
    uint8_t* out_grad_m3d, uint8_t* out_grad_m2d, uint8_t* out_grad_sc,
    uint8_t* out_grad_rot, uint8_t* out_grad_sh,
    uint32_t P, uint32_t K, int32_t H, int32_t W, int32_t sh_degree,
    float tan_fovx, float tan_fovy, float scale_modifier);


extern void gs3d_ssim_fwd_do(
    uint32_t blockDim, void* stream,
    uint8_t* img1, uint8_t* img2,
    uint8_t* out_partial_sum, uint8_t* out_dm1, uint8_t* out_ds1, uint8_t* out_ds12,
    int32_t C, int32_t H, int32_t W);

extern void gs3d_ssim_bwd_do(
    uint32_t blockDim, void* stream,
    uint8_t* img1, uint8_t* img2,
    uint8_t* dm1, uint8_t* ds1, uint8_t* ds12,
    uint8_t* grad_out, uint8_t* out_grad_img1,
    int32_t C, int32_t H, int32_t W);

extern void gs3d_adam_step6_do(
    uint32_t blockDim, void* stream,
    uint8_t* p0, uint8_t* g0, uint8_t* m0, uint8_t* v0, uint32_t n0, float lr0,
    uint8_t* p1, uint8_t* g1, uint8_t* m1, uint8_t* v1, uint32_t n1, float lr1,
    uint8_t* p2, uint8_t* g2, uint8_t* m2, uint8_t* v2, uint32_t n2, float lr2,
    uint8_t* p3, uint8_t* g3, uint8_t* m3, uint8_t* v3, uint32_t n3, float lr3,
    uint8_t* p4, uint8_t* g4, uint8_t* m4, uint8_t* v4, uint32_t n4, float lr4,
    uint8_t* p5, uint8_t* g5, uint8_t* m5, uint8_t* v5, uint32_t n5, float lr5,
    float beta1, float beta2, float eps,
    float bc1_inv, float bc2_sqrt_inv);


extern void gs3d_tile_hist_do(
    uint32_t blockDim, void* stream,
    uint8_t* d_ord, uint8_t* rects, uint8_t* out_tile_hist,
    uint32_t P, int32_t grid_x, int32_t num_tiles, int32_t num_tiles_al);

extern void gs3d_tile_scan_cores_do(
    uint32_t blockDim, void* stream,
    uint8_t* tile_hist, uint8_t* out_core_off, uint8_t* out_tile_totals,
    int32_t num_cores, int32_t num_tiles_al);

extern void gs3d_tile_scan_final_do(
    void* stream,
    uint8_t* tile_totals, uint8_t* out_ranges, uint8_t* out_tile_base, uint8_t* out_sorted_tiles,
    int32_t num_tiles, int32_t num_tiles_al, int32_t max_pairs);

extern void gs3d_tile_scatter_do(
    uint32_t blockDim, void* stream,
    uint8_t* d_ord, uint8_t* rects, uint8_t* g_params, uint8_t* core_off, uint8_t* tile_base, uint8_t* out_sorted_params,
    uint32_t P, int32_t grid_x, int32_t num_tiles, int32_t num_tiles_al, int32_t max_pairs);

extern void gs3d_expand_tile_keys_do(
    uint32_t blockDim, void* stream,
    uint8_t* d_ord, uint8_t* rects_sorted, uint8_t* offsets,
    uint8_t* out_tile_keys, uint8_t* out_g_ids,
    uint32_t P, int32_t grid_x, int32_t total_pairs);

extern void gs3d_sorted_keys_to_ranges_do(
    uint32_t blockDim, void* stream,
    uint8_t* sorted_keys, uint8_t* out_ranges,
    int32_t total_pairs, int32_t num_tiles);

extern void gs3d_ranges_to_ltf_do(
    void* stream,
    uint8_t* ranges, uint8_t* out_sorted_tiles,
    int32_t num_tiles, int32_t num_tiles_al);

extern void gs3d_rect_touched_scan1_do(
    uint32_t blockDim, void* stream,
    uint8_t* rects_sorted, uint8_t* out_offsets, uint8_t* out_core_totals,
    uint32_t P);

extern void gs3d_scan2_add_do(
    uint32_t blockDim, void* stream,
    uint8_t* offsets, uint8_t* core_totals, uint8_t* out_total_pairs,
    uint32_t P);

extern void gs3d_rasterize_fwd_direct_do(
    uint32_t blockDim, void* stream,
    uint8_t* sorted_params, uint8_t* sorted_tiles, uint8_t* ranges,
    uint8_t* bg, uint8_t* out_img, uint8_t* out_final_T, uint8_t* out_n_contrib,
    uint32_t num_tiles, uint32_t grid_x, int32_t H, int32_t W);

extern void gs3d_rasterize_bwd_direct_do(
    uint32_t blockDim, void* stream,
    uint8_t* sorted_params, uint8_t* sorted_tiles, uint8_t* ranges,
    uint8_t* final_T, uint8_t* n_contrib, uint8_t* grad_img, uint8_t* bg,
    uint8_t* out_grad_g,
    uint32_t num_tiles, uint32_t grid_x, int32_t H, int32_t W);


extern void gs3d_preprocess_fwd_raw_do(
    uint32_t blockDim, void* stream,
    uint8_t* means3D, uint8_t* f_dc, uint8_t* f_rest,
    uint8_t* raw_opac, uint8_t* raw_scales, uint8_t* raw_rots,
    uint8_t* viewmatrix, uint8_t* projmatrix, uint8_t* campos,
    uint8_t* out_g_params, uint8_t* out_depths, uint8_t* out_radii, uint8_t* out_rects,
    uint32_t P, uint32_t K_rest, int32_t H, int32_t W, int32_t sh_degree,
    float tan_fovx, float tan_fovy, float scale_modifier);

extern void gs3d_preprocess_bwd_raw_do(
    uint32_t blockDim, void* stream,
    uint8_t* means3D, uint8_t* f_dc, uint8_t* f_rest,
    uint8_t* raw_opac, uint8_t* raw_scales, uint8_t* raw_rots,
    uint8_t* radii, uint8_t* grad_g,
    uint8_t* viewmatrix, uint8_t* projmatrix, uint8_t* campos,
    uint8_t* out_grad_m3d, uint8_t* out_grad_m2d,
    uint8_t* out_grad_fdc, uint8_t* out_grad_frest,
    uint8_t* out_grad_opac, uint8_t* out_grad_sc, uint8_t* out_grad_rot,
    uint32_t P, uint32_t K_rest, int32_t H, int32_t W, int32_t sh_degree,
    float tan_fovx, float tan_fovy, float scale_modifier);

static inline uint32_t get_block_dim(int64_t n_work) {
    uint32_t bd = 48;
    if (n_work < 48) bd = static_cast<uint32_t>(n_work > 0 ? n_work : 1);
    return bd;
}

std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor> gs3d_preprocess_fwd_torch(
    const at::Tensor& means3D,
    const at::Tensor& means2D,
    const at::Tensor& sh,
    const at::Tensor& opacities,
    const at::Tensor& scales,
    const at::Tensor& rotations,
    const at::Tensor& viewmatrix,
    const at::Tensor& projmatrix,
    const at::Tensor& campos,
    int64_t H, int64_t W, int64_t sh_degree,
    double tan_fovx, double tan_fovy, double scale_modifier)
{
    auto m3d = means3D.contiguous();
    auto m2d = means2D.contiguous();
    auto shc = sh.contiguous();
    auto opc = opacities.contiguous();
    auto scc = scales.contiguous();
    auto rot = rotations.contiguous();
    auto vm  = viewmatrix.contiguous();
    auto pm  = projmatrix.contiguous();
    auto cam = campos.contiguous();

    int64_t P = m3d.size(0);
    int64_t K = shc.size(1);
    auto opts_f = m3d.options().dtype(at::kFloat);
    auto opts_i = m3d.options().dtype(at::kInt);

    at::Tensor g_params = at::empty({P, 16}, opts_f);
    at::Tensor depths   = at::empty({P}, opts_f);
    at::Tensor radii    = at::empty({P}, opts_i);
    at::Tensor rects    = at::empty({P, 4}, opts_i);

    if (P > 0) {
        auto aclStream = c10_npu::getCurrentNPUStream().stream(true);
        uint32_t blockDim = get_block_dim(P);
        gs3d_preprocess_fwd_do(
            blockDim, aclStream,
            reinterpret_cast<uint8_t*>(m3d.data_ptr()),
            reinterpret_cast<uint8_t*>(m2d.data_ptr()),
            reinterpret_cast<uint8_t*>(shc.data_ptr()),
            reinterpret_cast<uint8_t*>(opc.data_ptr()),
            reinterpret_cast<uint8_t*>(scc.data_ptr()),
            reinterpret_cast<uint8_t*>(rot.data_ptr()),
            reinterpret_cast<uint8_t*>(vm.data_ptr()),
            reinterpret_cast<uint8_t*>(pm.data_ptr()),
            reinterpret_cast<uint8_t*>(cam.data_ptr()),
            reinterpret_cast<uint8_t*>(g_params.data_ptr()),
            reinterpret_cast<uint8_t*>(depths.data_ptr()),
            reinterpret_cast<uint8_t*>(radii.data_ptr()),
            reinterpret_cast<uint8_t*>(rects.data_ptr()),
            static_cast<uint32_t>(P), static_cast<uint32_t>(K),
            static_cast<int32_t>(H), static_cast<int32_t>(W), static_cast<int32_t>(sh_degree),
            static_cast<float>(tan_fovx), static_cast<float>(tan_fovy), static_cast<float>(scale_modifier));
    }
    return std::make_tuple(g_params, depths, radii, rects);
}

std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor> gs3d_preprocess_bwd_torch(
    const at::Tensor& means3D,
    const at::Tensor& sh,
    const at::Tensor& scales,
    const at::Tensor& rotations,
    const at::Tensor& radii,
    const at::Tensor& grad_g,
    const at::Tensor& viewmatrix,
    const at::Tensor& projmatrix,
    const at::Tensor& campos,
    int64_t H, int64_t W, int64_t sh_degree,
    double tan_fovx, double tan_fovy, double scale_modifier)
{
    auto m3d = means3D.contiguous();
    auto shc = sh.contiguous();
    auto scc = scales.contiguous();
    auto rot = rotations.contiguous();
    auto rad = radii.contiguous();
    auto gg  = grad_g.contiguous();
    auto vm  = viewmatrix.contiguous();
    auto pm  = projmatrix.contiguous();
    auto cam = campos.contiguous();

    int64_t P = m3d.size(0);
    int64_t K = shc.size(1);
    auto opts_f = m3d.options().dtype(at::kFloat);

    at::Tensor g_m3d = at::empty({P, 3}, opts_f);
    at::Tensor g_m2d = at::empty({P, 3}, opts_f);
    at::Tensor g_sc  = at::empty({P, 3}, opts_f);
    at::Tensor g_rot = at::empty({P, 4}, opts_f);
    at::Tensor g_sh  = at::empty({P, K, 3}, opts_f);

    if (P > 0) {
        auto aclStream = c10_npu::getCurrentNPUStream().stream(true);
        uint32_t blockDim = get_block_dim(P);
        gs3d_preprocess_bwd_do(
            blockDim, aclStream,
            reinterpret_cast<uint8_t*>(m3d.data_ptr()),
            reinterpret_cast<uint8_t*>(shc.data_ptr()),
            reinterpret_cast<uint8_t*>(scc.data_ptr()),
            reinterpret_cast<uint8_t*>(rot.data_ptr()),
            reinterpret_cast<uint8_t*>(rad.data_ptr()),
            reinterpret_cast<uint8_t*>(gg.data_ptr()),
            reinterpret_cast<uint8_t*>(vm.data_ptr()),
            reinterpret_cast<uint8_t*>(pm.data_ptr()),
            reinterpret_cast<uint8_t*>(cam.data_ptr()),
            reinterpret_cast<uint8_t*>(g_m3d.data_ptr()),
            reinterpret_cast<uint8_t*>(g_m2d.data_ptr()),
            reinterpret_cast<uint8_t*>(g_sc.data_ptr()),
            reinterpret_cast<uint8_t*>(g_rot.data_ptr()),
            reinterpret_cast<uint8_t*>(g_sh.data_ptr()),
            static_cast<uint32_t>(P), static_cast<uint32_t>(K),
            static_cast<int32_t>(H), static_cast<int32_t>(W), static_cast<int32_t>(sh_degree),
            static_cast<float>(tan_fovx), static_cast<float>(tan_fovy), static_cast<float>(scale_modifier));
    }
    return std::make_tuple(g_m3d, g_m2d, g_sc, g_rot, g_sh);
}

std::tuple<at::Tensor, at::Tensor, at::Tensor> gs3d_bin_expand_torch(
    const at::Tensor& valid_idx_sorted,
    const at::Tensor& rects,
    const at::Tensor& offsets,
    int64_t total_pairs,
    int64_t grid_x)
{
    auto v = valid_idx_sorted.contiguous();
    auto r = rects.contiguous();
    auto o = offsets.contiguous();
    int64_t N = v.numel();

    auto opts_f = v.options().dtype(at::kFloat);
    auto opts_i = v.options().dtype(at::kInt);
    at::Tensor keys = at::empty({total_pairs}, opts_f);
    at::Tensor tids = at::empty({total_pairs}, opts_i);
    at::Tensor gids = at::empty({total_pairs}, opts_i);

    if (N > 0 && total_pairs > 0) {
        auto aclStream = c10_npu::getCurrentNPUStream().stream(true);
        uint32_t blockDim = get_block_dim(N);
        gs3d_bin_expand_do(
            blockDim, aclStream,
            reinterpret_cast<uint8_t*>(v.data_ptr()),
            reinterpret_cast<uint8_t*>(r.data_ptr()),
            reinterpret_cast<uint8_t*>(o.data_ptr()),
            reinterpret_cast<uint8_t*>(keys.data_ptr()),
            reinterpret_cast<uint8_t*>(tids.data_ptr()),
            reinterpret_cast<uint8_t*>(gids.data_ptr()),
            static_cast<uint32_t>(N),
            static_cast<uint32_t>(grid_x));
    }
    return std::make_tuple(keys, tids, gids);
}

std::tuple<at::Tensor, at::Tensor, at::Tensor> gs3d_rasterize_fwd_torch(
    const at::Tensor& sorted_params,
    const at::Tensor& active_tiles,
    const at::Tensor& active_ranges,
    int64_t grid_x,
    double bg_r, double bg_g, double bg_b)
{
    auto sp = sorted_params.contiguous();
    auto at_t = active_tiles.contiguous();
    auto ar = active_ranges.contiguous();
    int64_t num_active = at_t.numel();

    auto opts_f = sp.options().dtype(at::kFloat);
    auto opts_i = sp.options().dtype(at::kInt);
    at::Tensor out_rgb = at::empty({num_active, 3, 256}, opts_f);
    at::Tensor out_T   = at::empty({num_active, 256}, opts_f);
    at::Tensor out_n   = at::empty({num_active, 256}, opts_i);

    if (num_active > 0) {
        auto aclStream = c10_npu::getCurrentNPUStream().stream(true);
        uint32_t blockDim = get_block_dim(num_active);
        gs3d_rasterize_fwd_do(
            blockDim, aclStream,
            reinterpret_cast<uint8_t*>(sp.data_ptr()),
            reinterpret_cast<uint8_t*>(at_t.data_ptr()),
            reinterpret_cast<uint8_t*>(ar.data_ptr()),
            reinterpret_cast<uint8_t*>(out_rgb.data_ptr()),
            reinterpret_cast<uint8_t*>(out_T.data_ptr()),
            reinterpret_cast<uint8_t*>(out_n.data_ptr()),
            static_cast<uint32_t>(num_active), static_cast<uint32_t>(grid_x),
            static_cast<float>(bg_r), static_cast<float>(bg_g), static_cast<float>(bg_b));
    }
    return std::make_tuple(out_rgb, out_T, out_n);
}

at::Tensor gs3d_rasterize_bwd_torch(
    const at::Tensor& sorted_params,
    const at::Tensor& active_tiles,
    const at::Tensor& active_ranges,
    const at::Tensor& final_T,
    const at::Tensor& n_contrib,
    const at::Tensor& dL_dtile_rgb,
    int64_t grid_x,
    double bg_r, double bg_g, double bg_b)
{
    auto sp = sorted_params.contiguous();
    auto at_t = active_tiles.contiguous();
    auto ar = active_ranges.contiguous();
    auto fT = final_T.contiguous();
    auto nc = n_contrib.contiguous();
    auto dRgb = dL_dtile_rgb.contiguous();
    int64_t num_active = at_t.numel();
    int64_t M = sp.size(0);

    at::Tensor out_pair_grads = at::empty({M, 16}, sp.options().dtype(at::kFloat));
    if (num_active > 0 && M > 0) {
        auto aclStream = c10_npu::getCurrentNPUStream().stream(true);
        uint32_t blockDim = get_block_dim(num_active);
        gs3d_rasterize_bwd_do(
            blockDim, aclStream,
            reinterpret_cast<uint8_t*>(sp.data_ptr()),
            reinterpret_cast<uint8_t*>(at_t.data_ptr()),
            reinterpret_cast<uint8_t*>(ar.data_ptr()),
            reinterpret_cast<uint8_t*>(fT.data_ptr()),
            reinterpret_cast<uint8_t*>(nc.data_ptr()),
            reinterpret_cast<uint8_t*>(dRgb.data_ptr()),
            reinterpret_cast<uint8_t*>(out_pair_grads.data_ptr()),
            static_cast<uint32_t>(num_active), static_cast<uint32_t>(grid_x),
            static_cast<float>(bg_r), static_cast<float>(bg_g), static_cast<float>(bg_b));
    }
    return out_pair_grads;
}


std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor> gs3d_ssim_fwd_torch(
    const at::Tensor& img1,
    const at::Tensor& img2)
{
    auto x = img1.contiguous();
    auto y = img2.contiguous();
    int64_t C = x.size(-3);
    int64_t H = x.size(-2);
    int64_t W = x.size(-1);
    uint32_t blockDim = get_block_dim(C * H);

    auto opts = x.options().dtype(at::kFloat);
    at::Tensor partial_sum = at::zeros({static_cast<int64_t>(blockDim), 8}, opts);
    at::Tensor out_dm1  = at::empty_like(x);
    at::Tensor out_ds1  = at::empty_like(x);
    at::Tensor out_ds12 = at::empty_like(x);

    auto aclStream = c10_npu::getCurrentNPUStream().stream(true);
    gs3d_ssim_fwd_do(
        blockDim, aclStream,
        reinterpret_cast<uint8_t*>(x.data_ptr()),
        reinterpret_cast<uint8_t*>(y.data_ptr()),
        reinterpret_cast<uint8_t*>(partial_sum.data_ptr()),
        reinterpret_cast<uint8_t*>(out_dm1.data_ptr()),
        reinterpret_cast<uint8_t*>(out_ds1.data_ptr()),
        reinterpret_cast<uint8_t*>(out_ds12.data_ptr()),
        static_cast<int32_t>(C), static_cast<int32_t>(H), static_cast<int32_t>(W));
    return std::make_tuple(partial_sum, out_dm1, out_ds1, out_ds12);
}

at::Tensor gs3d_ssim_bwd_torch(
    const at::Tensor& img1,
    const at::Tensor& img2,
    const at::Tensor& dm1,
    const at::Tensor& ds1,
    const at::Tensor& ds12,
    const at::Tensor& grad_out)
{
    auto x = img1.contiguous();
    auto y = img2.contiguous();
    auto d1 = dm1.contiguous();
    auto d2 = ds1.contiguous();
    auto d3 = ds12.contiguous();
    auto go = grad_out.contiguous();
    int64_t C = x.size(-3);
    int64_t H = x.size(-2);
    int64_t W = x.size(-1);
    uint32_t blockDim = get_block_dim(C * H);

    at::Tensor grad_x = at::empty_like(x);
    auto aclStream = c10_npu::getCurrentNPUStream().stream(true);
    gs3d_ssim_bwd_do(
        blockDim, aclStream,
        reinterpret_cast<uint8_t*>(x.data_ptr()),
        reinterpret_cast<uint8_t*>(y.data_ptr()),
        reinterpret_cast<uint8_t*>(d1.data_ptr()),
        reinterpret_cast<uint8_t*>(d2.data_ptr()),
        reinterpret_cast<uint8_t*>(d3.data_ptr()),
        reinterpret_cast<uint8_t*>(go.data_ptr()),
        reinterpret_cast<uint8_t*>(grad_x.data_ptr()),
        static_cast<int32_t>(C), static_cast<int32_t>(H), static_cast<int32_t>(W));
    return grad_x;
}

void gs3d_adam_step6_torch(
    at::Tensor p0, const at::Tensor& g0, at::Tensor m0, at::Tensor v0, double lr0,
    at::Tensor p1, const at::Tensor& g1, at::Tensor m1, at::Tensor v1, double lr1,
    at::Tensor p2, const at::Tensor& g2, at::Tensor m2, at::Tensor v2, double lr2,
    at::Tensor p3, const at::Tensor& g3, at::Tensor m3, at::Tensor v3, double lr3,
    at::Tensor p4, const at::Tensor& g4, at::Tensor m4, at::Tensor v4, double lr4,
    at::Tensor p5, const at::Tensor& g5, at::Tensor m5, at::Tensor v5, double lr5,
    double beta1, double beta2, double eps,
    double bc1_inv, double bc2_sqrt_inv)
{
    auto aclStream = c10_npu::getCurrentNPUStream().stream(true);
    auto ptr = [](const at::Tensor& t) -> uint8_t* {
        return t.numel() > 0 ? reinterpret_cast<uint8_t*>(t.data_ptr()) : nullptr;
    };
    gs3d_adam_step6_do(
        48, aclStream,
        ptr(p0), ptr(g0), ptr(m0), ptr(v0), static_cast<uint32_t>(g0.numel() > 0 ? p0.numel() : 0), static_cast<float>(lr0),
        ptr(p1), ptr(g1), ptr(m1), ptr(v1), static_cast<uint32_t>(g1.numel() > 0 ? p1.numel() : 0), static_cast<float>(lr1),
        ptr(p2), ptr(g2), ptr(m2), ptr(v2), static_cast<uint32_t>(g2.numel() > 0 ? p2.numel() : 0), static_cast<float>(lr2),
        ptr(p3), ptr(g3), ptr(m3), ptr(v3), static_cast<uint32_t>(g3.numel() > 0 ? p3.numel() : 0), static_cast<float>(lr3),
        ptr(p4), ptr(g4), ptr(m4), ptr(v4), static_cast<uint32_t>(g4.numel() > 0 ? p4.numel() : 0), static_cast<float>(lr4),
        ptr(p5), ptr(g5), ptr(m5), ptr(v5), static_cast<uint32_t>(g5.numel() > 0 ? p5.numel() : 0), static_cast<float>(lr5),
        static_cast<float>(beta1), static_cast<float>(beta2), static_cast<float>(eps),
        static_cast<float>(bc1_inv), static_cast<float>(bc2_sqrt_inv));
}


// Combined zero-sync device binning + scan + longest-tile-first + scatter into preallocated sorted_params!
std::tuple<at::Tensor, at::Tensor> gs3d_bin_scatter_torch(
    const at::Tensor& d_ord_i32,
    const at::Tensor& rects,
    const at::Tensor& g_params,
    at::Tensor out_sorted_params,
    int64_t grid_x,
    int64_t grid_y)
{
    auto ord = d_ord_i32.contiguous();
    auto r = rects.contiguous();
    auto gp = g_params.contiguous();
    int64_t P = ord.numel();
    // SAFETY_GUARD_ADDED
    TORCH_CHECK(grid_x > 0 && grid_x <= 256 && grid_y > 0 && grid_y <= 256, "bin_scatter: grid_x/grid_y out of safe bounds (did you pass H,W instead of grid_x,grid_y?): ", grid_x, "x", grid_y);
    int64_t num_tiles = grid_x * grid_y;
    int64_t num_tiles_al = ((num_tiles + 7) / 8) * 8;
    TORCH_CHECK(num_tiles_al <= 12000, "bin_scatter: num_tiles_al exceeds UB safe limit 12000: ", num_tiles_al);
    int64_t max_pairs = out_sorted_params.size(0);
    uint32_t blockDim = get_block_dim(P);
    if (blockDim > 48) blockDim = 48;

    auto i32_opts = ord.options().dtype(at::kInt);
    at::Tensor tile_hist    = at::empty({static_cast<int64_t>(blockDim), num_tiles_al}, i32_opts);
    at::Tensor core_off     = at::empty({static_cast<int64_t>(blockDim), num_tiles_al}, i32_opts);
    at::Tensor ranges       = at::empty({num_tiles_al, 2}, i32_opts);
    at::Tensor sorted_tiles = at::empty({num_tiles_al}, i32_opts);

    if (P > 0 && num_tiles > 0) {
        auto aclStream = c10_npu::getCurrentNPUStream().stream(true);
        gs3d_tile_hist_do(
            blockDim, aclStream,
            reinterpret_cast<uint8_t*>(ord.data_ptr()),
            reinterpret_cast<uint8_t*>(r.data_ptr()),
            reinterpret_cast<uint8_t*>(tile_hist.data_ptr()),
            static_cast<uint32_t>(P), static_cast<int32_t>(grid_x),
            static_cast<int32_t>(num_tiles), static_cast<int32_t>(num_tiles_al));
        at::Tensor tile_totals = at::empty({num_tiles_al}, ord.options().dtype(at::kInt));
        at::Tensor tile_base   = at::empty({num_tiles_al}, ord.options().dtype(at::kInt));
        uint32_t bd_scan = get_block_dim(num_tiles_al / 8);
        gs3d_tile_scan_cores_do(
            bd_scan, aclStream,
            reinterpret_cast<uint8_t*>(tile_hist.data_ptr()),
            reinterpret_cast<uint8_t*>(core_off.data_ptr()),
            reinterpret_cast<uint8_t*>(tile_totals.data_ptr()),
            static_cast<int32_t>(blockDim), static_cast<int32_t>(num_tiles_al));
        gs3d_tile_scan_final_do(
            aclStream,
            reinterpret_cast<uint8_t*>(tile_totals.data_ptr()),
            reinterpret_cast<uint8_t*>(ranges.data_ptr()),
            reinterpret_cast<uint8_t*>(tile_base.data_ptr()),
            reinterpret_cast<uint8_t*>(sorted_tiles.data_ptr()),
            static_cast<int32_t>(num_tiles), static_cast<int32_t>(num_tiles_al),
            static_cast<int32_t>(max_pairs));
        gs3d_tile_scatter_do(
            blockDim, aclStream,
            reinterpret_cast<uint8_t*>(ord.data_ptr()),
            reinterpret_cast<uint8_t*>(r.data_ptr()),
            reinterpret_cast<uint8_t*>(gp.data_ptr()),
            reinterpret_cast<uint8_t*>(core_off.data_ptr()),
            reinterpret_cast<uint8_t*>(tile_base.data_ptr()),
            reinterpret_cast<uint8_t*>(out_sorted_params.data_ptr()),
            static_cast<uint32_t>(P), static_cast<int32_t>(grid_x),
            static_cast<int32_t>(num_tiles), static_cast<int32_t>(num_tiles_al),
            static_cast<int32_t>(max_pairs));
    }
    return std::make_tuple(ranges, sorted_tiles);
}

std::tuple<at::Tensor, at::Tensor, at::Tensor> gs3d_rasterize_fwd_direct_torch(
    const at::Tensor& sorted_params,
    const at::Tensor& sorted_tiles,
    const at::Tensor& ranges,
    const at::Tensor& bg,
    int64_t H,
    int64_t W)
{
    auto sp = sorted_params.contiguous();
    auto st = sorted_tiles.contiguous();
    auto rg = ranges.contiguous();
    auto bg_c = bg.contiguous();
    int64_t grid_x = (W + 15) / 16;
    int64_t grid_y = (H + 15) / 16;
    int64_t num_tiles = grid_x * grid_y;

    auto fopts = sp.options().dtype(at::kFloat);
    auto iopts = st.options().dtype(at::kInt);
    at::Tensor out_img = at::empty({3, H, W}, fopts);
    at::Tensor out_T   = at::empty({num_tiles, 256}, fopts);
    at::Tensor out_n   = at::empty({num_tiles, 256}, iopts);

    if (num_tiles > 0) {
        auto aclStream = c10_npu::getCurrentNPUStream().stream(true);
        uint32_t blockDim = get_block_dim(num_tiles);
        gs3d_rasterize_fwd_direct_do(
            blockDim, aclStream,
            reinterpret_cast<uint8_t*>(sp.data_ptr()),
            reinterpret_cast<uint8_t*>(st.data_ptr()),
            reinterpret_cast<uint8_t*>(rg.data_ptr()),
            reinterpret_cast<uint8_t*>(bg_c.data_ptr()),
            reinterpret_cast<uint8_t*>(out_img.data_ptr()),
            reinterpret_cast<uint8_t*>(out_T.data_ptr()),
            reinterpret_cast<uint8_t*>(out_n.data_ptr()),
            static_cast<uint32_t>(num_tiles), static_cast<uint32_t>(grid_x),
            static_cast<int32_t>(H), static_cast<int32_t>(W));
    }
    return std::make_tuple(out_img, out_T, out_n);
}

at::Tensor gs3d_rasterize_bwd_direct_torch(
    const at::Tensor& sorted_params,
    const at::Tensor& sorted_tiles,
    const at::Tensor& ranges,
    const at::Tensor& final_T,
    const at::Tensor& n_contrib,
    const at::Tensor& grad_img,
    const at::Tensor& bg,
    int64_t P,
    int64_t H,
    int64_t W)
{
    auto sp = sorted_params.contiguous();
    auto st = sorted_tiles.contiguous();
    auto rg = ranges.contiguous();
    auto fT = final_T.contiguous();
    auto nc = n_contrib.contiguous();
    auto gi = grad_img.contiguous();
    auto bg_c = bg.contiguous();
    int64_t grid_x = (W + 15) / 16;
    int64_t grid_y = (H + 15) / 16;
    int64_t num_tiles = grid_x * grid_y;

    at::Tensor out_grad_g = at::zeros({P, 16}, sp.options().dtype(at::kFloat));
    if (num_tiles > 0 && P > 0) {
        auto aclStream = c10_npu::getCurrentNPUStream().stream(true);
        uint32_t blockDim = get_block_dim(num_tiles);
        gs3d_rasterize_bwd_direct_do(
            blockDim, aclStream,
            reinterpret_cast<uint8_t*>(sp.data_ptr()),
            reinterpret_cast<uint8_t*>(st.data_ptr()),
            reinterpret_cast<uint8_t*>(rg.data_ptr()),
            reinterpret_cast<uint8_t*>(fT.data_ptr()),
            reinterpret_cast<uint8_t*>(nc.data_ptr()),
            reinterpret_cast<uint8_t*>(gi.data_ptr()),
            reinterpret_cast<uint8_t*>(bg_c.data_ptr()),
            reinterpret_cast<uint8_t*>(out_grad_g.data_ptr()),
            static_cast<uint32_t>(num_tiles), static_cast<uint32_t>(grid_x),
            static_cast<int32_t>(H), static_cast<int32_t>(W));
    }
    return out_grad_g;
}


std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor> gs3d_preprocess_fwd_raw_torch(
    const at::Tensor& means3D,
    const at::Tensor& f_dc,
    const at::Tensor& f_rest,
    const at::Tensor& raw_opac,
    const at::Tensor& raw_scales,
    const at::Tensor& raw_rots,
    const at::Tensor& viewmatrix,
    const at::Tensor& projmatrix,
    const at::Tensor& campos,
    int64_t H, int64_t W, int64_t sh_degree,
    double tan_fovx, double tan_fovy, double scale_modifier)
{
    auto m3d = means3D.contiguous();
    auto fdc = f_dc.contiguous();
    auto fr  = f_rest.contiguous();
    auto op  = raw_opac.contiguous();
    auto sc  = raw_scales.contiguous();
    auto rot = raw_rots.contiguous();
    auto vm  = viewmatrix.contiguous();
    auto pm  = projmatrix.contiguous();
    auto cam = campos.contiguous();

    int64_t P = m3d.size(0);
    int64_t K_rest = fr.size(1);
    TORCH_CHECK(K_rest <= 15, "preprocess_fwd_raw: K_rest exceeds UB limit 15: ", K_rest);
    auto fopts = m3d.options().dtype(at::kFloat);
    auto iopts = m3d.options().dtype(at::kInt);

    at::Tensor out_gp   = at::empty({P, 16}, fopts);
    at::Tensor out_dep  = at::empty({P}, fopts);
    at::Tensor out_rad  = at::empty({P}, iopts);
    at::Tensor out_rect = at::empty({P, 4}, iopts);

    if (P > 0) {
        auto aclStream = c10_npu::getCurrentNPUStream().stream(true);
        uint32_t blockDim = get_block_dim(P);
        gs3d_preprocess_fwd_raw_do(
            blockDim, aclStream,
            reinterpret_cast<uint8_t*>(m3d.data_ptr()),
            reinterpret_cast<uint8_t*>(fdc.data_ptr()),
            reinterpret_cast<uint8_t*>(fr.data_ptr()),
            reinterpret_cast<uint8_t*>(op.data_ptr()),
            reinterpret_cast<uint8_t*>(sc.data_ptr()),
            reinterpret_cast<uint8_t*>(rot.data_ptr()),
            reinterpret_cast<uint8_t*>(vm.data_ptr()),
            reinterpret_cast<uint8_t*>(pm.data_ptr()),
            reinterpret_cast<uint8_t*>(cam.data_ptr()),
            reinterpret_cast<uint8_t*>(out_gp.data_ptr()),
            reinterpret_cast<uint8_t*>(out_dep.data_ptr()),
            reinterpret_cast<uint8_t*>(out_rad.data_ptr()),
            reinterpret_cast<uint8_t*>(out_rect.data_ptr()),
            static_cast<uint32_t>(P), static_cast<uint32_t>(K_rest),
            static_cast<int32_t>(H), static_cast<int32_t>(W), static_cast<int32_t>(sh_degree),
            static_cast<float>(tan_fovx), static_cast<float>(tan_fovy), static_cast<float>(scale_modifier));
    }
    return std::make_tuple(out_gp, out_dep, out_rad, out_rect);
}

// Single-call C++ Fused bin_scatter + rasterize_fwd_direct (4 Ascend C kernels on 1 stream!)
std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor> gs3d_bin_and_rasterize_fwd_torch(
    const at::Tensor& d_ord_i32,
    const at::Tensor& rects,
    const at::Tensor& g_params,
    const at::Tensor& bg,
    int64_t H,
    int64_t W)
{
    auto ord  = d_ord_i32.contiguous();
    auto r    = rects.contiguous();
    auto gp   = g_params.contiguous();
    auto bg_c = bg.contiguous();
    int64_t P = ord.numel();
    int64_t grid_x = (W + 15) / 16;
    int64_t grid_y = (H + 15) / 16;
    TORCH_CHECK(H > 0 && W > 0 && H <= 4096 && W <= 4096, "bin_and_rasterize_fwd: H/W out of bounds: ", H, "x", W);
    int64_t num_tiles = grid_x * grid_y;
    int64_t num_tiles_al = ((num_tiles + 7) / 8) * 8;
    TORCH_CHECK(num_tiles_al <= 9600, "bin_and_rasterize_fwd: num_tiles_al exceeds UB safe limit 9600: ", num_tiles_al);
    int64_t max_pairs = P * 32;
    if (max_pairs < 4194304) max_pairs = 4194304;
    if (max_pairs > 64000000) max_pairs = 64000000;

    uint32_t bd_p = get_block_dim(P);
    if (bd_p > 48) bd_p = 48;
    uint32_t bd_t = get_block_dim(num_tiles);

    auto fopts = gp.options().dtype(at::kFloat);
    auto iopts = ord.options().dtype(at::kInt);

    at::Tensor ranges        = at::zeros({num_tiles_al, 2}, iopts);
    at::Tensor sorted_tiles  = at::empty({num_tiles_al}, iopts);
    at::Tensor sorted_params;
    at::Tensor out_img       = at::empty({3, H, W}, fopts);
    at::Tensor out_T         = at::empty({num_tiles, 256}, fopts);
    at::Tensor out_n         = at::empty({num_tiles, 256}, iopts);

    if (P > 0 && num_tiles > 0) {
        auto aclStream = c10_npu::getCurrentNPUStream().stream(true);

        // Round 21b: 48-Core Fused Rect-Touched + 2-Pass Prefix Sum (0.05ms vs 9.25ms AiCpu cumsum!)
        at::Tensor rects_s     = at::index_select(r, 0, ord).contiguous();
        at::Tensor offsets     = at::empty({P}, iopts);
        at::Tensor core_totals = at::empty({static_cast<int64_t>(bd_p)}, iopts);
        at::Tensor tot_pairs_t = at::empty({1}, iopts);
        aclStream = c10_npu::getCurrentNPUStream().stream(true);
        gs3d_rect_touched_scan1_do(
            bd_p, aclStream,
            reinterpret_cast<uint8_t*>(rects_s.data_ptr()),
            reinterpret_cast<uint8_t*>(offsets.data_ptr()),
            reinterpret_cast<uint8_t*>(core_totals.data_ptr()),
            static_cast<uint32_t>(P));
        gs3d_scan2_add_do(
            bd_p, aclStream,
            reinterpret_cast<uint8_t*>(offsets.data_ptr()),
            reinterpret_cast<uint8_t*>(core_totals.data_ptr()),
            reinterpret_cast<uint8_t*>(tot_pairs_t.data_ptr()),
            static_cast<uint32_t>(P));
        int64_t total_pairs = tot_pairs_t.item<int64_t>();
        if (total_pairs < 0) total_pairs = 0;
        if (total_pairs > max_pairs) total_pairs = max_pairs;

        if (total_pairs > 0) {
            at::Tensor raw_tile_keys = at::empty({total_pairs}, fopts);
            at::Tensor raw_g_ids     = at::empty({total_pairs}, iopts);
            aclStream = c10_npu::getCurrentNPUStream().stream(true);
            gs3d_expand_tile_keys_do(
                bd_p, aclStream,
                reinterpret_cast<uint8_t*>(ord.data_ptr()),
                reinterpret_cast<uint8_t*>(rects_s.data_ptr()),
                reinterpret_cast<uint8_t*>(offsets.data_ptr()),
                reinterpret_cast<uint8_t*>(raw_tile_keys.data_ptr()),
                reinterpret_cast<uint8_t*>(raw_g_ids.data_ptr()),
                static_cast<uint32_t>(P), static_cast<int32_t>(grid_x),
                static_cast<int32_t>(total_pairs));

            auto sort_res = at::sort(raw_tile_keys, /*stable=*/true, /*dim=*/0, /*descending=*/false);
            at::Tensor sorted_keys  = std::get<0>(sort_res).contiguous();
            at::Tensor perm_i32     = std::get<1>(sort_res).to(at::kInt).contiguous();
            at::Tensor sorted_g_ids = at::index_select(raw_g_ids, 0, perm_i32).contiguous();
            sorted_params           = at::index_select(gp, 0, sorted_g_ids).contiguous();

            uint32_t bd_k = get_block_dim(total_pairs);
            if (bd_k > 48) bd_k = 48;
            aclStream = c10_npu::getCurrentNPUStream().stream(true);
            gs3d_sorted_keys_to_ranges_do(
                bd_k, aclStream,
                reinterpret_cast<uint8_t*>(sorted_keys.data_ptr()),
                reinterpret_cast<uint8_t*>(ranges.data_ptr()),
                static_cast<int32_t>(total_pairs), static_cast<int32_t>(num_tiles));

            gs3d_ranges_to_ltf_do(
                aclStream,
                reinterpret_cast<uint8_t*>(ranges.data_ptr()),
                reinterpret_cast<uint8_t*>(sorted_tiles.data_ptr()),
                static_cast<int32_t>(num_tiles), static_cast<int32_t>(num_tiles_al));
        } else {
            sorted_params = at::empty({0, 16}, fopts);
            sorted_tiles  = at::arange(0, num_tiles_al, iopts);
        }

        gs3d_rasterize_fwd_direct_do(
            bd_t, aclStream,
            reinterpret_cast<uint8_t*>(sorted_params.data_ptr()),
            reinterpret_cast<uint8_t*>(sorted_tiles.data_ptr()),
            reinterpret_cast<uint8_t*>(ranges.data_ptr()),
            reinterpret_cast<uint8_t*>(bg_c.data_ptr()),
            reinterpret_cast<uint8_t*>(out_img.data_ptr()),
            reinterpret_cast<uint8_t*>(out_T.data_ptr()),
            reinterpret_cast<uint8_t*>(out_n.data_ptr()),
            static_cast<uint32_t>(num_tiles), static_cast<uint32_t>(grid_x),
            static_cast<int32_t>(H), static_cast<int32_t>(W));
    } else {
        sorted_params = at::empty({0, 16}, fopts);
        sorted_tiles  = at::arange(0, num_tiles_al, iopts);
    }
    return std::make_tuple(out_img, out_T, out_n, sorted_params, sorted_tiles, ranges);
}

// Single-call C++ Fused rasterize_bwd_direct + preprocess_bwd_raw!
std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor> gs3d_rasterize_and_preprocess_bwd_raw_torch(
    const at::Tensor& means3D,
    const at::Tensor& f_dc,
    const at::Tensor& f_rest,
    const at::Tensor& raw_opac,
    const at::Tensor& raw_scales,
    const at::Tensor& raw_rots,
    const at::Tensor& radii,
    const at::Tensor& viewmatrix,
    const at::Tensor& projmatrix,
    const at::Tensor& campos,
    const at::Tensor& bg,
    const at::Tensor& sorted_params,
    const at::Tensor& sorted_tiles,
    const at::Tensor& ranges,
    const at::Tensor& final_T,
    const at::Tensor& n_contrib,
    const at::Tensor& grad_img,
    int64_t H, int64_t W, int64_t sh_degree,
    double tan_fovx, double tan_fovy, double scale_modifier)
{
    auto m3d  = means3D.contiguous();
    auto fdc  = f_dc.contiguous();
    auto fr   = f_rest.contiguous();
    auto op   = raw_opac.contiguous();
    auto sc   = raw_scales.contiguous();
    auto rot  = raw_rots.contiguous();
    auto rad  = radii.contiguous();
    auto vm   = viewmatrix.contiguous();
    auto pm   = projmatrix.contiguous();
    auto cam  = campos.contiguous();
    auto bg_c = bg.contiguous();
    auto sp   = sorted_params.contiguous();
    auto st   = sorted_tiles.contiguous();
    auto rg   = ranges.contiguous();
    auto fT   = final_T.contiguous();
    auto nc   = n_contrib.contiguous();
    auto gi   = grad_img.contiguous();

    int64_t P = m3d.size(0);
    int64_t K_rest = fr.size(1);
    int64_t grid_x = (W + 15) / 16;
    int64_t grid_y = (H + 15) / 16;
    int64_t num_tiles = grid_x * grid_y;

    auto fopts = m3d.options().dtype(at::kFloat);
    at::Tensor grad_g   = at::zeros({P, 16}, fopts);
    at::Tensor g_m3d    = at::empty({P, 3}, fopts);
    at::Tensor g_m2d    = at::empty({P, 3}, fopts);
    at::Tensor g_fdc    = at::empty({P, 1, 3}, fopts);
    at::Tensor g_frest  = at::empty({P, K_rest, 3}, fopts);
    at::Tensor g_opac   = at::empty({P, 1}, fopts);
    at::Tensor g_sc     = at::empty({P, 3}, fopts);
    at::Tensor g_rot    = at::empty({P, 4}, fopts);

    if (P > 0 && num_tiles > 0) {
        auto aclStream = c10_npu::getCurrentNPUStream().stream(true);
        gs3d_rasterize_bwd_direct_do(
            get_block_dim(num_tiles), aclStream,
            reinterpret_cast<uint8_t*>(sp.data_ptr()),
            reinterpret_cast<uint8_t*>(st.data_ptr()),
            reinterpret_cast<uint8_t*>(rg.data_ptr()),
            reinterpret_cast<uint8_t*>(fT.data_ptr()),
            reinterpret_cast<uint8_t*>(nc.data_ptr()),
            reinterpret_cast<uint8_t*>(gi.data_ptr()),
            reinterpret_cast<uint8_t*>(bg_c.data_ptr()),
            reinterpret_cast<uint8_t*>(grad_g.data_ptr()),
            static_cast<uint32_t>(num_tiles), static_cast<uint32_t>(grid_x),
            static_cast<int32_t>(H), static_cast<int32_t>(W));
        gs3d_preprocess_bwd_raw_do(
            get_block_dim(P), aclStream,
            reinterpret_cast<uint8_t*>(m3d.data_ptr()),
            reinterpret_cast<uint8_t*>(fdc.data_ptr()),
            reinterpret_cast<uint8_t*>(fr.data_ptr()),
            reinterpret_cast<uint8_t*>(op.data_ptr()),
            reinterpret_cast<uint8_t*>(sc.data_ptr()),
            reinterpret_cast<uint8_t*>(rot.data_ptr()),
            reinterpret_cast<uint8_t*>(rad.data_ptr()),
            reinterpret_cast<uint8_t*>(grad_g.data_ptr()),
            reinterpret_cast<uint8_t*>(vm.data_ptr()),
            reinterpret_cast<uint8_t*>(pm.data_ptr()),
            reinterpret_cast<uint8_t*>(cam.data_ptr()),
            reinterpret_cast<uint8_t*>(g_m3d.data_ptr()),
            reinterpret_cast<uint8_t*>(g_m2d.data_ptr()),
            reinterpret_cast<uint8_t*>(g_fdc.data_ptr()),
            reinterpret_cast<uint8_t*>(g_frest.data_ptr()),
            reinterpret_cast<uint8_t*>(g_opac.data_ptr()),
            reinterpret_cast<uint8_t*>(g_sc.data_ptr()),
            reinterpret_cast<uint8_t*>(g_rot.data_ptr()),
            static_cast<uint32_t>(P), static_cast<uint32_t>(K_rest),
            static_cast<int32_t>(H), static_cast<int32_t>(W), static_cast<int32_t>(sh_degree),
            static_cast<float>(tan_fovx), static_cast<float>(tan_fovy), static_cast<float>(scale_modifier));
    }
    return std::make_tuple(g_m3d, g_m2d, g_fdc, g_frest, g_opac, g_sc, g_rot);
}

TORCH_LIBRARY(gs3d_cann, m) {
    m.def("preprocess_fwd(Tensor means3D, Tensor means2D, Tensor sh, Tensor opacities, Tensor scales, Tensor rotations, Tensor viewmatrix, Tensor projmatrix, Tensor campos, int H, int W, int sh_degree, float tan_fovx, float tan_fovy, float scale_modifier) -> (Tensor, Tensor, Tensor, Tensor)");
    m.def("preprocess_bwd(Tensor means3D, Tensor sh, Tensor scales, Tensor rotations, Tensor radii, Tensor grad_g, Tensor viewmatrix, Tensor projmatrix, Tensor campos, int H, int W, int sh_degree, float tan_fovx, float tan_fovy, float scale_modifier) -> (Tensor, Tensor, Tensor, Tensor, Tensor)");
    m.def("preprocess_fwd_raw(Tensor means3D, Tensor f_dc, Tensor f_rest, Tensor raw_opac, Tensor raw_scales, Tensor raw_rots, Tensor viewmatrix, Tensor projmatrix, Tensor campos, int H, int W, int sh_degree, float tan_fovx, float tan_fovy, float scale_modifier) -> (Tensor, Tensor, Tensor, Tensor)");
    m.def("bin_expand(Tensor valid_idx_sorted, Tensor rects, Tensor offsets, int total_pairs, int grid_x) -> (Tensor, Tensor, Tensor)");
    m.def("bin_scatter(Tensor d_ord_i32, Tensor rects, Tensor g_params, Tensor(a!) out_sorted_params, int grid_x, int grid_y) -> (Tensor, Tensor)");
    m.def("bin_and_rasterize_fwd(Tensor d_ord_i32, Tensor rects, Tensor g_params, Tensor bg, int H, int W) -> (Tensor, Tensor, Tensor, Tensor, Tensor, Tensor)");
    m.def("rasterize_fwd(Tensor sorted_params, Tensor active_tiles, Tensor active_ranges, int grid_x, float bg_r, float bg_g, float bg_b) -> (Tensor, Tensor, Tensor)");
    m.def("rasterize_fwd_direct(Tensor sorted_params, Tensor sorted_tiles, Tensor ranges, Tensor bg, int H, int W) -> (Tensor, Tensor, Tensor)");
    m.def("rasterize_bwd(Tensor sorted_params, Tensor active_tiles, Tensor active_ranges, Tensor final_T, Tensor n_contrib, Tensor dL_dtile_rgb, int grid_x, float bg_r, float bg_g, float bg_b) -> Tensor");
    m.def("rasterize_bwd_direct(Tensor sorted_params, Tensor sorted_tiles, Tensor ranges, Tensor final_T, Tensor n_contrib, Tensor grad_img, Tensor bg, int P, int H, int W) -> Tensor");
    m.def("rasterize_and_preprocess_bwd_raw(Tensor means3D, Tensor f_dc, Tensor f_rest, Tensor raw_opac, Tensor raw_scales, Tensor raw_rots, Tensor radii, Tensor viewmatrix, Tensor projmatrix, Tensor campos, Tensor bg, Tensor sorted_params, Tensor sorted_tiles, Tensor ranges, Tensor final_T, Tensor n_contrib, Tensor grad_img, int H, int W, int sh_degree, float tan_fovx, float tan_fovy, float scale_modifier) -> (Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor)");
    m.def("ssim_fwd(Tensor img1, Tensor img2) -> (Tensor, Tensor, Tensor, Tensor)");
    m.def("ssim_bwd(Tensor img1, Tensor img2, Tensor dm1, Tensor ds1, Tensor ds12, Tensor grad_out) -> Tensor");
    m.def("adam_step6(Tensor(a!) p0, Tensor g0, Tensor(b!) m0, Tensor(c!) v0, float lr0, Tensor(d!) p1, Tensor g1, Tensor(e!) m1, Tensor(f!) v1, float lr1, Tensor(g!) p2, Tensor g2, Tensor(h!) m2, Tensor(i!) v2, float lr2, Tensor(j!) p3, Tensor g3, Tensor(k!) m3, Tensor(l!) v3, float lr3, Tensor(m!) p4, Tensor g4, Tensor(n!) m4, Tensor(o!) v4, float lr4, Tensor(p!) p5, Tensor g5, Tensor(q!) m5, Tensor(r!) v5, float lr5, float beta1, float beta2, float eps, float bc1_inv, float bc2_sqrt_inv) -> ()");
}

TORCH_LIBRARY_IMPL(gs3d_cann, PrivateUse1, m) {
    m.impl("preprocess_fwd", TORCH_FN(gs3d_preprocess_fwd_torch));
    m.impl("preprocess_bwd", TORCH_FN(gs3d_preprocess_bwd_torch));
    m.impl("preprocess_fwd_raw", TORCH_FN(gs3d_preprocess_fwd_raw_torch));
    m.impl("bin_expand", TORCH_FN(gs3d_bin_expand_torch));
    m.impl("bin_scatter", TORCH_FN(gs3d_bin_scatter_torch));
    m.impl("bin_and_rasterize_fwd", TORCH_FN(gs3d_bin_and_rasterize_fwd_torch));
    m.impl("rasterize_fwd", TORCH_FN(gs3d_rasterize_fwd_torch));
    m.impl("rasterize_fwd_direct", TORCH_FN(gs3d_rasterize_fwd_direct_torch));
    m.impl("rasterize_bwd", TORCH_FN(gs3d_rasterize_bwd_torch));
    m.impl("rasterize_bwd_direct", TORCH_FN(gs3d_rasterize_bwd_direct_torch));
    m.impl("rasterize_and_preprocess_bwd_raw", TORCH_FN(gs3d_rasterize_and_preprocess_bwd_raw_torch));
    m.impl("ssim_fwd", TORCH_FN(gs3d_ssim_fwd_torch));
    m.impl("ssim_bwd", TORCH_FN(gs3d_ssim_bwd_torch));
    m.impl("adam_step6", TORCH_FN(gs3d_adam_step6_torch));
}
