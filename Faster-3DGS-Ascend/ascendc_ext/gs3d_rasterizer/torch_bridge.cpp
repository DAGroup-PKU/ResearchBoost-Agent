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

TORCH_LIBRARY(gs3d_cann, m) {
    m.def("preprocess_fwd(Tensor means3D, Tensor means2D, Tensor sh, Tensor opacities, Tensor scales, Tensor rotations, Tensor viewmatrix, Tensor projmatrix, Tensor campos, int H, int W, int sh_degree, float tan_fovx, float tan_fovy, float scale_modifier) -> (Tensor, Tensor, Tensor, Tensor)");
    m.def("preprocess_bwd(Tensor means3D, Tensor sh, Tensor scales, Tensor rotations, Tensor radii, Tensor grad_g, Tensor viewmatrix, Tensor projmatrix, Tensor campos, int H, int W, int sh_degree, float tan_fovx, float tan_fovy, float scale_modifier) -> (Tensor, Tensor, Tensor, Tensor, Tensor)");
    m.def("bin_expand(Tensor valid_idx_sorted, Tensor rects, Tensor offsets, int total_pairs, int grid_x) -> (Tensor, Tensor, Tensor)");
    m.def("rasterize_fwd(Tensor sorted_params, Tensor active_tiles, Tensor active_ranges, int grid_x, float bg_r, float bg_g, float bg_b) -> (Tensor, Tensor, Tensor)");
    m.def("rasterize_bwd(Tensor sorted_params, Tensor active_tiles, Tensor active_ranges, Tensor final_T, Tensor n_contrib, Tensor dL_dtile_rgb, int grid_x, float bg_r, float bg_g, float bg_b) -> Tensor");
}

TORCH_LIBRARY_IMPL(gs3d_cann, PrivateUse1, m) {
    m.impl("preprocess_fwd", TORCH_FN(gs3d_preprocess_fwd_torch));
    m.impl("preprocess_bwd", TORCH_FN(gs3d_preprocess_bwd_torch));
    m.impl("bin_expand", TORCH_FN(gs3d_bin_expand_torch));
    m.impl("rasterize_fwd", TORCH_FN(gs3d_rasterize_fwd_torch));
    m.impl("rasterize_bwd", TORCH_FN(gs3d_rasterize_bwd_torch));
}
