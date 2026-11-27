"""
Ascend C / CANN Accelerated 3D Gaussian Splatting Differentiable Rasterizer (Round 4).
Full pipeline (preprocess fwd/bwd, tile-pair expansion, tile rasterization fwd/bwd)
runs as custom CANN / Ascend C kernels compiled for Ascend 910C (Ascend910_9382)
via TORCH_LIBRARY (libgs3d_cann_ops.so).
"""
import os
from typing import NamedTuple
import torch
import torch.nn as nn
import torch_npu

_LIB_PATH = os.environ.get(
    "GS3D_CANN_LIB",
    "./ascendc_ext/gs3d_rasterizer/build/libgs3d_cann_ops.so",
)
_LIB_LOADED = False

def _ensure_lib():
    global _LIB_LOADED
    if not _LIB_LOADED:
        torch.ops.load_library(_LIB_PATH)
        _LIB_LOADED = True


class GaussianRasterizationSettings(NamedTuple):
    image_height: int
    image_width: int
    tanfovx: float
    tanfovy: float
    bg: torch.Tensor
    scale_modifier: float
    viewmatrix: torch.Tensor
    projmatrix: torch.Tensor
    sh_degree: int
    campos: torch.Tensor
    prefiltered: bool
    debug: bool
    antialiasing: bool = False


def bin_and_sort_tiles_from_rects(depths, radii, rects, H: int, W: int):
    _ensure_lib()
    device = depths.device
    grid_x = (W + 15) // 16
    grid_y = (H + 15) // 16
    num_tiles = grid_x * grid_y

    valid_idx = torch.nonzero(radii > 0, as_tuple=False).squeeze(-1)
    if valid_idx.numel() == 0:
        return (
            torch.zeros((num_tiles, 2), device=device, dtype=torch.int32),
            torch.empty((0,), device=device, dtype=torch.int32),
        )

    d_vis = depths.index_select(0, valid_idx)
    _, d_ord = torch.sort(d_vis)
    v_sorted = valid_idx.index_select(0, d_ord).to(torch.int32)

    r_sorted = rects.index_select(0, v_sorted).contiguous()
    counts = (r_sorted[:, 1] - r_sorted[:, 0]) * (r_sorted[:, 3] - r_sorted[:, 2])
    ends_g = torch.cumsum(counts, dim=0, dtype=torch.int32)
    total_pairs = int(ends_g[-1].item())
    if total_pairs == 0:
        return (
            torch.zeros((num_tiles, 2), device=device, dtype=torch.int32),
            torch.empty((0,), device=device, dtype=torch.int32),
        )
    offsets = ends_g - counts

    keys_f32, tile_ids, g_ids = torch.ops.gs3d_cann.bin_expand(
        v_sorted, r_sorted, offsets, total_pairs, grid_x
    )

    _, order = torch.sort(keys_f32)
    sorted_tiles = tile_ids.index_select(0, order)
    point_list = g_ids.index_select(0, order)

    tile_counts = torch.bincount(sorted_tiles, minlength=num_tiles)
    ends = torch.cumsum(tile_counts, dim=0, dtype=torch.int32)
    starts = ends - tile_counts.to(torch.int32)
    ranges = torch.stack([starts, ends], dim=-1)
    return ranges, point_list


class _AscendCFusedRasterize(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        means3D,
        means2D,
        sh,
        opacities,
        scales,
        rotations,
        viewmatrix,
        projmatrix,
        campos,
        bg,
        H: int,
        W: int,
        tan_fovx: float,
        tan_fovy: float,
        scale_modifier: float,
        sh_degree: int,
    ):
        _ensure_lib()
        device = means3D.device
        P = means3D.shape[0]
        grid_x = (W + 15) // 16
        grid_y = (H + 15) // 16
        num_tiles = grid_x * grid_y

        opac_1d = opacities.squeeze(-1).contiguous()
        vm = viewmatrix.to(device=device, dtype=torch.float32).contiguous()
        pm = projmatrix.to(device=device, dtype=torch.float32).contiguous()
        cam = campos.to(device=device, dtype=torch.float32).contiguous()

        g_params, depths, radii, rects = torch.ops.gs3d_cann.preprocess_fwd(
            means3D, means2D, sh, opac_1d, scales, rotations,
            vm, pm, cam, H, W, sh_degree, tan_fovx, tan_fovy, scale_modifier
        )
        ctx.mark_non_differentiable(radii)

        bg_list = bg.detach().cpu().tolist()
        bg_r, bg_g, bg_b = float(bg_list[0]), float(bg_list[1]), float(bg_list[2])

        ranges, point_list = bin_and_sort_tiles_from_rects(depths, radii, rects, H, W)
        if point_list.numel() == 0:
            ctx.empty = True
            ctx.P = P
            ctx.sh_shape = sh.shape
            return bg.view(3, 1, 1).expand(3, H, W).contiguous(), radii

        counts = ranges[:, 1] - ranges[:, 0]
        active_tiles = torch.nonzero(counts > 0, as_tuple=False).squeeze(-1).to(torch.int32)
        if active_tiles.numel() == 0:
            ctx.empty = True
            ctx.P = P
            ctx.sh_shape = sh.shape
            return bg.view(3, 1, 1).expand(3, H, W).contiguous(), radii

        active_ranges = ranges[active_tiles].contiguous()
        sorted_params = g_params.index_select(0, point_list).contiguous()

        out_tile_rgb, final_T, n_contrib = torch.ops.gs3d_cann.rasterize_fwd(
            sorted_params, active_tiles, active_ranges, grid_x, bg_r, bg_g, bg_b
        )

        full_tiles = bg.view(1, 3, 1).expand(num_tiles, 3, 256).clone()
        full_tiles[active_tiles] = out_tile_rgb
        img = (
            full_tiles.view(grid_y, grid_x, 3, 16, 16)
            .permute(2, 0, 3, 1, 4)
            .reshape(3, grid_y * 16, grid_x * 16)[:, :H, :W]
            .contiguous()
        )

        ctx.empty = False
        ctx.P = P
        ctx.H = H
        ctx.W = W
        ctx.grid_x = grid_x
        ctx.grid_y = grid_y
        ctx.bg_rgb = (bg_r, bg_g, bg_b)
        ctx.cam_meta = (tan_fovx, tan_fovy, scale_modifier, sh_degree)
        ctx.save_for_backward(
            means3D, sh, scales, rotations, radii,
            vm, pm, cam,
            sorted_params, active_tiles, active_ranges, final_T, n_contrib, point_list
        )
        return img, radii

    @staticmethod
    def backward(ctx, grad_out_img, grad_radii):
        dev = grad_out_img.device
        if ctx.empty:
            P = ctx.P
            return (
                torch.zeros((P, 3), device=dev, dtype=torch.float32),
                torch.zeros((P, 3), device=dev, dtype=torch.float32),
                torch.zeros(ctx.sh_shape, device=dev, dtype=torch.float32),
                torch.zeros((P, 1), device=dev, dtype=torch.float32),
                torch.zeros((P, 3), device=dev, dtype=torch.float32),
                torch.zeros((P, 4), device=dev, dtype=torch.float32),
                None, None, None, None, None, None, None, None, None, None,
            )

        (
            means3D, sh, scales, rotations, radii,
            vm, pm, cam,
            sorted_params, active_tiles, active_ranges, final_T, n_contrib, point_list
        ) = ctx.saved_tensors
        H, W, grid_x, grid_y = ctx.H, ctx.W, ctx.grid_x, ctx.grid_y
        bg_r, bg_g, bg_b = ctx.bg_rgb
        tan_fovx, tan_fovy, scale_modifier, sh_degree = ctx.cam_meta

        pad_h = grid_y * 16 - H
        pad_w = grid_x * 16 - W
        if pad_h > 0 or pad_w > 0:
            g_pad = torch.nn.functional.pad(grad_out_img, (0, pad_w, 0, pad_h))
        else:
            g_pad = grad_out_img
        grad_tiles = (
            g_pad.view(3, grid_y, 16, grid_x, 16)
            .permute(1, 3, 0, 2, 4)
            .reshape(grid_y * grid_x, 3, 256)
        )
        dL_dtile_rgb = grad_tiles[active_tiles].contiguous()

        pair_grads = torch.ops.gs3d_cann.rasterize_bwd(
            sorted_params, active_tiles, active_ranges, final_T, n_contrib, dL_dtile_rgb,
            grid_x, bg_r, bg_g, bg_b
        )

        grad_g = torch.zeros((ctx.P, 9), device=dev, dtype=torch.float32)
        grad_g.index_add_(0, point_list, pair_grads[:, :9])

        g_m3d, g_m2d, g_sc, g_rot, g_sh = torch.ops.gs3d_cann.preprocess_bwd(
            means3D, sh, scales, rotations, radii, grad_g,
            vm, pm, cam, H, W, sh_degree, tan_fovx, tan_fovy, scale_modifier
        )

        return (
            g_m3d,
            g_m2d,
            g_sh,
            grad_g[:, 5:6],
            g_sc,
            g_rot,
            None, None, None, None, None, None, None, None, None, None,
        )


def rasterize_gaussians(
    means3D,
    means2D,
    sh,
    colors_precomp,
    opacities,
    scales,
    rotations,
    cov3Ds_precomp,
    raster_settings,
):
    H = int(raster_settings.image_height)
    W = int(raster_settings.image_width)
    bg = raster_settings.bg.to(device=means3D.device, dtype=torch.float32)
    color, radii = _AscendCFusedRasterize.apply(
        means3D, means2D, sh, opacities, scales, rotations,
        raster_settings.viewmatrix, raster_settings.projmatrix, raster_settings.campos,
        bg, H, W,
        float(raster_settings.tanfovx), float(raster_settings.tanfovy),
        float(raster_settings.scale_modifier), int(raster_settings.sh_degree),
    )
    invdepth = torch.zeros((1, H, W), device=means3D.device, dtype=torch.float32)
    return color, radii, invdepth


class GaussianRasterizer(nn.Module):
    def __init__(self, raster_settings):
        super().__init__()
        self.raster_settings = raster_settings

    def forward(
        self,
        means3D,
        means2D,
        opacities,
        shs=None,
        colors_precomp=None,
        scales=None,
        rotations=None,
        cov3D_precomp=None,
    ):
        raster_settings = self.raster_settings
        if (shs is None and colors_precomp is None) or (shs is not None and colors_precomp is not None):
            raise Exception("Please provide exactly one of either SHs or precomputed colors!")
        if ((scales is None or rotations is None) and cov3D_precomp is None) or (
            (scales is not None or rotations is not None) and cov3D_precomp is not None
        ):
            raise Exception("Please provide exactly one of either scale/rotation pair or precomputed 3D covariance!")
        if shs is None:
            shs = torch.Tensor([])
        if colors_precomp is None:
            colors_precomp = torch.Tensor([])
        if scales is None:
            scales = torch.Tensor([])
        if rotations is None:
            rotations = torch.Tensor([])
        if cov3D_precomp is None:
            cov3D_precomp = torch.Tensor([])

        return rasterize_gaussians(
            means3D,
            means2D,
            shs,
            colors_precomp,
            opacities,
            scales,
            rotations,
            cov3D_precomp,
            raster_settings,
        )
