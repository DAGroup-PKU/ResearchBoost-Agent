import os, sys, importlib.util
import torch
import torch_npu

REF = os.environ["REF_DIR"]
CAND = os.environ["CAND_DIR"]

def load_mod(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod

ref_r = load_mod("ref_rast", os.path.join(REF, "diff_gaussian_rasterization/__init__.py"))
cand_r = load_mod("cand_rast", os.path.join(CAND, "diff_gaussian_rasterization/__init__.py"))

torch.manual_seed(123)
device = torch.device("npu:0")
P = 1024
H, W = 128, 128

m3d_0 = torch.randn(P, 3, device=device) * 0.8 + torch.tensor([0.0, 0.0, 3.2], device=device)
op_0 = torch.rand(P, 1, device=device).clamp(0.1, 0.9)
sc_0 = torch.rand(P, 3, device=device) * 0.08 + 0.02
rot_0 = torch.randn(P, 4, device=device)
rot_0 = rot_0 / rot_0.norm(dim=-1, keepdim=True)
sh_0 = torch.randn(P, 16, 3, device=device) * 0.25

viewmatrix = torch.eye(4, device=device)
projmatrix = torch.tensor([
    [1.8, 0.0, 0.0, 0.0],
    [0.0, 1.8, 0.0, 0.0],
    [0.0, 0.0, 1.001, 1.0],
    [0.0, 0.0, -0.01, 0.0],
], device=device)
bg = torch.tensor([0.1, 0.2, 0.3], device=device)
campos = torch.zeros(3, device=device)
grad_out = torch.randn(3, H, W, device=device)

def run_one(mod):
    m3d = m3d_0.clone().detach().requires_grad_(True)
    m2d = torch.zeros_like(m3d, requires_grad=True)
    op = op_0.clone().detach().requires_grad_(True)
    sc = sc_0.clone().detach().requires_grad_(True)
    rot = rot_0.clone().detach().requires_grad_(True)
    sh = sh_0.clone().detach().requires_grad_(True)
    settings = mod.GaussianRasterizationSettings(
        image_height=H, image_width=W, tanfovx=1.0/1.8, tanfovy=1.0/1.8, bg=bg,
        scale_modifier=1.0, viewmatrix=viewmatrix, projmatrix=projmatrix,
        sh_degree=3, campos=campos, prefiltered=False, debug=False
    )
    rast = mod.GaussianRasterizer(settings)
    color, radii, _ = rast(means3D=m3d, means2D=m2d, shs=sh, opacities=op, scales=sc, rotations=rot)
    (color * grad_out).sum().backward()
    torch.npu.synchronize()
    return color.detach(), radii.detach(), {
        "means3D": m3d.grad.detach(),
        "means2D": m2d.grad.detach(),
        "opacities": op.grad.detach(),
        "scales": sc.grad.detach(),
        "rotations": rot.grad.detach(),
        "shs": sh.grad.detach(),
    }

c_ref, r_ref, g_ref = run_one(ref_r)
c_can, r_can, g_can = run_one(cand_r)

fwd_max = (c_ref - c_can).abs().max().item()
fwd_mean = (c_ref - c_can).abs().mean().item()
rad_diff = (r_ref - r_can).abs().max().item()
print(f"FORWARD:  max_abs_err={fwd_max:.3e}, mean_abs_err={fwd_mean:.3e}, radii_diff={rad_diff}")

all_ok = fwd_max < 1e-4
for k in g_ref:
    a, b = g_ref[k], g_can[k]
    max_e = (a - b).abs().max().item()
    rel_l2 = (a - b).norm().item() / max(a.norm().item(), 1e-8)
    cos = torch.nn.functional.cosine_similarity(a.reshape(1, -1), b.reshape(1, -1)).item()
    print(f"BACKWARD [{k:10s}]: max_abs={max_e:.3e}, rel_L2={rel_l2:.3e}, cos_sim={cos:.7f}")
    if rel_l2 > 1e-3:
        all_ok = False

assert all_ok, "Numerical equivalence check FAILED!"
print("ALL FORWARD & BACKWARD EQUIVALENCE CHECKS PASSED!")
