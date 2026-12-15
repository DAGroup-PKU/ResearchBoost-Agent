"""ViT load balancing: 4 data-parallel GPUs, each with its own images and videos. One case = the vision part of one training step."""
import numpy as np
import emu, gpu  # noqa: E401
R, MAX_CALL, WALL_S = 4, 2500, 60   # as in the real run, for memory reasons
PIXEL_BYTES, EMBED_BYTES = 1536, 569   # per patch: 16x16x3 bf16 pixels; 2560-dim bf16 embedding after 3x3 merging


def cases(seed):
    for i, (name, vids, imgs, med) in enumerate((("images_only", (0, 1), (20, 60), 0), ("few_videos", (0, 3), (15, 45), 5000), ("many_videos", (0, 7), (5, 40), 4500), ("one_gpu_has_all_videos", None, (10, 40), 5500), ("tiny_images", (0, 2), (60, 160), 4000))):
        rng = np.random.default_rng([seed, i, 55]); bins = []
        for r in range(R):
            nv = (8 if r == 1 else 0) if vids is None else int(rng.integers(*vids)); lo, hi = (64, 400) if name == "tiny_images" else (256, 1600)
            b = [int(np.clip(rng.lognormal(np.log(med), .45), 2048, 12288)) // 16 * 16 for _ in range(nv)] if med else []
            b += [int(x) // 16 * 16 for x in rng.uniform(lo, hi, int(rng.integers(*imgs)))]; bins.append([(n, float(rng.standard_normal())) for n in (b[j] for j in rng.permutation(len(b)))])
        tot = [sum(n for n, _ in b) for b in bins]; yield {"name": name, "seed": seed, "bins": bins, "max_patches": int(max(max(tot), sum(tot) / R * rng.uniform(1.1, 1.4)))}


def vit(items):
    """one ViT call (24 layers, fwd + bwd) on a list of items (patches, pixels); items attend only to themselves -> embeddings"""
    n = sum(a for a, _ in items); assert items and (n <= MAX_CALL or len(items) == 1), f"a ViT call may hold one item, or several with at most {MAX_CALL} patches together, got {n}"; emu.alloc(n, "activations (1 byte stands for one patch)")
    gpu.vit_kernel([a for a, _ in items]); return [float(np.sin(3 * p + a)) for a, p in items]


def run(sol, case):
    def main():
        mine = case["bins"][emu.rank()]; out = sol.encode(vit, list(mine), case["max_patches"]); emu.dist.barrier()
        assert len(out) == len(mine) and np.allclose(out, [np.sin(3 * p + a) for a, p in mine]), f"GPU {emu.rank()}: wrong or misordered embeddings"
    _, p = emu.run(main, R, gpu.comm_us, a2a_us=gpu.a2a_us, seed=case["seed"], capacity=case["max_patches"])
    return p.total / 1e3, p
