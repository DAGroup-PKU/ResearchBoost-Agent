"""EP decode: 8 GPUs, 397B-shaped MoE (512 experts, top-10), batch 8. One case = several decode steps of 12 layers."""
import numpy as np
import emu, gpu  # noqa: E401
R, E, K, BS, LAYERS, STEPS, WALL_S = 8, 512, 10, 8, 12, 6, 60
EXPERT_GIB, MAX_EXTRA = 3 * 4096 * 1024 * 2 / 2**30, 21   # one copy; the kernel was measured with up to 85 experts per GPU and layer


def cases(seed):
    for i, (skew, avg) in enumerate(((0.3, 5), (0.5, 10), (0.8, 10), (0.0, 16))):
        rng = np.random.default_rng([seed, i, 11]); pop = []
        for l in range(LAYERS):
            p = np.arange(1, E + 1) ** -(skew * rng.uniform(.2, 1.8)); pop.append((p / p.sum())[rng.permutation(E)])
        draw = lambda l, n: np.stack([rng.choice(E, K, replace=False, p=pop[l]) for _ in range(n)])  # noqa: E731
        hist = [np.bincount(draw(l, 400).ravel(), minlength=E) for l in range(LAYERS)]
        yield {"name": f"skew_{skew}_{avg * LAYERS * EXPERT_GIB:.1f}GiB", "budget": avg * LAYERS + int(rng.integers(0, 6)), "seed": seed, "hist": hist, "ids": [[draw(l, BS) for l in range(LAYERS)] for _ in range(STEPS)], "w": rng.random((BS, K)), "x": rng.standard_normal(BS), "coef": rng.standard_normal((E, 4))}


def _make_experts(coef, stored):
    """opaque callable for one GPU's MoE kernel (does not expose future steps/layers)"""
    stored = frozenset(stored)
    def experts(x, ids, w, work):
        assert emu._me().cur == "compute", "MoE kernel must run on the default compute stream"
        n = 0; y = np.zeros(len(x))
        for e, qs in work.items():
            if e not in stored:
                raise ValueError(f"GPU {emu.rank()} does not store expert {e}")
            n += len(qs); y += (w * (ids == e)).sum(1) * x * sum(coef[e, q] for q in qs)
        gpu.moe_decode_kernel("397b", len(stored), n)
        return y
    experts.stored = stored
    return experts


def run(sol, case):
    home = [list(range(r * E // R, (r + 1) * E // R)) for r in range(R)]; extra = sol.placement(R, E, case["budget"], MAX_EXTRA, [h.copy() for h in case["hist"]]); assert len(extra) == LAYERS and all(len(ex) == R and all(len(set(a)) <= MAX_EXTRA for a in ex) for ex in extra), f"at most {MAX_EXTRA} extra experts per GPU and layer"
    use = [sum(len(set(ex[r])) for ex in extra) for r in range(R)]
    if max(use) > case["budget"]: raise emu.OutOfMemoryError(f"CUDA out of memory. GPU {use.index(max(use))} stores {max(use)} copies ({max(use) * EXPERT_GIB:.2f} GiB), {case['budget'] * EXPERT_GIB:.2f} GiB free")
    stored = [[frozenset(home[r]) | frozenset(int(e) for e in ex[r]) for r in range(R)] for ex in extra]

    def main():
        me = emu.rank(); k = [_make_experts(case["coef"], stored[l][me]) for l in range(LAYERS)]
        for ids in case["ids"]:
            for l in range(LAYERS):
                with emu.record_function(f"layer{l}"):
                    y = sol.moe_layer(k[l], case["x"].copy(), ids[l].copy(), case["w"].copy(), stored[l])
                    # Layer l+1 consumes y on the compute stream: any collective/side stream producing y must finish before layer l+1 starts
                    me_r = emu._me(); me_r.streams["compute"] = max(me_r.streams.values())
                    if me_r.lane: me_r.streams["compute"] = max(me_r.streams["compute"], max(me_r.lane.values()))
                    emu.kernel("graph_sync", gpu.C["ar_graph_extra_us"])
                ref = case["x"] * (case["w"] * case["coef"].sum(1)[ids[l]]).sum(1); assert np.allclose(y, ref), f"wrong output in layer {l} on GPU {me}"
    _, p = emu.run(main, R, gpu.comm_us, seed=case["seed"], logical_bytes=BS * 4096 * 4)
    return p.total / 1e3 / STEPS, p
