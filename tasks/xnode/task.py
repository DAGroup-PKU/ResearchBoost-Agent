"""Two nodes, 16 GPUs (8 per node): 397B-shaped MoE across decode and prefill regimes. Every layer needs attention + MoE over all rows."""
import numpy as np
import emu, net  # noqa: E401
R, NODE, LAYERS, WALL_S, ROW = 16, 8, 12, 60, 4096 * 2
NET_US, NET_COST = net.make(NODE, graph=True)

# Three regimes calibrated on 2x8 GPUs:
# - decode_bs128: exact 397B 16-GPU decode profile (1 MiB/comm); DP2-Attn cuts FA3 by ~36%, but AG+RS costs more than 2x AR
# - decode_bs1024_longkv: larger batch with long KV cache (8 MiB/comm); DP2-Attn cuts attention by ~45% AND AG+RS+node_AR < 2x flat_AR
# - prefill_4k: chunked prefill (32 MiB/comm); attention-heavy, both DP2-Attn and async overlap help
SPECS = (
    ("decode_bs128",          128,  48.0,  39.0, 27.0, 109.0, .35, .64, "fine"),
    ("decode_bs1024_longkv", 1024, 360.0,  95.0, 40.0, 220.0, .12, .55, "dynamic"),
    ("prefill_4k",           4096, 900.0, 260.0, 50.0, 520.0, .03, .55, "dynamic"),
)


def cases(seed):
    for i, (name, bs, attn, dense, other, moe, fixed, dp_attn_ratio, moe_grid) in enumerate(SPECS):
        rng = np.random.default_rng([seed, i, 88])
        yield {"name": name, "seed": seed, "bs": bs, "attn": attn, "dense": dense, "other": other, "moe": moe,
               "fixed": fixed, "dp_attn_ratio": dp_attn_ratio, "moe_grid": moe_grid,
               "x": rng.standard_normal(bs), "a": rng.standard_normal((LAYERS, 2, R)) / 4}


class Model:
    """kernels of one GPU.
    - TP16 attention: call `attention(l, x)` on every GPU; sum the 16 outputs across all 16 GPUs.
    - DP2 attention (node-local): split `x` across the 2 nodes (node 0 takes one half, node 1 the other) and call
      `attention_node(l, x_part)` on each node's 8 GPUs; sum the 8 outputs INSIDE each node (intra-node all_reduce).
      Because each node only reads KV caches for half the batch, attention is faster (`dp_attn_ratio`).
    - MoE is EP16 across all 16 GPUs: call `moe(l, x)` and sum across all 16 GPUs (or reduce_scatter to each node's rows)."""

    def __init__(s, c):
        s.c = c
        s.bs, s.layers = c["bs"], LAYERS

    def _k(s, name, us, n, parts, grid, scale=1.0):
        f = s.c["fixed"]
        emu.kernel(name, scale * us * (f + (1 - f) * n / s.bs), {"rows": n}, parts=parts, grid=grid)

    def attention(s, l, x):
        n = len(x)
        s._k("dense", s.c["dense"], n, 4, "static")
        s._k("norm_gdn", s.c["other"], n, 4, "fine")
        s._k("attention", s.c["attn"], n, 2, "dynamic")
        return s.c["a"][l, 0, emu.rank()] * np.tanh(x)

    def attention_node(s, l, x_node):
        """DP2 attention: each node processes its own slice of rows (at most BS // 2 total per layer) using TP=8 inside the node."""
        n = len(x_node)
        assert n <= s.bs // 2, f"DP2 attention takes at most BS//2={s.bs // 2} rows per node, got {n}"
        me = emu.rank(); base = me // NODE * NODE
        # Total node sum must match sum over all 16 ranks' attention coefficients for those rows
        coef = s.c["a"][l, 0, me] + s.c["a"][l, 0, (me + NODE) % R]
        half_frac = n / (s.bs / 2); f = s.c["fixed"]
        emu.kernel("dense", s.c["dense"] * (f + (1 - f) * half_frac), {"rows": n}, parts=4, grid="static")
        emu.kernel("norm_gdn", s.c["other"] * (f + (1 - f) * half_frac), {"rows": n}, parts=4, grid="fine")
        emu.kernel("attention", s.c["attn"] * s.c["dp_attn_ratio"] * (f + (1 - f) * half_frac), {"rows": n}, parts=2, grid="dynamic")
        return coef * np.tanh(x_node)

    def moe(s, l, x):
        s._k("moe", s.c["moe"], len(x), 4, s.c["moe_grid"])
        return s.c["a"][l, 1, emu.rank()] * np.tanh(x)


def run(sol, case):
    def main():
        y = sol.decode_step(Model(case), case["x"].copy()); emu.cuda.synchronize(); return y
    out, p = emu.run(main, R, None, seed=case["seed"], net_us=NET_US, net_cost=NET_COST)
    x = case["x"].copy()
    for l in range(LAYERS):
        for k in (0, 1): x = x + case["a"][l, k].sum() * np.tanh(x)
    assert all(np.allclose(o, x) for o in out), "wrong output"
    return p.total / 1e3, p
