"""Pipeline parallel: 24 layers (heavy / light) on 4 GPUs, memory limit, any schedule. One case = one training step."""
import numpy as np
import emu, gpu  # noqa: E401
R, NL, WALL_S = 4, 24, 90
P, ACT = gpu.C["pp"], gpu.C["pp"]["act_bytes"]


def cases(seed):
    rng = np.random.default_rng([seed, 67])
    for i in range(6):
        p = np.clip(rng.uniform(.25, .75) + rng.uniform(-.5, .5) * np.linspace(-1, 1, NL), 0, 1); kinds = ["heavy" if x < q else "light" for x, q in zip(rng.random(NL), p)]; m = int(rng.choice([6, 8, 10, 12, 16]))
        yield {"name": f"{i}_{kinds.count('heavy')}heavy_m{m}", "seed": seed, "kinds": kinds, "m": m, "cap_gib": int(rng.integers(15, 25)), "W": rng.standard_normal((NL, 4, 4)) * .6, "x": rng.standard_normal((m, 4))}


class Gpu:
    """kernels and memory of one GPU"""

    def __init__(self, case, home):
        self.c, self.home, self.saved, self.grads, self.loaded, self.hasgrad, self.done = case, home, {}, {}, set(), set(), []

    def input(self, mb):
        return self.c["x"][mb].copy()

    def forward(self, layers, mb, x, recompute=()):
        """run consecutive layers on microbatch mb. Activations stay in memory until backward; layers in `recompute` keep none and run again in backward"""
        layers = list(layers); kinds = self.c["kinds"]; assert layers == list(range(layers[0], layers[-1] + 1)), "layers must be consecutive"
        assert emu._me().cur == "compute", "forward must run on the default compute stream"
        for i in layers:
            if self.home.setdefault(i, emu.rank()) != emu.rank(): raise ValueError(f"layer {i} already lives on GPU {self.home[i]}")
            if i not in self.loaded: self.loaded.add(i); emu.alloc(5 * P[kinds[i]]["param_bytes"], f"weights and optimizer state of layer {i}")
        keys = [kinds[i] + ("_rc" if i in recompute else "") for i in layers]; hist = []
        mem = emu.alloc(ACT + sum(P[k]["saved_bytes"] + ACT for k in keys), f"activations of microbatch {mb}, layers {layers[0]}-{layers[-1]}")
        emu.kernel("forward", sum(P[k]["fwd_us"] for k in keys), {"mb": mb, "layers": f"{layers[0]}-{layers[-1]}"}); x = np.array(x)
        for i in layers: hist.append(x); x = np.tanh(self.c["W"][i] @ x)
        assert (layers[0], mb) not in self.saved, "forward ran twice"; self.saved[layers[0], mb] = (layers, keys, hist, mem); return x

    def loss_grad(self, mb, y):
        """gradient of the loss at the output of the last layer"""
        return 2 * y

    def backward(self, layers, mb, g):
        """backward of a forward() call with the same layers and microbatch -> gradient for the layer before"""
        layers = list(layers); ls, keys, hist, mem = self.saved.pop((layers[0], mb)); assert ls == layers, "backward must match a forward call"
        assert emu._me().cur == "compute", "backward must run on the default compute stream"
        emu.transient(max(P[k]["bwd_peak_extra_bytes"] for k in keys) + 2 * ACT, "backward")
        emu.kernel("backward", sum(P[k]["bwd_us"] for k in keys) - (gpu.C["pp_dx"][keys[0]] if layers[0] == 0 else 0.0), {"mb": mb, "layers": f"{layers[0]}-{layers[-1]}"}); emu.free(mem)
        for i, x in zip(reversed(layers), reversed(hist)):
            if i not in self.hasgrad: self.hasgrad.add(i); emu.alloc(P[self.c["kinds"][i]]["param_bytes"], f"gradient of layer {i}")
            d = g * (1 - np.tanh(self.c["W"][i] @ x) ** 2); self.grads[i] = self.grads.get(i, 0) + np.outer(d, x); g = self.c["W"][i].T @ d
        return g


def run(sol, case):
    plan = sol.plan({"gpus": R, "kinds": list(case["kinds"]), "microbatches": case["m"], "memory_gib": case["cap_gib"]}); home = {}

    def main():
        g = Gpu(case, home); sol.train_step(g, plan); assert not g.saved, "some microbatches never ran backward"; return g.grads
    out, p = emu.run_steady(main, R, gpu.comm_us, gpu.C["clock"], capacity=case["cap_gib"] * 2**30, logical_bytes=ACT, seed=case["seed"]); G = {}
    [G.update(o) for o in out]; W = case["W"]; ref = np.zeros_like(W)
    for x in case["x"]:
        hs = []
        for i in range(NL): hs.append(x); x = np.tanh(W[i] @ x)
        g = 2 * x
        for i in reversed(range(NL)): d = g * (1 - np.tanh(W[i] @ hs[i]) ** 2); ref[i] += np.outer(d, hs[i]); g = W[i].T @ d
    assert len(G) == NL and all(np.allclose(G[i], ref[i]) for i in range(NL)), "wrong gradients"
    return p.total / 1e3, p
