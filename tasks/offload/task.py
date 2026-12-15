"""Optimizer offload: one of 8 identical GPUs, 24 layers, 8 microbatches, 7.63B parameters. Optimizer state may live on the GPU or in CPU memory"""
import json
from pathlib import Path
import numpy as np
import emu
IO = json.load(open(Path(emu.__file__).with_name("io.json"))); G = 2**30
L, M, PARAMS, WALL_S = 24, 8, 7.63e9, 60
STATE, WEIGHT_GRAD = 42.64 * G / L, 63.2 * G   # per layer: exp_avg, exp_avg_sq (bf16) and the fp32 remainder; weights + fp32 gradients of all layers
FWD_US, BWD_US = 34e3, 78e3                    # per layer and microbatch: 21.5 s of compute per step


def cases(seed):
    rng = np.random.default_rng([seed, 77])
    for name, act, cap in (("almost_fits", 28.0, 132.0), ("half_fits", 28.0, 112.0), ("tight", 24.0, 96.0)):
        yield {"name": name, "seed": seed, "act": act * G / L, "cap": cap + float(rng.uniform(-1, 1)), "p": rng.standard_normal((L, 4)), "g": rng.standard_normal((M, L, 4)), "m": rng.standard_normal((L, 4)) * .1, "v": rng.random((L, 4)) * .1}


class Gpu:
    """p, m, v of every layer; optimizer state starts in CPU memory"""

    def __init__(s, c): s.c, s.grad, s.p, s.m, s.v, s.on, s.acts, s.nf, s.nb, s.done = c, np.zeros((L, 4)), c["p"].copy(), c["m"].copy(), c["v"].copy(), {}, {}, 0, 0, set()

    def forward(s, mb, l):
        assert (mb, l) == divmod(s.nf, L) and s.nf // L == s.nb // L, "run forward and backward microbatch by microbatch, layer by layer"; s.nf += 1
        s.acts[l] = emu.alloc(s.c["act"], f"activations of layer {l}"); emu.kernel("forward", FWD_US)

    def backward(s, mb, l):
        assert (mb, L - 1 - l) == divmod(s.nb, L) and s.nf == (mb + 1) * L, "wrong backward order"; s.nb += 1; emu.kernel("backward", BWD_US); s.grad[l] += s.c["g"][mb, l]; emu.free(s.acts.pop(l))

    def load(s, l):
        """start copying layer l's optimizer state to the GPU on the current stream; its memory is taken now. -> Event"""
        assert l not in s.on, "state is already on the GPU"; s.on[l] = emu.alloc(STATE, f"optimizer state of layer {l}"); emu.h2d(STATE); e = emu.cuda.Event(); e.record(); return e

    def store(s, l):
        """start copying it back on the current stream. -> Event; call release(l) after event.synchronize() to free the memory"""
        assert l in s.on; emu.d2h(STATE); e = emu.cuda.Event(); e.record(); s.ev = getattr(s, "ev", {}); s.ev[l] = e; return e

    def release(s, l):
        assert l in s.ev and emu._me().host >= s.ev[l].t, "wait for the store event first (event.synchronize())"; emu.free(s.on.pop(l)); del s.ev[l]

    def _adam(s, l):
        assert s.nb >= (M - 1) * L + (L - l), f"layer {l} still gets gradients"; assert l not in s.done, "layer updated twice"; s.done.add(l)
        g = s.grad[l]; s.m[l] = .9 * s.m[l] + .1 * g; s.v[l] = .99 * s.v[l] + .01 * g * g; s.p[l] -= .01 * s.m[l] / (np.sqrt(s.v[l]) + 1e-8)

    def adam(s, l, after=None):
        """Adam on the GPU; layer l's state must be there. after = load event (the current stream waits for it)"""
        assert l in s.on, f"optimizer state of layer {l} is not on the GPU"
        if after: after.wait()
        emu.kernel("gpu_adam", IO["gpu_adam_ms_per_gparam"] * 1e3 * PARAMS / 1e9 / L); s._adam(l)

    def cpu_adam(s, l):
        """Adam on the CPU: gradient down, update, weights up"""
        assert l not in s.on; emu.d2h(4 * PARAMS / L); emu.cuda.synchronize(); emu.cpu_task("cpu_adam", IO["cpu_adam_s_per_gparam"] * 1e6 * PARAMS / 1e9 / L); emu.h2d(2 * PARAMS / L); s._adam(l)


def run(sol, case):
    def main():
        g = Gpu(case); emu.alloc(WEIGHT_GRAD, "weights and gradients"); sol.train_step(g, {"layers": L, "microbatches": M, "memory_gib": case["cap"], "used_gib": WEIGHT_GRAD / G, "activation_gib": case["act"] / G, "state_gib": STATE / G})
        emu.cuda.synchronize(); gs = case["g"].sum(0); m = .9 * case["m"] + .1 * gs; v = .99 * case["v"] + .01 * gs * gs; assert len(g.done) == L and np.allclose(g.p, case["p"] - .01 * m / (np.sqrt(v) + 1e-8)), "wrong weights"
    _, p = emu.run(main, 1, None, capacity=case["cap"] * G, seed=case["seed"], io=_io())
    return p.total / 1e3, p


def _io():
    """PCIe of one GPU while all 8 GPUs of the node stream optimizer state (SPMD), pinned memory on the local NUMA node"""
    import gpu
    c = gpu.io_config(pcie_gpus=8); return {k: c[k] for k in ("h2d", "d2h")}
