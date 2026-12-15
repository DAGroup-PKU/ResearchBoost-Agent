import itertools

import emu
import gpu
import numpy as np
from emu import dist


def plan(problem):
    """called once. problem: gpus, kinds (per layer), microbatches, memory_gib. Return anything train_step needs"""
    R, kinds = problem["gpus"], problem["kinds"]
    t = [gpu.C["pp"][k + "_rc"]["fwd_us"] + gpu.C["pp"][k + "_rc"]["bwd_us"] for k in kinds]   # contiguous split with the shortest slowest stage
    cut = min(itertools.combinations(range(1, len(kinds)), R - 1), key=lambda c: max(sum(t[a:b]) for a, b in zip((0,) + c, c + (len(kinds),))))
    return {"stages": [list(range(a, b)) for a, b in zip((0,) + cut, cut + (len(kinds),))], "m": problem["microbatches"]}


def train_step(g, plan):
    """runs on every GPU: standard 1F1B, layers split by time, recompute everything"""
    me, R, m = emu.rank(), emu.world_size(), plan["m"]
    layers = plan["stages"][me]; out = {}

    def fwd(mb):
        if me == 0:
            x = g.input(mb)
        else:
            x = np.zeros(4); dist.irecv(x, me - 1).wait()
        out[mb] = g.forward(layers, mb, x, recompute=layers)
        if me < R - 1:
            dist.isend(out[mb], me + 1)

    def bwd(mb):
        if me == R - 1:
            d = g.loss_grad(mb, out.pop(mb))
        else:
            d = np.zeros(4); dist.irecv(d, me + 1).wait()
        d = g.backward(layers, mb, d)
        if me > 0:
            dist.isend(d, me - 1)

    warm = min(R - 1 - me, m)
    for i in range(warm):
        fwd(i)
    for i in range(m):
        if warm + i < m:
            fwd(warm + i)
        bwd(i)
