"""Checkpoint without stopping: one of 8 identical GPUs, 122B MoE SFT. Save weights and optimizer state as they were at the start of the step while training goes on"""
import json
from pathlib import Path
import numpy as np
import emu
IO = json.load(open(Path(emu.__file__).with_name("io.json"))); G = 2**30
L, M, WALL_S = 24, 4, 60
STATE = 57.0 * G / L            # per layer: bf16 weights (14.2 GiB in all) and 42.6 GiB of optimizer state
FWD_US, BWD_US, ADAM_US = 34e3, 78e3, 3.5e3
DISK = IO["disk_write_gb_s"] * 4 / 8   # GB/s per GPU: the node's NVMe array (16.6 GB/s) shared by 8 GPUs


def cases(seed):
    rng = np.random.default_rng([seed, 99])
    for name, steps, ram, spare in (("roomy", 3, 64.0, 6.0), ("half_ram", 4, 28.0, 6.0), ("tight", 5, 12.0, 3.0)):
        yield {"name": name, "seed": seed, "steps": steps, "ram": ram + float(rng.uniform(0, 2)), "spare": spare + float(rng.uniform(0, .5)), "p": rng.standard_normal((L, 4)), "g": rng.standard_normal((steps, L, 4))}


def _now(): me = emu._me(); return max(me.streams[me.cur], me.host)   # when something queued on the current stream would start


class Trainer:
    """GPU operations are queued on the current stream. CPU buffers are counted against the RAM limit, clones against the spare GPU memory"""

    def __init__(s, c): s.c, s.p, s.ver, s.ram, s.cpu, s.gpu, s.file, s.copy, s.pos, s.bwd = c, c["p"].copy(), [0] * L, 0.0, {}, {}, {}, {}, 0, 0

    def forward(s, step, mb, l):
        assert (step * M + mb) * 2 * L + l == s.pos, "wrong order of forward and backward"; assert s.ver[l] == step, f"layer {l} must get update {step - 1} before its forward in step {step}"; s.pos += 1; emu.kernel("forward", FWD_US)

    def backward(s, step, mb, l):
        assert (step * M + mb) * 2 * L + L + (L - 1 - l) == s.pos, "wrong order of forward and backward"; s.pos += 1; emu.kernel("backward", BWD_US)

    def update(s, step, l):
        """Adam on layer l, any time between its last backward of this step and its first forward of the next. Overwrites the layer's state"""
        assert s.ver[l] == step and s.pos >= (step * M + M - 1) * 2 * L + L + (L - l), f"layer {l} still gets gradients in step {step}"
        assert _now() >= s.copy.get(l, 0.0) - 1e-6, f"layer {l} is overwritten while it is being copied: let this stream wait for the copy event"
        emu.kernel("adam", ADAM_US); s.p[l] = s.p[l] - .01 * s.c["g"][step, l]; s.ver[l] += 1

    def clone(s, l):
        """copy layer l's state inside GPU memory on the current stream; takes spare GPU memory until drop_clone. -> Event"""
        h = emu.alloc(STATE, f"clone of layer {l}"); emu.kernel("clone", STATE / 1.5e6); e = emu.cuda.Event(); e.record(); s.gpu[l] = (h, s.p[l].copy(), s.ver[l], e); s.copy[l] = e.t; return e

    def drop_clone(s, l):
        """free the clone; its copy to the CPU must be finished on the host's clock (event.synchronize())"""
        assert emu._me().host >= s.cpu_done[l] - 1e-6, "the clone is still being copied"; emu.free(s.gpu.pop(l)[0])

    cpu_done = {}

    def to_cpu(s, l):
        """start copying layer l's state (from its clone, if there is one) to a pinned CPU buffer on the current stream. -> Event"""
        assert l not in s.cpu, "already in a CPU buffer"; s.ram += STATE / G; assert s.ram <= s.c["ram"] + 1e-6, f"out of CPU memory: {s.ram:.1f} GiB of buffers, {s.c['ram']:.1f} allowed"
        if l in s.gpu: assert _now() >= s.gpu[l][3].t - 1e-6, "the clone is not ready: let this stream wait for its event"
        v = s.gpu[l][1:3] if l in s.gpu else (s.p[l].copy(), s.ver[l]); emu.d2h(STATE); e = emu.cuda.Event(); e.record(); s.cpu[l] = (*v, e); s.cpu_done = {**s.cpu_done, l: e.t}
        if l not in s.gpu: s.copy[l] = e.t
        return e

    def write(s, l):
        """write layer l's CPU buffer to disk once it is filled; inside `with worker:` (worker = emu.Worker()) it runs in the background. -> Event"""
        assert l in s.cpu, "not in a CPU buffer"; s.cpu[l][2].wait(); emu.disk_write(STATE); e = emu.cuda.Event(); e.record(); s.file[l] = (s.cpu[l][0], s.cpu[l][1], e); return e

    def free_cpu(s, l):
        """release layer l's CPU buffer; its write must be finished on the host's clock (event.synchronize())"""
        assert l in s.file and emu._me().host >= s.file[l][2].t - 1e-6, "the write is not finished: event.synchronize() first"; s.cpu.pop(l); s.ram -= STATE / G


def run(sol, case):
    def main():
        t = Trainer(case); emu.alloc((140 - case["spare"]) * G, "training"); sol.train(t, {"steps": case["steps"], "layers": L, "microbatches": M, "ram_gib": case["ram"], "spare_gpu_gib": case["spare"], "state_gib_per_layer": STATE / G})
        emu.cuda.synchronize(); end = emu._me().host; done = max([f[2].t for f in t.file.values()], default=0.0)
        assert sorted(t.file) == list(range(L)), "checkpoint is not complete"; assert all(np.allclose(f[0], case["p"][l]) and f[1] == 0 for l, f in t.file.items()), "checkpoint mixes states of different steps"
        assert all(v == case["steps"] for v in t.ver) and np.allclose(t.p, case["p"] - .01 * case["g"].sum(0)), "wrong weights"; emu._me().host = max(end, done)   # training and the checkpoint must both be finished
    _, p = emu.run(main, 1, None, capacity=140 * G, seed=case["seed"], io=_io())
    return p.total / 1e3, p


def _io():
    """one GPU of 8 that checkpoint at once: PCIe shared on the host side, the node's local disk shared by 8 writers"""
    import gpu
    c = gpu.io_config(disk_procs=8, pcie_gpus=8); return {k: c[k] for k in ("d2h", "disk_write")}
