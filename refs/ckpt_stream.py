"""Copy layer by layer on a side stream, earliest deadline first, reuse CPU buffers as soon as they are on disk, update each layer right before its next forward;
the last layers are cloned on the GPU so that they do not hold up the second step"""
import emu
def train(t, info):
    L, M, S, B = info["layers"], info["microbatches"], info["steps"], info["state_gib_per_layer"]; side, w = emu.cuda.Stream(), emu.Worker(); slots, busy = int(info["ram_gib"] / B), []
    nc = int(info["spare_gpu_gib"] / B); ev = {}
    def save(l):
        if len(busy) == slots: k = busy.pop(0); k[1].synchronize(); t.free_cpu(k[0])
        with emu.cuda.stream(side):
            if l in cl: cl[l].wait()
            ev[l] = t.to_cpu(l)
        with w: busy.append((l, t.write(l)))
    def fb(s, mb, pre=lambda l: None):
        for l in range(L): pre(l); t.forward(s, mb, l)
        for l in reversed(range(L)): t.backward(s, mb, l)
    cl = {}
    for mb in range(M): fb(0, mb)
    cl.update({l: t.clone(l) for l in range(L - nc, L)})
    def pre(l):
        if l < L - nc: save(l); ev[l].wait()
        t.update(0, l)
    fb(1, 0, pre)
    for l in range(L - nc, L): save(l)
    for s in range(1, S):
        for mb in range(1 if s == 1 else 0, M): fb(s, mb, (lambda l: t.update(s - 1, l)) if s > 1 and mb == 0 else (lambda l: None))
    for l in range(L): t.update(S - 1, l)
