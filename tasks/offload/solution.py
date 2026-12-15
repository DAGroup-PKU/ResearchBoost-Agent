import emu


def train_step(g, info):
    """one training step on one GPU: all microbatches, then the optimizer on the CPU"""
    L, M = info["layers"], info["microbatches"]
    for mb in range(M):
        for l in range(L):
            g.forward(mb, l)
        for l in reversed(range(L)):
            g.backward(mb, l)
    for l in range(L):
        g.cpu_adam(l)
