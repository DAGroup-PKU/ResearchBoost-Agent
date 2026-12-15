"""Update each layer during the last backward: state in on one stream, out on another, as memory allows."""
import emu
def train_step(g, i):
    L, M = i["layers"], i["microbatches"]; up, down = emu.cuda.Stream(), emu.cuda.Stream(); out, ev = [], {}; room = lambda: i["memory_gib"] * 2**30 - emu.cuda.memory_allocated() - 1e6  # noqa: E731
    def load(l):
        while room() < i["state_gib"] * 2**30:
            if not out: return False
            k, e = out.pop(0); e.synchronize(); g.release(k)
        with emu.cuda.stream(up): ev[l] = g.load(l)
        return True
    for mb in range(M):
        for l in range(L): g.forward(mb, l)
        nxt = L - 1
        for l in reversed(range(L)):
            if mb == M - 1:
                while nxt >= 0 and nxt > l - 3 and load(nxt): nxt -= 1
            g.backward(mb, l)
            if mb == M - 1:
                for k in [k for k in ev if k >= l]:
                    g.adam(k, after=ev.pop(k)); d = emu.cuda.Event(); d.record()
                    with emu.cuda.stream(down): d.wait(); out.append((k, g.store(k)))
                d = emu.cuda.Event(); d.record(); d.synchronize()
    while nxt >= 0 or ev:
        while nxt >= 0 and load(nxt): nxt -= 1
        for k in list(ev):
            g.adam(k, after=ev.pop(k)); d = emu.cuda.Event(); d.record()
            with emu.cuda.stream(down): d.wait(); out.append((k, g.store(k)))
