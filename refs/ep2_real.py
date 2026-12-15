"""What the 397B run did: bijective backups, the same number in every layer, greedy per expert plus one fix-up pass, whole experts only."""
import emu
from emu import dist
def placement(R, E, budget, cap, hists):
    n, out = E // R, []
    for h in hists:
        ex = [[] for _ in range(R)]
        for p in range(R):
            for loc, e in enumerate(sorted(range(p * n, p * n + n), key=lambda e: -h[e])[:min(cap, budget // len(hists))]): ex[(p + 1 + (loc + p) % (R - 1)) % R].append(e)
        while max(map(len, ex)) > budget // len(hists): a, b = max(ex, key=len), min(ex, key=len); e = next((e for e in a if e // n != ex.index(b) and e not in b), None); a.remove(e); b.append(e)
        out.append(ex)
    return out
def moe_layer(experts, x, ids, w, stored):
    R, E, me = emu.world_size(), 512, emu.rank(); load, pick, flex = [0] * R, {}, []
    for e in sorted(set(ids.ravel().tolist())):
        h = e // (E // R); o = [r for r in range(R) if e in stored[r] and r != h]
        if o: flex.append((e, h, o[0]))
        else: load[h] += 1; pick[e] = h
    for e, h, b in flex: pick[e] = h if load[h] <= load[b] else b; load[pick[e]] += 1
    for e, h, b in flex:
        c = pick[e]; o = b if c == h else h
        if load[o] + 1 < load[c]: load[c] -= 1; load[o] += 1; pick[e] = o
    y = experts(x, ids, w, {e: [0, 1, 2, 3] for e, r in pick.items() if r == me}); dist.all_reduce(y, nbytes=8 * 4096 * 4); return y
