"""Cost-based greedy under a token limit: long documents zigzag-split, short ones whole to the GPU with the least time that still has room, split if none has"""
import emu, gpu  # noqa: E401
def layer(L, lens):
    R, me, S = emu.world_size(), emu.rank(), sum(lens); seg, load, room = [[] for _ in range(R)], [0.0] * R, [L.max_tokens] * R; s, docs = 0, []
    for n in lens: docs.append((s, n)); s += n
    c = lambda d, a, b: gpu.attention_us([(d, a, b)]) - gpu.C["fa3"]["fb"][0] + gpu.mlp_us(b - a)  # noqa: E731
    def put(r, d, a, b): seg[r].append((a, b)); load[r] += c(d, a, b); room[r] -= b - a
    for d, n in sorted(docs, key=lambda x: -x[1]):
        if n > S // (2 * R):
            e = [d + n * i // (2 * R) for i in range(2 * R + 1)]; [put(r, d, e[k], e[k + 1]) for r in range(R) for k in (r, 2 * R - 1 - r)]; continue
        ok = [r for r in range(R) if room[r] >= n]
        if ok: put(min(ok, key=lambda r: load[r]), d, d, d + n); continue
        a = d
        for r in sorted(range(R), key=lambda r: load[r]):
            k = min(room[r], d + n - a)
            if k > 0: put(r, d, a, a + k); a += k
    return L.mlp(L.attention(L.load(seg[me])))
