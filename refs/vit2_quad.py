"""What the LLaVA-OneVision-2.1 run did in spirit: balance across GPUs by quadratic attention cost, whole items."""
import emu
from emu import dist
from task import EMBED_BYTES, PIXEL_BYTES
def encode(vit, items, cap):
    R, me = emu.world_size(), emu.rank(); al = dist.all_gather_object([n for n, _ in items]); load, cnt, to = [0.0] * R, [0] * R, {}
    for n, s, i in sorted(((n, s, i) for s, b in enumerate(al) for i, n in enumerate(b)), reverse=True): d = min((r for r in range(R) if cnt[r] + n <= cap), key=lambda r: load[r]); to[s, i] = d; cnt[d] += n; load[d] += n + n * n / 6144
    got = dist.all_to_all([[(i, it) for i, it in enumerate(items) if to[me, i] == d] for d in range(R)], [PIXEL_BYTES * sum(it[0] for i, it in enumerate(items) if to[me, i] == d) * (d != me) for d in range(R)])
    flat = [(s, i, it) for s, g in enumerate(got) for i, it in g]; back = [[] for _ in range(R)]; call = []
    def flush():
        if call:
            for (s, i, _), y in zip(call, vit([c[2] for c in call])): back[s].append((i, y))
            call.clear()
    for f in flat:
        if call and sum(c[2][0] for c in call) + f[2][0] > 2500: flush()
        call.append(f)
    flush(); n = lambda s: sum(al[s][i] for i, _ in back[s]) * (s != me)  # noqa: E731
    res = dict(x for g in dist.all_to_all(back, [2 * EMBED_BYTES * n(s) for s in range(R)]) for x in g); return [res[i] for i in range(len(items))]
