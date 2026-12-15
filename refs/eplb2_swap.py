"""Swap experts between the busiest and the least busy GPU, as many per step as the free memory allows, only while a swap still pays off"""
import numpy as np
from emu import dist
class Rebalancer:
    def __init__(self, rank, R, E, layers, spare, size): self.R, self.h, self.cap, self.idle = R, None, int(spare / size), 0
    def after_step(self, t, rows, owner):
        self.h = rows.astype(float) if self.h is None else .5 * self.h + rows
        if t % 2: return None
        g = self.h.copy(); dist.all_reduce(g); new, left, moved = owner.copy(), [self.cap] * self.R, 0; load = np.stack([np.bincount(new[l], g[l], self.R) for l in range(len(g))]); lim = .02 * load.mean()
        while True:
            best = None
            for l in range(len(g)):
                a, b = int(load[l].argmax()), int(load[l].argmin()); d = load[l, a] - load[l, b]
                if d < lim or min(left[a], left[b]) < 1: continue
                x, y = np.nonzero(new[l] == a)[0], np.nonzero(new[l] == b)[0]; m = g[l, x][:, None] - g[l, y][None]; k = np.abs(m - d / 2); i, j = np.unravel_index(k.argmin(), k.shape); gain = min(m[i, j], d - m[i, j])
                if gain > lim / 4 and (best is None or gain > best[0]): best = (gain, l, x[i], y[j], a, b, m[i, j])
            if not best: break
            _, l, i, j, a, b, m = best; new[l, i], new[l, j] = b, a; load[l, a] -= m; load[l, b] += m; left[a] -= 1; left[b] -= 1; moved += 1
        return new if moved else None
