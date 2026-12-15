"""Context parallel: one 128K packed row on 4 GPUs, one layer (causal attention + MoE experts), fwd + bwd."""
import numpy as np
import emu, gpu  # noqa: E401
R, S, WALL_S, H = 4, 131072, 60, 2048
TOKEN_BYTES = 10 * H   # activations one layer keeps for backward, per token (experts recomputed)


def cases(seed):
    rng = np.random.default_rng([seed, 33]); f = lambda m, s, lo, hi: int(np.clip(rng.lognormal(np.log(m), s), lo, hi))  # noqa: E731
    for name, heads, gen in (("one_document", [S], None), ("one_long_many_short", [f(64000, .2, 40000, 90000)], lambda: f(700, 1., 64, 8000)), ("two_long_many_short", [f(38000, .2, 25000, 52000) for _ in range(2)], lambda: f(900, 1., 64, 8000)),
                             ("long_documents", [], lambda: f(9000, .7, 1000, 40000)), ("short_documents", [], lambda: f(600, 1., 64, 8000)), ("mixed", [], lambda: f(*((16000, .3, 8000, 30000) if rng.random() < .15 else (500, .8, 64, 4000))))):
        L = list(heads)
        while sum(L) < S:
            L.append(min(gen(), S - sum(L)))
        L = [L[i] for i in rng.permutation(len(L))]; yield {"name": name, "seed": seed, "lens": L, "x": rng.standard_normal(S), "max_tokens": int(S / R * rng.uniform(1.04, 1.35))}


class Layer:
    """building blocks of one transformer layer. A shard is (segments, values); a segment (a, b) is the token range a..b-1"""

    def __init__(self, case):
        self.x, self.max_tokens = case["x"], case["max_tokens"]; self.start = np.repeat(np.cumsum([0] + case["lens"][:-1]), case["lens"])

    def load(self, segs):
        """this GPU's input tokens"""
        segs = [(int(a), int(b)) for a, b in segs if b > a]; self._hold(segs); return segs, [self.x[a:b].copy() for a, b in segs]

    def _hold(self, segs):
        if getattr(self, "mem", None): emu.free(self.mem)
        n = sum(b - a for a, b in segs); self.mem = emu.alloc(TOKEN_BYTES * n, f"the activations of {n} tokens (at most {self.max_tokens} fit)")

    def mlp(self, shard):
        """MoE experts (fwd + bwd): time is proportional to the number of tokens"""
        assert emu._me().cur == "compute", "mlp must run on the default compute stream"
        emu.kernel("mlp", gpu.mlp_us(sum(b - a for a, b in shard[0]))); return shard[0], [2 * v for v in shard[1]]

    def exchange(self, shard, new_segs):
        """optional: move tokens between GPUs so that this GPU holds new_segs (forward, and the gradients back)"""
        al = emu.dist._coll("segments", (shard, [(int(a), int(b)) for a, b in new_segs if b > a]), 0, list, us=lambda a: 0.0); own, full = np.full(S, -1), np.full(S, np.nan)
        for r, ((sg, v), _) in enumerate(al):
            for (a, b), u in zip(sg, v): own[a:b] = r; full[a:b] = u
        n = lambda d: sum(int((own[a:b] == emu.rank()).sum()) for a, b in al[d][1])  # noqa: E731
        sb = [2.0 * H * n(d) for d in range(emu.world_size())]; [emu.dist.all_to_all([0] * len(sb), sb, k) for k in ("exchange_fwd", "exchange_bwd")]
        self._hold(al[emu.rank()][1]); return al[emu.rank()][1], [full[a:b].copy() for a, b in al[emu.rank()][1]]

    def attention(self, shard):
        """causal attention inside each document (fwd + bwd). Keys/values of all GPUs are all-gathered first; queries are this GPU's tokens.
        A segment that spans several documents is cut at the boundaries."""
        al = emu.dist._coll("all_gather_kv", shard, 0, list, us=lambda a: 2 * gpu.comm_us("all_gather", R * 2 * 2 * 128 * 4 * max(sum(b - a for a, b in s[0]) for s in a))); kv = np.full(S, np.nan)
        for sg, v in al:
            for (a, b), u in zip(sg, v): kv[a:b] = u
        c = np.concatenate([[0.0], np.cumsum(kv)]); out, cut = [], []
        for a, b in shard[0]:
            st = self.start[a:b]; out.append(c[a + 1:b + 1] - c[st]); e = [a] + [int(i) + a + 1 for i in np.nonzero(np.diff(st))[0]] + [b]; cut += [(int(self.start[u]), u, v) for u, v in zip(e, e[1:])]
        assert emu._me().cur == "compute", "attention must run on the default compute stream"
        emu.kernel("attention", gpu.attention_us(cut), {"pieces": len(cut)}); return shard[0], out


def run(sol, case):
    def main():
        lay = Layer(case); sg, v = sol.layer(lay, list(case["lens"])); emu.dist.barrier(); return sg, v
    out, p = emu.run(main, R, gpu.comm_us, a2a_us=gpu.a2a_us, seed=case["seed"], capacity=case["max_tokens"] * TOKEN_BYTES); n, y = np.zeros(S, int), np.zeros(S)
    for sg, v in out:
        for (a, b), u in zip(sg, v): n[a:b] += 1; y[a:b] = u
    st = np.repeat(np.cumsum([0] + case["lens"][:-1]), case["lens"]); c = np.concatenate([[0.0], np.cumsum(case["x"])]); ref = 2 * (c[1:] - c[st])
    assert (n == 1).all(), f"{int((n == 0).sum())} tokens missing, {int((n > 1).sum())} computed twice"; assert np.allclose(y, ref, atol=1e-6), "wrong output"
    return p.total / 1e3, p
