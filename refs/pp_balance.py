"""1F1B with a time-balanced contiguous split and as few recomputed layers as memory allows (first stage tightest)."""
import itertools, importlib.util, sys
from pathlib import Path
import gpu
sp = importlib.util.spec_from_file_location("pp_base", Path(__file__).resolve().parents[1] / "tasks/pp2/solution.py"); B = importlib.util.module_from_spec(sp); sp.loader.exec_module(B)
P, A = gpu.C["pp"], gpu.C["pp"]["act_bytes"]
def plan(p):
    k, n, R, m = p["kinds"], len(p["kinds"]), p["gpus"], p["microbatches"]; best = None
    def stage(r, a, b):
        L = list(range(a, b)); inf = min(R - r, m)
        for nr in range(len(L) + 1):
            rc = set(sorted(L, key=lambda i: k[i] != "heavy")[:nr]); K = [k[i] + ("_rc" if i in rc else "") for i in L]; st = sum(6 * P[k[i]]["param_bytes"] for i in L)
            if st + inf * (A + sum(P[q]["saved_bytes"] + A for q in K)) + max(P[q]["bwd_peak_extra_bytes"] for q in K) + 2 * A <= p["memory_gib"] * 2**30: return sum(P[q]["fwd_us"] + P[q]["bwd_us"] for q in K), L, rc
    C = {(r, a, b): stage(r, a, b) for r in range(R) for a in range(n) for b in range(a + 1, min(n, a + 13) + 1)}
    for c in itertools.combinations(range(1, n), R - 1):
        e = (0,) + c + (n,); s = [C.get((r, e[r], e[r + 1])) for r in range(R)]
        if all(s): t = (max(x[0] for x in s), sum(x[0] for x in s)); best = (t, s) if best is None or t < best[0] else best
    return {"stages": [x[1] for x in best[1]], "rc": [x[2] for x in best[1]], "m": m}
def train_step(g, plan):
    import emu
    f, rc = g.forward, plan["rc"][emu.rank()]; g.forward = lambda L, mb, x, recompute=(): f(L, mb, x, recompute=rc); B.train_step(g, plan)
