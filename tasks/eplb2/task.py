"""EPLB in training: 4 GPUs, 256 experts, Megatron all-to-all MoE layers; popularity drifts. One case = 40 steps of 3 layers."""
import numpy as np
import emu, gpu  # noqa: E401
R, E, LAYERS, STEPS, ROWS, WALL_S = 4, 256, 3, 40, 131072, 120
EXPERT_BYTES = 3 * 3072 * 1024 * 10   # bf16 weight + fp32 master + bf16 moments


def cases(seed):
    for i, (name, drift, jump) in enumerate((("stable", .01, 0), ("drifting", .12, 0), ("data_switch_at_step_20", .02, 20))):
        rng = np.random.default_rng([seed, i, 22]); N = np.zeros((STEPS, LAYERS, R, E), int)
        for l in range(LAYERS):
            new = lambda: rng.normal(0, .95, E) + np.repeat(rng.normal(0, .35, R), E // R)  # noqa: E731
            z = new()
            for t in range(STEPS):
                z = new() if jump and t == jump else z * np.sqrt(1 - drift**2) + drift * rng.normal(0, 1.0, E)
                for r in range(R):
                    p = np.exp(z + rng.normal(0, .25, E)); N[t, l, r] = rng.multinomial(ROWS, p / p.sum())
        yield {"name": name, "seed": seed, "N": N, "spare_gib": float(rng.uniform(1.0, 3.5))}


def run(sol, case):
    N = case["N"]

    def main():
        me = emu.rank(); owner = np.tile(np.arange(E) // (E // R), (LAYERS, 1)); pol = sol.Rebalancer(me, R, E, LAYERS, case["spare_gib"], EXPERT_BYTES / 2**30)
        for t in range(STEPS):
            for l in range(LAYERS):
                with emu.record_function(f"step{t}/layer{l}"):
                    gpu.moe_train_layer("B", N[t, l, me], owner[l])
            new = pol.after_step(t, N[t, :, me].copy(), owner.copy())
            chk = emu.dist._coll("placement_check", None if new is None else np.asarray(new, int).tolist(), 0, list, us=lambda a: 0.0)
            assert all(c == chk[0] for c in chk), "GPUs returned different placements"
            if new is not None:
                new = np.asarray(new, int); assert new.shape == owner.shape and all((np.bincount(o, minlength=R) == E // R).all() for o in new), "every GPU must own exactly 64 experts per layer"
                emu.transient(EXPERT_BYTES * int(((owner != me) & (new == me)).sum()), "experts being received"); emu.dist.all_to_all([0] * R, [EXPERT_BYTES * int(((owner == me) & (new == d) & (d != me)).sum()) for d in range(R)], "move_experts"); owner = new
    _, p = emu.run(main, R, gpu.comm_us, a2a_us=gpu.a2a_us, seed=case["seed"], capacity=case["spare_gib"] * 2**30)
    return p.total / 1e3 / STEPS, p
