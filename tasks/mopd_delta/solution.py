"""Starting point: each idle GPU takes the model with the longest queue (or stays on its current one)."""


class ExpertScheduler:
    def __init__(self, n_ranks, node_size, n_experts, k_hbm, k_dram, expert_bytes, delta_bytes):
        self.R = n_ranks
        self.E = n_experts

    def step(self, state):
        q = list(state["queue_lens"])
        r = state.get("active_rank", 0)
        targets = [state["hbm"][i][-1] for i in range(self.R)]
        # Pick expert with largest queue (or stay on current HBM expert if queued)
        cur = state["hbm"][r][-1]
        if q[cur] > 0:
            targets[r] = cur
        else:
            targets[r] = max(range(self.E), key=lambda e: q[e])
        return {
            "targets": targets,
            "stage_dram": [[] for _ in range(self.R)],
            "prefetch_hbm": [None] * self.R,
        }
