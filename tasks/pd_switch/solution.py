"""Starting point: fixed configuration, 1 prefill GPU + 3 decode GPUs per node."""


class Scheduler:
    def __init__(self, n_ranks, node_size, max_d_conc, max_f_conc, hbm_kv_tokens):
        self.n_ranks = n_ranks
        self.node_size = max(1, node_size)
        self.roles = ["P" if (r % self.node_size == 0) else "D" for r in range(n_ranks)]

    def step(self, state):
        return {
            "roles": list(self.roles),
            "route_fast": [],
            "migrate_kv": [],
        }
