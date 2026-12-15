"""Reference online ExpertScheduler for mopd_delta (v5):
1. Locality & FIFO-head-aware target selection: serves local HBM hits first, avoids redundant
   concurrent cold loads of the same expert, and prioritizes FIFO-head blockers.
2. Async HBM prefetch overlap: while rank r scores its current batch (~35-60 ms), prefetches the
   next highest-priority DRAM-staged expert into rank r's spare HBM slot on io_stream.
3. Disciplined background DRAM pre-staging: keeps each node's DRAM pool stocked with hot/queued
   experts without starving foreground cold misses on the shared node SSD.
"""


class ExpertScheduler:
    def __init__(self, n_ranks, node_size, n_experts, k_hbm, k_dram, expert_bytes, delta_bytes):
        self.R = n_ranks
        self.node_size = max(1, node_size)
        self.n_nodes = max(1, n_ranks // self.node_size)
        self.E = n_experts
        self.k_hbm = k_hbm
        self.k_dram = k_dram
        self.seen = [0] * n_experts

    def step(self, state):
        r_cur = state.get("active_rank", 0)
        node_cur = r_cur // self.node_size
        q = list(state["queue_lens"])
        fifo_head = state["fifo_head_experts"]
        hbm = state["hbm"]
        dram_ready = [set(d) for d in state["dram"]]
        dram_inflight = [set(d) for d in state["dram_inflight"]]
        d_bytes = state.get("delta_bytes", [1] * self.E)

        for e in range(self.E):
            if q[e] > 0:
                self.seen[e] += 1

        node_dram_ready = [set().union(*(dram_ready[i] for i in range(n * self.node_size, (n + 1) * self.node_size)))
                           for n in range(self.n_nodes)]
        node_dram_any = [set().union(*(dram_ready[i] | dram_inflight[i] for i in range(n * self.node_size, (n + 1) * self.node_size)))
                         for n in range(self.n_nodes)]
        node_hbm = [set().union(*(set(hbm[i]) for i in range(n * self.node_size, (n + 1) * self.node_size)))
                    for n in range(self.n_nodes)]
        all_dram_ready = set().union(*dram_ready)
        all_dram_any = set().union(*node_dram_any)

        def score_expert(e):
            is_fh = 1 if e in fifo_head else 0
            if e in hbm[r_cur]:
                tier = 5
            elif e in node_dram_ready[node_cur]:
                tier = 4
            elif e in all_dram_ready:
                tier = 3
            elif e in node_hbm[node_cur]:
                tier = 2
            elif e in dram_inflight[r_cur]:
                tier = 1
            else:
                tier = 0
            # Strongly prefer warm tiers & FIFO-head blockers; avoid cold SSD miss when warm work exists!
            warm = 1 if tier >= 3 else 0
            return (is_fh and warm, warm, is_fh, tier, q[e], -d_bytes[e])

        targets = [hbm[i][-1] for i in range(self.R)]
        queued = [e for e in range(self.E) if q[e] > 0]
        chosen = hbm[r_cur][-1]
        if queued:
            chosen = max(queued, key=score_expert)
            targets[r_cur] = chosen

        # Async HBM prefetch for r_cur into its second HBM slot while r_cur scores `chosen`
        prefetch_hbm = [None] * self.R
        if self.k_hbm >= 2:
            pf_cands = [e for e in queued if e != chosen and e not in hbm[r_cur] and e in all_dram_ready]
            if pf_cands:
                pf_cands.sort(
                    key=lambda e: (1 if e in fifo_head else 0, 1 if e in node_dram_ready[node_cur] else 0, q[e], -d_bytes[e]),
                    reverse=True,
                )
                prefetch_hbm[r_cur] = pf_cands[0]

        # Background DRAM pre-staging: only stage when node SSD has NO in-flight staging, picking hottest un-staged experts
        stage_dram = [[] for _ in range(self.R)]
        chosen_is_cold = (chosen in queued and chosen not in hbm[r_cur] and chosen not in all_dram_ready and chosen not in node_hbm[node_cur])
        for n in range(self.n_nodes):
            if n == node_cur and chosen_is_cold:
                continue  # don't compete with foreground cold miss on this node's SSD!
            n_ranks = list(range(n * self.node_size, (n + 1) * self.node_size))
            if sum(len(dram_inflight[i]) for i in n_ranks) >= 1:
                continue
            # Prefer queued experts not yet in cluster DRAM (excluding `chosen` if just loaded), then hottest seen
            cands = [e for e in queued if e != chosen and e not in all_dram_any and e not in node_hbm[n]]
            if not cands:
                cands = [e for e in range(self.E) if e not in all_dram_any and self.seen[e] >= 2]
            if not cands:
                continue
            cands.sort(key=lambda e: (1 if e in fifo_head else 0, q[e], self.seen[e], -d_bytes[e]), reverse=True)
            pick = cands[0]
            dst_r = min(n_ranks, key=lambda i: len(dram_ready[i]) + len(dram_inflight[i]))
            if len(dram_ready[dst_r]) + len(dram_inflight[dst_r]) < self.k_dram:
                stage_dram[dst_r].append(pick)
                all_dram_any.add(pick)

        return {
            "targets": targets,
            "stage_dram": stage_dram,
            "prefetch_hbm": prefetch_hbm,
        }
