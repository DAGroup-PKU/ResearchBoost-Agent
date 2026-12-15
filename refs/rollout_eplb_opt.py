"""Reference: global rollout count aggregation + greedy cross-node shuffle + per-layer intra-node temp replication."""
import numpy as np
import emu
from emu import dist


class RolloutEPLB:
    def __init__(self, rank, world_size, node_size, n_experts, n_layers, spare_gib, expert_gib):
        self.me = rank
        self.R = world_size
        self.NODE = node_size
        self.E = n_experts
        self.L = n_layers
        self.expert_bytes = int(round(expert_gib * 2**30))
        self.max_rep = max(0, int(spare_gib // expert_gib))
        self.global_counts = None

    def before_step(self, step, local_counts, owner):
        tot = np.array(local_counts, dtype=np.int64)
        dist.all_reduce(tot)
        self.global_counts = tot

        # Check if cross-node load imbalance justifies an expert shuffle (bounded by spare_gib!)
        new_owner = owner.copy()
        changed = False
        recv_cnt = np.zeros(self.R, dtype=int)
        for l in range(self.L):
            load = np.bincount(new_owner[l], weights=tot[l], minlength=self.R)
            n0 = load[:self.NODE].sum()
            n1 = load[self.NODE:].sum()
            if max(n0, n1) / max(1.0, min(n0, n1)) > 1.12 and self.max_rep >= 1:
                for _ in range(2):
                    load = np.bincount(new_owner[l], weights=tot[l], minlength=self.R)
                    hi_r = int(np.argmax(load))
                    lo_r = int(np.argmin(load))
                    if recv_cnt[hi_r] >= self.max_rep or recv_cnt[lo_r] >= self.max_rep:
                        break
                    if load[hi_r] - load[lo_r] < 0.12 * load.mean():
                        break
                    hi_exps = np.where(new_owner[l] == hi_r)[0]
                    lo_exps = np.where(new_owner[l] == lo_r)[0]
                    e_hi = int(hi_exps[np.argmax(tot[l, hi_exps])])
                    e_lo = int(lo_exps[np.argmin(tot[l, lo_exps])])
                    if tot[l, e_hi] > tot[l, e_lo] * 1.5:
                        new_owner[l, e_hi] = lo_r
                        new_owner[l, e_lo] = hi_r
                        recv_cnt[hi_r] += 1
                        recv_cnt[lo_r] += 1
                        changed = True
                    else:
                        break
        return new_owner if changed else None

    def train_layer(self, layer, local_counts, owner_l, run_moe):
        tot = self.global_counts[layer]
        dt = owner_l.copy()
        my_node = self.me // self.NODE
        temp_reps = []
        rep_handles = []

        if self.max_rep >= 1:
            # Within each node, if one rank is much hotter than its coolest peer, stream its hottest expert to the peer
            for nid in range(self.R // self.NODE):
                base = nid * self.NODE
                ranks = list(range(base, base + self.NODE))
                loads = {r: float(tot[owner_l == r].sum()) for r in ranks}
                hi = max(ranks, key=lambda r: loads[r])
                lo = min(ranks, key=lambda r: loads[r])
                if loads[hi] > loads[lo] * 1.18:
                    hi_exps = np.where(owner_l == hi)[0]
                    hot_e = int(hi_exps[np.argmax(tot[hi_exps])])
                    if tot[hot_e] > 2000:
                        if self.me == hi:
                            w_send = dist.isend(np.zeros(1), lo, nbytes=self.expert_bytes)
                            w_send.wait()
                        elif self.me == lo:
                            rep_handles.append(emu.alloc(self.expert_bytes, "temp_rep"))
                            buf = np.zeros(1)
                            w_recv = dist.irecv(buf, hi, nbytes=self.expert_bytes)
                            w_recv.wait()
                            temp_reps.append(hot_e)
                        # Route half the ranks' tokens for hot_e to lo, half to hi
                        if self.me % 2 == 1:
                            dt[hot_e] = lo

        run_moe(dt, temp_replicas=temp_reps)
        for h in rep_handles:
            emu.free(h)
