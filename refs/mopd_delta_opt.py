"""Reference: DRAM delta pre-staging + queue-depth amortized switching + preemptive FIFO-head drain."""
from collections import Counter


class ExpertScheduler:
    def __init__(self, n_inst, n_experts, k_hbm, k_dram, expert_bytes, delta_bytes):
        self.n_inst = n_inst
        self.n_experts = n_experts
        self.k_hbm = k_hbm
        self.k_dram = k_dram
        self.seen_counts = Counter()

    def step(self, now_us, resident, dram_ready, inst_free_us, fifo_head, pending_reqs):
        for q in pending_reqs:
            self.seen_counts[q["expert"]] += 1

        q_by_exp = {}
        for q in pending_reqs:
            q_by_exp.setdefault(q["expert"], []).append(q)

        pending_exps = sorted(q_by_exp.keys(), key=lambda e: (-any(q["blocks_fifo_head"] for q in q_by_exp[e]), -len(q_by_exp[e]), -self.seen_counts[e]))
        all_hot = [e for e, _ in self.seen_counts.most_common(self.n_experts)]
        dram_want = []
        for e in pending_exps + all_hot + list(range(self.n_experts)):
            if e not in dram_want:
                dram_want.append(e)
            if len(dram_want) == self.k_dram:
                break

        dram_set = set(dram_ready)
        all_res = {e for row in resident for e in row}
        switches = {}
        assign = {}
        used = set()

        free_idle = []
        for r in range(self.n_inst):
            if inst_free_us[r] > 1e-6:
                continue
            cands = []
            for e in resident[r]:
                avail = [q for q in q_by_exp.get(e, []) if q["id"] not in used]
                if avail:
                    has_head = any(q["blocks_fifo_head"] for q in avail)
                    cands.append((has_head, len(avail), e, avail))
            if cands:
                cands.sort(reverse=True)
                _, _, exp, avail = cands[0]
                batch = [q["id"] for q in avail]
                used.update(batch)
                assign[r] = batch
            else:
                free_idle.append(r)

        targeted = set(all_res)
        for r in free_idle:
            best_e = None
            best_key = None
            for e, qs in q_by_exp.items():
                avail = [q for q in qs if q["id"] not in used]
                if not avail or e in targeted:
                    continue
                is_head = any(q["blocks_fifo_head"] for q in avail)
                in_dram = e in dram_set
                if is_head or (in_dram and len(avail) >= 2) or len(avail) >= 4 or len(pending_reqs) <= 6:
                    key = (is_head, in_dram, len(avail))
                    if best_key is None or key > best_key:
                        best_key = key
                        best_e = e
            if best_e is not None:
                slot = min(range(self.k_hbm), key=lambda s: (len(q_by_exp.get(resident[r][s], [])), self.seen_counts[resident[r][s]]))
                switches[r] = (slot, best_e)
                targeted.add(best_e)

        return {"dram_pool": dram_want, "switches": switches, "assign": assign}
