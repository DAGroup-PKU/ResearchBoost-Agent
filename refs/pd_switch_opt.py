"""Reference: lookahead P/D hot-switching with hysteresis + FIFO straggler promotion to fast lane."""


class Scheduler:
    def __init__(self, n_inst, n_groups, switch_us, tick_us, fast_max_conc, decode_max_conc, prefill_max_batch):
        self.n_inst = n_inst
        self.n_groups = n_groups
        self.switch_us = switch_us
        self.tick_us = tick_us
        self.fast_max_conc = fast_max_conc
        self.decode_max_conc = decode_max_conc
        self.prefill_max_batch = prefill_max_batch
        self.last_switch_us = [-1e9] * n_inst

    def step(self, now_us, roles, inst_free_us, fifo_head, active_trajs):
        new_roles = list(roles)

        pf_ready = [t for t in active_trajs if t["phase"] == "prefill"]
        dc_ready = [t for t in active_trajs if t["phase"] == "decode"]
        soon_pf_tok = sum(t["rem_tok"] for t in pf_ready) + sum(
            600 for t in active_trajs if t["phase"] == "tool" and t["est_tool_rem_us"] <= 3000.0
        )
        soon_dc_cnt = len(dc_ready) + len(pf_ready)

        pf_ready.sort(key=lambda t: (not t["blocks_fifo_head"], t["group"], -t["rem_tok"]))
        dc_ready.sort(key=lambda t: (not t["blocks_fifo_head"], t["group"], -t["rem_tok"]))

        # Opening reprefill burst: favor prefill; mid/late iteration: favor decode + 1-2 fast lanes for tail
        if now_us < 2000.0 and soon_pf_tok > 30000:
            n_fast = 0
            n_pf = 6
        elif len(active_trajs) <= 12:
            n_fast = 2
            n_pf = 1 if (soon_pf_tok > 0 or any(t["phase"] == "tool" for t in active_trajs)) else 0
        else:
            n_fast = 1 if any(t["blocks_fifo_head"] for t in dc_ready) else 0
            rem = self.n_inst - n_fast
            pf_work = soon_pf_tok * 0.65
            dc_work = max(1, soon_dc_cnt) * 450.0
            frac = pf_work / max(1.0, pf_work + dc_work)
            n_pf = max(1 if (soon_pf_tok > 0 or any(t["phase"] == "tool" for t in active_trajs)) else 0,
                       min(rem - (1 if soon_dc_cnt > 0 else 0), round(rem * frac)))
        n_dc = self.n_inst - n_fast - n_pf

        cur_pf = [r for r in range(self.n_inst) if new_roles[r] == "prefill"]
        cur_dc = [r for r in range(self.n_inst) if new_roles[r] == "decode"]
        cur_fast = [r for r in range(self.n_inst) if new_roles[r] == "fast"]

        def can_switch(r):
            return inst_free_us[r] <= 1e-6 and (now_us - self.last_switch_us[r] >= 3500.0)

        while len(cur_fast) < n_fast:
            cands = [r for r in (cur_dc + cur_pf) if can_switch(r)]
            if not cands:
                break
            r = cands[0]
            new_roles[r] = "fast"
            self.last_switch_us[r] = now_us
            (cur_dc if r in cur_dc else cur_pf).remove(r)
            cur_fast.append(r)

        while len(cur_pf) < n_pf and (cur_dc or cur_fast):
            cands = [r for r in (cur_dc + cur_fast) if can_switch(r)]
            if not cands or (len(cur_pf) > 0 and soon_pf_tok < 8000):
                break
            r = cands[0]
            new_roles[r] = "prefill"
            self.last_switch_us[r] = now_us
            (cur_dc if r in cur_dc else cur_fast).remove(r)
            cur_pf.append(r)

        while len(cur_dc) < n_dc and len(cur_pf) > n_pf:
            cands = [r for r in cur_pf if can_switch(r)]
            if not cands or (len(cur_pf) <= 2 and soon_pf_tok > 3000):
                break
            r = cands[0]
            new_roles[r] = "decode"
            self.last_switch_us[r] = now_us
            cur_pf.remove(r)
            cur_dc.append(r)

        assign = {}
        for r in range(self.n_inst):
            if inst_free_us[r] > 1e-6 or new_roles[r] != roles[r]:
                continue
            rl = new_roles[r]
            if rl == "fast" and dc_ready:
                batch = [t["id"] for t in dc_ready[:self.fast_max_conc]]
                dc_ready = dc_ready[len(batch):]
                assign[r] = batch
            elif rl == "prefill" and pf_ready:
                batch, tok = [], 0
                for t in list(pf_ready):
                    if tok + t["rem_tok"] <= self.prefill_max_batch:
                        batch.append(t["id"])
                        tok += t["rem_tok"]
                        pf_ready.remove(t)
                if not batch and pf_ready:
                    batch.append(pf_ready.pop(0)["id"])
                assign[r] = batch
            elif rl == "decode" and dc_ready:
                batch = [t["id"] for t in dc_ready[:self.decode_max_conc]]
                dc_ready = dc_ready[len(batch):]
                assign[r] = batch

        return {"roles": new_roles, "assign": assign}
