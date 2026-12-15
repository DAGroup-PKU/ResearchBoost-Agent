"""Reference online Scheduler for pd_switch (v5): elastic P/D/F switching + speculative straggler isolation.

Purely online (zero ground-truth d_rem usage):
  1. Converts lightly-loaded/idle P ranks into speculative "F" ranks during decode tails and
     re-expands P ranks during heavy prefill bursts (with hysteresis to avoid graph recapture thrash).
  2. Maintains speculative "F" ranks at low concurrency (<= 2..4) for FIFO-head blockers & long-tail
     trajectories (ranked by noisy est_d_rem + est_turns_left * est_d), keeping verify in the
     HBM-bound speculative sweet spot while spreading standard trajectories across D ranks.
"""


class Scheduler:
    def __init__(self, n_ranks, node_size, max_d_conc, max_f_conc, hbm_kv_tokens):
        self.R = n_ranks
        self.node_size = max(1, node_size)
        self.max_d = max_d_conc
        self.max_f = max_f_conc
        self.hbm_kv = hbm_kv_tokens
        self.last_switch_ms = [-1e9] * n_ranks

    def step(self, state):
        now_ms = state["now_ms"]
        roles = list(state["roles"])
        conc = list(state["rank_conc"])
        kv = list(state["rank_kv"])
        pf_tok = state["prefill_q_tokens"]
        fifo_head = state["fifo_head"]
        active = state["active"]

        n_p = sum(1 for x in roles if x == "P")
        tot_dec = sum(conc)

        # 1. Elastic P count: 2-3 P during heavy prefill waves, shrink to 1 P when prefill queue is empty
        if pf_tok >= 24000:
            want_p = min(3, self.R - 4)
        elif pf_tok >= 6000:
            want_p = 2
        elif pf_tok == 0 and tot_dec >= 2:
            want_p = 1
        else:
            want_p = max(1, min(2, n_p))

        # Scale P up/down with 60ms cooldown
        if n_p < want_p:
            cands = [r for r in range(self.R) if roles[r] in ("D", "F") and conc[r] == 0 and now_ms - self.last_switch_ms[r] >= 60.0]
            cands.sort(key=lambda r: (0 if r % self.node_size == 0 else 1, 0 if roles[r] == "D" else 1))
            for r in cands[: want_p - n_p]:
                roles[r] = "P"
                self.last_switch_ms[r] = now_ms
                n_p += 1
        elif n_p > want_p:
            cands = [r for r in range(self.R) if roles[r] == "P" and now_ms - self.last_switch_ms[r] >= 60.0]
            cands.sort(key=lambda r: (0 if r % self.node_size != 0 else 1, -r))
            for r in cands[: n_p - want_p]:
                roles[r] = "F"
                self.last_switch_ms[r] = now_ms
                n_p -= 1

        # 2. Convert low-concurrency D ranks (conc <= max_f) to speculative "F" ranks to accelerate decode!
        # Whenever total decode concurrency fits across F lanes (<= 4 per GPU), F speculative decoding strictly wins!
        n_f = sum(1 for x in roles if x == "F")
        # Keep at least 2 D ranks if concurrency is high; otherwise promote more ranks to F
        min_d = 2 if tot_dec > (self.R - n_p) * 3 else 0
        n_d = sum(1 for x in roles if x == "D")
        if n_d > min_d:
            d_cands = [r for r in range(self.R) if roles[r] == "D" and conc[r] <= self.max_f and now_ms - self.last_switch_ms[r] >= 40.0]
            d_cands.sort(key=lambda r: (conc[r], kv[r]))
            for r in d_cands[: n_d - min_d]:
                roles[r] = "F"
                self.last_switch_ms[r] = now_ms
                n_f += 1
                n_d -= 1

        # 3. Route FIFO-head & long-tail trajectories to speculative F lanes
        route_fast = []
        for t in active:
            if t["phase"] in ("prefill_q", "tool"):
                is_head = (t["gid"] <= fifo_head + 2)
                est_work = t["est_d_rem"] + max(0.0, t["est_turns_left"] - 1.0) * t["est_d"]
                if is_head or est_work >= 180.0:
                    route_fast.append(t["tid"])

        # 4. Migrate stragglers from D -> lightly-loaded F ranks (preferring conc <= 2 sweet spot & same-node NVLink)
        migrate_kv = []
        f_cands = [r for r in range(self.R) if roles[r] == "F" and conc[r] < min(3, self.max_f)]
        if f_cands:
            dec_on_d = [
                t for t in active
                if t["phase"] == "decode" and 0 <= t["rank"] < self.R and roles[t["rank"]] == "D"
                and t["est_d_rem"] >= 64.0
            ]
            dec_on_d.sort(
                key=lambda t: (
                    1 if t["gid"] <= fifo_head else 0,
                    t["est_d_rem"] + max(0.0, t["est_turns_left"] - 1.0) * t["est_d"],
                ),
                reverse=True,
            )
            for t in dec_on_d:
                src = t["rank"]
                avail = [dr for dr in f_cands if conc[dr] < min(3, self.max_f) and kv[dr] + t["kv_tok"] <= self.hbm_kv]
                if not avail:
                    break
                avail.sort(key=lambda dr: (conc[dr], 0 if dr // self.node_size == src // self.node_size else 1, kv[dr]))
                dst = avail[0]
                migrate_kv.append((t["tid"], dst))
                conc[dst] += 1
                kv[dst] += t["kv_tok"]

        return {
            "roles": roles,
            "route_fast": route_fast,
            "migrate_kv": migrate_kv,
        }
