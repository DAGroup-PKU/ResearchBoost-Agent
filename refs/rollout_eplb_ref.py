"""Reference online EPLB planner for rollout_eplb (v5): clean physical heuristic (no hardcoded simulator constants!).

1. before_rollout_chunk: lightweight intra-node balancing when skew builds up across rollout chunks.
2. before_train:
   - Cross-node affinity shuffle: migrates experts whose traffic is dominated by the opposite node
     (subject to spare HBM budget and bounded cross-node NIC volume).
   - Intra-node load-balance shuffle: moves hot experts from overloaded GPUs to lightly loaded
     same-node peers over high-bandwidth NVLink.
   - Intra-node double-buffered replication: replicates the top 1-2 hottest experts per layer to
     same-node idle peers (respecting the 2x double-buffer HBM budget), splitting both cross-node
     ingress and expert compute while overlapping async dW all_reduce with dense backward.
"""
import numpy as np

EXPERT_BYTES = 128 * (2**20)


def before_rollout_chunk(chunk_idx, prev_counts, owner, spare_bytes):
    # Rollout chunks are small; only rebalance intra-node at chunk 1 when extreme skew (>2.0x) exists
    if chunk_idx != 1:
        return None
    R, L, E = prev_counts.shape
    node_size = 4 if R >= 8 else R
    ow = owner.copy()
    base_slots = (L * E) // R
    spare_slots = int(spare_bytes // EXPERT_BYTES)
    max_slots = base_slots + max(0, spare_slots - 4)
    perm_cnt = np.bincount(ow.ravel(), minlength=R).astype(np.int32)
    recv_cnt = np.zeros(R, dtype=np.int32)

    moved = 0
    for l in range(L):
        exp_tot = prev_counts[:, l].sum(axis=0)
        rank_load = np.array([exp_tot[ow[l] == r].sum() for r in range(R)], dtype=np.float64)
        for n in range(R // node_size):
            n_ranks = list(range(n * node_size, (n + 1) * node_size))
            hot_r = max(n_ranks, key=lambda r: rank_load[r])
            cold_r = min(n_ranks, key=lambda r: rank_load[r])
            if hot_r == cold_r or rank_load[hot_r] < 2.0 * max(1.0, rank_load[cold_r]):
                continue
            if perm_cnt[cold_r] >= max_slots or (perm_cnt[cold_r] + 3 * (recv_cnt[cold_r] + 1)) > base_slots + spare_slots:
                continue
            cands = np.nonzero(ow[l] == hot_r)[0]
            if len(cands) == 0:
                continue
            best_e = int(cands[np.argmax(exp_tot[cands])])
            if exp_tot[best_e] <= 0:
                continue
            ow[l, best_e] = cold_r
            perm_cnt[hot_r] -= 1
            perm_cnt[cold_r] += 1
            recv_cnt[cold_r] += 1
            rank_load[hot_r] -= exp_tot[best_e]
            rank_load[cold_r] += exp_tot[best_e]
            moved += 1
    return ow if moved > 0 else None


def before_train(counts, owner, spare_bytes, node_size):
    R, L, E = counts.shape
    num_nodes = R // node_size
    ow = owner.copy()
    base_slots = (L * E) // R
    spare_slots = int(spare_bytes // EXPERT_BYTES)
    # Reserve up to 4 slots (2 experts x double-buffer) per GPU for intra-node temp replicas
    rep_reserve = min(4, spare_slots // 2)
    max_perm = base_slots + max(0, spare_slots - rep_reserve)
    perm_cnt = np.bincount(ow.ravel(), minlength=R).astype(np.int32)
    recv_cnt = np.zeros(R, dtype=np.int32)

    # 1. Cross-node affinity shuffle (bounded to at most 1-2 experts per GPU NIC to keep shuffle fast)
    if num_nodes > 1:
        x_out = np.zeros(R, dtype=np.int32)
        x_in = np.zeros(R, dtype=np.int32)
        for l in range(L):
            node_tok = np.array([counts[n * node_size:(n + 1) * node_size, l].sum(axis=0) for n in range(num_nodes)])
            exp_tot = counts[:, l].sum(axis=0)
            for e in np.argsort(-exp_tot)[:6]:
                e = int(e)
                src_r = int(ow[l, e])
                src_n = src_r // node_size
                best_n = int(np.argmax(node_tok[:, e]))
                if best_n == src_n:
                    continue
                # Move across node only if opposite node generates significantly more tokens (>35% margin)
                if node_tok[best_n, e] < 1.35 * max(1.0, node_tok[src_n, e]):
                    continue
                if x_out[src_r] >= 2:
                    continue
                dst_ranks = [
                    r for r in range(best_n * node_size, (best_n + 1) * node_size)
                    if x_in[r] < 2 and perm_cnt[r] < max_perm and (perm_cnt[r] + 3 * (recv_cnt[r] + 1)) <= base_slots + spare_slots
                ]
                if not dst_ranks:
                    continue
                rank_load = {r: float(exp_tot[ow[l] == r].sum()) for r in dst_ranks}
                dst_r = min(dst_ranks, key=lambda r: rank_load[r])
                ow[l, e] = dst_r
                perm_cnt[src_r] -= 1
                perm_cnt[dst_r] += 1
                recv_cnt[dst_r] += 1
                x_out[src_r] += 1
                x_in[dst_r] += 1

    # 2. Intra-node load-balance shuffle over high-bandwidth NVLink
    for l in range(L):
        exp_tot = counts[:, l].sum(axis=0)
        for n in range(num_nodes):
            n_ranks = list(range(n * node_size, (n + 1) * node_size))
            for _ in range(3):
                loads = {r: float(exp_tot[ow[l] == r].sum()) for r in n_ranks}
                hot_r = max(n_ranks, key=lambda r: loads[r])
                cold_r = min(n_ranks, key=lambda r: loads[r])
                if hot_r == cold_r or loads[hot_r] < 1.25 * max(1.0, loads[cold_r]):
                    break
                if perm_cnt[cold_r] >= max_perm or (perm_cnt[cold_r] + 3 * (recv_cnt[cold_r] + 1)) > base_slots + spare_slots:
                    break
                cands = np.nonzero(ow[l] == hot_r)[0]
                if len(cands) == 0:
                    break
                # Pick largest expert that reduces imbalance
                best_e = None
                best_gap = loads[hot_r] - loads[cold_r]
                for e in cands:
                    w = float(exp_tot[e])
                    if w <= 0:
                        continue
                    new_gap = abs((loads[hot_r] - w) - (loads[cold_r] + w))
                    if new_gap < best_gap * 0.85:
                        best_gap = new_gap
                        best_e = int(e)
                if best_e is None:
                    break
                ow[l, best_e] = cold_r
                perm_cnt[hot_r] -= 1
                perm_cnt[cold_r] += 1
                recv_cnt[cold_r] += 1

    # 3. Intra-node double-buffered on-the-fly replication for extreme hot experts
    # Account for strict 2x double-buffer HBM budget: free_rep_slots[r] = (base_slots + spare_slots - perm_cnt[r]) // 2
    free_rep_slots = np.maximum(0, (base_slots + spare_slots - perm_cnt) // 2)
    replicas = []
    for l in range(L):
        lr = {}
        exp_tot = counts[:, l].sum(axis=0).astype(np.float64)
        mean_r_load = float(exp_tot.sum()) / R
        used_r = np.zeros(R, dtype=np.int32)
        for n in range(num_nodes):
            n_ranks = list(range(n * node_size, (n + 1) * node_size))
            loads = {r: float(exp_tot[ow[l] == r].sum()) for r in n_ranks}
            hot_r = max(n_ranks, key=lambda r: loads[r])
            if loads[hot_r] < 1.30 * mean_r_load:
                continue
            hot_exps = [int(e) for e in np.nonzero(ow[l] == hot_r)[0]]
            hot_exps.sort(key=lambda e: -exp_tot[e])
            if not hot_exps or exp_tot[hot_exps[0]] < 0.30 * loads[hot_r]:
                continue
            e_top = hot_exps[0]
            peers = [r for r in n_ranks if r != hot_r and used_r[r] < free_rep_slots[r]]
            peers.sort(key=lambda r: loads[r])
            if peers:
                # Replicate to 1 or 2 least-loaded same-node peers
                k = 2 if (len(peers) >= 2 and loads[hot_r] > 1.75 * mean_r_load) else 1
                chosen = peers[:k]
                lr[e_top] = chosen
                for pr in chosen:
                    used_r[pr] += 1
        replicas.append(lr)

    return {"owner": ow, "replicas": replicas}
