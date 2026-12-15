"""Trusted-side offline discrete-event multi-stream timeline & shared-link pricer for Forge-v2.

Consumes validated JSONL/dict discrete event streams emitted by an isolated candidate sandbox.
Candidate processes NEVER import this module, cost.json, io.json, or gpu_unit/data/*.

Features:
- Multi-rank, multi-stream timeline with RecordEvent / WaitEvent & cross-rank collectives.
- Shared-link max-min bandwidth contention for NVLink, RoCE, PCIe H2D/D2H, and NVMe O_DIRECT queues.
- Piecewise-exact SM preemption wave discounting on SM90/H200 (132 SMs).
- Deterministic workload_sha256-seeded domain randomization jitter (bit-for-bit reproducible for --resume-pending).
- PyTorch-compatible CachingAllocator memory replay (delegating to mem/memgraph.py when available,
  with a bit-identical pure-Python implementation when torch is absent).
- Fail-closed CoverageGapError on uncalibrated primitives or unknown event kinds.
"""

from __future__ import annotations

import bisect
from collections import defaultdict
from dataclasses import dataclass, field
from hashlib import sha256
import json
import math
from pathlib import Path
from statistics import median
import sys
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
PKG_DIR = ROOT / "pkg"
DATA_DIR = ROOT / "gpu_unit" / "data"
MEM_DIR = ROOT / "mem"

MB = 2**20
GB = 2**30
TOTAL_SMS_SM90 = 132


class CoverageGapError(RuntimeError):
    """Fail-closed error indicating an uncalibrated operator or unrecognized event."""


class MemoryLimitError(MemoryError):
    """Strict HBM / host pinned memory budget violation."""


def _load_caching_allocator_class():
    """Import mem/memgraph.py::CachingAllocator if torch is installed; else bit-identical pure-Python class."""
    try:
        if str(MEM_DIR) not in sys.path:
            sys.path.insert(0, str(MEM_DIR))
        from memgraph import CachingAllocator as _MemgraphAllocator  # type: ignore
        return _MemgraphAllocator
    except Exception:
        pass

    class CachingAllocator:
        """Exact bit-identical pure-Python implementation of mem/memgraph.py::CachingAllocator."""

        def __init__(self, capacity=None, overhead=0):
            self.capacity, self.overhead = capacity, overhead
            self.allocated = self.reserved = self.peak_allocated = self.peak_reserved = 0
            self.free = {True: [], False: []}
            self.blk, self.n = {}, 0
            self.seg = {}

        def _new(self, size, small, prev, nxt, seg):
            self.n += 1
            self.blk[self.n] = [size, small, prev, nxt, False, seg]
            return self.n

        def _release_cached(self):
            for small in (True, False):
                for s, i in list(self.free[small]):
                    if self.seg[self.blk[i][5]] == s:
                        self.free[small].remove((s, i))
                        self.reserved -= s
                        del self.seg[self.blk[i][5]], self.blk[i]

        def empty_cache(self):
            self._release_cached()

        def malloc(self, nbytes):
            size = max(512, (int(nbytes) + 511) // 512 * 512)
            small = size <= MB
            fl = self.free[small]
            k = bisect.bisect_left(fl, (size, 0))
            if k < len(fl):
                i = fl.pop(k)[1]
            else:
                seg = 2 * MB if small else 20 * MB if size <= 10 * MB else (size + 2 * MB - 1) // (2 * MB) * (2 * MB)
                if self.capacity and self.reserved + seg + self.overhead > self.capacity:
                    self._release_cached()
                    if self.reserved + seg + self.overhead > self.capacity:
                        raise MemoryError(
                            f"CUDA out of memory: tried to allocate {seg / MB:.0f} MiB; "
                            f"{self.allocated / GB:.2f} GiB allocated, "
                            f"{(self.reserved - self.allocated) / GB:.2f} GiB reserved but unallocated"
                        )
                i = self._new(seg, small, None, None, self.n + 1)
                self.seg[i] = seg
                self.reserved += seg
                self.peak_reserved = max(self.peak_reserved, self.reserved)
            b = self.blk[i]
            rest = b[0] - size
            if rest >= 512 if small else rest > MB:
                j = self._new(rest, small, i, b[3], b[5])
                if b[3]:
                    self.blk[b[3]][2] = j
                b[0], b[3] = size, j
                self.blk[j][4] = True
                bisect.insort(fl, (rest, j))
            b[4] = False
            self.allocated += b[0]
            self.peak_allocated = max(self.peak_allocated, self.allocated)
            return i

        def release(self, i):
            b = self.blk[i]
            self.allocated -= b[0]
            fl = self.free[b[1]]
            for side in (2, 3):
                j = b[side]
                if j and self.blk[j][4]:
                    c = self.blk.pop(j)
                    fl.remove((c[0], j))
                    b[0] += c[0]
                    b[side] = c[side]
                    if c[side]:
                        self.blk[c[side]][5 - side] = i
            b[4] = True
            bisect.insort(fl, (b[0], i))

        def reset_peak(self):
            self.peak_allocated, self.peak_reserved = self.allocated, self.reserved

    return CachingAllocator


CachingAllocator = _load_caching_allocator_class()


def _interp_loglog(pts: list[list[float]], nbytes: float) -> float:
    if not pts:
        raise CoverageGapError("Empty interpolation table")
    if nbytes <= pts[0][0]:
        return float(pts[0][1])
    for (b0, t0), (b1, t1) in zip(pts, pts[1:]):
        if nbytes <= b1:
            if b0 <= 0 or t0 <= 0 or t1 <= 0:
                frac = (nbytes - b0) / max(b1 - b0, 1e-9)
                return float(t0 + frac * (t1 - t0))
            return float(math.exp(math.log(t0) + math.log(nbytes / b0) / math.log(b1 / b0) * math.log(t1 / t0)))
    b0, t0 = pts[-2]
    b1, t1 = pts[-1]
    return float(t1 + (nbytes - b1) * (t1 - t0) / max(b1 - b0, 1e-9))


def _max_min_rates(active: list[tuple[int, int]], b_out: float, b_in: float, b_flow: float, num_ranks: int) -> dict[tuple[int, int], float]:
    """Exact max-min fair-share rate allocation for directed flows (src, dst)."""
    rate = {f: 0.0 for f in active}
    frozen: set[tuple[int, int]] = set()
    while len(frozen) < len(active):
        free = [f for f in active if f not in frozen]
        uo = [0.0] * num_ranks
        ui = [0.0] * num_ranks
        no = [0] * num_ranks
        ni = [0] * num_ranks
        for f in active:
            uo[f[0]] += rate[f]
            ui[f[1]] += rate[f]
        for f in free:
            no[f[0]] += 1
            ni[f[1]] += 1
        candidates = [b_flow - rate[f] for f in free]
        candidates.extend((b_out - uo[r]) / no[r] for r in range(num_ranks) if no[r] > 0)
        candidates.extend((b_in - ui[r]) / ni[r] for r in range(num_ranks) if ni[r] > 0)
        inc = max(0.0, min(candidates))
        for f in free:
            rate[f] += inc
            uo[f[0]] += inc
            ui[f[1]] += inc
        newly_frozen = {
            f for f in free
            if rate[f] >= b_flow - 1e-6 or uo[f[0]] >= b_out - 1e-6 or ui[f[1]] >= b_in - 1e-6
        }
        if not newly_frozen:
            break
        frozen |= newly_frozen
    return rate


def _fluid_a2a_us(matrix_bytes: np.ndarray, b_out: float, b_in: float, b_flow: float,
                  b_self: float, mix_k: float, lat_us: float) -> list[float]:
    """Fluid max-min all-to-all completion times per rank (microseconds; bandwidths in B/us == MB/s)."""
    S = np.asarray(matrix_bytes, dtype=np.float64)
    R = len(S)
    done = np.zeros(R, dtype=np.float64)
    t = 0.0
    left = {(s, d): float(S[s, d]) for s in range(R) for d in range(R) if s != d and S[s, d] > 0.0}
    while left:
        rt = _max_min_rates(list(left.keys()), b_out, b_in, b_flow, R)
        dt = min(left[f] / max(rt[f], 1e-12) for f in left)
        t += dt
        for f in list(left.keys()):
            left[f] -= rt[f] * dt
            if left[f] <= 1e-6:
                del left[f]
                done[f[0]] = max(done[f[0]], t)
                done[f[1]] = max(done[f[1]], t)
    sc = np.diag(S) / max(b_self, 1e-9)
    return (np.maximum(done, sc) + mix_k * np.minimum(done, sc) + lat_us).tolist()


def _fa3_blocks(seq_len: int, bm: int = 128, bn: int = 128) -> tuple[float, float, float]:
    n = (seq_len + bm - 1) // bm
    k = (seq_len + bn - 1) // bn
    causal_tiles = n * (n + 1) / 2.0
    return (float(n), float(causal_tiles), float(k))


class DeterministicJitter:
    """Deterministic workload_sha256-seeded domain randomization jitter.

    Guarantees bit-for-bit identical pricing across repeated runs of the same (tree, workload),
    as required by run_transfer_blind.py --resume-pending.
    """

    def __init__(self, workload_sha256: str, rel_amplitude: float = 0.005):
        self.workload_sha256 = str(workload_sha256)
        self.rel_amplitude = max(0.0, float(rel_amplitude))

    def factor(self, key: str) -> float:
        if self.rel_amplitude <= 0.0:
            return 1.0
        digest = sha256(f"{self.workload_sha256}:{key}".encode("utf-8")).digest()
        u1 = int.from_bytes(digest[:8], "big") / float(1 << 64)
        u2 = int.from_bytes(digest[8:16], "big") / float(1 << 64)
        # Symmetric triangular distribution in [-1, 1], mean 0.0, bounded.
        tri = (u1 + u2) - 1.0
        return 1.0 + self.rel_amplitude * tri


class ForgeCalibrationTables:
    """Trusted SM90/H200 hardware calibration table bundle."""

    def __init__(self, *, pkg_dir: Path = PKG_DIR, data_dir: Path = DATA_DIR):
        self.pkg_dir = Path(pkg_dir)
        self.data_dir = Path(data_dir)
        self.fingerprints: dict[str, str] = {}
        self.io = self._load_required(self.pkg_dir / "io.json")
        self.cost = self._load_required(self.pkg_dir / "cost.json")
        self.train_moe = self._load_optional(self.data_dir / "train_moe_ep8_sm90.json")
        self.train_deepep = self._load_optional(self.data_dir / "train_deepep_ep8_sm90.json")
        # Optional Forge-v2 micro-calibration tables (populated after cluster runs)
        self.eplb_shuffle_a2a = self._load_optional(self.data_dir / "eplb_shuffle_a2a_sm90.json")
        self.eplb_replica_p2p = self._load_optional(self.data_dir / "eplb_replica_p2p_overlap_sm90.json")
        self.eplb_replica_grad_ar = self._load_optional(self.data_dir / "eplb_replica_grad_ar_sm90.json")
        self.mopd_nvme_queue = self._load_optional(self.data_dir / "mopd_nvme_queue_sm90.json")
        self.mopd_delta_decompress = self._load_optional(self.data_dir / "mopd_delta_decompress_sm90.json")

        self.deepep_fit = self._fit_deepep_sm90()
        self.moe_ep8_fit = self._fit_moe_ep8_sm90()

    def _load_required(self, path: Path) -> dict[str, Any]:
        if not path.is_file():
            raise CoverageGapError(f"Missing required hardware calibration table: {path}")
        raw = path.read_bytes()
        self.fingerprints[path.name] = sha256(raw).hexdigest()
        return json.loads(raw)

    def _load_optional(self, path: Path) -> dict[str, Any] | None:
        if not path.is_file():
            return None
        raw = path.read_bytes()
        self.fingerprints[path.name] = sha256(raw).hexdigest()
        return json.loads(raw)

    def _fit_deepep_sm90(self) -> dict[str, Any]:
        """Extract real H200 SM90 per-token latencies and SM count from train_deepep_ep8_sm90.json."""
        if not self.train_deepep or not self.train_deepep.get("records"):
            return {"num_sms": 40, "us_per_ktok": {}}
        num_sms = int(self.train_deepep.get("num_sms", 40))
        by_op: dict[str, list[float]] = defaultdict(list)
        for group in self.train_deepep["records"][:32]:
            for rec in group:
                recv = max(1, int(rec.get("received", 1)))
                for op, val in rec.get("times_us", {}).items():
                    by_op[op].append(float(val) / (recv / 1000.0))
        return {
            "num_sms": num_sms,
            "us_per_ktok": {op: float(median(vals)) for op, vals in by_op.items() if vals},
        }

    def _fit_moe_ep8_sm90(self) -> dict[str, Any]:
        """Extract SM90 H200 router & activation anchors from train_moe_ep8_sm90.json."""
        if not self.train_moe or not self.train_moe.get("entries"):
            return {}
        entries = self.train_moe["entries"]
        router_fwd = median(e["router"]["median_ms"][0] * 1000.0 for e in entries if "router" in e)
        router_bwd = median(e["router"]["median_ms"][1] * 1000.0 for e in entries if "router" in e)
        return {
            "device": self.train_moe.get("device", "NVIDIA H200"),
            "num_sms": int(entries[0].get("num_sms", 40)),
            "router_fwd_us_at_16k": float(router_fwd),
            "router_bwd_us_at_16k": float(router_bwd),
        }

    def summary_digest(self) -> str:
        return sha256(json.dumps(self.fingerprints, sort_keys=True).encode()).hexdigest()

    def net_table(self, node_size: int) -> tuple[dict[str, Any], int]:
        if node_size >= 8 and "net8" in self.io:
            return self.io["net8"], 8
        return self.io["net"], 4

    def collective_us_and_sms(self, op: str, nbytes: float, ranks: list[int], node_size: int) -> tuple[float, int, float]:
        """Return (gpu_us, preempted_sms, host_us) for NCCL collective or P2P from pkg/io.json."""
        tab, calib_node = self.net_table(node_size)
        cross = len({r // node_size for r in ranks}) > 1
        if op == "replica_grad_ar" and self.eplb_replica_grad_ar is not None and not cross:
            grp_key = str(len(set(ranks)))
            if grp_key in self.eplb_replica_grad_ar.get("groups", {}):
                entry = self.eplb_replica_grad_ar["groups"][grp_key]
                return (
                    _interp_loglog(entry["gpu_us"], nbytes),
                    int(entry.get("sms", 16)),
                    float(entry.get("host_us", 24.0)),
                )
        base_op = "all_reduce" if op == "replica_grad_ar" else op
        if base_op in ("p2p", "p2p_one_way"):
            if cross:
                e = tab["swap"]
                return (
                    _interp_loglog(e["gpu_us"], nbytes * calib_node),
                    int(e.get("sms", 2)),
                    float(e.get("host_us", 46.1)) / 2.0,
                )
            # Intra-node NVLink P2P
            if self.eplb_replica_p2p is not None and "p2p_gpu_us" in self.eplb_replica_p2p:
                return (
                    _interp_loglog(self.eplb_replica_p2p["p2p_gpu_us"], nbytes),
                    int(self.eplb_replica_p2p.get("sms", 2)),
                    float(self.eplb_replica_p2p.get("host_us", 12.0)),
                )
            # Datasheet / io.json NVLink intra-node P2P (~143 GB/s per GPU per direction)
            return (12.0 + nbytes / 143e3, 2, 12.0)

        key = ("flat_" + base_op) if cross else ("node_" + base_op)
        if key not in tab:
            if cross and "flat_all_reduce" in tab:
                key = "flat_all_reduce"
            else:
                raise CoverageGapError(f"Uncalibrated collective primitive: {key}")
        e = tab[key]
        gpu_us = _interp_loglog(e["gpu_us"], nbytes)
        if not cross and len(set(ranks)) < calib_node and len(set(ranks)) >= 2:
            # Ring all-reduce scaling: 2*(k-1)/k relative to calib_node ring.
            k = len(set(ranks))
            ring_scale = ((k - 1) / k) / ((calib_node - 1) / calib_node)
            gpu_us = max(12.0, gpu_us * (0.25 + 0.75 * ring_scale))
        return (gpu_us, int(e.get("sms", 16)), float(e.get("host_us", 24.1)))

    def a2a_rail_us(self, matrix_bytes: np.ndarray, node_size: int, *,
                    lat_us: float | None = None, op: str = "dispatch_fwd") -> tuple[list[float], int]:
        """2-stage rail-forwarded All-to-All (cross-node RoCE NIC rail + intra-node NVLink fan-out)."""
        S = np.asarray(matrix_bytes, dtype=np.float64)
        R = len(S)
        m_cfg = self.cost["moe_train"]["B"]["a2a"]
        if lat_us is None:
            lat_map = m_cfg.get("lat_us", {})
            lat_us = float(lat_map.get(op, lat_map.get("raw_a2a", 60.0)))

        # Optional dedicated shuffle A2A calibration override
        if op in ("eplb_expert_shuffle", "rollout_weight_mig") and self.eplb_shuffle_a2a is not None:
            b_nic = float(self.eplb_shuffle_a2a.get("roce_bw_mb_s", 25000.0))
            roce_lat = float(self.eplb_shuffle_a2a.get("roce_lat_us", 30.7))
        else:
            # 200 Gb/s RoCE NIC per GPU = 25,000 MB/s (B/us)
            b_nic = 25000.0
            roce_lat = 30.7

        s_rail = np.zeros((R, R), dtype=np.float64)
        s_intra = np.zeros((R, R), dtype=np.float64)
        for src in range(R):
            sn = src // node_size
            for dst in range(R):
                val = float(S[src, dst])
                if val <= 0.0:
                    continue
                dn = dst // node_size
                if sn == dn:
                    s_intra[src, dst] += val
                else:
                    peer = dn * node_size + (src % node_size)
                    s_rail[src, peer] += val
                    s_intra[peer, dst] += val

        intra_t = np.asarray(
            _fluid_a2a_us(
                s_intra,
                b_out=float(m_cfg["B_out"]),
                b_in=float(m_cfg["B_in"]),
                b_flow=float(m_cfg["B_flow"]),
                b_self=float(m_cfg["B_self"]),
                mix_k=float(m_cfg["mix_k"]),
                lat_us=float(lat_us),
            ),
            dtype=np.float64,
        )
        if float(s_rail.sum()) <= 0.0:
            sms = 8 if op in ("eplb_expert_shuffle", "rollout_weight_mig") else 24
            return intra_t.tolist(), sms

        rail_t = np.maximum(s_rail.sum(axis=1), s_rail.sum(axis=0)) / b_nic + roce_lat
        total = np.maximum(rail_t, intra_t) + 0.35 * np.minimum(rail_t, intra_t)
        sms = 8 if op in ("eplb_expert_shuffle", "rollout_weight_mig") else 24
        return total.tolist(), sms

    def price_compute_op(self, op: str, params: dict[str, Any]) -> tuple[float, int, float]:
        """Price a calibrated GPU/CPU primitive. Raises CoverageGapError on unknown op."""
        m_cfg = self.cost["moe_train"]["B"]
        wire = 2 * int(m_cfg["H"])

        if op == "dense_fwd":
            seq_len = max(128, int(params["seq_len"]))
            tokens = float(params["tokens"])
            a = _fa3_blocks(seq_len)
            w = 32.0 / float(TOTAL_SMS_SM90)
            fa_us = max(0.0, float(np.dot(self.cost["fa3"]["fwd"], [1.0, w * a[0], w * a[1], w * a[2]])))
            return fa_us + 15.0 * tokens / 1e3, 0, 15.0

        if op == "dense_bwd":
            seq_len = max(128, int(params["seq_len"]))
            tokens = float(params["tokens"])
            a = _fa3_blocks(seq_len)
            w = 32.0 / float(TOTAL_SMS_SM90)
            fa_fwd = max(0.0, float(np.dot(self.cost["fa3"]["fwd"], [1.0, w * a[0], w * a[1], w * a[2]])))
            fb_coeff = self.cost["fa3"]["fb"]
            fa_fb = max(fa_fwd, float(fb_coeff[0] + fb_coeff[1] * w * a[0] + fb_coeff[2] * w * a[1] + fb_coeff[5] * w * a[2]))
            return max(fa_fwd * 1.8, fa_fb - fa_fwd) + 30.0 * tokens / 1e3, 0, 15.0

        if op in ("pre_fwd", "pre_bwd", "unpermute_fwd", "unpermute_bwd"):
            key_map = {
                "pre_fwd": "pre/fwd",
                "pre_bwd": "pre/bwd",
                "unpermute_fwd": "unpermute/fwd",
                "unpermute_bwd": "unpermute/bwd",
            }
            a_c, b_c = m_cfg["gpu"][key_map[op]]
            tokens = float(params["tokens"])
            return max(0.0, float(a_c + b_c * tokens / 1e3)), 0, 15.0

        if op in ("sort_fwd", "unsort_fwd", "sort_bwd", "unsort_bwd"):
            recv_tot = float(params["recv_tokens"])
            max_e_tok = float(params.get("max_expert_tokens", 0.0))
            s = m_cfg["sort"]
            tot_mb = 2.0 * recv_tot * wire / 1e6
            mx_mb = max_e_tok * wire / 1e6
            gx, gy = s["gx"], s["gy"]
            if mx_mb <= gx[-1]:
                g = float(np.interp(mx_mb, gx, gy))
            else:
                g = float(gy[-1] + (mx_mb - gx[-1]) * (gy[-1] - gy[-2]) / max(gx[-1] - gx[-2], 1e-9))
            return max(float(s["bw"][0] + s["bw"][1] * tot_mb), g, 0.0), 0, 15.0

        if op == "train_ex_fwd":
            tok_k = float(params["recv_tokens"]) / 1e3
            nz = float(params["active_experts"])
            return max(0.0, float(np.dot(m_cfg["ex"]["fwd_gpu"], [1.0, tok_k, nz]))), 0, 15.0

        if op in ("train_ex_bwd_dx", "train_ex_bwd_dw"):
            tok_k = float(params["recv_tokens"]) / 1e3
            nz = float(params["active_experts"])
            tot = max(0.0, float(np.dot(m_cfg["ex"]["bwd_gpu"], [1.0, tok_k, nz])))
            frac = 0.60 if op == "train_ex_bwd_dx" else 0.40
            return frac * tot, 0, 15.0

        if op == "moe_decode":
            model = str(params.get("model", "35b"))
            if model not in self.cost["moe_decode"]:
                raise CoverageGapError(f"Uncalibrated moe_decode model: {model}")
            cur = self.cost["moe_decode"][model]
            ks = sorted(map(int, cur))
            stored_experts = max(1, int(params["stored_experts"]))
            quarters = float(params["quarters"])
            g = min(max(stored_experts * 4, ks[0]), ks[-1])

            def _eval_k(k: int) -> float:
                return float(np.interp(quarters, *cur[str(k)])) + (self.cost["nccl_delta_us"] if quarters > 0 else 0.0)

            for a_k, b_k in zip(ks, ks[1:]):
                if a_k <= g <= b_k:
                    t = _eval_k(a_k) + (g - a_k) / max(b_k - a_k, 1) * (_eval_k(b_k) - _eval_k(a_k))
                    return max(0.0, t), 0, 10.0
            return max(0.0, _eval_k(ks[0])), 0, 10.0

        if op == "adam_opt_step":
            gparams = float(params.get("gparams", 0.367))
            ms_per_gparam = float(self.io.get("gpu_adam_ms_per_gparam", 10.9))
            return max(500.0, gparams * ms_per_gparam * 1000.0), 0, 15.0

        if op == "gpu_decompress":
            nbytes = float(params["nbytes"])
            if self.mopd_delta_decompress is not None and "gpu_us" in self.mopd_delta_decompress:
                return (
                    _interp_loglog(self.mopd_delta_decompress["gpu_us"], nbytes),
                    int(self.mopd_delta_decompress.get("sms", 24)),
                    15.0,
                )
            # HBM-bandwidth-bounded delta decompression fallback (~1.2 TB/s effective)
            return 25.0 + nbytes / 1.2e6, 24, 15.0

        if op == "plan_sync":
            return 1.0, 0, 0.0

        raise CoverageGapError(f"Uncalibrated compute primitive: {op}")


@dataclass
class RankMemorySummary:
    rank: int
    capacity_bytes: int
    peak_allocated: int
    peak_reserved: int
    final_allocated: int
    permanent_bytes_start: int
    permanent_bytes_peak: int
    permanent_bytes_end: int
    over_budget: bool
    oom_message: str | None = None


class RankMemoryReplay:
    """Trusted CachingAllocator replay per rank from discrete memory events."""

    def __init__(self, num_ranks: int, capacity_bytes: int, overhead_bytes: int = 0):
        self.num_ranks = num_ranks
        self.capacity_bytes = int(capacity_bytes)
        self.allocators = [CachingAllocator(capacity=self.capacity_bytes, overhead=overhead_bytes) for _ in range(num_ranks)]
        self.handles: list[dict[str, tuple[int, int, str]]] = [{} for _ in range(num_ranks)]
        self.perm_start: list[int | None] = [None] * num_ranks
        self.perm_current: list[int] = [0] * num_ranks
        self.perm_peak: list[int] = [0] * num_ranks
        self.cluster_perm_peak: int = 0
        self.oom_errors: dict[int, str] = {}

    def apply(self, event: dict[str, Any]) -> None:
        rank = int(event["rank"])
        kind = str(event["kind"])
        alloc = self.allocators[rank]
        try:
            if kind == "alloc":
                hid = str(event["handle_id"])
                nbytes = int(event["nbytes"])
                tag = str(event.get("tag", "tensor"))
                if hid in self.handles[rank]:
                    raise ValueError(f"Duplicate live handle {hid} on rank {rank}")
                if nbytes > 0:
                    blk = alloc.malloc(nbytes)
                else:
                    blk = -1
                self.handles[rank][hid] = (blk, nbytes, tag)
                if tag == "perm_experts":
                    self.perm_current[rank] += nbytes
                    if self.perm_start[rank] is None:
                        self.perm_start[rank] = nbytes
                    if self.perm_current[rank] > self.perm_peak[rank]:
                        self.perm_peak[rank] = self.perm_current[rank]
                    tot_perm = sum(self.perm_current)
                    if tot_perm > self.cluster_perm_peak:
                        self.cluster_perm_peak = tot_perm
            elif kind == "free":
                hid = str(event["handle_id"])
                if hid not in self.handles[rank]:
                    raise ValueError(f"Double or unknown free of handle {hid} on rank {rank}")
                blk, nbytes, tag = self.handles[rank].pop(hid)
                if blk >= 0:
                    alloc.release(blk)
                if tag == "perm_experts":
                    self.perm_current[rank] -= nbytes
            elif kind == "transient":
                nbytes = int(event["nbytes"])
                if nbytes > 0:
                    blk = alloc.malloc(nbytes)
                    alloc.release(blk)
            elif kind == "empty_cache":
                alloc.empty_cache()
            elif kind == "reset_peak":
                alloc.reset_peak()
            else:
                raise CoverageGapError(f"Unknown memory event kind: {kind}")
        except MemoryError as exc:
            self.oom_errors[rank] = str(exc)
            raise MemoryLimitError(f"Rank {rank}: {exc}") from exc

    def summaries(self) -> list[RankMemorySummary]:
        out = []
        for r in range(self.num_ranks):
            a = self.allocators[r]
            out.append(
                RankMemorySummary(
                    rank=r,
                    capacity_bytes=self.capacity_bytes,
                    peak_allocated=int(a.peak_allocated),
                    peak_reserved=int(a.peak_reserved),
                    final_allocated=int(a.allocated),
                    permanent_bytes_start=int(self.perm_start[r] or 0),
                    permanent_bytes_peak=int(self.perm_peak[r]),
                    permanent_bytes_end=int(self.perm_current[r]),
                    over_budget=r in self.oom_errors,
                    oom_message=self.oom_errors.get(r),
                )
            )
        return out


@dataclass
class PricedTimeline:
    total_ms: float
    per_rank_ms: list[float]
    op_breakdown_ms: dict[str, float]
    memory: list[RankMemorySummary]
    sm_preemption_penalty_ms: float
    calibration_digest: str
    event_count: int


def _apply_sm_preemption(start_us: float, base_dur_us: float,
                         preempt_intervals: list[tuple[float, float, int]],
                         total_sms: int = TOTAL_SMS_SM90) -> tuple[float, float]:
    """Integrate piecewise SM preemption wave discounting over [start_us, end_us].

    Returns (end_us, penalty_us).
    """
    if base_dur_us <= 0.0 or not preempt_intervals:
        return start_us + base_dur_us, 0.0
    # Collect breakpoints >= start_us
    relevant = [(a, b, s) for a, b, s in preempt_intervals if b > start_us and s > 0]
    if not relevant:
        return start_us + base_dur_us, 0.0
    pts = sorted({start_us} | {max(start_us, a) for a, _, _ in relevant} | {b for _, b, _ in relevant})
    remaining_work = base_dur_us
    t = start_us
    for idx in range(len(pts)):
        seg_start = pts[idx]
        if seg_start > t:
            # No preemption between t and seg_start
            gap = seg_start - t
            if remaining_work <= gap:
                end_us = t + remaining_work
                return end_us, max(0.0, (end_us - start_us) - base_dur_us)
            remaining_work -= gap
            t = seg_start
        if idx + 1 >= len(pts):
            break
        seg_end = pts[idx + 1]
        if seg_end <= seg_start:
            continue
        mid = 0.5 * (seg_start + seg_end)
        preempted = sum(s for a, b, s in relevant if a <= mid < b)
        avail_frac = max(0.25, (total_sms - min(preempted, total_sms - 16)) / float(total_sms))
        seg_dt = seg_end - seg_start
        work_done = seg_dt * avail_frac
        if remaining_work <= work_done:
            end_us = seg_start + remaining_work / avail_frac
            return end_us, max(0.0, (end_us - start_us) - base_dur_us)
        remaining_work -= work_done
        t = seg_end
    end_us = t + remaining_work
    return end_us, max(0.0, (end_us - start_us) - base_dur_us)


_CALIBRATION_CACHE: dict[tuple[str, str], "ForgeCalibrationTables"] = {}


def load_calibration_tables(*, pkg_dir: Path = PKG_DIR, data_dir: Path = DATA_DIR) -> "ForgeCalibrationTables":
    key = (str(Path(pkg_dir).resolve()), str(Path(data_dir).resolve()))
    cached = _CALIBRATION_CACHE.get(key)
    if cached is None:
        cached = ForgeCalibrationTables(pkg_dir=pkg_dir, data_dir=data_dir)
        _CALIBRATION_CACHE[key] = cached
    return cached


class ForgeClusterPricer:
    """Trusted offline discrete-event multi-stream pricer for Forge-v2 tasks."""

    def __init__(self, *, num_ranks: int, node_size: int, capacity_bytes: int,
                 workload_sha256: str, jitter_amplitude: float = 0.003,
                 tables: ForgeCalibrationTables | None = None):
        self.num_ranks = int(num_ranks)
        self.node_size = int(node_size)
        self.capacity_bytes = int(capacity_bytes)
        self.tables = tables or load_calibration_tables()
        self.jitter = DeterministicJitter(workload_sha256, rel_amplitude=jitter_amplitude)

    def _price_pcie_batch(self, events: list[dict[str, Any]]) -> dict[int, float]:
        """PCIe H2D/D2H shared host-memory bandwidth contention (calibrated from io.json)."""
        lat = float(self.tables.io.get("pcie_lat_us", 13.4))
        h2d_bw = float(self.tables.io.get("h2d_gb_s", 54.3)) * 1e3  # B/us (MB/s)
        d2h_bw = float(self.tables.io.get("d2h_gb_s", 40.0)) * 1e3
        # Group by node since host memory controller is shared per node
        by_node: dict[int, list[dict[str, Any]]] = defaultdict(list)
        for ev in events:
            by_node[int(ev["rank"]) // self.node_size].append(ev)
        durations: dict[int, float] = {}
        for _, node_evs in by_node.items():
            # Bidirectional host contention: concurrent H2D + D2H share host BW (~0.925 eff from io.json)
            has_h2d = any(e["direction"] == "h2d" for e in node_evs)
            has_d2h = any(e["direction"] == "d2h" for e in node_evs)
            bidir_penalty = 1.08 if (has_h2d and has_d2h) else 1.0
            n_conc = max(1, len(node_evs))
            # Multi-GPU host contention (host memory saturates ~2.2x single-GPU link)
            host_scale = max(1.0, n_conc / 2.2)
            for ev in node_evs:
                bw = h2d_bw if ev["direction"] == "h2d" else d2h_bw
                dur = lat + (float(ev["nbytes"]) / bw) * bidir_penalty * host_scale
                durations[int(ev["rank"])] = dur
        return durations

    def _price_nvme_io(self, direction: str, nbytes: float, queue_depth: int) -> float:
        """NVMe O_DIRECT queue contention calibrated from io.json / optional mopd_nvme_queue_sm90.json."""
        qd = max(1, int(queue_depth))
        if self.tables.mopd_nvme_queue is not None:
            curve = self.tables.mopd_nvme_queue.get(direction, {})
            if str(qd) in curve:
                bw_gb_s = float(curve[str(qd)]["bw_gb_s"])
                lat_us = float(curve[str(qd)].get("lat_us", 80.0))
                return lat_us + float(nbytes) / (bw_gb_s * 1e3)
        # From io.json: single proc 18 GB/s read / 15 GB/s write; 4 procs 6.58 GB/s read / 4.14 GB/s write per proc.
        if direction == "read":
            single_bw = 18.0
            agg_cap = 4.0 * float(self.tables.io.get("disk_read_gb_s", 6.58))
            per_proc_bw = min(single_bw, agg_cap / qd)
            lat_us = 65.0 * (1.0 + 0.15 * (qd - 1))
        elif direction == "write":
            single_bw = 15.0
            agg_cap = 4.0 * float(self.tables.io.get("disk_write_gb_s", 4.14))
            per_proc_bw = min(single_bw, agg_cap / qd)
            lat_us = 85.0 * (1.0 + 0.20 * (qd - 1))
        else:
            raise CoverageGapError(f"Unsupported NVMe IO direction: {direction}")
        return lat_us + float(nbytes) / (per_proc_bw * 1e3)

    def price(self, per_rank_events: list[list[dict[str, Any]]],
              per_rank_memory: list[list[dict[str, Any]]] | None = None) -> PricedTimeline:
        """Replay memory & discrete multi-stream timeline across all ranks."""
        if len(per_rank_events) != self.num_ranks:
            raise ValueError(f"Expected {self.num_ranks} rank event streams, got {len(per_rank_events)}")

        # 1. Strict CachingAllocator memory replay
        mem_replay = RankMemoryReplay(self.num_ranks, self.capacity_bytes)
        if per_rank_memory is not None:
            if len(per_rank_memory) != self.num_ranks:
                raise ValueError(f"Expected {self.num_ranks} rank memory streams, got {len(per_rank_memory)}")
            for rank_mem in per_rank_memory:
                for mev in rank_mem:
                    mem_replay.apply(mev)

        # 2. Multi-stream lock-step discrete event simulation across ranks
        # Each rank has stream clocks: stream_time[rank][stream_name] -> float (us)
        stream_time: list[dict[str, float]] = [defaultdict(float) for _ in range(self.num_ranks)]
        # Recorded CUDA-style events: event_time[rank][event_id] -> float (us)
        event_time: list[dict[str, float]] = [{} for _ in range(self.num_ranks)]
        # Active SM preemption intervals per rank: [(start_us, end_us, sms)]
        preempt_intervals: list[list[tuple[float, float, int]]] = [[] for _ in range(self.num_ranks)]
        op_totals_us: dict[str, float] = defaultdict(float)
        total_preemption_penalty_us = 0.0
        total_events = sum(len(evs) for evs in per_rank_events)

        idx = [0] * self.num_ranks
        lens = [len(evs) for evs in per_rank_events]

        # Pending multi-rank rendezvous tables keyed by sync_id
        pending_collectives: dict[str, dict[int, tuple[dict[str, Any], int]]] = defaultdict(dict)

        def _advance_local(rank: int, ev: dict[str, Any], seq: int) -> None:
            nonlocal total_preemption_penalty_us
            kind = str(ev["kind"])
            stream = str(ev.get("stream", "compute"))
            t0 = stream_time[rank][stream]

            if kind == "record_event":
                eid = str(ev["event_id"])
                event_time[rank][eid] = t0
                return

            if kind == "wait_event":
                eid = str(ev["event_id"])
                if eid not in event_time[rank]:
                    raise ValueError(f"Rank {rank} waited on unrecorded event {eid}")
                stream_time[rank][stream] = max(t0, event_time[rank][eid])
                return

            if kind == "cpu_task":
                # Deterministic CPU planner cost from deterministic step budget (not wall clock!)
                op = str(ev.get("op", "cpu_plan"))
                if "steps" in ev:
                    steps = max(1, int(ev["steps"]))
                    dur_us = max(20.0, steps * 0.08)
                elif "duration_us" in ev:
                    dur_us = float(ev["duration_us"])
                else:
                    raise CoverageGapError(f"cpu_task missing deterministic steps/duration_us: {ev}")
                if not math.isfinite(dur_us) or dur_us < 0:
                    raise ValueError(f"Invalid cpu_task duration: {dur_us}")
                stream_time[rank][stream] = t0 + dur_us
                op_totals_us[op] += dur_us
                return

            if kind in ("compute", "kernel"):
                op = str(ev["op"])
                params = ev.get("params", {})
                base_us, sms, host_us = self.tables.price_compute_op(op, params)
                j = self.jitter.factor(f"{op}:{rank}:{seq}")
                base_us = base_us * j
                if ev.get("preemptible", True) and sms == 0:
                    end_us, penalty = _apply_sm_preemption(t0, base_us, preempt_intervals[rank])
                    total_preemption_penalty_us += penalty
                else:
                    end_us = t0 + base_us
                    if sms > 0:
                        preempt_intervals[rank].append((t0, end_us, sms))
                stream_time[rank][stream] = end_us + host_us * 0.05  # minimal residual dispatch slack
                op_totals_us[op] += (end_us - t0)
                return

            if kind == "pcie_transfer":
                ev_r = dict(ev, rank=int(ev.get("rank", rank)))
                durs = self._price_pcie_batch([ev_r])
                dur = durs[rank] * self.jitter.factor(f"pcie:{rank}:{seq}")
                stream_time[rank][stream] = t0 + dur
                op_totals_us[f"pcie_{ev['direction']}"] += dur
                return

            if kind == "nvme_io":
                dur = self._price_nvme_io(
                    str(ev["direction"]),
                    float(ev["nbytes"]),
                    int(ev.get("queue_depth", 1)),
                ) * self.jitter.factor(f"nvme:{rank}:{seq}")
                stream_time[rank][stream] = t0 + dur
                op_totals_us[f"nvme_{ev['direction']}"] += dur
                return

            if kind == "stream_sync":
                # Synchronize all streams on this rank
                mx = max(stream_time[rank].values(), default=0.0)
                for s_name in list(stream_time[rank].keys()):
                    stream_time[rank][s_name] = mx
                return

            raise CoverageGapError(f"Unknown discrete event kind: {kind}")

        def _try_resolve_collective(sync_id: str) -> bool:
            group_map = pending_collectives[sync_id]
            sample_ev = next(iter(group_map.values()))[0]
            kind = str(sample_ev["kind"])
            if kind == "barrier":
                participants = list(sample_ev.get("ranks", range(self.num_ranks)))
            elif kind == "all_to_all":
                participants = list(sample_ev.get("ranks", range(self.num_ranks)))
            elif kind == "all_reduce":
                participants = sorted(set(int(r) for r in sample_ev.get("group", range(self.num_ranks))))
            elif kind == "p2p_batch":
                participants = sorted(set(int(r) for r in sample_ev.get("participants", range(self.num_ranks))))
            else:
                raise CoverageGapError(f"Unknown collective kind: {kind}")

            if not all(r in group_map for r in participants):
                return False

            # All participating ranks have reached this collective!
            start_us = max(
                stream_time[r][str(group_map[r][0].get("stream", "compute"))]
                for r in participants
            )

            if kind == "barrier":
                for r in participants:
                    s = str(group_map[r][0].get("stream", "compute"))
                    stream_time[r][s] = start_us

            elif kind == "all_to_all":
                op = str(sample_ev.get("op", "all_to_all"))
                mat = np.zeros((self.num_ranks, self.num_ranks), dtype=np.float64)
                for r in participants:
                    sb = group_map[r][0]["send_bytes"]
                    if len(sb) != self.num_ranks:
                        raise ValueError(f"all_to_all send_bytes length mismatch on rank {r}")
                    mat[r, :] = np.asarray(sb, dtype=np.float64)
                lat_us = sample_ev.get("lat_us")
                per_rank_us, sms = self.tables.a2a_rail_us(mat, self.node_size, lat_us=lat_us, op=op)
                j = self.jitter.factor(f"{op}:{sync_id}")
                for r in participants:
                    dur = per_rank_us[r] * j
                    s = str(group_map[r][0].get("stream", "compute"))
                    end_us = start_us + dur
                    stream_time[r][s] = end_us
                    if sms > 0:
                        preempt_intervals[r].append((start_us, end_us, sms))
                    op_totals_us[op] += dur / len(participants)

            elif kind == "p2p_batch":
                op = str(sample_ev.get("op", "replica_p2p"))
                # Aggregate unique transfers across participants
                transfers = sample_ev.get("transfers", [])
                out_deg = [0] * self.num_ranks
                in_deg = [0] * self.num_ranks
                for tr in transfers:
                    out_deg[int(tr["src"])] += 1
                    in_deg[int(tr["dst"])] += 1
                rank_dur = {r: 0.0 for r in participants}
                max_sms = 0
                for tr in transfers:
                    src, dst, nb = int(tr["src"]), int(tr["dst"]), float(tr["nbytes"])
                    if nb <= 0:
                        continue
                    share = max(out_deg[src], in_deg[dst], 1)
                    gpu_us, sms, _ = self.tables.collective_us_and_sms("p2p_one_way", nb * share, [src, dst], self.node_size)
                    j = self.jitter.factor(f"{op}:{sync_id}:{src}->{dst}")
                    d = gpu_us * j
                    rank_dur[src] = max(rank_dur[src], d)
                    rank_dur[dst] = max(rank_dur[dst], d)
                    max_sms = max(max_sms, sms)
                for r in participants:
                    s = str(group_map[r][0].get("stream", "copy"))
                    end_us = start_us + rank_dur[r]
                    stream_time[r][s] = end_us
                    if max_sms > 0 and rank_dur[r] > 0:
                        preempt_intervals[r].append((start_us, end_us, max_sms))
                    if rank_dur[r] > 0:
                        op_totals_us[op] += rank_dur[r] / max(1, len(participants))

            elif kind == "all_reduce":
                op = str(sample_ev.get("op", "all_reduce"))
                nbytes = float(sample_ev["nbytes"])
                share = max(1, int(sample_ev.get("link_share", 1)))
                gpu_us, sms, _ = self.tables.collective_us_and_sms(op, nbytes * share, participants, self.node_size)
                dur = gpu_us * self.jitter.factor(f"{op}:{sync_id}")
                for r in participants:
                    s = str(group_map[r][0].get("stream", "comm"))
                    end_us = start_us + dur
                    stream_time[r][s] = end_us
                    if sms > 0:
                        preempt_intervals[r].append((start_us, end_us, sms))
                    op_totals_us[op] += dur / len(participants)

            for r in participants:
                idx[r] += 1
            del pending_collectives[sync_id]
            return True

        collective_kinds = {"barrier", "all_to_all", "all_reduce", "p2p_batch"}
        max_iters = total_events * 6 + 200
        iters = 0
        while any(idx[r] < lens[r] for r in range(self.num_ranks)) or pending_collectives:
            iters += 1
            if iters > max_iters:
                stuck = {k: sorted(v.keys()) for k, v in pending_collectives.items()}
                raise ValueError(f"Deadlock in discrete-event timeline replay: pending collectives={stuck}")
            progressed = False
            for r in range(self.num_ranks):
                while idx[r] < lens[r]:
                    ev = per_rank_events[r][idx[r]]
                    kind = str(ev["kind"])
                    if kind in collective_kinds:
                        sync_id = str(ev["sync_id"])
                        if r not in pending_collectives[sync_id]:
                            pending_collectives[sync_id][r] = (ev, idx[r])
                            progressed = True
                        if _try_resolve_collective(sync_id):
                            progressed = True
                            continue
                        # Wait at this collective until all participating ranks arrive
                        break
                    else:
                        _advance_local(r, ev, idx[r])
                        idx[r] += 1
                        progressed = True
            for sid in list(pending_collectives.keys()):
                if _try_resolve_collective(sid):
                    progressed = True
            if not progressed and pending_collectives:
                stuck = {k: sorted(v.keys()) for k, v in pending_collectives.items()}
                raise ValueError(f"Collective mismatch / deadlock on sync_ids={stuck}")

        per_rank_us = [max(stream_time[r].values(), default=0.0) for r in range(self.num_ranks)]
        total_ms = max(per_rank_us, default=0.0) / 1000.0
        return PricedTimeline(
            total_ms=total_ms,
            per_rank_ms=[u / 1000.0 for u in per_rank_us],
            op_breakdown_ms={k: v / 1000.0 for k, v in sorted(op_totals_us.items())},
            memory=mem_replay.summaries(),
            sm_preemption_penalty_ms=total_preemption_penalty_us / 1000.0,
            calibration_digest=self.tables.summary_digest(),
            event_count=total_events,
        )
