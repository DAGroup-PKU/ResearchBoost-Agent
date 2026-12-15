"""emu: run multi-GPU PyTorch-style Python on a CPU with virtual time.

Every rank runs your real Python in its own thread. Tensors are small numpy arrays (so results can be checked); time and
memory come from a cost table measured on real GPUs. Semantics follow torch:
  * a kernel is queued on the current stream and returns at once; the host only waits in synchronize() / Event.synchronize()
  * a collective starts when the last rank reaches it; isend/irecv start when both sides have posted; work.wait() makes the
    current stream (not the host) wait
  * allocations are counted in host order, like the caching allocator; going over capacity raises OutOfMemoryError
Times are in microseconds and do not depend on thread scheduling."""
import bisect
import contextlib
import json
import threading

import numpy as np

_tls = threading.local()


class OutOfMemoryError(RuntimeError):
    pass


class DeadlockError(RuntimeError):
    pass


class BufferHazardError(RuntimeError):
    pass


class BufferHandle(list):
    """Backward-compatible allocation handle carrying buffer metadata for cross-stream hazard checking."""

    def __init__(self, nbytes, buf_id, rank, what="tensor", blk_id=0):
        super().__init__([nbytes])
        self.nbytes = nbytes
        self.buf_id = buf_id
        self.rank = rank
        self.what = what
        self.blk_id = blk_id
        self.freed = False


_MB = 1048576


class _CachingAllocator:
    """PyTorch CUDACachingAllocator model (matches mem/memgraph.py):
    512 B alignment; <= 1 MiB from 2 MiB segments, <= 10 MiB from 20 MiB segments,
    > 10 MiB from 2 MiB-rounded segments; best-fit free list; split when rest >= 512 B (small)
    or rest > 1 MiB (large); free-neighbor coalescing; cached segments released on empty_cache() or before OOM."""

    def __init__(self, capacity=None):
        self.capacity = capacity
        self.allocated = self.reserved = self.peak_allocated = self.peak_reserved = 0
        self.free = {True: [], False: []}
        self.blk, self.n = {}, 0
        self.seg = {}

    def _new(self, size, small, prev, nxt, seg):
        self.n += 1
        self.blk[self.n] = [size, small, prev, nxt, False, seg]
        return self.n

    def empty_cache(self):
        for small in (True, False):
            for s, i in list(self.free[small]):
                if self.seg[self.blk[i][5]] == s:
                    self.free[small].remove((s, i))
                    self.reserved -= s
                    del self.seg[self.blk[i][5]], self.blk[i]

    def malloc(self, nbytes):
        nbytes = int(nbytes)
        if nbytes <= 0:
            return 0, 0
        size = max(512, (nbytes + 511) // 512 * 512)
        small = size <= _MB
        fl = self.free[small]
        k = bisect.bisect_left(fl, (size, 0))
        if k < len(fl):
            i = fl.pop(k)[1]
        else:
            seg = 2 * _MB if small else 20 * _MB if size <= 10 * _MB else (size + 2 * _MB - 1) // (2 * _MB) * (2 * _MB)
            eff = seg if (not small and seg - size <= _MB) else size
            if self.capacity and self.reserved + seg > self.capacity:
                self.empty_cache()
                if self.allocated + eff > self.capacity:
                    return -1, eff
            i = self._new(seg, small, None, None, self.n + 1)
            self.seg[i] = seg
            self.reserved += seg
            if self.reserved > self.peak_reserved:
                self.peak_reserved = self.reserved
        b = self.blk[i]
        rest = b[0] - size
        if rest >= 512 if small else rest > _MB:
            j = self._new(rest, small, i, b[3], b[5])
            if b[3]:
                self.blk[b[3]][2] = j
            b[0], b[3] = size, j
            self.blk[j][4] = True
            bisect.insort(fl, (rest, j))
        b[4] = False
        self.allocated += b[0]
        if self.allocated > self.peak_allocated:
            self.peak_allocated = self.allocated
        return i, b[0]

    def release(self, i):
        if i <= 0:
            return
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
        self.peak_allocated = self.allocated
        self.peak_reserved = self.reserved


class _Abort(BaseException):
    pass


class World:
    def __init__(self, size, comm_us, capacity=None, seed=0):
        self.size, self.comm_us, self.capacity, self.seed = size, comm_us, capacity, seed
        self.a2a_us, self.logical_bytes, self.net_us, self.io, self.net_cost = None, None, None, {}, None   # set by the task: all-to-all model; real size of a small stand-in tensor
        self.cv = threading.Condition()
        self.coll, self.p2p = {}, {}
        self.waiting, self.live, self.error = {}, size, None
        self.ranks = [Rank(self, r) for r in range(size)]
        self.trace = [[] for _ in range(size)]
        self.shared_flow = {}   # cluster/node-level shared fluid channels: chan -> [(a, b, rate)]
        self.buffers = []       # buffer hazard scoreboard records

    def block(self, rank, ready, what):
        """wait (holding cv) until ready(); if every live rank is blocked, nobody can make progress: deadlock"""
        while not ready():
            if self.error:
                raise _Abort()
            self.waiting[rank] = (what, ready)
            if len(self.waiting) >= self.live and not any(f() for _, f in self.waiting.values()):
                self.error = DeadlockError("deadlock: " + "; ".join(f"rank {r} waits for {w}" for r, (w, _) in sorted(self.waiting.items())))
                self.cv.notify_all()
                raise self.error
            self.cv.wait(0.5)
            self.waiting.pop(rank, None)


class Rank:
    def __init__(self, world, rank):
        self.world, self.rank = world, rank
        self.host = 0.0
        self.streams = {"compute": 0.0}
        self.cur = "compute"
        self.gseq = {}
        self.lane = {}
        self.resident = []   # (start, end, SMs it holds, stream) of recent collectives
        self.late = 0.0   # host time that send/receive pairs cost after the next launch
        self.queued = {}   # per stream: the latest kernels as (trace entry, time alone, parts, grid)
        self.last_kernel = None   # (start, end, length of one part, stream, kernels in the uninterrupted block so far, length of one part alone, grid)
        self.link = {}   # busy-until time of this GPU's PCIe directions, disk share ...
        self.flow = {}   # fluid channels: segments (start, end, rate in use)
        self.active_flows = []  # concurrent DMA flows for exact weighted max-min fair processor sharing
        self.nsend, self.nrecv = {}, {}
        self.mem = self.peak = 0.0
        self.use_allocator = (world.capacity is None or world.capacity >= 16 * _MB)
        self.allocator = _CachingAllocator(world.capacity) if self.use_allocator else None
        self.scope = []
        self.rng = np.random.default_rng([world.seed, rank])
        self.busy_hook = None   # optional clock model: f(stream_start, idle_before, calibrated_us) -> us


def _me():
    return _tls.rank


def rank():
    return _me().rank


def world_size():
    return _me().world.size


SMS = 132
LATE = .5    # a collective called while compute runs: GPUs join at their own kernel boundaries, the last one about half a kernel later (FSDP2 timeline: .5-.6)
RACE = {"static": 1.7, "dynamic": 1.1, "fine": 2.9}   # kernels that get in before a collective which is ready at the same moment (slowest GPU of 4-8; measured 1.2-2.0, 1.0-1.3, 2.7-3.1)
COLL_SUBMIT_FRAC = 1.0   # NCCL host launch completes before GPU stream starts collective


STATIC = [(80, 156, 310, 640, 1280, 2700), (1.95, 1.65, 1.5, 1.38, 1.28, 1.2)]   # (kernel time alone us, slowdown); gpu.py sets the fitted profile's curve
_STREAMK_SHORT = 0.0


def set_static_curve(xs, ys, streamk_short_ratio=0.0):
    global _STREAMK_SHORT
    STATIC[0], STATIC[1] = tuple(float(x) for x in xs), tuple(float(y) for y in ys)
    _STREAMK_SHORT = float(streamk_short_ratio)


def _slow(sms, grid, us=0.0, ctas=0):
    """slowdown of a compute kernel that starts while collectives occupy `sms` of the 132 SMs. static: a cuBLAS GEMM, cut into 128-132 blocks that fill the
    GPU once, needs a second round when fewer than 128 SMs are free (measured ~2.0x); long GEMMs have many tiles per block and lose less. Short 132-CTA
    cuBLAS Stream-K persistent GEMMs (< 35 us) exhibit a shorter tail (~1.5x). dynamic (attention) and fine (many small blocks: element-wise
    kernels, Triton): blocks go wherever there is room"""
    if sms <= 0:
        return 1.0
    sms = min(SMS - 1, sms)
    if grid != "static": return SMS / (SMS - sms)
    if SMS - sms >= 128: return 1.0
    if _STREAMK_SHORT > 0.0 and ctas == 132 and us < 35.0:
        return _STREAMK_SHORT
    return float(np.interp(us, *STATIC))


def _stretch(me, t, alone, parts, grid, stream, ctas=0):
    """end of a group of kernels that starts at t. Sums SMs across all simultaneously overlapping collectives on other streams."""
    part_us = alone / parts
    for _ in range(parts):
        tot_sms = sum(c[2] for c in me.resident if c[3] != stream and c[0] <= t < c[1])
        t += part_us * (_slow(tot_sms, grid, part_us, ctas) if tot_sms > 0 else 1.0)
    return t


def _slow_queued(me, start, stream):
    """a collective that starts at `start` also slows the kernels that were queued on other streams before it was called but run after that moment"""
    for name, q in me.queued.items():
        if name == stream or not q or q[-1][0]["ts"] + q[-1][0]["dur"] <= start: continue
        old = end = None
        for e, alone, parts, grid, ctas in q:
            a, b = e["ts"], e["ts"] + e["dur"]
            if b > start: t = max(a, end or 0.0); e["ts"], e["dur"] = t, max(b - a, _stretch(me, t, alone, parts, grid, name, ctas) - t); end = t + e["dur"]
            old = b
        me.streams[name] = end if me.streams[name] <= old + 1e-6 else max(me.streams[name], end)


def kernel(name, us, args=None, fn=None, host_us=0.0, jitter_us=0.0, parts=1, grid="dynamic", ctas=0):
    """queue a GPU kernel of calibrated duration `us` on the current stream; launching it keeps the host busy for host_us.
    parts: how many kernels of equal length it stands for. grid: how they share the GPU with a collective on another stream"""
    me = _me()
    if jitter_us:
        us = max(0.0, us + jitter_us * me.rng.standard_normal())   # seeded: the same on every run
    st = max(me.streams[me.cur], me.host)
    if me.busy_hook:
        us = me.busy_hook(st, max(0.0, st - me.streams[me.cur]), us)
    alone = us; joined = me.last_kernel and me.last_kernel[3] == me.cur and abs(me.last_kernel[1] - st) < 1e-6   # part of one uninterrupted block of kernels?
    if me.resident:
        me.resident = me.resident[-8:]; us = _stretch(me, st, us, parts, grid, me.cur, ctas) - st
    us = max(us, me.host + host_us - st); me.host += host_us   # a launch-bound op ends when its last kernel is launched
    me.streams[me.cur] = st + us; me.last_kernel = (st, st + us, us / parts, me.cur, parts + (me.last_kernel[4] if joined else 0), alone / parts, grid)
    me.world.trace[me.rank].append({"name": name, "cat": "kernel", "ts": st, "dur": us, "stream": me.cur, "scope": "/".join(me.scope), "args": args or {}})
    if me.world.net_cost: me.queued[me.cur] = me.queued.get(me.cur, [])[-63:] + [(me.world.trace[me.rank][-1], alone, parts, grid, ctas)]
    return fn() if fn else None


class Work:
    def __init__(self, key, kind, peer, buf):
        self.key, self.kind, self.peer, self.buf = key, kind, peer, buf

    def wait(self):
        me, w = _me(), _me().world
        with w.cv:
            w.block(me.rank, lambda: w.p2p.get(self.key, {}).get("end") is not None, f"{self.kind} {'to' if self.kind == 'isend' else 'from'} rank {self.peer}")
            m = w.p2p[self.key]
            # Re-check reverse direction at wait() time (after both isend & irecv of a swap are posted) for thread-order determinism
            a, b, _ = self.key
            if not m.get("is_both"):
                for rk, rm in w.p2p.items():
                    if rk[0] == b and rk[1] == a:
                        r_st = rm.get("start")
                        r_end = rm.get("end")
                        if (r_st is not None and r_end is not None and r_st < m["end"] and r_end > m["start"]) or (
                            r_st is None and rm.get("isend", rm.get("irecv", 1e30)) <= m["end"]
                        ):
                            m["end"] = m["start"] + m["d_both"]
                            m["is_both"] = True
                            break
        if self.kind == "irecv":
            self.buf[...] = m["data"]
        t = max(me.streams[me.cur], me.host); end = me.streams[me.cur] = max(t, m["end"])
        if w.net_cost: me.lane[self.kind] = max(me.lane.get(self.kind, 0.0), m["end"]); me.late += w.net_cost("p2p_late", m["bytes"], (me.rank, self.peer))[0]
        w.trace[me.rank].append({"name": self.kind, "cat": "comm", "ts": t, "dur": end - t, "wait": max(0.0, min(end, m["start"]) - t), "stream": me.cur, "scope": "/".join(me.scope), "args": {"peer": self.peer, "bytes": m["bytes"]}})


class AsyncWork:
    def __init__(self, x, y, end):
        self.x, self.y, self.end = x, y, end

    def _copy_result(self):
        if self.x is not None:
            self.x[...] = self.y

    def wait(self):
        """the current stream (not the host) waits for the collective"""
        me = _me(); self._copy_result(); me.streams[me.cur] = max(me.streams[me.cur], self.end)


class Worker:
    """a background CPU thread (for disk writes and so on): `with worker:` queues work on it, torch.cuda.synchronize() does not wait for it, join() does"""
    def __init__(self):
        me = _me(); self.name = f"worker{len(me.streams)}"; me.streams[self.name] = me.host

    def __enter__(self):
        me = _me(); self.old, me.cur = me.cur, self.name; me.streams[self.name] = max(me.streams[self.name], me.host)

    def __exit__(self, *a):
        _me().cur = self.old

    def join(self):
        me = _me(); me.host = max(me.host, me.streams[self.name])


class dist:
    """torch.distributed look-alike (NCCL backend semantics)"""

    @staticmethod
    def _coll(name, x, nbytes, combine, us=None, host_us=0.0, group=None, async_op=False):
        me, w = _me(), _me().world; g = tuple(range(w.size)) if group is None else tuple(sorted(group))
        if me.rank not in g:
            raise ValueError(f"rank {me.rank} is not in group {g}")
        key = (g, me.gseq.get(g, 0)); me.gseq[g] = key[1] + 1
        extra = w.net_cost(name, nbytes, g) if w.net_cost and us is None else (0.0, 0.0)
        pre_h = COLL_SUBMIT_FRAC * extra[0]
        me.host += pre_h
        stream = "nccl" if async_op else me.cur; lane = me.lane.get(g, 0.0)
        t = max(me.streams[me.cur], me.host, lane)   # operations of one communicator run one after the other, whatever stream they are called on
        me.host += extra[0] - pre_h                  # remaining host post-submit bookkeeping overlaps with GPU start
        hold = None
        if extra[1] and me.last_kernel and me.last_kernel[3] != stream:   # its kernel needs free SMs: it waits for the compute kernel that is running ...
            a, b, part, _, n, one, grid = me.last_kernel; run = next((e for nm, q in me.queued.items() if nm != stream for e in q if e[0]["ts"] < t < e[0]["ts"] + e[0]["dur"] - 1e-6), None)
            if run: t0, one_k = run[0]["ts"], run[0]["dur"] / run[2]; t = hold = min(t0 + run[0]["dur"], t0 + -(-(t - t0) // one_k) * one_k); t += LATE * one_k   # this GPU joins at the next kernel boundary and waits there for the last one
            elif t == lane or t <= b + 1.0: t += min(n, RACE[grid]) * one   # ... or, if the next block of kernels is ready at the same moment, for those that get in first on some GPU
            me.last_kernel = (a, b, part, me.last_kernel[3], 0, one, grid)   # the next block starts here
        with w.cv:
            c = w.coll.setdefault(key, {"name": name, "t": {}, "x": {}})
            if c["name"] != name:
                w.error = RuntimeError(f"collective #{key[1]}: rank {me.rank} calls {name}, another rank calls {c['name']}"); w.cv.notify_all(); raise w.error
            c["t"][me.rank], c["x"][me.rank] = t, (x.copy() if isinstance(x, np.ndarray) else x)
            if len(c["t"]) == len(g):
                xs = [c["x"][r] for r in g]
                c["out"] = combine(xs)
                d = us(xs) if us else (w.net_us(name, nbytes, g) if w.net_us else w.comm_us(name, nbytes))
                c["start"] = max(c["t"].values()); c["end"] = [c["start"] + v for v in (d if isinstance(d, (list, tuple)) else [d] * len(g))]
                w.cv.notify_all()
            w.block(me.rank, lambda: "end" in c, f"{name} #{key[1]} (arrived: {sorted(c['t'])})")
        end = c["end"][g.index(me.rank)]; me.host += host_us + me.late; me.late = 0.0
        if not async_op: me.streams[me.cur] = end
        if w.net_cost or async_op: me.lane[g] = end
        if extra[1]: hold = hold or c["start"]; me.resident.append((hold, end, extra[1], stream)); _slow_queued(me, hold, stream)
        w.trace[me.rank].append({"name": name, "cat": "comm", "ts": t, "dur": end - t, "wait": c["start"] - t, "stream": stream, "scope": "/".join(me.scope), "args": {"bytes": nbytes}})
        me.coll_end = end; return c["out"]

    @staticmethod
    def all_reduce(x, nbytes=None, group=None, async_op=False):
        """in place, sum. group = list of ranks (default: all). async_op=True: runs next to the current stream; call .wait() on the result before using x"""
        y = dist._coll("all_reduce", x, nbytes or x.nbytes, lambda a: sum(a[1:], a[0].copy()), group=group, async_op=async_op)
        if async_op: return AsyncWork(x, y, _me().coll_end)
        x[...] = y

    @staticmethod
    def reduce_scatter(x, nbytes=None, group=None, async_op=False, out=None):
        """sum over the group; returns this rank's 1/len(group) slice (or AsyncWork if async_op=True, writing into `out`). nbytes = size of the whole x"""
        g = sorted(group if group is not None else range(_me().world.size)); y = dist._coll("reduce_scatter", x, nbytes or x.nbytes, lambda a: sum(a[1:], a[0].copy()), group=g, async_op=async_op)
        part = np.array_split(y, len(g))[g.index(_me().rank)].copy()
        if async_op: return AsyncWork(out, part, _me().coll_end)
        if out is not None: out[...] = part
        return part

    @staticmethod
    def all_gather(x, nbytes=None, group=None, async_op=False, out=None):
        """concatenate every rank's x in group order (or AsyncWork if async_op=True, writing into `out`). nbytes = size of the whole result"""
        g = sorted(group if group is not None else range(_me().world.size)); y = dist._coll("all_gather", x, nbytes or x.nbytes * len(g), np.concatenate, group=g, async_op=async_op).copy()
        if async_op: return AsyncWork(out, y, _me().coll_end)
        if out is not None: out[...] = y
        return y

    @staticmethod
    def all_gather_object(obj):
        """small Python metadata; costs one small all_reduce and, as in torch, the host waits for it"""
        o = dist._coll("all_gather_object", obj, 4096, list, us=lambda a: _me().world.comm_us("all_reduce", 4096)); cuda.synchronize()
        return o

    @staticmethod
    def all_to_all(objs, nbytes, name="all_to_all", lat_us=None, host_us=0.0,
                   group=None, async_op=False, recv_nbytes=None):
        from collective_layout import subgroup_times, validate_splits

        me = _me()
        ranks = sorted(group) if group is not None else list(range(me.world.size))
        if len(objs) != len(ranks) or len(nbytes) != len(ranks):
            raise ValueError("Expected one payload and byte count per communicator member")
        payload = (list(objs), list(nbytes), recv_nbytes)
        received = dist._coll(
            name, payload, sum(nbytes), validate_splits,
            us=lambda items: subgroup_times([item[1] for item in items], ranks,
                                            me.world.size, me.world.a2a_us, lat_us),
            host_us=host_us, group=ranks, async_op=async_op,
        )
        if async_op:
            return AsyncWork(None, None, me.coll_end)
        index = ranks.index(me.rank)
        return [row[index] for row in received]

    @staticmethod
    def barrier(group=None, async_op=False):
        dist._coll("barrier", 0, 0, lambda a: None, us=lambda a: 0.0,
                   group=group, async_op=async_op)
        if async_op:
            return AsyncWork(None, None, _me().coll_end)

    @staticmethod
    def _p2p(kind, buf, peer, nbytes):
        me, w = _me(), _me().world
        a, b = (me.rank, peer) if kind == "isend" else (peer, me.rank)
        cnt = me.nsend if kind == "isend" else me.nrecv
        k = (a, b, cnt.get(peer, 0)); cnt[peer] = k[2] + 1
        if w.net_cost: me.host += w.net_cost("p2p", nbytes or 0, (a, b))[0]
        t = max(me.streams[me.cur], me.host, me.lane.get(kind, 0.0))
        with w.cv:
            m = w.p2p.setdefault(k, {"end": None})
            m[kind] = t
            if kind == "isend":
                m["data"] = np.array(buf); m["bytes"] = nbytes or w.logical_bytes or np.asarray(buf).nbytes
            if "isend" in m and "irecv" in m:
                m["start"] = max(m["isend"], m["irecv"])
                nb = m["bytes"]
                d_both = w.net_us("p2p", nb, (a, b)) if w.net_us else w.comm_us("p2p", nb)
                if w.net_us:
                    d_one = w.net_us("p2p_one_way", nb, (a, b)) if getattr(w.net_us, "supports_p2p_one_way", False) else d_both
                else:
                    try:
                        d_one = w.comm_us("p2p_one_way", nb)
                    except KeyError:
                        d_one = d_both
                m["d_both"] = d_both
                has_rev = False
                if d_one != d_both:
                    for rk, rm in w.p2p.items():
                        if rk[0] == b and rk[1] == a:
                            r_end = rm.get("end")
                            r_st = rm.get("start")
                            if r_st is not None and r_end is not None:
                                if r_st < m["start"] + d_one and r_end > m["start"]:
                                    has_rev = True
                                    rm["end"] = max(r_end, r_st + rm.get("d_both", d_both))
                                    rm["is_both"] = True
                            else:
                                r_post = rm.get("isend", rm.get("irecv", None))
                                if r_post is not None and r_post <= m["start"] + d_one:
                                    has_rev = True
                m["is_both"] = has_rev or (d_one == d_both)
                m["end"] = m["start"] + (d_both if m["is_both"] else d_one)
                w.cv.notify_all()
        return Work(k, kind, peer, buf)

    @staticmethod
    def isend(buf, dst, nbytes=None):
        return dist._p2p("isend", buf, dst, nbytes)

    @staticmethod
    def irecv(buf, src, nbytes=None):
        return dist._p2p("irecv", buf, src, nbytes)


class cuda:
    """torch.cuda look-alike"""
    OutOfMemoryError = OutOfMemoryError

    class Stream:
        n = 0

        def __init__(self):
            me = _me(); self.name = f"stream{len(me.streams)}"; me.streams[self.name] = me.host

        def wait_stream(self, other):
            me = _me(); o = other if isinstance(other, str) else other.name
            me.streams[self.name] = max(me.streams[self.name], me.streams[o])

    @staticmethod
    @contextlib.contextmanager
    def stream(s):
        me = _me(); old, me.cur = me.cur, (s if isinstance(s, str) else s.name)
        try:
            yield
        finally:
            me.cur = old

    class Event:
        def record(self):
            me = _me(); self.t = max(me.streams[me.cur], me.host)

        def wait(self):
            me = _me(); me.streams[me.cur] = max(me.streams[me.cur], self.t)

        def synchronize(self):
            me = _me(); me.host = max(me.host, self.t)

        def elapsed_time(self, other):
            return (other.t - self.t) / 1e3   # ms, as in torch

    @staticmethod
    def synchronize():
        me = _me(); me.host = max([me.host] + [t for n, t in me.streams.items() if not n.startswith("worker")] + [c[1] for c in me.resident])

    @staticmethod
    def memory_allocated():
        return int(_me().mem)

    @staticmethod
    def max_memory_allocated():
        return int(_me().peak)

    @staticmethod
    def memory_reserved():
        me = _me()
        return int(me.allocator.reserved if me.use_allocator else me.mem)

    @staticmethod
    def max_memory_reserved():
        me = _me()
        return int(me.allocator.peak_reserved if me.use_allocator else me.peak)

    @staticmethod
    def empty_cache():
        me = _me()
        if me.use_allocator:
            me.allocator.empty_cache()

    @staticmethod
    def reset_peak_memory_stats():
        me = _me()
        if me.use_allocator:
            me.allocator.reset_peak()
            me.peak = float(me.allocator.peak_allocated)
        else:
            me.peak = me.mem


def alloc(nbytes, what="tensor"):
    """count an allocation on this rank using PyTorch CUDACachingAllocator rules; free(h) releases it.
    Returns a BufferHandle for hazard tracking."""
    me = _me(); cap = me.world.capacity
    if me.use_allocator:
        blk_id, ab = me.allocator.malloc(nbytes)
        if blk_id < 0:
            raise OutOfMemoryError(
                f"CUDA out of memory. Rank {me.rank} tried to allocate {ab / 2**30:.2f} GiB for {what}; "
                f"{me.allocator.allocated / 2**30:.2f} GiB allocated, {me.allocator.reserved / 2**30:.2f} of {cap / 2**30:.2f} GiB reserved"
            )
        me.mem = float(me.allocator.allocated)
        me.peak = float(me.allocator.peak_allocated)
    else:
        blk_id, ab = 0, nbytes
        me.mem += ab; me.peak = max(me.peak, me.mem)
        if cap and me.mem > cap:
            raise OutOfMemoryError(f"CUDA out of memory. Rank {me.rank} tried to allocate {ab / 2**30:.2f} GiB for {what}; {me.mem / 2**30:.2f} of {cap / 2**30:.2f} GiB in use after it")
    w = me.world
    with w.cv:
        bid = len(w.buffers)
        w.buffers.append({"rank": me.rank, "nbytes": ab, "name": what, "freed": False, "accesses": []})
    return BufferHandle(ab, bid, me.rank, what, blk_id=blk_id)


def transient(nbytes, what="kernel workspace"):
    h = alloc(nbytes, what)
    free(h)


def free(h):
    me = _me()
    if isinstance(h, BufferHandle):
        w = me.world
        with w.cv:
            rec = w.buffers[h.buf_id]
            if rec["rank"] != me.rank:
                raise BufferHazardError(f"cross-rank free on buffer '{rec['name']}'")
            if rec["freed"]:
                raise BufferHazardError(f"double-free on buffer '{rec['name']}'")
            rec["freed"] = True
            h.freed = True
        h.pop()
        if me.use_allocator and h.blk_id > 0:
            me.allocator.release(h.blk_id)
            me.mem = float(me.allocator.allocated)
            return
        if not me.use_allocator:
            me.mem -= h.nbytes
        return
    me.mem -= h.pop()


def buf_use(h, mode="read", start_t=None, end_t=None):
    """Record a read or write access to BufferHandle `h` on the current stream; raises BufferHazardError
    on cross-stream WAR/RAW/WAW overlap (missing Event sync) or use-after-free."""
    if not isinstance(h, BufferHandle):
        return
    me = _me(); w = me.world
    is_write = (mode == "write")
    with w.cv:
        rec = w.buffers[h.buf_id]
        if rec["rank"] != me.rank:
            raise BufferHazardError(f"cross-rank access on buffer '{rec['name']}' (owner r{rec['rank']}, accessor r{me.rank})")
        if rec["freed"]:
            raise BufferHazardError(f"use-after-free on buffer '{rec['name']}' on rank {me.rank}")
        if start_t is None or end_t is None:
            tr = w.trace[me.rank]
            if not tr:
                return
            ev = tr[-1]
            start_t = ev["ts"]
            end_t = ev["ts"] + ev["dur"]
        cur = me.cur
        for a, b, st_name, prev_w in rec["accesses"]:
            if st_name == cur:
                continue
            if (is_write or prev_w) and start_t < b - 1e-6 and a < end_t - 1e-6:
                kind = "WAW" if (is_write and prev_w) else ("WAR" if is_write else "RAW")
                raise BufferHazardError(
                    f"{kind} buffer hazard on rank {me.rank} buffer '{rec['name']}': "
                    f"{cur} [{start_t:.2f}, {end_t:.2f}] overlaps {st_name} [{a:.2f}, {b:.2f}]"
                )
        rec["accesses"].append((float(start_t), float(end_t), cur, is_write))
        if len(rec["accesses"]) > 256:
            rec["accesses"] = rec["accesses"][-128:]


def shared_transfer(name, nbytes, lat, bw, chans_caps, start_t=None, args=None):
    """Fluid multi-channel transfer contending on cluster/node-level shared channels across ALL ranks.
    chans_caps: sequence of (channel_name, capacity_bytes_per_us). Returns (first_active_t, end_t)."""
    me = _me(); w = me.world
    with w.cv:
        t0 = max(me.streams[me.cur], me.host)
        if start_t is not None and start_t >= 0.0:
            t0 = max(t0, float(start_t))
        t = t0; left = float(nbytes); first = None
        flows = [w.shared_flow.setdefault(c, []) for c, _ in chans_caps]
        cuts = sorted({x for fl in flows for a, b, _ in fl for x in (a, b) if x > t})
        new = []
        for y in cuts + [None]:
            r = float(bw)
            for (_, cap), fl in zip(chans_caps, flows):
                r = min(r, float(cap) - sum(rr for a, b, rr in fl if a <= t < b))
            if r > 1e-12:
                span = left / r if y is None else min(left / r, y - t)
                first = t if first is None else first; new.append((t, t + span, r)); left -= r * span; t += span
                if left <= 1e-6:
                    break
            if y is not None:
                t = max(t, y)
        for fl in flows:
            fl.extend(new)
        end_t = t + float(lat)
        first_t = t0 if first is None else first
        me.streams[me.cur] = end_t
        w.trace[me.rank].append({
            "name": name, "cat": "io", "ts": t0, "dur": end_t - t0, "wait": first_t - t0,
            "stream": me.cur, "scope": "/".join(me.scope), "args": {"bytes": nbytes, **(args or {})},
        })
        return first_t, end_t


class AsyncCluster:
    """Native single-threaded asynchronous multi-GPU cluster simulator backed by R real Ranks,
    per-rank HBM & hazard scoreboards, and cluster/node-level shared links (NVMe/NVLink/RoCE)."""

    def __init__(self, world_size, comm_us=None, capacity=None, seed=0, io=None, net_us=None, net_cost=None):
        self.world = World(world_size, comm_us, capacity=capacity, seed=seed)
        self.world.io = io or {}
        self.world.net_us = net_us
        self.world.net_cost = net_cost

    @contextlib.contextmanager
    def on_rank(self, r, stream=None, host_t=None):
        rk = self.world.ranks[r]
        prev_rank = getattr(_tls, "rank", None)
        _tls.rank = rk
        prev_cur = rk.cur
        try:
            if host_t is not None:
                rk.host = float(host_t)
            if stream is not None:
                if stream not in rk.streams:
                    rk.streams[stream] = rk.host
                rk.cur = stream
            yield rk
        finally:
            rk.cur = prev_cur
            if prev_rank is None:
                if hasattr(_tls, "rank"):
                    delattr(_tls, "rank")
            else:
                _tls.rank = prev_rank

    def rank_stream_t(self, r, stream="compute"):
        rk = self.world.ranks[r]
        return rk.streams.get(stream, 0.0)

    def set_rank_stream_t(self, r, t, stream="compute"):
        rk = self.world.ranks[r]
        rk.streams[stream] = max(rk.streams.get(stream, 0.0), float(t))
        return rk.streams[stream]

    def set_rank_host(self, r, t):
        rk = self.world.ranks[r]
        rk.host = float(t)

    def shared_transfer(self, r, stream, name, nbytes, lat, bw, chans_caps, start_t=None, args=None):
        with self.on_rank(r, stream=stream, host_t=start_t):
            return shared_transfer(name, nbytes, lat, bw, chans_caps, start_t=start_t, args=args)

    def profile(self):
        return Profile(self.world)


def _transfer(name, nbytes, kind, args=None):
    """move bytes on the current stream. io[kind] = (latency us, bytes/us, channel): transfers on one channel of this GPU share it one at a
    time, and a later one may use the gaps left by earlier ones (it starts when its own stream is ready).
    io[kind] = (latency us, bytes/us, name, ((channel, capacity bytes/us), ...)): fluid channels. The transfer runs at min(its own rate,
    capacity left on every channel it crosses); transfers already placed keep their rate (first come, first served)"""
    me = _me(); spec = me.world.io[kind]
    if len(spec) == 4:
        return _transfer_flow(me, name, nbytes, spec, args)
    lat, bw, chan = spec; t0 = t = max(me.streams[me.cur], me.host); left = nbytes / bw; busy = me.link.setdefault(chan, []); first = None
    for a, b in list(busy):
        if b <= t: continue
        if a > t:
            use = min(left, a - t); first = t if first is None else first; left -= use; busy.append((t, t + use)); t += use
            if left <= 1e-9: break
        t = max(t, b)
    if left > 1e-9: first = t if first is None else first; busy.append((t, t + left)); t += left
    busy.sort(); me.streams[me.cur] = t + lat
    me.world.trace[me.rank].append({"name": name, "cat": "io", "ts": t0, "dur": t + lat - t0, "wait": first - t0, "stream": me.cur, "scope": "/".join(me.scope), "args": {"bytes": nbytes, **(args or {})}})


def _transfer_flow(me, name, nbytes, spec, args):
    """Exact weighted max-min fair processor sharing across concurrent DMA transfers on shared channels."""
    lat, bw, _, raw_caps = spec
    caps = [(c[0], float(c[1]), float(c[2]) if len(c) >= 3 else 1.0) for c in raw_caps]
    t0 = max(me.streams[me.cur], me.host)
    tr_list = me.world.trace[me.rank]
    tr_idx = len(tr_list)
    tr_list.append({"name": name, "cat": "io", "ts": t0, "dur": float(lat), "wait": 0.0, "stream": me.cur, "scope": "/".join(me.scope), "args": {"bytes": nbytes, **(args or {})}})

    # Prune flows whose transfer body finished before t0; compute remaining bytes for overlapping flows
    keep = []
    for f in me.active_flows:
        if f["body_end"] <= t0 + 1e-9:
            continue
        done = 0.0
        new_segs = []
        for a, b, rr in f["segs"]:
            if b <= t0 + 1e-12:
                done += rr * (b - a)
                new_segs.append((a, b, rr))
            elif a < t0 - 1e-12:
                done += rr * (t0 - a)
                new_segs.append((a, t0, rr))
        f["segs"] = new_segs
        f["rem"] = max(0.0, f["nbytes"] - done)
        if f["rem"] > 1e-6:
            keep.append(f)

    f_new = {
        "stream": me.cur, "t0": t0, "nbytes": float(nbytes), "rem": float(nbytes),
        "lat": float(lat), "bw": float(bw), "caps": caps,
        "segs": [], "body_end": t0, "end_t": t0 + float(lat), "trace_idx": tr_idx,
    }
    if f_new["rem"] > 1e-6:
        keep.append(f_new)
    me.active_flows = keep

    # Weighted max-min fair water-filling from t = t0 across all active overlapping flows
    t = t0
    while True:
        act = [f for f in keep if f["rem"] > 1e-6]
        if not act:
            break
        rate = [0.0] * len(act)
        frozen = [False] * len(act)
        ch_cap = {}
        for f in act:
            for c, cap, _ in f["caps"]:
                ch_cap[c] = cap if c not in ch_cap else min(ch_cap[c], cap)
        while not all(frozen):
            used = {c: 0.0 for c in ch_cap}
            free_w = {c: 0.0 for c in ch_cap}
            for i, f in enumerate(act):
                for c, _, w_c in f["caps"]:
                    used[c] += w_c * rate[i]
                    if not frozen[i]:
                        free_w[c] += w_c
            cands = [act[i]["bw"] - rate[i] for i in range(len(act)) if not frozen[i]]
            cands += [(ch_cap[c] - used[c]) / free_w[c] for c in ch_cap if free_w[c] > 1e-12]
            inc = max(0.0, min(cands))
            for i in range(len(act)):
                if not frozen[i]:
                    rate[i] += inc
            for c in ch_cap:
                used[c] = sum(w_c * rate[i] for i, f in enumerate(act) for cc, _, w_c in f["caps"] if cc == c)
            for i, f in enumerate(act):
                if frozen[i]:
                    continue
                if rate[i] >= f["bw"] - 1e-9 or any(used[c] >= ch_cap[c] - 1e-9 for c, _, _ in f["caps"]):
                    frozen[i] = True
        dt = min(act[i]["rem"] / max(rate[i], 1e-12) for i in range(len(act)))
        for i, f in enumerate(act):
            if rate[i] > 1e-12:
                f["segs"].append((t, t + dt, rate[i]))
            f["rem"] -= rate[i] * dt
            if f["rem"] <= 1e-6:
                f["rem"] = 0.0
                f["body_end"] = t + dt
                f["end_t"] = f["body_end"] + f["lat"]
        t += dt

    for f in keep:
        me.streams[f["stream"]] = max(me.streams[f["stream"]], f["end_t"])
        tr_list[f["trace_idx"]]["dur"] = f["end_t"] - f["t0"]
    me.streams[me.cur] = max(me.streams[me.cur], f_new["end_t"])
    tr_list[tr_idx]["dur"] = f_new["end_t"] - t0


def h2d(nbytes):
    """CPU -> GPU copy from pinned memory, like x.to("cuda", non_blocking=True): queued on the current stream"""
    _transfer("h2d", nbytes, "h2d")


def d2h(nbytes):
    """GPU -> CPU copy into pinned memory, queued on the current stream"""
    _transfer("d2h", nbytes, "d2h")


def disk_write(nbytes):
    """write from CPU memory to storage, queued on the current stream (use a separate one for a background writer)"""
    _transfer("disk_write", nbytes, "disk_write")


def disk_read(nbytes):
    _transfer("disk_read", nbytes, "disk_read")


def cpu_task(name, us):
    """work done by CPU threads in the foreground: the host waits for queued GPU work it depends on only if you synchronize first"""
    me = _me(); me.world.trace[me.rank].append({"name": name, "cat": "cpu", "ts": me.host, "dur": us, "stream": "cpu", "scope": "/".join(me.scope), "args": {}}); me.host += us


def host_work(us):
    """Python-side time (data loading, planning, .item() loops ...)"""
    _me().host += us


@contextlib.contextmanager
def record_function(name):
    me = _me(); me.scope.append(name)
    try:
        yield
    finally:
        me.scope.pop()


class Profile:
    """torch.profiler look-alike over the recorded timeline"""

    def __init__(self, world):
        self.trace, self.size = world.trace, world.size
        self.total = max(max([r.host] + list(r.streams.values())) for r in world.ranks)
        self.step_us = self.total
        self.peak_bytes = [r.peak for r in world.ranks]

    def kernel_overlap_us(self):
        """time during which two kernels of one GPU run at once on different streams (worst GPU). The emulator gives both full
        speed, a real GPU does not: a plan with a large value here is too optimistic"""
        worst = 0.0
        for tr in self.trace:
            end = tot = 0.0
            for s, e in sorted((x["ts"], x["ts"] + x["dur"]) for x in tr if x["cat"] == "kernel"):
                tot += max(0.0, min(e, end) - s); end = max(end, e)
            worst = max(worst, tot)
        return worst

    def key_averages(self):
        d = {}
        for tr in self.trace:
            for e in tr:
                a = d.setdefault(e["name"], {"calls": 0, "total_us": 0.0, "wait_us": 0.0})
                a["calls"] += 1; a["total_us"] += e["dur"]; a["wait_us"] += e.get("wait", 0.0)
        return d

    def table(self):
        L = [f"{'Name':24s}{'Calls':>8s}{'Total ms':>11s}{'Avg us':>10s}{'Waiting ms':>12s}"]
        for n, a in sorted(self.key_averages().items(), key=lambda kv: -kv[1]["total_us"]):
            L.append(f"{n:24s}{a['calls']:8d}{a['total_us'] / 1e3:11.2f}{a['total_us'] / a['calls']:10.1f}{a['wait_us'] / 1e3:12.2f}")
        L.append("rank  busy %   peak GiB")
        for r, tr in enumerate(self.trace):
            L.append(f"{r:4d} {100 * sum(e['dur'] for e in tr if e['cat'] == 'kernel') / max(self.total, 1e-9):7.1f} {self.peak_bytes[r] / 2**30:10.2f}")
        return "\n".join(L)

    def export_chrome_trace(self, path):
        ev = [{"ph": "X", "name": e["name"], "cat": e["cat"], "pid": r, "tid": e["stream"], "ts": e["ts"], "dur": e["dur"], "args": {**e["args"], "scope": e["scope"], "wait_us": e.get("wait", 0.0)}} for r, tr in enumerate(self.trace) for e in tr]
        json.dump({"traceEvents": ev}, open(path, "w"))


def run_steady(fn, world_size, comm_us, curve, passes=4, **kw):
    """run() with the GPU clock effect of a long run: a GPU that is often idle runs its kernels faster. curve = measured
    (busy fraction, time ratio) points; repeated until busy fraction and speed agree."""
    ratio = [1.0] * world_size
    for _ in range(passes):
        def setup(r, q=tuple(ratio)):
            r.busy_hook = lambda st, idle, us: us * q[r.rank]
        out, prof = run(fn, world_size, comm_us, setup=setup, **kw)
        ratio = [float(np.interp(sum(e["dur"] for e in tr if e["cat"] == "kernel") / prof.total, *curve)) for tr in prof.trace]
    return out, prof


def run(fn, world_size, comm_us, capacity=None, seed=0, setup=None, a2a_us=None, logical_bytes=None, net_us=None, io=None, net_cost=None):
    """run fn() on every rank; -> (list of return values, Profile)"""
    w = World(world_size, comm_us, capacity, seed); w.a2a_us, w.logical_bytes, w.net_us, w.io, w.net_cost = a2a_us, logical_bytes, net_us, io or {}, net_cost; out, errs = [None] * world_size, []

    def target(r):
        _tls.rank = w.ranks[r]
        try:
            if setup:
                setup(w.ranks[r])
            out[r] = fn()
        except _Abort:
            pass
        except BaseException as e:  # noqa: BLE001
            errs.append((r, e))
            with w.cv:
                w.error = w.error or e
        finally:
            with w.cv:
                w.live -= 1; w.waiting.pop(r, None); w.cv.notify_all()
    th = [threading.Thread(target=target, args=(r,), daemon=True) for r in range(world_size)]
    [t.start() for t in th]; [t.join() for t in th]
    if errs:
        raise errs[0][1]
    if w.error:
        raise w.error
    return out, Profile(w)
