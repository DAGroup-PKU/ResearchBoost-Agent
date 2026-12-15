"""emu_cpp: C++-accelerated drop-in replacement for emu.py.

Uses libemu_cpp.{dylib,so} via ctypes for all rank timeline state, SM preemption
(_slow/_stretch/_slow_queued), shared-channel PCIe/NVMe interval allocation,
collective/P2P timeline tracking, memory accounting, Profile metrics, and the
max-min fair fluid all-to-all solver.
"""
import contextlib
import ctypes
import json
import platform
import threading
from pathlib import Path

import numpy as np

_EXT = ".dylib" if platform.system() == "Darwin" else ".so"
_HERE = Path(__file__).resolve().parent
_LIB_PATH = (_HERE / f"libemu_cpp{_EXT}") if (_HERE / f"libemu_cpp{_EXT}").exists() else (_HERE.parent / "cpp" / f"libemu_cpp{_EXT}")
_lib = ctypes.CDLL(str(_LIB_PATH))

# C ABI signatures
_c_vp = ctypes.c_void_p
_c_int = ctypes.c_int
_c_dbl = ctypes.c_double
_c_u64 = ctypes.c_uint64
_c_sz = ctypes.c_size_t
_c_str = ctypes.c_char_p
_c_dblp = ctypes.POINTER(_c_dbl)
_c_intp = ctypes.POINTER(_c_int)
_c_strp = ctypes.POINTER(_c_str)

_lib.emu_world_create.argtypes = [_c_int, _c_dbl, _c_u64, _c_int]
_lib.emu_world_create.restype = _c_vp
_lib.emu_world_destroy.argtypes = [_c_vp]
_lib.emu_world_destroy.restype = None

_lib.emu_rank_get_stream.argtypes = [_c_vp, _c_int, _c_str, _c_dbl, _c_int]
_lib.emu_rank_get_stream.restype = _c_int
_lib.emu_rank_set_cur_stream.argtypes = [_c_vp, _c_int, _c_int]
_lib.emu_rank_set_cur_stream.restype = None
_lib.emu_rank_get_cur_stream.argtypes = [_c_vp, _c_int]
_lib.emu_rank_get_cur_stream.restype = _c_int
_lib.emu_rank_get_host.argtypes = [_c_vp, _c_int]
_lib.emu_rank_get_host.restype = _c_dbl
_lib.emu_rank_set_host.argtypes = [_c_vp, _c_int, _c_dbl]
_lib.emu_rank_set_host.restype = None
_lib.emu_rank_get_stream_t.argtypes = [_c_vp, _c_int, _c_int]
_lib.emu_rank_get_stream_t.restype = _c_dbl
_lib.emu_rank_set_stream_t.argtypes = [_c_vp, _c_int, _c_int, _c_dbl]
_lib.emu_rank_set_stream_t.restype = None
_lib.emu_rank_scope_push.argtypes = [_c_vp, _c_int, _c_str]
_lib.emu_rank_scope_push.restype = None
_lib.emu_rank_scope_pop.argtypes = [_c_vp, _c_int]
_lib.emu_rank_scope_pop.restype = None

_lib.emu_kernel.argtypes = [_c_vp, _c_int, _c_str, _c_dbl, _c_dbl, _c_dbl, _c_int, _c_int, _c_str, _c_int]
_lib.emu_kernel.restype = _c_dbl
_lib.emu_transfer.argtypes = [_c_vp, _c_int, _c_str, _c_dbl, _c_dbl, _c_dbl, _c_str, _c_str]
_lib.emu_transfer.restype = _c_dbl
_lib.emu_transfer_flow.argtypes = [_c_vp, _c_int, _c_str, _c_dbl, _c_dbl, _c_dbl, _c_int, ctypes.POINTER(_c_str), _c_dblp, _c_dblp, _c_str]
_lib.emu_transfer_flow.restype = _c_dbl
_lib.emu_shared_transfer.argtypes = [_c_vp, _c_int, _c_str, _c_dbl, _c_dbl, _c_dbl, _c_int, ctypes.POINTER(_c_str), _c_dblp, _c_dbl, _c_str, _c_dblp]
_lib.emu_shared_transfer.restype = _c_dbl
_lib.emu_buf_create.argtypes = [_c_vp, _c_int, _c_dbl, _c_str]
_lib.emu_buf_create.restype = _c_int
_lib.emu_buf_free.argtypes = [_c_vp, _c_int, _c_int]
_lib.emu_buf_free.restype = _c_int
_lib.emu_buf_access.argtypes = [_c_vp, _c_int, _c_int, _c_int, _c_dbl, _c_dbl]
_lib.emu_buf_access.restype = _c_int
_lib.emu_last_hazard_msg.argtypes = [_c_vp]
_lib.emu_last_hazard_msg.restype = _c_str
_lib.emu_cpu_task.argtypes = [_c_vp, _c_int, _c_str, _c_dbl]
_lib.emu_cpu_task.restype = None
_lib.emu_cuda_synchronize.argtypes = [_c_vp, _c_int]
_lib.emu_cuda_synchronize.restype = None
_lib.emu_alloc.argtypes = [_c_vp, _c_int, _c_dbl]
_lib.emu_alloc.restype = _c_int
_lib.emu_alloc_block.argtypes = [_c_vp, _c_int, _c_dbl, _c_dblp]
_lib.emu_alloc_block.restype = _c_int
_lib.emu_free_block.argtypes = [_c_vp, _c_int, _c_int, _c_dbl]
_lib.emu_free_block.restype = None
_lib.emu_empty_cache.argtypes = [_c_vp, _c_int]
_lib.emu_empty_cache.restype = None
_lib.emu_reset_peak_mem.argtypes = [_c_vp, _c_int]
_lib.emu_reset_peak_mem.restype = None
_lib.emu_transient.argtypes = [_c_vp, _c_int, _c_dbl]
_lib.emu_transient.restype = None
_lib.emu_free.argtypes = [_c_vp, _c_int, _c_dbl]
_lib.emu_free.restype = None
_lib.emu_mem_allocated.argtypes = [_c_vp, _c_int]
_lib.emu_mem_allocated.restype = _c_dbl
_lib.emu_max_mem_allocated.argtypes = [_c_vp, _c_int]
_lib.emu_max_mem_allocated.restype = _c_dbl
_lib.emu_mem_reserved.argtypes = [_c_vp, _c_int]
_lib.emu_mem_reserved.restype = _c_dbl
_lib.emu_max_mem_reserved.argtypes = [_c_vp, _c_int]
_lib.emu_max_mem_reserved.restype = _c_dbl

_lib.emu_coll_prepare_rank.argtypes = [_c_vp, _c_int, _c_str, _c_int, _c_dbl, _c_dbl, _c_dblp]
_lib.emu_coll_prepare_rank.restype = _c_dbl
_lib.emu_coll_finish_rank.argtypes = [_c_vp, _c_int, _c_str, _c_str, _c_int, _c_int, _c_int,
                                      _c_dbl, _c_dbl, _c_dbl, _c_dbl, _c_dbl, _c_dbl, _c_dbl]
_lib.emu_coll_finish_rank.restype = None
_lib.emu_p2p_get_lane.argtypes = [_c_vp, _c_int, _c_str]
_lib.emu_p2p_get_lane.restype = _c_dbl
_lib.emu_p2p_finish_wait.argtypes = [_c_vp, _c_int, _c_str, _c_int, _c_dbl, _c_dbl, _c_dbl, _c_int, _c_dbl]
_lib.emu_p2p_finish_wait.restype = None

_lib.emu_world_total_us.argtypes = [_c_vp]
_lib.emu_world_total_us.restype = _c_dbl
_lib.emu_world_kernel_overlap_us.argtypes = [_c_vp]
_lib.emu_world_kernel_overlap_us.restype = _c_dbl
_lib.emu_trace_count.argtypes = [_c_vp, _c_int]
_lib.emu_trace_count.restype = _c_sz
_lib.emu_trace_get.argtypes = [_c_vp, _c_int, _c_sz, _c_strp, _c_intp, _c_dblp, _c_dblp, _c_dblp, _c_strp, _c_strp, _c_strp]
_lib.emu_trace_get.restype = None

_lib.emu_a2a_us.argtypes = [_c_int, _c_dblp, _c_dbl, _c_dbl, _c_dbl, _c_dbl, _c_dbl, _c_dbl, _c_dblp]
_lib.emu_a2a_us.restype = None
_lib.emu_set_static_curve.argtypes = [_c_dblp, _c_dblp, _c_int, _c_dbl]
_lib.emu_set_static_curve.restype = None


def set_static_curve(xs, ys, streamk_short_ratio=0.0):
    """static (cuBLAS GEMM) slowdown under a collective vs kernel time alone; same rule as emu.set_static_curve"""
    x = (_c_dbl * len(xs))(*map(float, xs)); y = (_c_dbl * len(ys))(*map(float, ys))
    _lib.emu_set_static_curve(x, y, len(xs), float(streamk_short_ratio))
_lib.emu_a2a_xnode_us.argtypes = [_c_int, _c_int, _c_dblp, _c_dbl, _c_dbl, _c_dbl, _c_dbl, _c_dbl, _c_dbl, _c_dbl, _c_int, _c_dblp]
_lib.emu_a2a_xnode_us.restype = None

_tls = threading.local()

SMS = 132
LATE = 0.5
RACE = {"static": 1.7, "dynamic": 1.1, "fine": 2.9}
_GRID_MAP = {"dynamic": 0, "static": 1, "fine": 2}
_CAT_NAMES = ("kernel", "comm", "io", "cpu")


class OutOfMemoryError(RuntimeError):
    pass


class DeadlockError(RuntimeError):
    pass


class BufferHazardError(RuntimeError):
    pass


class BufferHandle(list):
    def __init__(self, nbytes, buf_id, rank, what="tensor", blk_id=0):
        super().__init__([nbytes])
        self.nbytes = nbytes
        self.buf_id = buf_id
        self.rank = rank
        self.what = what
        self.blk_id = blk_id
        self.freed = False


class _Abort(BaseException):
    pass


class _RankTraceProxy:
    def __init__(self, world, r):
        self._w = world
        self._r = r

    def _get_one(self, idx):
        name_p = _c_str()
        cat_c = _c_int()
        ts_c = _c_dbl()
        dur_c = _c_dbl()
        wait_c = _c_dbl()
        stream_p = _c_str()
        scope_p = _c_str()
        args_p = _c_str()
        _lib.emu_trace_get(
            self._w._ptr, self._r, idx,
            ctypes.byref(name_p), ctypes.byref(cat_c),
            ctypes.byref(ts_c), ctypes.byref(dur_c), ctypes.byref(wait_c),
            ctypes.byref(stream_p), ctypes.byref(scope_p), ctypes.byref(args_p),
        )
        cat_str = _CAT_NAMES[cat_c.value]
        args_raw = args_p.value.decode() if args_p.value else "{}"
        ev = {
            "name": name_p.value.decode() if name_p.value else "",
            "cat": cat_str,
            "ts": ts_c.value,
            "dur": dur_c.value,
            "stream": stream_p.value.decode() if stream_p.value else "compute",
            "scope": scope_p.value.decode() if scope_p.value else "",
            "args": json.loads(args_raw) if args_raw and args_raw != "{}" else {},
        }
        if cat_str in ("comm", "io"):
            ev["wait"] = wait_c.value
        return ev

    def __len__(self):
        return int(_lib.emu_trace_count(self._w._ptr, self._r))

    def __getitem__(self, item):
        n = len(self)
        if isinstance(item, slice):
            return [self._get_one(i) for i in range(*item.indices(n))]
        if item < 0:
            item += n
        if item < 0 or item >= n:
            raise IndexError(item)
        return self._get_one(item)

    def __iter__(self):
        for i in range(len(self)):
            yield self._get_one(i)


class _WorldTraceProxy:
    def __init__(self, world):
        self._ranks = [_RankTraceProxy(world, r) for r in range(world.size)]

    def __len__(self):
        return len(self._ranks)

    def __getitem__(self, r):
        return self._ranks[r]

    def __iter__(self):
        return iter(self._ranks)


class _StreamsProxy:
    def __init__(self, rk):
        self._rk = rk

    def __getitem__(self, name):
        sid = self._rk._stream_id(name)
        return _lib.emu_rank_get_stream_t(self._rk._ptr, self._rk.rank, sid)

    def __setitem__(self, name, val):
        sid = self._rk._stream_id(name)
        _lib.emu_rank_set_stream_t(self._rk._ptr, self._rk.rank, sid, float(val))

    def get(self, name, default=0.0):
        sid = self._rk._stream_ids.get(name)
        if sid is None:
            return default
        return _lib.emu_rank_get_stream_t(self._rk._ptr, self._rk.rank, sid)

    def keys(self):
        return self._rk._stream_ids.keys()

    def __contains__(self, name):
        return name in self._rk._stream_ids

    def __iter__(self):
        return iter(self._rk._stream_ids)

    def __len__(self):
        return len(self._rk._stream_ids)

    def items(self):
        return [(nm, _lib.emu_rank_get_stream_t(self._rk._ptr, self._rk.rank, sid))
                for nm, sid in self._rk._stream_ids.items()]

    def values(self):
        return [_lib.emu_rank_get_stream_t(self._rk._ptr, self._rk.rank, sid)
                for sid in self._rk._stream_ids.values()]


class Rank:
    def __init__(self, world, r):
        self.world = world
        self._ptr = world._ptr
        self.rank = r
        self._stream_ids = {"compute": 0}
        self._cur_name = "compute"
        self.streams = _StreamsProxy(self)
        self.lane = {}
        self.gseq = {}
        self.nsend = {}
        self.nrecv = {}
        self.busy_hook = None
        self.rng = np.random.default_rng([world.seed, r])

    def _stream_id(self, name, init_t=None, is_worker=False):
        sid = self._stream_ids.get(name)
        if sid is None:
            t = self.host if init_t is None else init_t
            sid = _lib.emu_rank_get_stream(self._ptr, self.rank, name.encode(), float(t), int(is_worker))
            self._stream_ids[name] = sid
        return sid

    @property
    def cur(self):
        return self._cur_name

    @cur.setter
    def cur(self, name):
        self._cur_name = name
        sid = self._stream_id(name)
        _lib.emu_rank_set_cur_stream(self._ptr, self.rank, sid)

    @property
    def host(self):
        return _lib.emu_rank_get_host(self._ptr, self.rank)

    @host.setter
    def host(self, v):
        _lib.emu_rank_set_host(self._ptr, self.rank, float(v))

    @property
    def mem(self):
        return _lib.emu_mem_allocated(self._ptr, self.rank)

    @property
    def peak(self):
        return _lib.emu_max_mem_allocated(self._ptr, self.rank)


class World:
    def __init__(self, size, comm_us, capacity=None, seed=0, net_cost=None):
        self.size = size
        self.comm_us = comm_us
        self.capacity = capacity
        self.seed = seed
        self.a2a_us = None
        self.logical_bytes = None
        self.net_us = None
        self.io = {}
        self.net_cost = net_cost
        self._ptr = _lib.emu_world_create(
            size,
            float(capacity) if capacity is not None else -1.0,
            int(seed),
            1 if net_cost is not None else 0,
        )
        self.cv = threading.Condition()
        self.coll = {}
        self.p2p = {}
        self.waiting = {}
        self.live = size
        self.error = None
        self.ranks = [Rank(self, r) for r in range(size)]
        self.trace = _WorldTraceProxy(self)

    def __del__(self):
        ptr = getattr(self, "_ptr", None)
        if ptr:
            _lib.emu_world_destroy(ptr)
            self._ptr = None

    def block(self, rank, ready, what):
        while not ready():
            if self.error:
                raise _Abort()
            self.waiting[rank] = (what, ready)
            if len(self.waiting) >= self.live and not any(f() for _, f in self.waiting.values()):
                self.error = DeadlockError(
                    "deadlock: " + "; ".join(f"rank {r} waits for {w}" for r, (w, _) in sorted(self.waiting.items()))
                )
                self.cv.notify_all()
                raise self.error
            self.cv.wait(0.5)
            self.waiting.pop(rank, None)


def _me():
    return _tls.rank


def rank():
    return _me().rank


def world_size():
    return _me().world.size


def kernel(name, us, args=None, fn=None, host_us=0.0, jitter_us=0.0, parts=1, grid="dynamic", ctas=0):
    me = _me()
    if jitter_us:
        us = max(0.0, us + jitter_us * me.rng.standard_normal())
    if me.busy_hook:
        cur_t = _lib.emu_rank_get_stream_t(me._ptr, me.rank, me._stream_id(me._cur_name))
        st = max(cur_t, me.host)
        us = me.busy_hook(st, max(0.0, st - cur_t), us)
    args_b = json.dumps(args).encode() if args else b"{}"
    _lib.emu_kernel(
        me._ptr,
        me.rank,
        name.encode(),
        float(us),
        float(host_us),
        0.0,  # jitter already applied with numpy rng for exact seed parity
        int(parts),
        _GRID_MAP.get(grid, 0),
        args_b,
        int(ctas),
    )
    return fn() if fn else None


class Work:
    def __init__(self, key, kind, peer, buf):
        self.key, self.kind, self.peer, self.buf = key, kind, peer, buf

    def wait(self):
        me, w = _me(), _me().world
        with w.cv:
            w.block(
                me.rank,
                lambda: w.p2p.get(self.key, {}).get("end") is not None,
                f"{self.kind} {'to' if self.kind == 'isend' else 'from'} rank {self.peer}",
            )
            m = w.p2p[self.key]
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
        late_host = w.net_cost("p2p_late", m["bytes"], (me.rank, self.peer))[0] if w.net_cost else 0.0
        _lib.emu_p2p_finish_wait(
            me._ptr,
            me.rank,
            self.kind.encode(),
            int(self.peer),
            float(m["start"]),
            float(m["end"]),
            float(m["bytes"]),
            1 if w.net_cost else 0,
            float(late_host),
        )
        if w.net_cost:
            me.lane[self.kind] = max(me.lane.get(self.kind, 0.0), float(m["end"]))


class AsyncWork:
    def __init__(self, x, y, end):
        self.x, self.y, self.end = x, y, end

    def _copy_result(self):
        if self.x is not None:
            self.x[...] = self.y

    def wait(self):
        me = _me()
        self._copy_result()
        sid = me._stream_id(me._cur_name)
        cur_t = _lib.emu_rank_get_stream_t(me._ptr, me.rank, sid)
        if self.end > cur_t:
            _lib.emu_rank_set_stream_t(me._ptr, me.rank, sid, float(self.end))


class Worker:
    def __init__(self):
        me = _me()
        self.name = f"worker{len(me._stream_ids)}"
        me._stream_id(self.name, init_t=me.host, is_worker=True)

    def __enter__(self):
        me = _me()
        self.old = me.cur
        me.cur = self.name
        sid = me._stream_id(self.name)
        cur_t = _lib.emu_rank_get_stream_t(me._ptr, me.rank, sid)
        h = me.host
        if h > cur_t:
            _lib.emu_rank_set_stream_t(me._ptr, me.rank, sid, h)

    def __exit__(self, *a):
        _me().cur = self.old

    def join(self):
        me = _me()
        sid = me._stream_id(self.name)
        wt = _lib.emu_rank_get_stream_t(me._ptr, me.rank, sid)
        if wt > me.host:
            me.host = wt


class dist:
    @staticmethod
    def _coll(name, x, nbytes, combine, us=None, host_us=0.0, group=None, async_op=False):
        me, w = _me(), _me().world
        g = tuple(range(w.size)) if group is None else tuple(sorted(group))
        if me.rank not in g:
            raise ValueError(f"rank {me.rank} is not in group {g}")
        seq = me.gseq.get(g, 0)
        key = (g, seq)
        me.gseq[g] = seq + 1
        lane_key = ",".join(map(str, g)).encode()
        extra = w.net_cost(name, nbytes, g) if w.net_cost and us is None else (0.0, 0.0)
        stream = "nccl" if async_op else me.cur
        sid = me._stream_id(stream, init_t=0.0, is_worker=False)
        hold_c = _c_dbl(-1.0)
        t = _lib.emu_coll_prepare_rank(
            me._ptr, me.rank, lane_key, sid, float(extra[0]), float(extra[1]), ctypes.byref(hold_c)
        )
        hold = hold_c.value

        with w.cv:
            c = w.coll.setdefault(key, {"name": name, "t": {}, "x": {}})
            if c["name"] != name:
                w.error = RuntimeError(f"collective #{key[1]}: rank {me.rank} calls {name}, another rank calls {c['name']}")
                w.cv.notify_all()
                raise w.error
            c["t"][me.rank] = t
            c["x"][me.rank] = x.copy() if isinstance(x, np.ndarray) else x
            if len(c["t"]) == len(g):
                xs = [c["x"][r] for r in g]
                c["out"] = combine(xs)
                d = us(xs) if us else (w.net_us(name, nbytes, g) if w.net_us else w.comm_us(name, nbytes))
                c["start"] = max(c["t"].values())
                c["end"] = [c["start"] + v for v in (d if isinstance(d, (list, tuple)) else [d] * len(g))]
                w.cv.notify_all()
            w.block(me.rank, lambda: "end" in c, f"{name} #{key[1]} (arrived: {sorted(c['t'])})")

        end = c["end"][g.index(me.rank)]
        _lib.emu_coll_finish_rank(
            me._ptr,
            me.rank,
            name.encode(),
            lane_key,
            sid,
            1 if async_op else 0,
            1 if (w.net_cost or async_op) else 0,
            float(t),
            float(c["start"]),
            float(end),
            float(host_us),
            float(extra[1]),
            float(hold),
            float(nbytes),
        )
        if w.net_cost or async_op:
            me.lane[g] = float(end)
        me.coll_end = end
        return c["out"]

    @staticmethod
    def all_reduce(x, nbytes=None, group=None, async_op=False):
        y = dist._coll("all_reduce", x, nbytes or x.nbytes, lambda a: sum(a[1:], a[0].copy()), group=group, async_op=async_op)
        if async_op:
            return AsyncWork(x, y, _me().coll_end)
        x[...] = y

    @staticmethod
    def reduce_scatter(x, nbytes=None, group=None, async_op=False, out=None):
        g = sorted(group if group is not None else range(_me().world.size))
        y = dist._coll("reduce_scatter", x, nbytes or x.nbytes, lambda a: sum(a[1:], a[0].copy()), group=g, async_op=async_op)
        part = np.array_split(y, len(g))[g.index(_me().rank)].copy()
        if async_op:
            return AsyncWork(out, part, _me().coll_end)
        if out is not None:
            out[...] = part
        return part

    @staticmethod
    def all_gather(x, nbytes=None, group=None, async_op=False, out=None):
        g = sorted(group if group is not None else range(_me().world.size))
        y = dist._coll("all_gather", x, nbytes or x.nbytes * len(g), np.concatenate, group=g, async_op=async_op).copy()
        if async_op:
            return AsyncWork(out, y, _me().coll_end)
        if out is not None:
            out[...] = y
        return y

    @staticmethod
    def all_gather_object(obj):
        o = dist._coll("all_gather_object", obj, 4096, list, us=lambda a: _me().world.comm_us("all_reduce", 4096))
        cuda.synchronize()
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
        k = (a, b, cnt.get(peer, 0))
        cnt[peer] = k[2] + 1
        if w.net_cost:
            me.host += w.net_cost("p2p", nbytes or 0, (a, b))[0]
        lane_t = _lib.emu_p2p_get_lane(me._ptr, me.rank, kind.encode())
        cur_t = _lib.emu_rank_get_stream_t(me._ptr, me.rank, me._stream_id(me.cur))
        t = max(cur_t, me.host, lane_t)
        with w.cv:
            m = w.p2p.setdefault(k, {"end": None})
            m[kind] = t
            if kind == "isend":
                m["data"] = np.array(buf)
                m["bytes"] = nbytes or w.logical_bytes or np.asarray(buf).nbytes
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
    OutOfMemoryError = OutOfMemoryError

    class Stream:
        def __init__(self):
            me = _me()
            self.name = f"stream{len(me._stream_ids)}"
            me._stream_id(self.name, init_t=me.host, is_worker=False)

        def wait_stream(self, other):
            me = _me()
            o = other if isinstance(other, str) else other.name
            s_self = me._stream_id(self.name)
            s_oth = me._stream_id(o)
            t_self = _lib.emu_rank_get_stream_t(me._ptr, me.rank, s_self)
            t_oth = _lib.emu_rank_get_stream_t(me._ptr, me.rank, s_oth)
            if t_oth > t_self:
                _lib.emu_rank_set_stream_t(me._ptr, me.rank, s_self, t_oth)

    @staticmethod
    @contextlib.contextmanager
    def stream(s):
        me = _me()
        old = me.cur
        me.cur = s if isinstance(s, str) else s.name
        try:
            yield
        finally:
            me.cur = old

    class Event:
        def record(self):
            me = _me()
            cur_t = _lib.emu_rank_get_stream_t(me._ptr, me.rank, me._stream_id(me.cur))
            self.t = max(cur_t, me.host)

        def wait(self):
            me = _me()
            sid = me._stream_id(me.cur)
            cur_t = _lib.emu_rank_get_stream_t(me._ptr, me.rank, sid)
            if self.t > cur_t:
                _lib.emu_rank_set_stream_t(me._ptr, me.rank, sid, float(self.t))

        def synchronize(self):
            me = _me()
            if self.t > me.host:
                me.host = self.t

        def elapsed_time(self, other):
            return (other.t - self.t) / 1e3

    @staticmethod
    def synchronize():
        me = _me()
        _lib.emu_cuda_synchronize(me._ptr, me.rank)

    @staticmethod
    def memory_allocated():
        me = _me()
        return int(_lib.emu_mem_allocated(me._ptr, me.rank))

    @staticmethod
    def max_memory_allocated():
        me = _me()
        return int(_lib.emu_max_mem_allocated(me._ptr, me.rank))

    @staticmethod
    def memory_reserved():
        me = _me()
        return int(_lib.emu_mem_reserved(me._ptr, me.rank))

    @staticmethod
    def max_memory_reserved():
        me = _me()
        return int(_lib.emu_max_mem_reserved(me._ptr, me.rank))

    @staticmethod
    def empty_cache():
        me = _me()
        _lib.emu_empty_cache(me._ptr, me.rank)

    @staticmethod
    def reset_peak_memory_stats():
        me = _me()
        _lib.emu_reset_peak_mem(me._ptr, me.rank)


def alloc(nbytes, what="tensor"):
    me = _me()
    cap = me.world.capacity
    ab_c = _c_dbl(0.0)
    blk_id = _lib.emu_alloc_block(me._ptr, me.rank, float(nbytes), ctypes.byref(ab_c))
    ab = ab_c.value
    if blk_id < 0:
        mem = _lib.emu_mem_allocated(me._ptr, me.rank)
        res = _lib.emu_mem_reserved(me._ptr, me.rank)
        raise OutOfMemoryError(
            f"CUDA out of memory. Rank {me.rank} tried to allocate {ab / 2**30:.2f} GiB for {what}; "
            f"{mem / 2**30:.2f} GiB allocated, {res / 2**30:.2f} of {cap / 2**30:.2f} GiB reserved"
        )
    with me.world.cv:
        bid = _lib.emu_buf_create(me._ptr, me.rank, float(ab), what.encode())
    return BufferHandle(ab, bid, me.rank, what, blk_id=blk_id)


def transient(nbytes, what="kernel workspace"):
    h = alloc(nbytes, what)
    free(h)


def free(h):
    me = _me()
    if isinstance(h, BufferHandle):
        with me.world.cv:
            rc = _lib.emu_buf_free(me._ptr, me.rank, int(h.buf_id))
            if rc != 0:
                msg = _lib.emu_last_hazard_msg(me._ptr).decode()
                raise BufferHazardError(msg)
            h.freed = True
        nb = float(h.pop())
        _lib.emu_free_block(me._ptr, me.rank, int(h.blk_id), nb)
        return
    _lib.emu_free(me._ptr, me.rank, float(h.pop()))


def buf_use(h, mode="read", start_t=None, end_t=None):
    if not isinstance(h, BufferHandle):
        return
    me = _me()
    is_w = 1 if mode == "write" else 0
    st = -1.0 if start_t is None else float(start_t)
    et = -1.0 if end_t is None else float(end_t)
    with me.world.cv:
        rc = _lib.emu_buf_access(me._ptr, me.rank, int(h.buf_id), is_w, st, et)
        if rc != 0:
            msg = _lib.emu_last_hazard_msg(me._ptr).decode()
            raise BufferHazardError(msg)


def shared_transfer(name, nbytes, lat, bw, chans_caps, start_t=None, args=None):
    me = _me()
    n = len(chans_caps)
    names = (_c_str * n)(*[c.encode() for c, _ in chans_caps])
    caps = (_c_dbl * n)(*[float(v) for _, v in chans_caps])
    args_b = json.dumps({"bytes": nbytes, **(args or {})}).encode()
    st = -1.0 if start_t is None else float(start_t)
    first = _c_dbl(0.0)
    with me.world.cv:
        end_t = _lib.emu_shared_transfer(
            me._ptr, me.rank, name.encode(), float(nbytes), float(lat), float(bw),
            n, names, caps, st, args_b, ctypes.byref(first),
        )
    return float(first.value), float(end_t)


class AsyncCluster:
    """Native single-threaded asynchronous multi-GPU cluster backed by C++ WorldState."""

    def __init__(self, world_size, comm_us=None, capacity=None, seed=0, io=None, net_us=None, net_cost=None):
        self.world = World(world_size, comm_us, capacity=capacity, seed=seed, net_cost=net_cost)
        self.world.io = io or {}
        self.world.net_us = net_us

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
                rk._stream_id(stream, init_t=rk.host, is_worker=False)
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
        sid = rk._stream_ids.get(stream)
        if sid is None:
            return 0.0
        return float(_lib.emu_rank_get_stream_t(rk._ptr, rk.rank, sid))

    def set_rank_stream_t(self, r, t, stream="compute"):
        rk = self.world.ranks[r]
        sid = rk._stream_id(stream, init_t=0.0, is_worker=False)
        cur = float(_lib.emu_rank_get_stream_t(rk._ptr, rk.rank, sid))
        nv = max(cur, float(t))
        _lib.emu_rank_set_stream_t(rk._ptr, rk.rank, sid, nv)
        return nv

    def set_rank_host(self, r, t):
        self.world.ranks[r].host = float(t)

    def shared_transfer(self, r, stream, name, nbytes, lat, bw, chans_caps, start_t=None, args=None):
        with self.on_rank(r, stream=stream, host_t=start_t):
            return shared_transfer(name, nbytes, lat, bw, chans_caps, start_t=start_t, args=args)

    def profile(self):
        return Profile(self.world)


def _transfer(name, nbytes, kind, args=None):
    me = _me()
    spec = me.world.io[kind]
    args_b = json.dumps({"bytes": nbytes, **(args or {})}).encode()
    if len(spec) == 4:   # fluid channels, same weighted max-min fair rule as emu._transfer_flow
        lat, bw, _, caps = spec; n = len(caps)
        names = (_c_str * n)(*[c[0].encode() for c in caps])
        cv = (_c_dbl * n)(*[float(c[1]) for c in caps])
        wv = (_c_dbl * n)(*[float(c[2]) if len(c) >= 3 else 1.0 for c in caps])
        _lib.emu_transfer_flow(me._ptr, me.rank, name.encode(), float(nbytes), float(lat), float(bw), n, names, cv, wv, args_b)
        return
    lat, bw, chan = spec
    _lib.emu_transfer(
        me._ptr, me.rank, name.encode(), float(nbytes), float(lat), float(bw), chan.encode(), args_b
    )


def h2d(nbytes):
    _transfer("h2d", nbytes, "h2d")


def d2h(nbytes):
    _transfer("d2h", nbytes, "d2h")


def disk_write(nbytes):
    _transfer("disk_write", nbytes, "disk_write")


def disk_read(nbytes):
    _transfer("disk_read", nbytes, "disk_read")


def cpu_task(name, us):
    me = _me()
    _lib.emu_cpu_task(me._ptr, me.rank, name.encode(), float(us))


def host_work(us):
    me = _me()
    me.host = me.host + float(us)


@contextlib.contextmanager
def record_function(name):
    me = _me()
    _lib.emu_rank_scope_push(me._ptr, me.rank, name.encode())
    try:
        yield
    finally:
        _lib.emu_rank_scope_pop(me._ptr, me.rank)


class Profile:
    def __init__(self, world):
        self._world = world  # keep C++ WorldState alive
        self.size = world.size
        self.total = _lib.emu_world_total_us(world._ptr)
        self.step_us = self.total
        self.peak_bytes = [int(_lib.emu_max_mem_allocated(world._ptr, r)) for r in range(world.size)]
        self._kovl = None
        self._trace = None

    @property
    def trace(self):
        if self._trace is None:
            ptr = self._world._ptr
            nm, st, sc, ar = _c_str(), _c_str(), _c_str(), _c_str()
            cat = _c_int()
            ts, dur, wait = _c_dbl(), _c_dbl(), _c_dbl()
            out = []
            for r in range(self.size):
                n = _lib.emu_trace_count(ptr, r)
                tr = []
                for i in range(n):
                    _lib.emu_trace_get(
                        ptr, r, i,
                        ctypes.byref(nm), ctypes.byref(cat),
                        ctypes.byref(ts), ctypes.byref(dur), ctypes.byref(wait),
                        ctypes.byref(st), ctypes.byref(sc), ctypes.byref(ar),
                    )
                    ev = {
                        "name": nm.value.decode(),
                        "cat": _CAT_NAMES[cat.value],
                        "ts": ts.value,
                        "dur": dur.value,
                        "stream": st.value.decode(),
                        "scope": sc.value.decode(),
                        "args": json.loads(ar.value.decode()) if ar.value and ar.value != b"{}" else {},
                    }
                    if cat.value in (1, 2):  # comm, io
                        ev["wait"] = wait.value
                    tr.append(ev)
                out.append(tr)
            self._trace = out
        return self._trace

    @trace.setter
    def trace(self, val):
        self._trace = val

    def kernel_overlap_us(self):
        if self._kovl is None:
            self._kovl = _lib.emu_world_kernel_overlap_us(self._world._ptr)
        return self._kovl

    def key_averages(self):
        d = {}
        for tr in self.trace:
            for e in tr:
                a = d.setdefault(e["name"], {"calls": 0, "total_us": 0.0, "wait_us": 0.0})
                a["calls"] += 1
                a["total_us"] += e["dur"]
                a["wait_us"] += e.get("wait", 0.0)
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
        ev = [
            {
                "ph": "X",
                "name": e["name"],
                "cat": e["cat"],
                "pid": r,
                "tid": e["stream"],
                "ts": e["ts"],
                "dur": e["dur"],
                "args": {**e["args"], "scope": e["scope"], "wait_us": e.get("wait", 0.0)},
            }
            for r, tr in enumerate(self.trace)
            for e in tr
        ]
        with open(path, "w") as f:
            json.dump({"traceEvents": ev}, f)


def run_steady(fn, world_size, comm_us, curve, passes=4, **kw):
    ratio = [1.0] * world_size
    for _ in range(passes):
        def setup(r, q=tuple(ratio)):
            r.busy_hook = lambda st, idle, us: us * q[r.rank]
        out, prof = run(fn, world_size, comm_us, setup=setup, **kw)
        ratio = [float(np.interp(sum(e["dur"] for e in tr if e["cat"] == "kernel") / prof.total, *curve)) for tr in prof.trace]
    return out, prof


def run(fn, world_size, comm_us, capacity=None, seed=0, setup=None, a2a_us=None, logical_bytes=None, net_us=None, io=None, net_cost=None):
    w = World(world_size, comm_us, capacity, seed, net_cost=net_cost)
    w.a2a_us, w.logical_bytes, w.net_us, w.io = a2a_us, logical_bytes, net_us, io or {}
    out, errs = [None] * world_size, []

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
                w.live -= 1
                w.waiting.pop(r, None)
                w.cv.notify_all()

    th = [threading.Thread(target=target, args=(r,), daemon=True) for r in range(world_size)]
    [t.start() for t in th]
    [t.join() for t in th]
    if errs:
        raise errs[0][1]
    if w.error:
        raise w.error
    return out, Profile(w)


def a2a_us_cpp(S, p, lat_us=None):
    S_arr = np.ascontiguousarray(S, dtype=np.float64)
    R = S_arr.shape[0]
    out = np.empty(R, dtype=np.float64)
    _lib.emu_a2a_us(
        R,
        S_arr.ctypes.data_as(_c_dblp),
        float(p["B_out"]),
        float(p["B_in"]),
        float(p["B_flow"]),
        float(p["B_self"]),
        float(p["mix_k"]),
        60.0 if lat_us is None else float(lat_us),
        out.ctypes.data_as(_c_dblp),
    )
    return out.tolist()


def a2a_xnode_us_cpp(S, p, node_size=4, lat_us=None, b_nic=25000.0):
    S_arr = np.ascontiguousarray(S, dtype=np.float64)
    R = S_arr.shape[0]
    out = np.empty(R, dtype=np.float64)
    has_lat = 0 if lat_us is None else 1
    _lib.emu_a2a_xnode_us(
        R,
        int(node_size),
        S_arr.ctypes.data_as(_c_dblp),
        float(p["B_out"]),
        float(p["B_in"]),
        float(p["B_flow"]),
        float(p["B_self"]),
        float(b_nic),
        float(p["mix_k"]),
        0.0 if lat_us is None else float(lat_us),
        has_lat,
        out.ctypes.data_as(_c_dblp),
    )
    return out.tolist()
