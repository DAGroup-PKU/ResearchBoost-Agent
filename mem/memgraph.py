"""GPU memory of real PyTorch code, on a CPU. The code runs under FakeTensorMode (shapes only, no data), so the real autograd engine
builds the graph, saves tensors, runs backward and drops references. Every storage's birth and death goes to a model of
PyTorch's CUDA caching allocator. No measured memory number is used anywhere."""
import bisect
import weakref

import torch
from torch._subclasses.fake_tensor import FakeTensorMode
from torch.utils._python_dispatch import TorchDispatchMode
from torch.utils._pytree import tree_leaves

MB = 2**20
# temporaries that CUDA kernels allocate inside one op (invisible to the dispatcher), from the PyTorch source
CUDA_TEMP = {"aten._softmax_backward_data.default": lambda grad, output, *a: output.numel() * output.element_size()}   # SoftMax.cu: tmp = grad * output


class CachingAllocator:
    """PyTorch's rules: sizes round up to 512 B; <= 1 MB come from 2 MB segments; larger ones from 20 MB segments (<= 10 MB) or from
    segments rounded to 2 MB; best fit; split when the rest is usable; free neighbours merge; segments stay reserved."""

    def __init__(self, capacity=None, overhead=0):
        self.capacity, self.overhead = capacity, overhead
        self.allocated = self.reserved = self.peak_allocated = self.peak_reserved = 0
        self.free = {True: [], False: []}    # pool (small?) -> sorted [(size, id)]
        self.blk, self.n = {}, 0             # id -> [size, small, prev, next, is_free, segment]
        self.seg = {}                        # segment -> size

    def _new(self, size, small, prev, nxt, seg):
        self.n += 1; self.blk[self.n] = [size, small, prev, nxt, False, seg]; return self.n

    def _release_cached(self):
        for small in (True, False):
            for s, i in list(self.free[small]):
                if self.seg[self.blk[i][5]] == s:
                    self.free[small].remove((s, i)); self.reserved -= s; del self.seg[self.blk[i][5]], self.blk[i]

    def empty_cache(self):
        self._release_cached()

    def malloc(self, nbytes):
        size = max(512, (nbytes + 511) // 512 * 512); small = size <= MB; fl = self.free[small]; k = bisect.bisect_left(fl, (size, 0))
        if k < len(fl):
            i = fl.pop(k)[1]
        else:
            seg = 2 * MB if small else 20 * MB if size <= 10 * MB else (size + 2 * MB - 1) // (2 * MB) * (2 * MB)
            if self.capacity and self.reserved + seg + self.overhead > self.capacity:
                self._release_cached()
                if self.reserved + seg + self.overhead > self.capacity:
                    raise MemoryError(f"CUDA out of memory: tried to allocate {seg / MB:.0f} MiB; {self.allocated / 2**30:.2f} GiB allocated, {(self.reserved - self.allocated) / 2**30:.2f} GiB reserved but unallocated")
            i = self._new(seg, small, None, None, self.n + 1); self.seg[i] = seg; self.reserved += seg; self.peak_reserved = max(self.peak_reserved, self.reserved)
        b = self.blk[i]; rest = b[0] - size
        if rest >= 512 if small else rest > MB:
            j = self._new(rest, small, i, b[3], b[5])
            if b[3]: self.blk[b[3]][2] = j
            b[0], b[3] = size, j; self.blk[j][4] = True; bisect.insort(fl, (rest, j))
        b[4] = False; self.allocated += b[0]; self.peak_allocated = max(self.peak_allocated, self.allocated); return i

    def release(self, i):
        b = self.blk[i]; self.allocated -= b[0]; fl = self.free[b[1]]
        for side in (2, 3):
            j = b[side]
            if j and self.blk[j][4]:
                c = self.blk.pop(j); fl.remove((c[0], j)); b[0] += c[0]; b[side] = c[side]
                if c[side]: self.blk[c[side]][5 - side] = i
        b[4] = True; bisect.insort(fl, (b[0], i))

    def reset_peak(self):
        self.peak_allocated, self.peak_reserved = self.allocated, self.reserved


class MemSim(TorchDispatchMode):
    """with MemSim() as m: ...run any PyTorch training code...; m.a.peak_allocated"""

    def __init__(self, capacity=None, overhead=0):
        super().__init__(); self.a = CachingAllocator(capacity, overhead); self.live = {}; self.fake = FakeTensorMode(allow_non_fake_inputs=True); self.op = "init"; self.peak_owners = []; self._pk = 0

    def __enter__(self):
        self.fake.__enter__(); return super().__enter__()

    def __exit__(self, *e):
        super().__exit__(*e); return self.fake.__exit__(*e)

    def track(self, t):
        st = t.untyped_storage(); k = id(st)
        if k in self.live or st.nbytes() == 0:
            return
        blk = self.a.malloc(st.nbytes())

        def dead(_, k=k, blk=blk):
            self.live.pop(k, None); self.a.release(blk)
        self.live[k] = (weakref.ref(st, dead), st.nbytes(), self.op)
        if self.a.allocated > self._pk:
            self._pk = self.a.allocated; self._dirty = True

    def owners(self):
        """what is in memory right now, by the op that created it"""
        d = {}
        for _, n, op in self.live.values(): d[op] = d.get(op, 0) + n
        return sorted(d.items(), key=lambda x: -x[1])

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        out = func(*args, **(kwargs or {})); self.op = str(func); tmp = CUDA_TEMP.get(self.op)
        for t in tree_leaves(out):
            if isinstance(t, torch.Tensor): self.track(t)
        if tmp: self.a.release(self.a.malloc(tmp(*args)))
        return out
