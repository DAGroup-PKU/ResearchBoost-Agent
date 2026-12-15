"""Replace GPU payloads in the archived GDN peer exchanges with geometry messages on Gloo."""
from contextlib import contextmanager
from unittest.mock import patch

import torch
import torch.distributed as dist


@contextmanager
def trace_cp_transfers(archive, calls):
    """Run ordinary CPU transfers numerically and validate peer geometry on meta transfers."""
    native = dist.batch_isend_irecv
    def exchange(ops):
        if not ops:
            return []
        virtual = ops[0].tensor.device.type == "meta"
        headers = []
        for op in ops:
            if (op.tensor.device.type == "meta") != virtual:
                raise ValueError("Mixed virtual and numerical transfers")
            if op.op is dist.isend:
                calls.append((dist.get_rank(), op.peer, op.tensor.nbytes))
            if virtual:
                dtype_name = str(op.tensor.dtype).encode("ascii").ljust(32)
                shape = torch.tensor([*op.tensor.shape, *dtype_name], dtype=torch.int64, device="cpu")
                wire = shape if op.op is dist.isend else torch.empty_like(shape)
                headers.append((dist.P2POp(op.op, wire, op.peer, group=op.group, tag=op.tag), shape))
        if not virtual:
            return native(ops)
        requests = native([op for op, shape in headers])
        for req in requests:
            req.wait()
        for op, expected in headers:
            if op.op is dist.irecv and not torch.equal(op.tensor, expected):
                raise ValueError("CP peers disagreed on tensor geometry")
        return []

    class Distributed:
        batch_isend_irecv = staticmethod(exchange)

        def __getattr__(self, name):
            return getattr(dist, name)
    with patch.object(archive, "dist", Distributed()):
        yield
