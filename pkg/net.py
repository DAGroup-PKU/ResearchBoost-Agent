"""Two-node network costs measured with NCCL (io.json). A call costs host time to launch, then GPU/network time. A collective's own kernel holds some
of the GPU's 132 SMs while it runs (24 inside a node, 8 across nodes), which slows compute kernels on other streams; a cross-node send/receive holds 2."""
import math
import numpy as np
from hw_profile import IO
T = IO["net"]


def make(node_size, calib_node=None, graph=False, T=None):
    if T is None:
        T = IO["net8"] if node_size == 8 and "net8" in IO else IO["net"]
    if calib_node is None:
        calib_node = 8 if T is IO.get("net8") else 4
    """-> (net_us, net_cost) for emu.run; ranks r and s are on one node if r // node_size == s // node_size. graph: replayed from a CUDA graph, no launch cost"""
    def entry(op, ranks):
        cross = len({r // node_size for r in ranks}) > 1
        if op in ("p2p", "p2p_one_way"):
            return T["swap"] if cross else None
        return T.get("flat_" + op, T["flat_all_reduce"]) if cross else T["node_" + op]

    def interp(tab, n):
        x, y = zip(*tab); return math.exp(np.interp(math.log(max(n, 1)), np.log(x), np.log(np.maximum(y, .01)))) if n <= x[-1] else y[-1] + (n - x[-1]) * (y[-1] - y[-2]) / (x[-1] - x[-2])

    def net_us(op, nbytes, ranks):
        e = entry(op, ranks)
        if e is None:
            if op == "p2p_one_way" and "node_p2p_one_way" in T:
                return interp(T["node_p2p_one_way"]["gpu_us"], nbytes)
            if "node_p2p" in T: return interp(T["node_p2p"]["gpu_us"], nbytes)   # measured send/recv inside the node (both directions at once)
            return 12.0 + nbytes / 143e3
        return interp(e["gpu_us"], nbytes * calib_node if op in ("p2p", "p2p_one_way") else nbytes)   # the swap table is indexed by the whole vector, 1/node of it crosses

    def net_cost(op, nbytes, ranks):
        if op == "p2p_late": return (entry("p2p", ranks) or {}).get("late_host_us", 0.0) / 2, 0
        e = entry(op, ranks)
        if e is None:
            if op == "p2p_one_way" and "node_p2p_one_way" in T:
                return (T["node_p2p_one_way"]["host_us"], 0)
            return (T["node_p2p"]["host_us"], 0) if "node_p2p" in T else (12.0, 0)
        return (e["host_us"] / 2, 0) if op in ("p2p", "p2p_one_way") else (e["host_us"], e["sms"])
    net_us.supports_p2p_one_way = True
    return net_us, ((lambda *a: (0.0, net_cost(*a)[1])) if graph else net_cost)
