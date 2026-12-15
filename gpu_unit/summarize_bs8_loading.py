"""Account for BS8 startup memory using aligned rank-local observations in bytes."""
import argparse
import json
from pathlib import Path


def components(snapshot):
    total, free, allocated, active, reserved = (snapshot[k] for k in ("total","free","allocated","active","reserved"))
    if not (0 <= allocated <= active <= reserved <= total and 0 <= free <= total):
        raise ValueError("Inconsistent CUDA allocator counters")
    return dict(torch_allocated=allocated, torch_pending_free=active-allocated,
                torch_cache=reserved-active, outside_torch=total-free-reserved)


def change(before, after):
    if before["total"] != after["total"]:
        raise ValueError("Device capacity changed during the observation")
    start, end = components(before), components(after)
    return {k: end[k]-start[k] for k in start}


def summarize(rows, pool, *, expect_exchanges):
    loads = [r for r in rows if r["phase"] == "expert_load"]
    if [r["layer"] for r in loads] != list(range(60)):
        raise ValueError("Incomplete or duplicate expert loading trace")
    peer = [r for r in rows if r["phase"].startswith("peer_")]
    expected = [f"peer_{i}" for i in range(1, 8)] if expect_exchanges else []
    if [r["phase"] for r in peer] != expected or any(r["layer"] != 0 for r in peer):
        raise ValueError("Unexpected first-use exchange sequence")
    at_pool, = [q["local"] for q in pool["queries"] if q["distributed"]]
    def summed(events):
        result = dict.fromkeys(components(at_pool), 0)
        for event in events:
            for name, value in change(event["before"], event["after"]).items():
                result[name] += value
        return result
    total = change(loads[0]["before"], at_pool)
    in_loader, in_first_peer = summed(loads), summed(peer)
    return dict(first_exchanges=in_first_peer,
                other_expert_loading={k: in_loader[k]-in_first_peer[k] for k in total},
                between_loads_and_before_pool={k: total[k]-in_loader[k] for k in total},
                first_loader_entry=components(loads[0]["before"]), pool_entry=components(at_pool),
                preload_to_first_loader_used_bytes=round(pool["preload_free_gib"]*2**30)-loads[0]["before"]["free"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    parser.add_argument("--layout", choices=("primary", "backup"), required=True)
    args = parser.parse_args()
    summaries = []
    for rank in range(8):
        pool = json.loads((args.directory / f"pool-rank{rank}.json").read_text())
        if pool["rank"] != rank:
            raise ValueError("Pool rank mismatch")
        with (args.directory / f"load-rank{rank}.jsonl").open() as f:
            summaries.append(summarize([json.loads(line) for line in f], pool, expect_exchanges=args.layout == "backup"))
    print(json.dumps(summaries))
