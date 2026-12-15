"""Map communicator-local traffic to the physical rank topology."""

def subgroup_times(rows, ranks, world_size, cost, latency):
    if ranks == list(range(world_size)):
        return cost(rows, latency)
    matrix = [[0.0] * world_size for _ in range(world_size)]
    for src, sizes in zip(ranks, rows):
        for dst, size in zip(ranks, sizes):
            matrix[src][dst] = size
    times = cost(matrix, latency)
    return [times[r] for r in ranks]


def validate_splits(items):
    for destination, (_, _, expected) in enumerate(items):
        if expected is None:
            continue
        actual = [sent[destination] for _, sent, _ in items]
        if actual != expected:
            raise ValueError(f"All-to-all receive sizes disagree at group rank {destination}")
    return [item[0] for item in items]
