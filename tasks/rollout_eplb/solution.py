"""Starting point: keep the initial placement."""


def before_train(counts, owner, spare_bytes, node_size):
    return {
        "owner": owner,
        "replicas": [{} for _ in range(owner.shape[0])],
    }
