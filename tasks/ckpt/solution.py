def train(t, info):
    """save everything, then train"""
    for l in range(info["layers"]):
        t.to_cpu(l)
        t.write(l).synchronize()
        t.free_cpu(l)
    for step in range(info["steps"]):
        for mb in range(info["microbatches"]):
            for l in range(info["layers"]):
                t.forward(step, mb, l)
            for l in reversed(range(info["layers"])):
                t.backward(step, mb, l)
        for l in range(info["layers"]):
            t.update(step, l)
