# Pipeline parallel: shorter steps without running out of memory

A 24-layer model with two kinds of layers (heavy, light) trains on 4 GPUs with pipeline parallelism. The current code is plain 1F1B: layers
split so that every GPU gets about the same time, and every layer recomputed in backward. GPUs wait for each other at the start and end of the step.
Layer pattern, number of microbatches and memory limit are random and will be different when your code is graded. Keeping activations is faster than recomputing them, but each GPU has a memory limit,
and the first GPU has the most microbatches in flight.

You decide which layers go to which GPU (several separate chunks per GPU are fine, but each layer lives on one GPU), which layers are recomputed,
and in what order every GPU runs forward, backward, send and receive. Going over the limit raises OutOfMemoryError, and a bad order
raises DeadlockError.

Edit `solution.py`: `plan()` is called once per case, `train_step()` runs on every GPU. `task.py` has the kernels and the memory rules.

Goal: the lowest total step time over all cases. Gradients must be correct.
