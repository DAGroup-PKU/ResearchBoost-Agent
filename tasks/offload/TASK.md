# Optimizer offload: half of every step is spent in a CPU optimizer

A 122B MoE model trains with 7.63 billion parameters on each GPU. Weights, gradients, activations and optimizer state do not all fit in GPU memory,
so the state (43 GiB) lives in CPU memory and Adam runs on the CPU. That takes 29 seconds per step, as long as the training itself.
The same update takes 0.08 seconds on the GPU once the state is there.

You decide where each layer's state lives, when it is copied over PCIe, and where and when each layer is updated. A layer may be updated as soon as its
last gradient is ready. Activation memory grows during forward and shrinks during backward. Copies can run on their own stream
next to the computation. The state starts in CPU memory, and it may end the step in either place.

Edit `solution.py`: `train_step()` runs on the GPU's host process. `task.py` has the operations and the memory rules.

Goal: the lowest total step time over all cases. Updated weights must be correct, and going over the memory limit fails the case.
