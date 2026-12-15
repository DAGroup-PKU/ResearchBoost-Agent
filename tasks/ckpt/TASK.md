# Checkpoint: training stops for half a minute every time it saves

A 122B MoE model trains on 8 GPUs per node. A checkpoint holds 57 GiB per GPU (weights and optimizer state, 24 layers). The GPUs of a node share one NVMe
array, so each gets about 2 GB/s, and training stops for 30 seconds while the checkpoint is written.

Save the state as it is at the start while training goes on. Copies to the CPU can run on their own stream next to the computation
(40 GB/s), and an `emu.Worker()` writes to disk in the background. CPU buffers are limited, sometimes to much less than the checkpoint. A little GPU memory is
free for clones. A layer may be updated any time between its last backward and its first forward of the next step, and the update overwrites its state:
every layer has to be copied before that.

Edit `solution.py`: `train()` runs a few training steps on one GPU's host process. `task.py` has the operations and the rules.

Goal: the lowest total time over all cases until both the training steps and the checkpoint are finished. The file must hold the state of one moment (before the first
update), and going over a memory limit fails the case.
