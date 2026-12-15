# EPLB: rebalance experts during MoE training

A 122B-shaped MoE model trains on 4 GPUs with Megatron's all-to-all token dispatcher: 256 experts per layer, 64 on each GPU. Some experts
are much more popular than others, so some GPUs receive far more tokens and the rest wait for them in the next all-to-all.
Popularity also changes while training, slowly or suddenly.

After every step you may move experts between GPUs. Training needs exactly one copy of each expert, and every GPU must own exactly 64
per layer. Moving an expert sends its weights and optimizer state (94 MB) over the network, and that time counts. So does any
communication you do yourself. Experts a GPU receives need free memory while they arrive, and only a few GiB are free (`spare_gib`): too many in one step raises
OutOfMemoryError.

Edit `solution.py`: `Rebalancer.after_step()` runs on every GPU.

Goal: the lowest average time per step, moves included.
