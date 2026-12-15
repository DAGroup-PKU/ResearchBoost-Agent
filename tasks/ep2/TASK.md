# EP decode: stop every layer from waiting for the slowest GPU

A 397B-shaped MoE model decodes at batch size 8 on 8 GPUs. Each layer has 512 experts, 64 on each GPU, and every token uses 10.
At this batch size a GPU's time follows the number of distinct experts it has to compute, and that changes every layer and every step.
All GPUs then meet in an all_reduce, so each layer takes as long as its busiest GPU.

Free GPU memory allows some copies of experts that live on other GPUs. The limit is for all 12 layers together and differs per case, and no layer
may hold more than 21 copies on one GPU. An expert can also be split into 4 quarters (slices of its
hidden dimension) that different GPUs compute; the results add up.

Edit `solution.py`: `placement()` chooses the copies, `moe_layer()` is the code every GPU runs.

Goal: the lowest time per step. Outputs must stay correct.
