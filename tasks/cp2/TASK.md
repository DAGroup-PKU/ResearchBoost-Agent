# Context parallel: split a packed 128K row over 4 GPUs

Long-context training packs documents into one row of 131,072 tokens and splits it over 4 GPUs. A token attends only to earlier tokens of
its own document, so late tokens of long documents cost far more than tokens of short ones. The MoE part of the layer costs the same for every
token. The layer ends when the slowest GPU ends.

The current code uses the standard zigzag split over the whole row, which is only balanced when the row is a single document.
Rows range from one 128K document to hundreds of short ones.

Activations are kept for backward, so GPU memory limits how many tokens one GPU may hold at any time (`L.max_tokens`, different for every row, 4% to 35%
above an equal share).

Edit `solution.py`: `layer()` runs on every GPU. `task.py` has the building blocks (`load`, `attention`, `mlp`, `exchange`).

Goal: the lowest total time over all rows. Every token must be computed exactly once and correctly.
