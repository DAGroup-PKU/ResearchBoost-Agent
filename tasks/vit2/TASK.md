# ViT load balancing: one GPU got all the videos

A vision-language model trains on 4 data-parallel GPUs. Before the language model runs, each GPU encodes the images and videos of its own samples
with a ViT. One sample may hold a few small images and the next a long video, so some GPUs finish early and wait.

An item (an image or a video clip) attends only to itself. Its attention cost grows with the square of its patch count; the rest of the ViT is linear.
Launching a ViT call also keeps the CPU busy for a fixed time, however small the call is. A call may hold one item of any size, or several with
at most 2,500 patches together. Activations are kept until backward, so a GPU can encode at most `max_patches` patches in all. Items can be encoded on another GPU if you send the pixels there
and the embeddings back.

Edit `solution.py`: `encode()` runs on every GPU.

Goal: the lowest total time over all cases. Every GPU must get the right embeddings for its own items, in order.
