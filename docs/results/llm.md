# LLM

[← All results](README.md) · [ResearchBoost-Agent](../../README.md#results)

3 projects · [NanoChat](#faster-nanochat) · [YOCO](#faster-yoco) · [LLM2Vec](#faster-llm2vec)

## Faster-NanoChat

Contributed by [@Bool1020](https://github.com/Bool1020).

**D24 (~1.384B) · Tensorwise FP8 training**

| Item | Result |
|---|---|
| Speedup | **1.26×** [bench run](https://ai4ai-for-anything.github.io/blog/rsi-infra-bench/leaderboard/t-nanochat-gneon.html) · **1.20×** project-owner report |
| Hardware | 2 × H200 (bench) · 8 × H20 (project-owner report) |
| Measurement scope | Training-update speedup; no timing pair was supplied for 1.20× |
| Validation | N1 statistical equivalence |

The bench run is the best judged result on [RSI-Infra Bench](https://ai4ai-for-anything.github.io/blog/rsi-infra-bench/leaderboard/index.html) so far, by Gemini 4 Neon in ten hours (tier N1).

Historical evidence: the earlier **1.0744×** result measured 3,358.4 → 3,126.0 ms/update after compilation and warmup, with a six-seed short-trajectory N1 check. Those timings and checks describe the earlier result, not a newly measured 1.20× pair. The 1.20× figure is the project owner’s supplied result; no new millisecond timings are inferred.

[Code & project README ↗](https://github.com/AI4AI-for-Anything/Faster-NanoChat) · [Detailed evidence ↗](https://github.com/AI4AI-for-Anything/Faster-NanoChat/blob/main/docs/training.md)

## Faster-YOCO

**YOCO-3B pretraining · BF16, no FP8**

| Item | Result |
|---|---|
| Speedup | **2.68×** [bench run](https://ai4ai-for-anything.github.io/blog/rsi-infra-bench/leaderboard/t-yoco-opus.html) · **2.12×** released code |
| Hardware | 2 × H200 (bench) · 8 × H100 80GB (released code) |
| Measurement scope | Training update speedup |
| Validation | Statistical equivalence |

The bench run is the best judged result on [RSI-Infra Bench](https://ai4ai-for-anything.github.io/blog/rsi-infra-bench/leaderboard/index.html) so far, by Claude Opus 5.5 in ten hours (tier N1).

A 20,000-update run of the released code achieved 1.91× end-to-end speedup (5,345 → 2,799 s), including startup and saves.

[Code & project README ↗](https://github.com/AI4AI-for-Anything/Faster-YOCO) · [Detailed evidence ↗](https://github.com/AI4AI-for-Anything/Faster-YOCO/blob/main/docs/judge.md)

## Faster-LLM2Vec

Contributed by [@Bool1020](https://github.com/Bool1020).

**Mistral-7B-Instruct-v0.2 · BF16, FlashAttention2, LoRA rank 16, gradient checkpointing**

| Item | Result |
|---|---|
| Speedup | **1.2900× MNTP / 1.6009× SimCSE** |
| Hardware | 1 × NVIDIA H20 |
| Measurement scope | MNTP: 7,978.9 → 6,183.0 ms/update; SimCSE: 12,683.0 → 7,922.4 ms/update |
| Validation | Historical N1 statistical equivalence checks; seeds 42, 43 and 44, 60 updates per seed |

These are independent steady-state training-update measurements, excluding startup, evaluation and checkpoint saving. MNTP uses batch 32 / sequence length 512; SimCSE uses batch 128 / sequence length 128 and a fixed public MNTP adapter. The campaigns retained 11 full-check PASS checkpoints over 37 MNTP rounds and 13 over 22 SimCSE rounds.

Full-schedule training, MTEB quality evaluation and the MNTP-to-SimCSE adapter handoff remain untested. The combined source has not been revalidated on a GPU; measured source revisions are preserved on the experiment-mntp and experiment-simcse branches.

[Code & project README ↗](https://github.com/AI4AI-for-Anything/Faster-LLM2Vec) · [Detailed evidence ↗](https://github.com/AI4AI-for-Anything/Faster-LLM2Vec/blob/main/docs/h20-results.md)
