# LLM

[← All results](README.md) · [ResearchBoost-Agent](../../README.md#results)

4 projects · [NanoChat](#faster-nanochat) · [YOCO](#faster-yoco) · [LLM2Vec](#faster-llm2vec) · [NextTransformer](#faster-nexttransformer)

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

## Faster-NextTransformer

**NextTransformer `dense_full` (1.356B) · 32 × H100 BF16 pretraining** · by [@kaikai23](https://github.com/kaikai23) · merged upstream in [PR](https://github.com/Interactive-Active-AI/NextTransformer/pull/121)

| Item | Result |
|---|---|
| Speedup | **1.29×** |
| Hardware | 32 × NVIDIA H100 80GB HBM3 (4 nodes × 8 GPUs), CUDA 12.8, PyTorch 2.9.1+cu128, Triton 3.5.1, FlashAttention-3 (`acb0f42e`) |
| Measurement scope | Steady-state step time of `configs/baseline/dense_full.json` (`mb=16`, `acc=1`, 1,048,576 tokens/step, `shares=4`, ClimbMix Parquet shards, `--smoke-steps 45 --resume never --speedups exact`, 5 warmup + two 20-step windows) against upstream `f3a5e81` (`--speedups exact` enabled on both arms): 465.99 → 362.02 ms/iter (**1.2872×**; `ref_a → cand → ref_b`: 466.91 / 362.02 / 465.08 ms, spread 0.39%). Compute + comm only (excluding data-loader stall 78.34 → 1.15 ms/iter): 387.65 → 360.87 ms/iter (**1.074×**). Throughput 2,259,579 → 2,896,726 tok/s (+28.2%), MFU 33.38% → 42.79% (+9.41 pp), `mean_optimizer_s` 25.89 → 20.37 ms (−21.3%), peak memory 59.04 → 59.48 GiB. |
| Validation | **N0 (bitwise identical)** under deterministic attention (separately from the FA3 timing run). The frozen judge's Gate 2 compared 1,552/1,552 tensors on 1 visible GPU; multi-GPU distributed bitwise equivalence was verified directly on **8 × H100** and **32 × H100** (12/12 synthetic and real ClimbMix `nexttransformer.train` comparisons at `mb=8, acc=2` and `mb=16, acc=1` including cross-process `0→3→6` resume; initial deterministic-SDPA `mb=16` hit fragmented-VRAM OOM and the standalone Gate-3 suite passed with `expandable_segments:True`), plus 1,025 CPU tests and 288 targeted 8×H100 tests. |

The optimization eliminates multi-node data-loader stall on 16/32-rank shared-stream setups (`shares ∈ {2, 4}`; upstream 8-GPU `shares == 1` already prefetches) by extending `PrefetchedStream` with period-aligned shared-stream prefetching, cached `ParquetFile` handles, exact-tie NumPy length lookup, and zero-copy `skip_rows`. On top of data prefetching, the `1.074×` compute + communication gain comes from periodic cross-rank GC synchronization, DDP `gradient_as_bucket_view=True` + power-of-two CUDA `ReduceOp.AVG`, intra-node 8-GPU NVLink Muon sharding aligned to `world_chunk` sub-batches, uncontended replicated AdamW (`<= 256 MiB`/param), and exact Tier-N0 Triton kernel tuning plus inter-block `AddMixNorm` fusion.

An unmodified upstream `f3a5e81` 50B formal run (**baseline-only**; 46,875 updates, 49.152B tokens) completed on the same 32 × H100 cluster (`val_46875 = 0.66720`, `CORE-22 = 0.3374`); applying the measured ~104 ms/step steady-state savings across 46,875 steps extrapolates to **~43 H100-hours** saved per 50B run (estimated). Judged commit `e43373b27d1f4ec3c23a3fc952cd6c3c6205b1be` (merged upstream in `8fac79ef`); `judge.sha256` 23/23, `evaluator_sha256` (`494c0026…`, updated from `07465bfa…` via a 1-line `CUDA_VISIBLE_DEVICES=0` pin at `bench.py:715`, documented in `rba/task/judge_changes.md`), `source_digest`, and sanitized AGY session trace are reproduced by `scripts/verify_case.py`.

[Code & project README ↗](https://github.com/kaikai23/Faster-NextTransformer) · [Upstream PR ↗](https://github.com/Interactive-Active-AI/NextTransformer/pull/121) · [Work log ↗](https://github.com/kaikai23/Faster-NextTransformer/blob/main/rba-trace/WORK_LOG.md) · [Optimization trace ↗](https://github.com/kaikai23/Faster-NextTransformer/tree/main/rba-trace) · [Final check JSON ↗](https://github.com/kaikai23/Faster-NextTransformer/blob/main/rba-trace/final_check.json) · [Judge change log ↗](https://github.com/kaikai23/Faster-NextTransformer/blob/main/rba/task/judge_changes.md) · [Trace summary ↗](https://github.com/kaikai23/Faster-NextTransformer/blob/main/rba-trace/TRACE.md) · [RBA case #59](https://github.com/DAGroup-PKU/ResearchBoost-Agent/issues/59)
