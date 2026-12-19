# Omni

[← All results](README.md) · [ResearchBoost-Agent](../../README.md#results)

1 project · [Qwen3-TTS](#faster-qwen3-tts)

## Faster-Qwen3-TTS

**Qwen3-TTS-12Hz-1.7B-Base supervised fine-tuning on LibriTTS-R** · by [@JunjueLiao](https://github.com/JunjueLiao)

| Item | Result |
|---|---|
| Speedup | **5.17×** (1.0993 → 0.2127 s per steady-state optimizer step, 5.1683× in the final record) |
| Hardware | 1 × NVIDIA A100-SXM4-40GB |
| Measurement scope | BF16, FlashAttention 2, batch size 2, four micro-batches per optimizer step and a learning rate of 2e-5. The judge ran reference → optimized → reference. Each run used four warm-up steps followed by two 12-step timing windows. |
| Validation | The frozen judge reported **PASS (N1, statistical)**. Losses stayed finite for 32 optimizer steps. All seven metrics from the first four updates at seed 10 fell within the 3σ bounds calibrated on six reference seeds. The largest deviation was 2.29σ. |

**Startup and short runs.** Time to the first completed step rose from 10.6 to 35.7 s. At 0.8866 s saved per steady-state step, recovering the extra 25.1 s takes an estimated 28 additional steps. Including startup, the 28-step benchmark took 42.2 s for the reference (mean of two runs) and 43.5 s for the optimized version. These times exclude checkpoint saving.

**When the speedup applies.** The optimized path packs valid talker tokens and replays CUDA graphs for the talker decoder and the code predictor. The [measured configuration](https://github.com/JunjueLiao/-Faster-Qwen3-TTS/blob/9aa0d96/rba/switches/round30-direct-norm-gradients.json) supports up to 448 packed talker tokens per micro-batch, 256 tokens per sequence and 336 predictor frames per micro-batch. Larger inputs, including those in the batch-size-32 example, can trigger eager execution in the affected component. For eligible linear layers, [cuBLAS GEMM](https://github.com/JunjueLiao/-Faster-Qwen3-TTS/blob/0aac983/qwen_tts/core/models/graph_linear.py#L43-L65) accumulates weight gradients directly into the existing buffer, avoiding one intermediate BF16 rounding per accumulation.

**Checkpoint validation.** A separate one-epoch run on 24 held-out utterances saved and reloaded a checkpoint and [generated 59,520 audio samples at 24 kHz](https://github.com/JunjueLiao/-Faster-Qwen3-TTS/blob/9aa0d96/rba/runs/real-path/load_infer.log). This verified that the checkpoint could generate audio. Perceptual speech quality and paired end-to-end training time including checkpoint saving were outside the scope of this check.

[Code](https://github.com/JunjueLiao/-Faster-Qwen3-TTS) · [Judged commit `0aac983`](https://github.com/JunjueLiao/-Faster-Qwen3-TTS/commit/0aac983e682cdf2dc654a0b1f79b772ff7edd753) · [Reproduction guide](https://github.com/JunjueLiao/-Faster-Qwen3-TTS/blob/137ad64/rba/REPRODUCE.md) · [Final judge record](https://github.com/JunjueLiao/-Faster-Qwen3-TTS/blob/9aa0d96/rba/runs/final/check.json) · [Training trajectory](https://github.com/JunjueLiao/-Faster-Qwen3-TTS/blob/9aa0d96/rba/runs/final/traj_report.json) · [RBA case #51](https://github.com/DAGroup-PKU/ResearchBoost-Agent/issues/51)
