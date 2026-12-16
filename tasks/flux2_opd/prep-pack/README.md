# Optional Hardware Prep-Pack Directory (`flux2_opd`)

When empty, `bootstrap.py` runs full preparation on the assigned 2 x H100 GPUs
(deterministic reference records, bitwise repeatability check, frozen rollout
fixture, reference timing baseline, and fast acceptance controls).

Because `flux2_opd` stores SHA-256 digests of full fp32 weights/moments in
`run_summary.json` plus compact witness tensors (~0.4 GiB total), a cached
prep-pack under `ws2/` or `$ASSETS/pack/ws2/` is small and fast to restore.
