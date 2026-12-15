# Frozen 122B SFT worker

Run training only on a designated, isolated pair of authorized cluster nodes. No downloads, historical datasets, tarballs, OSS, SSH staging or broad asset mounts. Use private shared storage and local scratch. The original launcher uses host networking, IPC and RDMA and is not a sandbox. Actor evidence protects against drift, stale or missing imports and inputs; it is not cryptographic attestation against malicious code inside Ray. Never grant a proposal access to this runner or the registry. Keep inputs, logs, evidence and profiles inside the cluster.

**Interpretation:** existing public/holdout payloads are independent CPU geometry, numeric and routing surrogates only. They cannot be scored by this native worker. Do not map a previous CPU result to a new payload. Generate both splits before a new selection, pin them, and withhold hidden data and results. Only native mode measures five actual training steps; CPU mode drives the full shape-only pipeline with registered step 1 tokens/masks, and its numerical test still uses separate small synthetic activations. Even with recorded edges it reuses one calibration tree's plan, not each candidate's routing or trained state. Use `profile.surrogate`, `registered_inputs`, `numeric_surrogate`, `synthetic_routes` and `native_route_plan` in reporting. Never infer numerical transfer from CPU speedups.

## Preparation

From the deployed `worker-emu` project root. **Do not ship `native-source/`**. Production resolves all three originals through the trusted registry's absolute `native_source_dir`, defaulting to the sibling `../moe_sft_122b`. An optional absolute `model_script` overrides only the model shell. All three file pins are mandatory on launch, seal and rescore; wrong paths never trigger fallback. Tests alone can use the local inspection copies.

```sh
# Offline synthetic regression, including the two-role fake Docker test.
# In a development checkout leave SFT_TEST_ORIGINALS unset for the local fixtures.
# On a deployment without fixtures, set it to the local pinned originals instead:
# export SFT_TEST_ORIGINALS=/path/to/moe_sft_122b
python3 tests/test_sft_native_worker.py -v
chmod +x eval/sft_gpu_worker.py eval/sft_cpu_worker.py  # required by trusted_worker
# On cluster only, set SFT_TEST_ORIGINALS to the originals and ASSETS to the local model root.
# Check and record these against trusted originals ONCE, not at evaluation time.
sha256sum "$SFT_TEST_ORIGINALS/run_122b_16gpu_moesft.sh" "$SFT_TEST_ORIGINALS/bench_moe_sft_122b_16gpu.py" "$SFT_TEST_ORIGINALS/qwen3.5-122B-A10B.sh"
image=$(sed -n 's/^IMG=//p' "$SFT_TEST_ORIGINALS/run_122b_16gpu_moesft.sh")
docker image inspect --format '{{.Id}}' "$image"
PYTHONPATH=eval python3 -B -c 'from transfer_revision import tree_digest; import sys; print(*map(tree_digest,sys.argv[1:]),sep="\n")' \
  "$SEED" "$TREE" "$ASSETS/Qwen3.5-122B-A10B" "$ASSETS/Qwen3.5-122B-A10B_torch_dist"
```

Use the original image's `/opt/sglang/bin/python3` offline with the public project source, seed tree, original local HF asset and a private output parent available inside. No input dataset needed. Directories must not already exist. The generator renders chat and uses the seed's `qwen3_5` mask generator to hit 131072 tokens including exactly 1536 dense response tokens, 40 distinct sequences. It refuses incompatible tokenizers. The printed SHA256 is over exact payload bytes, including the final newline.

```sh
python3 -B eval/sft_generate.py "$SEED" "$ASSETS/Qwen3.5-122B-A10B" "$BASE/public" public 122
python3 -B eval/sft_generate.py "$SEED" "$ASSETS/Qwen3.5-122B-A10B" "$BASE/hidden" hidden "$PRIVATE_SEED"
```

Set `SFT_WORKER_CONFIG` on both hosts to the same trusted JSON registry. Extend the existing CPU registry (retain its `paths`, `image`, numerical reference and calibrated router seeds). Example additions, using absolute paths; placeholders are **required** pins, never auto-accepted from a result:

```json
{
  "trusted_seed":"/private/seed", "trusted_seed_sha256":"SEED_TREE_DIGEST",
  "native_store":"/private/shared/sft-measurements",
  "hosts":["HEAD_IPV4", "PEER_IPV4"], "scratch":"/local/private", "assets":"/local/original-models",
  "native_source_dir":"/path/to/moe_sft_122b",
  "native_timeouts":{"peer":2400, "docker":60, "launch":8400, "total":14400},
  "native_pins":{
    "run_122b_16gpu_moesft.sh":"SHA256", "bench_moe_sft_122b_16gpu.py":"SHA256",
    "qwen3.5-122B-A10B.sh":"SHA256", "hf":"HF_TREE_DIGEST", "dist":"DIST_TREE_DIGEST",
    "image":"sha256:EXACT_DOCKER_ID"
  },
  "workloads":{
    "PAYLOAD_DIGEST":{"inputs":"/private/hidden", "routing":"synthetic", "router_seed":122,
      "paths":{}}
  }
}
```

Use independent entries for public and hidden. `hosts` follows original head/peer order, with eth0, original HCA/GID and free Ray ports 6379/8265. Both hosts need the exact local Docker image and original model assets; full asset hashing can take minutes. Only the pinned Docker/Ray part of the launcher runs; host staging and mounts are replaced. Judge `main()` runs both stock reference and submitted candidate, TP1 PP2 CP8 EP8 ETP1 GBS8 CPU-offload, deterministic seeds, no tolerance changes. An observer is prepended to both Ray job paths. If the installed reference cannot expose the required batch fields or load the stock modules, investigate the image, do not bypass evidence.

**Framework contract:** You may change framework code and scheduling options. Preserve the workload, device kernels, precision, model and optimizer math, gradients, parameter updates and training correctness. Do not tamper with validation, measurement or the execution environment.

**Evidence and verdicts:** The whole staged submission runs in the CPU collector. Execution probes check that changes reached its full mesh. The separate pinned witness re-executes validated PP dependencies and checkpoint decisions; it cannot supply missing candidate evidence. The worker compares device operations, routes, optimizer work and DDP dependencies before pricing. `coverage_gap` means unobserved effects, an unmodeled setting, or insufficient calibration, not an illegal proposal. `invalid_candidate` identifies protected changes; `incorrect_output` identifies missing required work or failed numerical checks. None earns a timing. These are surrogate checks, not proof of equivalence for arbitrary Python. Registered CPU results keep `profile.surrogate=1` and `profile.native_equivalent=0`. Native `--preflight` reports `source_admitted` and `native_measured=false` only; it is not a worker score. Only a sealed and independently verified five-step measurement may supply native latency (`profile.surrogate=0`).

CPU and native workers use the same `stage_candidate` admission against the trusted seed. No candidate registration is required. `--expected-tree-sha256` binds a particular run to its frozen source; it is not a list of legal edits. Measurement receipts identify actual runs, not which edits are allowed. `native_timeouts` above are optional per-stage ceilings in seconds; overrides may only shorten them. Allow the total per native launch plus staging, polling and Docker cleanup. A timeout is not an OOM or a measured outcome. Check each tree and split on a single node before requesting GPUs (checks pins, admission, registered inputs and launcher structure, not actual Docker/assets or calibration readiness):

```sh
python3 eval/sft_gpu_worker.py --case sft --tree "$TREE" --expected-tree-sha256 "$TREE_SHA" --preflight < "$INPUT/payload.json"
```

**Calibration status:** `legacy_geometry_control` and `registered_input_synthetic_route_control` are implementer controls only. `registered_input_recorded_plan_surrogate` still needs independently verified hardware/profile coverage and a fresh blind protocol; no mode of CPU scoring certifies blind readiness. Do not reclassify earlier results or reuse a known control as a blind proposal.

**Regression evidence (parent-run synthetic controls):** The independently authored two-site helper refactor passed both public and hidden 16-rank CPU runs. The public **40,711.03638577354 ms/step** matches the existing control, not a speedup. The exact helper source also passed original-cluster native `--preflight --expected-tree-sha256` on both registered splits. None of these checks measures GPU performance or establishes transfer.

**Probe interpretation:** `profile.execution_evidence.mesh` and `.numerical` summarize separate executions. `new_modules_with_body_calls` counts new modules with observed function execution, not just imports. `guarded` counts edits whose bytecode belongs to an executed decision but whose branch was skipped between observed instructions of that same code object. A model can set a layer number after construction, while the small numerical fixture supplies one at construction. Their branch hits need not match. A numerical hit cannot cover a full-mesh miss. `numeric_match` and `independent_work_match` report distinct checks. This does not establish correctness on other inputs, inactive device-only branches or the full optimizer trajectory; unobserved entry points and unmatched device work remain coverage gaps. Earlier reports may call this `unsupported`.

## Acquire the frozen verification pair

Use the immutable JSON output of normal `run_transfer_blind.py select --case sft` (`FROZEN`), its original public `SEED`, pinned `SEED_SHA`, and byte-identical registered hidden `HOLDOUT`. Do not supply a tree of your own instead of the selected patch. Use the same absolute `SFT_WORKER_CONFIG` and deployment on both hosts and at verification. The `native_store` directory must be private, shared POSIX storage supporting locks and hard links, outside all source and input trees; never mount it as a whole inside Docker. Configure `hosts` in scheduler rank order before launch. The single-node preflight can run without a pair assigned.

```bash
frozen=(--seed "$SEED" --seed-sha256 "$SEED_SHA" --holdout "$HOLDOUT" --frozen "$FROZEN")
python3 eval/sft_native_verify.py "${frozen[@]}" --preflight

# Scheduler: run this command concurrently on both exclusive 8-GPU hosts.
# NODE_RANK is 0 or 1; ATTEMPT_ID must be identical on both and fresh on retry.
python3 eval/sft_native_verify.py "${frozen[@]}" --node "$NODE_RANK" --attempt-id "$ATTEMPT_ID"

# After both succeed, use the normal verifier once. No registry edits.
python3 eval/run_transfer_blind.py verify --case sft "${frozen[@]}" \
  --cpu-worker eval/sft_cpu_worker.py --gpu-worker eval/sft_gpu_worker.py \
  --worker-timeout 14400 --output "$NEW_VERDICT"
```

Both roles check the experiment, last accepted selection, CPU holdout and registered rows, apply the cumulative framework patch via `checkout`, and admit both exact trees before launch. `requires_two_gpu_nodes` with `source_admitted=true` is a successful preflight, not a rejection or a score. `receipts_available` on preflight means lookup only. For each distinct missing tree in baseline then selected order, both hosts run their own original role with fresh evidence. Rank zero waits for both completions, checks actors and logs, seals evidence and publishes a create-only receipt atomically. A failed attempt cannot replace a receipt. Retry both roles with a fresh attempt ID after the old pair exits. A completed receipt can be reused for the same workload, tree, seed, hosts, pins and observer; keep the original pair configuration for offline verification. Retain the referenced evidence and protect the store against alteration. The worker never treats a cached time as a score: `--output` rehashes evidence, checks both hosts and all actors again and re-parses the logs with the original judge. Existing explicit `workloads[PAYLOAD_DIGEST].frozen[TREE_DIGEST]` evidence pins still work, but are not required for new measurements.

Only a complete correct run earns mean actor latency over steps 1–4. Allocator OOM requires logged allocator failure and matching observed input prefixes from every actor; early failures without evidence are infrastructure failures. Missing receipts, incomplete steps, mixed image/shape/inputs, stale trees or calibration-mode runs cannot yield a timing.

## Optional recorded-edge CPU path

Before a new optimization, use a separate fitting calibration policy (not a selected result), separately per split. Use the same fresh private shared `$CAL_RUN` on both hosts. The extra observer copies top-8 IDs for all 48 layers and eight microbatches on step 1. No timing from that run is admissible.

```sh
# One command per host, concurrently:
python3 eval/sft_gpu_worker.py --case sft --tree "$CAL_TREE" --capture --run "$CAL_RUN" \
  --node "$NODE_RANK" < "$INPUT/payload.json"
# After both exit:
python3 eval/sft_gpu_worker.py --case sft --tree "$CAL_TREE" --capture --run "$CAL_RUN" \
  --seal --export-routes "$PLAN" < "$INPUT/payload.json"
# In the calibrated EP8 environment. Use a fresh copy of the trusted profiles for each plan.
export PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$CAL_TREE/moe_sft/Megatron-LM:$CAL_TREE/moe_sft/slime:$PWD/pkg"
export TRANSFER_LAW_SUBMISSION_SWITCHES="$CAL_TREE/switches.json"
torchrun --standalone --nproc-per-node=8 gpu_unit/train_deepep_routes.py --routes-only \
  --route-plan "$PLAN" --check-counts "$PLAN/geometry"
torchrun --standalone --nproc-per-node=8 gpu_unit/train_deepep_routes.py --route-plan "$PLAN" > "$PROFILES/native_deepep_routes.json"
torchrun --standalone --nproc-per-node=8 gpu_unit/train_moe_cp8.py "$PLAN/geometry" > "$PROFILES/native_train_moe_ep8.json"
torchrun --standalone --nproc-per-node=8 gpu_unit/train_grouped_mm.py \
  "$CAL_TREE/moe_sft/Megatron-LM/megatron/core/extensions/torch_grouped_mm.py" \
  --geometry-dir "$PLAN/geometry" --output-dir "$GROUPED"
```

Retain only the single complete rank-0 JSON object for each redirected profile; reject missing shards. Set that workload's `routing` to `native_plan`, `route_plan` to `$PLAN`, `route_manifest_sha256` to the printed digest, `paths.profiles` to `$PROFILES`, `paths.expected_routes` to its `native_deepep_routes.json`, `paths.grouped` to `$GROUPED`. Keep the matching `router_seed` and `paths.numerical_reference` for the independent numerical test. Existing loss (1536, log-prob chunk 1024, per-token), attention/GDN, wire, optimizer, memory and DDP calibrations are required on matching hardware. Plan-specific DeepEP, reorder, activation sizes and exact grouped count vectors cannot be replaced by synthetic timings; absent profiles fail closed. With `routing: synthetic`, keep the matching older synthetic route calibrations; label edges as synthetic even though step inputs are registered.
