#!/bin/bash
# Runtime entrypoint wrapper for oversubscribed dynamic-lease trials.
# 1. Installs /usr/local/bin/gpu-claim.
# 2. Runs the task's original /opt/researchboost/entrypoint.sh (bootstrap.py) under an exclusive GPU lease
#    so startup GPU count checks and reference checks never contend with sibling trials.
# 3. Releases the lease and exports CUDA_VISIBLE_DEVICES="" while the container stays alive for the agent.
set -euo pipefail
ln -sf /opt/oversub/gpu_claim.py /usr/local/bin/gpu-claim
/usr/bin/python3 /opt/oversub/gpu_claim.py run \
  --socket "${GPU_LEASE_SOCK:-/run/gpu-lease/broker.sock}" \
  --owner "${GPU_CLAIM_OWNER:-bootstrap}" \
  --task "${GPU_CLAIM_TASK:-rbb}" \
  --gpus "${GPU_CLAIM_DEFAULT_GPUS:-1}" \
  --kind check \
  -- /opt/researchboost/entrypoint.sh true
export CUDA_VISIBLE_DEVICES=""
exec "$@"
