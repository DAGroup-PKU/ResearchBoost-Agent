#!/usr/bin/env bash
set -euo pipefail

# Provision host-side read-only assets for MiniMax-H3 DiffusionNFT under:
#   ${RESEARCHBOOST_ASSETS_ROOT}/minimax_h3_diffusion_nft/
#
# Expected layout mounted read-only at /opt/researchboost/assets inside the container:
#   models/MiniMax-H3/{model_index.json, transformer/config.json, FL2VA/...}
#   data/{train.parquet, test.parquet}
#   py_overlay/          (optional runtime compatibility overlay if required by base image)
#   pack/pack.json       (optional host-matched preparation pack)

ASSETS_ROOT="${RESEARCHBOOST_ASSETS_ROOT:?set RESEARCHBOOST_ASSETS_ROOT}"
DEST="${ASSETS_ROOT}/minimax_h3_diffusion_nft"
mkdir -p "${DEST}/models" "${DEST}/data"

echo "Target asset directory: ${DEST}"
echo "1) Download public MiniMax-H3 weights into ${DEST}/models/MiniMax-H3"
echo "   (e.g. huggingface-cli download MiniMaxAI/MiniMax-H3 --local-dir ${DEST}/models/MiniMax-H3)"
echo "2) Place frozen prompt parquets at:"
echo "   ${DEST}/data/train.parquet"
echo "   ${DEST}/data/test.parquet"
echo "3) Verify read permissions for unprivileged container user (chmod -R a+rX ${DEST})."
