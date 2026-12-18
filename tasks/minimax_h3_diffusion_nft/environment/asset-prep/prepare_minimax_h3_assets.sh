#!/usr/bin/env bash
set -euo pipefail

# Provision host-side read-only assets for MiniMax-H3 DiffusionNFT under:
#   ${RESEARCHBOOST_ASSETS_ROOT}/minimax_h3_diffusion_nft/
#
# Expected layout mounted read-only at /opt/researchboost/assets inside the container:
#   models/MiniMax-H3/{model_index.json, transformer/config.json, FL2VA/, ...}
#   data/{train.parquet, test.parquet}
#   pack/pack.json       (optional host-matched preparation pack)

ASSETS_ROOT="${RESEARCHBOOST_ASSETS_ROOT:?set RESEARCHBOOST_ASSETS_ROOT}"
DEST="${ASSETS_ROOT}/minimax_h3_diffusion_nft"
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
MODEL_REPO="MiniMaxAI/MiniMax-H3"
MODEL_REV="${MINIMAX_H3_HF_REV:-12253298adb81e36757eabebb81d2ba1c0cc70cc}"
PYTHON_BIN="${PYTHON_BIN:-python3}"

mkdir -p "${DEST}/models/MiniMax-H3" "${DEST}/data"

echo "[1/3] Downloading public weights ${MODEL_REPO} @ ${MODEL_REV} (T2VA/FL2VA subset; set FULL_MODEL=1 for all 280 files)..."
if [[ ! -f "${DEST}/models/MiniMax-H3/model_index.json" || ! -d "${DEST}/models/MiniMax-H3/FL2VA" ]]; then
  if command -v hf >/dev/null 2>&1; then
    DL_CMD=(hf download)
  elif command -v huggingface-cli >/dev/null 2>&1; then
    DL_CMD=(huggingface-cli download)
  else
    echo "ERROR: install huggingface_hub CLI ('hf' or 'huggingface-cli') to download ${MODEL_REPO}" >&2
    exit 1
  fi
  EXCLUDES=()
  if [[ "${FULL_MODEL:-0}" != "1" ]]; then
    EXCLUDES=(--exclude "Ref2VA/*" "transformer_ref/*" "assets/*")
  fi
  "${DL_CMD[@]}" "${MODEL_REPO}" \
    --revision "${MODEL_REV}" \
    "${EXCLUDES[@]}" \
    --local-dir "${DEST}/models/MiniMax-H3"
else
  echo "  already present under ${DEST}/models/MiniMax-H3"
fi

echo "[2/3] Generating frozen T2VA prompt parquets under ${DEST}/data..."
"${PYTHON_BIN}" "${SCRIPT_DIR}/build_t2va_parquets.py" --output-dir "${DEST}/data"

echo "[3/3] Setting world-readable permissions for unprivileged container user..."
chmod -R a+rX "${DEST}"
echo "Assets ready at ${DEST}"
