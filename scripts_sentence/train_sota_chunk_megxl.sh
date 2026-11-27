#!/usr/bin/env bash
# SOTA chunk benchmark: MEG-XL on the cross-sentence 10 s chunk manifest.
# Parameterized by env: MEGXL_MODE (linear|finetune), MEG_MODE (real|gaussian_noise).
# EPOCHS/PATIENCE/SEED/BATCH optional overrides.
set -eo pipefail

# Common setup: optional conda activation (see env.sh).
source "$(cd "$(dirname "$0")" && pwd)/env.sh"

MEGXL_MODE="${MEGXL_MODE:-linear}"
MEG_MODE="${MEG_MODE:-real}"
DATASET="${DATASET:-gwilliams}"
EPOCHS="${EPOCHS:-50}"
PATIENCE="${PATIENCE:-10}"
SEED="${SEED:-42}"
BATCH="${BATCH:-}"
LR="${LR:-}"
BACKBONE_LR="${BACKBONE_LR:-}"

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
MEGXL_ROOT="${MEGXL_ROOT:?MEGXL_ROOT must point to your MEG-XL checkout}"
CHECKPOINT="${CHECKPOINT:?CHECKPOINT must point to a meg-xl checkpoint (.ckpt)}"
if [[ "${DATASET}" == "libribrain" ]]; then
  MANIFEST="${MANIFEST:-${ROOT}/data/chunk_libribrain_10s_cs/manifest.json}"
  NOISE_CACHE="${NOISE_CACHE:-${LB_RANDOM_CACHE:-}}"   # only needed for gaussian_noise
  SAVE_DIR="${SAVE_DIR:-${ROOT}/results/sota_chunk/lb_megxl_${MEGXL_MODE}_${MEG_MODE#gaussian_}}"
else
  MANIFEST="${MANIFEST:-${ROOT}/data/chunk_gwilliams_10s_cs/manifest.json}"
  NOISE_CACHE="${NOISE_CACHE:-${GW_RANDOM_CACHE:-}}"
  SAVE_DIR="${SAVE_DIR:-${ROOT}/results/sota_chunk/megxl_${MEGXL_MODE}_${MEG_MODE#gaussian_}}"
fi

cd "${ROOT}"
export PYTHONPATH="${MEGXL_ROOT}:${ROOT}${PYTHONPATH:+:${PYTHONPATH}}"
export HF_HOME="${HF_HOME:-/tmp/sota-chunk-megxl/huggingface}"
export TRITON_CACHE_DIR="${TRITON_CACHE_DIR:-/tmp/sota-chunk-megxl/triton}"
export MPLCONFIGDIR="${MPLCONFIGDIR:-/tmp/sota-chunk-megxl/matplotlib}"
export PYTHONUNBUFFERED=1
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
export TRANSFORMERS_OFFLINE="${TRANSFORMERS_OFFLINE:-1}"
mkdir -p "${HF_HOME}" "${TRITON_CACHE_DIR}" "${MPLCONFIGDIR}"

test -d "${MEGXL_ROOT}" || { echo "Missing MEG-XL root: ${MEGXL_ROOT}" >&2; exit 2; }
test -f "${CHECKPOINT}" || { echo "Missing checkpoint: ${CHECKPOINT}" >&2; exit 2; }
test -f "${MANIFEST}" || { echo "Missing manifest: ${MANIFEST}" >&2; exit 2; }

ARGS=(
  --arch megxl --megxl-mode "${MEGXL_MODE}" --meg-mode "${MEG_MODE}"
  --manifest "${MANIFEST}" --save-dir "${SAVE_DIR}"
  --megxl-root "${MEGXL_ROOT}" --checkpoint "${CHECKPOINT}"
  --epochs "${EPOCHS}" --patience "${PATIENCE}" --seed "${SEED}" --pin-memory
)
if [[ "${MEG_MODE}" == "gaussian_noise" ]]; then
  test -d "${NOISE_CACHE}" || { echo "Missing noise cache: ${NOISE_CACHE}" >&2; exit 2; }
  ARGS+=(--noise-cache "${NOISE_CACHE}")
fi
if [[ -n "${BATCH}" ]]; then
  ARGS+=(--batch-size "${BATCH}")
fi
if [[ -n "${LR}" ]]; then
  ARGS+=(--lr "${LR}")
fi
if [[ -n "${BACKBONE_LR}" ]]; then
  ARGS+=(--megxl-backbone-lr "${BACKBONE_LR}")
fi

exec python -u "${ROOT}/scripts_sentence/train_sota_chunk_ctc.py" "${ARGS[@]}"
