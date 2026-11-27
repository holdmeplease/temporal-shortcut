# Conv-Transformer (no Q-Former) CTC on Gwilliams, same cache/matrix knobs as the
# Q-Former experiments: MEG_MODE (real | gaussian_noise_recording) x POSITION
# (learned_absolute | clipped_relative_bias | none).
set -eo pipefail

source "$(cd "$(dirname "$0")" && pwd)/env.sh"

MEG_MODE="${MEG_MODE:-real}"
EPOCHS="${EPOCHS:-100}"
PATIENCE="${PATIENCE:-100}"
SEED=13
BATCH_SIZE="${BATCH_SIZE:-256}"
LR=1.5e-4
WEIGHT_DECAY=0.1
POSITION="${POSITION:-learned_absolute}"   # learned_absolute | clipped_relative_bias | none

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
MANIFEST="${MANIFEST:-${ROOT}/data/sentence_gwilliams/manifest_recording_noise.json}"
SENSOR_CACHE="${SENSOR_CACHE:-${ROOT}/data/cache/gwilliams_100hz}"
case "${POSITION}" in
  learned_absolute) POSITION_DIR=abs ;;
  clipped_relative_bias) POSITION_DIR=relpos ;;
  none) POSITION_DIR=nopos ;;
  *) echo "POSITION must be learned_absolute, clipped_relative_bias or none" >&2; exit 2 ;;
esac
SAVE_DIR="${SAVE_DIR:-${ROOT}/results/sentence_conv_${POSITION_DIR}/${MEG_MODE}}"

cd "${ROOT}"
export PYTHONPATH="${ROOT}${PYTHONPATH:+:${PYTHONPATH}}"
export HF_HOME="${HF_HOME:-/tmp/conv-abs-gauss/huggingface}"
export TRITON_CACHE_DIR="${TRITON_CACHE_DIR:-/tmp/conv-abs-gauss/triton}"
export MPLCONFIGDIR="${MPLCONFIGDIR:-/tmp/conv-abs-gauss/matplotlib}"
export PYTHONUNBUFFERED=1
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
export TRANSFORMERS_OFFLINE="${TRANSFORMERS_OFFLINE:-1}"
mkdir -p "${HF_HOME}" "${TRITON_CACHE_DIR}" "${MPLCONFIGDIR}"

test -f "${MANIFEST}" || { echo "Missing manifest: ${MANIFEST}" >&2; exit 2; }
test -d "${SENSOR_CACHE}" || { echo "Missing sensor cache: ${SENSOR_CACHE}" >&2; exit 2; }

exec python -u "${ROOT}/scripts_sentence/train_conv_transformer_sentence_ctc.py" \
  --arch conv \
  --position-mode "${POSITION}" \
  --precision bf16 \
  --ctc-blank-bias -2 \
  --max-time-steps 1238 \
  --keep-train-subjects 0 \
  --train-workers 12 \
  --eval-workers 6 \
  --prefetch-factor 4 \
  --pin-memory \
  --manifest "${MANIFEST}" \
  --meg-mode "${MEG_MODE}" \
  --save-dir "${SAVE_DIR}" \
  --lr "${LR}" \
  --weight-decay "${WEIGHT_DECAY}" \
  --batch-size "${BATCH_SIZE}" \
  --epochs "${EPOCHS}" \
  --patience "${PATIENCE}" \
  --seed "${SEED}"
