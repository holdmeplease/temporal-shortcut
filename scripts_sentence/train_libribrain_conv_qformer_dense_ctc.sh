#!/usr/bin/env bash
# LibriBrain (32 subjects, Sherlock1, 306ch) sentence CTC: conv-Transformer + QFormer
# multitoken + dense CLIP, cross-subject split, canonical_stimulus replay cache.
# Mirrors train_gwilliams_qformer_dense_ctc.sh settings for a comparable cross-subject baseline.
# Training goes through scripts_sentence/train_conv_transformer_sentence_ctc.py, which
# serves BOTH the Gwilliams and LibriBrain sentence benchmarks via the same dataset
# class (src_sentence/dataset.py) and manifest/cache layout.
set -eo pipefail

source "$(cd "$(dirname "$0")" && pwd)/env.sh"

MEG_MODE="${MEG_MODE:-real}"
POSITION="${POSITION:-learned_absolute}"   # learned_absolute | clipped_relative_bias | none
CLIP_WEIGHT="${CLIP_WEIGHT:-1}"
EPOCHS="${EPOCHS:-100}"
PATIENCE="${PATIENCE:-100}"
SEED=13
BATCH_SIZE="${BATCH_SIZE:-256}"
LR=1.5e-4
WEIGHT_DECAY=0.1
MAX_TIME="${MAX_TIME:-1250}"               # LibriBrain replay global maxlen = 1250 frames

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
MANIFEST="${MANIFEST:-${ROOT}/data/sentence_libribrain/manifest_real_replay.json}"
case "${POSITION}" in
  learned_absolute) POSITION_DIR=abs ;;
  clipped_relative_bias) POSITION_DIR=relpos ;;
  none) POSITION_DIR=nopos ;;
  *) echo "POSITION must be learned_absolute, clipped_relative_bias or none" >&2; exit 2 ;;
esac
SAVE_DIR="${SAVE_DIR:-${ROOT}/results/sentence_libribrain_qformer_dense_${POSITION_DIR}/${MEG_MODE}}"

cd "${ROOT}"
export PYTHONPATH="${ROOT}${PYTHONPATH:+:${PYTHONPATH}}"
export HF_HOME="${HF_HOME:-/tmp/libribrain-qformer-${POSITION_DIR}/huggingface}"
export TRITON_CACHE_DIR="${TRITON_CACHE_DIR:-/tmp/libribrain-qformer-${POSITION_DIR}/triton}"
export MPLCONFIGDIR="${MPLCONFIGDIR:-/tmp/libribrain-qformer-${POSITION_DIR}/matplotlib}"
export PYTHONUNBUFFERED=1
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
export TRANSFORMERS_OFFLINE="${TRANSFORMERS_OFFLINE:-1}"
mkdir -p "${HF_HOME}" "${TRITON_CACHE_DIR}" "${MPLCONFIGDIR}"

test -f "${MANIFEST}" || { echo "Missing manifest: ${MANIFEST}" >&2; exit 2; }
# cache must be reachable from this machine
LB_CACHE="$(/usr/bin/env python - "${MANIFEST}" <<'PY'
import json, sys
m = json.loads(open(sys.argv[1]).read())
print(m["splits"]["train"]["caches"]["real"])
PY
)"
test -d "${LB_CACHE}" || { echo "Missing cache dir: ${LB_CACHE}" >&2; exit 2; }

exec python -u "${ROOT}/scripts_sentence/train_conv_transformer_sentence_ctc.py" \
  --arch conv_qformer \
  --position-mode "${POSITION}" \
  --precision bf16 \
  --ctc-blank-bias -2 \
  --dense-clip-weight "${CLIP_WEIGHT}" \
  --dense-clip-chunk-size 8 \
  --max-time-steps "${MAX_TIME}" \
  --keep-train-subjects 0 \
  --train-workers 12 \
  --eval-workers 6 \
  --prefetch-factor 4 \
  --pin-memory \
  --manifest "${MANIFEST}" \
  --meg-mode "${MEG_MODE}" \
  $(if [[ -n "${INIT_FROM:-}" ]]; then echo "--init-from ${INIT_FROM}"; fi) \
  $(if [[ -n "${CHANNEL_SUBSET:-}" ]]; then echo "--channel-subset ${CHANNEL_SUBSET}"; fi) \
  --save-dir "${SAVE_DIR}" \
  --lr "${LR}" \
  --weight-decay "${WEIGHT_DECAY}" \
  --batch-size "${BATCH_SIZE}" \
  --epochs "${EPOCHS}" \
  --patience "${PATIENCE}" \
  --seed "${SEED}"
