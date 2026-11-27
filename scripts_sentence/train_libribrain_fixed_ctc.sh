#!/usr/bin/env bash
# LibriBrain FIXED-cache run on the full 306-channel manifest
# (a second export pass of export_libribrain_sentence_manifest.py with
#  --out-root .../libribrain_sentence_real_replay_fixed --out-manifest
#  data/sentence_libribrain/manifest_real_replay_fixed.json).
# e300 / patience 300.
set -eo pipefail

export EPOCHS="${EPOCHS:-300}"
export PATIENCE="${PATIENCE:-300}"
export MANIFEST="${MANIFEST:-$(cd "$(dirname "$0")/.." && pwd)/data/sentence_libribrain/manifest_real_replay_fixed.json}"
export SAVE_DIR="${SAVE_DIR:-$(cd "$(dirname "$0")/.." && pwd)/results/sentence_libribrain_qformer_dense_abs_fixed_e300_full/real}"

exec bash "$(dirname "$0")/train_libribrain_conv_qformer_dense_ctc.sh"
