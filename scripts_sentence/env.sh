#!/usr/bin/env bash
# Shared worker setup, sourced by every train_*.sh in this directory.
# Public edition: optional conda activation only — activate your environment
# first, or export CONDA_ENV before running a worker. Data roots are plain
# environment variables (GW_*, LB_*, MEGXL_*) — see README.
set -eo pipefail

if [[ -n "${CONDA_ENV:-}" ]] && command -v conda >/dev/null 2>&1; then
  conda activate "${CONDA_ENV}"
fi
