#!/usr/bin/env bash
set -euo pipefail
repo=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../.." && pwd)
: "${GR00T_CHECKPOINT:?Set GR00T_CHECKPOINT to the local gr00t-n1.7/50000 directory}"
export PYTHONPATH="$repo${GR00T_SOURCE:+:$GR00T_SOURCE}${PYTHONPATH:+:$PYTHONPATH}"
export CUDA_VISIBLE_DEVICES="${GR00T_GPU:-0}" CUDA_DEVICE_ORDER=PCI_BUS_ID
exec "${GR00T_PYTHON:-python}" -u -m policy.vla.gr00t.server --checkpoint "$GR00T_CHECKPOINT" "$@"
