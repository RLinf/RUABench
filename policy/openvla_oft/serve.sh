#!/usr/bin/env bash
set -euo pipefail
repo=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)
: "${OFT_SOURCE:?Set OFT_SOURCE to the patched Iron-Wph/openvla-oft checkout}"
: "${OFT_BASE:?Set OFT_BASE to the local openvla-7b directory}"
: "${OFT_CHECKPOINT:?Set OFT_CHECKPOINT to the local openvla-oft/110000 directory}"
export PYTHONPATH="$OFT_SOURCE:$repo${PYTHONPATH:+:$PYTHONPATH}"
export CUDA_VISIBLE_DEVICES="${OFT_GPU:-0}" CUDA_DEVICE_ORDER=PCI_BUS_ID
export OPENVLA_ROBOT_PLATFORM=RBENCH
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
export TF_NUM_INTEROP_THREADS=2 TF_NUM_INTRAOP_THREADS=4 TF_CPP_MIN_LOG_LEVEL=2
exec "${OFT_PYTHON:-python}" -u "$repo/policy/openvla_oft/server.py" \
  --base "$OFT_BASE" --checkpoint "$OFT_CHECKPOINT" "$@"
