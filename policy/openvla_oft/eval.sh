#!/usr/bin/env bash
set -euo pipefail
repo=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)
export PYTHONPATH="$repo${PYTHONPATH:+:$PYTHONPATH}"
export CUDA_VISIBLE_DEVICES="${RBENCH_GPU:-0}" CUDA_DEVICE_ORDER=PCI_BUS_ID
export RBENCH_CPU_THREADS="${RBENCH_CPU_THREADS:-4}"
export OMP_NUM_THREADS="$RBENCH_CPU_THREADS" OPENBLAS_NUM_THREADS="$RBENCH_CPU_THREADS" MKL_NUM_THREADS="$RBENCH_CPU_THREADS" PXR_WORK_THREAD_LIMIT="$RBENCH_CPU_THREADS"
# Keep renderer/physics caches separate from other concurrent evaluation jobs.
export RBENCH_KIT_CACHE="${RBENCH_KIT_CACHE:-${XDG_CACHE_HOME:-$HOME/.cache}/rbench/openvla-oft/gpu-${RBENCH_GPU:-0}}"
# Cold RTX shader compilation happens before the episode clock starts.
export RBENCH_COLLECTION_STARTUP_TIMEOUT_S="${RBENCH_COLLECTION_STARTUP_TIMEOUT_S:-900}"
export RBENCH_COLLECTION_STARTED_S="$("${RBENCH_PYTHON:-python}" -c 'import time; print(time.monotonic())')"
cd "$repo"
# Optional site-specific launcher (e.g. an OptiX namespace wrapper), one executable.
launcher=()
if [[ -n "${RBENCH_LAUNCHER:-}" ]]; then launcher+=("$RBENCH_LAUNCHER"); fi
exec "${launcher[@]}" "${RBENCH_PYTHON:-python}" \
 -u -m rbench run --policy-factory policy.openvla_oft.client:create --camera \
 --mode realtime --device cpu --scene warehouse "$@"
