#!/usr/bin/env bash
set -euo pipefail
repo=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)
export PYTHONPATH="$repo${PYTHONPATH:+:$PYTHONPATH}"
export CUDA_VISIBLE_DEVICES="${RBENCH_GPU:-0}" CUDA_DEVICE_ORDER=PCI_BUS_ID
export RBENCH_CPU_THREADS="${RBENCH_CPU_THREADS:-4}"
export OMP_NUM_THREADS="$RBENCH_CPU_THREADS" OPENBLAS_NUM_THREADS="$RBENCH_CPU_THREADS"
export MKL_NUM_THREADS="$RBENCH_CPU_THREADS" PXR_WORK_THREAD_LIMIT="$RBENCH_CPU_THREADS"
export RBENCH_KIT_CACHE="${RBENCH_KIT_CACHE:-${XDG_CACHE_HOME:-$HOME/.cache}/rbench/gr00t/gpu-${RBENCH_GPU:-0}}"
export RBENCH_COLLECTION_STARTUP_TIMEOUT_S="${RBENCH_COLLECTION_STARTUP_TIMEOUT_S:-900}"
python="${RBENCH_PYTHON:-python}"
export RBENCH_COLLECTION_STARTED_S
RBENCH_COLLECTION_STARTED_S=$("$python" -c 'import time; print(time.monotonic())')
cd "$repo"
launcher=()
if [[ -n "${RBENCH_LAUNCHER:-}" ]]; then launcher+=("$RBENCH_LAUNCHER"); fi
default_mode=(--mode realtime)
for arg in "$@"; do
    case "$arg" in --mode|--mode=*) default_mode=(); break ;; esac
done
# Each released action targets 50 ms of simulation time.
command=("$python" -u -m rbench run --device cpu --scene warehouse "${default_mode[@]}" "$@"
    --policy-factory policy.gr00t.client:create --camera --control-hz 20 --camera-hz 20)
printf 'GR00T native command' >&2
printf ' %q' "${command[@]}" >&2
printf '\n' >&2
exec "${launcher[@]}" "${command[@]}"
