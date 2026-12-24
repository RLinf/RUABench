#!/usr/bin/env bash
set -euo pipefail

# Minimal uv-based environment installer for RUABench.
# Usage: bash scripts/install.sh <isaac|isaac63|planner|rpent|gr00t> [--use-mirror]

REPO_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)"

PYTORCH_INDEX="https://download.pytorch.org/whl/cu128"
NVIDIA_PYPI="https://pypi.nvidia.com"
TORCH_VER="2.7.0+cu128"
TORCHVISION_VER="0.22.0+cu128"

ISAACLAB_URL="https://github.com/isaac-sim/IsaacLab.git"
ISAACLAB_REF="v2.3.2"
CUROBO_URL="https://github.com/NVlabs/curobo.git"
CUROBO_REF="78fd485fa82d9b9a063fb4985e371814587e666a"
WARP_CU12_WHL="https://github.com/NVIDIA/warp/releases/download/v1.18.0/warp_lang-1.18.0%2Bcu12-py3-none-manylinux_2_28_x86_64.whl"
RPENT_URL="https://github.com/RLinf/RPent.git"
RPENT_REF="a0ce9cba25c2a09ab4f81b9285fe75f8c813f4a7"
NONO_VERSION="0.82.0"
NONO_SHA256="2d81384d9025c7ff9c9e29b8f5e83d39cc6739ba37ba8a0c50fe50ceea4653de"
GROOT_URL="https://github.com/NVIDIA/Isaac-GR00T.git"
GROOT_REF="708617f5716c63fc0a327391492ea2b91977ae90"

usage() {
  cat <<'EOF'
Usage: bash scripts/install.sh <isaac|isaac63|planner|rpent|gr00t> [--use-mirror]

Targets:
  isaac      .venv-isaac   Python 3.11 + PyTorch cu128 + Isaac Sim 5.1.0 + Isaac Lab v2.3.2 + RUABench
  isaac63    .venv-isaac-6.3 Python 3.12 + Isaac Sim 6.3.0 + compatible Isaac Lab v2.3.2 + RUABench
  planner    .venv-planner Python 3.11 + cuRobo + driver-matched warp-lang
  rpent      .venv-rpent   Python 3.11 + RPent[planner] + nono + 5 RUABench adapters (+ --no-deps in .venv-isaac)
  gr00t      .venv-gr00t   Python 3.12 + frozen NVIDIA/Isaac-GR00T + ruabench_repo.pth

Options:
  --use-mirror   Use Tsinghua PyPI mirror and hf-mirror.com (set GITHUB_PREFIX=https://gh-proxy.com/ if GitHub is blocked)
  -h, --help     Show this help message

Environment:
  RUABENCH_GITHUB_PROXY   Proxy URL for Git operations against https://github.com.
EOF
}

ensure_uv() {
  export PATH="$HOME/.local/bin:$HOME/.cargo/bin:$PATH"
  export UV_PYTHON_DOWNLOADS=automatic
  if ! command -v uv >/dev/null 2>&1; then
    curl -LsSf https://astral.sh/uv/install.sh | sh
  fi
}

gh_url() {
  local url="$1"
  local prefix="${GITHUB_PREFIX:-}"
  if [[ -n "$prefix" && "$url" == https://github.com/* ]]; then
    printf '%s/%s\n' "${prefix%/}" "$url"
  else
    printf '%s\n' "$url"
  fi
}

ensure_repo() {
  local dir="$1" url="$2" ref="$3" skip_lfs="${4:-0}"
  local remote_url
  remote_url="$(gh_url "$url")"
  local -a git_env=(env)
  if [[ "$skip_lfs" -eq 1 ]]; then
    git_env+=(GIT_LFS_SKIP_SMUDGE=1)
  fi
  if [[ "$remote_url" == https://github.com/* && -n "${RUABENCH_GITHUB_PROXY:-}" ]]; then
    git_env+=("https_proxy=$RUABENCH_GITHUB_PROXY" "HTTPS_PROXY=$RUABENCH_GITHUB_PROXY")
  fi

  if [[ -d "$dir/.git" ]]; then
    local cur="" stamped=""
    cur="$(git -C "$dir" rev-parse --verify HEAD 2>/dev/null || true)"
    [[ -f "$dir/.git/ruabench-ref" ]] && stamped="$(cat "$dir/.git/ruabench-ref" 2>/dev/null || true)"
    if [[ -n "$cur" && ( "$cur" == "$ref" || "$stamped" == "$ref $cur" ) ]]; then
      return 0
    fi
  else
    mkdir -p "$dir" || return 1
    "${git_env[@]}" git -C "$dir" init -q || return 1
    "${git_env[@]}" git -C "$dir" remote add origin "$remote_url" || return 1
  fi

  "${git_env[@]}" git -C "$dir" remote set-url origin "$remote_url" || return 1
  if "${git_env[@]}" git -C "$dir" fetch --depth 1 origin "$ref"; then
    "${git_env[@]}" git -C "$dir" checkout -q --detach FETCH_HEAD || return 1
  else
    if [[ -f "$dir/.git/shallow" ]]; then
      "${git_env[@]}" git -C "$dir" fetch --unshallow origin || return 1
    else
      "${git_env[@]}" git -C "$dir" fetch origin || return 1
    fi
    "${git_env[@]}" git -C "$dir" checkout -q --detach "$ref" || return 1
  fi
  local sha=""
  sha="$(git -C "$dir" rev-parse --verify HEAD 2>/dev/null)" || return 1
  [[ -n "$sha" ]] || return 1
  printf '%s %s\n' "$ref" "$sha" > "$dir/.git/ruabench-ref" || return 1
}

append_isaac_env() {
  local activate="$1"
  if ! grep -Fq "OMNI_KIT_ACCEPT_EULA" "$activate"; then
    cat >> "$activate" <<'EOF'

# RUABench defaults
export OMNI_KIT_ACCEPT_EULA=YES
export ACCEPT_EULA=Y
export RUABENCH_COMPILER_TMP_ROOT="${RUABENCH_COMPILER_TMP_ROOT:-/tmp/rbc}"
EOF
  fi
}

install_isaac() (
  local venv="${VENV_DIR:-$REPO_ROOT/.venv-isaac}"
  local py="$venv/bin/python"
  [[ -x "$py" ]] || uv venv "$venv" --python 3.11
  if ! "$py" -c 'import sys; sys.exit(sys.version_info[:2] != (3, 11))'; then
    echo "The isaac target requires Python 3.11. Use isaac63 for the Python 3.12 environment." >&2
    return 1
  fi

  local spec_dir
  spec_dir="$(mktemp -d "${TMPDIR:-/tmp}/ruabench-isaac.XXXXXX")"
  trap "rm -rf -- $(printf '%q' "$spec_dir")" EXIT
  cat > "$spec_dir/overrides.txt" <<EOF
torch==${TORCH_VER}
torchvision==${TORCHVISION_VER}
isaacsim[all,extscache]==5.1.0
fastapi==0.115.7
starlette==0.45.3
opencv-python-headless==4.11.0.86
omegaconf==2.3.0
huggingface-hub>=0.25.0,<1.0
numpy==1.26.0
scipy==1.15.3
PyYAML==6.0.2
packaging==23.0
setuptools<81
EOF

  # Keep NumPy 1.26 and packaging 23 compatible without overriding upstream requirements.
  cat > "$spec_dir/constraints.txt" <<'EOF'
h5py==3.14.0
ml-dtypes==0.5.4
pytest==8.4.2
wheel==0.45.1
EOF

  local -a resolution=(--overrides "$spec_dir/overrides.txt" --constraints "$spec_dir/constraints.txt")
  uv pip install --python "$py" \
    --index-strategy unsafe-best-match --extra-index-url "$PYTORCH_INDEX" \
    "${resolution[@]}" "torch==${TORCH_VER}" "torchvision==${TORCHVISION_VER}"

  uv pip install --python "$py" "${resolution[@]}" "setuptools<81" wheel
  uv pip install --python "$py" --no-build-isolation "flatdict==4.0.1"

  UV_LINK_MODE=copy uv pip install --python "$py" \
    --index-strategy unsafe-best-match --extra-index-url "$PYTORCH_INDEX" --extra-index-url "$NVIDIA_PYPI" \
    "${resolution[@]}" "isaacsim[all,extscache]==5.1.0"

  local isaaclab="${RUABENCH_ISAACLAB_PATH:-$venv/src/IsaacLab}"
  [[ -n "${RUABENCH_ISAACLAB_PATH:-}" ]] || ensure_repo "$isaaclab" "$ISAACLAB_URL" "$ISAACLAB_REF"

  UV_LINK_MODE=copy uv pip install --python "$py" --no-build-isolation \
    --index-strategy unsafe-best-match --extra-index-url "$PYTORCH_INDEX" --extra-index-url "$NVIDIA_PYPI" \
    "${resolution[@]}" \
    h5py -e "$isaaclab/source/isaaclab" -e "$isaaclab/source/isaaclab_assets" -e "$isaaclab/source/isaaclab_tasks"

  uv pip install --python "$py" \
    --index-strategy unsafe-best-match --extra-index-url "$PYTORCH_INDEX" --extra-index-url "$NVIDIA_PYPI" \
    "${resolution[@]}" -e "$REPO_ROOT"

  append_isaac_env "$venv/bin/activate"
  OMNI_KIT_ACCEPT_EULA=YES ACCEPT_EULA=Y "$py" -c '
import torch, numpy, cv2, imageio_ffmpeg, isaacsim, isaaclab, ruabench
import h5py, ml_dtypes, onnx
print("Runtime imports passed", torch.__version__, "cuda=", torch.cuda.is_available(), "numpy=", numpy.__version__)
'
  if ! "$py" -m ruabench.core.native.build; then
    echo "Warning: optional C++ extensions were not built; runtime will fall back to pure Python." >&2
  fi
  # Report all conflicts, including the upstream Isaac Lab / FastAPI Starlette mismatch.
  local check_status=0
  uv pip check --python "$py" || check_status=$?
  if [[ "$check_status" -eq 1 ]]; then
    echo "Warning: dependency conflicts remain. Review the uv pip check output above." >&2
  elif [[ "$check_status" -ne 0 ]]; then
    return "$check_status"
  fi
  echo "Activate with: source $venv/bin/activate"
)

install_isaac63() (
  local venv="${VENV_DIR:-$REPO_ROOT/.venv-isaac-6.3}"
  local py="$venv/bin/python"
  [[ -x "$py" ]] || uv venv "$venv" --python 3.12
  if ! "$py" -c 'import sys; sys.exit(sys.version_info[:2] != (3, 12))'; then
    echo "The isaac63 target requires Python 3.12." >&2
    return 1
  fi

  local isaaclab="$venv/src/IsaacLab-2.3.2"
  local compat_patch="$REPO_ROOT/scripts/isaaclab-isaacsim63.patch"
  ensure_repo "$isaaclab" "$ISAACLAB_URL" "$ISAACLAB_REF"
  if ! git -C "$isaaclab" apply --reverse --check "$compat_patch" 2>/dev/null; then
    git -C "$isaaclab" apply "$compat_patch"
  fi

  uv pip install --python "$py" 'setuptools>=77,<81' wheel toml
  UV_LINK_MODE=copy uv pip install --python "$py" --no-build-isolation \
    --index-strategy unsafe-best-match --extra-index-url "$NVIDIA_PYPI" \
    'isaacsim[all,extscache]==6.3.0' 'torch==2.11.0' 'torchvision==0.26.0' h5py \
    -e "$isaaclab/source/isaaclab" -e "$isaaclab/source/isaaclab_assets" \
    -e "$isaaclab/source/isaaclab_tasks" -e "$REPO_ROOT"

  append_isaac_env "$venv/bin/activate"
  OMNI_KIT_ACCEPT_EULA=YES ACCEPT_EULA=Y "$py" -c \
    'import cv2, h5py, isaaclab, isaacsim, numpy, ruabench, torch; print("Runtime imports passed; CUDA available:", torch.cuda.is_available())'
  if ! "$py" -m ruabench.core.native.build; then
    echo "Warning: optional C++ extensions were not built; runtime will fall back to pure Python." >&2
  fi
  uv pip check --python "$py"
  echo "Activate with: source $venv/bin/activate"
)

install_planner() {
  local venv="${VENV_DIR:-$REPO_ROOT/.venv-planner}"
  local py="$venv/bin/python"
  [[ -x "$py" ]] || uv venv "$venv" --python 3.11

  uv pip install --python "$py" \
    --index-strategy unsafe-best-match --extra-index-url "$PYTORCH_INDEX" \
    "torch==${TORCH_VER}" "setuptools<81" setuptools_scm wheel omegaconf "cuda-toolkit[nvcc]==12.9.*"

  local curobo="${RUABENCH_CUROBO_PATH:-$venv/src/curobo}"
  [[ -n "${RUABENCH_CUROBO_PATH:-}" ]] || ensure_repo "$curobo" "$CUROBO_URL" "$CUROBO_REF"

  uv pip install --python "$py" --no-build-isolation \
    --index-strategy unsafe-best-match --extra-index-url "$PYTORCH_INDEX" \
    -e "${curobo}[cu12]"

  local cuda_major=""
  cuda_major="$(nvidia-smi 2>/dev/null | sed -nE 's/.*CUDA Version:[[:space:]]*([0-9]+)\..*/\1/p' | head -n 1 || true)"
  if [[ "$cuda_major" == "12" ]]; then
    uv pip install --python "$py" --force-reinstall --no-deps "$(gh_url "$WARP_CU12_WHL")"
  fi
  echo "Done. Pass: --planner-python $py"
}

install_nono() (
  local venv="$1"
  if [[ "$(uname -s)" != Linux || "$(uname -m)" != x86_64 ]]; then
    echo "The bundled nono installer requires Linux x86_64." >&2
    exit 1
  fi
  "$venv/bin/python" - <<'PY'
import ctypes

try:
    ctypes.CDLL("libseccomp.so.2")
except OSError as exc:
    raise SystemExit("PyRUA requires libseccomp.so.2; install libseccomp2 on Ubuntu/Debian.") from exc
PY
  if [[ -x "$venv/bin/nono" && "$("$venv/bin/nono" --version)" == "nono $NONO_VERSION" ]]; then
    exit 0
  fi
  local tmp
  tmp="$(mktemp -d "${TMPDIR:-/tmp}/ruabench-nono.XXXXXX")"
  trap 'rm -rf -- "$tmp"' EXIT
  local archive="nono-v${NONO_VERSION}-x86_64-unknown-linux-musl.tar.gz"
  curl -fL --retry 3 -o "$tmp/nono.tgz" \
    "$(gh_url "https://github.com/nolabs-ai/nono/releases/download/v${NONO_VERSION}/${archive}")"
  printf '%s  %s\n' "$NONO_SHA256" "$tmp/nono.tgz" | sha256sum -c -
  tar -xzf "$tmp/nono.tgz" -C "$tmp" nono
  install -m 755 "$tmp/nono" "$venv/bin/nono"
)

install_rpent() {
  local venv="${VENV_DIR:-$REPO_ROOT/.venv-rpent}"
  local py="$venv/bin/python"
  [[ -x "$py" ]] || uv venv "$venv" --python 3.11
  install_nono "$venv"

  local rpent="${RPENT_PATH:-$venv/src/RPent}"
  [[ -n "${RPENT_PATH:-}" ]] || ensure_repo "$rpent" "$RPENT_URL" "$RPENT_REF"

  "$py" "$REPO_ROOT/policy/agent/rpent/install.py" "$rpent"
  uv pip install --python "$py" --prerelease=allow --link-mode copy --reinstall-package numpy \
    --index-strategy unsafe-best-match --extra-index-url "https://pypi.org/simple" \
    -e "${rpent}[planner]" -e "$REPO_ROOT"

  PATH="$venv/bin:$PATH" "$py" - <<'PY'
from pathlib import Path
from tempfile import TemporaryDirectory

from rpent.code_policy.runtime import CodeSession

with TemporaryDirectory(prefix="ruabench-pyrua-") as root:
    session = CodeSession(tools=[], dispatch=lambda name, args: {}, workspace=Path(root))
    try:
        result = session.execute("import numpy as np\nassert int(np.arange(3).sum()) == 3", timeout_s=15)
        if result["exception"]:
            raise SystemExit(f"PyRUA worker check failed: {result['exception']['message']}")
    finally:
        session.close()
print("PyRUA worker and NumPy check passed")
PY

  if [[ -x "$REPO_ROOT/.venv-isaac/bin/python" ]]; then
    uv pip install --python "$REPO_ROOT/.venv-isaac/bin/python" --no-deps -e "$rpent"
  fi
  echo "Done. Activate with: source $venv/bin/activate"
}

install_gr00t() {
  local venv="${VENV_DIR:-$REPO_ROOT/.venv-gr00t}"
  local py="$venv/bin/python"
  [[ -x "$py" ]] || uv venv "$venv" --python 3.12

  local groot="${GR00T_SOURCE:-$venv/src/Gr00t}"
  [[ -n "${GR00T_SOURCE:-}" ]] || ensure_repo "$groot" "$GROOT_URL" "$GROOT_REF" 1

  (cd -- "$groot" && UV_PROJECT_ENVIRONMENT="$venv" uv sync --frozen --python 3.12)
  "$py" -c "import cv2" >/dev/null 2>&1 || uv pip install --python "$py" --no-deps "opencv-python-headless==4.11.0.86"

  local site_packages
  site_packages="$("$py" -c 'import sysconfig; print(sysconfig.get_path("purelib"))')"
  printf '%s\n' "$REPO_ROOT" > "$site_packages/ruabench_repo.pth"
  echo "Done. Export: GR00T_SOURCE=$groot GR00T_PYTHON=$py"
}

main() {
  local target="" use_mirror=0
  for arg in "$@"; do
    case "$arg" in
      -h|--help) usage; exit 0 ;;
      --use-mirror) use_mirror=1 ;;
      isaac|isaac63|planner|rpent|gr00t)
        [[ -z "$target" ]] || { echo "Unexpected extra target: $arg" >&2; usage >&2; exit 2; }
        target="$arg"
        ;;
      *) echo "Unknown argument: $arg" >&2; usage >&2; exit 2 ;;
    esac
  done
  [[ -n "$target" ]] || { usage >&2; exit 2; }

  if [[ "$use_mirror" -eq 1 ]]; then
    export UV_DEFAULT_INDEX="${UV_DEFAULT_INDEX:-https://pypi.tuna.tsinghua.edu.cn/simple}"
    export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"
  fi

  ensure_uv
  "install_${target}"
}

if [[ "${BASH_SOURCE[0]}" == "$0" ]]; then
  main "$@"
fi
