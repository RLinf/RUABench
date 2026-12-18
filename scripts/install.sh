#!/usr/bin/env bash
set -euo pipefail

# Minimal uv-based environment installer for RUABench.
# Usage: bash scripts/install.sh <isaac|planner|agent|gr00t> [--use-mirror]

REPO_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)"

PYTORCH_INDEX="https://download.pytorch.org/whl/cu128"
NVIDIA_PYPI="https://pypi.nvidia.com"
TORCH_VER="2.7.0+cu128"
TORCHVISION_VER="0.22.0+cu128"

ISAACLAB_URL="https://github.com/isaac-sim/IsaacLab.git"
ISAACLAB_REF="v2.3.2"
ISAACLAB_SHA256="121e70fb03c4689d227b176e784b69c0e498a485bee86024de5c5327b784174a"
CUROBO_URL="https://github.com/NVlabs/curobo.git"
CUROBO_UNTIL="2026-09-10T17:21:47Z"
CUROBO_SHA256="5fd7af1cc3c1e6daf86ba68f0294bde2c6a1607972c6b4168fd96aaf1fdf1c0f"
WARP_CU12_WHL="https://github.com/NVIDIA/warp/releases/download/v1.18.0/warp_lang-1.18.0%2Bcu12-py3-none-manylinux_2_28_x86_64.whl"
# The agent adapter uses the planner extra from this review snapshot.
AGENT_REF="refs/pull/371/head"
AGENT_UNTIL="2026-11-30T13:31:22Z"
# The GR00T server requires a customized upstream fork. Resolve its stable GitHub ID.
GROOT_ID="1469651281"
GROOT_UNTIL="2026-11-24T04:45:21Z"
GROOT_SHA256="515dc6b91d4846cc3d46d5b2fff8023b3d16e4f2ccd823cb31b3a30b68957a9a"

usage() {
  cat <<'EOF'
Usage: bash scripts/install.sh <isaac|planner|agent|gr00t> [--use-mirror]

Targets:
  isaac      .venv-isaac   Python 3.11 + PyTorch cu128 + Isaac Sim 5.1.0 + Isaac Lab v2.3.2 + RUABench
  planner    .venv-planner Python 3.11 + cuRobo + driver-matched warp-lang
  agent      .venv-agent   Python 3.11 + planner extras + five RUABench adapters
  gr00t      .venv-gr00t   Python 3.12 + GR00T with frozen dependencies

Options:
  --use-mirror   Use Tsinghua PyPI mirror and hf-mirror.com (set GITHUB_PREFIX=https://gh-proxy.com/ if GitHub is blocked)
  -h, --help     Show this help message

Install planner before agent for motion planning.
To reuse matching Git checkouts, set RUABENCH_ISAACLAB_PATH, RUABENCH_CUROBO_PATH,
RUABENCH_AGENT_PATH or GR00T_SOURCE. Each checkout must match its source fingerprint.
For GitHub API rate limits when resolving the GR00T fork, set GH_TOKEN.
EOF
}

ensure_uv() {
  export PATH="$HOME/.local/bin:$HOME/.cargo/bin:$PATH"
  export UV_PYTHON_DOWNLOADS=automatic
  if [[ -z "$(command -v uv)" ]]; then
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

github_url() {
  "$1" - "$2" <<'PY'
import json
import os
import sys
from urllib.request import Request, urlopen

request = Request(f"https://api.github.com/repositories/{sys.argv[1]}")
if token := os.getenv("GH_TOKEN") or os.getenv("GITHUB_TOKEN"):
    request.add_unredirected_header("Authorization", f"Bearer {token}")
try:
    with urlopen(request, timeout=30) as response:
        print("https://github.com/" + json.load(response)["full_name"] + ".git")
except OSError as exc:
    sys.exit(f"Cannot resolve GR00T ({exc}). Set GH_TOKEN for API limits or use GR00T_SOURCE.")
PY
}

# Select a snapshot by release tag or UTC cutoff. Verify the complete tree before checkout.
ensure_repo() (
  local dir="$1" url="$2" digest="$3" ref="$4" until="${5:-}"
  local tmp revision actual
  if [[ -e "$dir/.git" ]]; then
    actual="$(git -C "$dir" ls-tree -r -z HEAD | sha256sum)"
    if [[ "${actual%% *}" != "$digest" ]] || ! git -C "$dir" diff --quiet HEAD --; then
      echo "Source mismatch in $dir. Use a clean matching checkout or a new directory." >&2
      return 1
    fi
    return 0
  fi
  [[ ! -e "$dir" ]] || { echo "Will not overwrite $dir" >&2; return 1; }

  mkdir -p "$(dirname "$dir")"
  tmp="$(mktemp -d "$dir.XXXXXX")"
  trap 'rm -rf -- "$tmp"' EXIT
  git -C "$tmp" init -q
  git -C "$tmp" remote add origin "$(gh_url "$url")"
  if [[ -n "$until" ]]; then
    git -C "$tmp" fetch -q --filter=blob:none origin "$ref"
    revision="$(git -C "$tmp" rev-list -1 --until="$until" FETCH_HEAD)"
  else
    git -C "$tmp" fetch -q --depth=1 origin "$ref"
    revision=FETCH_HEAD
  fi
  [[ -n "$revision" ]] || { echo "No matching source snapshot" >&2; return 1; }
  actual="$(git -C "$tmp" ls-tree -r -z "$revision" | sha256sum)"
  [[ "${actual%% *}" == "$digest" ]] || { echo "Source fingerprint mismatch for $dir" >&2; return 1; }
  git -C "$tmp" checkout -q --detach "$revision"
  mv -T -- "$tmp" "$dir"
)

append_isaac_env() {
  local activate="$1"
  if ! grep -Fq "OMNI_KIT_ACCEPT_EULA" "$activate"; then
    cat >> "$activate" <<'EOF'

# RUABench defaults
export OMNI_KIT_ACCEPT_EULA=YES
export ACCEPT_EULA=Y
EOF
  fi
}

install_isaac() (
  local venv="${VENV_DIR:-$REPO_ROOT/.venv-isaac}"
  local py="$venv/bin/python"
  [[ -x "$py" ]] || uv venv "$venv" --python 3.11

  local spec_dir
  spec_dir="$(mktemp -d)"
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
  ensure_repo "$isaaclab" "$ISAACLAB_URL" "$ISAACLAB_SHA256" "$ISAACLAB_REF"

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

install_planner() {
  local venv="${VENV_DIR:-$REPO_ROOT/.venv-planner}"
  local py="$venv/bin/python"
  [[ -x "$py" ]] || uv venv "$venv" --python 3.11

  uv pip install --python "$py" \
    --index-strategy unsafe-best-match --extra-index-url "$PYTORCH_INDEX" \
    "torch==${TORCH_VER}" "setuptools<81" setuptools_scm wheel omegaconf "cuda-toolkit[nvcc]==12.9.*"

  local curobo="${RUABENCH_CUROBO_PATH:-$venv/src/curobo}"
  ensure_repo "$curobo" "$CUROBO_URL" "$CUROBO_SHA256" main "$CUROBO_UNTIL"

  uv pip install --python "$py" --no-build-isolation \
    --index-strategy unsafe-best-match --extra-index-url "$PYTORCH_INDEX" \
    -e "${curobo}[cu12]"

  local cuda_major=""
  cuda_major="$(nvidia-smi 2>&1 | sed -nE 's/.*CUDA Version:[[:space:]]*([0-9]+)\..*/\1/p' | head -n 1 || true)"
  if [[ "$cuda_major" == "12" ]]; then
    uv pip install --python "$py" --force-reinstall --no-deps "$(gh_url "$WARP_CU12_WHL")"
  fi
  echo "Done. Pass: --planner-python $py"
}

agent_installer() {
  local -a adapters=("$REPO_ROOT/policy/agent"/*/install.py)
  if [[ ${#adapters[@]} -ne 1 || ! -f "${adapters[0]}" ]]; then
    echo "Expected one robot adapter installer under policy/agent." >&2
    return 1
  fi
  printf '%s\n' "${adapters[0]}"
}

install_agent() {
  local venv="${VENV_DIR:-$REPO_ROOT/.venv-agent}"
  local py="$venv/bin/python"
  [[ -x "$py" ]] || uv venv "$venv" --python 3.11

  local adapter package path_var agent digest
  adapter="$(agent_installer)"
  package="$(basename "$(dirname "$adapter")")"
  path_var="$(printf '%s_PATH' "$package" | tr '[:lower:]' '[:upper:]')"
  agent="${RUABENCH_AGENT_PATH:-${!path_var:-$venv/src/agent}}"
  if [[ ! -e "$agent" ]]; then
    digest="$("$py" "$adapter" --fingerprint)"
    ensure_repo "$agent" "https://github.com/RLinf/$package.git" "$digest" "$AGENT_REF" "$AGENT_UNTIL"
  fi

  "$py" "$adapter" "$agent"
  uv pip install --python "$py" --prerelease=allow \
    --index-strategy unsafe-best-match --extra-index-url "https://pypi.org/simple" \
    -e "${agent}[planner]" -e "$REPO_ROOT"

  if [[ -x "$REPO_ROOT/.venv-isaac/bin/python" ]]; then
    uv pip install --python "$REPO_ROOT/.venv-isaac/bin/python" --no-deps -e "$agent"
  fi
  echo "Done. Activate with: source $venv/bin/activate"
}

install_gr00t() {
  local venv="${VENV_DIR:-$REPO_ROOT/.venv-gr00t}"
  local py="$venv/bin/python"
  [[ -x "$py" ]] || uv venv "$venv" --python 3.12

  local groot="${GR00T_SOURCE:-$venv/src/Gr00t}"
  local url=""
  if [[ ! -e "$groot" ]]; then
    url="$(github_url "$py" "$GROOT_ID")"
  fi
  GIT_LFS_SKIP_SMUDGE=1 ensure_repo "$groot" "$url" "$GROOT_SHA256" main "$GROOT_UNTIL"

  (cd -- "$groot" && UV_PROJECT_ENVIRONMENT="$venv" uv sync --frozen --python 3.12)
  if ! "$py" -c 'import cv2'; then
    uv pip install --python "$py" --no-deps "opencv-python-headless==4.11.0.86"
  fi

  local site_packages
  site_packages="$("$py" -c 'import sysconfig; print(sysconfig.get_path("purelib"))')"
  printf '%s\n' "$REPO_ROOT" > "$site_packages/ruabench_repo.pth"
  echo "Done. Export: GR00T_SOURCE=$groot GR00T_PYTHON=$py"
}

main() {
  local target="" use_mirror=0 adapter
  for arg in "$@"; do
    case "$arg" in
      -h|--help) usage; exit 0 ;;
      --use-mirror) use_mirror=1 ;;
      isaac|planner|agent|gr00t)
        [[ -z "$target" ]] || { echo "Unexpected extra target: $arg" >&2; usage >&2; exit 2; }
        target="$arg"
        ;;
      *)
        # Accept the adapter package name for existing installation commands.
        adapter="$(agent_installer)"
        if [[ -z "$target" && "$arg" == "$(basename "$(dirname "$adapter")")" ]]; then
          target=agent
        else
          echo "Unknown argument: $arg" >&2; usage >&2; exit 2
        fi
        ;;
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
