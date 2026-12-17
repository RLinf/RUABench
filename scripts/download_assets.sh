#!/usr/bin/env bash
set -euo pipefail

# Download RUABench USD assets from Hugging Face (RLinf/RUABench) without touching .venv-isaac.
# Usage: bash scripts/download_assets.sh [--dir ./assets] [--use-mirror]

TARGET_DIR="./assets"
USE_MIRROR=0

usage() {
  echo "Usage: bash scripts/download_assets.sh [--dir DIR] [--use-mirror]"
  echo "Downloads RLinf/RUABench (asset/**) into DIR (default: ./assets). Set HF_TOKEN if gated."
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    -h|--help) usage; exit 0 ;;
    --dir) [[ $# -ge 2 ]] || { usage >&2; exit 2; }; TARGET_DIR="$2"; shift 2 ;;
    --dir=*) TARGET_DIR="${1#*=}"; shift ;;
    --use-mirror) USE_MIRROR=1; shift ;;
    *) echo "Unknown argument: $1" >&2; usage >&2; exit 2 ;;
  esac
done

export PATH="$HOME/.local/bin:$HOME/.cargo/bin:$PATH"
if [[ "$USE_MIRROR" -eq 1 ]]; then
  export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"
  export UV_DEFAULT_INDEX="${UV_DEFAULT_INDEX:-https://pypi.tuna.tsinghua.edu.cn/simple}"
fi

command -v uvx >/dev/null 2>&1 || curl -LsSf https://astral.sh/uv/install.sh | sh

TARGET_DIR="${TARGET_DIR%/}"
PARENT_DIR="$(dirname -- "$TARGET_DIR")"
BASE_NAME="$(basename -- "$TARGET_DIR")"
mkdir -p "$PARENT_DIR"

if [[ "$BASE_NAME" == "asset" ]]; then
  uvx --from huggingface_hub hf download RLinf/RUABench \
    --repo-type dataset --revision main --include "asset/**" --local-dir "$PARENT_DIR"
else
  # Fixed staging path preserves resume cache across interrupted downloads.
  STAGING="${PARENT_DIR}/.${BASE_NAME}.ruabench-staging"
  mkdir -p "$STAGING"
  uvx --from huggingface_hub hf download RLinf/RUABench \
    --repo-type dataset --revision main --include "asset/**" --local-dir "$STAGING"
  if [[ ! -e "$TARGET_DIR" ]]; then
    mv "$STAGING/asset" "$TARGET_DIR"
  else
    mkdir -p "$TARGET_DIR"
    cp -a "$STAGING/asset/." "$TARGET_DIR/"
  fi
  rm -rf "$STAGING"
fi

cat "$TARGET_DIR/ASSET_VERSION.json"
echo ""
echo "Assets ready: $TARGET_DIR (export RUABENCH_USD_ASSETS=\"$TARGET_DIR\")"
