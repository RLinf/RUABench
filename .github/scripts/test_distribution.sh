#!/usr/bin/env bash
# Test the built package outside the checkout so missing package data cannot hide.
set -euo pipefail
root="$(cd "$(dirname "$0")/../.." && pwd -P)"
cd "$root"
case "${1:-}" in
  wheel)   archives=(dist/*.whl); extras="" ;;
  sdist)   archives=(dist/*.tar.gz); extras="" ;;
  extras)  archives=(dist/*.whl); extras="[open-assets,process-acceleration,usd]" ;;
  *) echo "Usage: $0 {wheel|sdist|extras}" >&2; exit 2 ;;
esac
if [[ ${#archives[@]} -ne 1 || ! -f "${archives[0]}" ]]; then
  echo "Build into an empty dist/ first (expected one $1 archive)" >&2
  exit 1
fi
archive="$(python3 -c 'import pathlib,sys; print(pathlib.Path(sys.argv[1]).resolve().as_uri())' "${archives[0]}")"
mkdir -p "$root/outputs/ci"
tmp="$(mktemp -d)"
trap 'rm -rf -- "$tmp"' EXIT
cd "$tmp"
unset PYTHONPATH
uv venv --python 3.11 .venv
export PATH="$tmp/.venv/bin:$PATH"
uv pip install --python .venv/bin/python "ruabench-robotics$extras @ $archive" "pytest>=8,<10"
uv pip check --python .venv/bin/python
if [[ "$1" == extras ]]; then
  python -c 'import mapbox_earcut, numba, shapely, trimesh; from pxr import Usd; print("USD", Usd.GetVersion())'
fi
python -I -m pytest -q -p no:cacheprovider --import-mode=importlib -m "not gpu" "$root/tests/e2e" \
  --junitxml="$root/outputs/ci/$1.xml"
