# RUABench checks

Pull requests and pushes to `main` run on a GitHub-hosted Linux CPU runner.
The Actions summary links to the PR author's exact README revision in both
languages. The build SHA can differ because GitHub tests a PR merge commit.
The artifact contains the wheel, source distribution and available JUnit XML
reports. The workflow does not publish packages or deploy a site.

## Reproduce the CPU checks

From the repository root, use Python 3.11 and uv. Start with an empty
`dist/` directory so that a previous package cannot mask a failed build.

```bash
uvx ruff@0.17.8 check .
uvx ruff@0.17.8 format --check .
python3 .github/scripts/check_readmes.py
uv build --python 3.11
bash .github/scripts/test_distribution.sh wheel
bash .github/scripts/test_distribution.sh sdist
bash .github/scripts/test_distribution.sh extras
```

Each run installs one package in a fresh temporary environment, checks its
dependencies and runs the tests outside the source tree. The extras run also
imports USD, Numba and the geometry libraries. Reports go to `outputs/ci/`.
The README check validates local images, language links, theme pairs and
the format of pinned RLinf/misc image URLs. It never requests PR-supplied
URLs. Verify the hosted files separately before switching image sources.

## Manually check a reviewed commit on a GPU

Use an isolated, clean checkout on an allocated GPU machine. Check the
full commit ID against the revision you reviewed before running its code.
Follow the root README to install the Isaac environment and obtain the USD
asset bundle. Activate that environment and set the example values below
to your allocation, asset directory and reviewed SHA.

```bash
source .venv-isaac/bin/activate
export REVIEWED_SHA=replace-with-reviewed-40-character-commit-id
export CUDA_VISIBLE_DEVICES=0
export RUABENCH_USD_ASSETS=/path/to/assets
python .github/scripts/gpu_smoke.py --sha "$REVIEWED_SHA" --output outputs/smoke-01
```

Choose a new output directory for each run. The script checks the asset
manifest and resolved C-TR-01 configuration, then requests five steps with
the camera enabled. A pass requires five physics steps, a valid episode,
GPU rendering evidence and successful cleanup. It does not require GPU
physics or a successful task outcome. Inspect `summary.json`, `config.log`,
`run.log` and `episode/result.json` in the output directory. A new commit
needs a new run. Do not publish host-specific logs without reviewing them.
