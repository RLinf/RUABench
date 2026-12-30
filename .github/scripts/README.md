# RUABench checks

Pull requests and pushes to `main` run on a GitHub-hosted Linux CPU runner.
The Actions summary links to the PR author's exact README revision in both
languages. The build SHA can differ because GitHub tests a PR merge commit.
The summary links to the wheel, source distribution and end-to-end (E2E)
JUnit reports. The installer and each NumPy job also upload separate JUnit reports.

## Check public content before pushing

Run `python3 .github/scripts/check_public_content.py` from the root. The same
check runs in pre-commit and gates both test jobs before packaging. It scans
tracked filenames and text, including SVG, for private paths, cluster addresses,
emails, personal credits, known names, credential patterns and stray project
names. A failure reports the rule and location without copying the matched
text. Replace private examples with relative paths or environment variables.
A flagged filename is withheld from the log.

The checker recognizes author names from the public citation. For additional
names or aliases set `RUABENCH_PRIVATE_NAMES` locally to a comma-separated
list. Keep private lists out of Git. Public attribution, adapter imports, old
schema readers, task vocabulary and asset identifiers have scoped exceptions.
These rules cannot identify every person or secret. Review binary assets and
logs manually. The check neither rewrites files nor scans Git history.

## Reproduce the CPU checks

From the repository root, use Python 3.11 and uv. Start with an empty
`dist/` directory so that a previous package cannot mask a failed build.

```bash
uvx ruff@0.17.8 check .
uvx ruff@0.17.8 format --check .
python3 .github/scripts/check_readmes.py
uv run --no-project --isolated --python 3.11 --with 'pytest>=8,<10' \
  python -I -m pytest -q --import-mode=importlib -m "not gpu" tests/unit/test_nono_install.py
for version in 1.26.4 '2.*'; do
  uv run --no-project --isolated --python 3.11 --with . \
    --with "numpy==$version" --with 'pytest>=8,<10' \
    python -I -m pytest -q --import-mode=importlib -m "not gpu" tests/unit --ignore=tests/unit/test_nono_install.py
done
uv build --python 3.11
bash .github/scripts/test_distribution.sh wheel
bash .github/scripts/test_distribution.sh sdist
bash .github/scripts/test_distribution.sh extras
```

Put deterministic checks of clocks, rollout guards and shared logic in
`tests/unit/`. Installer tests exercise the checkout once with just pytest.
The remaining unit tests run with both supported NumPy major versions,
including RGB and depth processing with OpenCV and camera rotation with SciPy.

Put CLI and packaging checks in `tests/e2e/`. Keep the required policy names
in `test_package.py` in sync with the public adapters. This independent list
detects missing packages before the tests load factories and contracts.
Update it when adding a new adapter or policy kind.
Mark future simulator tests with `@pytest.mark.gpu` so CPU runs exclude them.

Each distribution run installs a fresh environment, checks
dependencies, then runs E2E tests outside the checkout. The tests plan a
synthetic suite, verify layout integrity, inspect reports and load shipped
policy contracts without an inference service or simulator. The task list reads
only metadata. A separate check imports every packaged task class. The extras run
also imports USD, Numba and the geometry libraries. Distribution reports go
to `outputs/ci/`.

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
