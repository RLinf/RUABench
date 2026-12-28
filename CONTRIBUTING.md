# Contributing to RUABench

[简体中文](CONTRIBUTING.zh-CN.md) · [Quick start](README.md) · [Open an issue](https://github.com/RLinf/RUABench/issues/new/choose)

You can contribute a reproducible bug report, a clearer example, a task fix or a new integration.
You can edit and preview documentation without installing Isaac Sim.

## Choose where to contribute

- Search [existing issues](https://github.com/RLinf/RUABench/issues) first. For a new report, choose the form for installation, a program bug, a task or evaluation, documentation, or a feature request.
- This repository contains the simulator, tasks, evaluation code and policy adapters. For problems confined to released model servers, checkpoints or replay tools, use [RUABench-Policy](https://github.com/RLinf/RUABench-Policy/issues).
- For a new task, robot or change to the evaluation protocol, discuss the goal and how to verify it in an issue before investing in a large implementation. Small fixes can go straight to a pull request (PR).

## Set up a local checkout

Fork [RLinf/RUABench](https://github.com/RLinf/RUABench) on GitHub. Replace YOUR_USERNAME with your account and choose a branch name that describes your change.

```bash
git clone https://github.com/YOUR_USERNAME/RUABench.git
cd RUABench
git remote add upstream https://github.com/RLinf/RUABench.git
git fetch upstream
git switch -c docs/clarify-setup upstream/main
```

With [uv](https://docs.astral.sh/uv/) installed, create a Python 3.11 environment for local checks.

```bash
uv venv --python 3.11 .venv-dev
source .venv-dev/bin/activate
uv pip install pre-commit==4.6.2
pre-commit install
```

Run `pre-commit install` again if you previously installed only the file checks. This installs both `pre-commit` and `commit-msg`. The first run downloads the hooks. The file checks look for merge conflicts, parse YAML, JSON and TOML, clean up whitespace and run Ruff using [pyproject.toml](pyproject.toml). If a hook edits a file, review the diff and stage the intended changes again.

## Keep results comparable

- **Tasks.** Follow an existing entry such as [C-TR-01](ruabench/task/config/target_selection/pick_parcel_single). Check the [catalogue](ruabench/task/catalogue.json), task implementation, `task.yaml` and `language.yaml` together. The instruction, sampled objects and success condition should identify the same target. If several robots share the implementation, check the affected variants.
- **Policies and evaluation.** Preserve the observations available to the policy. Explain changes to action units, timing, defaults or output formats and how existing callers can migrate.
- **Physics and scores.** Explain changes to contact, grasping, success criteria, scoring or real-time limits. Compare before and after with the same seed, layout, robot, hardware and concurrency. Say whether prior results remain comparable.
- **Assets.** Give the source, version and license of new assets. Keep downloaded scenes, checkpoints and run outputs out of the patch. Remove credentials and private details from logs.

## Check the change

For a local PR, run the hooks on your changes, or check the whole checkout with `pre-commit run --all-files`. For documentation, preview the affected pages and check their links and translations.

See [CPU tests and public content checks](.github/scripts/README.md) for the unit and end-to-end test commands. Review names, paths and credentials before pushing.

For CLI, task or evaluation changes, install the package in the active development environment. The following examples list tasks and preview an evaluation command without scene assets or Isaac Sim. Substitute the affected task and scene where applicable.

```bash
uv pip install -e .
python -m ruabench list
python -m ruabench eval vla pi05 --task C-TR-01 --scene warehouse --seed 42 \
  --mode offline --output runs/pick-parcel-offline --dry-run
```

Configuration checks can read object parameters from the scene assets. Follow the asset download step in the [quick start](README.md), or set `RUABENCH_USD_ASSETS` to an existing directory containing `ASSET_VERSION.json`. Then check the merged configuration without starting Isaac Sim.

```bash
python -m ruabench run --task C-TR-01 --check-config
```

For simulation changes, follow the [quick start](README.md) to set up the separate Isaac environment and scene assets. A five-step run checks startup. To verify success or real-time behavior, report a full episode or the observed interval and include the verdict and relevant timing measurements. If you lack the hardware, say which checks remain open.

## Write and sign off each commit

Use a [Conventional Commits](https://www.conventionalcommits.org/en/v1.0.0/) title, including for documentation. Start with a type, optionally add a scope in parentheses, then a colon, a space and a short description. Use `!` before the colon for a breaking change.

- Allowed types are `feat`, `fix`, `docs`, `style`, `refactor`, `perf`, `test`, `build`, `ci`, `chore` and `revert`.
- Examples include `docs: clarify setup`, `fix(task): align the instruction with the selected parcel` and `feat(cli)!: rename the output option`.

Read the [Developer Certificate of Origin (DCO) 1.1](https://developercertificate.org/) before signing off. Each commit must include a `Signed-off-by` trailer matching its author's Git name and email. When you can certify your contribution under the DCO, use `git commit -s` to append your sign-off. Never sign for another author.

```text
Signed-off-by: Your Name <you@example.com>
```

The `commit-msg` hook checks the proposed title and sign-off at commit time. Running `pre-commit run --all-files` only checks files. If the hook rejects a commit, correct the title or check your Git identity and retry with `-s`.

## Submit a pull request

Keep each PR focused. For example, after editing both README files, run the following from the repository root.

```bash
git add README.md README.zh-CN.md
pre-commit run
git diff --cached
```

After the checks pass and you have reviewed the staged changes, commit and push to your fork.

```bash
git commit -s -m "docs: clarify the setup instructions"
git push -u origin HEAD
```

Open a PR against `RLinf/RUABench:main`. Use the [PR template](.github/PULL_REQUEST_TEMPLATE.md) to link the issue, explain the change and record the commands, results and remaining gaps. Respond to review comments with follow-up commits on the same branch.
