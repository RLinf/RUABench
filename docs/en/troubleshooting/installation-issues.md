> [Docs Home](../README.md) · [Troubleshooting](README.md) · [Online Version ↗](https://ruabench.github.io/docs/installation-issues.html) · [Chinese](../../zh/troubleshooting/installation-issues.md)

# Installation issues

Use the first command that fails to identify the missing dependency. The registry, scene assets and simulator can be checked separately.

<a id="installation-issues-native"></a>
## Do I need to reinstall Isaac Sim if the C++ build fails?

No. The installer continues after `Warning: optional C++ extensions were not built`. Find the first compiler error above the warning, fix it, then [rebuild and check the extensions](../usage/installation.md#installation-native). Missing extensions can slow down the simulation because the affected operations fall back to Python.

<a id="installation-issues-registry"></a>
## The task list will not start

In the shell where you installed RUABench, check the Python version and package location. The reference checkout requires Python 3.11. If the package is missing from this environment, rerun the [installation script](../usage/installation.md#installation-simulator) from the RUABench root.

```bash
python --version
python -c "import sys, ruabench; print(sys.executable, ruabench.__file__)"
```

<a id="installation-issues-access"></a>
## Hugging Face returns 401, 403 or 404

Run `uvx --from huggingface_hub hf auth whoami` in the download shell. Sign in to Hugging Face with the same account and check the repository ID and revision. A private repository can show a 404 page when the account lacks access.

- **Scene assets.** [RLinf/RUABench](https://huggingface.co/datasets/RLinf/RUABench/tree/main/asset) (`asset/`) is public and requires no access approval; if downloads fail, check network connectivity, mirror settings, or expired Hugging Face tokens.
- **Trained weights.** Follow the [released policy setup](../usage/policy-integration.md#released-policies) for a real prediction, or use the [mock server](../usage/policy-integration.md#policy-mock) to check connectivity without weights.
- Use `--task` to select the task and `--seed` to set the random seed for scene generation. For fixed layouts, [download the reference layouts](../usage/installation.md#download-reference-layouts) and pass `--suite ./layouts`.

In the [suite example](../usage/evaluation.md#leaderboard-evaluate-a-pinned-suite), pass `--asset-root` to use local assets. Check that they match the version in `version.json`.

<a id="installation-issues-the-task-registry-works-but-assets-are-missing"></a>
## A task lists correctly but a YAML file is missing

A missing `parameters.yaml` during `--check-config` usually means the scene asset tree is incomplete or its path is wrong. From the checkout root, verify the asset marker. For a shared installation, point `RUABENCH_USD_ASSETS` at the directory that directly contains this file.

```bash
ls "${RUABENCH_USD_ASSETS:-assets}/ASSET_VERSION.json"
python -m ruabench run --task pick_parcel_single --check-config
```

If the marker exists but a referenced object is missing, repeat the [asset download](../usage/installation.md#installation-download-the-assets) to the same destination and rerun the check.

<a id="installation-issues-headless-startup-stalls"></a>
## Headless startup stalls

Read the first error in the simulator log. If Kit prompts for a license, review and accept the NVIDIA terms, then set `OMNI_KIT_ACCEPT_EULA=YES` and `ACCEPT_EULA=Y` in the worker shell. For missing shared libraries such as `libGL.so.1` or `libvulkan.so.1` in a minimal Ubuntu 22.04 container, install the runtime libraries below.

```bash
sudo apt-get update
sudo apt-get install --no-install-recommends libgl1 libegl1 libglu1-mesa libvulkan1 \
  libxt6 libxrender1 libxext6 libsm6 libxrandr2 libxi6 libxinerama1 libxcursor1
```

<a id="installation-issues-the-compiler-rejects-its-scratch-path"></a>
## The compiler rejects its scratch path

Use a short ASCII scratch path. Keep Kit cache and worker output paths free of spaces, then restart the worker.

```bash
export RUABENCH_COMPILER_TMP_ROOT=/tmp/rbc
```

<a id="installation-issues-legacy"></a>
## An older checkout imports the wrong policy package

For environments that previously installed `rbench-robotics`, remove the legacy distribution before reinstalling the current checkout. Both distributions install a top-level `policy` package. Rebuild any native extensions you used with the old checkout and restart the policy server.

```bash
python -m pip uninstall rbench-robotics
python -m pip install -e .
```

---

← Previous: [Common Issues](README.md) &nbsp;|&nbsp; Next: [Evaluation Issues](evaluation-issues.md) →
