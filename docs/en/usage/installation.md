> [Docs Home](../README.md) · [Usage](README.md) · [Online Version ↗](https://ruabench.github.io/docs/installation.html) · [Chinese](../../zh/usage/installation.md)

# Install & download

<a id="installation-prepare-the-runtime"></a>
## Get the source

```bash
git clone https://github.com/RLinf/RUABench.git
cd RUABench
```

<a id="installation-simulator"></a>
## Install the simulator in one command

```bash
bash scripts/install.sh isaac  # Append --use-mirror to use a mirror
source .venv-isaac/bin/activate
```

<a id="installation-native"></a>
## Check the C++ extensions

The installer tries to build five C++ extensions for joint control, rigid body rotations, contact aggregation, state copying and geometry calculations in the stamping task. If an extension is missing, the simulator uses Python for that operation, which can slow down the run.

The installer prints `Runtime imports passed` before it starts compiling. If you then see five `INFO Installed` lines ending in `.so`, you can skip the manual build.

To check that your evaluation environment can load the extensions, activate `.venv-isaac` and run the command below. You can do this before starting Isaac Sim or downloading assets.

```bash
python - <<'PY'
from importlib import import_module
from ruabench.core.native.build import STANDALONE_SPECS

for _, _, name, entry in STANDALONE_SPECS:
    module = import_module(f"ruabench_native.{name}")
    if not callable(getattr(module, entry)):
        raise TypeError(f"{name}.{entry}")
    print(module.__file__)
PY
```

The check should print five `.so` paths under `site-packages/ruabench_native/` in the active environment.

After a single evaluation episode, look for `rtf` in the output directory’s `result.json`. The real-time factor (RTF) is simulated time divided by elapsed wall time. For example, if the simulation advances 8 seconds in 10 seconds of wall time, the RTF is 0.8.

<a id="installation-rebuild"></a>
### Rebuild the extensions

A failed build does not stop the installer. If you see `Warning: optional C++ extensions were not built`, look for the first compiler error above it.

- If the build cannot find `c++`, install a C++17 compiler. If you already have `g++`, you can select it with `CXX=g++ python -m ruabench.core.native.build`.
- If `Python.h` is missing, install the development headers for the Python 3.11 interpreter in your environment.

After fixing the error, run these commands from the repository root. You can keep your Isaac Sim installation. You also need to build the extensions if you installed RUABench with just `pip install -e .` or edited the C++ sources.

```bash
source .venv-isaac/bin/activate
python -m ruabench.core.native.build
```

Python may still load an older extension after a failed build. Once the build succeeds, repeat the check and restart any running evaluation processes.

<a id="installation-download-the-assets"></a>
## Download scene assets

From the repository root, run the following command to download the files to `assets/`. If the assets already exist on a shared disk, skip the download and set `export RUABENCH_USD_ASSETS=/path/to/assets`.

<a id="installation-verify-the-installation"></a>

```bash
bash scripts/download_assets.sh --dir ./assets
```

<a id="download-reference-layouts"></a>
## Download reference layouts

To test models from the same initial state, run this command from the repository root. It saves the reference layouts for all four robot embodiments in `./layouts`.

```bash
bash scripts/download_layouts.sh
```

To use a mirror, run `bash scripts/download_layouts.sh --use-mirror` instead.

---

← Previous: [Usage Overview](README.md) &nbsp;|&nbsp; Next: [Policy Integration](policy-integration.md) →
