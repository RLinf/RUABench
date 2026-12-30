> [Docs Home](../README.md) · [Usage](README.md) · [Online Version ↗](https://ruabench.github.io/docs/policy-integration.html) · [Chinese](../../zh/usage/policy-integration.md)

# Policy Integration

The simulator sends camera views, robot state, and the task instruction to a policy service, and the policy returns actions. Verify the interface with the mock server first, then connect trained weights or a custom adapter.

**[Built-in adapters ↓](#supported-baselines)** · **[Released weights ↓](#released-policies)** · **[Mock check ↓](#policy-mock)** · **[Embodiment contracts ↓](#embodiment-contracts)**

<a id="policy-integration-choose-an-adapter"></a>
## Choose an Adapter

VLA and world-action policies run inference in a separate server process over HTTP or WebSocket. VLAs return action chunks, WAMs also maintain internal state across steps, and the RPent agent issues observation and action tools directly through its own controller.

<a id="supported-baselines"></a>
## Built-in Adapters and Default Ports

| Adapter | Embodiment | Default Port / Entry |
| --- | --- | --- |
| [`vla pi05`](https://github.com/RLinf/RUABench/tree/main/policy/vla/pi05) | Panda gripper, Dual ARX5 gripper | `8780` · `policy.vla.pi05.server` |
| [`vla gr00t`](https://github.com/RLinf/RUABench/tree/main/policy/vla/gr00t) | Panda gripper, Dual ARX5 gripper | `8779` · `policy.vla.gr00t.server` |
| [`vla pi05-wave01`](https://github.com/RLinf/RUABench/tree/main/policy/vla/pi05_wave01) | FR3 + Sharpa | `8787` · `policy.vla.pi05_wave01.server` |
| [`vla gr00t-wave01`](https://github.com/RLinf/RUABench/tree/main/policy/vla/gr00t_wave01) | FR3 + Sharpa | `8786` · `policy.vla.gr00t_wave01.server` |
| [`wam fastwam`](https://github.com/RLinf/RUABench/tree/main/policy/wam/fastwam) | Panda gripper, Dual ARX5 gripper | `8781` · `policy.wam.fastwam.server` |
| [`agent rpent`](https://github.com/RLinf/RUABench/tree/main/policy/agent/rpent) | All four (incl. Dual ARX5 + Sharpa) | Managed via `--rpent-bin` |

<a id="policy-mock"></a>
## Check the Connection Without Weights

Open two terminals in the repository root with the RUABench environment active. The mock server holds the Panda arm at its measured joints and requires neither model weights nor Isaac Sim.

**Terminal 1 — Start mock server:**

```bash
python -m policy.vla.pi05.server \
  --contract policy/vla/pi05/panda_8dof.yaml --backend mock --port 8780
```

**Terminal 2 — Inspect metadata:**

```bash
curl -fsS http://127.0.0.1:8780/metadata | python -m json.tool
```

Confirm that `backend` is `mock`, `protocol` is `ruabench.pi05.v1`, and `contract` reports `control_hz: 20` with a single `panda` arm. Keep the server running for a [single-episode quick check](evaluation.md#quick-evaluation), or stop it with <kbd>Ctrl</kbd> + <kbd>C</kbd> before launching trained weights on port `8780`.

<a id="released-policies"></a>
## Test a Released VLA or WAM

The [eight public checkpoints](https://huggingface.co/datasets/RLinf/RUABench/tree/main/ckpt) cover π0.5 and GR00T N1.7 on all three robots below, plus FastWAM on the two grippers. In a separate terminal, follow the [launcher and model installation steps](https://github.com/RLinf/RUABench-Policy#run-a-released-policy). Gripper replay needs the converter. GR00T requires Cosmos access and FastWAM needs the Wan VAE, text encoder and tokenizer.

- `panda_gripper` / `dual_arx5_gripper` — `pi05`, `gr00t`, `fastwam`
- `fr3_sharpa` — `pi05`, `gr00t`

```bash
python -m infra.replay panda_gripper/pi05
```

Run this command from RUABench-Policy. Check `shape` and `execute_steps` in the printed `inference.json`. Keep the same shell open. Set `POLICY_ROOT` to the RUABench-Policy root, `SIM_ROOT` to the simulator root, and `CHECKPOINT_DIR` to the `checkpoint` value in that file.

<a id="policy-integration-start-a-0-5-endpoint"></a>
## Start a Policy Service

Run the server for your model in its own policy environment from the RUABench root. For online tiers (`low`, `medium`, `realtime`), pass `--endpoint ws://127.0.0.1:<port>` to `ruabench eval` on the same port to stream binary image frames without PNG/base64 encoding overhead.

Choose one command for your model. For dual ARX5, use its replay result and replace `panda_gripper` and `panda_8dof.yaml` with `dual_arx5_gripper` and `arx5_dual_14dof.yaml`. Stop any service already using the same port.

The gripper server uses the registered OpenPI config. The commands below link its normalization statistics in the local replay directory.

<details>
<summary><strong>π0.5</strong> — Show OpenPI setup and launch command</summary>

```bash
cd "$POLICY_ROOT"
BUNDLE=panda_gripper/pi05
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export OPENPI_DATA_HOME="${OPENPI_DATA_HOME:-$PWD/.cache/openpi}"
OPENPI_CONFIG=$("$RUA_OPENPI_PYTHON" - "$BUNDLE" "$CHECKPOINT_DIR" <<'PY'
import json
import sys
from importlib import import_module
from pathlib import Path
from infra.sources import repo
from shared.gripper.openpi import recipe_package

recipe = json.loads((Path(sys.argv[1]) / "recipe.json").read_text())
module = import_module(f"{recipe_package(repo('openpi'))}.{recipe['config']}")
spec = module.recipe()
data = spec["data"]
assets = Path(sys.argv[2]) / "assets"
expected = assets / (data.assets.asset_id or data.repo_id)
if not expected.exists():
    expected.symlink_to(recipe["asset_id"], target_is_directory=True)
print(spec["name"])
PY
)
cd "$SIM_ROOT"
"$RUA_OPENPI_PYTHON" -m policy.vla.pi05.server \
  --contract policy/vla/pi05/panda_8dof.yaml \
  --openpi-config "$OPENPI_CONFIG" --checkpoint "$CHECKPOINT_DIR" --port 8780
```

</details>

**GR00T N1.7** — Keep `GR00T_COSMOS_ROOT` set to the parent of `nvidia/`:

```bash
cd "$SIM_ROOT"
PYTHONPATH="${RUA_GR00T_ROOT:-$POLICY_ROOT/upstream_deps/gr00t}${PYTHONPATH:+:$PYTHONPATH}" \
  "$RUA_GR00T_PYTHON" -m policy.vla.gr00t.server \
  --checkpoint "$CHECKPOINT_DIR" --cosmos-root "$GR00T_COSMOS_ROOT" \
  --contract policy/vla/gr00t/panda_8dof.yaml --port 8779
```

**FastWAM** — Use the `fastwam.pt` file and keep `DIFFSYNTH_MODEL_BASE_PATH` set to the Wan cache root:

```bash
uv pip install --python "$RUA_FASTWAM_PYTHON" opencv-python-headless==4.11.0.86
cd "$SIM_ROOT"
FASTWAM_SRC="${RUA_FASTWAM_ROOT:-$POLICY_ROOT/upstream_deps/fastwam}/src"
PYTHONPATH="$FASTWAM_SRC${PYTHONPATH:+:$PYTHONPATH}" \
  DIFFSYNTH_SKIP_DOWNLOAD=true "$RUA_FASTWAM_PYTHON" -m policy.wam.fastwam.server \
  --checkpoint "$CHECKPOINT_DIR" --encode-missing-text --port 8781
```

Both Wave01 servers use the exported SDK directory from replay. Keep its links to the weights and source code intact.

**Wave01 · π0.5:**

```bash
cd "$SIM_ROOT"
uv pip install --python "$RUA_DEXHAND_PYTHON" omegaconf==2.3.0
"$RUA_DEXHAND_PYTHON" -m policy.vla.pi05_wave01.server --checkpoint "$CHECKPOINT_DIR" --port 8787
```

**Wave01 · GR00T N1.7:**

```bash
cd "$SIM_ROOT"
"$RUA_WAVE_GR00T_PYTHON" -m policy.vla.gr00t_wave01.server --checkpoint "$CHECKPOINT_DIR" --port 8786
```

In a second terminal, activate `.venv-isaac` at the simulator root and query `/metadata` on the selected port. For the [Panda π0.5 quick check](evaluation.md#quick-evaluation) use port 8780.

### RPent Agent

RPent supports all four embodiments (including `dual_arx5_sharpa`) and manages the environment connection directly without a separate HTTP server. Pass the controller binary with `--rpent-bin`:

```bash
python -m ruabench eval agent rpent \
  --rpent-bin "$RPENT_BIN" \
  --task pick_parcel_single --scene warehouse --seed 42 \
  --output runs/rpent-pick_parcel
```

<a id="policy-integration-register-a-custom-policy"></a>
## Register a Custom Policy

Expose a module-level `SPEC` built with `PolicySpec`. For a VLA or WAM, map each supported embodiment to an importable worker factory in `entries`; for a tool-use agent, provide a controller command builder. Use the [π₀.₅ adapter](https://github.com/RLinf/RUABench/tree/main/policy/vla/pi05) or [RPent adapter](https://github.com/RLinf/RUABench/tree/main/policy/agent/rpent) as a template.

Preview the resolved worker command with `--dry-run` before launching Isaac Sim:

```bash
python -m ruabench eval --spec my_pkg.my_policy \
  --task pick_parcel_single --scene warehouse --seed 42 \
  --mode offline --output runs/custom-preview --dry-run
```

<a id="embodiment-contracts"></a>
## Embodiment Contracts

Match your policy action dimension to the target robot before starting a worker (20 Hz default control frequency):

| Robot and suite key | Joint target dimensions |
| --- | :---: |
| **Panda** · `panda_gripper` | **8** |
| **FR3 + Sharpa** · `fr3_sharpa` | **29** |
| **Dual ARX5** · `dual_arx5_gripper` | **14** |
| **Dual ARX5 + Sharpa** · `dual_arx5_sharpa` | **56** |

### Camera Views and Mounts

Policies receive `external` plus wrist camera streams (1 for single-arm, 2 for dual-arm) as 640 × 480 uint8 RGB frames at 20 Hz. With `--depth`, depth reports distance along the optical axis in metres. The default external camera sits at `[1.35, 0, 1.55]` m, aims at `[-0.15, 0, 1.05]` m, and uses a 42° vertical FOV.

Wrist camera poses are relative to the parent link in metres with scalar-first quaternions:

| Profile | Parent / FOV | Position `[x, y, z]` and rotation `[w, x, y, z]` |
| --- | --- | --- |
| Panda<br>[`standard.yaml`](https://github.com/RLinf/RUABench/blob/main/ruabench/configs/cameras/standard.yaml) | `panda_hand`<br>110.0° | `[0.055, 0.0, 0.025]`<br>`[0.0, 0.7071067811865476, 0.7071067811865476, 0.0]` |
| FR3 + Sharpa<br>[`fr3_sharpa_wrist.yaml`](https://github.com/RLinf/RUABench/blob/main/ruabench/configs/cameras/fr3_sharpa_wrist.yaml) | `fr3_link7`<br>110.0° | `[-0.04914392010181657, 0.04914392010181658, 0.182]`<br>`[0.7687142369587255, 0.5124761579724839, 0.2122745750250593, 0.31841186253758946]` |
| Dual ARX5<br>[`arx5_wrist.yaml`](https://github.com/RLinf/RUABench/blob/main/ruabench/configs/cameras/arx5_wrist.yaml) | `link6`<br>110.0° | `[0.045, 0.0, 0.055]`<br>`[0.5951165244078704, 0.3818852214693527, -0.3818852214693527, -0.5951165244078703]` |
| Dual ARX5 + Sharpa<br>[`arx5_sharpa_wrist.yaml`](https://github.com/RLinf/RUABench/blob/main/ruabench/configs/cameras/arx5_sharpa_wrist.yaml) | `link6`<br>110.0° | `[0.0835, 0.0, -0.075]`<br>`[0.39223227027636803, -0.588348405414552, -0.588348405414552, 0.39223227027636803]` |

Verify the active YAML overrides and the server’s `contract.arms` before sending actions. See [Configurations](configuration.md#cli-reference) for CLI options and [the mock check above](#policy-mock) for the metadata format.

[Policy contracts ↗](https://github.com/RLinf/RUABench/blob/main/policy/common/embodiment.py) · [Camera mounts ↗](https://github.com/RLinf/RUABench/blob/main/ruabench/env/camera/mounts.py)

---

← Previous: [Install & Download](installation.md) &nbsp;|&nbsp; Next: [Simulation Console](interactive-console.md) →
