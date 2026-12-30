> [Docs Home](../README.md) · [Usage](README.md) · [Online Version ↗](https://ruabench.github.io/docs/configuration.html) · [Chinese](../../zh/usage/configuration.md)

<a id="content"></a>
# Configurations

Inspect how YAML layers merge, configure rendering and GPU placement, and look up CLI flags for single episodes and full suites.

[Camera ↓](#camera-yaml) · [Robot ↓](#robot-yaml) · [Rendering ↓](#render-yaml) · [Rendering & devices ↓](#offline-and-realtime-settings) · [CLI reference ↓](#cli-reference) · [Embodiment contracts →](policy-integration.md#embodiment-contracts)

<a id="configuration-how-settings-combine"></a>
## How Settings Combine

RUABench loads base YAML files, merges task defaults and overrides, applies any named variant, and finally applies explicit CLI flags. Later layers override earlier values; mappings merge recursively and lists are replaced.

| Layer | Location or selector |
| --- | --- |
| Base settings | `ruabench/configs/` |
| Task settings (stamp_sheets_single_dex example) | `ruabench/task/config/motion_prediction/stamp_sheets_single_dex/task.yaml` |
| Named variant | `--variant` on a task that declares it |
| Runtime flags | For example, `--robot-config` or `--difficulty` |

<a id="configuration-inspect-a-resolved-configuration"></a>
## Inspect a Resolved Configuration

After [installing the scene assets](installation.md#installation-download-the-assets), run these commands from the repository root. The first prints the default configuration for `stamp_sheets_single_dex` and the second prints it with depth images enabled, both as JSON without starting the simulator.

```bash
python -m ruabench run --task stamp_sheets_single_dex --check-config
python -m ruabench run --task stamp_sheets_single_dex --camera --depth --check-config
```

<a id="camera-yaml"></a>
## Camera views and depth

The table lists the camera defaults in `ruabench/configs/cameras/standard.yaml`.

| Parameter | What to check |
| --- | --- |
| `enabled`, `depth` | Cameras default to on and depth to off. Depth measures distance along the optical axis in metres. |
| `width`, `height`, `frequency_hz` | Default size is 640 × 480 pixels at a target of 20 Hz. Check the input size your policy accepts before resizing. |
| `position_m`, `target_m`, `up_vector` | Main camera position and look-at point use metres. The up vector controls image roll. |
| `vertical_fov_degrees` | Defaults are 42° for the main view and 110° for the wrist. A wider view shows more table and makes the stamp look smaller. |
| `wrist.parent_frame`, `wrist.position_m`, `wrist.orientation_wxyz` | These fields specify the mounting link, the camera position in that link’s coordinate frame (x, y, z in metres) and its orientation as a quaternion in w, x, y, z order. |

When `--camera-config` specifies a camera configuration file, RUABench skips the automatic loading of the robot-specific wrist camera settings. The `wrist` section below preserves the position and orientation of the FR3 wrist camera.

```yaml
# camera.yaml
vertical_fov_degrees: 55.0
wrist:
  parent_frame: fr3_link7
  position_m: [-0.04914392010181657, 0.04914392010181658, 0.182]
  orientation_wxyz: [0.7687142369587255, 0.5124761579724839, 0.2122745750250593, 0.31841186253758946]
```

```bash
python -m ruabench run --task stamp_sheets_single_dex --camera-config camera.yaml --check-config
```

For another robot, open its model YAML and follow the `wrist_camera` path. Copy the `wrist` settings from that file. This example uses `ruabench/configs/cameras/fr3_sharpa_wrist.yaml`.

<a id="robot-yaml"></a>
## Robot layout, model and joints

Follow `defaults.robot` in the task’s `task.yaml` to the layout. The complete layout below ships with the repository.

```yaml
# ruabench/configs/robots/fr3_sharpa.yaml
joint_control_hz: 200
motion:
  device: null
arms:
  panda:
    model: models/fr3_sharpa.yaml
    position_m: [-0.56, 0.0, 0.852]
    orientation_wxyz: [1.0, 0.0, 0.0, 0.0]
```

```bash
python -m ruabench run --task stamp_sheets_single_dex --robot-config ruabench/configs/robots/fr3_sharpa.yaml --check-config
```

| Parameter | What to check |
| --- | --- |
| `joint_control_hz` | The 200 Hz joint controller runs independently of the 20 Hz camera target. |
| `arms.panda.model` | Here `panda` identifies the arm. The model path resolves relative to the layout and selects FR3 with a Sharpa hand. |
| `position_m`, `orientation_wxyz` | Base position in metres and rotation quaternion. In `robots/arx5_dual.yaml`, check the separate `left` and `right` poses. |

Where replacement is allowed, supply a complete layout. Missing arms are not inherited. Check `tool_frame`, the wrist mount and joint order in `robots/models/fr3_sharpa.yaml`. This model has 7 arm joints and 22 hand joints. Check the embodiment contract for the policy action format.

<a id="render-yaml"></a>
## Rendering and contact shadows

Select real-time timing with `--mode realtime`. This task selects `rendering/realtime_single.yaml` through `defaults.realtime_rendering`. Save this override as `render.yaml` to disable only ambient occlusion (AO).

```yaml
# render.yaml
settings:
  enable_ambient_occlusion: false
```

```bash
python -m ruabench run --task stamp_sheets_single_dex --mode realtime --check-config
python -m ruabench run --task stamp_sheets_single_dex --mode realtime --rendering-config render.yaml --check-config
```

Compare `settings` in both outputs. AO should change from `true` to `false` while DLSS stays active. During evaluation, keep seed, viewpoint and resolution fixed to compare shadows between fingers and the real-time factor.

| Parameter | What to check |
| --- | --- |
| `antialiasing_mode` | Compare fine edges under offline DLAA and real-time DLSS. |
| `samples_per_pixel`, `enable_dl_denoiser` | Real-time presets use one sample per pixel with denoising enabled. Check for noise and lost detail. |
| `enable_ambient_occlusion` | Controls shading in crevices and near contact points. |
| `enable_reflections`, `enable_global_illumination` | Control reflections and indirect lighting respectively. Real-time presets disable both. |

<a id="save-settings"></a>
## Save settings for reproduction

Save the configuration for `stamp_sheets_single_dex` with depth enabled to a new directory.

```bash
python -m ruabench run --task stamp_sheets_single_dex --camera --depth --resolve-only --output runs/stamp-depth-config
```

Check camera views, resolution, depth, embodiment and rendering settings in `resolved.yaml`. Record the image inputs and action format your policy uses. Rendering can change shadows and details visible to the model.

<a id="offline-and-realtime-settings"></a>
## Rendering, Physics, and Device Settings

See [Protocol & Timing](evaluation.md#evaluation-protocol-match-the-trial-conditions) for the four timing tiers and online thresholds. Online runs automatically switch from the offline quality preset to a performance rendering preset, and benefit from switching the policy endpoint from `http://` to `ws://127.0.0.1:<port>` on the same port to send raw binary images without PNG/base64 overhead.

| Mode and task family | Default rendering YAML | Key settings |
| --- | --- | --- |
| Offline | `ruabench/configs/rendering/offline.yaml` | The offline preset uses DLAA and enables reflections, global illumination and translucency by default. Some tasks, including `stamp_sheets_single_dex`, disable translucency. |
| Real-time · single-arm (42 gripper, 8 dexterous hand) | `ruabench/configs/rendering/realtime_single.yaml` | Performance mode: DLSS, 1 spp, denoiser, reflections and GI off, **ambient occlusion (AO) on**. |
| Real-time · dual-arm gripper (18 tasks) | `ruabench/configs/rendering/realtime_bimanual.yaml` | Performance mode: DLSS, 1 spp, denoiser, reflections and GI off, **AO off** to reduce the rendering cost of three camera views. |
| Real-time · dual-arm dexterous (5 tasks) | `ruabench/configs/rendering/realtime_bimanual_sharpa.yaml` | Performance mode: DLSS, 1 spp, denoiser, reflections and GI off, **AO on** to preserve finger-contact shadows. |

Use `--check-config` to inspect the merged real-time config, or copy a preset YAML and pass it via `--rendering-config`:

```bash
python -m ruabench run --task pick_parcel_single --mode realtime --check-config

# Copy and edit a preset YAML, then override it with --rendering-config
python -m ruabench eval vla pi05 \
  --task pick_parcel_single --scene warehouse --seed 42 \
  --difficulty realtime \
  --endpoint ws://127.0.0.1:8780 \
  --rendering-config my_render.yaml \
  --output runs/custom-render
```

- **CPU physics and defaults.** Physics runs on CPU at 200 Hz (`ruabench/configs/simulation.yaml`) with 8 worker threads (`ruabench/configs/runtime.yaml`), and C++ runtime extensions are enabled by default.
- **Split rendering and policy/planner GPUs (recommended).** Sharing one GPU between simulator rendering and policy inference or motion planning causes resource contention and frame timeouts. We recommend placing rendering and policy/planner on separate GPUs by default: copy `ruabench/configs/devices.yaml`, set `env: cpu`, `render: [0]`, and `model: [1]`, pass `--device-config my_devices.yaml`, and run external policy servers on a GPU separate from rendering.
- **Threads and CPU governor.** Override worker threads with `--parallel-physics-threads` (single run) or `--cpu-threads` (suite). Keep the Linux CPU governor on `performance` and avoid container CPU throttling during online runs.
- **GPU selection.** Suites use `--gpu 0`; direct `ruabench run` calls use `--gpu-id 0` (match the physical index if `CUDA_VISIBLE_DEVICES` is set).
- **Pure-Python debugging.** Export `RUABENCH_FAST=0` to disable C++ acceleration and fall back to the pure-Python path.

Before running on a fresh host or launching multiple environments on one GPU, follow the [prewarm and parallel setup guide](../simulation/parallel-environments.md#parallel-prewarm).

<a id="configuration-choose-the-embodiment"></a>
## Choose the Embodiment

| Track | Embodiment Key | Configurations |
| --- | --- | --- |
| Single-arm gripper | `panda_gripper` | 42 |
| Single-arm dexterous hand | `fr3_sharpa` | 8 |
| Dual-arm gripper | `dual_arx5_gripper` | 18 |
| Dual-arm dexterous hands | `dual_arx5_sharpa` | 5 |

Choose the ID for your embodiment in the [task ID table](../simulation/task-id-map.md). Single-episode `eval --task` infers the task’s native embodiment automatically; pass `--embodiment` only when overriding it (for example, mirrored `fr3_sharpa` runs). Saved layouts record their embodiment automatically.

<a id="configuration-use-a-frozen-layout"></a>
## Use a Frozen Layout

For one episode on a fixed initial state, pass `--layout <eval_layout.json>` and omit `--task`, `--scene`, and `--seed`. Use a fresh `--output` directory when [comparing timing modes on the same layout](evaluation.md#quick-evaluation). For full benchmarks, run [`eval --suite DIR`](evaluation.md#leaderboard-evaluate-a-pinned-suite).

<a id="cli-reference"></a>
## CLI Reference

Run commands from the repository root with the RUABench Python environment active.

| Command | Purpose | Where to start |
| --- | --- | --- |
| `python -m ruabench list [--json]` | List task IDs and instructions (add `--json` for machine-readable output). | [Install & Download](installation.md#installation-prepare-the-runtime) |
| `python -m ruabench run` | Inspect or run a native task configuration (`--check-config` needs assets, no GPU). | [Inspect config](#configuration-inspect-a-resolved-configuration) |
| `python -m ruabench eval` | Evaluate a built-in or `--spec` policy on a task, saved layout, or full suite. | [Quick check](evaluation.md#quick-evaluation) · [Suite](evaluation.md#leaderboard-evaluate-a-pinned-suite) |
| `python -m ruabench metrics` | Aggregate metrics from a custom trial manifest into an output summary file. | [Metrics CLI](#cli-metrics) |

```bash
python -m ruabench list --help
python -m ruabench run --help
python -m ruabench eval vla pi05 --help
python -m ruabench eval vla pi05 --suite DIR --help
python -m ruabench metrics --help
```

<a id="cli-eval"></a>
### Single episode · `ruabench eval`

| Argument | Behavior |
| --- | --- |
| `KIND POLICY` / `--spec MODULE` | Select a built-in adapter (e.g. `vla pi05`, `vla gr00t`, `vla pi05-wave01`, `vla gr00t-wave01`, `wam fastwam`, `agent rpent`) or an importable module exposing `SPEC`. |
| `--task ID` / `--layout FILE` | Choose one. A saved `eval_layout.json` fixes the task, scene, seed, and embodiment. |
| `--scene` · `--seed` · `--embodiment` | Optional with `--task`: pick `warehouse`, `laboratory`, or `home`, an integer seed, and a target embodiment key. |
| `--mode` · `--difficulty` | Choose `--mode offline\|realtime` or `--difficulty low\|medium\|realtime` (defaults to `offline`). |
| `--endpoint URL` · `--port PORT` | Connect to a running policy server. Use `--endpoint ws://127.0.0.1:<port>` for lower latency in online modes. |
| `--rpent-bin PATH` | Executable path for `agent rpent` (replaces `--endpoint` / `--port`). |
| `--checkpoint TAG` · `--output DIR` | Record the evaluated weight identifier and set a fresh output directory. |
| `--dry-run` | Print the resolved worker command without launching Isaac Sim. |

<a id="cli-run"></a>
### Task and device settings · `ruabench run`

| Argument | Behavior |
| --- | --- |
| `--task` · `--config` · `--variant` | Select a registry task ID or task YAML path, plus an optional declared variant. |
| `--check-config` | Print resolved JSON without starting Isaac Sim (reads referenced assets). |
| `--resolve-only --output DIR` | Write `resolved.yaml` and `resolved_config.json` into a new directory. |
| `--robot-config` · `--camera-config` | Override robot or camera YAML profiles. |
| `--runtime-config` · `--rendering-config` | Override runtime or rendering YAML profiles. |
| `--device-config` · `--device-group` · `--gpu-id` | Configure physics/render/model device placement or select the rendering GPU index. |
| `--parallel-physics-threads` | Cap PhysX CPU worker threads (defaults: 8 for CPU physics, 2 for GPU physics). |
| `--camera` · `--depth` | Enable RGB or optical-axis depth streams (disable with `--no-camera` / `--no-depth`). |
| `--difficulty custom` · `--time-scale` | Custom clock rate for diagnostics; keep the four official tiers for benchmark comparisons. |

<a id="cli-suite"></a>
### Full suite · `ruabench eval --suite DIR`

| Argument | Behavior |
| --- | --- |
| `--suite DIR` | Use `--suite ./layouts` after you [download the reference layouts](installation.md#download-reference-layouts). The directory must contain `version.json` and `<embodiment>/manifest.json`. Layout paths are relative to the manifest. |
| `--embodiment` | Select `panda_gripper`, `fr3_sharpa`, `dual_arx5_gripper`, or `dual_arx5_sharpa` (inferred from selected tasks, otherwise `panda_gripper`). |
| `--speeds` | Comma-separated timing tiers, e.g. `offline,low,medium,realtime`. |
| `--endpoint URL` · `--port PORT` | Target policy server address or local port (prefer `ws://` for online tiers). |
| `--checkpoint TAG` · `--output DIR` | Set the checkpoint identifier and choose a persistent suite root directory (supports automatic resume). For π₀.₅, GR00T, their Wave01 variants, and FastWAM, pass the same `--checkpoint` identifier for the suite run and its summary; the server loads the weights. |
| `--asset-root DIR` · `--cache DIR` | Assets resolve in order: `--asset-root`, `RUABENCH_USD_ASSETS`, local `./assets` (when `--cache` is omitted), or Hugging Face download into `--cache` (default `~/.cache/ruabench`). |
| `--gpu N` | Physical GPU index for suite workers (default 0). |
| `--tasks` · `--scene` · `--layout-index` | Filter the suite to specific task IDs, scenes, or layout indices (`0..4`). |
| `--shards N` · `--shard i` · `--summary` | Split trials across `N` shards (zero-based index `i`), then merge VLA or WAM tables with `--summary` (omitting `--shards` and `--shard`). |
| `--check-config` · `--dry-run` | Validate VLA or WAM trial configs with `--check-config`. RPent suites summarize automatically and reject `--check-config`, `--summary` and `--run`. Preview any suite with `--dry-run`. |

<a id="cli-metrics"></a>
### Metrics · `ruabench metrics`

| Argument | Behavior |
| --- | --- |
| `MANIFEST RUNS OUTPUT` | Pass a trial manifest JSON, the runs directory, and an output JSON path in order. For VLA or WAM suites, use `eval --suite ... --summary` instead. |

Argument definitions · [run ↗](https://github.com/RLinf/RUABench/blob/main/ruabench/runner/arguments.py) · [eval ↗](https://github.com/RLinf/RUABench/blob/main/ruabench/runner/evaluation/launcher.py) · [suite ↗](https://github.com/RLinf/RUABench/blob/main/ruabench/runner/evaluation/run/batch.py) · [metrics ↗](https://github.com/RLinf/RUABench/blob/main/ruabench/runner/evaluation/report/summary.py)

---

← Previous: [Simulation Console](interactive-console.md) &nbsp;|&nbsp; Next: [Evaluation](evaluation.md) →
