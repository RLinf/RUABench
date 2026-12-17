# RPent with a continuously running RUABench environment

This adapter lives in RUABench and installs into `robots/` in an official
RPent checkout (`_ruabench_common/` plus four named embodiment packages). It uses RPent's `RobotSpec`, `BaseEnvClient`, `BaseEnvFacade`,
`Toolkit`, prompts, RPC and planner loop. RPent core files are not patched.

## Alignment with official RPent structure

The tested RPent version is pinned in `install.py`. Its tracked `rpent/` core,
`robots/libero/` and `robots/robodojo/` are unchanged. Installation links the shared adapter and four named embodiment packages into
the RPent checkout:

```text
policy/agent/rpent/
  __init__.py               # RUABench PolicySpec (SPEC) for `ruabench eval agent rpent`
  install.py                # links shared + 4 named packages into RPent/robots/
  robots/_ruabench_common/     -> RPent/robots/_ruabench_common/
    __init__.py             # internal shared runtime package (ignored by RPent CLI discovery)
    robot_spec.py           # RobotSpec factory and CLI lifecycle hooks
    env_server.py           # environment server CLI and RPC facade
    evaluation.py           # episode_metrics.json writer for unified suite summaries
    probe.py                # no-LLM acceptance CLI
    trace_compat.py         # post-episode trace import and audit CLI
    environment/
      env_client.py         # RPC client
      runtime.py            # owned subprocess startup/shutdown
    tools/
      toolkit_base.py       # shared capture, tool overrides, and base primitives
      toolkit_single.py     # single-arm parallel-gripper toolkit
      toolkit_bimanual.py   # bimanual and dexterous-hand toolkit
      primitives_single.py  # single-arm cuRobo motion and gripper primitives
      primitives_bimanual.py # dual-arm motion, Sharpa dexterous hand, and hand_quat
      observations.py       # recorded main/wrist/wrist_left/wrist_right frames & calibration
      perception.py         # RGB-D back-projection geometry
      pyrua.py              # compact code-policy feedback envelope
  robots/ruabench_panda_gripper/      # named Panda parallel-gripper environment + prompts/
  robots/ruabench_dual_arx5_gripper/  # named dual-ARX5 parallel-gripper environment + prompts/
  robots/ruabench_fr3_sharpa/         # named single-arm FR3+Sharpa environment + prompts/
  robots/ruabench_dual_arx5_sharpa/   # named dual-ARX5+Sharpa environment + prompts/
  tests/
```

| Responsibility outside simulation | Implementation |
|---|---|
| CLI, robot discovery and evaluation orchestration | Official `rpent.cli.main` and `rpent.robots.base` |
| Model backend, reasoning budget and agent loop | Official planner creation and `Planner.solve()`; no local Planner implementation |
| Prompt assembly | Local `PromptBundle` factories and `prompts/` files, as in LIBERO |
| Tool schemas, MCP serving and cancellation | Official `Toolkit`, `@tool`, `iter_tools`; local handlers |
| Process ownership and readiness | Official `ProcessDaemon`, `try_spawn_server`, `try_wait_server`; local launch arguments and graceful shutdown |
| State, task capture and trajectory export | Official `EnvState`, `start_planner_task`, `end_planner_task`; local native-state/image capture |
| Final score | Local `finalize_run` hook records native success separately from the model claim |

The official CLI calls `prepare_memory` and renders prompts, initializes runtime,
constructs Toolkit, starts trajectory capture, calls `Planner.solve()`, and then
finalizes capture and owned processes. Toolkit's initial observation starts the
native episode before `Planner.solve()`. The simulator runs in its own process;
none of the model orchestration advances or pauses realtime physics.

Start at `robot_spec.py` to follow an evaluation. Each named embodiment package
(`ruabench_panda_gripper`, `ruabench_dual_arx5_gripper`, `ruabench_fr3_sharpa`,
`ruabench_dual_arx5_sharpa`) supplies its own independent `prompts/` bundle and
embodiment-specific tool filter/overrides, while delegating connection/startup
(`environment/runtime.py`) and toolkit construction (`tools/toolkit_*.py`) to
`robot_spec.py`. The toolkit delegates to motion and observation
tools and records native captures with `EnvState.record_step()` directly.
`trace_compat.py` is a compatibility
hook tied to the pinned official import helpers; it runs only after the episode.
There is no custom CLI, planner loop or replacement trajectory file format.
There is still a capture-granularity difference: LIBERO/RoboDojo wrap low-level
control with `CapturingEnvClient` and populate official action records. RUABench
currently records tool-level before/after state via `EnvState.record_step()` and
separate native simulation events; its official `actions.jsonl` is not populated.
Thus model/tool correlation and native video/result capture are supported, but
an action-level RPent training export is not yet equivalent. `predictions.jsonl`
is also empty because no VLA prediction branch is enabled. Unsupported branches
are listed below rather than exposed as working features.

## Scope

One native RUABench episode per environment process across four named embodiments:
- `ruabench_panda_gripper` (single-arm Panda parallel gripper)
- `ruabench_dual_arx5_gripper` (dual-arm ARX5 parallel grippers)
- `ruabench_fr3_sharpa` (single-arm FR3 + 22-DoF Sharpa dexterous hand, tactile default on)
- `ruabench_dual_arx5_sharpa` (dual-arm ARX5 + 22-DoF Sharpa dexterous hands, tactile default on)

All four named environments share `observe`, `view_env_state`, `view_camera_meta`,
`back_project`, `point_at_pixel`, `move_pose`, `move_delta`, `rotate_wrist`,
`rotate_pitch`, `wait`, and `finish`. Dual-arm environments add `move_dual` and
named wrist cameras (`wrist_left`, `wrist_right`). Parallel-gripper environments
expose `set_gripper` and `release`; Sharpa dexterous-hand environments expose
`set_hand`, `grasp_hand`, and the readonly orientation helper `hand_quat`
(while omitting parallel-gripper tools and gripper width arguments). Upper-layer RPent runners (both standard `tools` mode and
code-policy modes that reflect `Toolkit` declarations onto `robo.<tool_name>`)
consume these exact tool schemas and docstrings directly. VLA, Dashboard,
Flash, exploration/reset and multi-environment scheduling are not implemented
here.

The physics owner continuously advances the existing task model and verdict.
RPC worker threads enqueue requests and may wait for completion. They never
call Isaac APIs, step the simulation or hold a lock used for stepping physics.
RPent retains its normal sequential tool execution and RPC read/write locking.

Environment startup/settling, model initialization and render warmup precede
episode time. Toolkit initialization obtains the first observation, starting
the episode **before** `Planner.solve()`. After that, inference, communication,
IK preparation, tool execution and idle time all consume the episode window.
An absent command holds the controller's current target; it does not pause time.
The existing realtime-lag limit invalidates overloaded runs instead of scoring
them as policy failures. Each environment process owns exactly one episode;
reset is deliberately unavailable during evaluation.

## Installation

Start with a working RUABench Isaac runtime and its downloaded assets. Use an
isolated environment when adding RPent planner dependencies; preserve the simulator's
NumPy/Torch constraints. RPent can run in a separate Python environment
from the simulator server. Both environments must be able to import RPent;
owned startup (`--task`) also reads task configs via RUABench in the planner
environment, while only the server needs Isaac and the cuRobo planner runtime.

From the RUABench checkout, use the recommended one-click installer (creates `.venv-rpent`, clones the pinned RPent commit under `.venv-rpent/src/RPent`, links all five adapters via `policy/agent/rpent/install.py`, and installs RPent with `--no-deps` into `.venv-isaac` when present; omit `--use-mirror` outside China):

```bash
bash scripts/install.sh rpent --use-mirror
```

If you prefer setting up the checkout and virtual environments manually:

```bash
git clone https://github.com/RLinf/RPent.git ../RPent
# Panda (#230/#252): 6afb524e9273b8f34eefdbb8c031b3160ef82e6c.
# Dual ARX5 gripper and both Sharpa embodiments (#262/#270): a0ce9cba25c2a09ab4f81b9285fe75f8c813f4a7.
git -C ../RPent fetch origin a0ce9cba25c2a09ab4f81b9285fe75f8c813f4a7
git -C ../RPent checkout FETCH_HEAD
python policy/agent/rpent/install.py ../RPent

# Planner environment (e.g. .venv-rpent): resolve RPent planner extras together with RUABench
python -m pip install --pre -e '../RPent[planner]' -e .

# Simulator environment (.venv-isaac): core only, preserving Isaac Sim pins
python -m pip install --no-deps -e ../RPent
```

Run the installation command using the interpreter/environment where you want
RPent available. Repeat the Python package installation for the simulator
runtime if the two environments differ. `install.py` links the
RUABench-owned adapters, checks the tested RPent commit, and refuses to overwrite
an unrelated existing adapter. Keep both checkouts in place.

## Automatic environment startup

The CLI supports both RPent lifecycle conventions. With `--env-endpoint`, it
borrows the configured server and does not own its process. Without an endpoint,
`--task` is required and the adapter starts a server through RPent's
`ProcessDaemon`, waits for readiness, validates metadata, and cleans up the owned
process after evaluation. Use the same graphics setup and asset environment
variables as a working native RUABench run; the child inherits them.

```bash
rpent --robot ruabench_panda_gripper --task C-TR-01 --scene warehouse --seed 0 \
  --timing-mode realtime --env-python /path/to/isaac-and-rpent/bin/python \
  --env-args='--depth --device-config /path/to/devices.yaml --planner-python /path/to/planner/bin/python' \
  --planner codex --model gpt-6-astra --reasoning-effort high \
  --output-dir outputs/rpent-owned --record-trajectory
```

`--timing-mode` defaults to realtime for owned startup. Optional `--difficulty` selects a difficulty preset (`offline`, `low` = `1/8x`, `medium` = `1/4x`, `realtime` = `1x`, or `custom` paired with `--time-scale`). Optional `--time-scale` sets simulation speed `ρ ∈ (0, 1]` in realtime mode (default `1.0`; forbidden with `--timing-mode offline` when `!= 1.0`, verified against server metadata on a borrowed endpoint, and never disclosed in the model prompt or LLM-visible tool metadata). `--env-args` is parsed into arguments, never executed as a shell command. Identity, mode, difficulty, time scale, output and policy-factory flags cannot be overridden there. Other native configuration, rendering and resource flags are passed through. `--env-python` defaults to the current interpreter; it must import RUABench, RPent and Isaac. A startup budget of 900 seconds covers server readiness and metadata initialization. The 120-second shutdown grace lets native results and videos flush before forceful cleanup. Override these with `--startup-timeout-s` and `--shutdown-timeout-s` if needed.
An explicit `RUABENCH_KIT_CACHE` is respected; otherwise the owned worker gets a
cache under its output directory. No ports, GPUs or files belonging to other
services are reclaimed.

Owned outputs include `ruabench-launch.json`, `environment-server.log`, native
artifacts under `environment/`, and RPent records in the parent output directory.
Task/scene/seed options configure owned startup; an existing endpoint already
has its episode configuration. On a borrowed endpoint, optional `--timing-mode`
asserts the server's mode and cannot change it.

Startup only prepares the simulator; it never advances a timed episode on behalf
of the model. Toolkit's first observation starts the clock. After that, realtime
physics runs independently during inference, RPC, planning and idle time. Owned
startup changes no task or timing rules. Offline retains its separate explicit
pause semantics.

## Start the environment separately

Use the interpreter and graphics setup from your working RUABench installation.
The server binds localhost only. All flags after `--` are normal RUABench episode
flags; the adapter defaults to realtime mode with external RPC control.
Use `--mode offline` after the separator for paused-planning validation.

```bash
python -m robots._ruabench_common.env_server --port 8785 -- \
  --task C-TR-01 --scene warehouse --seed 0 \
  --physics-hz 200 --joint-control-hz 200 --control-hz 20 \
  --camera-hz 20 --width 640 --height 480 --steps 6000 \
  --depth \
  --planner-python /path/to/planner/bin/python \
  --output outputs/rpent-conveyor-env
```

The example is a 200 Hz, 30-second interface probe matching the benchmark's default physics rate.
Use the benchmark-designated physics configuration for scored evaluations.
The output must be empty. Use a worker-specific `RUABENCH_KIT_CACHE` if your
runtime supports warm caches. Cold SDK/shader initialization can take much
longer than the actual episode; it is not model decision latency.

## Multiple environments and the shared control API

Set `num_envs: 2` in a copy of the runtime YAML and pass it to the server
with `--runtime-config /path/to/runtime.yaml` after `--`. Connect one client
per environment, with separate outputs:

```bash
rpent --robot ruabench_panda_gripper --env-endpoint http://127.0.0.1:8785 --env-id 0 \
  --planner api --model PROVIDER:MODEL --output-dir outputs/agent-env-0
rpent --robot ruabench_panda_gripper --env-endpoint http://127.0.0.1:8785 --env-id 1 \
  --planner api --model PROVIDER:MODEL --output-dir outputs/agent-env-1
```

Run those clients in separate terminals. All clients must start before the
shared episode clock advances. `--env-id` binds metadata, inherited client
methods, observations, actions and finalization to the selected environment.
Mutating RPC calls serialize per environment, so an action waiting for physics
cannot block another environment from submitting its action. Finishing or
closing one environment does not stop its peers.

Agent and VLA controllers use the same native bridge for `observe`,
`motion_state`, `execute`, `gripper`, `wait`, `finish` and `close`. Agent path
planning uses `plan_path` on that selected environment. Metadata includes
`env_id`, `episode_id`, action units/bounds, and `clock_scope`. Stale episode
IDs are rejected when supplied. Remote reset is evaluation-owner-only;
local SDK owners can use `reset`, `step`, `chunk_step`, `run` and `close`.

The RPent compatibility methods `get_action_spec`, `step` and `chunk_step`
use flat action vectors, with gripper width in meters as the final element.
They support `joint_abs`, `joint_delta`, `ee_abs` (XYZ + WXYZ quaternion),
and `ee_delta` (XYZ + rotation vector). Each action lasts `1 / control_hz`.
Step results follow `(observation, reward, terminated, truncated, info)`.
`execute` accepts native action mappings; the SDK retains its batched inputs
and outputs. These transport formats share execution semantics, but are not
interchangeable payloads. Delta chunks use the chunk-start reference;
`return_all_frames=True` is supported for absolute chunks, and rejected for
multi-action delta chunks to avoid silently changing that reference.

Offline pauses the shared physics clock whenever an active client needs input.
Realtime keeps advancing during inference. Multiple environments in one process
share that clock; use separate processes for independently advancing clocks.
A shared VLA inference server may serialize predictions; environment routing
alone does not provide batched model inference. Native results remain under
`env_N/`; VLA prediction timings are in `env_N/policy-events.jsonl`.

## Five-second acceptance probe (no LLM)

In another terminal, using the RPent environment:

```bash
python -m robots._ruabench_common.probe \
  --env-endpoint http://127.0.0.1:8785 \
  --output outputs/rpent-conveyor-probe --require-depth --exercise-motion
```

The probe uses the actual RPent Toolkit and RPC interface. It obtains image A,
waits five wall-clock seconds **without issuing another request**, and obtains
image B. It records image IDs, capture simulation times, wall time and image
difference. With `--exercise-motion`, it also requests a small upward hand
movement and a gripper-width change. It then ends its attempt and shuts down
the server. This is interface verification, not a benchmark task-success run,
and it does not call a language model.

Use `--exercise-all` instead of `--exercise-motion` to additionally test small
world-yaw and world-X tilt rotations, simultaneous position/orientation return,
and release. The six controls use the official RPent Toolkit/RPC path. Results
include actual convergence errors and sampled position drift. Allow enough
episode time for these extra commands; the example's 30-second budget may be
insufficient on a slow host, and the task can still terminate independently.

Review `probe.json`, `before-main.png`, `after-main.png`, their wrist views,
and the native continuous videos under `env_0/video/`. Image differences alone
can come from rendering noise: inspect actual parcel motion in the continuous
video and the native diagnostic event trace. That private trace is not sent
to the policy. Also check native `result.json` for validity and realtime lag.

## Run the official RPent planner

Start a **new** environment process/output for each attempt, then:

```bash
rpent --robot ruabench_panda_gripper --env-endpoint http://127.0.0.1:8785 \
  --planner api --model PROVIDER:MODEL \
  --output-dir outputs/rpent-agent --max-turns 100 --planner-timeout-s 4800
```

Configure the selected model's credentials through official RPent settings.
This command can incur model usage charges. The adapter uses a run-local memory
directory and does not automatically download task skills. The environment
endpoint is borrowed; after finalization, the caller remains responsible for
shutting it down. Each controller requests its episode's final receipt on
connection. After the group finishes cleanup, the server keeps archived verdicts
available until all slots acknowledge receipt or the retention deadline elapses.
For borrowed groups, set the server's `--final-evaluation-timeout-s` before the
native `--` separator to cover the longest peer run and controller inference
(default 5400 seconds). The same budget bounds a finished slot's wait for the
group archive. Legacy clients retain their 30-second grace. The first poll
after controller work supplies its timing receipt, so waiting for a peer to
finish or acknowledging delivery does not add controller time. If that first timing receipt is
lost, the client retries the archive read and preserves the verdict with
unknown controller drain time.

`ruabench-result.json` records native `environment_success` separately from the
model's `finish_result`. `environment_metrics.environment_status` also retains
native validity, outcome and action rejection details, even without a model
finish call. Inspect these fields before scoring; declaring success cannot
change RUABench's verdict.
Tool observations and PNGs use official RPent `EnvState` artifacts. The native
runtime separately records continuous video and simulation events.

The Codex backend can use its existing local login/configuration:

```bash
rpent --robot ruabench_panda_gripper --env-endpoint http://127.0.0.1:8785 \
  --planner codex --reasoning-effort low \
  --output-dir outputs/rpent-codex --max-turns 100 --planner-timeout-s 4800 --record-trajectory
```

Select a reasoning setting supported by your configured model. See
`VALIDATION.md` for the tested live-model runs.

## Codex trace compatibility

The pinned official importer accepts native trace schema 1, while current Codex
SDK runs can write schema 2. RUABench's `trace_compat.py` validates the envelope,
referenced payload shape and IDs, then reuses the pinned RPent record import
helpers. This runs from Toolkit cleanup **after the native episode has ended**
and before the official task export, never in the physics or tool-action loop.
RPent core and original trace files are not patched or rewritten. Non-Codex runs
and runs without task capture skip this step.

New runs export the repaired model/tool associations through the normal
`trajectories/<task-id>/planners.jsonl` and related RPent files. The original
importer warning remains recorded; `codex-compat.json` and the run result's
`stats.ruabench_codex_compat` report the subsequent repair separately. Matching is
by recorded call IDs, not by temporal proximity. `association_complete` means
all captured calls were linked; `complete` also checks model payloads and
terminal events. Missing or interrupted calls stay marked incomplete. Trace
capture quality does not override native task success or runtime validity.

Existing recordings can be checked without a model call or simulator:

```bash
python -m robots._ruabench_common.trace_compat \
  --trajectory /path/to/old-run/trajectories/TASK_ID \
  --output /path/to/new-correlation-audit.json
```

This offline command reads the old unlinked-call file and raw traces, writing
only a separate correlation audit. It does not overwrite old trajectories or
claim to regenerate missing model content. Its output must be new and outside
the source trajectory. Automatic full export repair applies to new recorded runs.

## Coordinate and timing contracts

- `--depth` enables RGB-D in the environment; omitting it preserves the task's
  existing camera setting. `--no-depth` explicitly disables it. RGB and depth
  share a render snapshot. Observations include pinhole intrinsics and the
  capture-time world pose for each camera, including the moving wrist camera.
  Depth is optical-axis distance in metres, not radial range; camera poses use
  OpenGL axes (right, up, backwards).
- `point_at_pixel(camera, u, v, frame_id)` converts an integer pixel in the
  **last observed** `main` or `wrist` image to `xyz_base_m`. It reads cached
  sensor data without RPC, observation refresh or motion. A mismatched frame
  ID, invalid depth or out-of-bounds pixel returns an error; it does not search
  neighbouring pixels. The result is a visible surface point at capture time,
  not an object centre, grasp pose or guarantee of reachability. Transparent
  surfaces and occlusion can make depth unsuitable; inspect both views.
  Raw float depth arrays are saved as official RPent `main-depth.npy` and
  `wrist-depth.npy` step artifacts, alongside the RGB images and calibration.
- Motion tools use full cuRobo planning followed by RoboDojo-style waypoint
  sampling. `move_pose(xyz=..., target_quaternion=..., ...)` plans to world metres
  and explicit wxyz orientation, and `move_delta(dxyz=..., ...)` plans short relative
  world-frame offsets. Rotations retain
  RUABench's radian convention. The controlled point is `panda_hand`, not fingertips.
- A dedicated native planner process uses measured joints, robot self-collision
  and an axis-aligned bounding box of the fixed table slab. It does not receive
  task object poses, held-object geometry, task-specific logic or interception timing.
  Search budgets follow the inspected RoboDojo runtime: 32 IK seeds, 4 trajectory
  seeds and 5 attempts. Planning tolerances are 1 mm and 0.02 rad to support
  the 2 mm diagnostic arrival check. The Franka model and joint limits remain RUABench's.
- `substeps` is 25 by default; 10, 5 and 1 are available for smaller corrections.
  At most that many evenly spaced path points are executed; 1 selects the endpoint.
  Each point commands one control interval (0.04 s at 25 Hz). This does not preserve
  cuRobo's original timing and subsampling can skip detours. `completed` means
  selected commands ran; `converged` and final measured errors report arrival
  separately. Rotation position drift is checked only at sampled feedback.
- Path planning runs asynchronously to physics. Realtime keeps advancing during
  planning and RPC; offline pauses during planning and between commands. Both
  modes advance during waypoint execution. A failed plan returns `plan_failed`
  without issuing a new path; the Planner can observe and adjust.
- `gripper=-1` opens and `+1` closes. Movement tools retain the current gripper
  command when omitted. `set_gripper(steps=...)` and `release(max_steps=...)`
  hold the measured arm for steps/control_hz seconds. Finger gap does not prove grasp.
- `view_env_state(step=-1)` reads the latest recorded state; it does **not**
  refresh. `view_camera_meta` and `back_project` read calibration/depth from the
  selected recorded step, including old wrist poses. `back_project` returns
  world coordinates; its optional region mode returns XY bounds' midpoint and
  median Z after valid-depth/world-Z filtering. Camera names are `agentview`
  and `wrist` on single-arm environments, or `agentview`, `wrist_left`, and
  `wrist_right` on dual-arm environments. Use actual saved image dimensions; there is one native resolution,
  not LIBERO's separate high/low maps. No SAM/segmentation service is installed.
- This replaces the earlier small-step IK servo signatures (`max_steps`,
  `step_clip`, pitch/yaw arguments to `move_pose`). No OSC gains or task-specific
  strategies are added. VLA and WAM tools remain unimplemented.
- Image time is `captured_sim_time_s`; robot state has its own `sim_time_s`.
  Measured `hand_position` and `hand_quaternion` are world-frame quantities;
  they are in the same world frame as `move_pose` and `move_delta`.
  The renderer is asynchronous. A returned image is the latest completed frame,
  not a claim that capture happened at the instant of the RPC response.
- An old observation from the same episode is allowed. No object tracking or
  hidden ground-truth position correction is performed.
- Client timeout aborts the attempt because action execution may already have
  started. Do not retry an action blindly on transport errors.
- Task object identities/positions and hidden task internals are not
  included in public observations. This is an API boundary, not an OS sandbox
  for code agents with unrestricted filesystem access.

## Dexterous hand and opt-in tactile interface

- On dexterous hand profiles (`supports_gripper_width=False`, such as single-arm
  `fr3_sharpa` and dual-arm `arx5_sharpa`), width-based `gripper=...`,
  `set_gripper` and `release` are rejected (and omitted from the named Sharpa
  toolkits). Use `set_hand(fingers={...}, thumb_oppose=..., spread=..., ...)`
  or `set_hand(positions_rad=[...], ...)` with 22 joint targets in
  the selected arm's `hand_joint_names` order, and compute asymmetric palm/jaw
  orientations with `hand_quat(approach_dir=..., jaw_dir=...)`.
- Passing `--tactile-feedback` (enabled by default on `ruabench_fr3_sharpa` and
  `ruabench_dual_arx5_sharpa`; forwarded automatically on owned
  startup or read from `env.get_env_meta` on borrowed endpoints) attaches
  per-arm external-only PhysX `ContactSensor` readings (subtracting same-robot
  rigid-body self-collisions at 200 Hz, zero task-object privilege) and enables:
  - `grasp_hand(style="open"|"pregrasp"|"pinch_pregrasp"|"pinch"|"power",
    aperture_m=..., closure=..., max_contact_force_n=..., steps=15, ...)`: order- and handedness-independent
    Sharpa Wave01 synergies (`pinch` defaults to `6.5 N`, `power` to `10.0 N`)
    with 200 Hz per-finger compliant force tracking and active post-grasp hold
    across subsequent arm trajectories until the next hand command.
  - `tactile` feedback in `robot_state.tactile` (and per-arm
    `robots.<arm_id>.state.tactile` in dual-arm tasks; always read the specific
    arm's state in dual-arm tasks) plus motion/hand tool replies, including
    `in_contact`, `total_force_n`, `peak_total_force_n`, `active_fingers`,
    `by_finger.<digit>.{in_contact, force_n, peak_force_n, force_local_n}`,
    `stopped_fingers`, and pure-FK world-frame
    `hand_geometry.{pinch_center_m, pinch_offset_from_tool_m, thumb_tip_m,
    index_tip_m, pinch_aperture_m}` for exact wrist-to-pinch alignment
    (`xyz_target = p_obj - pinch_offset_from_tool_m` at the current
    `hand_quaternion`).
  - Guarded empty-hand approach via `move_pose(..., stop_on_contact_n=...)` /
    `move_delta(..., stop_on_contact_n=...)`, which halts remaining waypoints
    with `stop_reason="contact_stop"` and `stopped_on_contact=True` when
    external contact reaches the threshold (use only on blind empty-hand
    approaches toward flat surfaces; omit while carrying cargo or descending to
    bracket handles, rims, cups, or eggs).
- When `--tactile-feedback` is enabled, `InteractivePathPlanner` clamps passive
  PhysX finger stop deflections within `0.08 rad` when building locked hand
  collision states for cuRobo, while keeping commanded `hand_abs` joint limits
  and default (non-tactile) `1e-4 rad` planner validation unchanged.

## Checks

Normal RUABench imports and unit tests do not require RPent. With the pinned RPent
checkout installed and the adapter linked, also run its contract tests:

```bash
python -m pytest tests/unit/test_interactive.py tests/unit/test_fr3_planner_model.py
python -m pytest policy/agent/rpent/tests
python -m ruff check ruabench/runner/interactive.py \
  ruabench/runner/parallel.py ruabench/env/planner/actions.py policy/agent/rpent \
  tests/unit/test_interactive.py tests/unit/test_fr3_planner_model.py
```

The native probe is a separate required check. CPU test doubles cannot establish
that Isaac physics/rendering continues during the five-second observation gap.


## Recoverable IK rejection

A normal cuRobo solve with no accepted solution returns `ik_no_solution`.
For an interactive episode with an awaiting command, the executor cancels the
remaining chunk, holds measured arm joints and preserves the existing gripper
command. RPent receives a tool error with `recoverable=true`, `converged=false`,
the error code, robot feedback and fresh observation. Its Planner can observe and
choose another target; the environment keeps advancing during recovery. Already
executed motion is not rolled back. The adapter does not automatically retry.

Only this typed solver outcome is recoverable. Worker/transport failures, native
terminal conditions and realtime-lag limits retain their existing semantics.
Runs without the interactive bridge retain their terminal-error handling.
To exercise a deliberately unreachable target followed by a reachable retry,
add `--exercise-recovery` to the probe invocation. This is a control diagnostic,
not a successful benchmark episode.


The synchronized adapter uses upstream `RUABenchEnvironment` (`feat/Isaac`
`9a502a0c1`). The previous small-step IK controller passed a default-200-Hz CPU probe with
RGB-D and error recovery. That historical result does not validate the new
full-path controller; see VALIDATION.md for separately recorded checks. The older
100-Hz examples remain diagnostic settings, not benchmark defaults.


## Paused-planning baseline and full-task budgets

The RUABench default is 4800 seconds (80 minutes), explicitly selected for this
adapter; it is not claimed to be the upstream LIBERO default. Official RPent's
[CLI reference](https://rpent.readthedocs.io/zh-cn/latest/rst_source/guides/cli.html)
documents a 1200-second fallback when no timeout option or applicable environment
variable is set. The [LIBERO Long reproduction command](https://rpent.readthedocs.io/zh-cn/latest/rst_source/simulators/libero.html)
explicitly uses 5000 seconds, 100 turns and 10000 environment steps with
GPT-5.5/xhigh. Its Astra summary uses Codex/Astra/low; our existing comparisons
used Astra/high. These are different configurations, not interchangeable results.
`--max-tokens` applies only to the API planner, not this Codex backend. The
RUABench adapter sets its own timeout default; use explicit `--planner-timeout-s`
to override it. Historical 1200-second recordings retain their original metadata.


`--mode offline` pauses physical and task time between client commands and during
path planning. Motion still advances both physics and task processes. Explicit
`wait(seconds)` waits simulated seconds in both `offline` and `realtime` modes
while holding the current arm command (with RPC/bridge timeouts automatically
scaled by `1 / time_scale`); ordinary policy reasoning or image inspection does
not pause `realtime` time. Offline observations render the current state without
taking an extra physics step. Realtime remains the default, and does not gain
any pause from this implementation.

`waited_s` measures simulation time from the server's acceptance of the wait.
It is null when the connected server predates duration reporting.

Full-task Planner defaults are 100 turns and a 4800-second wall-clock cap; both
can be explicitly overridden. They do not extend the task's native simulated
time limit. Keep these budgets and the model/reasoning setting identical in a
paired offline/realtime comparison. CLI/SDK model-specific limits still apply.

Motion tools now use the full-path sampling contract above, replacing the earlier
LIBERO-style iterative IK servo. The default is at most 25 path points, with
12 mm / 0.05 rad arrival checks for translation and combined pose, and 0.02 rad
for rotation. These are feedback thresholds, not task success tolerances or
guarantees of reaching the target. A paused-mode success does not establish
realtime success.


## Shared tool contract and mode-specific timing

In `robot_spec.py`, the adapter registers `prompts/system.py` and `prompts/user.py`
as the system and user factories of the official `PromptBundle`. The system prompt
selects the timing instructions. The user prompt asks the planner to observe the
scene and read the task instruction.

Both evaluation modes use the same prompt sections for observation, geometry,
localization, manipulation, moving targets, motion, parameters, gripper, waiting,
outcomes and access boundaries. Only the
`TIMING` section differs. For a borrowed endpoint, the runner reads
`env.get_env_meta` before rendering prompts and selects the actual server mode.
Owned startup renders using its launch mode, then validates server metadata
before Toolkit creation. These metadata checks do not start the episode.
Runtime initialization rejects a mode mismatch in either case.
The initial Toolkit observation still starts the episode before model reasoning.

The prompt and tool schemas describe fixed targets, path sampling, measured
residuals and duration-based waits. A wait supplies no intermediate observations
or object-arrival trigger. A completed call is distinct from motion convergence,
a verified manipulation and native task success. No fixed waiting schedule,
task-specific target coordinates or required observation cadence is supplied.
`finger_mid_position` is explicitly identified as a finger-link origin midpoint,
not a calibrated contact centre. Tool execution and all task predicates are
unchanged by these documentation updates.

The shared manipulation guidance adapts the perception/approach/recovery structure
from official RPent's `robots/libero/prompts/evaluate.py` and
`robots/libero/guides/strict_hybrid_guide.md` at revision
`f2e6b1dc5ee61e16bfaef7789eeb40bb31673ac3`. It describes identifying the intended
object, approaching with clearance, descending, explicitly closing, verifying a
lift, carrying, placing and recovering from a missed grasp. It does not add Pi0,
task memories, seed-0 recipes, hidden coordinates or fixed grasp schedules.
Contact tasks can use their appropriate approach rather than following a
pick-and-place recipe. Moving-target guidance accounts for observation age and
approach time without providing an automatic tracker or intercept primitive.
This prompt revision requires new rollouts to assess behavioral improvement;
the earlier full-path videos used the previous prompt.
