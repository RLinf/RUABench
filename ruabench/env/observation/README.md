# Policy observations

Enable RGB-D with `--depth` for policy reads. [ObservationManager](manager.py)
assembles the metadata and observation for each episode. Each image comes from
[Renderer.snapshot_view](../camera/render/renderer.py) with its own RGB and
depth arrays. The [interactive runner](../../runner/interactive.py) decides
when to synchronize a frame. Reading the observation never advances physics.

## Reading from the runner

Run this code in a trusted client thread while the simulation owner services
the interactive queue. Use `group.select(env_id)` to select a bridge in a batch.

```python
metadata = bridge.get_policy_metadata()  # waits for setup, leaves the clock stopped
obs = bridge.call("observe_policy")  # first request starts the episode

for camera_id, spec in metadata["cameras"].items():
    view = obs["vision"][camera_id]
    rgb, depth_m = view["rgb"], view["depth_m"]
    frame_age_s = obs["timestamp"] - view["timestamp"]

for arm_id, spec in metadata["robots"].items():
    arm = obs["state"][arm_id]
    joints = dict(zip(spec["joint_names"], arm["joint_pos"], strict=True))
    effector = arm["end_effector"]
```

Only pass the returned metadata and observations to a policy. The bridge is
trusted infrastructure. Its native methods, action replies, errors and evaluation
records can contain private data. Keep them on the benchmark side. This read
interface does not isolate arbitrary Python code running in the same process
or implement a network transport. Closed episodes reject policy reads, including
pending reads, so a cached native terminal record cannot become an observation.

## Metadata

| Field | Meaning |
| --- | --- |
| `version` | `ruabench.observation.v1` |
| `control_hz` | Nominal control frequency in Hz |
| `cameras[id]` | `resolution` as [width, height], pinhole `intrinsics` as a 3×3 matrix in pixels, nominal `fps` |
| `robots[id]` | Robot `model`, `ee_link`, `base_pose`, ordered `joint_names`, `joint_limits_rad` and `end_effector` (`gripper` or `hand`) |

Grippers report `gripper_max_width_m` for the full opening. Hands report
`hand_joint_names` and `hand_joint_limits_rad`. Each position limit is a
[lower, upper] pair in radians in the corresponding joint name order.
The limits come from the initialized robot used for action validation.

Use the configured arm and camera IDs even for a single arm. An arm ID routes
observations and actions within an episode. Single-arm Panda and FR3 + Sharpa
episodes use `arm`. Dual-arm episodes use `left` and `right` regardless of
dictionary order. Use the same IDs as keys in the action payload's `arms`
mapping. Select the robot description by `model`. For example, the tomato
harvesting task uses `arx5_harvest_shears` on the left and `arx5` on the
right. Both use the `gripper` width interface.
Match joints by name to the declared order, even if a URDF lists them in a
different order. The `ee_link` names the link measured by `ee_pose`. On
ARX5 this is `link6`, which differs from the gripper's grasp centre `tcp`.

When upgrading from a checkout that used `panda` as the single-arm ID,
refresh the public layouts with `bash scripts/download_layouts.sh`. Use
`robots/fr3_sharpa_single.yaml` for the FR3 configuration.

Dual wrist views have distinct IDs. The native compatibility alias for the
primary wrist is omitted.

## Observation

All times are simulation seconds relative to the start of this episode. Realtime
reads use the latest completed frame. Two reads can share a frame while the
robot moves. Offline reads follow the existing frame synchronization rule and
do not advance physics.

| Field | Meaning |
| --- | --- |
| `timestamp` | Simulation time when the owner assembles the observation |
| `instruction` | Selected task instruction for this episode |
| `vision[id]` | `frame_id`, capture `timestamp`, `rgb`, `depth_m` and the same frame's `camera_to_world` |
| `state[id]` | Sample `timestamp`, measured arm `joint_pos` in radians, `ee_pose` of the declared link and measured `end_effector` |

RGB is an owned H×W×3 uint8 array. Depth is an H×W float32 array in metres
along the optical axis. Zero marks a missing, nonpositive or nonfinite value.
The 4×4 `camera_to_world` matrix maps OpenGL camera points to the local
episode world (+X right, +Y up, −Z forward in camera coordinates). To back-project
a valid depth d at pixel centre (u,v), use the camera point
`[(u-cx)*d/fx, -(v-cy)*d/fy, -d, 1]` as a column vector.

Base and tool poses use `position_m` and `orientation_wxyz` in that same
episode world. Grippers report `width_m`. Hands report `joint_pos` in radians
in the declared hand order. No action target substitutes for a measurement.
The current all-link contact summaries, applied efforts and derived hand
geometry are excluded, even if native tactile feedback is enabled.

## Native SDK batches

The [native SDK](sdk.py) assembles batches for trusted environment clients.
`env.observe()` supports RGB-D, RGB only and no camera. It returns batched
`proprio`, `images`, `instruction` and `task_description`.
Use `env.observation_spec` for their shapes and data types. SDK `tcp_pose`
uses the robot base as its reference frame. Policy `ee_pose` uses the
episode world. Native SDK depth has a trailing singleton channel and a
`depth_valid` mask. Both paths use the same missing-depth convention.

A stopped environment keeps its last image and proprioception until reset.
The owner copies image data for local reads. For shared-memory replies the
receiver makes the copy and applies the same frozen rows. The trusted
native control request can include additional robot and task information.
Only forward the policy payloads described above to external policies.

## Design reference

Like [RoboDojo's ObsManager](https://github.com/RoboDojo-Benchmark/RoboDojo/blob/c178b386181aba4caeed02c4b64d7df7d8401a38/env/observation_manager/obs_manager.py#L95-L214),
RUABench centralizes observation construction and groups images by camera.
Static calibration travels once so clients can prepare before the clock starts.
Separate sample times make asynchronous image and robot updates visible.
A common arm ID connects each measurement to its joint order across embodiments.
Action history and evaluation results stay outside the sensor interface.

Run `python -m pytest tests/test_policy_observation.py tests/test_sdk_observation.py` for CPU contract checks.
