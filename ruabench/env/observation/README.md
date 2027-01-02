# Policy observations

The benchmark selects RGB or RGB-D (`--depth`) before an episode starts.
[ObservationManager](manager.py) assembles metadata and observations for that
episode. [Renderer.snapshot_view](../camera/render/renderer.py) returns owned
images. The [interactive runner](../../runner/interactive.py) decides
when to synchronize a frame. Reading the observation never advances physics.

## Reading from the runner

Run this code in a trusted client thread while the simulation owner services
the interactive queue. Use `group.select(env_id)` to select a bridge in a batch.

```python
metadata = bridge.get_policy_metadata()  # waits for setup, leaves the clock stopped
obs = bridge.call("observe_policy")  # first request starts the episode

for camera_id, spec in metadata["cameras"].items():
    view = obs["vision"][camera_id]
    rgb = view["rgb"]
    if spec["depth_enabled"]:
        depth_m = view["depth_m"]
    frame_age_s = obs["timestamp"] - view["timestamp"]

for arm_id, spec in metadata["robots"].items():
    arm = obs["state"][arm_id]
    joints = dict(zip(spec["joint_names"], arm["joint_pos"], strict=True))
    velocities = dict(zip(spec["joint_names"], arm["joint_vel"], strict=True))
    if spec["has_joint_torque_sensors"]:
        torques = dict(zip(spec["joint_names"], arm["joint_torque_nm"], strict=True))
    effector = arm["end_effector"]
    if spec["end_effector"] == "hand":
        finger_rates = dict(zip(spec["hand_joint_names"], effector["joint_vel"], strict=True))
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
| `cameras[id]` | `resolution` as [width, height], pinhole `intrinsics` as a 3×3 matrix in pixels, nominal `fps`, `clipping_range_m` as [near, far] in metres and `depth_enabled` |
| `robots[id]` | Robot `model`, `ee_link`, `base_pose`, ordered `joint_names`, `joint_limits_rad`, `has_joint_torque_sensors` and `end_effector` (`gripper` or `hand`) |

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
| `state[id]` | Sample `timestamp`, measured arm `joint_pos` (rad) and `joint_vel` (rad/s), `ee_pose` of the declared link and measured `end_effector` |

RGB is an owned H×W×3 uint8 array. Each camera has its own clipping planes.
With depth disabled, `depth_m` is `None`. A missing depth image with depth enabled
fails the read. Enabled depth is an H×W float32 array in metres
along the optical axis. Zero marks a missing, nonpositive or nonfinite value.
The 4×4 `camera_to_world` matrix maps OpenGL camera points to the local
episode world (+X right, +Y up, −Z forward in camera coordinates). To back-project
a valid depth d at pixel centre (u,v), use the camera point
`[(u-cx)*d/fx, -(v-cy)*d/fy, -d, 1]` as a column vector.

Arm `joint_pos` and `joint_vel` follow `joint_names`. When
`has_joint_torque_sensors` is true (Panda, FR3 and ARX5), `state[id].joint_torque_nm`
reports the [simulated joint loads projected onto the motion axes](https://docs.isaacsim.omniverse.nvidia.com/5.1.0/sensors/isaacsim_sensors_physics_articulation_force.html)
in that same order, in N·m. Positive torque acts along the positive joint axis.
The flag describes the simulated observation capability. Loads include the
effects of drives and constraints, so they can differ from commanded effort
at a velocity limit. The supplied arms disable gravity on the robot links,
excluding their own weight. ARX5 uses the same ideal simulation measurement
as the other arms. It does not reproduce the hardware motor-current estimate.
Finger and tool joint torques are excluded.

Base and tool poses use `position_m` and `orientation_wxyz` in that same
episode world. Grippers report `width_m`. Hands report `joint_pos` (rad)
and `joint_vel` (rad/s) under `end_effector` in `hand_joint_names` order,
including when tactile feedback is disabled. These are simulated joint rates.
Wave01 firmware feedback and filtering have not been validated on hardware.
All joint measurements share one physics sample.
The current all-link contact summaries, applied efforts and derived hand
geometry are excluded, even if native tactile feedback is enabled.

## Fingertip sensing

FR3 and both ARX5 Sharpa hands enable fingertip feedback by default.
The public pad sensors operate independently of native whole-hand contact
control. Native control keeps its previous defaults (on for FR3, off for
dual ARX5). Explicit `--tactile-feedback` and `--no-tactile-feedback` select
both paths. A frozen layout with only `tactile_feedback` applies it to both.
New layouts record `fingertip_feedback` when the settings differ.
When enabled, each hand
advertises `tactile_pads` in its metadata, mapping each finger to a pad link.
Grippers and hands with feedback disabled omit both the map and the readings.

```python
for arm_id, spec in metadata["robots"].items():
    for finger, link in spec.get("tactile_pads", {}).items():
        pad = obs["state"][arm_id]["end_effector"]["tactile"][finger]
        force_n, torque_nm = pad["force_n"], pad["torque_nm"]
```

Each vector has three components in XYZ order at the arm sample timestamp.
Force and torque use the local axes of the `*_elastomer` link identified
by `tactile_pads`, following the [SharpaDex frame convention](https://huggingface.co/datasets/Sharpa-Robotics/SharpaDex-v1.0).
Torque is taken about the link origin. The benchmark resolves each pad's
fixed joint rotation at initialization and requires coincident origins.

The values model the load the pad transmits to its support. They negate
the [PhysX incoming joint wrench](https://nvidia-omniverse.github.io/PhysX/physx/5.5.1/docs/Articulations.html#link-incoming-joint-force)
and include inertial loads and physical self-contact. The simulation uses
an ideal six-axis sensor without hardware noise or calibration. A nonzero
reading alone cannot establish contact with a task object. No other link
wrenches, contact locations, object identities or peak values are published.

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

Run `python -m pytest tests/test_*observation.py` for CPU contract checks.
