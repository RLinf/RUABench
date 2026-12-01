# Integration validation

Latest validated upstream baseline: `9a502a0c1` (`feat/Isaac`, 2026-11-16).
The newest section records the full-path controller separately from the earlier
small-step IK controller. Historical passing probes do not validate later changes.

Validated against RBench base `ccf95836e` and official RPent
`f2e6b1dc5ee61e16bfaef7789eeb40bb31673ac3`.

## Native interface probe

Task `C-TR-01`, warehouse, seed 0, one Panda arm; CPU physics 100 Hz,
control 25 Hz, cameras 20 Hz, 640 × 480. These are probe launch options,
not changes to benchmark task defaults or an endorsement of a scored protocol.

- Policy-side sleep: 5 seconds, with no RPC requests during the sleep.
- Wall interval including the second observation request: 5.4417 seconds.
- Image capture simulation-time interval: 5.45 seconds.
- Private diagnostic trace confirms parcel 2 moved approximately 0.1200 m.
  These positions were used for verification only, never sent to RPent.
- A 1-second hand movement completed; measured upward displacement 9.30 mm
  for a 10 mm command.
- A 0.5-second gripper command completed; measured gap changed from 80.00 mm
  to 40.41 mm for a 40 mm command.
- Native run valid, maximum wall/simulation lag 0.0511 seconds, below the
  unchanged 0.25-second limit. Continuous main and wrist videos were recorded.
- Native outcome `agent_finished`: this probe deliberately stops without
  solving the package task. It is not a benchmark success or a VLA result.

The initial cold-cache attempt timed out during renderer startup. A subsequent
200 Hz CPU attempt exceeded the existing realtime-lag limit and was invalidated.
The 100 Hz probe passed using warmed, isolated Kit caches. Full benchmark
frequency/capacity qualification remains separate work.

## Automated checks

- 101 RBench tests passed across interactive communication, motion, VLA and
  parallel runtime contracts; 5 explicitly deselected after investigation.
- The 5 exclusions are 3 existing task-asset configuration cases missing local
  scene YAMLs (`task49_conveyor_portable.yaml`, `task47_pool_v4.yaml`,
  `packing_conveyor.yaml`), and 2 launcher mocks that fail against the unmodified
  base runtime as well. They are not counted as passing.
- 8 tests passed using the pinned official RPent: registration, observation
  artifacts, pose validation, native verdict separation, reset prohibition,
  execution failures, and the official API Planner loop using `TestModel`.
- Ruff and `git diff --check` passed for the changed code.
- RPent CLI discovers `rbench`; CLI help, installation and native server entry
  points were exercised.

## Live model validation

The unmodified official `CodexPlanner` was exercised with the locally configured
`gpt-6.1-sol`, using `reasoning_effort=low`. Model calls consume model usage;
this is distinct from the credential-free probe and unit tests above.

The diagnostic model itself called `observe`, `wait(5)`, `observe`, `move_to`,
`set_gripper` and `finish`. Both camera images were returned by the tools.

- The two explicit observations were captured at 12.25 and 24.75 seconds.
  Their 12.50-second separation includes the requested 5-second wait plus
  model/tool latency; it is not a claim of a 12.50-second sleep.
- The 10 mm lift measured 9.30 mm immediately and 9.97 mm after settling.
  The gripper measured 40.41 mm for a 40 mm command.
- Native validity remained true, with maximum realtime lag 0.0282 seconds.
- The model deliberately ended with `stuck` because this was an interface
  diagnostic. The native outcome was `agent_finished`, not task success.

A separate episode used the normal official CLI and the original C-TR-01
instruction (warehouse, seed 0). One commanded move completed. The next
base-frame target `[0.85, -0.45, 0.18]`, quaternion `[0, 1, 0, 0]`, returned
`IK target has no accepted solution`. Native termination was
`agent_invalid_action`, `valid=false`, with no infrastructure error. Maximum
lag was 0.0275 seconds. This is a model-selected pose rejected by the native
controller, not evidence of a solved task or an RPC timing failure. Neither
task assets nor success conditions were changed. Both runs used the diagnostic
100 Hz launch configuration above and are not scored benchmark results.

The resulting adapter follow-up preserves native validity, outcome and action
errors in final metrics, including when the model never calls `finish`.
The updated communication tests passed (8 tests), as did the updated official
RPent contract tests (10 tests). Ruff and whitespace checks passed again.

### Backend compatibility notes

- RPent's default Codex reasoning setting `none` was rejected by this model.
  The supported `low` setting worked; no RPent core patch was made.
- With Codex SDK 0.169.0, official RPent's trace importer rejects trace schema 2.
  Tools and evaluation finalization still work, and raw SDK traces, public
  observation records and continuous native videos are retained. The unified
  imported Codex trajectory is incomplete; it must not be reported as complete.
- The first local diagnostic harness used an incorrect summary serializer.
  Its report was reconstructed from the successfully saved official `task.json`
  and native records; no physics rerun or fabricated tool result was used.

Still unverified: successful task completion by a live frontier model, VLA models,
Dashboard/Flash/exploration, and multi-environment throughput. These are not
claimed capabilities of this first adapter.

## RGB-D follow-up (2026-11-16)

The opt-in `--depth` switch now passes through normal RBench configuration
resolution. The adapter exports capture-aligned camera calibration, saves float
depth artifacts, and exposes a readonly `point_at_pixel` tool. No task assets,
expert scripts, success thresholds or default camera settings were changed.

- 84 focused tests passed: official RPent contracts, RGB-D geometry, interactive
  communication and camera contracts. Checks include world/base rotation,
  OpenGL versus image axes, optical-axis depth, invalid depth, frame mismatches,
  main-only calibration, and absence of an RPC or implicit observation refresh
  during a pixel query. A saved depth artifact was loaded and compared exactly.
- The broader motion/parallel/VLA run initially had 88 passes and 11 failures.
  Six failures were missing `pxr` in the RPent-only test environment; all six
  passed on rerun in the existing USD test environment. The other five are the
  same three missing scene configurations and two base launcher mocks documented
  above. They remain excluded from any passing claim.
- Native 640 × 480 RGB-D startup timed out before receiving a frame.
- A second native attempt at 320 × 240, 10 Hz cameras and 100 Hz physics did
  return real main/wrist RGB-D through the official RPent RPC and Toolkit.
  Both pixel queries returned finite robot-base coordinates using frame 1's
  calibration; RGB images and raw depth artifacts were saved.
- That second attempt was invalidated at simulation time 0.3 seconds with
  `renderer bounded queue full: 2/2 pending, oldest snapshot 0.200s old`.
  Consequently its five-second probe returned the same terminal frame and
  `passed=false`. This is **not** a new realtime acceptance pass or task failure.
  Local collection was active on all four GPUs; resource contention is a
  possible contributor, not an isolated proven cause.

Artifacts are under `outputs/rpent-rgbd-validation-20261116/` locally, including
`native-03/result.json`, `probe-03/probe.json`, RGB/float-depth artifacts and
`checks.json`. No language model was called during this follow-up. A valid
continuous RGB-D run and image-guided grasp remain required before claiming
end-to-end RGB-D manipulation. The earlier RGB-only timing result does not
substitute for this check, and realtime limits were not relaxed.

## LIBERO-style primitives follow-up (2026-11-16)

Based on the public interface and conventions in the same pinned official
RPent `robots/libero/tools.py`, the adapter now exposes `move_to`,
`rotate_wrist`, `rotate_pitch`, `move_pose`, `set_gripper` and `release`.
Historical `view_env_state`, `view_camera_meta` and world-frame `back_project`
are also registered. The native backend uses bounded IK increments with robot
proprioception feedback; it does not copy LIBERO's OSC scaling or env.step loop.
See README for explicit differences in control budgets, gripper mapping and
image resolution. No task asset, expert or success rule changed.

- 101 focused tests passed, including a nonidentity robot base transform,
  partial motion response, nonconvergence, combined tilt/yaw/translation,
  cancellation, invalid commands, historical RGB-D and feedback without images
  or hidden object state. Ruff and formatting checks passed.
- After local collection was stopped at the user's request, native probe 02
  used 100 Hz CPU physics, 25 Hz control, 20 Hz main/wrist RGB-D at 640 × 480.
  It passed through official RPent Toolkit/RPC without a model call.
- Five-second no-RPC wait: wall interval 5.4813 s; image simulation-time interval
  5.45 s. Before/after images visibly show conveyor parcels moving.
- All six motion tools returned successfully. `move_to` converged at 1.56 mm
  position error; `move_pose` at 0.293 mm. Wrist yaw and pitch rotations converged
  with sampled maximum hand-position drift of 0.510 mm and 0.573 mm respectively.
  The half-width command measured 40.69 mm; release measured 79.89 mm.
- Native run remained valid, maximum clock error 0.0252 s under the unchanged
  0.25 s limit. Main and wrist recordings each contain 286 frames with no drops.
  Outcome is `agent_finished`: this demonstrates controls, not a solved task.
- Probe 01 also had valid native execution and a converged lift, but the
  acceptance script initially read convergence from a nonexistent nested result
  field and reported `passed=false`. This parser was corrected and the complete
  probe 02 rerun passed; the original failed report is retained.
- A separate run removed the physics/joint-rate overrides and resolved to the
  task's default 200 Hz CPU physics. It failed with `realtime_lag_exceeded`,
  maximum clock error 0.2615 s against the unchanged 0.25 s limit. That attempt
  is `infrastructure_invalid`, not a policy failure; it does not qualify the
  default-rate evaluation configuration. The 100 Hz pass must remain labelled
  an interface diagnostic. Its records are `native-default/` and `probe-default/`.

Local artifacts: `outputs/rpent-libero-primitives-20261116/`, especially
`probe-02/probe.json`, `native-02/result.json`, and
`native-02/env_0/video/{review,wrist}.mp4`. Full task grasp/place success and
large rotations near obstacles are not established by these small-motion probes.


## Recoverable IK rejection (2026-11-16)

The earlier terminal IK behavior described above is superseded for interactive
commands with the typed `ik_no_solution` outcome. Unknown execution errors and
non-interactive runtime handling are unchanged.

- Official RPent adapter plus interactive tests: 57 passed.
- Motion plus interactive tests in the USD-capable environment: 65 passed.
  These suites overlap; their totals must not be added. The initial combined
  RPent-only run had 103 passes and 5 missing-`pxr` dependency failures; the full
  motion suite subsequently passed in the USD-capable environment.
- A native 100 Hz CPU, 640 x 480 main/wrist RGB-D probe deliberately requested
  a target 3 m away in one step. The actual solver rejected it, and the RPent
  tool returned `recoverable=true`, `code=ik_no_solution`, `converged=false`.
- The same episode remained active and valid. After a five-second policy wait,
  capture time advanced from 8.10 s to 13.55 s. Measured hand displacement while
  holding was 0.0 m at the sampled endpoints (not a continuous drift bound).
- A subsequent 10 mm upward target converged with 1.56 mm residual error in the
  same episode. Native final outcome was `agent_finished`, valid=true, with no
  infrastructure error. No model was invoked and no task success is claimed.
- This check does not resolve the previously documented default 200 Hz realtime
  capacity limitation; no frequency defaults or lag thresholds were changed.

Artifacts: `outputs/rpent-libero-primitives-20261116/probe-recovery/probe.json`
and `native-recovery/`, including continuous main/wrist videos.


## Latest unified runtime, default 200 Hz (2026-11-16)

Merged upstream `feat/Isaac` at `9a502a0c1`. Interactive hooks now live on the
upstream `RBenchEnvironment`; the old parallel implementation was not restored.
The official runtime, task assets, physics defaults, success rules and realtime
limits are preserved. The upstream test-file deletion was honored; focused
IK rejection tests now live with the adapter tests.

- 62 focused tests passed with pinned official RPent, including the migrated
  observation fixture and unified-runtime error routing. Relevant Ruff checks
  and whitespace checks passed.
- Native C-TR-01 warehouse seed 0, CPU physics **200 Hz**, joint control 200 Hz,
  command control 25 Hz, main/wrist RGB-D 20 Hz, 640 x 480. No physics or joint
  frequency override and no lag/image-age limit increase.
- `valid=true`, `infrastructure_error=null`; simulation 22.315 s, wall time
  22.316270 s, real-time factor 0.999943. Maximum lag 0.022034 s, below the
  unchanged 0.25 s limit.
- No-RPC five-second wait: wall interval 5.454474 s including observation,
  image capture interval 5.45 s. Images changed; all six motion tools passed.
- Deliberately unreachable IK target returned a recoverable tool error. The
  episode continued through another five-second wait and a successful 10 mm
  lift (1.86 mm residual error). Sampled hold displacement was 0.000000154 m.
- Main and wrist each recorded 448 frames, with zero dropped frames/errors.
  Native outcome `agent_finished`; no LLM was invoked and this is not a task
  success. This short probe does not qualify every task or concurrent workload.

The old 200 Hz lag failure was not reproduced on this synchronized run. Both
code and current machine load differ from the earlier test, so this is not an
isolated attribution of the improvement to a particular upstream change.
Artifacts: `outputs/rpent-libero-primitives-20261116/native-latest-200/` and
`probe-latest-200/probe.json`.


## Paused-planning mode and full-task settings (2026-11-16)

The adapter now accepts `--mode offline` through the ordinary RBench episode
arguments; realtime remains the default. Offline gates only this interactive
client's idle/IK intervals, using the official offline scheduling path. Explicit
wait requests advance physical/task time. Rendering a final observation does
not advance physics. Metadata reports the actual mode to the shared prompt.

- 70 focused tests passed, including no progression between offline requests,
  explicit timed wait, finite-duration validation, Planner budget defaults and
  overrides, and offline wait RPC dispatch. Relevant Ruff checks passed.
- Native offline probe: 200 Hz CPU physics, 25 Hz control, 20 Hz main/wrist RGB-D.
  A 5.464618-second no-RPC wall wait advanced simulation/image time by exactly
  zero; images stayed unchanged. Explicit `wait(5)` advanced simulation by five
  seconds. All six motion tools and IK rejection/retry checks passed.
- Offline run valid=true, no infrastructure error; simulation 9.76 s / wall
  26.622299 s, ending `agent_finished`. This wall/simulation mismatch is expected
  in paused mode and is not a realtime score.
- Realtime regression on the same implementation also passed all six controls,
  RGB-D, five-second world progression and recovery: simulation 22.385 s / wall
  22.386785 s, maximum lag 0.047270 s under the unchanged 0.25 s limit.
- Full-task Planner defaults are 100 turns and a 1200-second wall cap. Transit
  defaults remain unchanged; the prompt recommends 10 mm steps / 3 mm tolerance
  for final alignment, pending full manipulation validation. Task predicates,
  task time limits and physics defaults were not relaxed.

Artifacts: `native-offline-01/`, `probe-offline-01/`, `native-dual-realtime/`,
`probe-dual-realtime/` under `outputs/rpent-libero-primitives-20261116/`.
These are credential-free controls/timing probes, not completed task results.


## Full orientation and native task success (2026-11-16)

The first paired full-task runs did not deliver the parcel. Both agents called
`finish(failure)` while the native episode was still valid and active. These
are not evidence that realtime pressure alone caused failure.

Inspection exposed an orientation-control gap: RBench's initial hand has a
world-Y tilt even though LIBERO's world-X pitch measure is approximately zero.
Consequently `rotate_pitch(target_pitch=0)` can correctly do nothing without
making the fingers point down. `move_pose` now optionally accepts a full world
wxyz quaternion, mutually exclusive with pitch/yaw. The existing angle tools
retain their semantics. No task configuration, speed, physics frequency,
reward, verdict or native robot drive parameter changed.

A no-model native offline probe removed that initial tilt, translated in free
space and returned. All three commands converged: final position errors were
0.16, 4.76 and 4.84 mm; final full-orientation errors were 0.0180, 0.00083 and
0.00064 radians. The 75 focused adapter/interactive tests passed, including
regression coverage for the nonzero hidden-axis tilt and malformed or ambiguous
orientation requests.

The subsequent official RPent attempt used task C-TR-01, warehouse, seed 0,
200 Hz physics, 25 Hz control, 20 Hz 640x480 main/wrist RGB-D, 24000 physical
steps, gpt-6.1-sol with low reasoning, 100 turns and a 1200-second planner cap.
It identified parcel 5, retried its approach, grasped it, carried it to the
basket and released it. Native outcome: **success**, valid=true,
`reason=delivered`, sim time **80.285 s**. Model elapsed time was 169.40 s.
This is one successful offline integration example, not a success-rate claim.
Several individual motion calls exhausted their iteration budgets; the model
received measured nonconvergence and continued. Success does not establish
that every chosen waypoint was reachable or that the trajectory is optimal.

Artifacts under `outputs/rpent-libero-primitives-20261116/`:
`native-full-orientation/`, `probe-full-orientation/`,
`native-offline-pose-v2/`, `model-offline-pose-v2/`.
The official Codex trace importer still rejects trace schema 2; raw streams,
public state records and native continuous videos are retained.


The matched realtime follow-up (`native-realtime-pose-v2/`,
`model-realtime-pose-v2/`) retained the same model/prompt/control configuration.
Native validity passed: 102.060 simulated seconds versus 102.072 wall seconds,
maximum lag 0.02428 s (unchanged 0.25 s limit). It did not deliver the parcel.
The model followed the moving target through several approach waypoints, then
received a recoverable `ik_no_solution` for an outward interception and called
`finish(failure)`. No infrastructure error occurred. Both moving-target delay
and nonconverged low approach poses are present; this single pair cannot
isolate inference latency as the sole cause or establish benchmark accuracy.

Local review: `http://localhost:8768/rpent-control-fix/` (main/wrist, 1–4x,
stepwise commands/results, JSON summary). The page is a local review artifact,
not a hosted dependency of the adapter.


## Shared prompt contract with environment-selected timing (2026-11-16)

Replaced heuristic parameter/phase advice with shared descriptions of tools,
coordinate conventions, measured feedback, historical observations and wait
semantics. Only `TIMING` differs between offline and realtime prompts. The
actual server mode is read before official RPent prompt rendering; initialization
rejects a changed or missing mode. No observation/reset/action is issued by this
pre-render metadata read. The public task description now records `timing_mode`.

81 focused tests passed. New coverage exercises the official RunConfig,
prepare-memory hook, PromptBundle rendering and runtime initialization order for
both modes, verifies that only TIMING differs, and rejects unknown/changed
modes before executing tools. Ruff and diff whitespace checks passed.

Rendered snapshots are under local artifacts
`outputs/rpent-libero-primitives-20261116/prompt-contract-v3/`.
The earlier offline success and realtime failure videos used the preceding
prompt and are retained as historical results, not claimed as validation of
this new prompt. No additional full model episode was run for this revision.


## RoboDojo-style full-path controller (2026-11-17)

Source reference: official RPent `f2e6b1dc5ee61e16bfaef7789eeb40bb31673ac3`,
`robots/robodojo/primitives.py` and `agent_support.py`, plus the installed
`rlinf-robodojo-runtime 0.3.0` planner. The runtime SOURCE_LOCK declares a patched
vendor of RoboDojo `36bfcb7c580b149c6e39ed2eb77d60689152e570`; it is not a pristine
copy of that upstream revision.

Movement now plans once from measured joints to a full world pose, samples at
most 25 joint waypoints by default and executes each for one 25-Hz control
interval. The 1/5/10/25 sampling choices follow RoboDojo. RBench retains its
single-arm identity, radian rotations and -1/open +1/close gripper convention.
Movement holds the existing gripper command when omitted. Original trajectory
velocities/timing are not used for execution, though the native trajectory is
retained in diagnostic events. No task predicates, assets or experts changed.

The planner owns only robot geometry and a fixed table-slab bounding box. It
receives no task object poses, attachments, target identities or interception
logic. The bridge submits/polls a separate native ProcessPlanner. Only offline
mode waits for planning before stepping. Search budgets are 32 IK seeds,
4 trajectory seeds and 5 attempts; planner pose tolerances are 1 mm / 0.02 rad.

Validation artifacts are under `outputs/rpent-libero-primitives-20261116/`:

- `native-offline-fullpath-v1` and `-v2`: native valid; the existing strict 2-mm
  immediate-arrival probe failed (10-mm upward command, approximately 3.75-mm
  residual). Tightening planning tolerance did not remove execution lag. These
  failures are retained; the old probe's accuracy criterion was not relaxed.
- `native-offline-fullpath-v3` / `check-offline-fullpath-v3`: native valid,
  `agent_finished`, 8.22 simulation seconds. All six motion/gripper tools executed;
  an unreachable request returned `plan_failed` with zero executed waypoints,
  followed by a successful planned movement request. This is a scripted interface
  diagnostic, not full task success and not an LLM run.
- In that third check, a 30-mm lift had 11.31-mm error immediately after sending
  the sampled path and 0.687-mm error after an explicit 0.5-second wait. Wrist and
  pitch rotations reported `completed=true, converged=false` (about 0.036 rad
  immediate orientation error). This is expected feedback separation, not a
  claim that every motion arrived within tolerance. Waits are diagnostic actions
  that advance task time, not hidden automatic settling inside primitives.
- Across that short check's 111 native actions, maximum requested-minus-measured
  single-joint displacement was 6.06 degrees; none exceeded 30 degrees. This
  does not establish smoothness for a full manipulation task or all target poses.
- `native-realtime-fullpath-v1`: five-second no-request timing check passed, but
  the run was invalidated at 21.85 seconds: renderer queue full (5/5 pending,
  oldest snapshot 0.249 seconds). Physics max lag was 0.0274 seconds. No timing
  or image-age limits were relaxed. This is infrastructure invalidity, not policy
  failure or a passing realtime qualification.

CPU checks: 87 tests passed with
`PYTHONPATH="$PWD:$PWD/../rpent-integration-audit-20261115" <rpent-venv>/bin/python
-m pytest integrations/rpent/tests tests/unit/test_interactive.py -q`.
They cover failure recovery, native joint order/limits, stale start rejection,
no hidden task geometry, cancellation, path sampling, no implicit replanning,
and opposite time behavior while a planner reply is pending. Ruff and
`git diff --check` passed. Legacy README test paths `test_motion.py`, `test_vla.py`
and `test_parallel.py` no longer exist in this checkout; they were not counted.
Full-task Astra comparisons performed later are recorded below.


Dedicated-device follow-up: `native-realtime-fullpath-v2-split` and
`check-realtime-fullpath-v2-split`, same 200-Hz physics, 25-Hz control, 20-Hz
RGB-D and unchanged 0.25-second budgets. Planner ran on physical GPU 0 and
renderer on GPU 2 via the existing `--device-config` interface. Native valid,
`agent_finished`, 25.13 simulation seconds / 25.143 wall seconds; maximum lag
0.02643 seconds and pending image age 0.04350 seconds. A five-second sleep with
no RPC advanced image simulation time by 5.5 seconds (including observation
request overhead). All six control tools executed, the unreachable plan failed
without issuing waypoints, and the next valid movement succeeded. All requested
reachable motion calls in this follow-up reported convergence under their
unchanged tool tolerances. Explicit 0.5-second waits between diagnostic motions
were recorded, not hidden inside tools. This is an interface check, not task
success, not a strict immediate 2-mm accuracy pass, and not a single-GPU realtime
qualification. No LLM was called.

## Full-task Astra high comparisons (2026-11-17)

Both pairs used C-TR-01, warehouse, seed 0, gpt-6-astra/high, 100 turns and
a 1200-second Planner wall-clock cap. Physics remained 200 Hz CPU, control
25 Hz, main/wrist RGB-D 20 Hz at 640 x 480, and the task deadline 120 simulated
seconds. Offline used physical GPU 1; realtime used GPU 0 for planning and
GPU 2 for rendering. These are independent model rollouts with different
hardware placement, not replay of identical decisions or a success-rate study.

At source `65629d031` (`outputs/rpent-fullpath-eval-20261117`):

- Offline: native valid, `agent_finished`, 74.08 simulation seconds. The agent
  identified, grasped and placed parcel 5, then claimed success; native task
  success remained false. Final conservative Y bounds occupied 98.4458 mm
  against the unchanged 98.24-mm cavity half-width, exceeding it by 0.2058 mm.
  This was a boundary-sensitive containment miss, not failure to grasp/carry.
- Realtime: native valid, `timeout`, 120.0 simulated / 120.0019 wall seconds;
  max lag 0.2002 seconds under the unchanged 0.25-second budget. The agent
  never closed the gripper. Its intercept targets advanced beyond observed
  positions but did not cover the delay: one image-to-plan-submit interval
  was 12.85 seconds, during which the target moved about 28.4 cm while the
  chosen intercept led the observed position by about 12.9 cm.
- Full-path sampling still produced substantial immediate motion residuals.
  Command completion did not establish arrival; this confounds attributing
  every failure solely to model latency.

At source `6e1d779da` (`outputs/rpent-prompt-v2-eval-20261117`), only the
prompt/documentation changed. Shared guidance added perception, clear approach,
explicit closing/lift verification, placement, recovery and moving-target
reasoning, without Pi0, task memories or seed-specific recipes.

- Offline: native valid, task still running, 61.72 simulation seconds. The agent
  grasped parcel 5 and transported it to the basket but did not achieve native
  containment. The Planner ended with `Codex SDK timed out after 1200s`
  (27 turns, 38 tool calls); cleanup recorded `agent_finished`. This is a
  Planner wall-budget timeout, not the task's 120-second simulation timeout
  and not an ordinary agent-issued finish. The run does not establish a
  successful paused-planning baseline.
- Realtime: native valid, `agent_finished`, 100.9 simulated / 100.9020 wall
  seconds, max lag 0.0262 seconds. After missing an approach it raised the
  requested hand height from 0.957 to 1.04 m before trying again. A farther
  low approach was rejected; the agent reported failure without closing the
  gripper (10 turns, 10 tool calls). Behavioral change did not yield task success.

Both pairs retain native main/wrist videos, states, model tool streams and
results. The known official Codex trace-schema importer error remains; raw
streams and native recordings are available, but imported traces are incomplete.
Post-run geometry diagnosis used native state only after evaluation; those
object coordinates were not exposed to the policy.

At `07534dfec`, prompts were split into `prompts/evaluate.py`, `prompts/user.py`
and the `prompt_bundle.py` assembly entry. Rendered system/user strings for
both timing modes were byte-for-byte identical before and after the split;
all six prompt/lifecycle tests and Ruff passed. No new rollout is claimed for
this content-preserving refactor.


## Owned startup and Codex schema-v2 compatibility (2026-11-17)

Local follow-up to `bc7636aa1`; not pushed to PR #125. The adapter supports
owned automatic startup and borrowed endpoints through pinned official RPent
subprocess helpers. Neither RPent core nor the independent physics loop was
modified. Compatibility import runs after the episode ends, before official
trajectory export.

Validation: 108 tests passed across `integrations/rpent/tests` and
`tests/unit/test_interactive.py`; Ruff and `git diff --check` passed. Coverage
includes metadata-only startup, cleanup on startup/mode failures, process
ownership, v1/v2 trace association, missing terminal events, idempotent import
and official trajectory export.

Native no-LLM artifacts: `outputs/rpent-owned-runtime-20261117/` in the main
checkout. Both checks used C-TR-01, warehouse, seed 0, 200-Hz CPU physics,
25-Hz control, 20-Hz main/wrist RGB-D at 640 x 480, physical GPU 2 for rendering
and GPU 0 for planning. The realtime lag limit remained 0.25 seconds. These
exercise actual RobotSpec startup, Toolkit and shutdown, not full-task policies.

| Check | Realtime (`realtime-v2`) | Offline (`offline-v2`) |
|---|---:|---:|
| Initial simulation time after startup | 0 s | 0 s |
| Wall wait without RPC | 5.445 s | 5.450 s |
| Image simulation-time advance | 5.450 s | 0 s |
| Explicit 2-second wait, including observation overhead | 2.445 s | 2.000 s |
| Final simulation / wall time | 8.865 / 8.876 s | 2.000 / 8.280 s |
| Native valid | true | true |
| Owned process stopped, both videos finalized | yes | yes |

Realtime maximum lag was 0.04583 seconds. Post-run native snapshots confirm
parcel 0 moved 0.11039 m between simulation seconds 0.05 and 5.05; those
positions were inspected only after the run, not exposed to the policy.
Preparation and metadata did not start the episode clock. Both runs ended with
`agent_finished`, not task success.

The first owned startup attempt (`realtime/`) exposed a 30-second metadata RPC
timeout: HTTP readiness preceded scene/planner initialization. Metadata now
uses the remaining configured startup budget without relaxing running-episode
timing limits. The failed attempt stopped its process and finalized artifacts
at simulation time zero.

Four saved full-task captures were audited into separate files without changing
original traces, actions or videos:

| Existing run | Environment calls linked | Unlinked | Import errors |
|---|---:|---:|---:|
| Full-path, offline | 95 | 0 | 0 |
| Full-path, realtime | 16 | 0 | 0 |
| Prompt v2, offline | 38 | 0 | 0 |
| Prompt v2, realtime | 10 | 0 | 0 |

All 159 environment calls were associated using captured MCP correlation IDs.
`association_complete` is true for all four audits; `complete` remains false
because original captures contain missing terminal events or unfinished
inferences. The bridge does not fabricate events or change task outcomes.
Original official-importer warnings remain alongside the compatibility report.
Saved-run audits are association reports, not replacement full trajectories.
Live-state export is covered by tests; no new model rollout was performed.


## Official CLI owned-environment full runs (2026-11-17)

Following the no-LLM lifecycle checks, two actual official `rpent --robot rbench`
CLI runs used automatic environment ownership, Astra high, 100 turns and a
1200-second Planner limit. Task C-TR-01, warehouse, seed 0 and the existing
shared prompts/controls were unchanged. Offline used GPU 1; realtime used GPU 2
for rendering and GPU 0 for planning. Physics remained 200 Hz CPU, control 25 Hz,
and RGB-D 20 Hz at 640 x 480. Runs were independent, launched concurrently;
this is an integration check, not a controlled success-rate comparison.

Artifacts: `outputs/rpent-owned-full-eval-20261117/` in the main checkout.
`validation-summary.json` records outcomes, trace reports and process cleanup;
`structure-audit.json` records hashes and comparison against the pinned official
RPent commit. The launch shell scripts contain the exact CLI configuration.

| Mode | Native valid | Task success | Simulation / wall seconds | Ending |
|---|---|---|---|---|
| Offline | true | false | 56.44 / 1200.830 | Planner SDK timeout at 1200 s; cleanup ended the attempt |
| Realtime | true | false | 120.00 / 120.002 | Native task timeout; model subsequently reported failure |

Offline completed 35 recorded turns and 38 environment calls. It handled a
recoverable path-planning rejection, continued, grasped parcel 5 and carried it
toward the basket, but did not finish placement before the Planner budget ended.
Realtime completed 6 recorded turns and 6 environment calls, with maximum lag
0.02316 seconds under the unchanged 0.25-second budget. No grasp completed.
Neither run establishes a successful manipulation baseline; completed path
execution can still report `converged=false`.

Both owned server processes and CLI processes exited. Native main/wrist videos
were finalized. The post-episode bridge associated all 44 environment calls
with no unmatched calls or import errors, and official trajectory export ran.
It retained the original schema-2 warning separately. `complete` remains false:
offline contains a cancelled inference at timeout; realtime contains an internal
tool event without its terminal record. Original events were not fabricated.

Structure audit: official CLI, registry, toolkit base, capture code, LIBERO and
RoboDojo source files were unchanged at RPent `f2e6b1dc5ee61e16bfaef7789eeb40bb31673ac3`.
Only `robots/rbench` was added as a symlink; RBench-specific files use official
extension hooks. An additional recording gap was confirmed: both runs export
empty `actions.jsonl`, because RBench does not yet use `CapturingEnvClient` to
register individual control actions. Tool-level state/images and native events
exist, but action-level training export is not equivalent to LIBERO/RoboDojo.
`predictions.jsonl` is empty by design because VLA is not enabled.

The 108-test suite and Ruff passed again. No PR creation, update or push was
performed for this follow-up.


## Longer-budget owned runs and upstream deadline check (2026-11-17)

The adapter's default Planner wall budget is now 4800 seconds, with 100 turns.
An explicit CLI timeout still overrides it. This changes neither native task
budgets nor task success rules. At upstream `feat/Isaac` revision
`86a88cdba4c618993c00a822ccea6cdafb5aa14e`, C-TR-01 declares 12000 physics steps
and the default simulation frequency is 200 Hz: its configured deadline is
60 simulated seconds. Earlier 24000-step / 120-second runs in this document
used explicit validation overrides, not the unmodified task deadline.

A new pair in `outputs/rpent-36000-eval-20261117/` used an explicit 36000-step
validation override (180 simulated seconds), Astra/high, 100 turns and a
4800-second Planner cap. The task YAML and predicates were not edited. Physics,
cameras, control and device allocation matched the preceding owned runs.

| Mode | Native valid | Native success | Simulation / wall seconds | Model ending |
|---|---|---|---|---|
| Offline | true | false | 66.40 / 897.721 | Claimed success after placement; native `inside=0` |
| Realtime | true | false | 111.90 / 111.912 | Reported failed grasp and rejected recovery plan |

Both ended by agent-issued finish before either budget was exhausted. Offline
used 40 recorded turns and 58 environment calls; realtime used 14 turns and
15 calls. The offline model claim is not accepted as task success. The exact
containment discrepancy has not been diagnosed for this run. Realtime maximum
lag was 0.06183 seconds, below the unchanged 0.25-second limit. Both native
processes exited and finalized main/wrist videos. All 73 environment calls were
associated by the compatibility hook; incomplete original trace events remain
marked incomplete. No successful full-task baseline is established.

Before publishing the follow-up, all 108 focused adapter/runtime tests, Ruff and
whitespace checks passed. Video/data artifacts and local launch scripts are not
included in the source change. Action-level RPent capture remains unsupported as
described above; only the existing tool-level/native evidence is claimed.
