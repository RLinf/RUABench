# OpenVLA-OFT evaluation

Run the RBench **110000-step** checkpoint from
[EDuoLong/single_arm_ckpt_vla_sft](https://huggingface.co/EDuoLong/single_arm_ckpt_vla_sft)
through native RBench observations, action chunks, scoring and video recording.
This adapter supports multiple Panda environments through the shared Agent/VLA
interface. A shared model server serializes inference; separate model servers
avoid contention.

## Install the model environment

Keep model dependencies separate from the Isaac simulation environment. Use
Python 3.10 or 3.11 and a CUDA-capable PyTorch installation.

```bash
python3 -m venv .venv-oft
.venv-oft/bin/pip install -r policy/openvla_oft/requirements-inference.txt
git clone https://github.com/Iron-Wph/openvla-oft.git ../openvla-oft
git -C ../openvla-oft checkout 1f28a877b318c45fce8f9320edef3b308c444e5f
git -C ../openvla-oft apply "$PWD/policy/openvla_oft/inference-imports.patch"
.venv-oft/bin/pip install 'transformers @ git+https://github.com/moojink/transformers-openvla-oft.git@bc339d9ad707454c0c115970db43c260067c61ab'
```

The source patch makes four package exports lazy so inference does not import
the RLDS/training stack. Model computations are unchanged. The Transformers
fork is required for bidirectional SDPA attention; stock Transformers is not
an equivalent replacement.

Download the base and complete unmerged checkpoint (including LoRA, full
vision backbone, action head, proprio projector, tokenizer and statistics):

```bash
.venv-oft/bin/huggingface-cli download openvla/openvla-7b \
  --revision 47a0ec7fc4ec123775a391911046cf33cf9ed83f \
  --local-dir checkpoints/openvla-7b
.venv-oft/bin/huggingface-cli download EDuoLong/single_arm_ckpt_vla_sft \
  --revision 97484a169996fecf0487415b8b144575b819f769 \
  --include 'openvla-oft/110000/*' --local-dir checkpoints/rbench-oft
```

## Start inference and evaluation

From the RBench checkout, start the model server in a separate terminal:

```bash
export OFT_SOURCE="$(realpath ../openvla-oft)"
export OFT_BASE="$PWD/checkpoints/openvla-7b"
export OFT_CHECKPOINT="$PWD/checkpoints/rbench-oft/openvla-oft/110000"
OFT_PYTHON="$PWD/.venv-oft/bin/python" OFT_GPU=1 policy/openvla_oft/serve.sh
```

It listens on `127.0.0.1:8778`; `/health` is ready after two warm-up predictions.
`--smoke-output /tmp/oft-smoke.json` loads and predicts without starting HTTP.
The tested model process used about 17.2 GiB device memory on an RTX 3090.

Use an already configured RBench/Isaac environment and downloaded scene assets:

```bash
RBENCH_PYTHON=/path/to/isaac-env/bin/python RBENCH_GPU=0 \
  policy/openvla_oft/eval.sh --task C-TR-01 --scene warehouse --seed 0 \
  --planner-python /path/to/planner-env/bin/python \
  --planner-cache outputs/planner_cache --output outputs/oft-c-tr-01-seed0
```

Pass the native planner interpreter and cache as in ordinary RBench evaluation.
The output directory must be new/empty. Existing driver library, Vulkan and
OptiX configuration belongs to the Isaac environment. `RBENCH_LAUNCHER` may
name a site-specific wrapper executable; no server-specific paths are embedded.
`RBENCH_KIT_CACHE` overrides the per-GPU cache; do not share a writable cache
between concurrent workers. The 900-second cold-start allowance only covers
startup, not episode time or realtime/image-age limits.

For another port, pass `--port` to the server and set `RBENCH_OFT_ENDPOINT` for
the client. A shared server may serve multiple environments, but inference is serialized.
Independent model servers avoid queueing; use separate processes and GPU/cache
assignments when independent environment clocks are required.

## Input and action contract

- Main RGB then wrist RGB; seven Panda joint angles (radians), total finger gap
  (meters), and the native instruction.
- Two images, rank-32 LoRA, FiLM vision backbone, proprio projector and L1 head.
  Components are loaded in training order with parameter validation.
- `OPENVLA_ROBOT_PLATFORM=RBENCH`, eight actions per chunk, eight values per
  action, `rbench_all` min/max normalization.
- Absolute joint targets and continuous gripper width. No Cartesian delta
  conversion, LIBERO sign flip or gripper binarization.
- Gripper widths saturate to the physical native range, with raw extrema and
  correction size logged as `oft_gripper_saturation`. Joints are unchanged;
  native joint-limit violations terminate the episode.
- Upstream JPEG/Lanczos3 preprocessing and 90% area center crop. The explicit
  `--no-center-crop` server flag is an ablation.
- Each action lasts one native control period, 0.05 seconds at the default
  `control_hz: 20`. The adapter uses the resolved runtime rate. Realtime
  advances during inference; pass `--mode offline` to pause physics while
  waiting for predictions. Both modes use the same observation/action contract
  and native scoring. Offline RTF includes inference waits and is not a
  realtime feasibility measurement.

## Batch launch

Use `batch.py --dry-run` to inspect a task/seed matrix before executing. Extra
native arguments, including planner configuration, follow `--`:

```bash
python3 policy/openvla_oft/batch.py \
  --tasks L-TITRATE-01 L-EXTRACT-01 BOOK-EXTRACT-01 BASKET-RECOVER-01 C-EXTRACT-TITRATE \
  --seeds 0 1 2 --scene warehouse --output outputs/oft-five-tasks --dry-run \
  -- --planner-python /path/to/planner-env/bin/python --planner-cache outputs/planner_cache
```

Omit `--dry-run` to run sequentially. `launches.jsonl` records process return
codes separately from native validity, outcome, infrastructure error and score.
Neither exit code nor model loading establishes task success.

With two environments per process, `--seeds 0 2` starts two groups covering
seeds 0, 1, 2 and 3. The Realtime batch checks for overlapping groups before
starting any simulation.

## Validation and limits

Real evaluation on 2026-11-24 used RBench `d34b7d34b` plus the still-open
[PR #158](https://github.com/Elessar123/RBench/pull/158) performance branch
`762e80c9b`, merged locally as `7e2757a06`. Those runtime changes are **not**
included here. Without them, C-TR-01 exceeded the native realtime lag limit on
the tested server. This PR alone does not claim equivalent realtime performance.

- C-TR-01, warehouse, seed 0: full native 60-second episode, `valid=true`,
  failure/score 0; 79 inferences and 632 actions. Mean inference 336 ms per
  chunk, maximum lag 110 ms. Physics 200 Hz, control 25 Hz, both cameras 20 Hz;
  the original 250 ms lag threshold was unchanged. Both videos: 1202 frames,
  no dropped frames or recording errors.
- L-TITRATE-01, warehouse, seed 0 on `d34b7d34b`: terminated at 49.4 seconds
  with `agent_invalid_action` (joint limit), 66 inferences. This is not a valid
  successful episode and is retained as a model failure mode.
- Focused adapter, runtime-performance and stop-control tests passed (31).
  The full local suite was not clean: missing home scene assets blocked 15
  cases; four mock-fixture failures were fixed in the local runtime integration.
  This adapter PR contains no runtime or fixture changes from that integration.

The local asset tree lacked laboratory/home room descriptors; only warehouse
was exercised. Full-suite, multi-embodiment support and checkpoint generalization
are not established. Specify training/held-out splits before reporting scores.

### Offline entry validation

The native VLA entry also accepts `--mode offline`; model startup is unchanged.
On base `8c551ee6e` with the offline change, C-TR-01 / warehouse / seed 0,
200 Hz physics and explicit 20 Hz control completed a shortened five-second
simulation in 10.995 wall seconds (`valid=true`, task failure), executing 80
actions. All 11 completed prediction intervals had zero simulation-time advance.
The same-base realtime probe advanced 0.400 and 0.335 simulated seconds during
two predictions, but terminated at 1.57 simulated seconds on the unchanged
realtime lag limit. These probes validate timing semantics, not task success,
model training-frequency alignment or realtime performance improvements.

### Shared Agent interface

VLA CLI and SDK `run()` use `InteractiveBridgeGroup`, which routes the same
Agent API to one bridge per environment. All factories use the same lifecycle;
there is no single-environment-only CLI branch or separate batched VLA fallback.
Each environment owns its requests, episode ID, action feedback and terminal
observation. OFT and pi05 factories are unchanged except OFT no longer rejects
nonzero environment IDs.

Configure multiple environments in a runtime YAML (`--runtime-config`), for
example copy `rbench/configs/runtime.yaml` and set `num_envs: 2`, leaving
`seeds: null` to derive seeds from `--seed`, or set an explicit `seeds` list and
omit `--seed`. Both `--mode offline` and `--mode realtime` use the same API.

Every `env_N/policy-events.jsonl` contains model metadata, environment/episode
IDs and inference/execution timing. Native `env_N/events.jsonl` records physics,
actions and task results. The former worker-path native `inference_s` summary
is not populated by the interactive path; do not interpret it as zero latency.

The SDK keeps its standard batched `reset`, `observe`, `step`, `chunk_step`,
`finish` and `close` interface. `run()` hands model control to the shared bridge,
including after a manual reset/step. Remote Agent reset remains evaluation-owner
controlled: a model cannot restart its own failed episode.

Environments inside one Isaac process share physics time: offline uses a barrier
while any active client reasons or plans. Use one owner process per GPU/task for
independent clocks. Model server contention and realtime capacity are separate
from interface support.

### Multi-environment validation (2026-11-25)

Validated against base `8c551ee6e` plus this shared-interface change, using
C-TR-01 in warehouse, two environments (seeds 0/1), 200 Hz physics and
20 Hz control/cameras, with the real OFT server:

- Offline: both episodes valid, each completing 5 simulated seconds and
  100 actions. All 13 recorded inference intervals per environment advanced
  simulation time by zero. Neither episode achieved task success.
- SDK: two cycles of `reset → step → chunk_step → run`, then `close`,
  completed with valid results in both environments and standard step tuples.
- Realtime: invalidated by `realtime_lag_exceeded` at 0.135 simulated seconds,
  before any action completed. This does not validate realtime throughput.
- Full unit suite: 2,144 passed; 2 failures and 14 setup errors were due to
  the missing local `assets/scenes/rooms/home/room.yaml`. RPent's pinned
  dependency suite passed all 95 tests.

These probes validate routing and lifecycle, not policy success rate or
all tasks, scenes and embodiments.

### Realtime validation after integrating performance PR #158

PR #184 also integrates #158 at `b8a6f9ee2`. Merge resolutions retain the
latest indirect-contact history and settling isolation, task-owned finish
semantics, and the shared multi-environment Agent/VLA bridge. The stage contact
dispatcher respects paused readers, and indirect-contact tracking retains the
full contact graph instead of filtering it down to directly tracked objects.

On C-TR-01, warehouse, seed 0, with the same OFT checkpoint, 200 Hz physics,
20 Hz control/cameras and both videos enabled, realtime completed 30 simulated
seconds in 30.003 wall seconds (RTF 0.9999). Maximum lag was 15.9 ms against
the unchanged 250 ms limit. The episode was valid but the task failed. Before
integration, the same configuration aborted after 1.29 simulated seconds.
This is a single-task performance probe, not a throughput claim for every task.

Post-merge checks: 2,294 unit tests passed; 2 failures and 14 setup errors
remain blocked by the missing local home/room.yaml asset. The pinned RPent
suite passed 95 tests. An additional offline probe completed 5 simulated
seconds with 13 inference intervals, all with zero simulation-time advance.
