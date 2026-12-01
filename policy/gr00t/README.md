# GR00T N1.7 Franka policy

Run the 50,000-step RBench single-arm checkpoint through the native policy worker. The simulator and the model run in separate Python environments. The launchers use one Panda environment and a loopback model service.

## Prepare the model

Use Python 3.12 and the inference dependencies from [Iron-Wph/Gr00t](https://github.com/Iron-Wph/Gr00t/tree/f05d5561f4111f836a95f42387e6c648254c8057). The training revision pins PyTorch 2.9.0, torchvision 0.24.0 and Transformers 4.57.3. Use the normal RBench/Isaac Python environment for the simulator. The model environment also needs OpenCV for lossless image transport.

```bash
GIT_LFS_SKIP_SMUDGE=1 git clone https://github.com/Iron-Wph/Gr00t.git ../Gr00t
GIT_LFS_SKIP_SMUDGE=1 git -C ../Gr00t checkout f05d5561f4111f836a95f42387e6c648254c8057
export GR00T_SOURCE="$(realpath ../Gr00t)"
(cd "$GR00T_SOURCE" && uv sync --frozen --python 3.12)
export GR00T_PYTHON="$GR00T_SOURCE/.venv/bin/python"
export RBENCH_PYTHON=/path/to/isaac-environment/bin/python
mkdir -p checkpoints
export CHECKPOINT_ROOT="$(realpath checkpoints)"
export GR00T_CHECKPOINT="$(realpath checkpoints)/single_arm_ckpt_vla_sft/gr00t-n1.7/50000"

hf download EDuoLong/single_arm_ckpt_vla_sft \
  --revision 97484a169996fecf0487415b8b144575b819f769 \
  --include 'gr00t-n1.7/50000/*' --local-dir checkpoints/single_arm_ckpt_vla_sft
```

Keep both safetensor shards, their index, model config, embodiment IDs, processor config and statistics together. Native GR00T also loads the gated `nvidia/Cosmos-Reason2-2B` backbone and tokenizer. Download its pinned snapshot under that literal directory name to support fully offline inference with Transformers 4.57.3:

```bash
hf download nvidia/Cosmos-Reason2-2B --revision 9ce19a195e423419c349abfc86fd07178b230561 \
  --include '*.json' '*.txt' '*.safetensors' --local-dir "$CHECKPOINT_ROOT/nvidia/Cosmos-Reason2-2B"
```

## Run

The commands below use one environment with the model and Isaac renderer on physical GPU 0. Multi-environment Realtime evaluation sets `runtime.num_envs` and `runtime.seeds` in YAML. The single model service serializes inference and routes replies by environment, episode and request ID. Record GPU placement and environment count when comparing runs.

Start the model server in one terminal. It loads the checkpoint and completes two warm-up predictions before listening. The optional smoke JSON records those synthetic warm-ups. The server resets the sampling RNG to `--seed` after warm-up. Subsequent requests share that sampling stream until the server restarts. RBench's environment seed controls the task instance.

```bash
HF_HUB_OFFLINE=1 NO_ALBUMENTATIONS_UPDATE=1 GR00T_GPU=0 policy/gr00t/serve.sh --cosmos-root "$CHECKPOINT_ROOT" --port 8779 --seed 0 --smoke-output /tmp/gr00t-smoke.json
```

Run from the RBench checkout in another terminal. The launcher explicitly passes `--control-hz 20 --camera-hz 20` to native RBench in both single and batch runs. Each 16-row chunk represents 0.80 simulation seconds. The selected task supplies the physics frequency and step budget. Choose the native execution mode explicitly when comparing results:

| Mode | Simulation clock during inference |
| --- | --- |
| `offline` | While waiting for a new action chunk, the simulator waits for the model response. The deadlines and task scores use simulation time. |
| `realtime` | Physics advances against the wall clock while the model predicts. The native realtime lag and image-age limits apply. |

Both modes execute 16 absolute targets per full chunk at 20 Hz, retain joint-limit checks and use the task's original success and failure criteria.

```bash
export RBENCH_GR00T_ENDPOINT=http://127.0.0.1:8779
RBENCH_GPU=0 policy/gr00t/eval.sh --mode offline --task C-TR-01 --scene warehouse --seed 0 \
  --output outputs/gr00t-parcel-offline
RBENCH_GPU=0 policy/gr00t/eval.sh --mode realtime --task C-TR-01 --scene warehouse --seed 0 \
  --output outputs/gr00t-parcel-realtime

python3 policy/gr00t/batch.py --tasks C-TR-01 L-TITRATE-01 --scene warehouse \
  --modes offline realtime --seeds 0 --output outputs/gr00t-batch --dry-run
```

Remove `--dry-run` to run the batch. Extra native options (e.g. `--planner-python`) follow `--` in the batch command. The output layout is `MODE/TASK/SCENE/seed-N/`. Each mode has a separate native result and recordings. Inspect `env_0/result.json` for validity, native outcome, score, inference latency and camera counts. Run on a fresh output path for each evaluation.

With multiple environments per process, each value in `--seeds` starts a group. For two environments, `--seeds 0 2` runs seeds 0, 1, 2 and 3. The Realtime batch checks for overlapping groups before starting any simulation.

## Observation and action contract

| Signal | Representation |
| --- | --- |
| Images and language | Main RGB → `front`, wrist RGB → `wrist`, current frame from each camera. The model receives the sampled episode instruction. |
| State | Seven measured Panda joint angles in radians, then the measured total finger gap in metres. |
| Actions | Official `Gr00tPolicy.get_action()` applies the checkpoint's statistics and reconstructs absolute arm targets from the chunk-start state. The worker executes the 16 valid rows in order as seven absolute joint angles and a continuous gripper width, each for 50 ms. |
| Bounds | Saturate only gripper width to its physical range and log the correction. Native RBench validates joint limits and determines the terminal result. |
