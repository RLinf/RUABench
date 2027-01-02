> [Docs Home](../README.md) · [Usage](README.md) · [Online Version ↗](https://ruabench.github.io/docs/evaluation-protocol.html) · [Chinese](../../zh/usage/evaluation.md)

<a id="content"></a>
# Evaluation

Evaluate policies on fixed initial layouts across four timing modes, and report completion rate, milestone score, and anytime progress.

<a id="evaluation-protocol-match-the-trial-conditions"></a>
## Protocol & Timing

RUABench spans 73 task configurations across 3 scenes (`home`, `laboratory`, `warehouse`). A local plan with five layouts per scene gives 15 fixed initial layouts per configuration (1,095 layouts in total). Keep the layout set, embodiment, and timing tier fixed when comparing methods, and reuse the same layout and checkpoint when comparing timing modes.

For [parallel evaluation on one GPU](../simulation/parallel-environments.md), all environments must use the same speed. Wait for every environment to finish before switching speeds.

| Tier | Time Scale | Physics Lag Limit | Image Age Limit |
| --- | --- | --- | --- |
| `offline` | Paused | — | — |
| `low` | `0.125x` | 0.25 s | 2.0 s |
| `medium` | `0.25x` | 0.25 s | 1.0 s |
| `realtime` | `1.0x` | 0.25 s | 0.25 s |

<a id="evaluation-protocol-interpret-invalid-trials"></a>
Online tiers monitor physics clock lag and camera image age at every step with a 0.25 s grace window. Exceeding the limits triggers `realtime_clock_overrun` or `realtime_image_timeout` and marks the trial infrastructure-invalid (`infra_invalid`, excluded from averages). Fixed-layout suites do not retry automatically. See [Evaluation Issues](../troubleshooting/evaluation-issues.md) for recovery steps. Policy timeouts or rejected actions count as normal failures.

<a id="evaluation-protocol-read-the-scores"></a>
## Metrics

| Metric | Definition |
| --- | --- |
| Success Rate | Share of valid trials that finish the task within the time limit, averaged over scenes per task and then across tasks. |
| Task Score | Milestone-based score from 0–100 that captures partial progress even when a trial does not fully succeed. |
| AT-Score | Online progress score from 0–100 over the wall-clock budget; reaching milestones earlier earns a higher score. |

For an online trial with simulation budget $B$ and real-time factor $\rho$, the wall-clock budget is $H = B / \rho$. Cumulative progress $h(t)$ starts at 0, never decreases, caps at 100, and holds its final value until $H$ if the episode finishes early:

$$\text{AT-Score} = \frac{1}{H} \int_0^H h(t)\,dt$$

For example, take two online runs with a 100 s wall-clock budget that each jump from 0 to 50 points and stay there. Reaching 50 at 20 s gives an AT-Score of 40.0; reaching 50 at 80 s gives 10.0, even though both finish with a Score of 50.

<a id="quick-evaluation"></a>
## Single-Episode Quick Check

Before running a full suite, verify your simulator and [policy server](policy-integration.md#policy-integration-start-a-0-5-endpoint) on a single episode (add `--dry-run` to preview the worker command without starting Isaac Sim):

<a id="quick-evaluation-run-one-episode"></a>

```bash
python -m ruabench eval vla pi05 \
  --task pick_parcel_single --scene warehouse --seed 42 \
  --port 8780 --output runs/pick_parcel
```

Check `result.json`, `env_0/episodes/*/episode_metrics.json`, `review.mp4`, and `wrist.mp4` under `runs/pick_parcel`.

<a id="save-and-replay"></a>
### Save and replay one layout

Use `--task` to select the task, `--scene` to choose the scene and `--seed` to set the random seed. Capture requires a single environment. `--save-layout` saves the initial state and stops. Run these commands in the same shell with fresh output directories. Replay reads the task, scene and seed from `eval_layout.json`, so omit `--task`, `--scene` and `--seed`.

```bash
python -m ruabench run --task pick_parcel_single --scene warehouse --seed 42 --save-layout --output runs/capture
LAYOUT=runs/capture/eval_layout.json
python -m ruabench run --layout "$LAYOUT" --steps 5 --output runs/replay
```

Check that `runs/capture/result.json` reports `outcome` as `layout_captured`, that `runs/replay/result.json` has `valid` set to `true` and that both reports have the same `layout_id`. For an initial state mismatch, inspect `runs/replay/differences.json`. This check runs only five physics steps. An unfinished task can report `outcome` as `failure` even when the layout checks pass. Use `--suite DIR` for a local suite directory with an existing manifest.

<a id="reference-layouts"></a>
### Test on reference layouts

Reference layouts are now available from [RLinf/RUABench](https://huggingface.co/datasets/RLinf/RUABench/tree/main/layouts) on Hugging Face. Use them to test different models from the same initial state. [Official evaluations](submission.md#submission-checklist) use non-public layouts.

After you [download the reference layouts](installation.md#download-reference-layouts), replay the first `pick_parcel_single` warehouse layout for the Panda gripper. This five-step check verifies the initial state.

```bash
LAYOUT=./layouts/panda_gripper/layouts/pick_parcel_single/warehouse/0.json
python -m ruabench run --layout "$LAYOUT" --steps 5 --output runs/replay-reference
```

To compare the offline and medium tiers, pass the same file to `--layout` and save each run in a separate directory. To use your own layout, set `LAYOUT` to `runs/capture/eval_layout.json`.

```bash
LAYOUT=./layouts/panda_gripper/layouts/pick_parcel_single/warehouse/0.json
python -m ruabench eval vla pi05 \
  --layout "$LAYOUT" --difficulty offline \
  --port 8780 --output runs/pick_parcel-offline

python -m ruabench eval vla pi05 \
  --layout "$LAYOUT" --difficulty medium \
  --endpoint ws://127.0.0.1:8780 --output runs/pick_parcel-medium
```

<a id="leaderboard-evaluate-a-pinned-suite"></a>
## Full Suite Evaluation

Pass the directory containing `version.json` to `--suite`. The [download script](installation.md#download-reference-layouts) creates `./layouts`. For `--embodiment panda_gripper`, the evaluator reads `./layouts/panda_gripper/manifest.json`.

Use `--dry-run` to preview the RPent commands for the Panda gripper without starting the simulator.

```bash
python -m ruabench eval agent rpent \
  --suite ./layouts --embodiment panda_gripper \
  --output runs/rpent-panda --dry-run
```

Run a full four-tier suite from the repository root with a running policy endpoint (mock endpoints are rejected for suite runs):

```bash
python -m ruabench eval vla pi05 \
  --suite ./layouts --embodiment panda_gripper \
  --checkpoint "${PI05_CHECKPOINT_ID:?Set PI05_CHECKPOINT_ID}" \
  --speeds offline,low,medium,realtime \
  --endpoint ws://127.0.0.1:8780 \
  --output runs/pi05-panda
```

The first two arguments select the policy kind and adapter: `vla` (`pi05`, `gr00t`, `pi05-wave01`, `gr00t-wave01`), `wam` (`fastwam`), `agent` (`rpent`), or a custom module via `--spec MODULE`. Pass `--embodiment` to pick one of the four tracks: `panda_gripper`, `fr3_sharpa`, `dual_arx5_gripper`, or `dual_arx5_sharpa`.

- **Subset filtering.** Repeat `--tasks`, `--scene` (`home`, `laboratory`, `warehouse`), or `--layout-index` (`0..4`) to run a targeted slice.
- **Checkpoint tag.** Pass the same `--checkpoint <tag>` identifier for suite runs, resumes, and summaries (required for π₀.₅, GR00T, their Wave01 variants, and FastWAM; optional for `--dry-run` and `--check-config`).
- **Layout & asset paths.** Assets resolve in order: `--asset-root`, `RUABENCH_USD_ASSETS`, local `./assets` (when `--cache` is omitted), or Hugging Face download into `--cache` (default `~/.cache/ruabench`).
- **Preflight checks.** Add `--dry-run` to print worker commands without launching, or use `--check-config` for VLA and WAM suites to validate resolved trial configs before starting Isaac Sim.
- **Automatic resume.** Re-running the same command against an existing `--output` directory skips completed trials after matching `completed.json` and validating the results.
- **Multi-GPU sharding.** Split work across GPUs with `--shards 4 --shard 0 --gpu 0` (through `--shard 3 --gpu 3`). For VLA and WAM suites, once all shards finish, rerun with the same filters and `--summary` (omitting `--shard` and `--shards`) to merge the tables.

RPent suites generate summaries automatically. Omit `--run`, `--summary` and `--check-config`. Use `--dry-run` to preview commands. New trials go under `<output>/<embodiment>/<task>/<scene>/<seed>/<tier>/` and tier summaries under `<output>/<embodiment>/<tier>/`.

<a id="leaderboard-verify-the-result-package"></a>
### Output Files

```text
runs/pi05-panda/
├── summary_table.md
├── summary_table.csv
└── <tier>/                                 # offline / low / medium / realtime
    ├── summary.json
    └── <task>/<scene>/<seed>/
        ├── completed.json
        └── environment/
            ├── review.mp4                  # external camera video
            ├── wrist.mp4                   # wrist camera video
            └── env_0/
                ├── result.json
                └── episodes/<episode-id>/
                    └── episode_metrics.json
```

---

← Previous: [Configurations](configuration.md) &nbsp;|&nbsp; Next: [RUABench Submission](submission.md) →
