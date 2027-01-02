> [文档首页](../README.md) · [使用指南](README.md) · [在线网页版 ↗](https://ruabench.github.io/docs/zh/evaluation-protocol.html) · [English](../../en/usage/evaluation.md)

<a id="content"></a>
# 模型评测

在固定初始布局上横向对比不同策略与时间模式，统一衡量任务完成率、阶段得分与在线时间进度。

<a id="evaluation-protocol-match-the-trial-conditions"></a>
## 评测协议与计时

RUABench 包含 73 项任务配置，若为每项配置的 3 种场景（`home`、`laboratory`、`warehouse`）各准备 5 个布局，每项配置就有 15 个初始布局，共计 1,095 个。横向对比不同策略时固定布局、本体与时间模式；对比时间模式时复用同一布局和同一份权重。

在[同一张 GPU 上并行评测](../simulation/parallel-environments.md)时，所有环境必须使用相同的速度档位；等当前批次全部环境结束后再切换档位。

| 时间档位 | 实时倍率 | 物理落后阈值 | 画面延迟阈值 |
| --- | --- | --- | --- |
| `offline` | 暂停仿真 | — | — |
| `low` | `0.125x` | 0.25 s | 2.0 s |
| `medium` | `0.25x` | 0.25 s | 1.0 s |
| `realtime` | `1.0x` | 0.25 s | 0.25 s |

<a id="evaluation-protocol-interpret-invalid-trials"></a>
在线模式每步监测物理时钟滞后与相机画面延迟（默认宽限期 0.25 s）。主机负载导致超限（`realtime_clock_overrun` 或 `realtime_image_timeout`）时，该实验记为基础设施无效（`infra_invalid`），不计入平均分。固定布局套件不会自动重试，请按[评测问题](../troubleshooting/evaluation-issues.md)中的步骤排查并续跑。策略自身超时或动作被拒按正常失败计入统计。

<a id="evaluation-protocol-read-the-scores"></a>
## 评分指标

| 指标 | 说明 |
| --- | --- |
| 成功率 | 在规定时间内完成任务的比例，先按任务内各场景取平均，再对所有任务求平均。 |
| 任务得分 | 按各任务的子目标打分（0–100 分），未完全成功时也能反映完成进度。 |
| AT-Score | 在线模式下的实时进度分（0–100 分），越早达成阶段目标得分越高。 |

在线模式下，仿真时间预算为 $B$、实时倍率为 $\rho$，对应墙钟时间预算 $H = B / \rho$。累计进度 $h(t)$ 从 0 起步，保留已获得的最高进展（上限 100）；回合提前结束时，终态进度保持至预算终点：

$$\text{AT-Score} = \frac{1}{H} \int_0^H h(t)\,dt$$

例如，两次在线实验的墙钟时间预算都是 100 秒，得分从 0 跃升到 50 后保持到结束：第 20 秒达成时 AT-Score 为 40.0，第 80 秒达成时为 10.0，而两者的最终阶段得分同为 50。

<a id="quick-evaluation"></a>
## 单集快速验证

在运行完整评测套件之前，先通过单个回合验证仿真器和[策略服务](policy-integration.md#policy-integration-start-a-0-5-endpoint)（添加 `--dry-run` 可预览工作进程的启动命令，无需启动 Isaac Sim）：

<a id="quick-evaluation-run-one-episode"></a>

```bash
python -m ruabench eval vla pi05 \
  --task pick_parcel_single --scene warehouse --seed 42 \
  --port 8780 --output runs/pick_parcel
```

运行结束后，在 `runs/pick_parcel/` 下查看 `result.json`、`env_0/episodes/*/episode_metrics.json`，以及 `review.mp4` 和 `wrist.mp4` 录像。

<a id="save-and-replay"></a>
### 保存并回放单个布局

用 `--task` 指定任务，用 `--scene` 选择场景，用 `--seed` 设置随机种子。`--save-layout` 仅支持单环境运行。程序保存初始状态后立即结束。请在同一终端依次运行以下命令，为保存和回放分别指定新的输出目录。回放时，程序从 `eval_layout.json` 读取任务、场景和种子，请省略 `--task`、`--scene` 和 `--seed`。

```bash
python -m ruabench run --task pick_parcel_single --scene warehouse --seed 42 --save-layout --output runs/capture
LAYOUT=runs/capture/eval_layout.json
python -m ruabench run --layout "$LAYOUT" --steps 5 --output runs/replay
```

检查 `runs/capture/result.json` 中的 `outcome` 是否为 `layout_captured`，再确认 `runs/replay/result.json` 中的 `valid` 为 `true`，且两份报告的 `layout_id` 一致。若初始状态校验失败，请查看 `runs/replay/differences.json`。本例只回放 5 个物理步，任务可能尚未完成，因此即使布局校验通过，`outcome` 也可能为 `failure`。若已有包含清单的本地套件目录，可用 `--suite DIR` 批量评测。

<a id="reference-layouts"></a>
### 使用参考布局自测

参考布局已开放。各团队可从 Hugging Face 上的 [RLinf/RUABench](https://huggingface.co/datasets/RLinf/RUABench/tree/main/layouts) 获取参考布局，从相同的初始状态测试模型。[官方评测](submission.md#submission-checklist)使用非公开布局。

[下载参考布局](installation.md#download-reference-layouts)后，先回放 Panda 夹爪在仓库场景中的第一个 `pick_parcel_single` 布局。以下命令只运行 5 个物理步，用于检查初始状态。

```bash
LAYOUT=./layouts/panda_gripper/layouts/pick_parcel_single/warehouse/0.json
python -m ruabench run --layout "$LAYOUT" --steps 5 --output runs/replay-reference
```

对比 `offline` 和 `medium` 两个档位时，用 `--layout` 指定同一份文件，并将结果写入不同目录。若要使用自己保存的布局，将下方的 `LAYOUT` 改为 `runs/capture/eval_layout.json`。

```bash
LAYOUT=./layouts/panda_gripper/layouts/pick_parcel_single/warehouse/0.json
python -m ruabench eval vla pi05 \
  --layout "$LAYOUT" --difficulty offline --port 8780 --output runs/pick_parcel-offline
python -m ruabench eval vla pi05 \
  --layout "$LAYOUT" --difficulty medium --endpoint ws://127.0.0.1:8780 --output runs/pick_parcel-medium
```

<a id="leaderboard-evaluate-a-pinned-suite"></a>
## 完整套件评测

将包含 `version.json` 的目录传给 `--suite`。[下载脚本](installation.md#download-reference-layouts)默认生成 `./layouts`。选择 `--embodiment panda_gripper` 时，评测程序会读取 `./layouts/panda_gripper/manifest.json`。

下面用 `--dry-run` 预览 Panda 夹爪的 RPent 评测命令，无需启动仿真。

```bash
python -m ruabench eval agent rpent \
  --suite ./layouts --embodiment panda_gripper \
  --output runs/rpent-panda --dry-run
```

使用 `python -m ruabench eval` 运行固定套件评测。以 `panda_gripper` 赛道上的 π₀.₅ 为例，以下命令依次评测四个时间档位并自动打印汇总表：

```bash
python -m ruabench eval vla pi05 \
  --suite ./layouts --embodiment panda_gripper \
  --checkpoint "${PI05_CHECKPOINT_ID:?请设置 PI05_CHECKPOINT_ID}" \
  --speeds offline,low,medium,realtime \
  --endpoint ws://127.0.0.1:8780 \
  --output runs/pi05-panda
```

- **策略类型与自定义入口。** 内置支持 `vla`（`pi05`、`gr00t`、`pi05-wave01`、`gr00t-wave01`）、`wam`（`fastwam`）和 `agent`（`rpent`）；接入自定义策略模块可传入 `--spec <module>`。
- **本体赛道（`--embodiment`）。** 支持四条赛道：`panda_gripper`（42 项）、`fr3_sharpa`（8 项）、`dual_arx5_gripper`（18 项）和 `dual_arx5_sharpa`（5 项）。
- **子集筛选与预检。** 可重复传入 `--tasks`、`--scene`、`--layout-index` 仅评测指定子集；VLA 和 WAM 套件可用 `--check-config` 校验配置或 `--dry-run` 预览运行命令。
- **权重标识与布局/资产路径。** π₀.₅、GR00T（含 Wave01 版本）及 FastWAM 在运行、续跑与汇总套件时请传入相同的 `--checkpoint` 权重标识（`--dry-run` 与 `--check-config` 可省略）。资产依次按 `--asset-root` → `RUABENCH_USD_ASSETS` → 本地 `./assets`（未显式传 `--cache` 时）→ 下载至 `--cache`（默认 `~/.cache/ruabench`）解析。
- **断点续跑与多卡分片。** 中断后以相同参数和输出目录重跑会自动跳过 `completed.json` 身份匹配且通过结果校验的实验。VLA 和 WAM 套件可按分片启动（例如 `--shards 4 --shard 0 --gpu 0`），全部分片完成后去掉 `--shards` 与 `--shard` 并加上 `--summary` 合并生成总表。

RPent 套件自动汇总。请省略 `--run`、`--summary` 和 `--check-config`，用 `--dry-run` 预览命令。单次评测结果写入 `<output>/<embodiment>/<task>/<scene>/<seed>/<tier>/`，各档汇总位于 `<output>/<embodiment>/<tier>/`。

<a id="leaderboard-verify-the-result-package"></a>
### 输出文件

```text
runs/pi05-panda/
├── summary_table.md
├── summary_table.csv
└── <tier>/                                 # offline / low / medium / realtime
    ├── summary.json
    └── <task>/<scene>/<seed>/
        ├── completed.json
        └── environment/
            ├── review.mp4                  # 外部视角录像
            ├── wrist.mp4                   # 腕部视角录像
            └── env_0/
                ├── result.json
                └── episodes/<episode-id>/
                    └── episode_metrics.json
```

---

← 上一篇：[配置说明](configuration.md) &nbsp;|&nbsp; 下一篇：[榜单提交](submission.md) →
