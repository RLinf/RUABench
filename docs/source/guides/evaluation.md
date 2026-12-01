# 离线评测与物理回放

`rbench eval` 在一个离线 RBench 环境里运行 VLA 或 RPent Agent。等待策略输入时仿真时间暂停。指定 `--save-replay` 后，环境保存初始布局、两路 RGB 和每个物理步实际下发的控制。之后可以用 `rbench replay` 重新跑物理、判分并生成双路视频。

以下命令使用已能运行 Isaac 和 RBench 的 Python 环境。保存和回放 HDF5 需要安装 RBench 的 `dataset` extra。

## VLA

先启动适配器对应的推理服务。

| 选择 | 服务配置 |
| --- | --- |
| `pi05` | 设置 `RBENCH_PI05_ENDPOINT` 和与权重匹配的 `RBENCH_PI05_CONTRACT` |
| `openvla-oft` | `RBENCH_OFT_ENDPOINT`，默认 `http://127.0.0.1:8778` |
| `gr00t` | `RBENCH_GR00T_ENDPOINT`，默认 `http://127.0.0.1:8779` |

跑一个最多 200 个物理步的短回合。换成表中的其他选择即可使用对应适配器。

```bash
python -m rbench eval vla openvla-oft --task C-TR-01 --scene warehouse --seed 0 \
  --steps 200 --save-replay --output outputs/ctr01-vla-short
python -m rbench replay outputs/ctr01-vla-short --output outputs/ctr01-vla-replay
```

## RPent Agent

先按仓库 `policy/rpent/README.md` 安装 RPent 和 RBench 适配器。`--planner`、`--model` 等选项传给 RPent。`--env-args` 传给原生 Isaac 环境。

```bash
python -m rbench eval agent rpent --task C-TR-01 --scene warehouse --seed 0 \
  --planner api --model PROVIDER:MODEL \
  --env-args='--steps 200 --depth --planner-python /path/to/planner/bin/python' \
  --save-replay --output outputs/ctr01-agent-short
python -m rbench replay outputs/ctr01-agent-short/environment \
  --output outputs/ctr01-agent-replay
```

如果两边用不同的 Python 环境，在评测命令里用 `--rpent-bin` 指定 RPent 可执行文件，用 `--env-python` 指定能导入 Isaac、RBench 和 RPent 的解释器。

## 固定场景与输出

使用 `--task` 时，省略 `--scene` 会沿用任务配置的默认场景。显式指定 `--scene` 可覆盖默认值。

对比多种策略时，可以用 `--layout /path/to/eval_layout.json` 让它们从同一场景开始。布局已包含任务、场景、seed、步数预算和相机设置。要对照短回合，直接使用短回合录制生成的布局，并省去命令中的 `--task`、`--scene`、`--seed` 和 `--steps`。RPent 使用布局时，也从 `--env-args` 省去 `--depth`，沿用布局里的深度相机设置。

VLA 的录制包在 `--output` 根目录。RPent 的原生录制包在 `--output/environment/`，Agent 的日志和评测报告留在上一级。每次评测或回放使用一个空的输出目录。

```text
录制包/
├── eval_layout.json
├── episode.hdf5
├── result.json
├── review.mp4
└── wrist.mp4
```

物理回放只读取布局 JSON 和 HDF5。回放视频在新目录的 `env_0/video/`，对照结果在 `result.json` 的 `replay` 字段中。检查 `recorded_steps`、`applied_steps` 和 `matches`，再查看原始及回放的状态、结束原因、仿真时间和得分。`matches=true` 表示指标匹配，回合是否成功由各自的原生结果给出。

退出码为 0（匹配）、1（运行异常）、2（命令参数或输入校验失败）、3（回放完成但有差异）。

200 Hz 物理频率下，200 步对应 1 秒仿真。短回合常在步数预算处结束，适合核对动作有没有被完整录下和重放。有效失败也会保存完整录制包。录制中断时会留下 `episode.hdf5.partial`。HDF5 的字段和专家录制选项见[轨迹格式](../development/expert-hdf5.md)。

## 两种回放入口

- **离线评测回放**使用 `rbench replay` 读取 `--save-replay` 生成的一对 `eval_layout.json` 和 `episode.hdf5`。物理循环按录制的逐步关节位置、速度、夹爪力和工具命令推进。
- **HF 专家数据集回放**沿用数据集回放脚本。用原场景和 seed 启动任务，再按 HDF5 中的 `action` 和 `timestamp` 重放。训练用的 `trajectory.hdf5` 保持原格式。

加载 `--layout` 时，由本次命令决定是否录制。用 `--save-replay` 导出完整回放包，用 `--save-layout` 单独导出成功回合的布局。两者互斥。
