# 难度曲线打分与汇总

本文说明 RBench 时间流速难度评测的**评分口径**与独立汇总脚本 `scripts/reports/score_difficulty.py` 的使用方法。时间流速的运行时实现与配置契约见[难度控制与时间流速机制](difficulty.md)。

## 评分设计与三条原则

单个离线结果或单一实时点位只能看到截面，无法区分“做不到”与“太慢”，也无法衡量推理加速方法带来的收益。在多档仿真速度 `ρ_1 < ρ_2 < ... < ρ_K`（默认对数等距 `ρ ∈ {1/8, 1/4, 1/2, 1}`）加 `offline` 基线上汇总成绩时，遵循三条原则：

1. **在对数等距档位上等权平均**：这等价于“成功率 vs log ρ”曲线下的面积（AUC）。不对更难的档位额外加权——能在难档位成功的系统通常在易档位也成功，等权平均本身已累进奖励难档位，避免重复计权与人为权重偏差。
2. **离线模式不进入加权和**：`offline` 衡量的是无时间压力下的能力上限而非速度，因此单独报告并作为速度保持率的分母，避免将能力不足与延迟过高混在一起。
3. **先按任务算分，再跨任务宏平均**：各任务的时间敏感度差异很大，每个 `(task, ρ)` 档位应跑多个 seed，先在单任务内计算各档成功率与任务得分，再跨任务取平均。

## 指标定义

### 1. 主指标：成功率曲线、时间得分 `S` 与速度保持率 `R`

对任务 `m ∈ {1, ..., M}` 与档位 `ρ_k`（`k = 1, ..., K`），仅在**基础设施有效回合**（`valid == true`）上统计成功率 `SR_m(ρ_k)` 与离线成功率 `SR_offline,m`：

```text
单任务时间得分        S_m = (1 / K) · Σ_{k=1..K} SR_m(ρ_k)
单任务速度保持率      R_m = S_m / SR_offline,m   （若 SR_offline,m = 0 则记为 N/A）

跨任务宏平均时间得分  S̄   = (1 / M) · Σ_{m=1..M} S_m
跨任务离线均值        SR̄_offline = (1 / M) · Σ_{m=1..M} SR_offline,m
跨任务总速度保持率    R   = S̄ / SR̄_offline       （在同时具备 S_m 与 SR_offline,m 的配对任务上计算）
```

采用“均值之比”而非直接平均 `R_m`，可以避免某些任务 `SR_offline,m = 0` 导致的 `0/0` 无定义问题，以及离线成功率极低（如 `1/5`）时小分母噪声放大问题。JSON 输出中同时保留 `speed_retention_R_per_task_mean` 作辅助诊断。

**数值示例**：若某任务在 `ρ ∈ {1/8, 1/4, 1/2, 1}` 上的成功率分别为 `0.8, 0.6, 0.2, 0.0`，离线为 `0.8`，则：

- `S = (0.8 + 0.6 + 0.2 + 0.0) / 4 = 0.400`；
- `R = 0.400 / 0.800 = 0.500`。

### 2. 辅助诊断曲线：0–100 过程分

部分高难档位上不同系统的二值成功率可能同为 0。汇总脚本会自动读取原生 `task_result.score`（0–100 整数，归一化到 `[0, 1]`；若缺省则回退为成功 `1.0` / 失败 `0.0`），按完全相同的公式同步产出过程分曲线、`progress_time_score_S` 与 `progress_retention_R`，用于观察加速手段是否推进了任务阶段。

### 3. 有效性过滤与部署透明性

- `valid == false` 的回合（例如 `realtime_lag_exceeded` 或基础设施异常）**不计入** `SR` 与过程分分子分母，而是单独计入 `invalid_episodes` 与 `invalid_outcomes`；
- 因为时间流速评测直接依赖实际推理与通信延迟（例如本地 GPU 推理 vs SSH 隧道远程调用），建议每次汇总都通过 `--system-name` 与 `--deployment-note` 记录硬件与网络配置；脚本也会自动聚合有效回合中的 `inference_s`（mean / max-p95 / max）与 `realtime_max_lag_s`。

## 汇总脚本用法（`scripts/reports/score_difficulty.py`）

脚本仅依赖 Python 标准库，无需加载 Isaac Sim。

```bash
python -m scripts.reports.score_difficulty \
  --input outputs/eval_offline outputs/eval_realtime \
  --scales 0.125 0.25 0.5 1.0 \
  --system-name "MyVLA-v1" \
  --deployment-note "1x H100 local vLLM, no SSH tunnel" \
  --json-out outputs/difficulty_summary.json \
  --markdown-out outputs/difficulty_summary.md
```

### 常用参数

| 参数 | 默认值 | 说明 |
| --- | --- | --- |
| `--input` | 必填（可多个） | 结果根目录、原生 `result.json` 或 RPent 的 `rbench-result.json`；目录下递归查找两种文件 |
| `--scales` | `0.125 0.25 0.5 1.0` | 参与计算 `S` 的实时档位列表；支持直接传浮点数或预设名（`relaxed`、`easy`、`medium`/`middle`、`realtime`/`hard`）；脚本会检查是否对数等距并在非等距时给出告警 |
| `--system-name` | `null` | 系统名称，写入 Markdown 标题与 JSON 报告 |
| `--deployment-note` | `null` | 部署硬件、推理服务与通信链路说明 |
| `--allow-partial` | 关闭 | 默认要求任务具备全部 `K` 个实时档位才结算 `S_m`；开启后允许按已有档位计算（仍标记 `complete_realtime: false`） |
| `--json-out` | `null` | 保存结构化 JSON 报告（schema 为 `rbench.difficulty_report.v1`） |
| `--markdown-out` | `null` | 保存 Markdown 汇总表（标准输出始终会打印 Markdown 摘要） |

### 扫描去重与旧版日志兼容

- **自动去重**：脚本按 `episode_id` 去重，优先使用原生报告，再按路径由浅到深选取原生副本。主动 reset 时已结束的回合仍参与统计，中途被 reset 的回合会跳过。
- **借用 RPent 环境**：可直接汇总客户端的 `rbench-result.json`，成功和有效性取自原生环境的终态。需要原生任务过程分时，可一并传入环境端保存的 `result.json`。
- **兼容旧结果**：对于新增 `difficulty` 块之前生成的旧版 `result.json`，脚本会自动回退读取 `mode` / `resolved_config.run.mode` 与 `resolved_config.run.time_scale`（缺省按 `1.0` 处理，`offline` 按 `null` 处理）。
- **未匹配档位提示**：若目录中存在不在 `--scales` 列表里的实时档位，不会静默丢弃，而是列入 JSON 的 `unmatched_episodes` 并在 Markdown 摘要中提示。
