# 难度控制与时间流速机制

本文说明 RBench 当前的**时间流速难度控制机制**、配置与 CLI 入口，以及面向未来难度轴的统一上报契约。多档位结果的聚合统计与打分公式见[难度曲线打分与汇总](difficulty-scoring.md)。

## 为什么引入时间流速 ρ

RBench 原有的两种模式各有局限：

- `offline`：在推理/规划期间暂停物理与过程时钟，用于衡量**无时间压力下的能力上限**；
- `realtime`（默认 1:1 实时）：真实墙钟与仿真时钟按 1:1 同步，当模型或链路延迟较高时容易全 0%，既测不出系统离实时还差多少，也难以量化加速方法带来的收益。

在 `realtime` 模式下引入仿真速度因子 `ρ ∈ (0, 1]`（配置项 `runtime.time_scale`，含义为**每真实墙钟秒推进的仿真秒数**）：

- `ρ = 1` 为 1:1 实时；
- `ρ < 1` 时仿真世界相对真实墙钟被放慢为 `ρ` 倍，被测 VLA / Agent / 双系统获得 `1 / ρ` 倍的真实响应时间；
- 数学上完全等价于：**世界保持 1:1 真实物理流速，而被测系统推理加速了 `1 / ρ` 倍**；
- 推荐的默认对数等距档位为 `ρ ∈ {1/8, 1/4, 1/2, 1}`（即 `0.125, 0.25, 0.5, 1.0`），外加 `offline` 作为无时间压力参考基线。

## 预设难度档位（`--difficulty` / `runtime.difficulty`）

为了方便命令行与配置文件直接选择常用难度，RBench 提供 6 个标准候选预设（其中 `middle` 与 `hard` 作为常用别名自动归一化，原有 `--mode` + `--time-scale` 保持完全兼容）：

| 预设名（`difficulty`） | 兼容别名 | 解析出的 `mode` | 解析出的 `time_scale`（`ρ`） | 含义 |
| --- | --- | --- | --- | --- |
| `offline` | — | `offline` | `1.0`（上报为 `null`） | 离线能力基线（推理/规划期间暂停仿真） |
| `relaxed` | — | `realtime` | `0.125`（`1/8×`） | 宽松实时，8 倍真实响应时间 |
| `easy` | — | `realtime` | `0.25`（`1/4×`） | 简单实时，4 倍真实响应时间 |
| `medium` | `middle` | `realtime` | `0.5`（`1/2×`） | 中等实时，2 倍真实响应时间 |
| `realtime` | `hard` | `realtime` | `1.0`（`1×`） | 1:1 满速实时 |
| `custom` | — | `realtime` | 需显式指定 `--time-scale` | 自定义实时流速 `ρ ∈ (0, 1]` |

- **冲突校验**：指定固定预设（如 `easy`）时若同时传入冲突的 `--mode` 或 `--time-scale` 会直接报错；指定 `custom` 时必须显式提供 `time_scale` 且仅允许 `realtime` 模式。
- **自动推断**：若仅使用 `--mode` / `--time-scale`（未显式传 `--difficulty`），系统会自动将 `(mode, time_scale)` 对应到上述规范预设名（非常规流速记为 `custom`）并写入上报的 `difficulty.preset`。

## 运行时机制（`SimulationClock`）

`SimulationClock` 计算墙钟截止时间，`RealtimeGuard` 判断持续超限。以下是调速后各项时间的口径。

| 机制项 | 原先 `realtime`（`ρ = 1`） | 引入 `time_scale`（`ρ ∈ (0, 1]`） |
| --- | --- | --- |
| 物理与任务动力学 | 每步 `dt = 1 / physics_hz` | **完全不变**（物体速度、反应/流体过程、成功判定均按仿真时间推进） |
| 动作块与录像帧率 | 控制步 `1 / control_hz` 仿真秒，相机按 `camera_hz` 仿真帧率采集 | **完全不变**（`review.mp4` / `wrist.mp4` 仍为正常 1x 仿真速度播放） |
| 节拍目标墙钟 | `epoch + now` | `epoch + now / ρ` |
| 渲染提交窗口 `capacity_deadline_s` | 启用宽限时用当前物理步的截止时间，关闭宽限时用下一步 | 所选物理步的仿真时间除以 `ρ`，再加到 `epoch` |
| 渲染快照年龄门限 `image_age_budget_s` | 未显式配置 `max_image_age_s` 时等于 `max_lag_s`（`0.25 s`） | 未显式配置时按仿真新鲜度等价缩放为 `max_lag_s / ρ`（上限 `30 s`）；显式配置 `max_image_age_s` 时原样保留 |
| 墙钟落后检查 | `monotonic() - epoch - sim_time` | `monotonic() - epoch - sim_time / ρ`。默认 250 ms 告警，超过 500 ms 或连续超线达到 250 ms 后判为无效 |
| `reset` 后重基准 | 停批重置为 `now_wall - sim_time` | 停批重置为 `now_wall - sim_time / ρ` |
| 实时率报告 | `rtf = sim_time_s / wall_time_s` | 保留 `rtf`，同时补充 `target_rtf = ρ` 与 `pace_ratio = rtf / target_rtf`（贴合节拍时约等于 `1.0`） |

**附带工程收益**：当 `ρ < 1` 时，每个物理步与渲染帧可用的真实墙钟余量同步放大为 `1 / ρ` 倍，可以减少计算过慢导致的 `realtime_clock_overrun`，同机也可开启更高并发度来抵消慢速档的墙钟时长。

### 为什么保留 `mode: offline | realtime` 而不使用 `time_scale = 0`

`offline` 与 `ρ → 0+` 的语义不同：`offline` 在模型推理与规划期间暂停世界，但在动作执行和 `wait` 期间**不限速全速推进物理**；而 `realtime` 配合 `ρ < 1` 是在整个回合（含推理与动作执行）中按 `ρ` 稳定节拍运行。因此 `mode` 与 `time_scale` 保持正交：

- 合法范围：`0 < time_scale <= 1.0`（v1 不支持 `> 1.0` 的快进模式）；
- 冲突校验：`mode: offline` 下不允许设置 `time_scale != 1.0`；`rendering.submission_phase_s` 不为空时要求 `time_scale == 1.0`。

### VLA 离线模式与 RPent 适配

- **顺序 VLA（`policy.kind = vla`）**：在 `realtime` 模式下直接兼容任意 `time_scale ∈ (0, 1]`；`offline` 基线通过统一的交互与离线暂停机制支持各类 VLA 工厂（如 GR00T、OpenVLA-OFT、Pi0.5 等）。
- **RPent 交互接口（`InteractiveBridge` 与 `policy/rpent`）**：
  - `wait(seconds)` 在 `offline` 和 `realtime` 下统一按**仿真秒**执行（服务端通过 `env.wait` 推进对应物理步数）；
  - `InteractiveBridge.call` 与 `RBenchEnvClient` 会按 `max(base_timeout_s, sim_duration_s / ρ + margin_s)` 自动放宽 `wait` / `gripper` / `execute` 的墙钟超时，避免慢速档误触 120s/130s 超时中止；
  - **`time_scale` 不暴露给模型**：既不写入系统 Prompt，也会在 `RBenchToolkit._capture` 构造给模型的 `control_metadata` 时过滤掉 `difficulty` 与 `time_scale`；模型只通过观测中的 `sim_time_s` 与 `captured_sim_time_s` 感知世界时间，避免 LLM 因获知 `ρ` 而改变推理策略，从而保证“世界放慢 `ρ`”与“系统提速 `1 / ρ`”评测语义一致；服务端 `env.wait` 也会直接返回基于实际等待起点计算的 `waited_s`。

## 配置与命令行用法

### 原生 RBench Runner

```bash
# 直接按预设难度运行（支持 offline / relaxed / easy / medium(middle) / realtime(hard) / custom）
python -m rbench.runner --task C-TR-01 --difficulty offline --output outputs/c_tr_01_offline
python -m rbench.runner --task C-TR-01 --difficulty easy --output outputs/c_tr_01_easy
python -m rbench.runner --task C-TR-01 --difficulty medium --output outputs/c_tr_01_medium
python -m rbench.runner --task C-TR-01 --difficulty realtime --output outputs/c_tr_01_realtime
python -m rbench.runner --task C-TR-01 --difficulty custom --time-scale 0.3 --output outputs/c_tr_01_030

# 也完全兼容直接指定 --mode + --time-scale（专家或 VLA 均可）
python -m rbench.runner --task C-TR-01 --policy-factory my_pkg:build_vla --camera \
  --difficulty easy --output outputs/vla_easy
python -m rbench.runner --task C-TR-01 --policy-factory my_pkg:build_vla --camera \
  --mode realtime --time-scale 0.25 --output outputs/vla_025
```

也可在实验目录的 `runtime.yaml` 中配置（直接写 `difficulty` 预设，或写 `mode` + `time_scale`）：

```{code-block} yaml
difficulty: easy
max_lag_s: 0.25
```

### RPent 评测入口

```bash
# 自动拉起环境并按预设设置难度（不要在 --env-args 中重复传 --difficulty 或 --time-scale）
rpent --robot rbench --task C-TR-01 --scene warehouse --seed 0 \
  --difficulty easy --output-dir outputs/rpent_easy

# 自定义流速档位
rpent --robot rbench --task C-TR-01 --scene warehouse --seed 0 \
  --difficulty custom --time-scale 0.3 --output-dir outputs/rpent_030

# 连接已有 env_server 时，显式传 --difficulty 或 --time-scale 会校验与服务端一致
rpent --robot rbench --env-endpoint http://127.0.0.1:8785 --difficulty easy \
  --output-dir outputs/rpent_borrowed_easy
```

## 可扩展的数据契约（面向未来难度轴）

为了避免“先做时间流速、后面加不可预测性/传感噪声时推翻重来”，当前采用**配置按子系统归属 + 上报统一 `difficulty` 投影块**的分层设计：

- **配置归属**：时间流速属于调度层，放在 `runtime.yaml`；`--difficulty` / `runtime.difficulty` 预设作为顶层展开入口，当前展开到 `(mode, time_scale)`，未来若新增不可预测性/中途扰动轴（`task` 层）或传感延迟/丢帧轴（`camera`/`rendering` 层），可在预设展开层统一映射而不破坏各子系统职责。
- **统一上报契约**：所有运行结果（`result.json`、各环境 `env_i/result.json` 与 `InteractiveBridge.metadata`）从 v1 起固定输出结构化 `difficulty` 块：

```json
{
  "mode": "realtime",
  "target_rtf": 0.25,
  "pace_ratio": 0.998,
  "difficulty": {
    "schema": "rbench.difficulty.v1",
    "preset": "easy",
    "timing_mode": "realtime",
    "time_scale": 0.25
  }
}
```

在 `offline` 模式下，`difficulty.time_scale` 与 `target_rtf` 均显式记为 `null`，防止下游脚本将离线回合误归入 `ρ = 1.0` 档位。未来新增其他难度轴时只需在 `difficulty` 字典中追加对应键，现有日志与[打分汇总脚本](difficulty-scoring.md)保持向前和向后兼容。
