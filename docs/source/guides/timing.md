# 时间、频率与规划等待

## 四种时间概念

| 名称 | 含义 | 当前用途 |
|---|---|---|
| 仿真时间 | 累计物理步数 × dt | 过程变化、技能等待、轨迹和任务时限 |
| 墙钟时间 | 计算机实际经过的时间 | realtime 节奏、运行滞后 |
| 规划等待 | cuRobo 子进程计算期间 | 特权 offline 暂停物理与过程；realtime 按其运行语义继续推进 |
| 相机耗时 | 渲染和读回实际耗时 | 单环境同步路径可能阻塞；并行路径另由独立渲染进程处理 |

```mermaid
sequenceDiagram
    participant Env as 环境主线程
    participant Plan as 规划子进程
    participant Camera as 渲染与读回
    Env->>Plan: 请求目标规划
    Env->>Env: 物理步：0.005 s
    Env->>Env: 物理步：0.005 s
    Note over Plan: 独立计算；不决定物理能否推进
    Env->>Camera: 到相机边界，capture()
    Note over Env,Camera: 主线程等待采集返回；仿真时间不因耗时自动增加
    Camera-->>Env: 图像
    Plan-->>Env: 轨迹或失败反馈
    Env->>Env: 验证起点、执行轨迹、继续物理
```

此图描述 `RealtimeEnvironment` 单环境、同步采集路径中的 realtime 调用顺序；特权 offline 在规划等待期间暂停物理、过程和仿真计时。图不按线程耗时比例绘制，也不是并行运行路径的拓扑。

独立渲染进程的双路帧带仿真时戳，按提交顺序返回。Realtime 队列满时在剩余时限内等待可用空间。初始化等待首帧使用独立的启动时限。

## 频率各自控制什么

| 设置 | 当前公共默认值 | 实际作用 |
|---|---|---|
| simulation.physics_hz | 200 Hz | 每步 dt=0.005 s |
| robot.joint_control_hz | 200 Hz | RobotManager 内更新关节驱动目标 |
| camera.frequency_hz | 20 Hz | 每 10 个物理步采集一次 |
| runtime.control_hz | 20 Hz | 动作接口周期为 0.05 s，同时用于公开状态和事件的控制边界 |
| Skill.decision_interval_s | 0.05 s | 技能的常规新目标决策间隔，接触检查不只在该边界 |

上述是公共 YAML 默认值，任务、变体与 CLI 可能覆盖，以最终配置为准。配置的控制频率不能证明视觉模型已按此频率运行；专家由运行循环调用，模型通信的实际行为需按对应入口验证。

## offline 与 realtime

VLA 的 `--policy-factory` CLI、SDK `run()` 和 Agent 共用按 `env_id` 路由的 `InteractiveBridgeGroup`，而不是仅提供同名的运行模式：

| 环境接口 | Agent | VLA |
| --- | --- | --- |
| `get_metadata` | 初始化环境契约 | 初始化环境契约 |
| `observe` | 获取视觉与机器人状态 | 生成模型输入 |
| `execute` | 提交原生动作段 | 提交模型预测的原生动作段 |
| `motion_state` | 查询执行状态 | 查询推理后的公开状态与终止状态 |
| `wait` / `gripper` / `plan_path` | 可选控制工具 | 共用环境接口；纯动作预测循环不调用 |
| `finish` | 停止控制并按任务契约返回 | 模型返回 `{"finish": true}` 时调用 |
| `close` | 关闭所选环境 | 控制器生命周期关闭所选环境 |

两者的执行反馈、错误恢复与原生终局结果由同一个 bridge 处理。VLA 工厂仍在独立进程加载，模型依赖不进入物理主线程。
Agent 可以启用路径规划；VLA 默认只提交预测动作，不启用规划工具。`env_N/policy-events.jsonl` 保存 VLA 推理和接口调用计时；
原生 `env_N/events.jsonl` 保存物理与执行事件。交互路径不使用旧 worker 路径的原生 `inference_s` 汇总，不能把该空字段解释为零推理耗时。
每个环境有独立请求队列、待执行动作与终态观测；多环境 worker 回复按 `env_id` 分发，并校验 `episode_id` 和 `request_id`。
SDK 的 `reset/observe/step/chunk_step/finish/close` 保留批量接口，模型控制的 `run()` 统一走交互桥；远程 Agent 不允许自行 reset 评测。

VLA 的入口支持两种模式，使用相同的相机观测、动作段格式和原生任务判定：

```bash
python -m rbench run --policy-factory policy.openvla_oft.client:create \
  --mode offline --camera --task C-TR-01 --scene warehouse --control-hz 20 \
  --planner-python /path/to/planner/bin/python --output outputs/oft-offline
```

模型服务需预先启动；将 `--mode offline` 改为 `--mode realtime` 即切换时钟语义。
`--control-hz` 应匹配具体 checkpoint 的动作采样频率，示例中的 20 Hz 不是所有模型的统一值。
π0.5 同样使用这个入口，将 factory 换为 `policy.pi05.adapter:build_policy` 并配置其服务和契约。

VLA 的 `joint_abs` 动作从当前已下发的关节目标和夹爪宽度开始插值。跟踪滞后时，下一条绝对目标不会把命令重新拉回实测位置；初次激活使用 reset 已建立的命令目标，跨 chunk 时也保持连续。插值比例和动作周期不变：默认 20 Hz 下仍为 40 ms 插值和 10 ms 保持。`joint_delta`、手部单独动作和专家规划轨迹仍使用原有实测起点语义，规划轨迹的起点容差不变。

旧版本使用实测起点的 VLA 结果应与命令连续起点结果分列，不能把执行合同变化计作权重改进。回归对照和复核方法见[动作命令连续性](vla-command-continuity.md)。

VLA `offline` 在等待预测时暂停物理和任务过程，动作段仍按物理步执行；下一次预测使用动作段完成后的图像。
`realtime` 在推理期间继续推进世界。两种模式的任务步数预算和成功判定相同，但由于推理等待期间世界是否变化不同，轨迹和结果不要求相同。
离线渲染允许等待，且不使用 realtime 的墙钟滞后阈值；RTF 包含推理和渲染等待，不能作为实时可行性结论。
并行环境共享物理时钟，offline 下一个环境等待预测也会阻塞共享步进；需要独立计时时应每进程运行一个环境。


特权 `offline` 专家在 cuRobo 规划/重规划期间暂停物理、任务过程和仿真时钟，不新增训练帧。动作执行、沉降、加热和等待来料仍正常推进。规划超时使用墙钟时间；暂停事件及 `freeze_during_planning` 应与录像一起保存。录像队列满时可能等待编码，不承诺一秒墙钟对应一秒仿真。

Realtime 使用固定物理步长，并根据墙钟调节等待。在 1× 档，仿真时钟滞后和最早待返回图像的默认告警线均为 250 ms。超过 500 ms，或持续高于告警线达到 250 ms，当前仍在运行的受影响环境标为基础设施无效。已确认的有效终局保留。短时过载的监测记录在 `result.json` 的 `realtime_timing`，实际墙钟包括渲染等待和卡顿。

判定终局的最后一个物理步也要通过时钟和待图检查。SDK 重置时排除场景装载和首帧预热用时。部分环境重置时，仍在运行的环境保留已累计的超线时间。

策略、共享交互接口以及 SDK 的观测和动作反馈均在图像过期时等待新鲜的双路观测，已提交的动作与物理继续按原节拍推进，队列上的有界等待也计入墙钟。原生运行器记录每次尝试。GR00T 和 OpenVLA-OFT 的 `batch.py` 按环境结算，在硬超限或持续超线导致此次运行无效时，按原任务、场景、seed、方法及预算补跑一次。仅部分环境需要补跑时，保留已结束环境的成绩以及原批次共用的背景。每个 seed 采用首个有效终局，连续两次无效则成绩为空。

其他 Agent 或模型评测入口可调用 `rbench.evaluation.realtime_retry.run_realtime_batch(output, seeds, launch)`。回调 `launch(path, seeds)` 在指定目录为这些 seed 启动新的环境和策略会话，返回原生进程退出码。若补跑的第一个 seed 变化，回调应通过 `--hdr` 传入原运行解析出的共享背景纹理。每个 `env_N/result.json` 保留该次运行的结果，顶层 `realtime_attempts.json` 记录两次尝试及各 seed 最终采用的成绩。

实时模式支持用 `--time-scale` 设置速度 `ρ ∈ (0, 1]`。物理步、渲染队列和终局检查共用墙钟截止时间 `epoch + sim_time / ρ`。详见[难度控制与时间流速机制](difficulty.md)和[难度曲线打分与汇总](difficulty-scoring.md)。

| 现象 | 是否等同于“不等待模型” |
|---|---|
| 空动作重复执行到最大步数 | 不能单独证明；需要检查推理期间有没有步进 |
| 规划在另一进程 | 进程分离本身不能证明持续步进，需检查运行模式及事件 |
| physics_hz 高于 camera_hz | 表示多个物理步对应一帧，不证明并发 |
| 无相机实时探针通过 | 不能替代带相机实时验收 |

实时规划目标起点过期可能被拒绝；不能在声称持续推进的评测中悄悄暂停世界，或无提示执行过期目标。失败原因见运动反馈和事件。
