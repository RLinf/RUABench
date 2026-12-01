# 统一评测指标

每个试次使用独立的 episode ID。命令行、并行环境及 Python SDK 在
`env_N/episodes/<episode_id>/episode_metrics.json` 保存评测记录，在 `result.json`
保留原生报告。预登记时为每个方法、运行模式、任务、场景和 seed 各写一条记录。

| 指标 | 口径 |
| --- | --- |
| 成功率 | 最终成功数除以已计分试次数。方法输出非法动作、耗尽预算等均可计为失败。基础设施无效、待决和人工介入分别列出。记录保留原生任务状态与原因、运行终止原因，以及协议结论的依据。 |
| 子任务得分 | 总分取自 `TaskResult.score`。RBench 成功得 100 分，失败时按任务原生规则结算。分别记录子项得分、权重和达成状态，终局调整分单列。汇总同时报告各子项的测量数和缺失数。 |
| 执行耗时 | 从首次可执行到原生回合结束记为 `stop_s`，到确认排空记为 `run_s`，两者之差为 `tail_s`。只有最终成功才报告 `success_s`。计时使用同一单调墙钟，环境启动和录像导出另计。 |
| Agent Token | 仅对 `method_kind=agent` 统计输入和输出，可按模型、提供方、模块和阶段拆分。Agent 的用量没有证据时记为 `unknown`，已取得部分计数时记为 `partial`。VLA、WAM 和基线的回合 `token_ledger` 与汇总 `token_usage` 均显示 `"-"`。 |

例如，策略提交越限动作时，原生任务可以仍为 `running`。
此时 `stop_reason=agent_invalid_action`，协议将该试次计为方法失败，保留最后一次任务得分。
以 `RBench.TaskResult.status` 判定的记录必须与原生终态一致。子任务有固定权重时，分项得分须在零和该权重之间。按剩余分数结算的完成奖励保留实际得分。连续进度可在原生报告中查看，只有完成标记进入布尔检查列。

在回合 JSON 的 `task_score` 中，用同一子项 ID 查 `weights`（满分）、`points`（实得分）和 `checks`（是否达成）。例如 W-U08 第一张空白纸盖章并抬章后，若重复盖章导致回合失败，两张空白纸分别得 45、0 分，整轮完成项得 0 分，总分为 45。W-U07 若挂杯稳定成功但未记录拾杯，三项实得分为 0、55、30，另记 `completion_adjustment=15`，总分为 100。
在汇总 JSON 的 `tasks[].task_scores.points` 中按同一 ID 查看 `mean`、`measured` 和 `missing`。旧回合若只保存了总分，缺失的子项不计入该项平均分。

若任务规定专家中止时得分清零，`points` 记录各子项最终实得的 0 分，`checks` 保留最后一次观测到的达成状态。`points_before_expert_failure` 单列清零前各项分数，在回合和汇总中均可查阅。该均值只计入实际有此记录的回合。
并行评测时，某个环境的事件日志关闭失败，只将该环境的回合记为 `infra_invalid`。其他已正常结束的回合按各自的原生结果计分，整组收尾错误可在组报告的 `cleanup_errors` 中查看。
若远程推理超时或连接中途断开且后端未确认完成，记录保留 `observed_s` 和能够确认的本地
`executor_run_s`，完整的 `run_s` 与 `tail_s` 留空。截止时已提交的推理或规划按最后一条完成回执计时。录像关闭与进程资源释放另计。

原生 `result.json` 的 `rtf` 等于 `sim_time_s / wall_time_s`，这里的墙钟覆盖仿真循环。
评测记录的 `run_s` 还考虑截止后确认的在途工作。实时模式按墙钟推进并逐步检查时钟滞后，
相机独立检查待返回图像的年龄。两项超出配置容差可使运行无效。整回合平均 RTF 不参与任务打分。
SDK 首次可操作后的决策等待计入耗时。执行器暂停整组进行启动准备或重置其他环境时，活动回合的计时同步暂停。

## 运行与汇总

```bash
python -m rbench run --task CUP-SEARCH-01 --scene warehouse --seed 0 --expert \
  --mode offline --evaluation-method expert --evaluation-method-kind baseline --output outputs/eval/cup_0
python -m rbench metrics manifest.json outputs/eval summary.json
```

`manifest.json` 示例为同一方法登记两种模式。跨基准汇总时显式填写 `environment`，例如 RBench 与 LIBERO 可以各自使用同一个 `trial_id`。同一任务、场景与 seed 也可以在两种模式下复用。
每组环境、方法、执行模式、任务、场景和 seed 只登记一个 `trial_id`。基础设施故障后的重跑沿用该 ID，分别保留各次执行的 `run_id`。同一试次最多接受一个有效判定。策略初始化失败的环境单列为 `infra_invalid`，并行运行的其他环境独立计分。
`execution` 可固定对照所需的配置，例如动作、相机和物理频率、时间容差及环境数。

使用实时批量评测时，将整个批次目录交给 `rbench metrics`。汇总会用原生记录复核
`realtime_attempts.json` 的结算。两次实时故障的试次留空，有效的零分参与平均。
若仅部分 seed 补跑，清单里的 `execution.num_envs` 仍填首次运行的并发数。
`realtime_batch_attempts` 列出各次启动请求的环境数、原始得分、是否采用、拒分原因和相对文件路径。
启动时未生成原生结果的槽以 `result_missing` 留空，同批其余槽独立结算。

```json
{"trials":[
  {"environment":"rbench","method":"expert","method_kind":"baseline","mode":"offline","trial_id":"CUP-SEARCH-01/warehouse/0","task":"CUP-SEARCH-01","scene":"warehouse","seed":0,"execution":{"control_hz":20,"num_envs":1}},
  {"environment":"rbench","method":"expert","method_kind":"baseline","mode":"realtime","trial_id":"CUP-SEARCH-01/warehouse/0","task":"CUP-SEARCH-01","scene":"warehouse","seed":0,"execution":{"control_hz":20,"num_envs":1}}
]}
```

`cells` 按方法、模式、任务和场景分组，`tasks` 合并同一模式下该任务的场景。
`methods.native_sr_macro` 对任务等权，各任务内对场景等权，待该模式下全部计划试次有结论后发布。
旧记录的 `budget.mode` 可用于识别模式。清单也可固定 `budget`、`checkpoint` 和
`instruction_version`。用 `--evaluation-checkpoint` 登记模型权重版本。指令版本是实际回合指令的 SHA-256。

## Agent 用量接入

用 `--evaluation-method-kind` 为自定义方法登记 `agent`、`vla`、`wam` 或 `baseline`。
仓库已知的 VLA 工厂和 RPent 有对应的默认类型。无法识别的方法在回合和汇总的 Token 字段均显示 `"unclassified"`，表示是否适用尚未确定。
需要统计 Token 的自定义 agent 请显式登记为 `agent`。方法类型描述整个受测系统，
agent 内部调用的规划、视觉和执行模块均可上报其实际模型请求。

在策略进程的同步或异步 `--policy-factory` 中，收到提供方的用量数据后调用以下接口。

```python
from rbench.evaluation import record_model_usage

record_model_usage(
    request_id=response.id, model=response.model, provider="openai", module="planner",
    stage="planning", input_tokens=response.usage.input_tokens,
    output_tokens=response.usage.output_tokens, raw_usage=response.usage.model_dump(),
)
```

导入时按回合内的提供方、模块和请求 ID 去重。相同记录只计一次，同一 ID 的冲突快照须在源端核对后再导入。空账本显示 `unknown`，已测得的零用量保留为 `0`。

通过交互接口运行的策略按环境和 episode ID 归属请求。截止后返回的推理结果仍计入该回合的用量和耗时。

独立 SDK 客户端在 reset 或 close 前调用 `env.record_model_usage(episode_id, **entry)`。
同一请求的累计快照以稳定 ID 更新，独立重试使用新 ID。只有会话总量时使用
`granularity="session"` 与 `stage="online_unattributed"`。缓存和推理明细保留于
`raw_usage`，避免重复计算。自定义网络客户端若包装了底层传输错误，可通过
`rbench.evaluation.drain.UnconfirmedRemoteWork` 传达后端工作尚未确认结束。

RPent 自启环境时补全同一份原生记录。借用环境时在控制端 `episodes/<episode_id>/`
保存记录，汇总时扫描控制端目录。控制端在规划器返回、工具排空后发送终态确认，保留原生成功时刻和控制端尾部。
借用环境时，控制端用 `env.observe` 查询同一回合收尾后的归档结果。等待期间仿真和其他环境可继续运行。
多环境或长推理评测可用服务端 `--final-evaluation-timeout-s` 设置归档等待时限，默认 5400 秒。支持回执的控制端读取终态后按回合确认。
查询短暂断连时，控制端在时限内重试。若首次查询的计时回执丢失，后续读取的归档仍可用于计分，控制端的完整耗时留空。
若借用端点关闭、变更或等待超时，试次保持待决。自启环境仍可通过本地归档取得原生结果，缺少耗时回执时控制端完整耗时留空。
