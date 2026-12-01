# 测试与验收

## 软件检查

```bash
python -m pip install -e ".[dev,usd]"
python -m rbench list --json
python -m rbench run --task C-TR-01 --check-config
python -m pytest -q
python -m ruff check rbench scripts tests
```

软件检查覆盖配置、接口、独立时钟、技能阶段、异常/资源回收、任务规则和源合同。它不验证 RTX 外观或实际物理抓取。

```mermaid
flowchart TD
    A[配置与接口检查] --> B[任务判分测试]
    B --> C[资源与记录异常检查]
    C --> D[一个受影响任务原生运行]
    D --> E{valid 且 success 且实际接触证据正确}
    E -->|通过| F[保存验收记录]
    E -->|失败| G[定位原因，定向修复与复查]
```

## 原生运行和批量脚本

先按[快速上手](../quickstart.md)跑 C-TR-01。下例是实际顺序批量脚本；不是历史八进程调度器：

```bash
python scripts/run/run_task_batch.py --configs rbench/task/config/C-TR-01/task.yaml --panda-usd /path/to/panda_instanceable.usd --planner-python /path/to/planner/python --planner-cache /path/to/planner/cache --output outputs/batch --count 3 --video all
```

`--count 3` 使用 seed 0、1、2。批量脚本的 `--video none/first/all` 控制哪些回合启用相机；它不恢复原始视频/逐帧 PNG 开关，启用时仍只有 review.mp4。默认 none，需要录像请显式选 first 或 all。

续跑保留已有回合并核对任务、seed 与相关选项；没有源码哈希门禁。条件变化仍需如实记录，不能把混合条件汇总为同一次公平对照实验。

## 成功、有效和清理

| 情况 | 判读 |
|---|---|
| valid=true, outcome=success | 任务判分成功且运行条件有效，仍需查实际接触 |
| valid=true, outcome=timeout | 有效超时，不是成功 |
| outcome=expert_failed | 专家操作/规划失败；与任务模型 failure 区分 |
| valid=false | 基础设施失效，不能计有效任务成功 |
| 编码或关闭出错 | 主线程收到失败，查 failure/cleanup 日志 |

任务页中的历史截图和成绩各有对应版本，不能混为当前实现的新成绩。

## 采集与复现记录

冻结代码提交及未提交补丁、资产版本/文件清单或哈希、解析后的配置、seed、机器人/夹爪模型和环境依赖。记录所选抓取候选、相机视角/内外参、图像采集时戳、观测和动作提交时戳、实际关节状态与规划轨迹。仓库现有输出见[记录 API](../api/recording.md)；缺少的数据需要单独采集和验证，不能假定视频已经包含无损训练数据。

动作表示也要明确：稀疏末端目标与高频关节控制序列不能互换。专家使用的特权真值和策略实际观测分开记录；offline 规划暂停与实时评测分开统计，详见[时间说明](timing.md)。重放、重渲染及重新评分只提供各自范围的证据，稀疏状态不能重建遗漏的连续接触或 dwell 时长。

保留全部尝试和失败，区分任务/专家失败与基础设施无效。校准 seed 与评估 seed 分开；报告样本覆盖、通过率及墙钟吞吐，不用成功片段替代完整回合，不覆盖失败后重试的原记录。批量脚本已有结果会保留，不会自动重跑失败来补足成功数量。

## 历史证据的适用范围

```{warning}
以下记录来自旧文档引用的外部证据包，本次没有重新执行或逐帧复核。历史 57 项任务统计不对应当前 38 项注册任务；混合版本补跑不等于同一冻结版本全通过。原始文件、未提交补丁或 recorder hooks 缺失时，必须保留复现限制。
```

### ten-seeds-01（2026-10-10）

记录来源：`C:/Users/Public/RBenchArchitectureRefactor/ten-seeds-01/experiment.json`、`SUMMARY.json` 和各回合 `result.json`。冻结源码基准为 `5bcb85f436bcf4251bae747b348a04f80f67f8d6`（2026-10-10 16:12:26 +0800），还保存了 `source-changes.patch`；仅 commit 号不足以复现这一批的工作树。

| 条件 | 值 |
|---|---|
| 任务 / seeds | 57 项 × seed 0–9，共 570 回合，无自动重试 |
| 执行 | CPU 物理，GPU RTX 和 GPU cuRobo，离线 |
| 相机 | 1280×960，25 fps |
| 并发 | 外部实验脚本 8 个独立进程；项目批次工具仍为串行 |
| 策略 | 特权真值脚本技能专家；非视觉模型性能 |
| 当前区别 | 历史 57 项任务及输出/HDR；当前注册 38 项，不能作为当前版本成绩 |

![历史各类成功率，详见下表](../_static/historical_rates.svg)

该图分母包含该类所有计划回合；图表描述同一份历史数据，不代表当前工作树成绩。每个任务只测试十个 seed，不能推出未测试随机布局的成功率。

| 类别 | 有效成功 | 全部回合 | 成功率 |
|---|---:|---:|---:|
| 搬运与存储 | 81 | 90 | 90.0% |
| 温度与材料 | 110 | 110 | 100.0% |
| 规则匹配 | 47 | 50 | 94.0% |
| 滚动与接取 | 60 | 60 | 100.0% |
| 液体供给与泄漏 | 60 | 70 | 85.7% |
| 科学过程 | 68 | 70 | 97.1% |
| 装配与订单 | 78 | 90 | 86.7% |
| 液体实验 | 30 | 30 | 100.0% |
| 合计 | 534 | 570 | 93.7% |

| outcome | 回合数 |
|---|---:|
| success | 534 |
| timeout | 10 |
| failure | 7 |
| expert_failed | 19 |


`valid` 在这批 570 回合均为 true；有效与成功分开统计。expert_failed 是专家/运动失败，timeout 是到任务时限，failure 是任务判分失败。成功计数同时要求 valid=true 与 outcome=success。

### seed 与实际随机性

十回合用不同整数 seed。是否改变物体位置取决于该任务 randomization 和 sample_episode/reset，不能把“seed 不同”直接理解为所有物体都随机移动。C-TR-01 有 pickup、容器、机器人、灯光、干扰物随机流；规则任务还会改变题面。每回合的 result.json.sampled_randomization、entity_specs 和事件初始状态保存实际取值。

### 查找历史证据

本地总报告：`C:/Users/Public/RBenchArchitectureRefactor/ten-seeds-01/REPORT.html`。
历史报告按任务和 seed 保存证据；只能在取得对应原始包后查阅。当前任务页仅引用已经确认的资源，不能通过替换 seed 或目录字符串生成未经确认的视频链接。旧绝对路径只标识来源，不能直接在本机执行。


### matrix-v67 与后续补跑

旧采集记录的 matrix-v67 使用 seed 0、1，共 57 项任务、114 回合：93 个有效成功，21 个失败，完整严格审计退出码为 1。其源码指纹为 `76ed08252cfce989c6931c9d0132ccead271f8bed8d6306d6b50ca862ecba9af`（396 文件），资产指纹为 `e3317833a46f817f54edc93c5b52e1afc98a59e6e36a95cc8791b0b13a61e858`（1189 文件）；它们是历史文件集指纹，不是 Git 提交号。

后续跨版本补跑的“57/57 暂时通过”实际是 51 项各 2/2、6 项各 1/2，总计 108/114 成功，仍有 5 个任务失败和 1 个相机初始化失败。不能改写为同一版本 114/114 成功，也不能转写为当前任务验收。旧 PNG 序列后来已清理，部分日志保留的文件名不能证明原始图像仍可取得；相关视频也不替代缺失的高频状态或无损 RGB 数据。
