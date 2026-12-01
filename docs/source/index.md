# RBench 开发文档

RBench 在 Isaac Sim / Isaac Lab 中实现具有时间压力的机器人任务。当前注册 44 个单臂任务：32 个基础任务编号为 `01`–`32`，12 个组合任务保留编号 `36`–`47`；使用 Panda 机器人、共用工作区、YAML 专家技能序列、cuRobo 规划和带状态文字的视频记录。任务注册不代表通过原生验收。

基础任务的新数字别名替代旧编号映射；历史录像使用录制时编号，跨版本引用使用稳定任务 ID。完整对照见[任务编号表](tasks/task-id-mapping.md)。

**先运行一个任务，再沿着同一个任务读懂代码。** 文档以 C-TR-01 为主线：按指令从移动传送带取件并交付，分别检查识别依据、实际支撑、释放和稳定。具体版本和验收范围见任务页。

| 想做什么 | 从哪里开始 |
|---|---|
| 首次准备环境 | [安装](installation.md) |
| 下载匹配资产 | [资产下载](assets/storage.md) |
| 已有环境，运行首个回合 | [快速上手](quickstart.md) |
| 理解各目录和调用关系 | [架构与执行](guides/architecture.md) |
| 修改 YAML、机位、HDR | [配置指南](configuration/loading.md) |
| 配置时间流速难度与打分汇总 | [时间流速难度](guides/difficulty.md)、[难度曲线打分](guides/difficulty-scoring.md) |
| 添加任务、USD、技能 | [新增任务](guides/new-task.md)、[场景与资产](assets/scenes.md)、[新增技能](guides/skills.md) |
| 查接口与数据结构 | [API 参考](api/index.md) |
| 查看已有任务及实验 | [任务目录](tasks/index.md)、[实验记录](guides/testing.md#历史证据的适用范围) |

```mermaid
flowchart TD
    A[任务 YAML 与公共配置] --> B[runner 装配最终配置]
    B --> C[任务采样与场景声明]
    C --> D[World 创建机器人、场景和相机]
    D --> E[运行循环]
    E --> F[专家读取状态与反馈]
    F --> G[Decision 提交、取消、等待或结束]
    G --> H[MotionExecutor]
    H <--> I[独立 cuRobo 规划进程]
    H --> J[机器人执行]
    E --> K[过程更新、物理步进、独立判分]
    K --> E
    E --> L[单环境相机采集与后台视频编码]
    K --> M[结束、保存结果、释放资源]
```

图示为单环境 `RealtimeEnvironment` 路径，不能用于概括全部运行方式。并行路径另有 `rbench.env.camera.RenderProcess` 独立渲染器与有界共享图像缓冲；进程分离本身不证明实时性能达标。具体规划暂停和队列边界见[时间说明](guides/timing.md)。

## 首次运行顺序

```mermaid
flowchart LR
    A[安装：准备软件与解释器] --> B[资产下载：固定版本与增量]
    B --> C[快速上手：检查配置并运行]
    C --> D[检查结果和双路录像]
```

安装页只维护软件环境，资产页只维护下载步骤，快速上手从已安装的仓库开始运行，避免重复克隆和安装。

## 当前能力与边界

任务注册范围见[任务目录](tasks/index.md)，配置与随机化见[配置指南](configuration/task.md)。最终评审中的组合原型、待修改意见和历史成功视频，不自动改变运行注册表或证明当前版本通过。

| 内容 | 边界 |
| --- | --- |
| YAML 专家与 cuRobo | 专家可使用特权状态，不能等同视觉策略 |
| 离线专家录像 | 规划等待暂停仿真；不是实时 Agent/VLA 成绩 |
| 资产验收 | 文件/配置检查、物理运行、人工碰撞与外观审查分别记录 |
| 过程模型 | 温度、反应、液量等采用任务声明的工程模型，不能宣称完整流体或真实化学求解 |
| 泛化与实时性能 | 需要对应版本的多样本和墙钟实验，不能从单次成功推断 |

```{toctree}
:maxdepth: 2
:caption: 使用与任务

installation
quickstart
tasks/index
task-language
configuration/index
assets/index
```

```{toctree}
:maxdepth: 2
:caption: 实现与验证

guides/architecture
fr3-sharpa
guides/timing
guides/difficulty
guides/difficulty-scoring
guides/evaluation
guides/lifecycle
guides/new-task
guides/skills
api/index
guides/testing
guides/evaluation-metrics
development/asset-publishing
development/background-clutter
development/hdf5-huggingface
development/room-backgrounds
tasks/task-id-mapping
development/expert-hdf5
development/assembly-expert-interfaces
development/expert-step-budget
development/local-three-task-assets
troubleshooting
documentation
```
