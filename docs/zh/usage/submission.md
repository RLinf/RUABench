> [文档首页](../README.md) · [使用指南](README.md) · [在线网页版 ↗](https://ruabench.github.io/docs/zh/submission.html) · [English](../../en/usage/submission.md)

<a id="content"></a>
# 榜单提交

[参考布局](evaluation.md#reference-layouts)已开放，参评团队可从 Hugging Face 上的 [RLinf/RUABench](https://huggingface.co/datasets/RLinf/RUABench/tree/main/layouts) 获取布局，在本地自测。最终榜单成绩以**非公开布局上的官方评测**为准。

<a id="submission-checklist"></a>
## 提交自测结果和复现步骤

参评团队请按[模型评测](evaluation.md#leaderboard-evaluate-a-pinned-suite)中的步骤完成自测，并附上依赖安装步骤、模型启动命令和评测命令。RUABench 团队会按这些步骤运行模型，并将正式成绩发布到[排行榜](https://ruabench.github.io/leaderboard/)。

<a id="submission-materials"></a>
## 提交材料清单

1. **模型与运行信息。** 参评团队可按本体赛道申请评测，所选本体赛道必须完整评测全部 4 个时间模式 **（`offline`、`low`、`medium`、`realtime`）**。材料中需说明模型或策略名称、适配器类型、权重标识（`checkpoint`）及所选本体赛道。

   每次提交中，**同一机器人本体的所有任务和四种时间模式必须使用同一套策略系统**：模型权重、智能体框架（harness）、提示词生成规则、记忆库（memory）、工具和技能库须在正式评测前固定，不得按任务或时间模式切换。

   **单臂夹爪赛道的 10 项组合任务**仅用于评测，**智能体（Agent）** 与**端到端策略（VLA、WAM、RL 等）** 均须遵守以下要求：仅可使用其余 32 项单臂原子任务来训练模型，或积累通用记忆与原子技能；**不得**使用这 10 项组合任务的数据或交互记录训练、微调模型权重，也**不得**针对这 10 项任务单独编写任务说明、提示词、记忆条目、专用技能（task-specific skill）或硬编码流程（模型仅可读取环境公开返回的任务指令与描述，并在评测过程中自行推理和拆解步骤）。

2. **复现步骤与命令。** 参评团队需提供依赖安装步骤、模型服务启动命令和评测命令（含所用套件或布局来源）。

3. **自测结果与核验记录。** 参评团队需保留套件根目录生成的 `summary_table.md`、`summary_table.csv`、各档 `<tier>/summary.json` 与 `completed.json`，以及各实验的 `result.json`、`episode_metrics.json` 和 `review.mp4`、`wrist.mp4` 录像文件供复核（若仅在单个布局上自测，可提供单次实验的结果与录像）。

<a id="submission-process"></a>
## 在网站填写评测申请表

参评团队可在[官方评测申请表](https://ruabench.github.io/eval/)中填写以下信息。

1. 选择模型接入方式，例如模型 API、策略服务或模型权重。
2. 填写团队、机构、模型名称、邮箱、策略类型和机器人本体，并选择首选联系方式。
3. 阅读并确认评测协议后提交申请。RUABench 团队会通过参评团队选择的渠道（如邮箱）联系确认评测所需的接入方式。

<a id="submission-privacy"></a>
## 代码、权重与隐私保护

代码和权重是否开源由参评团队决定，申请官方评测无需公开源码或权重。为保证各时间档位评测的可复现性与推理时延测量准确，参评团队需在正式评测时向 RUABench 团队提供可复现的运行代码及必要的模型权重（或在约定范围内提供私有部署环境与模型接口）。

RUABench 团队会严格保护参评团队的隐私，仅在双方约定的权限和评测范围内使用私有材料。公开榜单仅展示正式成绩和双方确认可公开的模型信息；未经参评团队授权，RUABench 团队不会公开或分发任何私有代码、权重或凭证。

参评团队请通过网站表单申请评测，并通过邮箱或与团队约定的渠道提供私有代码、权重和凭证。

---

← 上一篇：[评测协议](evaluation.md) &nbsp;|&nbsp; 下一篇：[仿真任务总览](../simulation/README.md) →
