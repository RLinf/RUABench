> **文档首页** · [在线网页版 ↗](https://ruabench.github.io/docs/zh/index.html) · [English](../en/README.md)

<a id="paper-details"></a>
# RUABench 中文文档

**RUABench** 在 NVIDIA Isaac Sim 和 Isaac Lab 中评测机器人智能体与端到端策略。通过比较不同推理延迟下的任务表现，我们可以看到延迟如何影响机器人在动态环境中的闭环操作。

> **常用入口**：[GitHub 仓库](https://github.com/RLinf/RUABench) · [arXiv 论文（2612.25287）](https://arxiv.org/abs/2612.25287) · [项目官网](https://ruabench.github.io/) · [实时榜单](https://ruabench.github.io/leaderboard/) · [USD 场景资产（Hugging Face）](https://huggingface.co/datasets/RLinf/RUABench/tree/main/asset) · [项目宣传片](https://ruabench.github.io/film/)

## 文档导航

| 板块 | 文档 | 核心内容 |
| :--- | :--- | :--- |
| **使用指南** | [使用概览](usage/README.md) | 从环境搭建到榜单提交的端到端流程 |
| | [安装与下载](usage/installation.md) | 一键安装 Isaac Sim、C++ 加速扩展校验、场景资产与参考布局下载 |
| | [策略接入](usage/policy-integration.md) | 内置基线（`π₀.₅`、`GR00T N1.7`、`FastWAM`、`RPent`）、自定义 `--spec` 适配与本体接口契约 |
| | [仿真操控台](usage/interactive-console.md) | 配置 Linux 仿真机、SSH 远程连接并在浏览器中启动支持 Skydive 的操控台 |
| | [配置与 CLI 参数](usage/configuration.md) | YAML 配置合并优先级、渲染与 GPU 设置，以及完整 CLI 命令与参数表（`list` / `run` / `eval` / `metrics`，含 `eval --suite` 套件评测） |
| | [评测协议与指标](usage/evaluation.md) | 四档时序模式、SR / Task Score / AT-Score 指标定义、单回合快检与完整 Suite 评测 |
| | [榜单提交](usage/submission.md) | 核对提交材料、官方评测申请流程与隐私保护措施 |
| **仿真任务** | [仿真任务总览](simulation/README.md) | 按 5 维能力组织的全部 73 项动态任务目录及完整离线任务细则入口 |
| | [任务 ID 与名称对照](simulation/task-id-map.md) | 73 项任务编号、Task ID 与名称完整速查表 |
| | [本体与任务划分](simulation/embodiments.md) | 4 类机器人平台、原子/组合/跨本体/专属划分与 36 项操作技能 |
| | [域随机化](simulation/domain-randomization.md) | 表面纹理、干扰物与场景背景三类随机化维度及 1,095 组固定测试布局说明 |
| | [并行环境](simulation/parallel-environments.md) | 单卡多环境并发、Kit 缓存预热与推荐并发槽数量 |
| **问题排查** | [常见问题概览](troubleshooting/README.md) | 按现象快速定位安装、资产、策略与在线评测问题 |
| | [安装问题](troubleshooting/installation-issues.md) | C++ 扩展、任务注册、资产权限与无界面启动排错 |
| | [评测问题](troubleshooting/evaluation-issues.md) | 策略探活、首步报错、超时动作与 `infra_invalid` 排查 |
| **社区交流** | [社区频道](community.md) | 微信交流群与 Discord 二维码，以及 QQ、飞书频道 |

<a id="benchmark-overview"></a>
## 基准概览

<a id="benchmark-tasks"></a>
### 任务与本体

- **[动态操作任务](simulation/README.md#task-catalog)**：覆盖家庭、物流和实验室场景，考察目标选择、精确执行、运动预测、反应控制和长程规划。
- <a id="sources-of-time-pressure"></a>**[三类动态机制](https://arxiv.org/html/2612.25287v1#S3.SS2.SSS2)**：决定动作的有效时机。物体运动改变目标位置，过程演化改变物理状态，目标更新则要求机器人及时调整计划。
- **[四种机器人本体](simulation/embodiments.md#platforms)**：将单臂或双臂与夹爪或灵巧手组合（`1G`：42，`1D`：8，`2G`：18，`2D`：5），既能在相同任务上比较不同本体，也能单独考察双臂协作和多指操作。
- **[任务划分](simulation/embodiments.md#task-splits)**：包括原子任务、组合任务、跨本体任务和专属任务。其中，组合任务把训练时未见的任务链留作评测，阶段之间不重置环境，前一步的失误会影响后续操作。

<a id="benchmark-evaluation"></a>
### 评测与结果

- **[策略接入指南](usage/policy-integration.md#policy-integration-choose-an-adapter)**：介绍如何连接视觉语言动作模型（VLA）、世界动作模型（WAM）或 Robot-Use Agents，并说明各类策略如何获取观测和执行动作。
- **[仿真操控台指南](usage/interactive-console.md)**：介绍如何配置仿真机，并在本机或远程浏览器中启动操控台。
- <a id="real-time-evaluation"></a>**[四种时间模式](usage/evaluation.md#evaluation-protocol-match-the-trial-conditions)**：控制模型推理时仿真推进的速度（`Offline`、`Online-Slow 1/8×`、`Online-Medium 1/4×`、`Online-Real-Time 1×`）。离线模式暂停仿真，在线模式分别以 1/8 倍速、1/4 倍速和实时速度运行，便于在相同布局下比较延迟对同一策略的影响。
- **[评分指标](usage/evaluation.md#evaluation-protocol-read-the-scores)** 包括成功率（SR）、任务得分（Task Score）和 AT-Score。SR 表示在时限内完成任务的比例，Task Score 用 0–100 分表示任务进度。在线评测中，最终得分相同时，越早完成阶段目标，AT-Score 越高。
- <a id="benchmark-findings"></a>**[离线与实时评测结果](https://ruabench.github.io/leaderboard/)**：显示推理延迟会改变模型排名。在相同的单臂夹爪任务上，GPT-6.2 Astra 离线平均得分更高，实时运行时则由 `π₀.₅` 领先。

<div align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="../readme_assets/overview_fig1-dark.png">
    <source media="(prefers-color-scheme: light)" srcset="../readme_assets/overview_fig1-light.png">
    <img src="../readme_assets/overview_fig1-light.png" width="100%" alt="RUABench 全景总览：场景、能力、实时评测、时序模式、榜单与本体">
  </picture>
</div>

<a id="release-notes"></a>
## 最新动态

- 上线[仿真操控台](usage/interactive-console.md)，支持 Skydive 通过浏览器控制仿真机器人。
- 开放全部 73 项动态任务配置、完整离线说明与录像（[任务目录](simulation/README.md)），场景资产可直接从 [RLinf/RUABench](https://huggingface.co/datasets/RLinf/RUABench/tree/main/asset) 下载。
- 支持 RPent 智能体及 `π₀.₅`、`GR00T N1.7`、`FastWAM` 等端到端基线（[适配器对照](usage/policy-integration.md#supported-baselines)），[榜单](https://ruabench.github.io/leaderboard/)分别展示离线模式和三种在线速度下的评测结果。
- 已提供 [Isaac Sim / Isaac Lab 一键安装脚本](usage/installation.md#installation-simulator)与 [C++ 加速扩展检查指南](usage/installation.md#installation-native)。

使用反馈请提交至 [GitHub Issues](https://github.com/RLinf/RUABench/issues)，交流群见[社区频道](community.md)。

<a id="cite-ruabench"></a>
## 引用 RUABench

```bibtex
@article{ruabench2026,
  title   = {{RUABench}: A Real-Time Dynamic Manipulation Benchmark for Robot-Use Agents},
  author  = {Zhang, Yixian and Wang, Peihong and Liu, Shengbang and Ye, Shengjie and Liu, Xingyu and Zhang, Huanming and Miao, Yuzhuo and Wei, Mingjie and Yu, Le and Ge, Chang and Yu, Haoyang and Zhu, Weiwen and He, Zhiyi and Du, Zhengye and Li, Tianlin and Chen, Yufan and Zhou, Bencheng and Long, Lingkun and Xiao, Yihan and Wang, Tianyi and Zhou, Zhenyuan and Zuo, Maocheng and Zhu, Yutong and Tang, Wenhao and Huang, Xudong and Zeng, Qixin and Zhang, Quanlu and Zhou, Ao and Ye, Yang and Long, Xiao-Xiao and Yue, Lijun and Zhang, Weinan and Li, Guanbin and Yue, Yufeng and Yang, Yaodong and Li, Lun and Li, Hongyang and Zhang, Kaifeng and Yang, Jianfei and Shao, Lin and Lin, Liang and Yang, Jianlei and Li, Boxun and Wang, Yu and Ding, Wenbo and Gao, Feng and Yu, Chao},
  year    = {2026},
  journal = {arXiv preprint arXiv:2612.25287}
}
```

<a id="acknowledgements"></a>
## 致谢

RUABench 基于 [NVIDIA Isaac Sim](https://developer.nvidia.com/isaac/sim)、[Isaac Lab](https://github.com/isaac-sim/IsaacLab)、[RLinf](https://github.com/RLinf/RLinf)、[RPent](https://github.com/RLinf/RPent)、[cuRobo](https://github.com/NVlabs/curobo) 与 [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie) 构建；场景物体、纹理与物理模型整合自 [RoboDojo](https://huggingface.co/datasets/RoboDojo-Benchmark/RoboDojo)、[ArtVIP](https://huggingface.co/datasets/X-Humanoid/ArtVIP)、[LabUtopia](https://github.com/Rui-li023/LabUtopia)、[ChemLab-Assets](https://huggingface.co/datasets/MBZUAI/ChemLab-Assets)、[Objaverse](https://objaverse.allenai.org/)、[YCB](https://arxiv.org/abs/1502.03143)、Google Scanned Objects、[Poly Haven](https://polyhaven.com/) 与 [ambientCG](https://ambientcg.com/)。

<a id="license"></a>
## 许可协议

[RUABench 仓库](https://github.com/RLinf/RUABench) 源代码遵循 [Apache License 2.0](../../LICENSE)。模型、纹理与场景资产保留各自上游许可条款（MIT、Apache-2.0、CC0、CC BY 4.0 及部分实验室资产的 CC BY-NC 4.0）。
