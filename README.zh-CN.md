<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/readme_assets/logo-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="docs/readme_assets/logo-light.svg">
  <img alt="RUABench" src="docs/readme_assets/logo-light.svg" width="440">
</picture>

<p>
  <a href="https://arxiv.org/abs/2612.25287"><img src="https://img.shields.io/badge/%E8%AE%BA%E6%96%87-2612.25287-b31b1b?style=flat-square&logo=arxiv&logoColor=white" alt="arXiv 论文"></a>
  <a href="https://ruabench.github.io/"><img src="https://img.shields.io/badge/%E5%AE%98%E7%BD%91-RUABench-991b1b?style=flat-square&logo=googlechrome&logoColor=white" alt="官网"></a>
  <a href="https://ruabench.github.io/leaderboard/"><img src="https://img.shields.io/badge/Leaderboard-%E5%AE%9E%E6%97%B6%E6%A6%9C%E5%8D%95-b91c1c?style=flat-square&logo=data%3Aimage%2Fsvg%2Bxml%3Bbase64%2CPHN2ZyB4bWxucz0iaHR0cDovL3d3dy53My5vcmcvMjAwMC9zdmciIHZpZXdCb3g9IjAgMCAyNCAyNCIgZmlsbD0ibm9uZSIgc3Ryb2tlPSIjZmZmZmZmIiBzdHJva2Utd2lkdGg9IjIiIHN0cm9rZS1saW5lY2FwPSJyb3VuZCIgc3Ryb2tlLWxpbmVqb2luPSJyb3VuZCI%2BPHBhdGggZD0iTTIgMTN2LTNoNS41bDEuMi0yLjJoMi4ybDEuMiAyLjIgOS40IDNaIi8%2BPGNpcmNsZSBjeD0iNiIgY3k9IjE2LjUiIHI9IjIuNiIvPjxjaXJjbGUgY3g9IjE3LjUiIGN5PSIxNi41IiByPSIyLjYiLz48cGF0aCBkPSJNMiA2aDRNNCA2djQiLz48L3N2Zz4%3D" alt="实时榜单"></a>
  <a href="https://huggingface.co/datasets/RLinf/RUABench/tree/main/asset"><img src="https://img.shields.io/badge/%E5%9C%BA%E6%99%AF%E8%B5%84%E4%BA%A7-HuggingFace-d97706?style=flat-square&logo=huggingface&logoColor=white" alt="HuggingFace 资产"></a>
  <a href="https://ruabench.github.io/docs/"><img src="https://img.shields.io/badge/Docs-English-334155?style=flat-square&logo=readthedocs&logoColor=white" alt="英文文档"></a><br>
  <a href="https://ruabench.github.io/docs/zh/"><img src="https://img.shields.io/badge/%E6%96%87%E6%A1%A3-%E4%B8%AD%E6%96%87%E6%96%87%E6%A1%A3-475569?style=flat-square&logo=readthedocs&logoColor=white" alt="中文文档"></a>
  <a href="https://ruabench.github.io/docs/zh/community.html"><img src="https://img.shields.io/badge/%E5%BE%AE%E4%BF%A1%E4%BA%A4%E6%B5%81%E7%BE%A4-%E5%8A%A0%E5%85%A5%E7%A4%BE%E5%8C%BA-07c160?style=flat-square&logo=wechat&logoColor=white" alt="微信交流群"></a>
  <a href="https://ruabench.github.io/docs/zh/community.html"><img src="https://img.shields.io/badge/Discord-%E5%8A%A0%E5%85%A5%E7%A4%BE%E5%8C%BA-5865F2?style=flat-square&logo=discord&logoColor=white" alt="Discord 社区"></a>
</p>

<p>
  <a href="README.md"><img src="https://img.shields.io/badge/lang-English-334155?style=flat-square" alt="English"></a>
  <a href="README.zh-CN.md"><img src="https://img.shields.io/badge/%E8%AF%AD%E8%A8%80-%E7%AE%80%E4%BD%93%E4%B8%AD%E6%96%87-991b1b?style=flat-square" alt="简体中文"></a>
</p>

<h1>
  <sub>RUABench：面向机器人智能体（Robot-Use Agents）的<br>实时动态操作评测基准</sub>
</h1>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/readme_assets/tagline-zh-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="docs/readme_assets/tagline-zh-light.svg">
  <img alt="世界不会停下来等你思考。" src="docs/readme_assets/tagline-zh-light.svg" width="480">
</picture>

</div>

机器人智能体已经能规划复杂的操作任务，但在不断变化的物理世界里，想得太慢就会错过出手的时机。为了系统衡量这一实时能力鸿沟，我们推出动态操作评测基准 **RUABench**，覆盖家居、仓储物流与实验室三大场景、**73 项动态任务配置**、**4 类机器人本体**与 **5 维操作能力**。通过 **Offline**、**Online-Slow（1/8×）**、**Online-Medium（1/4×）** 与 **Online-Real-Time（1×）** 四档时序模式，RUABench 检验推理延迟对闭环操作成败的真实影响。

<p align="center">
  <a href="https://ruabench.github.io/film/">
    <img src="https://ruabench.github.io/film/cover.jpg" width="100%" alt="观看 3 分钟 RUABench 官方宣传视频">
  </a>
</p>

## 🔥 最新动态

<!-- NEWS:START（由 docs/render_news.py 自动生成：修改脚本中的 NEWS_ITEMS 后运行 `python docs/render_news.py`，即可同步重新生成中英文明/暗两套 SVG 并更新两份 README） -->
<div align="center">
  <a href="scripts/skydive/README.zh-CN.md">
    <picture>
      <source media="(prefers-color-scheme: dark)" srcset="docs/readme_assets/news/zh_cua_console_dark.svg">
      <source media="(prefers-color-scheme: light)" srcset="docs/readme_assets/news/zh_cua_console_light.svg">
      <img src="docs/readme_assets/news/zh_cua_console_light.svg" width="100%" alt="[2026/12] 提供面向 Skydive 等计算机使用智能体（CUA）的交互式仿真操控台。">
    </picture>
  </a><br>
  <a href="https://arxiv.org/abs/2612.25287">
    <picture>
      <source media="(prefers-color-scheme: dark)" srcset="docs/readme_assets/news/zh_1_dark.svg">
      <source media="(prefers-color-scheme: light)" srcset="docs/readme_assets/news/zh_1_light.svg">
      <img src="docs/readme_assets/news/zh_1_light.svg" width="100%" alt="[2026/12] 正式发布 RUABench 论文（arXiv:2612.25287）。">
    </picture>
  </a><br>
  <a href="https://ruabench.github.io/leaderboard/">
    <picture>
      <source media="(prefers-color-scheme: dark)" srcset="docs/readme_assets/news/zh_2_dark.svg">
      <source media="(prefers-color-scheme: light)" srcset="docs/readme_assets/news/zh_2_light.svg">
      <img src="docs/readme_assets/news/zh_2_light.svg" width="100%" alt="[2026/12] 开源 RUABench 评测代码库，并同步上线交互式实时榜单。">
    </picture>
  </a><br>
  <a href="https://huggingface.co/datasets/RLinf/RUABench/tree/main/asset">
    <picture>
      <source media="(prefers-color-scheme: dark)" srcset="docs/readme_assets/news/zh_3_dark.svg">
      <source media="(prefers-color-scheme: light)" srcset="docs/readme_assets/news/zh_3_light.svg">
      <img src="docs/readme_assets/news/zh_3_light.svg" width="100%" alt="[2026/12] 在 HuggingFace（RLinf/RUABench）开源全部 73 项动态任务场景资产。">
    </picture>
  </a>
</div>
<!-- NEWS:END -->

## ⏱️ 为什么必须做“实时”评测？

> **世界不停转，慢了就是错了。**

<div align="center">
  <img src="docs/readme_assets/why_latency.gif" width="80%" alt="时延演示：白框定格的是智能体发起推理时看到的画面，框外传送带已在真实世界中继续前进">
</div>

<br>

物理环境永远不会在模型思考时按下暂停键。但传统基准要么在推理期间冻结物理仿真、彻底抹去延迟代价，要么仅在动作返回后回放预设或实测延迟，使机器人无法在运动中途观测变化或及时撤回。以 *Pick Parcel*（`pick_parcel_single`）为例，传送带以 2.2 cm/s 持续前进：单次 2 秒的推理调用期间，包裹在 **Online-Real-Time（1×）** 中会移动 **4.4 cm**，在 **Online-Medium（1/4×）** 中移动 **1.1 cm**，而在 **Offline** 模式下纹丝不动。RUABench 让物理仿真与墙钟推理同步推进，使 **“何时出手”** 与 **“做什么决策”** 同样决定成败，由三类连续动态机制驱动：

- **物体运动（Object Motion）**：传送带、旋转转盘、滚动小球与漂移目标持续移动，必须在滑出可达范围前完成拦截。
- **过程演进（Process Evolution）**：连续的物理、化学与热力学过程，包括带混匀滞后的滴定、酸洗除锈、蒸馏、蔓延漏水与冷柜升温。
- **目标更新（Goal Updates）**：工单要求、目标包裹与任务规格在执行中途通过场景内显示屏动态变化。

## ✨ 核心亮点

<div align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/readme_assets/overview_fig1-dark.png">
    <source media="(prefers-color-scheme: light)" srcset="docs/readme_assets/overview_fig1-light.png">
    <img src="docs/readme_assets/overview_fig1-light.png" width="100%" alt="RUABench 全景总览：场景、能力、实时评测、时序模式、榜单、本体与开源组件">
  </picture>
</div>

<p align="center">
  <a href="https://ruabench.github.io/media/C-TR-01/md.mp4?v=096249"><img src="docs/readme_assets/showcase/hero_zh_1.gif" width="24.2%" alt="单臂夹爪：传送带包裹分拣"></a>
  <a href="https://ruabench.github.io/media/hand/CUP-SEARCH-01/md.mp4?v=096434"><img src="docs/readme_assets/showcase/hero_zh_2.gif" width="24.2%" alt="单臂灵巧手：旋转转盘揭杯找球"></a>
  <a href="https://ruabench.github.io/media/bi/B-COFFEE-01/md.mp4?v=096455"><img src="docs/readme_assets/showcase/hero_zh_3.gif" width="24.2%" alt="双臂夹爪：双臂手冲咖啡"></a>
  <a href="https://ruabench.github.io/media/bi-hand/DX-TEA-01/md.mp4?v=096561"><img src="docs/readme_assets/showcase/hero_zh_4.gif" width="24.2%" alt="双臂灵巧手：固定壶盖均匀分茶"></a>
</p>

<p align="center"><em>点击上方任意动图查看高清视频，或前往 <a href="https://ruabench.github.io/#videos"><b>RUABench 官网浏览全部 73 组任务视频 ↗</b></a></em></p>

- **动态任务（Dynamic Tasks）**：73 项由连续物体运动、过程演进与中途目标更新驱动的实时操作配置，在固定任务动力学下通过四档递进时序模式全面评测。
- **实时仿真底座（Real-Time Infra）**：基于 NVIDIA Isaac Sim 与 Isaac Lab 构建，具备逐帧时钟滞后与画面帧龄校验、单卡多环境并发、0–100 分段确定性评分，以及面向智能体与端到端策略的统一非阻塞接口。
- **多本体覆盖（Multi-Embodiment）**：覆盖家居、仓储物流与实验室三大场景，横跨单臂夹爪、双臂夹爪、单臂灵巧手与双臂灵巧手四类本体与 1,095 组固定测试布局。

## 🏆 实时榜单

**五灯熄灭，发车！欢迎来到 RUABench 赛道！** 在 **[RUABench 实时交互式榜单 ↗](https://ruabench.github.io/leaderboard/)** 上，每个模型都身披专属 F1 涂装，在四档时序模式与五类本体分组中同场竞技。将时钟从 Offline 一路拉到 Real-Time，见证 **RUA** 智能体、**VLA/WAM** 策略与 **CUA** 基线在成功率与分段得分上的杆位易主，点击计时塔上的任意赛车即可进入其 **Team Garage** 查看详情：

- **Offline（分步离线）**：推理期间暂停仿真，仅在动作执行或显式等待时推进物理时间，作为无延迟参考基线。
- **Online-Slow（1/8×）**：仿真以 1/8 真实速度持续推进（8 秒墙钟对应 1 秒仿真），保留较宽思考余量，同时惩罚长时间停顿。
- **Online-Medium（1/4×）**：仿真以 1/4 真实速度推进（4 秒墙钟对应 1 秒仿真），收窄操作窗口，暴露多轮延迟导致的漏抓与过冲。
- **Online-Real-Time（1×）**：仿真与墙钟严格同步，推理消耗的每一秒都会直接扣减剩余的物理操作窗口。

<div align="center">
  <img src="docs/readme_assets/clocks.gif" width="100%" alt="四档时序模式动态演示：Offline (PAUSED)、Online-Slow (1/8x)、Online-Medium (1/4x) 与 Online-Real-Time (1x)">
</div>

## 💡 核心发现

- **时序衰减（Temporal Degradation）**：从 Offline 切换到 Online-Real-Time 后，六款基线智能体得分骤降 **56.3%–72.9%**（**GPT-6.3 Astra** 跌幅达 **81.5%**），所有智能体成功率均跌破 **3%**，实时响应速度压倒离线能力导致榜首易主。
- **范式互补（Paradigm Complementarity）**：零样本智能体可泛化至全部四类本体及未见过的组合任务，但在 1× 实时节奏下显著衰减；而 **π₀.₅**、**GR00T N1.7** 等顶尖端到端策略在演示覆盖范围内保持流畅的实时闭环控制。
- **能力短板（Capability Gaps）**：各智能体在不同能力维度上表现分化，标准推理强度下的智能体即便在 Offline 模式下也未能完成任何长程任务，说明仅靠降低延迟无法替代跨阶段状态追踪与错误恢复。
- **推理深度（Reasoning Effort）**：将 **GPT-6.2 Astra** 的推理强度从 `low` 提升至 `xhigh`，离线得分增加 **+15.37** 分，但在 Online-Real-Time 中仅增加 **+0.34** 分，深度思考在紧迫时限下失去优势。
- **同步瓶颈（Synchronous Bottlenecks）**：回合制智能体将 **53.5%–87.1%** 的在线墙钟时间耗在模型推理上，且高达 **74.7%** 的工具调用用于重复的 3D 与状态查询，亟需异步执行与结构化等待机制。

## 📦 安装与快速上手

> 请按[榜单提交](https://ruabench.github.io/docs/zh/submission.html)清单准备自测结果和复现步骤，然后[申请官方评测](https://ruabench.github.io/eval/)。

**1. 克隆仓库并安装仿真运行时：**

```bash
git clone https://github.com/RLinf/RUABench.git && cd RUABench

# 在 .venv-isaac 中安装 Python 3.11、Isaac Sim 5.1.0、Isaac Lab v2.3.2 与 RUABench
bash scripts/install.sh isaac

source .venv-isaac/bin/activate
```

**2. 从 [Hugging Face](https://huggingface.co/datasets/RLinf/RUABench/tree/main/asset) 下载 USD 场景资产：**

```bash
bash scripts/download_assets.sh --dir ./assets
# 如复用已有资产，请将 RUABENCH_USD_ASSETS 设为包含 ASSET_VERSION.json 的目录。
```

**3. 校验环境并运行 5 步冒烟测试：**

```bash
# 列出全部 65 项任务（共 73 项评测配置，无需 GPU）
python -m ruabench list

# 校验 pick_parcel_single 的配置合并 —— 单臂夹爪传送带包裹入篮任务
python -m ruabench run --task pick_parcel_single --check-config

# 无需加载资产或启动 Isaac Sim，直接预览完整评测命令
python -m ruabench eval vla pi05 --task pick_parcel_single --scene warehouse --seed 42 \
  --mode offline --output runs/pick-parcel-offline --dry-run

# 在 pick_parcel_single 上运行 5 步无界面 GPU 冒烟测试
python -m ruabench run --task pick_parcel_single --steps 5 --output runs/ruabench_smoke
```

- **下载** — 两个脚本均支持 `--use-mirror`。若镜像返回 HTTP 429，稍后去掉该选项并对同一资产目录重试。
- **可选环境** — `bash scripts/install.sh gr00t` 可单独安装夹爪 GR00T 服务环境。规划器和智能体安装见[安装与下载](https://ruabench.github.io/docs/zh/installation.html)，本地套件评测见[模型评测](https://ruabench.github.io/docs/zh/evaluation-protocol.html#leaderboard-evaluate-a-pinned-suite)。

### 测试已发布的 VLA 或 WAM

单次推理无需 Isaac Sim。新开终端，[安装启动器和所选模型环境](https://github.com/RLinf/RUABench-Policy#run-a-released-policy)，在 **RUABench-Policy** 根目录执行下例。可将参数换成表中的任一组[官方权重](https://huggingface.co/datasets/RLinf/RUABench/tree/main/ckpt)。

```bash
python -m infra.replay panda_gripper/pi05
```

| 本体 | π0.5 · VLA | GR00T N1.7 · VLA | FastWAM · WAM |
| --- | --- | --- | --- |
| Panda | `panda_gripper/pi05` | `panda_gripper/gr00t` | `panda_gripper/fastwam` |
| 双臂 ARX5 | `dual_arx5_gripper/pi05` | `dual_arx5_gripper/gr00t` | `dual_arx5_gripper/fastwam` |
| FR3 + Wave01 | `fr3_sharpa/pi05` | `fr3_sharpa/gr00t` | — |

## 📚 文档导航

完整的中英文文档既可在线访问 [RUABench 文档站](https://ruabench.github.io/docs/zh/)（[English Docs](https://ruabench.github.io/docs/)），也可直接在仓库内离线阅读 Markdown 文档 [docs/zh/](docs/zh/README.md)（[docs/en/](docs/en/README.md)，总目录见 [docs/README.md](docs/README.md)）。

| 章节 | 说明 |
| :--- | :--- |
| **[使用指南](docs/zh/usage/README.md)**（[网页 ↗](https://ruabench.github.io/docs/zh/usage.html)） | 涵盖 [安装与下载](docs/zh/usage/installation.md)、[策略接入](docs/zh/usage/policy-integration.md)、[仿真操控台](docs/zh/usage/interactive-console.md)、[配置与 CLI](docs/zh/usage/configuration.md) 与 [快速评测](docs/zh/usage/evaluation.md#quick-evaluation)。 |
| **[仿真操控台与 Skydive 评测](scripts/skydive/README.zh-CN.md)**（[文档](docs/zh/usage/interactive-console.md) · [网页 ↗](https://ruabench.github.io/docs/zh/interactive-console.html)） | 通过 SSH 操控机械臂、夹爪和灵巧手，生成实验计划并导出原生评测结果。 |
| **[评测](docs/zh/usage/evaluation.md)**（[网页 ↗](https://ruabench.github.io/docs/zh/evaluation-protocol.html)） | 说明 [评测协议与计时](docs/zh/usage/evaluation.md#evaluation-protocol-match-the-trial-conditions)、[评分指标（SR、Score、AT-Score）](docs/zh/usage/evaluation.md#evaluation-protocol-read-the-scores)、[回合有效性](docs/zh/usage/evaluation.md#evaluation-protocol-interpret-invalid-trials) 与 [榜单提交](docs/zh/usage/submission.md)。 |
| **[仿真任务](docs/zh/simulation/README.md)**（[网页 ↗](https://ruabench.github.io/docs/zh/simulation.html)） | 介绍 [本体与任务划分](docs/zh/simulation/embodiments.md)、[任务 ID 对照](docs/zh/simulation/task-id-map.md)、[域随机化](docs/zh/simulation/domain-randomization.md)、[并行环境](docs/zh/simulation/parallel-environments.md)，以及全部 65 项任务（73 项配置）的完整离线细则。 |
| **[常见问题](docs/zh/troubleshooting/README.md)**（[网页 ↗](https://ruabench.github.io/docs/zh/common-issues.html)） | 排查 [安装问题](docs/zh/troubleshooting/installation-issues.md) 与 [评测问题](docs/zh/troubleshooting/evaluation-issues.md)（含无界面 GPU 渲染与资产加载排错）。 |

## 🤝 参与贡献

欢迎[反馈问题或提出建议](https://github.com/RLinf/RUABench/issues/new/choose)。[贡献指南](CONTRIBUTING.zh-CN.md) 介绍了如何搭建开发环境、验证改动和提交 PR。

## 🏫 合作机构

<div align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/readme_assets/affiliations-dark.png">
    <source media="(prefers-color-scheme: light)" srcset="docs/readme_assets/affiliations-light.png">
    <img src="docs/readme_assets/affiliations-light.png" width="96%" alt="RUABench 合作机构：清华大学、星动纪元、无问芯穹、Sharpa、腾讯 Robotics X、无界智航、中国信通院、北京中关村学院、北京航空航天大学、北京理工大学、新加坡国立大学、南洋理工大学、香港大学、北京大学、上海交通大学、南京大学、哈尔滨工业大学、华中科技大学、中山大学、四川大学、山东大学、北京邮电大学">
  </picture>
</div>

## 🙏 致谢

RUABench 基于 [NVIDIA Isaac Sim](https://developer.nvidia.com/isaac/sim)、[Isaac Lab](https://github.com/isaac-sim/IsaacLab)、[RLinf](https://github.com/RLinf/RLinf)、[RPent](https://github.com/RLinf/RPent)、[cuRobo](https://github.com/NVlabs/curobo) 与 [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie) 构建，并整合了来自 [RoboDojo](https://huggingface.co/datasets/RoboDojo-Benchmark/RoboDojo)、[ArtVIP](https://huggingface.co/datasets/X-Humanoid/ArtVIP)、[LabUtopia](https://github.com/Rui-li023/LabUtopia)、[ChemLab-Assets](https://huggingface.co/datasets/MBZUAI/ChemLab-Assets)、[Objaverse](https://objaverse.allenai.org/)、[YCB](https://www.ycbbenchmarks.com/)、Google Scanned Objects、[Poly Haven](https://polyhaven.com/) 与 [ambientCG](https://ambientcg.com/) 的开源 3D 资产与物理模型。衷心感谢开源机器人与仿真社区的贡献。

## 📝 引用

如果 **RUABench** 对你的研究有帮助，欢迎引用我们的工作：

```bibtex
@article{ruabench2026,
  title   = {RUABench: A Real-Time Dynamic Manipulation Benchmark for Robot-Use Agents},
  author  = {Zhang, Yixian and Wang, Peihong and Liu, Shengbang and Ye, Shengjie and Liu, Xingyu and Zhang, Huanming and Miao, Yuzhuo and Wei, Mingjie and Yu, Le and Ge, Chang and Yu, Haoyang and Zhu, Weiwen and He, Zhiyi and Du, Zhengye and Li, Tianlin and Chen, Yufan and Zhou, Bencheng and Long, Lingkun and Xiao, Yihan and Wang, Tianyi and Zhou, Zhenyuan and Zuo, Maocheng and Zhu, Yutong and Tang, Wenhao and Huang, Xudong and Zeng, Qixin and Zhang, Quanlu and Zhou, Ao and Ye, Yang and Long, Xiaoxiao and Yue, Lijun and Zhang, Weinan and Li, Guanbin and Yue, Yufeng and Yang, Yaodong and Li, Lun and Li, Hongyang and Zhang, Kaifeng and Yang, Jianfei and Shao, Lin and Lin, Liang and Yang, Jianlei and Li, Boxun and Wang, Yu and Ding, Wenbo and Gao, Feng and Yu, Chao},
  journal = {arXiv preprint arXiv:2612.25287},
  year    = {2026},
  url     = {https://ruabench.github.io/}
}
```

## ⚖️ 开源协议

本仓库源代码遵循 [Apache-2.0 开源协议](LICENSE)。第三方 3D 资产、纹理与外部模型保留其原始上游许可与署名条款（涵盖 Apache-2.0、MIT、CC0-1.0、CC BY 4.0，以及部分实验室资产所遵循的 CC BY-NC 4.0 非商业许可），相关许可说明随资产数据集一并发布。

<p align="center">
  <img alt="Python 3.11" src="https://img.shields.io/badge/Python-3.11-475569?style=flat-square&logo=python&logoColor=white&labelColor=64748b" height="22"/>&nbsp;
  <img alt="Isaac Sim 5.1.0" src="https://img.shields.io/badge/Isaac_Sim-5.1.0-475569?style=flat-square&logo=nvidia&logoColor=76B900&labelColor=64748b" height="22"/>&nbsp;
  <img alt="Isaac Lab v2.3.2" src="https://img.shields.io/badge/Isaac_Lab-v2.3.2-475569?style=flat-square&logo=nvidia&logoColor=76B900&labelColor=64748b" height="22"/>&nbsp;
  <img alt="License Apache-2.0" src="https://img.shields.io/badge/License-Apache--2.0-475569?style=flat-square&labelColor=64748b" height="22"/>
</p>
