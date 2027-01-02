> **Docs Home** · [Online Version ↗](https://ruabench.github.io/docs/index.html) · [Chinese](../zh/README.md)

<a id="paper-details"></a>
# RUABench Documentation

**RUABench** evaluates robot-use agents and end-to-end policies in NVIDIA Isaac Sim and Isaac Lab to measure how inference latency affects closed-loop manipulation in continuously evolving environments.

> **Resources**: [GitHub Repository](https://github.com/RLinf/RUABench) · [arXiv Paper (2612.25287)](https://arxiv.org/abs/2612.25287) · [Project Website](https://ruabench.github.io/) · [Live Leaderboard](https://ruabench.github.io/leaderboard/) · [USD Assets (Hugging Face)](https://huggingface.co/datasets/RLinf/RUABench/tree/main/asset) · [Overview Film](https://ruabench.github.io/film/)

## Choose Your Path

| Section | Guide | What You Will Find |
| :--- | :--- | :--- |
| **Usage** | [Usage Overview](usage/README.md) | End-to-end workflow from setup to submission |
| | [Install & Download](usage/installation.md) | One-command Isaac Sim setup, C++ extension checks, USD assets, and reference layout download |
| | [Policy Integration](usage/policy-integration.md) | Built-in baselines (`π₀.₅`, `GR00T N1.7`, `FastWAM`, `RPent`), custom `--spec` adapters, and embodiment contracts |
| | [Simulation Console](usage/interactive-console.md) | Linux host setup, SSH config, and browser console for Skydive (local or remote) |
| | [Configurations & CLI](usage/configuration.md) | YAML layering, runtime/camera settings, and full CLI flag reference (`list`, `run`, `eval`, `metrics`, including `eval --suite`) |
| | [Evaluation Protocol](usage/evaluation.md) | Four timing tiers, SR / Score / AT-Score definitions, single-episode check, and full-suite execution |
| | [RUABench Submission](usage/submission.md) | Submission checklist, official evaluation application steps, and privacy safeguards |
| **Simulation** | [Simulation & Task Catalog](simulation/README.md) | All 73 dynamic task configurations grouped by 5 capabilities with links to complete offline specs |
| | [Task IDs & Names](simulation/task-id-map.md) | Complete 73-row Task ID lookup table |
| | [Embodiments & Splits](simulation/embodiments.md) | 4 robot platforms, atomic/compositional/cross-embodiment splits, and 36 manipulation skills |
| | [Domain Randomization](simulation/domain-randomization.md) | Surface textures, distractors, scene backgrounds, and 1,095 frozen evaluation layouts |
| | [Parallel Environments](simulation/parallel-environments.md) | Single-GPU concurrency, Kit cache prewarming, and recommended environment counts |
| **Troubleshooting** | [Common Issues](troubleshooting/README.md) | Symptom-to-fix index for setup, assets, policies, and online runs |
| | [Installation Issues](troubleshooting/installation-issues.md) | C++ extensions, registry, asset access, and headless startup fixes |
| | [Evaluation Issues](troubleshooting/evaluation-issues.md) | Policy probes, first-step failures, late actions, and `infra_invalid` diagnosis |
| **Community** | [Community Channels](community.md) | WeChat and Discord QR codes, plus QQ and Feishu release channels |

<a id="benchmark-overview"></a>
## Benchmark Overview

<a id="benchmark-tasks"></a>
### Tasks and Robots

- **[Dynamic manipulation tasks](simulation/README.md#task-catalog)** test target selection, precise execution, motion prediction, reactive control, and long-horizon planning in household, logistics, and laboratory settings.
- <a id="sources-of-time-pressure"></a>**[Three sources of dynamics](https://arxiv.org/html/2612.25287v1#S3.SS2.SSS2)** shape when a robot must act. Object Motion changes where targets are, Process Evolution changes their physical state, and Goal Updates force the robot to revise its plan.
- **[Four robot embodiments](simulation/embodiments.md#platforms)** pair one or two arms with grippers or dexterous hands (`1G`: 42, `1D`: 8, `2G`: 18, `2D`: 5). Shared tasks let researchers compare embodiments, while dedicated tasks test bimanual coordination and multi-finger manipulation.
- **[Task splits](simulation/embodiments.md#task-splits)** separate atomic, compositional, cross-embodiment, and dedicated tasks. Held-out compositions chain familiar tasks without resetting the scene, so mistakes carry over to later stages.

<a id="benchmark-evaluation"></a>
### Evaluation and Results

- **[Policy integration](usage/policy-integration.md#policy-integration-choose-an-adapter)** explains how vision-language-action models, world action models, and robot-use agents receive observations and issue actions.
- **[Simulation console](usage/interactive-console.md)** covers host setup, SSH configuration, and launching the console in a browser locally or remotely.
- <a id="real-time-evaluation"></a>**[Four timing modes](usage/evaluation.md#evaluation-protocol-match-the-trial-conditions)** control how fast physics advances during inference (`Offline`, `Online-Slow 1/8×`, `Online-Medium 1/4×`, `Online-Real-Time 1×`). Offline pauses the simulation, while Online runs at 1/8×, 1/4×, or real-time speed, revealing how the same policy handles increasing time pressure on identical layouts.
- **[Scoring metrics](usage/evaluation.md#evaluation-protocol-read-the-scores)** capture deadline success rate (SR), 0–100 milestone progress (Task Score), and how early the robot reaches each milestone (AT-Score). For the same final score, earlier progress earns a higher AT-Score.
- <a id="benchmark-findings"></a>**[Offline and real-time results](https://ruabench.github.io/leaderboard/)** show that rankings can reverse. On the same single-arm gripper tasks, GPT-6.2 Astra scored higher offline, while `π₀.₅` led in real time.

<div align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="../readme_assets/overview_fig1-dark.png">
    <source media="(prefers-color-scheme: light)" srcset="../readme_assets/overview_fig1-light.png">
    <img src="../readme_assets/overview_fig1-light.png" width="100%" alt="RUABench overview showing scenarios, capabilities, real-time evaluation, timing modes, leaderboard, and embodiments.">
  </picture>
</div>

<a id="release-notes"></a>
## What's New

- The new browser-based [simulation console](usage/interactive-console.md) supports Skydive.
- All 73 dynamic task configurations, offline specifications, and rollout recordings are live in the [task catalog](simulation/README.md); USD scene assets are available via [RLinf/RUABench](https://huggingface.co/datasets/RLinf/RUABench/tree/main/asset).
- Includes RPent robot-use agents and `π₀.₅`, `GR00T N1.7`, and `FastWAM` baselines ([supported adapters](usage/policy-integration.md#supported-baselines)) alongside the [four-tier leaderboard](https://ruabench.github.io/leaderboard/).
- One-command [Isaac Sim / Isaac Lab setup](usage/installation.md#installation-simulator) and [C++ extension checks](usage/installation.md#installation-native) are available.

Report issues on [GitHub Issues](https://github.com/RLinf/RUABench/issues) or reach out via the [community page](community.md).

<a id="cite-ruabench"></a>
## Cite RUABench

```bibtex
@article{ruabench2026,
  title   = {{RUABench}: A Real-Time Dynamic Manipulation Benchmark for Robot-Use Agents},
  author  = {Zhang, Yixian and Wang, Peihong and Liu, Shengbang and Ye, Shengjie and Liu, Xingyu and Zhang, Huanming and Miao, Yuzhuo and Wei, Mingjie and Yu, Le and Ge, Chang and Yu, Haoyang and Zhu, Weiwen and He, Zhiyi and Du, Zhengye and Li, Tianlin and Chen, Yufan and Zhou, Bencheng and Long, Lingkun and Xiao, Yihan and Wang, Tianyi and Zhou, Zhenyuan and Zuo, Maocheng and Zhu, Yutong and Tang, Wenhao and Huang, Xudong and Zeng, Qixin and Zhang, Quanlu and Zhou, Ao and Ye, Yang and Long, Xiao-Xiao and Yue, Lijun and Zhang, Weinan and Li, Guanbin and Yue, Yufeng and Yang, Yaodong and Li, Lun and Li, Hongyang and Zhang, Kaifeng and Yang, Jianfei and Shao, Lin and Lin, Liang and Yang, Jianlei and Li, Boxun and Wang, Yu and Ding, Wenbo and Gao, Feng and Yu, Chao},
  year    = {2026},
  journal = {arXiv preprint arXiv:2612.25287}
}
```

<a id="acknowledgements"></a>
## Acknowledgements

RUABench builds on [NVIDIA Isaac Sim](https://developer.nvidia.com/isaac/sim), [Isaac Lab](https://github.com/isaac-sim/IsaacLab), [RLinf](https://github.com/RLinf/RLinf), [RPent](https://github.com/RLinf/RPent), [cuRobo](https://github.com/NVlabs/curobo), and [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie). Scene objects, textures, and physical models come from [RoboDojo](https://huggingface.co/datasets/RoboDojo-Benchmark/RoboDojo), [ArtVIP](https://huggingface.co/datasets/X-Humanoid/ArtVIP), [LabUtopia](https://github.com/Rui-li023/LabUtopia), [ChemLab-Assets](https://huggingface.co/datasets/MBZUAI/ChemLab-Assets), [Objaverse](https://objaverse.allenai.org/), [YCB](https://arxiv.org/abs/1502.03143), Google Scanned Objects, [Poly Haven](https://polyhaven.com/), and [ambientCG](https://ambientcg.com/).

<a id="license"></a>
## License

The [RUABench repository](https://github.com/RLinf/RUABench) releases its code under the [Apache License 2.0](../../LICENSE). Models, textures, and scene assets retain their upstream terms (MIT, Apache-2.0, CC0, CC BY 4.0, and CC BY-NC 4.0 for selected laboratory assets).
