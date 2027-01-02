# RUABench Documentation

Welcome to the local Markdown documentation for **RUABench**. All guides and all 73 dynamic task specifications are organized in parallel English (`docs/en/`) and Simplified Chinese (`docs/zh/`) trees with identical relative paths, mirrored from the hosted [RUABench Docs](https://ruabench.github.io/docs/) ([中文在线文档](https://ruabench.github.io/docs/zh/)).

- **English Documentation**: [docs/en/README.md](en/README.md)
- **简体中文文档**：[docs/zh/README.md](zh/README.md)

## Directory Structure

```text
docs/
├── README.md                              # This index
├── en/                                    # English documentation (1:1 mirror of zh/)
│   ├── README.md                          # Overview, quick paths, citation, and license
│   ├── usage/
│   │   ├── README.md                      # Usage overview and 3-step workflow
│   │   ├── installation.md                # Install Isaac Sim, C++ extensions, USD assets & reference layouts
│   │   ├── policy-integration.md          # Built-in baselines, custom --spec, embodiment contracts
│   │   ├── interactive-console.md         # Browser-based Skydive simulation console (local & SSH)
│   │   ├── configuration.md               # YAML layering, camera/robot/rendering & complete CLI reference
│   │   ├── evaluation.md                  # 4 timing tiers, metrics, quick check, and full suites
│   │   └── submission.md                  # Leaderboard application, materials, and privacy safeguards
│   ├── simulation/
│   │   ├── README.md                      # 73-task catalog grouped by 5 capabilities
│   │   ├── task-id-map.md                 # Complete 73 Task IDs and names lookup
│   │   ├── embodiments.md                 # 4 embodiments, task splits, and 36 skills
│   │   ├── domain-randomization.md        # Surface textures, distractors, scene backgrounds & 1,095 frozen layouts
│   │   ├── parallel-environments.md       # Single-GPU concurrency and Kit cache prewarming
│   │   └── tasks/                         # Full offline specs for all 73 tasks (0–100 scoring & budgets)
│   │       ├── target-selection.md        # 18 tasks
│   │       ├── precise-execution.md       # 15 tasks
│   │       ├── motion-prediction.md       # 11 tasks
│   │       ├── reactive-control.md        # 21 tasks
│   │       └── long-horizon-planning.md   # 8 tasks
│   ├── troubleshooting/
│   │   ├── README.md                      # Common issues symptom-to-fix index
│   │   ├── installation-issues.md         # Setup, C++ extensions, and asset troubleshooting
│   │   └── evaluation-issues.md           # Policy probes, timing lag, and infra_invalid diagnosis
│   └── community.md                       # WeChat, Discord, QQ, and Feishu channels
└── zh/                                    # Simplified Chinese documentation (identical layout)
```

## Quick Navigation

| Section | English | 简体中文 |
| :--- | :--- | :--- |
| **Home** | [Overview & Quick Paths](en/README.md) | [文档首页与概览](zh/README.md) |
| **Usage** | [Usage](en/usage/README.md) · [Install](en/usage/installation.md) · [Policy](en/usage/policy-integration.md) · [Console (Skydive)](en/usage/interactive-console.md) · [Config & CLI](en/usage/configuration.md) · [Evaluation](en/usage/evaluation.md) · [Submission](en/usage/submission.md) | [概览](zh/usage/README.md) · [安装](zh/usage/installation.md) · [策略接入](zh/usage/policy-integration.md) · [操控台 (Skydive)](zh/usage/interactive-console.md) · [配置与 CLI](zh/usage/configuration.md) · [评测协议](zh/usage/evaluation.md) · [榜单提交](zh/usage/submission.md) |
| **Simulation** | [Task Catalog](en/simulation/README.md) · [Task IDs](en/simulation/task-id-map.md) · [Embodiments](en/simulation/embodiments.md) · [Domain Rand](en/simulation/domain-randomization.md) · [Parallel Envs](en/simulation/parallel-environments.md) | [任务目录](zh/simulation/README.md) · [任务 ID 对照](zh/simulation/task-id-map.md) · [本体与划分](zh/simulation/embodiments.md) · [域随机化](zh/simulation/domain-randomization.md) · [并行环境](zh/simulation/parallel-environments.md) |
| **73 Task Specs** | [Target Selection](en/simulation/tasks/target-selection.md) · [Precise Execution](en/simulation/tasks/precise-execution.md) · [Motion Prediction](en/simulation/tasks/motion-prediction.md) · [Reactive Control](en/simulation/tasks/reactive-control.md) · [Long-Horizon](en/simulation/tasks/long-horizon-planning.md) | [目标选择](zh/simulation/tasks/target-selection.md) · [精确执行](zh/simulation/tasks/precise-execution.md) · [运动预测](zh/simulation/tasks/motion-prediction.md) · [反应控制](zh/simulation/tasks/reactive-control.md) · [长程规划](zh/simulation/tasks/long-horizon-planning.md) |
| **Troubleshooting** | [Common Issues](en/troubleshooting/README.md) · [Install Issues](en/troubleshooting/installation-issues.md) · [Eval Issues](en/troubleshooting/evaluation-issues.md) | [常见问题](zh/troubleshooting/README.md) · [安装问题](zh/troubleshooting/installation-issues.md) · [评测问题](zh/troubleshooting/evaluation-issues.md) |
| **Community** | [Community Channels](en/community.md) | [社区交流](zh/community.md) |
