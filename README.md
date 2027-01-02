<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/readme_assets/logo-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="docs/readme_assets/logo-light.svg">
  <img alt="RUABench" src="docs/readme_assets/logo-light.svg" width="440">
</picture>

<p>
  <a href="https://arxiv.org/abs/2612.25287"><img src="https://img.shields.io/badge/Paper-2612.25287-b31b1b?style=flat-square&logo=arxiv&logoColor=white" alt="arXiv Paper"></a>
  <a href="https://ruabench.github.io/"><img src="https://img.shields.io/badge/Website-RUABench-991b1b?style=flat-square&logo=googlechrome&logoColor=white" alt="Website"></a>
  <a href="https://ruabench.github.io/leaderboard/"><img src="https://img.shields.io/badge/Leaderboard-Live-b91c1c?style=flat-square&logo=data%3Aimage%2Fsvg%2Bxml%3Bbase64%2CPHN2ZyB4bWxucz0iaHR0cDovL3d3dy53My5vcmcvMjAwMC9zdmciIHZpZXdCb3g9IjAgMCAyNCAyNCIgZmlsbD0ibm9uZSIgc3Ryb2tlPSIjZmZmZmZmIiBzdHJva2Utd2lkdGg9IjIiIHN0cm9rZS1saW5lY2FwPSJyb3VuZCIgc3Ryb2tlLWxpbmVqb2luPSJyb3VuZCI%2BPHBhdGggZD0iTTIgMTN2LTNoNS41bDEuMi0yLjJoMi4ybDEuMiAyLjIgOS40IDNaIi8%2BPGNpcmNsZSBjeD0iNiIgY3k9IjE2LjUiIHI9IjIuNiIvPjxjaXJjbGUgY3g9IjE3LjUiIGN5PSIxNi41IiByPSIyLjYiLz48cGF0aCBkPSJNMiA2aDRNNCA2djQiLz48L3N2Zz4%3D" alt="Leaderboard"></a>
  <a href="https://huggingface.co/datasets/RLinf/RUABench/tree/main/asset"><img src="https://img.shields.io/badge/Assets-HuggingFace-d97706?style=flat-square&logo=huggingface&logoColor=white" alt="HuggingFace Assets"></a>
  <a href="https://ruabench.github.io/docs/"><img src="https://img.shields.io/badge/Docs-English-334155?style=flat-square&logo=readthedocs&logoColor=white" alt="English Documentation"></a><br>
  <a href="https://ruabench.github.io/docs/zh/"><img src="https://img.shields.io/badge/Docs-%E4%B8%AD%E6%96%87%E6%96%87%E6%A1%A3-475569?style=flat-square&logo=readthedocs&logoColor=white" alt="Chinese Documentation"></a>
  <a href="https://ruabench.github.io/docs/community.html"><img src="https://img.shields.io/badge/WeChat-Join-07c160?style=flat-square&logo=wechat&logoColor=white" alt="WeChat Community"></a>
  <a href="https://ruabench.github.io/docs/community.html"><img src="https://img.shields.io/badge/Discord-Join-5865F2?style=flat-square&logo=discord&logoColor=white" alt="Discord Community"></a>
</p>

<p>
  <a href="README.md"><img src="https://img.shields.io/badge/lang-English-1e293b?style=flat-square" alt="English"></a>
  <a href="README.zh-CN.md"><img src="https://img.shields.io/badge/%E8%AF%AD%E8%A8%80-%E7%AE%80%E4%BD%93%E4%B8%AD%E6%96%87-991b1b?style=flat-square" alt="Simplified Chinese"></a>
</p>

<h1>
  <sub>RUABench: A Real-Time Dynamic Manipulation<br>Benchmark for Robot-Use Agents</sub>
</h1>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/readme_assets/tagline-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="docs/readme_assets/tagline-light.svg">
  <img alt="The world doesn't wait." src="docs/readme_assets/tagline-light.svg" width="460">
</picture>

</div>

Robot-use agents can plan complex manipulation tasks, but in a live physical world, thinking too slowly means missing the moment to act. To measure this real-time gap, we introduce **RUABench**, a dynamic manipulation benchmark covering **73 task configurations** across household, logistics, and laboratory scenarios, **4 robot embodiments**, and **5 manipulation capabilities**. Across **Offline**, **Online-Slow (1/8×)**, **Online-Medium (1/4×)**, and **Online-Real-Time (1×)** modes, RUABench tests how inference latency shapes closed-loop manipulation performance.

<p align="center">
  <a href="https://ruabench.github.io/film/">
    <img src="https://ruabench.github.io/film/cover.jpg" width="100%" alt="Watch the 3-Minute RUABench Overview Film">
  </a>
</p>

## 🔥 What's NEW!

- **December 28, 2026** — Released the [interactive simulation console](scripts/skydive/README.md) for CUA models such as Skydive.
- **December 19, 2026** — Open-sourced the evaluation code and launched the [leaderboard](https://ruabench.github.io/leaderboard/).
- **December 17, 2026** — Released all 73 task scene assets on [HuggingFace](https://huggingface.co/datasets/RLinf/RUABench/tree/main/asset).
- **December 15, 2026** — Released the [RUABench paper](https://arxiv.org/abs/2612.25287) on arXiv.

## ⏱️ Why Real-Time?

> **In a moving world, late is the same as wrong.**

<div align="center">
  <img src="docs/readme_assets/why_latency.gif" width="80%" alt="Latency Demo: Framed memory snapshot of what the agent saw versus the live conveyor world">
</div>

<br>

Physical environments never pause while a model deliberates. Yet conventional benchmarks either freeze physics during inference, removing latency altogether, or replay preset or measured delays only after an action returns, preventing mid-motion observation and cancellation. In *Pick Parcel* (`pick_parcel_single`), for example, the conveyor moves at 2.2 cm/s: during a single 2-second inference call, the parcel travels **4.4 cm** in **Online-Real-Time (1×)** and **1.1 cm** in **Online-Medium (1/4×)**, whereas it stays frozen in **Offline**. RUABench advances physics continuously alongside wall-clock inference so **when** a system acts matters as much as **what** it decides, driven by three continuous temporal dynamics:

- **Object Motion**: moving conveyors, rotating turntables, rolling balls, and drifting targets that must be intercepted before leaving reach.
- **Process Evolution**: continuous physical, chemical, and thermal processes, including titration with mixing lag, acid rust removal, distillation, spreading leaks, and warming cold storage.
- **Goal Updates**: work orders, target parcels, and task specifications that change mid-episode via in-scene displays while the robot is already executing.

## ✨ Highlights

<div align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/readme_assets/overview_fig1-dark.png">
    <source media="(prefers-color-scheme: light)" srcset="docs/readme_assets/overview_fig1-light.png">
    <img src="docs/readme_assets/overview_fig1-light.png" width="100%" alt="Overview of RUABench: Scenarios, Capabilities, Real-Time Evaluation, Timing Modes, Leaderboard, Embodiments, and Open Source">
  </picture>
</div>

<p align="center">
  <a href="https://ruabench.github.io/media/C-TR-01/md.mp4?v=096249"><img src="docs/readme_assets/showcase/hero_en_1.gif" width="24.2%" alt="Single-Arm Gripper: Conveyor Parcel Inspection"></a>
  <a href="https://ruabench.github.io/media/hand/CUP-SEARCH-01/md.mp4?v=096434"><img src="docs/readme_assets/showcase/hero_en_2.gif" width="24.2%" alt="Single-Arm Dexterous Hand: Turntable Cup Search"></a>
  <a href="https://ruabench.github.io/media/bi/B-COFFEE-01/md.mp4?v=096455"><img src="docs/readme_assets/showcase/hero_en_3.gif" width="24.2%" alt="Dual-Arm Gripper: Pour-Over Coffee Service"></a>
  <a href="https://ruabench.github.io/media/bi-hand/DX-TEA-01/md.mp4?v=096561"><img src="docs/readme_assets/showcase/hero_en_4.gif" width="24.2%" alt="Dual-Arm Dexterous Hands: Lid-Secured Tea Pouring"></a>
</p>

<p align="center"><em>Click any rollout for HD video, or <a href="https://ruabench.github.io/#videos"><b>explore all 73 rollouts on the RUABench Website ↗</b></a></em></p>

- **Dynamic Tasks**: 73 real-time manipulation configurations driven by continuous object motion, process evolution, and mid-episode goal updates, evaluated across four progressive timing modes with fixed task dynamics.
- **Real-Time Infra**: Built on NVIDIA Isaac Sim and Isaac Lab with step-level clock-lag and frame-age verification, single-GPU concurrency, deterministic 0–100 milestone scoring, and a unified non-blocking interface for both agents and end-to-end policies.
- **Multi-Embodiment**: Household, logistics, and laboratory environments covering single-arm grippers, dual-arm grippers, single-arm dexterous hands, and dual-arm dexterous hands across 1,095 frozen layouts.

## 🏆 Leaderboard

**Lights out and away we go — welcome to the RUABench circuit!** On the **[RUABench Live Leaderboard ↗](https://ruabench.github.io/leaderboard/)**, every model hits the track in its own Formula 1 livery across four timing modes and five embodiment splits. Crank up the clock from Offline to Real-Time to watch pole position change hands as **RUA** agents, **VLA/WAM** policies, and **CUA** baselines battle on Success Rate and Subtask Score, or click any car on the timing tower to drop by its **Team Garage**:

- **Offline (Step-Based)**: Physics pauses during inference and advances only during action execution or explicit waiting, serving as a latency-free baseline.
- **Online-Slow (1/8×)**: Physics advances continuously at 1/8× real time (8 s wall-clock per simulated second), offering wide deliberation slack while penalizing long stalls.
- **Online-Medium (1/4×)**: Physics advances at 1/4× real time (4 s wall-clock per simulated second), tightening action windows so multi-turn delays cause missed grasps and overshoots.
- **Online-Real-Time (1×)**: Physics runs in lockstep with wall-clock time; every second spent reasoning directly consumes the remaining physical action window.

<div align="center">
  <img src="docs/readme_assets/clocks.gif" width="100%" alt="Four Timing Modes: Offline (Paused), Online-Slow (1/8x), Online-Medium (1/4x), and Online-Real-Time (1x)">
</div>

## 💡 Key Takeaways

- **Temporal Degradation**: Moving from Offline to Online-Real-Time cuts agent scores by **56.3%–72.9%** across six baseline agents and **81.5%** for **GPT-6.3 Astra**, leaves every agent below **3%** success, and flips top rankings as responsiveness outweighs offline strength.
- **Paradigm Complementarity**: Zero-shot agents generalize across all four embodiments and held-out compositional tasks but degrade at 1× pacing, whereas top end-to-end policies such as **π₀.₅** and **GR00T N1.7** sustain responsive real-time control within demonstration coverage.
- **Capability Gaps**: Agents specialize selectively across capabilities, and zero long-horizon completions across standard-effort agents even Offline show that lower latency alone cannot replace cross-stage state tracking and recovery.
- **Reasoning Effort**: Scaling **GPT-6.2 Astra** from `low` to `xhigh` reasoning adds **+15.37** points Offline but only **+0.34** in Online-Real-Time, showing that deeper deliberation loses its edge under tight deadlines.
- **Synchronous Bottlenecks**: Turn-based agents spend **53.5%–87.1%** of online wall-clock time inferring and up to **74.7%** of tool calls on repetitive 3D and state queries, motivating asynchronous execution and structured waiting.

## 📦 Installation & Quick Start

> Follow the [submission checklist](https://ruabench.github.io/docs/submission.html) to prepare your local results and reproduction steps before you [apply for official evaluation](https://ruabench.github.io/eval/).

**1. Clone the repository and install the benchmark runtime:**

```bash
git clone https://github.com/RLinf/RUABench.git && cd RUABench

# Install Python 3.11, Isaac Sim 5.1.0, Isaac Lab v2.3.2, and RUABench into .venv-isaac
bash scripts/install.sh isaac

source .venv-isaac/bin/activate
```

**2. Download USD scene assets from [Hugging Face](https://huggingface.co/datasets/RLinf/RUABench/tree/main/asset):**

```bash
bash scripts/download_assets.sh --dir ./assets
# If reusing existing assets, set RUABENCH_USD_ASSETS to the directory containing ASSET_VERSION.json.
```

**3. Verify the installation and run a 5-step smoke test:**

```bash
# List all 65 registered tasks across 73 configs (zero GPU)
python -m ruabench list

# Check YAML config on pick_parcel_single — single-arm conveyor parcel picking task
python -m ruabench run --task pick_parcel_single --check-config

# Preview the resolved evaluation command without loading assets or starting Isaac Sim
python -m ruabench eval vla pi05 --task pick_parcel_single --scene warehouse --seed 42 \
  --mode offline --output runs/pick-parcel-offline --dry-run

# Run a 5-step headless GPU smoke test on pick_parcel_single
python -m ruabench run --task pick_parcel_single --steps 5 --output runs/ruabench_smoke
```

- **Downloads** — Both scripts accept `--use-mirror`. If a mirror returns HTTP 429, wait and retry the same asset directory without the flag.
- **Optional environments** — `bash scripts/install.sh gr00t` installs a standalone gripper server environment. See [Install & Download](https://ruabench.github.io/docs/installation.html) for planner and agent setup, and [Evaluation](https://ruabench.github.io/docs/evaluation-protocol.html#leaderboard-evaluate-a-pinned-suite) for local suites.

### Test a released VLA or WAM

For inference without Isaac Sim, open a separate terminal and [install the launcher and one model](https://github.com/RLinf/RUABench-Policy#run-a-released-policy). From the **RUABench-Policy** root, run the example or substitute any [released checkpoint](https://huggingface.co/datasets/RLinf/RUABench/tree/main/ckpt) from the table.

```bash
python -m infra.replay panda_gripper/pi05
```

| Robot | π0.5 · VLA | GR00T N1.7 · VLA | FastWAM · WAM |
| --- | --- | --- | --- |
| Panda | `panda_gripper/pi05` | `panda_gripper/gr00t` | `panda_gripper/fastwam` |
| Dual ARX5 | `dual_arx5_gripper/pi05` | `dual_arx5_gripper/gr00t` | `dual_arx5_gripper/fastwam` |
| FR3 + Wave01 | `fr3_sharpa/pi05` | `fr3_sharpa/gr00t` | — |

## 📚 Documentation

Full bilingual documentation is available online at [RUABench Docs](https://ruabench.github.io/docs/) ([Chinese Docs](https://ruabench.github.io/docs/zh/)) and locally in Markdown under [docs/en/](docs/en/README.md) ([docs/zh/](docs/zh/README.md), index in [docs/README.md](docs/README.md)).

| Section | Description |
| :--- | :--- |
| **[Usage](docs/en/usage/README.md)** ([Web ↗](https://ruabench.github.io/docs/usage.html)) | Covers [Install & Download](docs/en/usage/installation.md), [Policy Integration](docs/en/usage/policy-integration.md), [Simulation Console](docs/en/usage/interactive-console.md), [Configurations & CLI](docs/en/usage/configuration.md), and [Quick Evaluation](docs/en/usage/evaluation.md#quick-evaluation). |
| **[Interactive console and Skydive evaluation](scripts/skydive/README.md)** ([Docs](docs/en/usage/interactive-console.md) · [Web ↗](https://ruabench.github.io/docs/interactive-console.html)) | Control simulated arms over SSH and export native episode results. |
| **[Evaluation](docs/en/usage/evaluation.md)** ([Web ↗](https://ruabench.github.io/docs/evaluation-protocol.html)) | Explains the [protocol & timing](docs/en/usage/evaluation.md#evaluation-protocol-match-the-trial-conditions), [metrics (SR, Score, AT-Score)](docs/en/usage/evaluation.md#evaluation-protocol-read-the-scores), [trial validity](docs/en/usage/evaluation.md#evaluation-protocol-interpret-invalid-trials), and [RUABench Submission](docs/en/usage/submission.md). |
| **[Simulation Tasks](docs/en/simulation/README.md)** ([Web ↗](https://ruabench.github.io/docs/simulation.html)) | Documents [embodiments & splits](docs/en/simulation/embodiments.md), [task ID lookup](docs/en/simulation/task-id-map.md), [domain randomization](docs/en/simulation/domain-randomization.md), [parallel environments](docs/en/simulation/parallel-environments.md), and offline specs for all 65 tasks (73 configurations). |
| **[Common Issues](docs/en/troubleshooting/README.md)** ([Web ↗](https://ruabench.github.io/docs/common-issues.html)) | Troubleshoots [installation issues](docs/en/troubleshooting/installation-issues.md) and [evaluation issues](docs/en/troubleshooting/evaluation-issues.md), including headless GPU rendering and asset loading. |

## 🤝 Contributing

[Report a problem or suggest a feature](https://github.com/RLinf/RUABench/issues/new/choose). The [contribution guide](CONTRIBUTING.md) covers local setup, verification and pull requests.

## 🏫 Affiliations

<div align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/readme_assets/affiliations-dark.png">
    <source media="(prefers-color-scheme: light)" srcset="docs/readme_assets/affiliations-light.png">
    <img src="docs/readme_assets/affiliations-light.png" width="96%" alt="RUABench Affiliations: Tsinghua University, Striding AI, Infinigence AI, Sharpa, Tencent Robotics X, Xspark AI, CAICT, Zhongguancun Academy, Beihang University, BIT, NUS, NTU, HKU, Peking University, SJTU, Nanjing University, HIT, HUST, SYSU, Sichuan University, Shandong University, and BUPT">
  </picture>
</div>

## 🙏 Acknowledgements

RUABench builds upon [NVIDIA Isaac Sim](https://developer.nvidia.com/isaac/sim), [Isaac Lab](https://github.com/isaac-sim/IsaacLab), [RLinf](https://github.com/RLinf/RLinf), [RPent](https://github.com/RLinf/RPent), [cuRobo](https://github.com/NVlabs/curobo), and [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie), and incorporates open-source 3D assets and physical models from [RoboDojo](https://huggingface.co/datasets/RoboDojo-Benchmark/RoboDojo), [ArtVIP](https://huggingface.co/datasets/X-Humanoid/ArtVIP), [LabUtopia](https://github.com/Rui-li023/LabUtopia), [ChemLab-Assets](https://huggingface.co/datasets/MBZUAI/ChemLab-Assets), [Objaverse](https://objaverse.allenai.org/), [YCB](https://www.ycbbenchmarks.com/), Google Scanned Objects, [Poly Haven](https://polyhaven.com/), and [ambientCG](https://ambientcg.com/). We thank the open-source robotics and simulation communities for their foundational contributions.

## 📝 Citation

If you find **RUABench** useful in your research, please consider citing:

```bibtex
@article{ruabench2026,
  title   = {RUABench: A Real-Time Dynamic Manipulation Benchmark for Robot-Use Agents},
  author  = {Zhang, Yixian and Wang, Peihong and Liu, Shengbang and Ye, Shengjie and Liu, Xingyu and Zhang, Huanming and Miao, Yuzhuo and Wei, Mingjie and Yu, Le and Ge, Chang and Yu, Haoyang and Zhu, Weiwen and He, Zhiyi and Du, Zhengye and Li, Tianlin and Chen, Yufan and Zhou, Bencheng and Long, Lingkun and Xiao, Yihan and Wang, Tianyi and Zhou, Zhenyuan and Zuo, Maocheng and Zhu, Yutong and Tang, Wenhao and Huang, Xudong and Zeng, Qixin and Zhang, Quanlu and Zhou, Ao and Ye, Yang and Long, Xiaoxiao and Yue, Lijun and Zhang, Weinan and Li, Guanbin and Yue, Yufeng and Yang, Yaodong and Li, Lun and Li, Hongyang and Zhang, Kaifeng and Yang, Jianfei and Shao, Lin and Lin, Liang and Yang, Jianlei and Li, Boxun and Wang, Yu and Ding, Wenbo and Gao, Feng and Yu, Chao},
  journal = {arXiv preprint arXiv:2612.25287},
  year    = {2026},
  url     = {https://ruabench.github.io/}
}
```

## ⚖️ License

Source code in this repository is released under the [Apache-2.0 License](LICENSE). Third-party 3D assets, textures, and external models retain their respective upstream licenses and attribution terms (including Apache-2.0, MIT, CC0-1.0, CC BY 4.0, and CC BY-NC 4.0 for selected laboratory assets) distributed with the asset dataset.

<p align="center">
  <img alt="Python 3.11" src="https://img.shields.io/badge/Python-3.11-475569?style=flat-square&logo=python&logoColor=white&labelColor=64748b" height="22"/>&nbsp;
  <img alt="Isaac Sim 5.1.0" src="https://img.shields.io/badge/Isaac_Sim-5.1.0-475569?style=flat-square&logo=nvidia&logoColor=76B900&labelColor=64748b" height="22"/>&nbsp;
  <img alt="Isaac Lab v2.3.2" src="https://img.shields.io/badge/Isaac_Lab-v2.3.2-475569?style=flat-square&logo=nvidia&logoColor=76B900&labelColor=64748b" height="22"/>&nbsp;
  <img alt="License Apache-2.0" src="https://img.shields.io/badge/License-Apache--2.0-475569?style=flat-square&labelColor=64748b" height="22"/>
</p>
