> [文档首页](../README.md) · [常见问题](README.md) · [在线网页版 ↗](https://ruabench.github.io/docs/zh/evaluation-issues.html) · [English](../../en/troubleshooting/evaluation-issues.md)

# 评测问题

先找到回合输出中的第一条报错，再根据错误类型检查策略服务、动作契约或运行时钟。

<a id="evaluation-issues-platform"></a>
## 预览命令报错 No module named 'fcntl'

预览命令也会导入 Linux 文件锁模块。请在 Linux 下运行 `ruabench eval`。原生 Windows 环境可先用 Python 3.11 列出任务，并让[模拟服务](../usage/policy-integration.md#policy-mock)返回元数据。

<a id="evaluation-issues-output"></a>
## 输出目录必须为空

单集评测每次运行都要指定新目录或空目录，预览时也一样。需要保留之前的布局或指标时，请改用新的输出路径。

<a id="evaluation-issues-the-policy-probe-fails"></a>
## 策略服务连接失败

在运行仿真器的机器上检查服务元数据。若连接被拒绝，请确认服务正在运行且主机、端口与配置一致。[Panda 示例](../usage/policy-integration.md#policy-mock)中 `protocol` 应为 `ruabench.pi05.v1`，`contract.control_hz` 应为 `20`。如果 `backend` 为 `mock`，整套评测前请切换到已训练模型的服务。

```bash
curl -fsS http://127.0.0.1:8780/metadata | python -m json.tool
```

<a id="evaluation-issues-an-action-fails-at-the-first-step"></a>
## 第一步动作就失败

检查 `env_0/events.jsonl` 与动作维数，确认动作值不含 NaN 或 Inf。Panda 单臂契约每步需要 8 个值，双臂 ARX5 夹爪需要 14 个值，FR3 + Sharpa 需要 29 个值，双臂 ARX5 + Sharpa 需要 56 个值。请核对[本体接口规范](../usage/policy-integration.md#embodiment-contracts)及 `policy/common/embodiment.py` 中的关节定义。

<a id="late-actions"></a>
## 策略错过移动目标

若时序检查已通过，推理耗时过长或观测查询次数过多都可能压缩动作窗口。请使用同一权重和布局比较离线与 1× 的结果。时钟有效时，错过目标属于策略表现，应纳入评分。重试前先检查耗时记录，并对照[实时榜单上的不同时间模式表现](https://ruabench.github.io/leaderboard/)。

<a id="evaluation-issues-an-online-trial-is-infrastructure-invalid"></a>
## 在线试验因基础设施问题无效

若出现 `realtime_clock_overrun`，优先检查 Linux CPU 是否处于 `performance` 模式（避免 `powersave` 降频或容器 CPU 限流）、是否分配了足够且不跨 NUMA 的物理核，以及 GPU 争用。若出现 `realtime_image_timeout`，检查是否生效了[实时渲染预设](../usage/configuration.md#offline-and-realtime-settings)、是否已完成[着色器预热并按路隔离 Kit 缓存](../simulation/parallel-environments.md#parallel-prewarm)，以及双臂灵巧手 + cuRobo 是否需要拆卡。保留失败输出，再到资源充足的主机重跑。

固定布局套件不会自动重试。请查看试验目录的 `incomplete.json` 和对应档位的 `failed_trials.tsv`。排除故障后，使用相同参数和输出目录重跑，运行器会保留未完成试验的原始记录。诊断字段见[评测协议与计时](../usage/evaluation.md#evaluation-protocol-match-the-trial-conditions)。

<a id="evaluation-issues-report-a-reproducible-issue"></a>
## 如何反馈问题

[向仓库提交问题](https://github.com/RLinf/RUABench/issues)时，请附上提交版本、任务 ID、本体、布局 ID 或随机种子、时间模式、运行命令和第一条相关报错。

---

← 上一篇：[安装问题](installation-issues.md) &nbsp;|&nbsp; 下一篇：[社区交流](../community.md) →
