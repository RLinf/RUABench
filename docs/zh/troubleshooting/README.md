> [文档首页](../README.md) · [在线网页版 ↗](https://ruabench.github.io/docs/zh/common-issues.html) · [English](../../en/troubleshooting/README.md)

# 常见问题概览

先找到第一条报错的命令。如果能列出任务，但无法启动回合，先检查场景资产路径和仿真器启动日志。

<a id="setup"></a>
## 安装与场景资产

| 遇到的现象 | 排查入口 |
| --- | --- |
| 无法列出任务 | [核对当前 Python 环境和包的安装位置。](installation-issues.md#installation-issues-registry) |
| Hugging Face 401、403 或 404 | [核对登录账号、仓库地址与网络镜像配置。](installation-issues.md#installation-issues-access) |
| 找不到 `parameters.yaml` | [检查场景资产根目录和标记文件。](installation-issues.md#installation-issues-the-task-registry-works-but-assets-are-missing) |
| 无头模式（Headless）启动卡住 | [查看仿真器启动日志。](installation-issues.md#installation-issues-headless-startup-stalls) |

<a id="runs"></a>
## 评测与运行时

| 遇到的现象 | 排查入口 |
| --- | --- |
| 预览时无法导入 `fcntl` | [确认评测命令运行在 Linux 环境中。](evaluation-issues.md#evaluation-issues-platform) |
| 策略服务没有响应 | [从运行仿真器的机器检查策略服务连接。](evaluation-issues.md#evaluation-issues-the-policy-probe-fails) |
| 执行第一个动作就报错 | [核对本体对应的动作维数与接口规范。](evaluation-issues.md#evaluation-issues-an-action-fails-at-the-first-step) |
| 在线试验被判无效 | [检查仿真时钟超限和相机帧超时。](evaluation-issues.md#evaluation-issues-an-online-trial-is-infrastructure-invalid) |

<a id="report"></a>
## 反馈问题

保留原始输出目录。按[问题反馈清单](evaluation-issues.md#evaluation-issues-report-a-reproducible-issue)附上运行命令、第一条报错、代码版本、任务编号、本体、布局 ID 或随机种子和时间模式。

---

← 上一篇：[目标选择任务](../simulation/tasks/target-selection.md) &nbsp;|&nbsp; 下一篇：[安装问题](installation-issues.md) →
