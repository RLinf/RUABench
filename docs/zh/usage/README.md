> [文档首页](../README.md) · [在线网页版 ↗](https://ruabench.github.io/docs/zh/usage.html) · [English](../../en/usage/README.md)

# 使用指南概览

按顺序完成环境安装、策略接入与模型评测，最后整理自测结果并申请官方评测。

<a id="documentation"></a>
<a id="start"></a>
## 开始使用

1. **安装与下载。** [一键安装 Isaac Sim 和 Isaac Lab](installation.md#installation-simulator)，确认 C++ 扩展可用并[下载场景资产](installation.md#installation-download-the-assets)。
2. **策略接入。** 选择内置适配器（或按 `--spec` 注册自定义策略），核对[本体接口规范](policy-integration.md#embodiment-contracts)并完成[策略服务连接检查](policy-integration.md#policy-mock)。
3. **模型评测与榜单提交。** 先运行[单次轨迹快速验证](evaluation.md#quick-evaluation)，再运行[完整套件评测](evaluation.md#leaderboard-evaluate-a-pinned-suite)。[参考布局](evaluation.md#reference-layouts)已开放，可用同一布局对比不同时间档位下的表现。参评团队可按[榜单提交](submission.md#submission-checklist)清单整理自测结果和复现步骤，[申请官方评测](https://ruabench.github.io/eval/)。

<a id="guides"></a>
## 指南目录

| 指南 | 主要内容 |
| --- | --- |
| [安装与下载](installation.md) | 一键安装仿真环境，检查 C++ 扩展并下载场景资产。 |
| [策略接入](policy-integration.md) | 启动基线策略服务、注册自定义策略，并核对[动作维数与相机视角](policy-integration.md#embodiment-contracts)。 |
| [仿真操控台](interactive-console.md) | 配置 Linux 仿真机，在本机或通过 SSH 从 Linux、macOS、Windows 打开浏览器操控台。 |
| [配置](configuration.md) | 查看配置覆盖规则、实时渲染与设备参数及[命令行参数速查](configuration.md#cli-reference)。 |
| [模型评测](evaluation.md) | 了解四档计时协议与评分指标，执行单集快速验证和完整套件评测。 |
| [榜单提交](submission.md) | 核对提交材料，了解官方评测申请流程和隐私保护措施。 |
| [常见问题](../troubleshooting/README.md) | 排查[安装与资产问题](../troubleshooting/installation-issues.md)或[策略与时序问题](../troubleshooting/evaluation-issues.md)。 |
| [任务目录](../simulation/README.md) | 查看 73 项动态任务配置及演示录像。 |
| [榜单 ↗](https://ruabench.github.io/leaderboard/) | 按本体赛道和时间档位对比各策略结果。 |

---

下一篇：[安装与下载](installation.md) →
