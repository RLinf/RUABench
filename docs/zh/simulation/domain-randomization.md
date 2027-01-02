> [文档首页](../README.md) · [仿真任务](README.md) · [在线网页版 ↗](https://ruabench.github.io/docs/zh/domain-randomization.html) · [English](../../en/simulation/domain-randomization.md)

# 域随机化

以[取出冷藏饮料](tasks/reactive-control.md#fetch-iced-drink-dual-arm)为例，同一任务在不同随机布局下会切换场景背景、表面材质和桌面干扰物。

<a id="domain-randomization-demo"></a>
<a id="domain-randomization-video"></a>

*▶ [观看域随机化示例视频（`random.mp4`）](https://ruabench.github.io/docs/media/random.mp4)*

<a id="what-can-be-randomized"></a>
## 随机化内容

| 项目 | 说明 |
| :--- | :--- |
| 表面材质 | 按固定随机种子替换桌面、墙面与地面材质 |
| 干扰物 | 随机摆放的干扰物品 |
| 场景背景 | **家居**、**仓库**或**实验室** |

<a id="environments-per-task"></a>
## 每项任务的固定布局

| **3** | **5** | **15** | **1,095** |
| :---: | :---: | :---: | :---: |
| 种场景 | 每场景固定布局 | 每任务固定布局 | 评测布局（73 × 15） |

本例为每个场景准备了 5 套布局。评测程序默认运行本地清单中的全部试验。传入 `--scene`（`home`、`warehouse`、`laboratory`）和 `--layout-index`（`0`–`4`）可只测其中一部分。

---

← 上一篇：[本体与任务划分](embodiments.md) &nbsp;|&nbsp; 下一篇：[并行环境](parallel-environments.md) →
