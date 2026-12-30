> [文档首页](../README.md) · [仿真任务](README.md) · [在线网页版 ↗](https://ruabench.github.io/docs/zh/parallel-environments.html) · [English](../../en/simulation/parallel-environments.md)

# 并行环境

在同一张 GPU 上并行测试时，每个终端运行一个独立的仿真进程。各进程使用相同的时间档位和不同的输出目录。正式评测默认每张 GPU 运行一个环境。

<a id="parallel-launch"></a>
## 按任务和场景批量评测

[下载参考布局](../usage/installation.md#download-reference-layouts)并启动本机的 π₀.₅ 服务。将 `PI05_CHECKPOINT_ID` 设为服务当前加载的权重标识，然后在仓库根目录运行以下命令。

```bash
ruabench eval vla pi05 --suite ./layouts \
  --tasks pick_parcel_single --scene warehouse \
  --speeds realtime --checkpoint "$PI05_CHECKPOINT_ID" \
  --output runs/pick_parcel
```

这条命令会依次评测 `pick_parcel_single` 在 `warehouse` 场景下的 5 个参考布局，结果保存在 `runs/pick_parcel`。

<a id="parallel-prewarm"></a>
## 首次运行与并发前的预热（Prewarm）

首次运行时，建议先单独运行一个回合，让 Isaac Sim 完成着色器编译。

### 预热与独立缓存设置

1. **先单路预热一次**：在目标模式（如 `realtime`）下先单独跑通一个短回合，把着色器缓存写入种子目录；若任务启用 cuRobo 规划器，同时指定 `--planner-cache` 预热内核缓存。
2. **按并发槽复制独立副本再并行**：将预热好的缓存目录复制为每路一份独立可写副本（如 `kit_0`、`kit_1`…），在两个终端中分别执行 `export RUABENCH_KIT_CACHE=~/.cache/ruabench/kit_0` 和 `export RUABENCH_KIT_CACHE=~/.cache/ruabench/kit_1`。**严禁多个并发进程共用同一个可写 Kit 缓存目录。**

```bash
# 1) 单路预热着色器缓存（路径不可包含空格）
RUABENCH_KIT_CACHE=~/.cache/ruabench/kit_seed \
python -m ruabench run --task pick_parcel_single --mode realtime \
  --steps 5 --gpu-id 0 --output /tmp/ruabench_prewarm

# 2) 为每个并发槽复制一份独立缓存副本（以 2 并发为例）
cp -a ~/.cache/ruabench/kit_seed/. ~/.cache/ruabench/kit_0
cp -a ~/.cache/ruabench/kit_seed/. ~/.cache/ruabench/kit_1
```

**可选只读快照方式**：如果不想手动复制目录，且未设置 `RUABENCH_KIT_CACHE`，也可以在自定义渲染 YAML 中填写 `cache_snapshot: /path/to/warmed_renderer_cache`（例如预热输出的 `renderer/runtime/cache` 或 `kit_seed/renderer`），并通过 `--rendering-config` 传入。每次启动会自动拷贝快照到当次运行目录，不会改动源快照。

### 批量评测参数与环境变量

| 参数 / 环境变量 | 默认值 | 说明 |
| --- | --- | --- |
| `--suite` | 必填 | 包含 `version.json` 的布局目录。 |
| `--gpu` | `0` | 指定渲染使用的 GPU。 |
| `RUABENCH_KIT_CACHE` | 未设置 | 为每个进程指定独立的 Kit 缓存目录。 |
| `--planner-cache` | 每集新建 | cuRobo 规划器内核缓存目录（纯 ASCII 路径）；预热后可复用避免重复编译 |
| `--cpu-threads` | `4` | 每个进程的 CPU 线程上限。 |
| `RUABENCH_TEXTURE_CACHE` | 临时目录 | 纹理缓存路径（不可含空格）；建议指向本地高速 SSD 或 `/dev/shm` |
| `RUABENCH_BUFFER_DIR` | `/dev/shm` | 帧环形缓冲目录；`/dev/shm` 可用空间不足 8 GiB 时重定向到本地高速盘 |

<a id="parallel-environment-count"></a>
## 并发数量与硬件配置建议

| 硬件 / 负载场景 | 推荐并发数 | 配置要点 |
| --- | --- | --- |
| RTX 4090（24 GB） | 1–2 路 / 卡 | 单臂与双臂重物理任务建议从 2 路或单路起步，避免显存与渲染帧超时。 |
| RTX 4090（48 GB） | 最多 4 路 / 卡 | 单臂与多数双臂任务可稳定 4 并发；需配足每路独立缓存与物理 CPU 核。 |
| 双臂灵巧手 + cuRobo 规划器 | 降并发或拆卡 | cuRobo 会与相机渲染争抢同卡算力，建议用 `--device-config` 将 `model` 拆到另一张 GPU（见[设备拆分配置](../usage/configuration.md#offline-and-realtime-settings)）。 |

- **CPU 核数与性能模式**：每路用 `taskset` 绑定到**同一 NUMA 节点内**互不重叠的物理核（轻量任务 4 核，重物理任务 8–12+ 核），并保持 Linux CPU 处于 `performance` 性能模式，避免省电降频（`powersave`）或容器 CPU 限流。
- **逐步加压原则**：先验证单路无超限，再逐步增加到 2 路、4 路。若回合返回 `infra_invalid`（`realtime_clock_overrun` 或 `realtime_image_timeout`），优先核对 CPU 核数/频率、缓存预热与渲染预设，再适当减少单卡并发数。

---

← 上一篇：[域随机化](domain-randomization.md) &nbsp;|&nbsp; 下一篇：[目标选择任务](tasks/target-selection.md) →
