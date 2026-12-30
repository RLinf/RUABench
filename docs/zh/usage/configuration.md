> [文档首页](../README.md) · [使用指南](README.md) · [在线网页版 ↗](https://ruabench.github.io/docs/zh/configuration.html) · [English](../../en/usage/configuration.md)

<a id="content"></a>
# 配置

启动 GPU 工作进程前，先检查任务、本体、渲染与设备的最终合并配置。

[相机 ↓](#camera-yaml) · [机器人 ↓](#robot-yaml) · [渲染 ↓](#render-yaml) · [离线与实时运行配置 ↓](#offline-and-realtime-settings) · [命令行参数速查 ↓](#cli-reference) · [本体接口规范 →](policy-integration.md#embodiment-contracts)

<a id="configuration-how-settings-combine"></a>
## 配置覆盖顺序

RUABench 先读取基础 YAML，再应用任务默认项和覆盖项，随后合并指定的变体与命令行参数。后写入的设置优先，字典逐级合并，列表整体替换。

| 配置层 | 文件或参数 |
| --- | --- |
| 基础配置 | `ruabench/configs/` |
| 任务配置（以 stamp_sheets_single_dex 为例） | `ruabench/task/config/motion_prediction/stamp_sheets_single_dex/task.yaml` |
| 任务变体 | 任务已声明变体时，用 `--variant` 选择。 |
| 运行参数 | 例如 `--robot-config`、`--rendering-config` 和 `--difficulty`。 |

<a id="configuration-inspect-a-resolved-configuration"></a>
## 查看解析后的配置

[准备好场景资产](installation.md#installation-download-the-assets)后，在仓库根目录运行下面两条命令，第一条打印 `stamp_sheets_single_dex` 的默认配置，第二条打印同一任务开启深度图后的配置，两条命令都只输出 JSON，不启动仿真器。

```bash
python -m ruabench run --task stamp_sheets_single_dex --check-config
python -m ruabench run --task stamp_sheets_single_dex --camera --depth --check-config
```

<a id="camera-yaml"></a>
## 相机：开启深度或扩大视野

下表列出 `ruabench/configs/cameras/standard.yaml` 中的相机默认值。

| 参数 | 用途与调整建议 |
| --- | --- |
| `enabled`, `depth` | 默认开启相机，关闭深度。深度沿光轴测量，单位为米。 |
| `width`, `height`, `frequency_hz` | 默认 640 × 480 像素，目标 20 Hz。改分辨率前确认策略接受的图像尺寸。 |
| `position_m`, `target_m`, `up_vector` | 主相机的位置与注视点以米为单位。向上向量决定画面朝向。 |
| `vertical_fov_degrees` | 主相机 42°，腕相机 110°。增大视场角可看到更多桌面，印章在图中会变小。 |
| `wrist.parent_frame`, `wrist.position_m`, `wrist.orientation_wxyz` | 依次指定腕相机的安装部件、在该部件坐标系中的三维位置（x、y、z，单位为米）和朝向（四元数顺序为 w、x、y、z）。 |

使用 `--camera-config` 指定相机配置文件时，RUABench 不会自动加载该机型的腕相机配置。下例中的 `wrist` 部分保留了 FR3 腕相机的安装位置和朝向。

```yaml
# camera.yaml
vertical_fov_degrees: 55.0
wrist:
  parent_frame: fr3_link7
  position_m: [-0.04914392010181657, 0.04914392010181658, 0.182]
  orientation_wxyz: [0.7687142369587255, 0.5124761579724839, 0.2122745750250593, 0.31841186253758946]
```

```bash
python -m ruabench run --task stamp_sheets_single_dex --camera-config camera.yaml --check-config
```

换用其他机器人时，打开对应的模型 YAML，找到 `wrist_camera` 指向的文件，从中复制该机型的 `wrist` 设置。本例使用 `ruabench/configs/cameras/fr3_sharpa_wrist.yaml`。

<a id="robot-yaml"></a>
## 机器人：核对布局、模型和关节

从任务 `task.yaml` 的 `defaults.robot` 找到布局文件。以下是随仓库提供的完整布局。

```yaml
# ruabench/configs/robots/fr3_sharpa.yaml
joint_control_hz: 200
motion:
  device: null
arms:
  panda:
    model: models/fr3_sharpa.yaml
    position_m: [-0.56, 0.0, 0.852]
    orientation_wxyz: [1.0, 0.0, 0.0, 0.0]
```

```bash
python -m ruabench run --task stamp_sheets_single_dex --robot-config ruabench/configs/robots/fr3_sharpa.yaml --check-config
```

| 参数 | 用途与调整建议 |
| --- | --- |
| `joint_control_hz` | 关节控制频率为 200 Hz，与相机的 20 Hz 分开设置。 |
| `arms.panda.model` | 这里的 `panda` 是臂标识。模型路径相对布局文件解析，实际加载 FR3 和 Sharpa 灵巧手。 |
| `position_m`, `orientation_wxyz` | 基座位置（米）与旋转四元数。双臂布局 `robots/arx5_dual.yaml` 分别设置 `left` 和 `right`。 |

允许替换机器人时，传入完整布局，原有的 `arms` 不会自动补齐。检查 `robots/models/fr3_sharpa.yaml` 的 `tool_frame`、腕部挂载和关节顺序。本例有 7 个臂关节和 22 个手关节，接入策略时按本体接口核对动作格式。

<a id="render-yaml"></a>
## 渲染：对比接触阴影

用 `--mode realtime` 选择实时计时。本任务通过 `defaults.realtime_rendering` 选用 `rendering/realtime_single.yaml`。将下列内容保存为 `render.yaml`，仅关闭环境光遮蔽（AO）。

```yaml
# render.yaml
settings:
  enable_ambient_occlusion: false
```

```bash
python -m ruabench run --task stamp_sheets_single_dex --mode realtime --check-config
python -m ruabench run --task stamp_sheets_single_dex --mode realtime --rendering-config render.yaml --check-config
```

对比两次输出中的 `settings`。AO 应从 `true` 变为 `false`，抗锯齿仍为 DLSS。实际评测时固定种子、视角与分辨率，对比指缝阴影和实时因子。

| 参数 | 用途与调整建议 |
| --- | --- |
| `antialiasing_mode` | 比较离线 DLAA 与实时 DLSS 下的物体边缘。 |
| `samples_per_pixel`, `enable_dl_denoiser` | 每像素采样数和降噪开关。实时预设每像素采样一次并开启降噪。 |
| `enable_ambient_occlusion` | 控制缝隙和接触处的暗部。 |
| `enable_reflections`, `enable_global_illumination` | 分别控制反射和间接光照。实时预设均关闭。 |

<a id="save-settings"></a>
## 保存配置以便复现

将 `stamp_sheets_single_dex` 开启深度图后的配置保存到新目录。

```bash
python -m ruabench run --task stamp_sheets_single_dex --camera --depth --resolve-only --output runs/stamp-depth-config
```

在 `resolved.yaml` 中核对相机视图、分辨率、深度开关、机器人本体与渲染参数。记录策略使用的图像输入和动作格式。渲染参数可能改变模型看到的阴影和细节。

<a id="offline-and-realtime-settings"></a>
## 离线与实时运行配置

四种时间档位的倍率与实时阈值见[评测协议与计时](evaluation.md#evaluation-protocol-match-the-trial-conditions)。单集评测默认离线，通过 `--mode realtime` 或 `--difficulty low|medium|realtime` 切换在线档位；套件评测通过 `--speeds offline,low,medium,realtime` 指定档位。在线评测时，建议将策略地址设为同端口 `--endpoint ws://127.0.0.1:<port>`，以二进制图像帧免去 PNG/base64 编解码开销。

**默认渲染配置（按模式自动切换，无需手动修改）**：

| 模式与任务类型 | 默认渲染 YAML | 核心设置 |
| --- | --- | --- |
| 离线模式 | `ruabench/configs/rendering/offline.yaml` | 离线预设采用 DLAA，默认开启反射、全局光照和半透明。部分任务（如 `stamp_sheets_single_dex`）会关闭半透明。 |
| 实时 · 单臂任务（42 项夹爪、8 项灵巧手） | `ruabench/configs/rendering/realtime_single.yaml` | 性能优先：DLSS、1 spp、降噪，关闭反射与全局光照，**开启环境光遮蔽（AO）**。 |
| 实时 · 双臂夹爪任务（18 项） | `ruabench/configs/rendering/realtime_bimanual.yaml` | 性能优先：DLSS、1 spp、降噪，关闭反射与全局光照，**关闭 AO**，降低三路相机的渲染开销。 |
| 实时 · 双臂灵巧手任务（5 项） | `ruabench/configs/rendering/realtime_bimanual_sharpa.yaml` | 性能优先：DLSS、1 spp、降噪，关闭反射与全局光照，**开启 AO** 保留手指与物体接触阴影。 |

可用 `--check-config` 查看实时模式下实际生效的渲染与设备参数；需要自定义画质时，复制对应 YAML 修改后通过 `--rendering-config` 传入：

```bash
python -m ruabench run --task pick_parcel_single --mode realtime --check-config

# 复制并修改预设后，通过 --rendering-config 覆写
python -m ruabench eval vla pi05 \
  --task pick_parcel_single --scene warehouse --seed 42 \
  --difficulty realtime \
  --endpoint ws://127.0.0.1:8780 \
  --rendering-config my_render.yaml \
  --output runs/custom-render
```

**物理、设备与加速默认设置**：

- **默认设置。** 物理仿真运行在 CPU（200 Hz，`ruabench/configs/simulation.yaml`），物理工作线程默认 `8`（`ruabench/configs/runtime.yaml`），内置 C++ 扩展默认全部开启。
- **推荐分卡运行渲染与策略/规划。** 渲染与策略推理或规划器共用同一块 GPU 会产生显存和算力竞争，容易触发相机帧超时。默认建议将仿真渲染与策略/规划分卡运行：例如复制 `ruabench/configs/devices.yaml`，设置 `env: cpu`、`render: [0]`、`model: [1]` 并通过 `--device-config my_devices.yaml` 传入，同时将独立部署的策略服务也放在与渲染不同的 GPU 上。
- **线程与 CPU 性能模式。** 单集用 `--parallel-physics-threads`、套件用 `--cpu-threads` 调整每路线程上限；跑实时模式时保持 Linux CPU 处于 `performance` 模式，避免 `powersave` 降频或容器 CPU 限流触发时钟超限。
- **指定 GPU。** 套件评测用 `--gpu 0`；直接运行 `ruabench run` 用 `--gpu-id 0`（同时设置 `CUDA_VISIBLE_DEVICES=3` 时，`--gpu-id` 须填同一物理卡号 `3`）。
- **排查时临时关闭 C++ 加速。** 需要对照纯 Python 行为排查差异时，导出 `RUABENCH_FAST=0` 即可关闭。

在新机器首次运行或开启单卡多并发前，请先完成[预热（Prewarm）与并发配置](../simulation/parallel-environments.md#parallel-prewarm)。

<a id="configuration-choose-the-embodiment"></a>
## 选择本体

| 本体分组 | 套件标识 | 配置数 |
| --- | --- | --- |
| 单臂夹爪 | `panda_gripper` | 42 |
| 单臂灵巧手 | `fr3_sharpa` | 8 |
| 双臂夹爪 | `dual_arx5_gripper` | 18 |
| 双臂灵巧手 | `dual_arx5_sharpa` | 5 |

请在[任务 ID 与名称对照表](../simulation/task-id-map.md)中选择与本体对应的任务 ID。按任务 ID 运行单集 `eval` 时会自动推断任务原生本体；仅在覆写本体（例如镜像运行 `fr3_sharpa`）时传入 `--embodiment`。

<a id="configuration-use-a-frozen-layout"></a>
## 使用固定布局

单集评测通过 `--layout` 指向已保存的 `eval_layout.json`。布局已固定任务、场景与种子，因此省略 `--task`、`--scene` 和 `--seed`。[在同一布局下对比不同时间模式](evaluation.md#quick-evaluation)时，请分别写入新的输出目录。批量评测请使用[完整套件评测](evaluation.md#leaderboard-evaluate-a-pinned-suite)。

<a id="cli-reference"></a>
## 命令行参数速查

激活项目 Python 环境后，在仓库根目录通过 `python -m ruabench <子命令>` 调用以下入口：

| 子命令 | 用途 | 示例 |
| --- | --- | --- |
| `list` | 列出已注册任务编号和指令，传入 `--json` 输出结构化 JSON。 | [环境安装](installation.md#installation-simulator) |
| `run` | 检查或运行单个任务环境；`--check-config` 仅校验配置，无需 GPU。 | [解析配置](#configuration-inspect-a-resolved-configuration) |
| `eval` | 使用内置适配器或 `--spec` 运行单集、固定布局或完整套件评测。 | [单集](evaluation.md#quick-evaluation) · [套件](evaluation.md#leaderboard-evaluate-a-pinned-suite) |
| `metrics` | 按自定义清单离线重算汇总指标（套件评测默认自动生成汇总表）。 | [输出文件](evaluation.md#leaderboard-verify-the-result-package) |

```bash
python -m ruabench list --help
python -m ruabench run --help
python -m ruabench eval vla pi05 --help
python -m ruabench eval vla pi05 --suite DIR --help
python -m ruabench metrics --help
```

<a id="cli-eval"></a>
### 单集评测 · `eval`

| 参数 | 用法 |
| --- | --- |
| `KIND POLICY` / `--spec MODULE` | 指定内置适配器（如 `vla pi05`、`vla gr00t`、`vla pi05-wave01`、`vla gr00t-wave01`、`wam fastwam`、`agent rpent`），或传入定义 `SPEC` 的模块。 |
| `--task ID` / `--layout FILE` | 二选一。`eval_layout.json` 已固定任务、场景与种子。 |
| `--scene` · `--seed` | 配合 `--task` 使用；场景可选 `warehouse`、`laboratory`、`home`，种子为整数。 |
| `--embodiment` | 指定适配器支持的本体赛道（如 `dual_arx5_gripper`）。 |
| `--mode` · `--difficulty` | 默认离线；可用 `--mode offline\|realtime` 或 `--difficulty low\|medium\|realtime` 切换档位。 |
| `--endpoint URL` · `--port PORT` | 指定策略服务 HTTP/WS 地址，或仅替换默认端口（实时评测建议 `ws://127.0.0.1:<port>`）。 |
| `--checkpoint TAG` | 记录待测权重标识，写入评测输出文件。 |
| `--output DIR` · `--dry-run` | 输出目录必须为空；`--dry-run` 仅打印工作进程命令而不启动仿真。 |
| `--rpent-bin` | 仅 `agent rpent` 使用，指定控制器可执行文件路径。 |

<a id="cli-run"></a>
### 任务与设备设置 · `run`

| 参数 | 用法 |
| --- | --- |
| `--task` · `--config` · `--variant` | 选择已注册任务 ID 或任务 YAML 文件；变体需由该任务声明。 |
| `--check-config` | 打印合并后的配置 JSON，不启动 Isaac Sim（仍需读取任务依赖的资产）。 |
| `--resolve-only --output DIR` | 将 `resolved.yaml` 和 `resolved_config.json` 写入新建目录。 |
| `--robot-config` · `--camera-config` | 覆写机器人或相机 YAML，修改后请核对关节顺序和图像字段。 |
| `--runtime-config` · `--rendering-config` | 覆写运行时或渲染配置（实时模式默认自动加载任务对应的 `realtime_*.yaml`）。 |
| `--device-config` · `--device-group` · `--gpu-id` | 拆分物理/渲染/规划设备或指定渲染 GPU 编号（设了 `CUDA_VISIBLE_DEVICES` 时 `--gpu-id` 须填同一物理卡号）。 |
| `--parallel-physics-threads` | 设置 PhysX CPU 工作线程上限（CPU 物理默认 8）。 |
| `--camera` · `--depth` | 开启或关闭相机图像与光轴深度（关闭用 `--no-camera` / `--no-depth`）。 |
| `--difficulty custom` · `--time-scale` | 自定义仿真倍率，仅用于本地诊断；正式对比请使用四档官方模式。 |

<a id="cli-suite"></a>
### 固定套件 · `eval --suite`

| 参数 | 用法 |
| --- | --- |
| `--suite DIR` | [下载参考布局](installation.md#download-reference-layouts)后，使用 `--suite ./layouts`。目录中应包含 `version.json` 和 `<embodiment>/manifest.json`。清单内的布局路径相对于清单所在目录。 |
| `--embodiment` | 选择本体赛道：`panda_gripper`、`fr3_sharpa`、`dual_arx5_gripper` 或 `dual_arx5_sharpa`（按所选任务自动推断，否则默认 `panda_gripper`）。 |
| `--speeds` | 逗号分隔时间档位，例如 `offline,low,medium,realtime`（默认 `offline`）。 |
| `--endpoint URL` · `--port PORT` · `--checkpoint TAG` | 指定策略服务地址或端口和权重标识。π₀.₅、GR00T（含 Wave01 版本）及 FastWAM 在运行与汇总套件时均须传入相同的 `--checkpoint` 标识，权重由服务端加载。 |
| `--output DIR` · `--gpu N` | 指定套件输出根目录和渲染 GPU 物理编号（默认 0）。同目录重跑时仅跳过身份匹配且通过校验的已完成试验。 |
| `--asset-root DIR` · `--cache DIR` | 资产依次按 `--asset-root` → `RUABENCH_USD_ASSETS` → 本地 `./assets`（未显式传 `--cache` 时）→ 从 Hugging Face 下载至 `--cache`（默认 `~/.cache/ruabench`）解析。 |
| `--tasks` · `--scene` · `--layout-index` | 可重复指定任务编号、场景或布局索引（0–4），仅评测所选子集。 |
| `--shards N` · `--shard i` | 将套件按确定顺序拆分为 `N` 个分片并行执行，分片号 `i` 从 0 开始。 |
| `--summary` · `--check-config` · `--dry-run` | 套件默认自动运行并生成汇总表。VLA 和 WAM 套件多卡分片跑完后，去掉 `--shards`/`--shard` 并加上 `--summary` 合并总表。VLA 和 WAM 套件可用 `--check-config` 校验配置。RPent 套件不支持 `--check-config`、`--summary` 或 `--run`。所有套件均可用 `--dry-run` 预览命令。 |

<a id="cli-metrics"></a>
### 结果汇总 · `metrics`

| 参数 | 用法 |
| --- | --- |
| `metrics MANIFEST RUNS OUTPUT` | 依次传入含 `trials` 数组的清单 JSON、运行根目录和输出 JSON 路径。 |

参数定义 · [run ↗](https://github.com/RLinf/RUABench/blob/main/ruabench/runner/arguments.py) · [eval ↗](https://github.com/RLinf/RUABench/blob/main/ruabench/runner/evaluation/launcher.py) · [suite ↗](https://github.com/RLinf/RUABench/blob/main/ruabench/runner/evaluation/run/batch.py) · [metrics ↗](https://github.com/RLinf/RUABench/blob/main/ruabench/runner/evaluation/report/summary.py)

---

← 上一篇：[仿真操控台](interactive-console.md) &nbsp;|&nbsp; 下一篇：[评测协议](evaluation.md) →
