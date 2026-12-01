# 三场景和独立episode种子

每个目录任务在其任务 YAML 文件中声明其默认 `overrides.scene.kind`：`warehouse` 用于物流/装配，`laboratory` 用于科学（包括科学传送带组合），以及 `home` 用于其他家庭/桌面任务。

```yaml
overrides:
  scene:
    kind: home
    sources: null
```

现有场景选择恰好有三种。每种选择都会对应一个固定的环境：

| 场景 | 固定环境 |
|---|---|
| `warehouse` | 共享仓库 |
| `laboratory` | LabUtopia实验室 |
| `home` | ArtVIP 生活室 |

`scene` 和 `seed` 是独立的。Episode 种子保留了现有对象、资产、材质和光照的随机化；它从不选择不同的房间。没有 `scene-layout` 选项或单独的场景种子。切换场景不会消耗任务随机流。已解析的配置记录场景、实际模型路径和变换，并写入 HDF5；来源、版本与许可记录保存在资产侧的manifest.json。

执行和收集都接受相同的覆盖设置：

```bash
python -m rbench run --task "task 1" --scene laboratory --seed 42 --expert --camera
python -m scripts.run.collect_hdf5 --task "task 1" --scene home --seed 42
```

没有`--scene`时，将应用任务YAML的默认设置。任务和时间不会改变。

Null `sources` 使用 `RBENCH_ROOM_SOURCES`，如果该变量未设置则使用 `<asset root>/scenes/rooms`。资产根支持 `RBENCH_USD_ASSETS`。显式的源路径具有优先权；相对路径会相对于声明的 YAML 文件进行解析。在运行非仓库任务之前，请先下载房间包。家庭和实验室的模型、变换与表面映射分别从 `<sources>/home/room.yaml` 和 `<sources>/laboratory/room.yaml` 读取；来源、许可和版本保留在资产侧 `manifest.json`。桌面、地面、墙面的随机材质池集中在 `rbench/configs/rendering.yaml` 的 `appearance.scene_pools`。

| 模型配置 | 数据源 | 工作台适应性 |
|---|---|---|
| `laboratory` | LabUtopia `lab_003.usd`, `/World/lab_015` | 将源房间抬高0.0834567米，使它的地板与工作台下的z轴位置对齐于0 |
| `home` | ArtVIP `Scenes/small_living_room/smalllivingroom.usd` | 重置房间；隐藏冲突的咖啡桌、小沙发和桌面装饰物 |

原机器人基座、桌面和任务对象的位姿均保持不变。共享框架从 0.74 米垂直延伸到 0.75 米，保持其底部位于 z=0，以关闭桌面下方 1 厘米的作者间隙。原始的仓库地板仍然是一个**隐形物理碰撞器**，也对 cuRobo 可用。只有其可见表面被替换。导入的家具仍为装饰品：其身体、关节和碰撞均已禁用。互动家具必须通过资产验证流程单独接受。

源房间的灯光已禁用，以确保配置的高动态范围（HDR）、填充灯和照明随机化保持权威性。外观随机化将继续按任务请求的状态启用或禁用；材质图谱将现有墙和地板材料池映射到导入的网格中。工作台继续使用其现有的材料目标。此映射不会替换机器人和任务资产的材质。

配置覆盖顺序为全局默认、场景材质默认、自定义渲染配置、任务覆盖和现有CLI覆盖。CLI沿用已有选项，例如 `--hdr`，没有新增材质池参数。显式指定的材质池优先于场景材质默认。

每个环境只实例化选中的一个房间背景，共用机械臂、工作台和必要物理地板保留。其他房间不预加载再隐藏。同场景reset复用现有流程；切换场景类型时先关闭旧环境，再创建新环境。

## 下载布局并预览

家庭与实验室的模型、纹理、MDL、描述文件和来源记录一起存放在HF资产库，见 [HF PR #10](https://huggingface.co/datasets/EDuoLong/Rondo/discussions/10)。仓库和共享任务资产按[资产下载说明](../assets/storage.md)安装。已安装基础资产的用户只需补充房间目录：

```bash
hf download EDuoLong/Rondo --repo-type dataset --revision refs/pr/10 --include "assets/scenes/rooms/**" --local-dir .
```

该PR尚未合并，审核时使用 `refs/pr/10`；合入HF主分支后可以省略此参数。此次房间文件提交为 `4983dad38852424af8ee7c5edb319174e81443f8`，需要固定输入时可将其用于 `--revision`。代码不维护资产锁或自动下载。

命令生成 `./assets/scenes/rooms`。自定义资产根时，把整个房间目录放到该根的 `scenes/rooms` 下，保留内部相对路径。已有相同模型无需重复下载，可仅补齐 `home/room.yaml`、`laboratory/room.yaml` 和 `manifest.json`；先保留本地改动，再更新文件。

历史 [scene-assets-20261112 发布包](https://github.com/Elessar123/RBench/releases/tag/scene-assets-20261112)继续保留用于复现，日常安装不再需要叠加该包。

下载包含纹理、MDL 文件和 USD 依赖项的完整文件夹，到 `<asset root>/scenes/rooms` 或您配置的源目录中：

```text
room-sources/
├── home/room.yaml
├── laboratory/room.yaml
├── manifest.json
├── artvip/Scenes/small_living_room/
└── labutopia/assets/chemistry_lab/lab_003/
```

在任务YAML中添加上述的`overrides.scene`选择项，并保留其其他设置。然后使用仓库中Isaac SDK环境中的普通运行器。

```bash
python -m rbench run --task BOOK-EXTRACT-01 \
  --no-expert --camera --seed 0 --gpu-id 0 --steps 200 \
  --output outputs/room-preview/book-living-room
```

该runner使用配置的相机、照明、随机化和录制功能。一个用于本地开发期间的房间预览辅助工具并未随仓库分发，且运行任务或收集数据时不需要使用它。

## 专家和HDF5数据集

选择任务YAML中的房间后，使用常规收集器：

```bash
python -m scripts.run.collect_hdf5 \
  --task BOOK-EXTRACT-01 \
  --seed 0 --gpu-id 0 --output outputs/living-room-episode
```

这保留了与仓库收集任务中相同的HDF5写入器、同步的agentview和腕部RGB图像、关节状态和动作、末端执行器姿态、种子、解析后的配置、成功过滤以及受保护的计划时间排除。物理、控制和摄像频率来自任务/共享配置；这种房间集成不会覆盖它们。大型导入房间可能需要大量的初始着色器/纹理准备。收集器的`--startup-timeout`可以提高以进行这些准备，而无需改变任务的仿真时间截止日期。

## 验证边界和数据源

加载和静态图像无法证明任务的成功。在接受任务/房间配对前，请检查地板/支撑对齐情况，两个相机视图，实际照明/材质选择，以及一个完整的HDF5集。房间配置表并不自动保证每条传送带或大型设备任务中的家具无障碍。多环境放置使用现有静态命名空间和偏移量；现有的收集器不支持多环境的HDF5集。

LabUtopia 资产受 CC BY-NC 4.0 许可证许可，与它的 MIT 代码许可证不同。ArtVIP 的数据集声明为 Apache 2.0 许可证。原始源文件未做修改。保留上游通知，并在将这些资产添加到共享二进制发布之前审查分发条款。解析后的配置中包含本地路径；可保持 可在不同机器使用的任务 YAML 中的 `sources: null`。

## 默认参数表

| 类别 | 任务编号 |
|---|---|
| `warehouse` | 1, 2, 4, 5, 6, 7, 11, 12, 13, 14, 15, 16, 22, 40, 41, 42, 45 |
| `laboratory` | 3, 10, 17, 18, 31, 32, 33, 34, 35, 38, 39, 43, 44, 47 |
| `home` | 8, 9, 19, 20, 21, 23, 24, 25, 26, 27, 28, 29, 30, 36, 37, 46 |


## First-render preparation and SDK cache reuse

The laboratory imports MDL room materials. The first camera render may compile
them before RGB-D readback begins. Copying a cache from a different room, or
from a run that timed out before its first frame, does not establish that these
materials are prepared. A first-frame timeout must retain its renderer phase
and Kit log; do not treat it as a task-scoring failure.

The runtime already supports two SDK-cache options:

- Set `RBENCH_KIT_CACHE` to a stable directory unique to one worker. The
  application uses separate `physics/` and `renderer/` subdirectories while
  logs and user files remain under the run output. Give concurrent workers
  different directories to avoid writable cache database conflicts.
- Set `rendering.cache_snapshot` to a closed renderer's
  `runtime/cache/` directory to copy its compiled artifacts into a new run.
  Keep the source immutable. This directory is not `stage.usda` and does not
  restore body poses, process state, task results or image buffers.

Use the original rendering settings when preparing a cache. Confirm valid RGB
and depth from both cameras and a completed first physics step before calling
the preparation successful. Keep cold-start preparation time separate from
subsequent startup and steady-state timing. Different materials, SDK versions,
drivers, GPUs and render modes can still require additional compilation;
cache reuse is not a universal startup-time guarantee.

In the 2026-11-14 N=1 seed-0 startup diagnosis, the original distillation scene
needed about 666 seconds to complete startup and one second of simulation.
Reusing its completed SDK cache took about 113 seconds for the same scene,
137 seconds for pickling and 154 seconds for extraction, with original
materials and rendering settings. These are local startup probes, not
cold-cache, all-seed, four-environment or full-episode acceptance. Heat
treatment's original PathTracing configuration remains a separate case.
