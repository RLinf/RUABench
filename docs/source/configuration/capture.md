# 相机、渲染与录制

## 共享相机

所有目录任务和命名变体都使用`rbench/configs/camera.yaml`。相机校准存储在代码中，而不是下载的资产库中。任务继承流设置和腕部校准。任务可以明确地重写主相机的`position_m`、`target_m`和`vertical_fov_degrees`，以保持其操作工作空间和流程提示在帧内。任务默认值不得加载资产拥有的相机文件，且任务重写不得更改分辨率、捕获频率或腕部设置。

使用`--camera`捕获外部和手腕的RGB视图。使用`--no-camera`禁用两者。两条流均使用640 × 480像素，在20 Hz的采样率下运行。除非显式启用，否则深度功能将保持关闭，使用`camera.depth`。

| 设置 | 外部相机 | 腕部相机 |
|---|---|---|
| 参考框架 | 世界坐标系 | `panda_hand` |
| 位置 (m) | `[1.35, 0, 1.55]` | `[0.055, 0, 0.025]` 相对于手的位置 |
| 目标视角 (m) | `[-0.15, 0, 1.05]` | 跟随手部 |
| 朝向（wxyz） | 根据目标计算，世界 Z 轴朝上 | 相对机器人手部为 `[0, 0.7071067811865476, 0.7071067811865476, 0]` |
| 垂直视场角 | 42° | 110° |

两种相机均采用OpenGL坐标系：-Z方向为前，+Y方向为上。共享腕部视图意味着相同的安装和光学设置；随着机器人的移动，其世界姿态会发生变化。腕部校准在不同任务之间保持一致；任何特定于任务的主要视图几何形状都会被明确地存储在其任务配置中。

更新共享配置以更改基准视图。为调试近距离视图使用单独的实验配置。任务特定的主要视图几何形状必须暴露必要的任务线索，并在共享捕获分辨率下进行检查。在更改校准后检查渲染集中的构图和遮挡。历史视频保留录制时使用的相机设置。

手腕视角使用的是更宽的镜头，但保持了其安装位置。与垂直视场角（FOV）为70°相比，110°可以覆盖相同光深和图像纵横比下大约多104%的面积。将这个相机移动到手后面可以让手掌进入前景；在移动之前，请先检查渲染出的遮挡情况。在4:3分辨率下，水平视场角约为124.6°；在正方形分辨率下，它为110°。调整现有图像的大小不会改变其视场角。

RoboDojo的X5使用了一个独立的相机支架，上面安装了一个倾斜的D435相机，而不是这里使用的Panda手框架。它的安装变换无法直接复制：请参见[X5相机声明](https://huggingface.co/datasets/RoboDojo-Benchmark/RoboDojo/blob/main/Assets/Robots/x5/robot_config.yml)、[安装几何形状](https://huggingface.co/datasets/RoboDojo-Benchmark/RoboDojo/blob/main/Assets/Robots/x5/X5A.urdf)以及[光学设置](https://github.com/RoboDojo-Benchmark/RoboDojo/blob/f57e1633ffed59761bc8e568cfe7530c4b33381c/env_cfg/camera/template.py)。

新捕获继承了共享的校准。现有的训练图像和固定版本的评估配置保持其原始校准；在评估现有检查点时，请使用匹配的相机设置。

## 渲染与 HDR

来源：`rbench/configs/rendering.yaml`。使用位置：`env/scene/scene_manager.py、env/simulation.py`。

使用一盏 DomeLight 和两盏矩形补光灯，关闭导入场景的灯。HDR 是周围环境各方向的亮度和颜色数据；光源利用它照明。基础强度 1000 乘任务 lighting_scale。4K 影响环境/反射细节，不是录像分辨率。

## 公共字段

| 字段 | 公共默认值 | 含义 |
|---|---|---|
| `gpu_id` | `0` | RTX 使用 GPU 编号 |
| `hdr` | `"../../assets/shared/textures/brown_photostudio_02_4k.hdr"` | HDR 环境全景文件路径 |
| `settings` | 分组，见下表 | SDK 参数 |

## 操作区补光

`fill_lights` 中的两盏面光默认强度各为 `5000`，曝光 `1`（光源亮度乘 2），尺寸 `1.5 × 0.5 m`。相较此前 `2500`、`1.5 × 0.25 m` 的设置，照明更强且覆盖面积更大。两盏灯均位于工位上方，沿用原有位置和方向；曝光指光源曝光，不是相机曝光。任务的 `lighting_scale` 同时作用于环境光和补光。

需要调整时修改 `rbench/configs/rendering.yaml` 的 `fill_lights`；运行报告的 `lighting.fill_lights` 记录实际生效参数。

## settings 参数

| 字段 | 默认值 | 含义 |
|---|---|---|
| `enable_translucency` | `true` | 半透明 |
| `enable_reflections` | `true` | 反射 |
| `enable_global_illumination` | `true` | 全局光照 |
| `antialiasing_mode` | `"DLAA"` | 抗锯齿模式 |
| `enable_dlssg` | `null` | DLSS 帧生成，null 使用 SDK 默认 |
| `enable_dl_denoiser` | `null` | 深度学习降噪，null 使用 SDK 默认 |
| `dlss_mode` | `2` | DLSS 模式参数；最终是否启用由渲染器决定 |
| `enable_direct_lighting` | `null` | 直接光照，null 使用 SDK 默认 |
| `samples_per_pixel` | `null` | 每像素采样，null 使用 SDK 默认 |
| `enable_shadows` | `null` | 阴影，null 使用 SDK 默认 |
| `enable_ambient_occlusion` | `null` | 环境遮蔽，null 使用 SDK 默认 |
| `rendering_mode` | `"quality"` | Isaac Lab 渲染模式，当前 quality |
| `carb_settings` | `null` | 额外 Carb 设置；SDK 边界转普通字典 |

## 在任务或变体中修改

```yaml
overrides:
  rendering:
    settings:
      antialiasing_mode: DLAA
      enable_reflections: true
```

保存后使用 `--check-config` 查看最终值；仅改公共 YAML 时，任务、变体或 CLI 仍可能覆盖它。


## HDR 与最终生效值

```mermaid
flowchart LR
    A[4096×2048 HDR 全景图] --> B[DomeLight 环境光源]
    B --> C[物体照明与反射]
    D[light_scale_range] --> E[1000 × 实际采样乘数]
    E --> B
```

当前贴图名称与 RoboDojo 默认配置一致。相同贴图不保证曝光、材质或所有运行时渲染设置一致；报告中的 `render_settings_effective` 才是可取得的最终 Carb 值。null 字段让 SDK 决定，不代表已显式对齐。

例如 C-TR-01 光照乘数 0.85–1.15，对应强度 850–1150。4K 不会自动提高照度。`rendering_fast.yaml` 和 `--render-preset` 已删除，具体参数直接在 settings 修改。

## 双路 RGB-D 配置

`--camera` 同时启用主相机与腕部RGB；深度使用共享 `rbench/configs/camera.yaml` 中的 `depth` 字段。采集规格和腕部标定由共享配置统一管理；任务可显式覆盖主相机几何机位。运行与并行设置见[运行与专家](execution.md)。
