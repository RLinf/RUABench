# 运行、专家与调试

## 当前统一入口与离线采集（2026-11-15）

单环境与同实例多环境使用 \`RBenchEnvironment\`；下文带有旧提交号的并行表格是历史测量，不能解释为本发布版重新通过。最新离线结果见 [46项离线复验报告](../../reports/pr71-offline-expert-review-20261115.html)。

正式离线采集复用现有入口，例如：

\`\`\`bash
python -m scripts.run.collect_hdf5 \
  --task F-DEV-01 --scene home --seed 0 \
  --planner-python /path/to/planner/python \
  --output /path/to/dataset
\`\`\`

每个回合写入 \`<output>/<task>/<scene>/episode_<序号>_seed_<种子>/\`，包含 \`trajectory.hdf5\`、双视角视频、最终结果与日志。同一根目录再次采集会保留旧回合、分配新序号。成功、任务失败、专家失败和采集完整是不同字段。

当前统一采集已验证单环境、每进程一个seed；上游保留会话连续采多个seed的路径仍未完成接入。不要将多个独立单seed回合称为同一SDK会话复用已经通过。

默认首次观测等待300秒、关闭等待30秒。采集启动期限传入渲染器，以同一绝对起点检查；首帧就绪仅证明收到有效图像，不代表规划器就绪或任务成功。普通非采集入口沿用自己的首次渲染等待规则。

初始化和reset执行任务配置的初态静置（本批为1秒／200步），不推进任务过程模型或回合时钟。静置时暂停传送带，完成后恢复；部分reset保留未选环境物理状态。多环境行为仍须独立回归。

本轮46项离线结果使用原画质和默认RGB采集，没有启用深度；不能代替双路RGB-D实时验收。HDF5与视频验证范围、源码／原生模块／资产锁指纹和失败原因均记录在配套JSON。


## 当前统一入口与离线采集（2026-11-15）

单环境与同实例多环境使用 \`RBenchEnvironment\`；下文带有旧提交号的并行表格是历史测量，不能解释为本发布版重新通过。最新离线结果见 [46项离线复验报告](../../reports/pr71-offline-expert-review-20261115.html)。

正式离线采集复用现有入口，例如：

\`\`\`bash
python -m scripts.run.collect_hdf5 \
  --task F-DEV-01 --scene home --seed 0 \
  --planner-python /path/to/planner/python \
  --output /path/to/dataset
\`\`\`

每个回合写入 \`<output>/<task>/<scene>/episode_<序号>_seed_<种子>/\`，包含 \`trajectory.hdf5\`、双视角视频、最终结果与日志。同一根目录再次采集会保留旧回合、分配新序号。成功、任务失败、专家失败和采集完整是不同字段。

当前统一采集已验证单环境、每进程一个seed；上游保留会话连续采多个seed的路径仍未完成接入。不要将多个独立单seed回合称为同一SDK会话复用已经通过。

默认首次观测等待300秒、关闭等待30秒。采集启动期限传入渲染器，以同一绝对起点检查；首帧就绪仅证明收到有效图像，不代表规划器就绪或任务成功。普通非采集入口沿用自己的首次渲染等待规则。

初始化和reset执行任务配置的初态静置（本批为1秒／200步），不推进任务过程模型或回合时钟。静置时暂停传送带，完成后恢复；部分reset保留未选环境物理状态。多环境行为仍须独立回归。

本轮46项离线结果使用原画质和默认RGB采集，没有启用深度；不能代替双路RGB-D实时验收。HDF5与视频验证范围、源码／原生模块／资产锁指纹和失败原因均记录在配套JSON。


## 物理仿真

来源：`rbench/configs/simulation.yaml`。使用位置：`env/simulation.py、env/world.py`。

默认 200 Hz CPU 物理。GPU 容量字段传给 PhysX SDK，存在于配置不代表当前启用了完整 GPU 物理；本项目当前没有完整 GPU 物理验收。

## 公共字段

| 字段 | 公共默认值 | 含义 |
|---|---|---|
| `device` | `"cpu"` | PhysX 与状态张量设备；默认 CPU，RTX/规划 GPU 另设 |
| `physics_hz` | `200` | 物理频率 Hz，dt=1/频率 |
| `contact_sensor` | `false` | 接触传感器；当前专家任务需要开启 |
| `profile_timing` | `false` | 记录各阶段耗时 |
| `physx` | 分组，见下表 | SDK 参数 |

## physx 参数

| 字段 | 默认值 | 含义 |
|---|---|---|
| `solver_type` | `1` | PhysX 求解器类型：1 对应 TGS |
| `min_position_iteration_count` | `1` | 位置求解最小迭代数 |
| `max_position_iteration_count` | `255` | 位置求解最大迭代数 |
| `min_velocity_iteration_count` | `0` | 速度求解最小迭代数 |
| `max_velocity_iteration_count` | `255` | 速度求解最大迭代数 |
| `enable_ccd` | `false` | 连续碰撞检测 |
| `enable_stabilization` | `false` | PhysX 稳定化 |
| `enable_enhanced_determinism` | `false` | 增强确定性选项 |
| `bounce_threshold_velocity` | `0.5` | 弹跳判定速度阈值 m/s |
| `friction_offset_threshold` | `0.04` | 摩擦约束距离阈值 m |
| `friction_correlation_distance` | `0.025` | 摩擦关联距离 m |
| `gpu_max_rigid_contact_count` | `8388608` | PhysX GPU 缓冲容量/分区限制，直接交给 SDK；单位按对应 SDK 字段定义 |
| `gpu_max_rigid_patch_count` | `163840` | PhysX GPU 缓冲容量/分区限制，直接交给 SDK；单位按对应 SDK 字段定义 |
| `gpu_found_lost_pairs_capacity` | `2097152` | PhysX GPU 缓冲容量/分区限制，直接交给 SDK；单位按对应 SDK 字段定义 |
| `gpu_found_lost_aggregate_pairs_capacity` | `33554432` | PhysX GPU 缓冲容量/分区限制，直接交给 SDK；单位按对应 SDK 字段定义 |
| `gpu_total_aggregate_pairs_capacity` | `2097152` | PhysX GPU 缓冲容量/分区限制，直接交给 SDK；单位按对应 SDK 字段定义 |
| `gpu_collision_stack_size` | `100000000` | PhysX GPU 缓冲容量/分区限制，直接交给 SDK；单位按对应 SDK 字段定义 |
| `gpu_heap_capacity` | `67108864` | PhysX GPU 缓冲容量/分区限制，直接交给 SDK；单位按对应 SDK 字段定义 |
| `gpu_temp_buffer_capacity` | `16777216` | PhysX GPU 缓冲容量/分区限制，直接交给 SDK；单位按对应 SDK 字段定义 |
| `gpu_max_num_partitions` | `8` | PhysX GPU 缓冲容量/分区限制，直接交给 SDK；单位按对应 SDK 字段定义 |
| `gpu_max_soft_body_contacts` | `1048576` | PhysX GPU 缓冲容量/分区限制，直接交给 SDK；单位按对应 SDK 字段定义 |
| `gpu_max_particle_contacts` | `1048576` | PhysX GPU 缓冲容量/分区限制，直接交给 SDK；单位按对应 SDK 字段定义 |

## 在任务或变体中修改

```yaml
overrides:
  simulation:
    contact_sensor: true
    profile_timing: true
```

保存后使用 `--check-config` 查看最终值；仅改公共 YAML 时，任务、变体或 CLI 仍可能覆盖它。


## 机器人与规划

来源：`rbench/configs/robot.yaml`。使用位置：`env/robot.py、motion/curobo.py、motion/executor.py`。

当前只适配单 Panda。公共基座位置是 [-0.56,0,0.852] m；warehouse 最终位置由工作区配置参与装配，应查看 resolved.yaml 和 entity_specs。换机器人不能只替换 USD 路径。

## 公共字段

| 字段 | 公共默认值 | 含义 |
|---|---|---|
| `panda_usd` | `"../../assets/models/robots/panda/v1/panda_instanceable.usd"` | Panda USD 入口，需全部引用依赖 |
| `position_m` | `[-0.56, 0.0, 0.852]` | 机器人基座世界坐标 m；工作区可能重设最终位置 |
| `gripper_mode` | `"binary"` | 夹爪命令解释方式 |
| `gripper_step_m` | `0.004` | 增量夹爪步长 m |
| `joint_control_hz` | `200` | 关节位置目标更新频率 Hz |
| `motion` | `{}` | 运动参数分组，由 curobo.yaml 补默认值 |

## 在任务或变体中修改

```yaml
overrides:
  robot:
    motion:
      trajectory_iterations: 100
```

保存后使用 `--check-config` 查看最终值；仅改公共 YAML 时，任务、变体或 CLI 仍可能覆盖它。

## motion 默认值

`rbench/configs/curobo.yaml` 在入口合入 robot.motion，不是第八组对象配置。

| 字段 | 默认值 | 含义 |
|---|---|---|
| `python` | `null` | 独立 cuRobo 解释器；null 使用当前解释器 |
| `cache_dir` | `null` | 规划缓存目录；原生运行时检查可写 |
| `device` | `"cuda:0"` | cuRobo 规划张量设备；不改变 PhysX 的 CPU 设备 |
| `interpolation_dt_s` | `0.02` | 轨迹插值周期 s |
| `ik_seeds` | `12` | IK 种子数量 |
| `trajectory_seeds` | `2` | 轨迹优化种子数量 |
| `trajectory_iterations` | `100` | 轨迹优化迭代数 |
| `max_attempts` | `2` | 规划尝试上限 |
| `startup_timeout_s` | `600.0` | 规划进程启动超时 s |
| `goal_timeout_s` | `10.0` | 每个阶段的仿真时间限制：从提交开始规划，从轨迹接受（包括跟踪/稳定过程）开始执行，或从提交开始抓取。规划时间不会消耗执行预算。任务和技能时钟保持不变。 |
| `max_start_error_rad` | `0.05` | 返回轨迹起点与实测关节位置允许误差 rad |
| `settle_error_rad` | `0.005` | 完成判定关节误差 rad |
| `gripper_settle_s` | `0.35` | 夹爪稳定等待 s |
| `attachment_spheres` | `256` | 持物碰撞包络球数量 |


## 回合运行

来源：`rbench/configs/runtime.yaml`。使用位置：`runtime/config.py`、`runtime/environment.py`、`runtime/parallel.py`。

频率由最终配置派生为调度间隔。physics_hz 必须可被 camera/control 频率整除；max_env_steps 计算实际物理推进次数，推理与等待期间环境照常推进。详见时间章节。

## 公共字段

| 字段 | 公共默认值 | 含义 |
|---|---|---|
| `output` | `null` | 输出目录；null 时派生为 outputs/任务编号小写 |
| `seed` | `0` | 回合种子，非负整数 |
| `num_envs` | `1` | 每个设备组内的环境数；大于 1 时使用并行运行器 |
| `seeds` | `null` | 为空时从 seed 派生；显式列表长度须等于 num_envs |
| `parallel_physics_threads` | CPU 物理 `8`；GPU 物理 `2` | 并行 PhysX CPU 工作线程 数，可显式覆盖 |
| `parallel_planners` | `4` | 完整专家规划进程上限；实际取环境数与该值较小者 |
| `control_hz` | `20` | 动作接口周期及 realtime 节拍 Hz；不等于模型推理速度 |
| `max_lag_s` | `0.25` | 仿真时钟滞后告警线，秒 |
| `max_image_age_s` | `null` | 待图告警线，单位墙钟秒。为空时按 `max_lag_s / time_scale` 缩放，缩放值上限为 30 秒 |
| `realtime_overrun_grace_s` | `0.25` | 连续超线宽限，单位秒。告警线加宽限得到硬门限。用旧门限并设置为 0 可复现旧的严格判定 |
| `max_env_steps` | `60000` | 任务环境步数上限；500 Hz 下为 120 秒 |
| `mode` | `"offline"` | offline 或 realtime |
| `time_scale` | `1.0` | `realtime` 模式下的仿真速度 `ρ ∈ (0, 1]`（`--time-scale`）；`offline` 下须保持 `1.0`，详见[时间流速难度](../guides/difficulty.md) |
| `finish_expert_after_success` | `false` | 单环境专家运行专用。允许延后结算的任务可在专家结束时复核成功状态。本文所列六项评分任务在原生终态步结算。 |

## 在任务或变体中修改

```yaml
overrides:
  runtime:
    seed: 1
    max_env_steps: 15000
    mode: offline
```

保存后使用 `--check-config` 查看最终值；仅改公共 YAML 时，任务、变体或 CLI 仍可能覆盖它。

## 并行运行：已验证的推荐配置

下面是 2026-10-26 在指定服务器和负载下已验证的配置，作为调参起点；未做全参数搜索，不称为全局最优。运行代码版本为 `76fae9dde3dd200670f14e72f31759aace46e5f0`。本节只说明已有参数，不引入自动资源调度。当前并行运行器要求 `mode: realtime` 且开启 RGB 相机；不能只增加公共默认配置的环境数，却保留 `mode: offline` 或关闭相机。

| 条件 | 本次实测配置 |
|---|---|
| 硬件与 CPU 预算 | 两张 NVML 显示为 NVIDIA RPBZZZ6 的 GPU；当前容器 CPU 配额为 40 核等效时间，不能把可见逻辑 CPU 数当作可用配额 |
| 并行规模 | 一个共享物理实例、8 个环境，种子 0–7 |
| 设备分工 | CPU PhysX；GPU0 渲染外部和腕部图像；GPU1 运行 cuRobo 规划或 IK |
| 频率 | 物理与关节控制 250 Hz；动作与相机 25 Hz |
| 图像 | 外部＋腕部 RGB-D，均为 640×480；深度单位米 |
| 录像 | 16 路 RGB MP4；深度实际采集，不是另录 16 路深度视频 |
| CPU 相关参数 | `parallel_physics_threads=8`，部署环境 `RBENCH_CPU_THREADS=8` |
| 专家规划 | 上限 `parallel_planners=4`，实际 4 个共享规划进程 |
| 调试记录 | 验证时开启 `RBENCH_PLANNER_TRACE=1` 与 `RBENCH_VIDEO_RECOVERY=1`；两者不是普通运行默认开启项 |

120 秒反复完整 `C-TR-01` 专家任务完成 40 回合，其中 28 成功、12 规划失败，另 8 回合截止未完成。仿真 120.000 秒对应墙钟 119.986593 秒；包括五次重置，最大实时落后 159.86 ms。16 路录像均完整解码。这个结果证明指定负载下的运行和录像能力，不代表任务全部成功或真实 VLA/WAM 端到端验收。

运行窗口 GPU0/GPU1 显存峰值为 8523/5505 MiB。当前配方已经使用两张卡；不能据此推断单卡能承载同等负载，或两张卡可以直接把环境数翻倍。

## 当前的进程和线程分别有多少

以下统计针对 `ParallelRun` 路径。普通 `num_envs=1` 命令走单环境运行器，不能直接套用这张表。定义每组环境数为 N、相机视角数为 V、共享规划上限为 P。

| 常驻业务进程 | 完整专家路径：N=8、V=2、P=4 | 四接口预设策略路径：N=8、V=2 | 工作与设备 |
|---|---:|---:|---|
| 主仿真进程 | 1 | 1 | 一个物理实例推进全部环境，管理任务和动作执行；本次为 CPU 物理 |
| 独立渲染进程 | 1 | 1 | 一个可视副本批量采集两视角 RGB-D；GPU0 |
| 批量录像管理进程 | 1 | 1 | 接收整批 RGBA，调度各路写入；CPU |
| cuRobo 完整规划进程 | `min(N,P)=4` | 0 | 为专家环境共享规划池；GPU1 |
| 策略适配进程 | 0 | 1 | 管理每环境策略调用；本轮只运行预设动作，不是真实模型推理服务 |
| 独立 IK 进程 | 0 | 8 | 配置了 `robot.motion.device` 时，每个环境启动一个；GPU1 |
| FFmpeg 编码子进程 | `N×V=16` | `N×V=16` | 每路 RGB 视频一个 H.264 编码子进程；CPU |
| 业务 Python 进程小计 | 7 | 12 | 不包含下面的 FFmpeg，也不包含 Python 辅助进程 |
| 加上 FFmpeg 的业务进程合计 | 23 | 28 | 不含 `multiprocessing.resource_tracker`、shell、驱动服务和启动时编译工具 |

专家路径的“4 个规划进程”与策略路径的“8 个 IK 进程”是两种运行方式，不能相加成该专家测试有 12 个求解进程。当前策略路径会预热 IK 进程；只执行 joint 动作的阶段不提交 IK 请求，但这些已启动进程仍然保留。只有未配置 IK 设备的 joint 路径才不启动这批进程；这不是本次四接口测试的配置。

线程与进程也应分开理解：

| 线程或线程池 | 本次设置／实现 | 说明 |
|---|---|---|
| PhysX CPU 工作线程 | 8 | `parallel_physics_threads`；GPU 物理路径的公共默认为 2，均可显式覆盖 |
| 主仿真 Torch 算子内部线程 | 实测 8 | `RBENCH_CPU_THREADS` 在启动时限制已有 Torch 池；不等于整个应用只有 8 个线程 |
| SDK、BLAS 等部署预算 | 每个继承环境的应用设置为 8 | `OMP_NUM_THREADS`、`MKL_NUM_THREADS`、`OPENBLAS_NUM_THREADS`、`NUMEXPR_NUM_THREADS`、`PXR_WORK_THREAD_LIMIT`；不是所有进程共享的总预算 |
| 专家规划进程 的 Torch | 每个进程的算子内部和算子间线程数均为 1 | 并行完整规划进程 显式设置；OMP/MKL/OpenBLAS 也覆盖为 1，四个规划进程 分别拥有自己的预算 |
| IK 工作进程 | 继承部署环境 | IK 初始化路径不经过完整规划进程 的“强制 1 线程”分支，不能把上行设置套用于 IK |
| 图像读回复制池 | 每个渲染进程最多 4 个工作线程 | 固定类默认值，不随环境数自动调整 |
| 规划进程通信 | 主进程中每个求解传输对象 2 个 I/O 线程 | 完整专家池为 4×2=8；8 个独立 IK 对应 8×2=16 |
| 事件日志写入 | 每环境 1 个写入线程 | 8 环境共 8 个，属于主进程，不是另起 8 个进程 |
| 视频写入 | 每路视频 1 个写入线程 | 本次录像进程内共 16 个写入线程，后面再调用 16 个 FFmpeg 子进程 |
| FFmpeg 编码 | 本次每路显式指定 4 个编码线程 | 验证时 recovery 开关为 1，值为 `min(4, RBENCH_CPU_THREADS)`；未开启时没有这项显式线程参数，由编码器决定 |
| 资源采样 | 开启 `--profile-timing` 时 1 个线程 | 另有 SDK、驱动和队列辅助线程，因此上述表不能当作系统总线程数 |

渲染使用 3 个有界批缓冲槽，录像使用 4 个批缓冲槽；每槽包含整批环境和视角，不是只能容纳 3/4 个环境。环境数与视角增加时，每槽数据量也随之增加。

16 路视频的 4 线程设置合计为 64 个编码线程预算，并不表示独占 64 个 CPU 核。不同线程的工作量、等待和活跃时间不同；实际 CPU 占用、系统线程数和配额限制应另外观测。

## 一般配置方法

将运行和设备配置放在实验目录，任务目录不需要为环境数或线程数新增变体。下面的独立 YAML 是运行器配置文件，不是任务声明的顶层字段。

实验目录的 `runtime.yaml`：

```{code-block} yaml
num_envs: 8
seeds: [0, 1, 2, 3, 4, 5, 6, 7]
mode: realtime
control_hz: 20
parallel_physics_threads: 8
parallel_planners: 4
max_lag_s: 0.25
```

实验目录的 `devices.yaml`：

```{code-block} yaml
devices:
  env: cpu
  render: [0]
  model: [1]
```

GPU 编号采用调用者的 `CUDA_VISIBLE_DEVICES` 可见顺序。子进程内部的 `cuda:0` 可能是屏蔽后的 GPU1，设备报告中的 PCI/UUID 才能核实实际物理卡。不要只凭日志中的 `cuda:0` 推断两个角色落在同一卡上。

部署环境的线程设置可以在启动脚本中指定：

```bash
export RBENCH_CPU_THREADS=8
export OMP_NUM_THREADS=8
export OPENBLAS_NUM_THREADS=8
export MKL_NUM_THREADS=8
export NUMEXPR_NUM_THREADS=8
export PXR_WORK_THREAD_LIMIT=8
```

使用已经安装好 Isaac 和项目依赖的运行环境，执行：

```bash
python -m rbench.runner --task C-TR-01 --expert --camera \
  --runtime-config /path/to/experiment/runtime.yaml \
  --device-config /path/to/experiment/devices.yaml \
  --planner-python /path/to/planner-venv/bin/python \
  --planner-cache /path/to/experiment/planner-cache \
  --width 640 --height 480 \
  --profile-timing --output /path/to/experiment/episode
```

外部RGB、腕部RGB-D与相机快照示例见[相机与录制](capture.md#双路-rgb-d-配置)。

若需要复现本轮验证的诊断和编码设置，再显式开启：

```bash
export RBENCH_PLANNER_TRACE=1
export RBENCH_VIDEO_RECOVERY=1
```

`RBENCH_PLANNER_TRACE` 保存规划传输诊断；`RBENCH_VIDEO_RECOVERY` 使用可恢复分片 MP4 并在该分支指定编码线程数。两者都不是环境数调度器；本节没有改变其公共默认值。

先在同一条命令上追加 `--check-config`，检查环境数、种子、设备、频率、相机开关和线程字段，再正式运行。它只解析配置，不预热 GPU、不执行任务，也不能证明运行性能。正式输出的 `resolved.yaml`、`result.json`、`device_roles`、`parallel_physics_threads_actual` 和 `torch_threads_actual` 应与请求值对照。

## 调整环境数和设备时怎么选参数

| 需要调整的内容 | 当前配置方式 | 验证记录的适用范围 |
|---|---|---|
| 环境数 | 修改 `runtime.yaml` 的 `num_envs`；同时给出相同长度的 seeds，或让运行器从 seed 派生 | 8 是已验证规模，不是代码强制上限 |
| 专家规划数量 | `parallel_planners` 是上限，实际为 `min(num_envs, parallel_planners)` | 上限 4 时，2/4/8 环境分别为 2/4/4 个规划进程；16 环境仍最多 4 个 |
| CPU 物理线程 | `parallel_physics_threads` 或 `--parallel-physics-threads` | 最小允许 2；不会按照环境数或 CPU 配额自动选择 |
| SDK／Torch 部署预算 | 启动前设置 `RBENCH_CPU_THREADS` 和相关环境变量 | 每个进程各自继承；进程增加后不能只看单个 8 线程设置 |
| 单 GPU | 将 `model` 和 `render` 都设为 `[0]` | 运行配置可表达，渲染与规划争用性能尚未在本轮验证 |
| 更少环境 | 先用 2 或 4 环境，保持相同频率和图像规格；规划池自动减少到对应数量 | 可复用既有小规模结果作为起点，不代表每台机器最优 |
| 更多环境／多组 | 显式指定设备组、每组环境数和 CPU 预算 | 不会超过 8 就自动拆组；16/32 环境及其完整任务未验证 |

如果机器的实际 CPU 配额低于本次服务器，先减少环境数，再显式选择较小的 CPU/PhysX 线程预算并测试。不要将 `os.cpu_count()` 或 CPU affinity 数量直接当作容器可用核数，也不要将录像进程、规划进程都各自配置成占满全部 CPU。

已有设备组配置可以表达两组分别在两张卡上运行：

```{code-block} yaml
devices:
  env: cpu
  render: [0, 1]
  model: [0, 1]
groups: 2
```

这里每组内渲染与规划共卡，和本次“GPU0 渲染、GPU1 规划”的单组双卡配方不同，尚未验证同等性能。现有启动器 `scripts.run.probe_parallel` 支持 `--prepare` 生成计划、`--run-groups` 启动所有组；普通 runner 默认只运行 `--device-group 0`，显式选择其他组不会自动启动其余组。

**`num_envs` 是每组环境数。** 每组 8 个、两组运行，总计 16 环境；配置 `num_envs: 16` 加两组则是总计 32 环境，不是把总共 16 个平分。每组拥有独立的 SimulationContext、渲染器和规划池；组间没有物理共享或统一控制屏障。准备计划通过也不等于多卡运行已通过。

## 配置检查与复现记录

建议保存：最终合并配置、源码版本、实际设备 PCI/UUID、进程与线程参数、任务和种子、图像规格、录像开关、成功与失败回合、墙钟与仿真时间及最大落后。实时容量、正式任务成功率和真实模型推理分别统计。

源码对应位置：`rbench/configs/runtime.yaml`、`rbench/configs/devices.yaml`、`rbench/runtime/parallel.py`、`rbench/motion/curobo.py`、`rbench/env/camera.py`、`rbench/recording/writers.py`、`scripts/run/probe_parallel.py`。

原始配置和验证结果位于本地证据目录 `TiPlus7100/RBench-artifacts/parallel-cleanup-20261026`。120 秒反复回合由仓库外驱动调度；单独设置 `max_sim_time_s: 120` 不会让生产运行器自动重置并重复任务。生产运行器仍是每环境单回合生命周期。

## 顺序VLA运行

政策循环为：观察、推断、执行块中的每一个动作，然后再次观察。每个环境中只有一个请求正在处理。在执行期间不会开始下一个块的推断。完成后，运行时会等待一个在完成时刻或之后捕获的相机帧，并在合适的控制边界提交下一个观测结果。推断、渲染和IK准备期间物理模拟继续进行。当动作缓冲区为空时，机器人会保持其最后一个目标。

以物理 500 Hz、控制 20 Hz 为例，每个动作持续 25 个环境步；50 个动作的一块共执行 1,250 步。动作前或动作间的等待也消耗环境步数预算。动作区间按固定时长结束，不额外等待关节稳定；任务成功、失败或预算耗尽均可中断动作块。IK 可提前准备当前块内的动作，但不会触发下一次策略预测。

`--steps N` 精确覆盖最终环境步预算。无论是串行还是并行循环都使用该整数。`max_sim_time_s` 是通过 `max_env_steps / physics_hz` 计算得出的，用于过程模型和报告。尽管以秒为单位的遗留 YAML 预算仍然被接受，但配置层中最后提供预算的那一层获胜。同一配置层中的两个预算字段必须一致。任务特定的截止日期和成功条件仍适用于整个 episode 预算内。

## 模型输入和输出

单环境也使用 `--policy-factory your_module:build_policy --mode realtime --camera`（在 `--mode realtime` 下可配合 `--time-scale` 评测不同时间流速档位；已启用离线同步块的 VLA 工厂也支持 `--mode offline`）。创建策略的函数在智能体进程中导入，每个环境调用一次并传入环境索引，返回可调用的策略适配器。回合和观测标识由调度器填写，模型不生成这些标识。工作进程启动上限为30秒，模型初始化须在此时间内完成；这与回合步数预算分开计算。

模型适配器可以使用：

```python
from rbench.runtime.vla import VLAAdapter


def build_policy(env_index):
    model = load_your_model()  # Your model implements predict(observation).
    return VLAAdapter(model, action_kind="joint_abs")
```

`predict()` 接收 `instruction`、`main_rgb`、`wrist_rgb`、`robot_state`、`joint_positions_rad`、`state_sim_time_s` 和 `image_sim_time_s`。图像为 RGB 数组。由于相机和控制速率可能不同，图像和机器人状态的时间戳保持分离。这个适配器的观察结果中不包括场景的真实信息。

模型返回一个有限数组`[H, D]`，行数为1至256。对于`joint_abs`，每一行包含按指定关节顺序提供的关节目标，后面跟着抓手宽度（Panda：8列）。对于`ee_abs`，每一行是机器人基座的XYZ坐标、四元数WXYZ以及夹爪宽度（8列）。模型特定的图像处理、归一化以及将delta预测转换为这种绝对动作约定属于`predict()`函数。EE动作还需要配置好的IK设备和求解器。每行会自动接收配置的控制持续时间。数组中不需要指定ID。

所有任务都支持策略显式结束动作输入。顺序策略或 `VLAAdapter` 包装的 `predict()` 可以返回 `{"finish": True}`，手动 SDK 调用 `env.finish()` 取得与 `step()` 相同结构的终态返回值，交互式智能体使用 `finish`。普通动作块执行完毕后仍可发送下一块。显式结束后，机器人保持当前姿态和夹爪状态，环境继续仿真和判定。预算最后一步仍会进行任务判定。如果任务仍在运行，则结算为 `task_step_budget_exhausted`，保留最后一步的部分分。

对于临时通用VLA预算：

```bash
python -m rbench run --task R-ELECTRORECOVERY-01   --policy-factory your_module:build_policy --mode realtime --camera   --steps 400000 --output outputs/vla-electrorecovery
```

在500赫兹下，这允许800秒，包括推理时间和缓冲区间隔。这是一个提议的评估预算，而不是声称所有任务或VLA策略都在此预算内成功。现有的任务预算被转换为步骤，但其持续时间没有改变。参见[历史专家验证记录](../development/expert-step-budget.md)。


## PR71 整合候选的保留配置

统一环境与原生状态读取、数组网格通路和可选渲染提交相位仍保留。
默认不启用低SPP或降低求解批次。原PR的实现与测试证据见 docs/reports/pr71-sdk-render-integration-20261113.html 和 docs/reports/pr71-four-environment-20261113.html；历史结果不作为当前全量验收。
