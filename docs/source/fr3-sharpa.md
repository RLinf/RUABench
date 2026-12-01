# FR3 + Sharpa Wave01 for data collection

## 给接入同学的文件索引与启动说明

本次接入见 [PR #164](https://github.com/Elessar123/RBench/pull/164)，目标分支是
`feat/Isaac`。FR3 指 Franka Research 3 七自由度机械臂，Sharpa Wave01 是
22 自由度灵巧手。以下路径均相对于仓库根目录。

| 要找的内容 | 文件位置 | 用途 |
| --- | --- | --- |
| 原有夹爪专家步骤 | `rbench/task/config/<任务 ID>/task.yaml` 的 `expert.steps` | 任务自动操作序列，与场景配置保存在同一个 YAML 中 |
| 专家执行器与技能 | `rbench/experts/sequence.py`、`rbench/experts/`、`rbench/experts/tasks/` | 执行 YAML 步骤、抓放及任务专用专家技能 |
| Sharpa 机器人定义 | `rbench/env/robots/fr3_sharpa.py` | 机械臂和手的关节、接触分组、能力声明；与 `panda.py` 同级 |
| 机器人与相机配置 | `rbench/configs/robots/fr3_sharpa.yaml`、`rbench/configs/cameras/fr3_sharpa.yaml` | Sharpa 的资产、安装位置、控制频率和腕部相机；Panda 默认使用 `rbench/configs/robot.yaml` |
| 外部控制接口 | `rbench/runtime/environment.py` 的 `RBenchEnvironment` | `reset`、`action_spec`、`step`、`chunk_step`、观测与关闭环境 |
| 底层动作与执行 | `rbench/motion/actions.py`、`rbench/motion/executor.py`、`rbench/env/robot.py` | 关节命令校验、执行和仿真机器人控制 |
| 任务环境与判定 | `rbench/task/tasks/`、`rbench/task/config/<任务 ID>/task.yaml` | 场景构建、随机化、过程状态、成功失败判定 |
| 任务 ID 对应实现 | `rbench/task/catalogue.json`、`rbench/task/registry.py` | 从任务 ID 找到实现类和配置 |
| 启动入口 | `rbench/runner.py`、`rbench/cli.py` | 解析启动参数、组合任务和机器人配置 |
| 接入检查脚本 | `scripts/run/check_fr3_sharpa.py`、`scripts/run/check_dexterous_control.py` | 检查加载、相机、关节运动和复位，不是任务专家 |

十任务复用已有任务环境，不另建十套 Sharpa 专用环境或专家程序。原有
`expert.steps` 仍供夹爪流程使用；选择 Sharpa 后由外部采集程序提供关节目标。
遥操作设备、手势映射和灵巧手数据保存格式由采集端负责，本 PR 提供仿真侧接口。

### 启动环境和检查接口

先切到 PR 分支，在仓库根目录运行；下面的 `python` 应来自已安装本项目依赖的
Python 环境。实际物理运行还需要 Isaac 运行环境、对应任务资产以及下文的
FR3/Sharpa 资产。每次运行使用新的输出目录。

先检查配置，不启动物理仿真：

```bash
python -m rbench.runner \
  --task C-TR-01 \
  --robot-config rbench/configs/robots/fr3_sharpa.yaml \
  --no-expert --no-hdf5 \
  --seed 0 --check-config
```

运行接入检查，包括有限幅度的机械臂和手指运动、相机及复位：

```bash
python -m scripts.run.check_fr3_sharpa \
  --task C-TR-01 --seed 0 --scene warehouse \
  --robot-config rbench/configs/robots/fr3_sharpa.yaml \
  --camera-config rbench/configs/cameras/fr3_sharpa.yaml \
  --device cpu --gpu-id 0 \
  --video --output outputs/sharpa-interface-check
```

这条检查命令自己发送有限的测试动作。只想加载任务并推进仿真，可用：

```bash
python -m rbench.runner \
  --task C-TR-01 \
  --robot-config rbench/configs/robots/fr3_sharpa.yaml \
  --no-expert --no-hdf5 --camera \
  --seed 0 --steps 100 --device cpu --gpu-id 0 \
  --output outputs/sharpa-scene-check
```

最后一条没有控制策略，不会自动完成任务，也不会自动连接遥操作设备。
实际采集程序应创建 `RBenchEnvironment`，在 `reset()` 后读取 `action_spec`，
按下文的 `step()` 接口持续提交外部目标；使用子进程 API 的 Python 启动文件
需要 `if __name__ == "__main__":` 保护，并在退出时调用 `env.close()`。

| 参数 | 含义 |
| --- | --- |
| `--task` | 选择共享任务；上面的 `C-TR-01` 是示例，可换成所需任务 ID |
| `--robot-config` | 选择 FR3 + Sharpa；默认配置不启动规划器 |
| `--enable-planner` | 在同一份 Sharpa 配置上启用可选 cuRobo |
| `--camera-config` | 可覆盖机器人配置指定的相机，通常无需额外指定 |
| `--no-expert` | 关闭原有夹爪专家；Sharpa 不接受显式 `--expert` |
| `--no-hdf5` | 关闭不能表示 22 个手关节的原夹爪 HDF5 记录器 |
| `--seed` / `--scene` | 随机种子 / 场景类型 |
| `--device cpu` / `--gpu-id 0` | 此示例使用 CPU 物理，渲染使用 GPU 0；仍需要可用的渲染 GPU |
| `--steps` | runner 的运行步数上限；不用于接入检查脚本 |
| `--control-hz` / `--joint-control-hz` | runner 的控制步频率 / 关节控制频率，默认分别为 20 / 200 Hz |
| `--output` | 输出目录；需要不存在或为空 |
| `--check-config` | 仅解析配置 |

需要 IK 或路径规划时，在同一条命令上加 `--enable-planner`。规划复用
`rbench/motion/robots/fr3_sharpa.yaml` 中的 cuRobo 运动学和碰撞模型。

This integration adds a robot embodiment for externally supplied arm and hand
commands. It does not add task experts, task-specific success shortcuts, a
teleoperation device driver, hand retargeting, or a dexterous dataset format.
Panda remains the default robot. Both robots use the same environment, physics
clock, action controller, task definitions, and recording/report entry points.

## Parallel robot definitions

| Layer | Panda parallel gripper | FR3 + Sharpa Wave01 |
| --- | --- | --- |
| Robot declaration | `env/robots/panda.py` | `env/robots/fr3_sharpa.py` |
| Robot configuration | `configs/robot.yaml` (default) | `configs/robots/fr3_sharpa.yaml` |
| Asset package | `assets/models/robots/panda/v1/` | `assets/models/robots/fr3_sharpa/v2/` |
| Wrist mount | Existing `configs/camera.yaml` defaults | `configs/cameras/fr3_sharpa.yaml` overlay |
| Hand command | Gripper opening in metres | 22 named joint angles in radians |

`configs/robot.yaml` remains the compatible Panda default, including the legacy
`panda_usd` field. Explicit profiles use the common `usd_path` field. Robot
capabilities live in `RobotProfile`; a non-Panda name does not automatically
select the Sharpa camera or imply an expert implementation. A robot configuration
may declare `camera_config`; explicit `--camera-config` takes precedence.

The selected v2 assembly uses the genuine FR3 arm and Wave01 hand with the
original -90-degree mount. The obsolete v1 assembly used a Panda arm; it is not
selected. The experimental coaxial v3 assembly is not the default either.

## Direct joint control: the default data-collection path

Select `rbench/configs/robots/fr3_sharpa.yaml` through `--robot-config` or the
`robot_config` argument to `resolve_episode`. Direct control is the default, with
`motion.device` set to null. The inherited default expert policy becomes
`none`; explicitly requesting `--expert` is rejected for this robot.

For the public `RBenchEnvironment` API:

- `action_mode="joint_abs"` / `"joint_delta"` commands seven arm joints.
- `action_mode="hand_abs"` / `"hand_delta"` commands all 22 hand joints.
- Joint-mode `step` / `chunk_step` also accepts `hand_positions_rad` for combined
  arm/hand control, with optional `hand_joint_names` to specify the order.
- Read `action_spec` for dimensions, joint order, limits, and units. Invalid or
  nonfinite targets are rejected before any part of the action batch is queued.

For example, after creating and resetting a joint-mode environment:

```python
env.step({
    "values": arm_targets,             # [num_envs, 7], radians
    "hand_positions_rad": hand_targets, # [num_envs, 22], radians
})
```

The caller supplies these targets, for example from a separately implemented
teleoperation or retargeting system. They are not generated by benchmark experts.
The existing fixed control period and simulation clock remain authoritative.

Observed hand contacts expose real link and anatomical-group names. Multi-group
contact engagement is evidence of contact, not a force-closure guarantee or task
success. Task-side release/support checks remain separate. Panda retains its
original two-finger observation fields and gripper-width action API.

## Optional IK and arm path planning

`motion/robots/fr3_sharpa.yaml` is a **kinematic/collision model**, not a task
policy. It contains joint frames, limits, and collision spheres for cuRobo.
The default data-collection profile does not select this file.

To use cuRobo IK or arm path planning, keep `configs/robots/fr3_sharpa.yaml` and pass
`--enable-planner` on the CLI or `enable_planner=True` to `resolve_episode`. Install
the optional planner runtime and generated URDF. During a planned arm path, the
22 measured hand joints stay fixed. A changed hand configuration requires a new plan.

Panda continues to use cuRobo's existing `franka.yml`; it does not need a duplicate
copy of that vendor model in this repository. The custom FR3/Wave01 collision
spheres are approximations, with sampled fit metrics in
`scripts/build_assets/fr3_sharpa_sphere_fit.json`.

## Assets and engineering probes

Robot USDs and source licenses remain external assets. The acquisition tools pin
and verify the genuine FR3 source and official Sharpa source; they do not download
all task objects or replace missing geometry with substitute models.

```bash
python -m scripts.build_assets.fetch_fr3_sharpa \
  --destination assets/models/robots/fr3_sharpa/v2
python -m scripts.build_assets.compose_fr3_sharpa \
  --asset-directory assets/models/robots/fr3_sharpa/v2
```

For optional planning only:

```bash
python -m scripts.build_assets.build_fr3_sharpa_planner \
  --asset-directory assets/models/robots/fr3_sharpa/v2 --urdf-only
```

Three bounded engineering probes are retained:

- `scripts.run.check_fr3_sharpa`: configuration, arm/hand motion, camera, and reset.
- `scripts.run.check_dexterous_control`: measured independent joint tracking.
- `scripts.run.check_dexterous_grasp`: a prepared contact/lift/release fixture;
  its diagnostic FK uses the generated URDF, without automatic task planning.

Task-specific demonstration sequences and experimental pickup scripts are not
part of the integration. A passing engineering probe does not establish success
on all tasks or seeds. Historical ten-task demonstrations are separate evidence,
not a new expert implementation or validation of this rebased source.

## Recording boundary

Reports and observations identify the actual robot, arm joints, hand joints,
units, and contacts. The existing `rbench.expert.hdf5.v1` format stores seven arm
joints plus one gripper width; it cannot represent this hand. The integration
rejects using that format for Sharpa instead of silently losing hand coordinates.
Use `--no-hdf5` for current engineering runs. A collection application must provide
its own agreed recorder/schema; this PR does not claim a completed collection
pipeline.

Validation distinguishes software/API checks, installed asset checks, bounded
native probes, and complete task episodes. Source-task thresholds, geometry,
randomization, and timing are not changed to make the new robot pass.
