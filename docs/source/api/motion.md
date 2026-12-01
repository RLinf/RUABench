# 运动目标与执行反馈

目标数据在 `rbench/motion/types.py`，执行器在 `rbench/motion/executor.py`；规划进程与SDK边界见 `rbench/motion/` 的当前实现。

## 目标与轨迹

```{literalinclude} ../../../rbench/motion/types.py
:language: python
:pyobject: EEGoal
```

`Pose(position_m, orientation_wxyz=(1,0,0,0))`、`JointGoal(robot_id, joint_names, positions_rad)` 和 `GripperGoal(robot_id, width_m)` 同样定义于该模块。`EEGoal` 的单位、时序和速度缩放由构造校验约束；`arrival_time_s` 属于执行器提交参数，不是额外的目标类型。


| 数据 | 单位及顺序 | 当前行为 / 失败 |
|---|---|---|
| Pose | 世界 xyz m，单位 wxyz 四元数 | 非有限坐标或非单位朝向拒绝 |
| EEGoal | 世界系工具链接绝对位姿 | 默认工具帧由机器人提供，cuRobo 的 `plan_pose` 接口 |
| JointGoal | 关节名称与 rad 一一对应 | 名称重排后规划；缺失、重复、越限拒绝；没有 direct 模式 |
| GripperGoal | 双指总开度 m | 独立夹爪执行，不规划机械臂轨迹 |
| JointTrajectory | 时间从 0 开始严格递增，s；每点按 joint_names 的 rad | 规划结果/内部执行数据，不是第三种专家控制目标 |

`linear_axis` 可为 `x`、`y`、`z`，表示机器人基座坐标系中的运动轴。cuRobo 收到相应的笛卡尔路径条件，请求保持其余平移轴和工具朝向；默认 `None` 不附加该条件。省略工具帧时也保留此条件。每次规划结束或失败后恢复普通路径条件。它不代替碰撞检查。

当前原生机器人仍为单 Panda；接口中的 robot_id 不代表已经验证其他型号或双臂。工具帧、夹爪映射和关节顺序由 RobotManager 提供。

```mermaid
flowchart LR
    EE[EEGoal 世界位姿] --> P[cuRobo plan_pose]
    Q[JointGoal 命名关节] --> C[cuRobo plan_cspace]
    P --> T[JointTrajectory]
    C --> T
    T --> E[位置目标执行器]
    G[GripperGoal] --> E
    E --> S[Isaac 物理步进]
```

## 运动执行接口（`MotionExecutor`）

```python
def submit(self, goal: MotionGoal, state, *, contacts=(), held=None, arrival_time_s=None): ...
def update(self, state): ...
def cancel(self, *, reason=None): ...
def feedback(self, state): ...
def set_gripper(self, width_m): ...
def statistics(self): ...
def close(self): ...
```

| 接口 | 谁调用、输入输出 | 状态、等待和失败 |
|---|---|---|
| `submit` | 运行层提交目标、当前真值、contacts、held | 校验后投递规划；不等待规划完成，不调用物理 step；busy/目标非法报错 |
| `update` | 运行层每步传入新真值 | 轮询结果、检查过期起点、执行当前时间的目标；规划失败通过反馈返回 |
| `feedback` | 专家 step 前查询 | MotionFeedback，命令 ID/状态/到达/接触；不推进 |
| `cancel` | 替换或中止目标 | 取消规划与轨迹，保持实测位置；微小实测越界按限位夹紧保持命令；不等同于退出任务 |
| `set_gripper` | Decision 带开度更新时 | 通过机器人设置夹爪；供活动轨迹期间更新 |
| `statistics` | 运行报告 | 规划/执行统计的公开映射 |
| `close` | 运行资源作用域 | 保持命令失败时仍关闭规划器/子进程；关闭错误向上报告 |

```python
from rbench.motion.types import EEGoal, Pose

goal = EEGoal('panda', Pose((0.1, -0.2, 1.1)))
motion.submit(goal, state, contacts=(), held=None)
feedback = motion.feedback(state)
motion.cancel(reason='operator_cancel')
```

这是接口示例，目标朝向和位置需针对实际工作区确认。持物或接触操作必须显式提供相关信息，不能复制空 contacts 到所有任务。

## 运动反馈（`MotionFeedback`）

字段：`command_id, status, error, planning_horizon_s, obstacle_horizon_s, trajectory_finished, contact_arrived, contact_tops, matches_phase`。状态包括 idle、planning、executing、gripping、succeeded、failed。`arrived` 要求 succeeded 且 matches_phase；轨迹耗尽不等于物体成功放置。

realtime 规划期间物理继续推进；特权 offline 规划等待暂停物理和任务过程。当前碰撞世界和移动目标预测有适用范围，不能据此宣称严格动态避碰或严格实时已验收。异步规划与相机阻塞的区别见 [时间线](../guides/timing.md)。

## 接触放置与局部姿态约束

`EEGoal.arrival_position_tolerance_m` 和 `arrival_orientation_tolerance_rad` 默认不启用。设置后，规划结果的末端位姿和执行中的实测手部位姿都必须到位；仅关节命令耗尽不能代替笛卡尔到位。固定时长策略动作仍保留原有结束方式。

`local_joint_motion_limit_rad` 与 `local_cartesian_path_tolerance_m` 必须一起设置。它们用于接触附近的短程搜索：筛选当前关节分支的 IK，并验证整条轨迹的关节变化、位置路径、姿态及末端误差；没有符合约束的解就失败，不退回无约束大绕行。

`robot.motion.guarded_pose_local_ik` 默认关闭。Task4 开启后，对带姿态路径约束的非直线末端目标，先从当前关节姿态求局部 IK，再检查整条关节轨迹的 `guarded_pose_max_joint_delta_rad` 上限。显式目标级 `local_joint_motion_limit_rad` 优先于这一配置级选项。两种路径都保留原碰撞验证。

`placement_descent_orientation_path_tolerance_rad` 可单独限制放置下降时的姿态变化；`placement_prelower_linear_z` 在手部实际 XY 对齐后才启用竖直下降。未启用这些选项的任务保持原有目标语义。

## 规划包络与物理碰撞体

两者需要分别检查。以下选项只调整 cuRobo 的保守规划包络，不修改 USD 碰撞体、刚体状态或任务判定，也不自动豁免接触。

任务可在 `overrides.robot.motion` 中设置 `collision_sphere_padding_m`，按连杆增加安全余量，单位为米：

```yaml
collision_sphere_padding_m:
  panda_link3: 0.005
  panda_link5: 0.005
  panda_hand: 0.005
```

默认不增加余量。数值必须非负且有限；未知连杆会报错。余量叠加到机器人模型原有的 碰撞球缓冲半径，不会替换或缩小原值。增加余量可能使原路径不可行，需要重新验证实际动作。

薄而不规则的持物可在该实体的 `parameters` 中选择更贴合网格的包络：

```yaml
mesh_attachment_convex_cells: true
mesh_attachment_radius_m: 0.0032
```

默认仍使用网格边界框覆盖。启用后，将边界框划分成网格，仅剔除能证明完全位于碰撞网格凸包外的格子；保留格子的外接球覆盖整个凸包。它仍是保守近似，不恢复凹槽内部空隙。半径控制覆盖精度，不是把原有球体直接缩小。需要正的有限半径和非退化三维网格；球体总数不得超过 `attachment_spheres`。更密的覆盖会增加规划成本，容量设置必须在实际 SDK 中验证。

包络调整后，先重放失败现场，再跑完整物理任务，检查实际关节、持物相对位姿和碰撞记录。离线规划成功不等于完整专家动作已经验收。

`turn_handle` 专家步骤可选用 `settings.turn_orientation_path_tolerance_rad`，限制每条转动轨迹中的工具朝向偏差。它只约束转动阶段，不影响自由接近或撤离。值必须有限，且在零到 pi/2 弧度之间；省略时保留原行为。它检查工具朝向，不保证关节运动连续；即使把手只需小幅转动，也要检查实测关节轨迹是否大幅换姿。

对于较短的铰链段，`turn_linear_axis: x|y|z` 选项仅在转向阶段应用规划器的线性路径成本。默认值为 `null`；接近和撤退保持其现有设置。这只是一个世界轴路径偏好，而不是铰链几何形状、接触验证或测量关节连续性检查的替代方案。在将其用于任务之前，请先验证整个铰链扫掠过程。


## 可选专家运动保护措施

`robot.motion.expert_measured_settle: true`要求测量关节保持在现有末端位置容差范围内，并且在专家轨迹完成前，关节速度不超过0.05 rad/s至少0.05秒。间隔超过0.02秒的样本不计入连续稳定。此选项默认为false；固定持续时间的动作间隔保留其原有的完成行为。

当目标位于当前末端执行器位置附近且距离不超过3厘米时，`robot.motion.nearby_ik: true`会尝试使用附近的关节空间逆向Kinematics（IK）种子进行规划。它会保留完整的轨迹碰撞检测、姿态和运动约束验证，并在没有候选方案通过时退回到常规规划器。此选项默认设置为false。开启COLD-RETRIEVE-01会同时启用这两个选项；开启LID-PROP-01则仅启用基于测量的稳定化选项。

对于使用`mesh_attachment_convex_cells: true`的网格，可选的`mesh_attachment_clip_cells: true`会包围每个单元格与网格凸包的交集。它保持保守的覆盖范围，并不会修改物理碰撞器或允许新的接触。LID-PROP-01 使用此功能来减少铬扳手斜面表面周围的多余规划体积。

`robot.motion.expert_velocity_feedforward: true` 在专家轨迹执行时同时发送插值后的关节位置和速度目标，默认关闭；它不作用于策略动作的固定时长区间。仅位置命令会清除旧速度目标，防止前馈影响后续命令。该选项改变目标跟踪方式，本身不保证关节连续或物理操作成功。


## 固定工具点路径与额外夹持力

`EEGoal.fixed_point_path` 是一个同时包含 `point_in_tool_m`、`anchor_world_m`
和 `tolerance_m` 的字典，分别表示工具坐标系内的局部点、世界固定点和允许路径误差。
规划结果按5ms插值做正运动学路径核验，检查该点是否在允许半径内；终点位姿和碰撞检查继续执行。
`robot.motion.fixed_point_tcp_cost_scale` 默认0；正值为这类请求启用独立的实测TCP路径优化器，普通请求仍用原规划器。
task29配置权重5、计划路径6mm；任务另对实际执行做8mm/0.05秒保护。

`MotionExecutor.set_gripper_closing_effort(effort_n)` 设置每指额外闭合力，独立于总开度位置目标。
显式 `set_gripper` 步骤未给额外力时清零；普通移动未配置该字段时保留现有命令，显式值则生效。
序列失败或完成以及执行器关闭时清零，task29还在张爪前显式清零。
回放数据的额外力通道与位置目标必须共同使用，详见[专家HDF5](../development/expert-hdf5.md)。
