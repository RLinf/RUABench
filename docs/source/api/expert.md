# 专家与技能接口

当前任务从 `expert.steps` 创建同一套 SkillSequence。专家读取真值和 MotionFeedback，返回 Decision；不持有规划进程，不直接驱动 Panda。

## 专家决策（`Decision`）

实现位置：`rbench/experts/base.py`。

```python
Decision(action='wait', goal=None, gripper_width_m=None, contacts=(),
         held=None, reason=None, status='running', tool_command=None,
         gripper_closing_effort_n=None, arrival_time_s=None, diagnostics=None)
```

| 字段 | 含义 | 使用方 |
|---|---|---|
| `action` | wait / submit / cancel / finish；finish 表示整个序列结束 | 运行循环 |
| `goal` | EEGoal / JointGoal / GripperGoal；提交时提供 | MotionExecutor |
| `gripper_width_m` | 可选夹爪开度更新，m | 运行层调用 motion.set_gripper |
| `contacts` | 明确允许接触的对象/部件信息 | 碰撞场景和执行反馈 |
| `held` | 所持对象 ID，用于碰撞包络 | MotionExecutor |
| `reason` | 中止/失败原因 | 事件和结果 |
| `status` | running / succeeded / failed | 序列推进及回合处理 |
| `diagnostics` | 可选的实测对象误差与纠偏记录，不参与控制判定 | 运行层写入expert_motion_feedback事件 |

wait 保留活动目标；cancel 中止当前轨迹；新目标受理前必须取消仍活动的目标。技能的 `status=succeeded` 由 SkillSequence 消费并转入下一技能，序列结束返回 `action=finish`。两者都不能代替任务成功。

## Skill 和 SkillSequence

```python
def reset(self, state): ...
def observe(self, state, feedback): ...
def complete(self, state): ...
def contact_complete(self, state, feedback): ...
def step(self, state, feedback): ...
```

```python
def reset(self, state): ...
def condition(self, condition, state): ...
def step(self, state, feedback): ...
```

| 接口 | 调用时机 | 返回与行为 |
|---|---|---|
| `Skill.reset(state)` | 每次进入该技能 | 重置仿真计时、阶段和反馈消费状态 |
| `observe(state, feedback)` | 每个物理步 | 更新技能内部估计；不发目标 |
| `complete(state)` | 每步检查技能整体完成 | bool；可基于接触/几何/过程条件 |
| `contact_complete(state, feedback)` | 活动轨迹期间 | bool；接触可提前中止运动 |
| `step(state, feedback)` | 每个物理步 | Decision；普通目标决策间隔默认 0.05 s，安全检查每步 |
| `SkillSequence.reset(state)` | 回合初始化 | 清空序列和循环上下文 |
| `condition(condition, state)` | until / wait 判断 | bool；委托任务专有条件查询 |
| `SkillSequence.step(state, feedback)` | 运行循环每步 | Decision；推进当前技能、repeat 和完成状态 |

所有时间采用 sim_time_s，位置目标为世界米坐标。以上调用同步返回，不等待规划结果、不推进物理。反馈 failed 会使技能失败；不会自动整回合重试。专家没有需要关闭的独立进程，运行层关闭 motion。

```python
from rbench.experts.sequence import SkillSequence
from rbench.motion.types import MotionFeedback

sequence = SkillSequence({'steps': [
    {'skill': 'grasp', 'object_id': 'target_cube', 'support_id': 'conveyor'},
    {'skill': 'place', 'object_id': 'target_cube', 'target_id': 'receiver'},
]}, task=task)
sequence.reset(state)
decision = sequence.step(state, MotionFeedback())
```

## 条件与目标的职责

任务的 `expert_condition/expert_targets/expert_target` 提供过程阈值、规则选择和几何目标；技能负责操作稳定性；序列负责顺序。`until` 可以写字段比较、任务条件名、all/any、elapsed 或连续 dwell，字段路径指向当前状态。

```mermaid
stateDiagram-v2
    [*] --> 初始化
    初始化 --> 决策
    决策 --> 规划等待: submit
    规划等待 --> 执行: 轨迹返回
    执行 --> 决策: 到达阶段目标
    执行 --> 决策: 接触中止
    决策 --> 技能完成: complete
    技能完成 --> 下一技能
    规划等待 --> 失败: 规划失败
    执行 --> 失败: 接触或目标异常
    下一技能 --> [*]: 序列结束
```

图中阶段是技能内部状态；任务仍在每个物理步独立判分。新增技能及当前技能表见 [技能扩展](../guides/skills.md)。

## 已夹持对象的显式声明

`set_gripper` 可选 `object_id` 用于声明随后搬运的对象。声明不创建物理吸附，也不代替接触判定；滚动球任务先用 `until` 检查实际双指接触，再提升并检查实际物体高度。

```yaml
- skill: set_gripper
  object_id: ball0
  width_m: 0
  until:
    name: ball_held
    object_id: ball0
    dwell_s: 0.12
  timeout_s: 3
```

`ball_held` 是 BASKET-RECOVER-01 提供的任务条件，检查抓持标志和左右指接触力。其他任务应提供适合自身物体的条件。配方检查会拒绝夹持对象与后续放置对象不一致的序列。闭指时机由当前指间距、球直径和闭合速度估计；这些估计只指导专家，成功判定仍使用实际接触、位姿、支撑和稳定时间。

## 被动铰链的抓取参考系

`turn_handle` 使用 `HingeSkill`，通过真实接触操作门，不设置门的电机目标。`handle_offset_m` 表示资产中的把手接触位置。技能中的 `grasp_local_offset_m` 从该接触位置指向手指根部参考点，使用目标手坐标系，单位 m；两者不能混用。

| 设置 | 含义 | 默认值 |
|---|---|---|
| `grasp_frame` | `initial` 保留初始实测抓取并随门转动；`hinge` 的抓取四元数相对实测门板；`world` 的抓取四元数相对世界，拉动圆形把手时保持手腕朝向 | `initial` |
| `grasp_orientation_wxyz` | 根据 `grasp_frame` 解释的 WXYZ 四元数 | null |
| `grasp_local_offset_m` | 从接触位置到手指根部，使用目标手坐标系，m | `[0, 0, 0]` |
| `approach_offset_m` | 接近时使用门板局部方向的偏移；未指定时使用 `approach_height_m` | null |
| `retreat_local_offset_m` | 松手后先沿门板局部方向退出，再抬升和返回退出位置，m | `[0, 0, 0]` |

`hinge` 和 `world` 模式下，接近或下降期间门转动超过 0.04 rad，会取消旧轨迹并按实测状态重新规划。取消不表示技能完成。`world` 模式保持接触点沿门的实际转动圆弧移动，手腕保持世界朝向；能否在把手上稳定接触仍需原生验证。默认的 `initial` 模式保留既有刚性抓取过程。

以下是 COLD-RETRIEVE-01 左门设置的节选：

```yaml
skill: turn_handle
target_id: cold_door
angle_rad: 1.65
settings:
  grasp_frame: world
  grasp_orientation_wxyz: [0.7071067811865476, -0.7071067811865476, 0, 0]
  grasp_local_offset_m: [0, 0, -0.045]
  approach_offset_m: [0, -0.04, 0]
  retreat_local_offset_m: [0, -0.025, 0]
```

两门使用 `world` 模式和明确的世界四元数。开门和关门可以分别设置手腕朝向，柜体摆正后，两门开关均采用 `[0.7071067811865476, -0.7071067811865476, 0, 0]`，以覆盖取瓶后更大的开度。开门后先斜向退出，避免在伸展姿态下继续向外伸手。退出达到 5 mm 以内后才抬升；该阈值大于运动层的 3 mm 位置死区，不改变任务判分阈值。偏移、姿态和退出路径均依赖实际把手和机器人，不能直接套用到其他资产。

### 世界坐标握把的反馈基准

`turn_handle` 使用 `grasp_frame: world` 时保持指定的世界手腕朝向，根据当前实测指尖接触位置与门角度计算下一段圆弧目标。旋拧期间双指接触持续丢失超过0.25秒，技能返回 `hinge grasp lost`，避免失去夹持后继续推动目标。`continue_grasp` 模式沿用同一接触丢失检查；`initial` 与 `hinge` 模式的计算不变。

### 紧凑布局的接近精度

`grasp.settings.approach_tolerance_m` 可选，指定进入下降阶段前的接近误差（米）。未设置时保留原先25毫米距离判断及到达反馈分支；冷柜任务设为4毫米，避免手指还未对准瓶身就下降。它不改变任务成功条件，也不替代实际双指接触检查。

`turn_handle.settings.descent_tolerance_m` 控制闭指前的定位精度，默认14毫米，旋转技能与滑动把手技能均读取该设置。冷柜关右门时设为8毫米，避免在圆把手边缘夹紧后滑脱；不改变关门角度或温度判定。


### 轻质物体的夹持宽度

抓放技能可选 `closed_grasp_width_m`，单位 m。在 close、lift、transfer、lower 阶段使用该夹爪位置目标，release 仍使用释放宽度。省略时保留原有行为。它不提供恒力控制；接触、抬升和保持仍需原生检查。

## 嵌套循环中的目标查询

`repeat.selector` 可使用原有字符串，也可使用任务解释的结构化查询。
运行循环在调用 `task.expert_targets(selector, state, completed, context)` 前，将 selector 中的变量绑定到当前外层目标。
内层 `steps` 保持原样，进入内层后再绑定内层目标，避免把目标物与遮挡物混为同一个对象。

```yaml
- repeat:
    selector: assembly
    steps:
      - repeat:
          selector:
            name: occluders
            object_id: $object_id
          steps:
            # Grasp and place the selected clutter item here.
            - skill: wait
              object_id: $object_id
              until: {elapsed_s: 0.1}
      # Continue with the original assembly target here.
```

以上只演示变量作用域，不是一份可执行的完整任务专家。
W-U03 的实际抓放配方见 `rbench/task/config/W-U03/task.yaml`。

### 按任务条件释放物件

放置步骤可以配置 `release_when`，由任务的 `expert_condition` 返回布尔值。条件表示允许开始张开夹爪，不表示任务完成；放置的 `until` 和任务判分仍独立执行。该接口用于脚本专家，未配置时沿用原放置行为。

W-U03 根据真实凹槽与物件网格提供 `recess_entry` 条件，条件持续满足 `placement_settle_s` 后释放；不再额外用独立角度阈值否决。若同时启用 `follow_moving_target`，张开夹爪期间保持相对接收槽的位置，避免停在世界坐标中拖动物件。该释放跟随仅用于显式配置了 `release_when` 的放置步骤。

```yaml
- skill: place
  object_id: part0
  target_id: carrier0
  release_when:
    name: recess_entry
    object_id: part0
    target_id: carrier0
    clearance_m: 0.04
```

条件的参数由所属任务定义。W-U03 的 `expert_step` 会根据选中物件的实际设置补齐上述条件，避免把 L 型件和螺丝刀的释放高度混用。实现位于 `rbench/experts/sequence.py`、`rbench/experts/manipulation.py` 和任务本身。

移动接收槽的释放阶段通过 `CartesianTarget.move_while_opening` 同时提交末端运动与夹爪宽度。该标志默认关闭，保留其他任务优先张开夹爪的行为。W-U03 的 D03 螺丝刀复用受支撑退槽流程，避免仍在凹槽内就继续张到最大宽度。


## 移动完成与实测工具恢复

普通自由空间 `move` / `move_object` 默认要求实测位姿到位且运动反馈 `arrived`。
显式 `require_motion_complete: false` 可保留按实测位姿到达结束的行为；task29仅在冻结v19对应的普通阶段开启此兼容声明。
`object_pose_recovery: true` 还要求 `measured_pose_feedback: true`，按工具实测误差执行有界纠偏，保持原技能总计时。
设置 `trajectory_completion_dwell_s` 的阶段须完成轨迹并保持到位；上述普通移动兼容选项不关闭这些检查。
带 `until` 的接触阶段继续按当前条件、取消反馈和恢复状态推进，不把一次瞬时满足永久当作后续成功。
