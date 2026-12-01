# 装配放置与条件驱动的阀门验证记录

这些可选接口支持在不更改现有任务采样和默认铰链完成规则的情况下，使用随机化实验室 fixture。见工作配置[L-TITRATE-01](../tasks/L-TITRATE-01.md)和[L-EXTRACT-01](../tasks/L-EXTRACT-01.md)。

## 条件驱动的`turn_handle`

实现：`rbench/experts/mechanisms.py` (`HingeSkill`) 和 `rbench/experts/sequence.py` (`turn_handle`, `validate_recipe`)。

| 字段 | 合约 |
|---|---|
| `target_id` | 提供铰链状态和手指接触力的现有机制实体。 |
| `angle_rad` | 有限的目标角度（弧度）；在等待条件满足时逐渐接近。|
| `settings` | 复用现有 `HandleSettings` 中已标定的抓取、接近、圆弧和撤离设置，不改变全局默认值。 |
| `keep_grasp` | 必须在提供 `until` 时为 `true`。 |
| `until` | 通过`sequence.condition(specification, state)`评估可选条件。Python技能接受一个接受状态并返回真值的可调用对象。|
| `continue_grasp` | 重新使用先前保留的抓取；该序列验证了所有权。 |
| `timeout_s` | 现有步骤超时；如果条件可能永远无法满足，则保留有限的任务/步骤预算。 |

例如，提取配方可以在打开过程中监控可见接收器水平，然后关闭而不释放阀门：

```yaml
steps:
  - skill: turn_handle
    target_id: valve
    angle_rad: -0.8
    keep_grasp: true
    until:
      name: extraction_receiver_level
      min_fraction: 0.36
  - skill: turn_handle
    target_id: valve
    angle_rad: 0.025
    continue_grasp: true
```

这是一个结构示例：命名条件必须由任务提供；应从其实际配方中复制校准设置和条件参数。条件不是任务成功判定的替代品。

条件规格使用序列运行器现有的形式：`name`委托给`task.expert_condition`；`field`读取带有可选`min`、`max`或`equals`的状态路径；`elapsed_s`测量技能启动以来的时间。`all`和`any`用于组合子条件。叶子条件可以指定`dwell_s`以维持真值；当该条件变为假时，计时器会重置。缺少命名条件或任务特定参数无效，而不是自动成功。除非当前技能提供了所需的`counter_before`基线，否则不要使用`counter_field`。

未设置 `until` 时，沿用现有的角度、接触和撤离完成规则。设置后，仅在 `turn` 或 `hold` 阶段且双指接触力都高于 0.1 N 时检查条件。仅达到目标角度不算完成，技能会在该处保持，直到条件满足。条件一旦为真就保持已满足状态，直到重置。物理失败优先处理；接触丢失沿用现有宽限时间，超出后报告失败，不会报告成功。

如果轨迹在条件满足时仍然活跃，`Skill.step` 会在推进序列前请求取消。执行器持有测量位置，并重新规划下一步。这 **不是速度连续混合**。在达到液体阈值之前先稳定打开；在更改开口或触发水平后，验证速度、加速度、反转和视频。绝不放宽任务质量阈值以补偿专家的慢速或不稳定。

## 种子装配定位

Implementation: `rbench/task/shared/sampling.py`.

`sample_group_offsets(entities, groups, rng)` 返回 `(placed_entities, offsets)`。第一项是保留实体顺序的元组；`offsets` 将每个移动实体 ID 映射到所属组锚点的 XY 平移，单位为米。它不记录偏航角，实际朝向应读取返回的实体位姿。随机数生成器由调用方管理。当前实验室任务使用 `Random(f"{seed}:{task_id}:apparatus")`，并把偏移记入 `sampled["apparatus_offsets_xy_m"]`，与过程液量采样分开。

每个小组围绕其第一个实体旋转，保持内部对齐和高度不变。小组之间不能共享实体。未知或不可移动的成员以及无效的有限有序位置范围会被拒绝。

| Field | 含义 |
|---|---|
| `entities` | 非空有序成员ID；第一个成员作为锚点。|
| `x_m`、`y_m` | 单位为米的 `[minimum, maximum]`。偏移模式表示平移；`placement: tabletop` 模式表示**世界坐标中的绝对锚点位置**。 |
| `yaw_deg` | 以度为单位的可选有序偏航范围；默认值为`[0, 0]`。|
| `placement` | 在偏移模式中省略；使用`tabletop`进行支持和重叠检查。一个调用中的所有组必须一起使用桌面模式。|
| `support` | 只支持桌面模式：支持的实体ID，默认值为`table_support`。|
| `clearance_m` | 仅桌面模式：非负支撑边/障碍物 Clearance，默认为`0.02`。 |
| `footprint_xy_m` | 桌面模式可选的锚点相对范围 `[[xmin,ymin],[xmax,ymax]]`；随组偏航一起旋转，并扩大计算的占地范围。 |
| `reserved_xy_m` | 可选的绝对世界XY矩形列表，用于排除桌面模式，每个`[[xmin,ymin],[xmax,ymax]]`。 |

`sample_tabletop_assemblies` 拒绝超出其支持范围的候选者，包括重叠的固定对象或已放置的组，或者与预留矩形相交的元素。它最多尝试 512 个布局，然后引发 `ValueError`。拒绝意味着接受的分布不必在整个提议矩形内均匀分布。几何使用保守的 XY 范围；它不会确定机器人可达性、IK、相机可见性、动态间隙或物理成功。机器人实体不会自动排除在障碍物边界之外：在必要时明确预留它们的相关工作空间。偏移模式不会执行几何拒绝。

首先放置被操作的装置，然后根据其实际采样边界对背景杂乱样本进行采样。不要仅仅为了防止杂乱重叠而创建孤立的固定随机化区域。可重复性要求使用相同的随机种子、代码、资产几何形状、配置和实体/组顺序。

## 保持专家点一致

`rotate_assembly_expert_step(step, original, placed)` 返回一个带有复制设置的新步骤。它根据实体的定向变化旋转 `grasp_offset_xy_m` 和世界校准的 `grasp_orientation_wxyz`。通过 `grasp_frame: hinge` 声明的定向保持局部状态，不会被再次旋转。从任务的 `expert_step` 调用一次，以影响受影响的句柄。

助手不会变换任意世界坐标、退避点、流体出口或任务谓词。任务作者必须从采样实体姿态中显式更新这些内容。提取在采样后会重新计算其流体出口。有意保持世界固定的目的地不变，并验证它们在不同随机种子下的可达性。

## 验证与兼容性

- 现有的采样函数和调用者保持其行为；仅任务
显式调用新的辅助函数进行装配随机化。
- 现有的 `turn_handle` 食谱在不包含 `until` 的情况下保持其运行时行为。
编写提供`until`的食谱必须保持抓取并提供一个可工作的条件。
- 既不改变cuRobo接口，也不更改执行器默认值，以及仿真频率。
相机设置或HDF5集合语义。
- 对于种子 0、1 和 2，默认的滴定和提取操作实现了物理成功。
采用±5厘米的XY提案和±15°的偏航角。这并不认证其他变体或更宽的范围。七种提取旋转配方使用了新的条件支持；非默认变体仍需进行物理验证。
- 单元测试覆盖：`test_hinge_until.py`，现有：`test_hinge_*.py`
还包括 `test_lab_assembly_randomization.py` 及滴定、萃取干扰物测试。除数值运动检查外，还应查看完整主视角和腕部视频。
