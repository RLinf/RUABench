# 专家技能与扩展

## 顺序与动作分别在哪里

任务 YAML 规定技能顺序；技能根据状态和反馈生成绝对运动目标；cuRobo 每次规划关节轨迹。YAML 顺序固定不等于提前保存了关节路径，也不保证新资产能直接执行成功。

```mermaid
flowchart TD
    Y[expert.steps] --> S[SkillSequence 当前技能]
    S --> O[原子技能内部阶段]
    O --> D[Decision]
    D --> R[运行层]
    R --> M[MotionExecutor 与 cuRobo]
    M --> F[MotionFeedback]
    F --> O
    W[实测状态] --> O
    O --> C[完成条件满足]
    C --> S
    W --> T[任务 evaluate 独立判分]
```

## 当前技能分组

| 文件 | 技能 |
|---|---|
| manipulation.py | 抓取、放置 |
| mechanisms.py | 按压、操作手柄、旋转手柄 |
| movement.py | 移动、移动物体、等待、设置夹爪、抓取、就座 |
| liquid.py | 摇晃、倾倒、搅拌、吸取、分配、吹扫 |
| sequence.py | 顺序、repeat、条件解释、SKILLS 工厂表 |
| base.py | Skill、Decision、统一推进规则 |
| geometry.py | 位姿和目标计算 |

## 候选任务使用的操作选项

| 配置 | 用途与边界 |
|---|---|
| `grasp.settings`、`place.settings` 中的 `descent_linear_axis: z` | 只为下降接近或下降放置请求指定轴的直线运动，避免绕行碰到物体；默认不启用。轴定义同运动 API。 |
| `grasp.settings.lift_after_grasp: false` | 夹爪闭合并具有实测双指接触后完成，不先抬升。后续技能可以水平抽出承重物体。 |
| `handle.settings.linear_axis: x/y/z` | 只约束拉动或关闭阶段，请求沿基座坐标系的指定轴运动，避免绕行脱离把手；接近和撤退保留自由规划。 |
| `turn_handle` | 指定 `target_id` 和 `angle_rad`，按实际把手与铰链轴的位置逐段转动被动箱盖。需实测双指接触后开始转动。 |
| `move.linear_axis`、`move_object.linear_axis` | 为接触画线、水平抽取等运动指定同一类笛卡尔路径条件。 |
| `place.settings.release_on_support: true` | 在实测到目标支撑面的接触后才松手，同时指定 `placement_contact_tolerance_m`。关节到位不代替承托确认；默认关闭。 |
| `place.settings.release_retract_m` | 松手后保持当前朝向，沿夹爪后退方向退出指定距离（m），到位后从退出位置执行普通撤离。水平夹持时先滑出把手，避免下指抬起物体。默认 0。 |
| `grasp.settings.follow_object_yaw` | 与显式 `grasp_orientation_wxyz` 一起使用时，朝向定义在只跟随物体 yaw 的坐标系；未开启时显式朝向仍是世界系。可适应已转过角度的侧面把手。 |
| `move_object.orientation_wxyz` | 指定所持物体的世界系目标朝向，沿用实测抓握变换计算手部目标；不直接修改物体位姿。 |

这些选项复用 `MotionExecutor` 和 cuRobo。任务通过自身条件确认承托、释放、稳定或过程结果；到达规划终点不等于完成任务。相关代码位于 `manipulation.py`、`mechanisms.py`、`movement.py`、`geometry.py` 和[运动接口](../api/motion.md)。

## 完成与失败

```mermaid
stateDiagram-v2
    [*] --> Active: reset(state)
    Active --> Waiting: 规划、轨迹或夹爪未结束
    Waiting --> Active: 新状态与反馈
    Active --> Cancelling: 接触条件提前满足
    Cancelling --> Active: 取消旧目标后检查完成
    Active --> Succeeded: 技能自身完成条件
    Active --> Failed: 规划失败、操作失败或技能超时
    Succeeded --> [*]: 序列转下一技能
    Failed --> [*]: 回合失败，保留证据
```

Skill.step 每步 observe，读取实际反馈；普通目标决策受 0.05 s 间隔限制。等待保留目标；不能持续重复 submit 同一个正在执行的目标。技能超时按仿真时间计算，规划器本身另有墙钟超时。

`move_object` 在实测抓握持续丢失 0.25 s 后失败；短暂中断后恢复接触会重置计时。任务不应靠继续提高目标追逐已经脱手的物体。

序列不自动重试整个回合。失败录像仍保留供诊断；训练数据筛选需要另行选择有效成功回合，目前没有“失败就不录制”的自动规则。

## 条件和 repeat

`until` 支持 field/min/max/equals、elapsed_s、具名条件、all/any 和连续 dwell_s；字段通过点路径读取 state。目标列表用 repeat.targets，动态对象列表用 repeat.selector 查询任务，`$object_id` 绑定当前项。应参考真实任务 YAML 的合法组合，不把示例字段当成所有任务的标准状态。

## 增加一个技能

优先在已有四个操作文件中扩展。实现 Skill 的 reset/observe/complete 和操作推进（已有技能一般用 advance），返回 Decision 或已有几何目标，保持专家不访问执行器内部状态。

1. 定义该操作的 YAML 字段、实际状态需求和完成条件。
2. 在 sequence.py 增加字段校验与 SKILLS 工厂登记；不加任务 ID 分支。
3. 对 reset、等待、提交、取消、成功和失败反馈做软件检查。
4. 只为受影响任务做原生接触检查。

小型示例直接重写 step，等待同一个公开状态条件，不创建规划器：

```python
from rbench.experts.base import Decision, Skill

class WaitReady(Skill):
    def step(self, state, feedback):
        if feedback.status == 'failed':
            return Decision(reason=feedback.error, status='failed')
        if state['process']['ready']:
            if feedback.status in {'planning', 'executing', 'gripping'}:
                return Decision('cancel', reason='ready')
            return Decision(status='succeeded')
        return Decision()  # action='wait'，保留当前目标
```

这个示例展示协议，不是已登记技能。真实动作技能还需要失败和取消处理。完整契约见[专家 API](../api/expert.md)。

假设将 WaitReady 放入 `movement.py`，在 `sequence.py` 的 `validate_recipe()` 局部 fields 表加入 `"wait_ready": set()`，并在 SKILLS 表中登记：

```python
from rbench.experts.movement import WaitReady

SKILLS['wait_ready'] = lambda step, sequence: WaitReady()
```

这是开发时需要添加的代码；当前仓库没有 WaitReady。任务必须通过 state_fields 提供 process.ready，或者将示例改为读取任务已有字段。任务 YAML 中使用 `skill: wait_ready` 并设置 timeout_s；不要把任务 ID 判断写进通用技能。序列负责超时与阶段切换，该技能负责完成/失败/取消条件。

### 已抓持铰接件的翻转

`turn_handle` 可通过 `target_query` 读取任务提供的铰链几何，返回的字段为
`position`、`handle_position`、`angle_rad`、`axis` 和 `contact_force_n`。
角度单位为 rad，位置和轴位于世界坐标系。`continue_grasp: true` 要求前一步
已抓住同一个 `target_id`，操作负责翻转后释放并退出；`contacts` 显式声明
允许的持物接触。持续丢失双指接触会报告失败。纸箱侧板使用这一通路，
其原生结果以本地验收报告为准。

## 采集前冻结专家配方

先核对 `expert.steps` 的技能名、字段和目标实体，使用当前 `sequence.py` 的配方校验和任务配置检查，再保存解析后的配置及代码/资产版本。若配方由外部程序生成，同样需要这些校验；当前仓库没有自动接入的通用抓取生成、模仿学习数据扩增或语言模型配方服务。

技能只通过当前决策/运动协议操作物体，不能通过修改任务时限、评分规则、瞬移物体或隐藏失败重试来制造成功。固定技能顺序不等于固定关节轨迹，换资产或 seed 后仍需验证实际接触和任务结果。记录与筛选方法见[测试与验收](testing.md#采集与复现记录)。
