# 任务接口

实现位置：`rbench/task/base.py`。具体任务构造函数接收最终 `DictConfig`；注册表直接读取 `rbench/task/catalogue.json` 的 `class` 字段并按需导入类。

## 任务基类（`BaseTask`）

```python
def validate_config(self): ...
def begin_episode(self, seed): ...
def expert_step(self, step, state): ...
def scene_spec(self): ...
def video_labels(self, state: 'Mapping[str, Any]') -> 'tuple[str, ...]': ...
def sample_episode(self, seed: 'int') -> 'None': ...
def state_fields(self) -> 'Mapping[str, Any]': ...
def expert_observe(self, state, context): ...
def expert_condition(self, name, state, context, condition): ...
def expert_targets(self, selector, state, completed, context): ...
def expert_target(self, name, state, context, step): ...
def build_scene(self, builder: 'SceneBuilder') -> 'None': ...
def reset(self, context: 'TaskResetContext', rng: 'Random') -> 'None': ...
def update(self, state: 'TaskState', dt: 'float') -> 'tuple[Any, ...]': ...
def check_subtasks(self, state: 'TaskState') -> SubtaskChecks: ...
def verify(self, state: 'TaskState', checked: SubtaskChecks) -> tuple[TaskStatus, str]: ...
def calculate_score(self, subtasks: Mapping[str, bool], status: TaskStatus) -> tuple[int, Mapping[str, float]]: ...
def evaluate(self, state: 'TaskState') -> 'TaskResult': ...
```

| 接口 | 谁调用 / 时机 | 输入 → 返回 | 状态与失败 |
|---|---|---|---|
| `validate_config` | 配置装配入口，启动 Isaac 前 | 最终配置 → 无返回 | 静态约束不满足抛异常；不读取默认 YAML |
| `sample_episode` | 入口检查及回合准备 | 整数 seed → 无返回 | 写任务采样值；同 seed 应确定性，不操作 PhysX |
| `scene_spec` / `build_scene` | 运行层准备回合 | SceneBuilder → SceneSpec / 无返回 | 收集实体和射线；未知、重复 ID 报错；不创建 USD |
| `reset` | World 已建好并 reset 后 | 受限上下文、Random → 无返回 | 清空任务计时；仅初始化阶段设置刚体位姿 |
| `update` | 每个物理步前 | 上一步真值、dt 秒 → 设备命令序列 | 推进过程模型和任务状态；不推进物理 |
| `evaluate` | 每个物理步后 | 新真值 → TaskResult | 独立检查成功/失败；可累计连续稳定时间 |
| `state_fields` | 真值读取后 | 无输入 → 扩展字段映射 | 返回过程观测；不能覆盖 `robot/entities/sim_time_s` |
| `video_labels` | 相机帧采集时 | 同帧真值 → 字符串元组 | 只生成文字，不更新过程、不计分 |
| `expert_*` | SkillSequence 选目标或查条件时 | 状态、上下文、声明 → 查询结果 | 任务拥有几何/过程语义；不发运动命令。默认未知查询抛 ValueError |

这些方法在主线程同步调用，应及时返回。任务没有需要关闭的 Isaac/规划资源；资源由世界和运行层拥有。

## 状态和结果

`TaskState` 是读取用映射：`sim_time_s`、`robot`、`entities`。`EntityState` 基础字段为世界位置、速度和半尺寸；`floor_z`、`grasped`、`contact_force_n` 仅在对应能力可用时出现。`grasped` 在有双指接触数据时优先要求两侧各大于0.1 N，缺数据时回退开度/距离近似；它不代表经过抬升与搬运验证的稳定抓持。

基类的 `evaluate()` 依次调用三个方法，并将结果组装成 `TaskResult`。

1. `check_subtasks(state)` 返回各子任务的通过状态和失败原因，无失败时用空字符串。分项检查和计时每步执行一次。
2. `verify(state, checked)` 使用这份检查结果，返回任务状态和原因。
3. `calculate_score(subtasks, status)` 一次返回整数总分及报告明细 `(score, metrics)`。

无分项的任务只需实现 `verify()`，即可使用默认的空检查和 0/100 计分。已有任务也可以继续覆盖 `evaluate()`。

```python
from rbench.task.base import TaskStatus

def verify(self, state, checked):
    cube = state['entities']['target_cube']
    if cube['position'][2] < 0.3:
        return TaskStatus.FAILURE, 'object_lost'
    return TaskStatus.RUNNING, ''
```

`TaskResult(status, reason='', metrics={}, score=0)` 的状态为 `running`、`success` 或 `failure`。总分 `score` 采用 0–100 的整数百分制。成功为 100，进行中或失败时为 0–99。SDK 的 `info["score"]` 和回合 JSON 的 `task_result.score` 都使用该分值。专家结束、规划成功和视频生成均不能代替任务判定。

### 六个基础任务的评测结算

C-TR-01、W-U15、TRACK-CLEAR-01、CUP-SEARCH-01、PANCAKE-FLIP-01 和 L-CARBONATE-01 逐物理步评估。任务定义各项权重 `subtask_weights`。同一份 `TaskResult.metrics` 给出每项的完成标记 `subtask_<id>` 和整数得分 `score_<id>`。例如四件高障碍回收一件得 15/60 分，高障碍全部回收的标记此时仍为假。SDK 的 `info["metrics"]` 和回合 JSON 可以直接读取这些字段。

原生成功时总分为 100。分项得分和完成标记保留实测值，缺额单列为 `score_completion_adjustment`。运行中和失败时补足分为 0，总分等于当前分项之和。姿态、承托等持续条件可失分并重新获得，已发生的揭示等事件按各任务定义保留。

动作源显式结束后，机器人保持当前姿态和夹持，物理与任务计时继续运行。任务在预算最后一步仍先更新原生判定。该步成功得 100 分，原生失败保留原因和分项，仍在运行则以 `failure / task_step_budget_exhausted` 结算该步分数。SDK 在预算判负时返回 `terminated=True`、`truncated=False`。显式取消、通信故障等运行中断沿用各自的处理路径。

## 初始化上下文

```python
def set_initial_pose(self, entity_id: 'str', position: 'Sequence[float]', orientation: 'Sequence[float]'=(1, 0, 0, 0)) -> 'None': ...
def get(self, entity_id: 'str') -> 'SceneObject': ...
def select(self, *, role: 'str | None'=None) -> 'tuple[SceneObject, ...]': ...
```

`entity_specs` 是按 ID 查找的声明。`set_initial_pose` 使用世界米坐标及 wxyz 朝向，只用于 reset；`get/select` 返回世界拥有的对象句柄，任务不能关闭它们。未知 ID 直接报错。

完整可运行教程见 [新增任务](../guides/new-task.md)；真实判分见 [C-TR-01](../tasks/C-TR-01.md)。

## 注册与配置入口

`rbench.task.registry` 提供 `tasks()`、`create_task(task_id, config=None)`、`resolve_task_id(task_id)` 和 `task_config_path(task_id)`。`tasks()` 返回ID到任务类的映射；数字别名由catalogue解析，跨版本持久化使用ID。配置装配使用 `rbench.runner.resolve_episode(args, *, parallel=False, **overrides)`，`args` 可为任务ID或CLI字段字典；解析不启动Isaac，但需要实际资产配方。

### 历史里程碑与当前状态分

W-U12、F-DEV-01、D-LEAK-02、L-DISTILL-01 在原整体评估之后附加子得分，不以分数反推成功。报告的 `subtask_<name>` 为通过标记，`score_<name>` 为该项分数，`score_completion` 是整体成功时补足到 100 的分数；这些 `score_` 项之和等于 `TaskResult.score`。

L-DISTILL-01 的主要结果分为 `score_distillate_in_range`（50 分），名称为兼容现有消费者保留，但实际含义为 `collection_complete`：实际接收量在配置范围内、实际尾流近零，并经过实际液量稳定观察。默认范围 1.8–2.2 mL，近零阈值 0.001 mL/s，0.7 s 内液量极差最多 0.001 mL。子分与整体成功共用同一布尔结果，不读取预计余液或预测型 `settled`。此分按当前确认状态给出，恢复滴液或实际液量不合格会撤回；拿起盖子的历史分不受影响。

只有任务声明的历史事件保留成绩。交付、阀门或落座等当前状态分按各任务规则更新。任务判定失败时保留有效部分分数。整体成功记 100 分。

启用 `run_to_task_terminal` 的任务遇到专家失败后会停止动作源，并继续仿真和判定。对于需要因专家失败而立即结束的回合，启用 `retain_partial_score_on_expert_failure` 的任务保留最后一次评估的部分分和明细，并保留已经确认的最终成功。若开启了 `finish_expert_after_success`，中途的成功需要经过终态复核，后续专家失败时只保留有效的部分分。已结束的回合不会被晚到的控制错误改写。超时报告沿用最后一次任务评估。
