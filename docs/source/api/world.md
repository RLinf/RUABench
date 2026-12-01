# 世界与运行接口

## 基础世界 / Isaac世界

抽象契约在 `rbench/env/base.py`，实现为 `rbench/env/world.py:IsaacWorld`。由环境主线程调用，一个实例服务一个回合。

```python
def build(self, scene_spec): ...
def reset(self): ...
def reset_context(self): ...
def apply_devices(self, commands): ...
def step(self, dt): ...
def get_state(self): ...
def public_observation(self, state): ...
def capture(self): ...
def close(self): ...
```

| 方法 | 调用时机及返回 | 是否推进物理 / 阻塞 | 错误与所有权 |
|---|---|---|---|
| `build(scene_spec)` | prepare 时创建场景、机器人、相机 | 初始化和 SDK 建资源会阻塞 | 资源由会话登记；失败仍进入清理 |
| `reset()` | build 后重置控制与时间 | SDK 同步初始化 | 不支持把已关闭世界用于下一回合 |
| `reset_context()` | 提供任务初始化接口 | 不独立推进 | 句柄属于 World |
| `apply_devices(commands)` | task.update 后应用设备/外观目标 | 设置目标；不独立推进 | 未知设备或不支持操作报错 |
| `step(dt)` | 主循环每步调用；dt 秒 | 推进物理及控制；同步 | 应与配置步长一致；不采集相机 |
| `get_state()` | 初始、每步后、报告前读取真值 | 读回会占用主线程，不推进 | 返回世界坐标状态映射 |
| `public_observation(state)` | observation 记录时投影状态 | 不推进 | 不等同于完整真值；当前未接通通用模型服务 |
| `capture()` | 到相机采集边界 | 同步渲染/读回，返回像素；阻塞 | 关闭相机时返回空结果；World 关闭相机 |
| `close()` | 正常、异常或取消退出 | 同步清理，不推进 | 尽力释放，错误由资源作用域汇总 |

示例只展示调用关系；完整初始化请使用 CLI，避免重复创建 Isaac 应用：

```python
scene = task.scene_spec()
world.build(scene)
world.reset()
task.reset(world.reset_context(), rng)
state = world.get_state()
commands = task.update(state, dt)
world.apply_devices(commands)
world.step(dt)
result = task.evaluate(world.get_state())
```

## 回合运行接口（`RealtimeEnvironment`）

实现位置：`rbench/runtime/environment.py`。构造时接收 `world, task, RunConfig`，记录器、专家、motion 和资源作用域是关键字参数。

```python
def prepare(self, seed: 'int') -> 'None': ...
def run(self, seed: 'int') -> 'EpisodeResult': ...
def stop(self) -> 'None': ...
def close(self) -> 'None': ...
```

`prepare(seed)` 完成采样、构建、reset 和初始观测。`run(seed)` 调用 prepare，再启动运动规划器、reset 专家，执行整个循环并返回 `EpisodeResult`；通常直接使用 run，不提前重复 prepare。`stop()` 发送线程事件，循环在检查点退出，不能中断正在执行的 SDK 采集。`close()` 回收其登记资源。实例只允许一次 run。

`EpisodeResult(outcome, valid, task_result, physics_steps, sim_time_s, wall_time_s, max_lag_s)` 区分任务结果与基础设施有效性；`rtf` 为仿真时间/墙钟时间。有效超时仍可是 `valid=true`。

## 资源作用域

`rbench/runtime/resources.py:ResourceScope` 的 `own(resource)` 登记并返回资源；`close_one(resource)` 最多尝试一次；`close()` 逆序关闭全部资源，最后汇总错误。`SimulationSession` 先拥有应用，再拥有世界，因此先关世界再关应用。记录器和 MotionExecutor 由运行作用域关闭。

详见 [资源生命周期](../guides/lifecycle.md) 和 [时间与频率](../guides/timing.md)。
