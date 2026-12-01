# 记录与结果接口

记录器由运行层拥有。视频编码和事件文件写入使用后台线程；创建/提交/关闭时暴露错误，关闭失败使基础设施结果失效。

## 文件与字段

| 文件 | 内容 | 查看用途 |
|---|---|---|
| `resolved.yaml` / `resolved_config.json` | 最终 run/environment/task/policy/expert/config_sources | 检查配置，不作为重跑入口 |
| `layout.json` | 回合场景实体和采样布局 | 比较 seed 和实例参数 |
| `events.jsonl` | 时间、观测、目标、执行和任务事件 | 对照阶段、规划延迟、失败原因 |
| `frames.jsonl` | 帧索引、sim_time_s、labels | 与 review.mp4 对齐，非独立图片 |
| `review.mp4` | 烧录 task.video_labels 的视频 | 状态文字、物理抓取和过程审阅 |
| `result.json` | 任务、基础设施、终态、配置和统计 | 计算成功率、排查 |

默认保存带文字视频；深度、腕部相机与state_trace按配置显式启用，详见[相机与录制](../configuration/capture.md)。启用相机才有视频；关闭相机的纯软件/烟雾检查不会生成录像。

## 配置与记录器

`rbench/recording/config.py:EpisodeConfig` 保存最终 DictConfig 的引用和任务分组，`as_dict()` 在序列化边界转普通容器，`write(path)` 保存 YAML。不会重新加载默认文件，没有 episode.v3 格式标签或配置回放入口。

```python
def emit(self, event: Mapping[str, Any]) -> bool: ...
def close(self) -> None: ...
```

```python
def submit(self, pixels: Any, sim_time_s: float, *, block: bool, labels: tuple[str, ...]=(), metadata=None, copy=True) -> bool: ...
def close(self) -> None: ...
```

| 接口 | 输入 → 输出 | 阻塞与失败 |
|---|---|---|
| `EpisodeRecorder(path, *, capacity=4096)` | 事件文件路径 | 创建线程和文件；运行作用域关闭 |
| `emit(event)` | 可序列化事件映射 → 是否入队 | 队列满、已关闭或后台失败返回 false；运行层报告记录失败 |
| `FrameRecorder(directory, *, fps=25, capacity=4)` | 输出目录、fps | 初始化编码器；宽高由首帧确定 |
| `submit(pixels, sim_time_s, block=..., labels=())` | RGB 像素、秒、同帧文字 → 是否接受 | 离线模式的 `block=true` 可等待队列；实时模式的 `block=false` 可丢帧；不推进物理 |
| `close()` | 无输入 | 等线程完成、关闭文件/编码器；编码失败不能静默吞掉 |

```python
from pathlib import Path
from rbench.recording.writers import EpisodeRecorder

recorder = EpisodeRecorder(Path('events.jsonl'))
try:
    recorder.emit({'event': 'example', 'sim_time_s': 0.0})
finally:
    recorder.close()
```

## 结果含义

`result.json` 由 `recording/report.py:save_episode_report` 写入。调用时 world 仍可查询终态；回收错误随后可把结果改为 infrastructure_invalid。

| 字段 | 含义 |
|---|---|
| `outcome` | success / failure / timeout / expert_failed / client_aborted 或基础设施异常 |
| `valid` | 运行及记录条件是否有效，和任务成功是两回事 |
| `task_result` | 判分器状态、reason、metrics |
| `sim_time_s / wall_time_s / rtf / max_lag_s` | 仿真、墙钟及滞后统计 |
| `sampled_randomization / entity_specs` | 实际布局和实例参数 |
| `motion_statistics / timing_profile` | 规划与阶段耗时 |
| `lighting / render_settings_effective` | 实际灯光与 SDK 生效设置 |
| `video / video_size / camera_pose` | 视频文件、分辨率、相机姿态 |
| `ranking_eligible` | 当前专家实验为 false，不能冒充视觉模型排名 |

成功计数要求 `valid=true` 且 `outcome=success`。失败视频保留用于排查；训练筛选需另行检查任务结果和接触证据，不因文件存在就接纳。详见 [实验记录](../guides/testing.md#历史证据的适用范围)。

## 并行记录

`rbench.recording.writers.BatchFrameRecorder` 由并行环境管理多路帧与编码子进程；使用CLI配置接入，不在任务实现中创建。它与单环境 `FrameRecorder` 的队列和失败传播不同，不能用单环境的丢帧或阻塞语义推断并行性能。

## 任务拥有的图像处理

任务在渲染后绘制动态仪器数字会暴露`frame_processors`。处理器实现`attach(render_products)`、`process(view, rgb)`和`close()`。对于独立的VLA或多环境渲染器，它还实现`snapshot()`和`update_state(state)`。快照包含一个可信的仓库`factory`（`module:ClassName`）、构造函数`config`，以及分离的每帧`state`。无渲染器或注释器会跨越进程边界处理这些数据。

并行运行时会刷新呈现状态并使用 `visual_commands_at_capture` 发送它，同时将对象姿态包含在同一消息中。初始预热也使用此协议。渲染器在构造配置不变的情况下重用处理器，在捕获前更新状态，并在移除处理器时断开连接。这些快照是内部任务代码，而非外部策略输入接口。

单环境处理函数分别接收 `main` 和 `wrist` RGB 图像。拼接渲染通过 `batch` 按相机顺序传入全部视图，先是所有外部视角，再是所有腕部视角；策略观测和视频发布前，修改写入共享 RGB 缓冲。R-FOAM-01 将实例编号图映射到各视图，只修改该仪器中可见的数字表面颜色。深度、遮挡物、碰撞几何和判分不变。
