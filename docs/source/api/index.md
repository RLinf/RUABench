# API 参考

按开发职责查找接口。本文中的签名来自当前源码；Sphinx 不导入 Isaac、不通过运行对象生成页面。

```mermaid
flowchart LR
    T[BaseTask 场景与判分] --> S[SceneSpec 声明]
    S --> W[BaseWorld 物理与观测]
    W --> R[RealtimeEnvironment 调度]
    R --> E[SkillSequence 专家]
    E --> D[Decision]
    D --> M[MotionExecutor]
    M --> W
    R --> O[记录器与结果]
```

箭头表示数据或调用关系。运行层拥有物理时钟；任务、专家、执行器和记录器不会自行调用 `world.step()`。

| 统一约定 | 含义 |
|---|---|
| `entity_id` | 同一场景内的稳定实体名称，如 `target_cube` |
| `position` / `position_m` | 默认世界坐标 xyz，单位 m；资产功能点可为局部坐标，必须看字段说明 |
| `orientation_wxyz` | 单位四元数，顺序 w、x、y、z |
| 关节位置 | 旋转关节 rad，平移关节 m；按显式关节名称或声明顺序 |
| `sim_time_s` | 仿真时间秒；规划计算和相机耗时用墙钟记录 |
| `DictConfig` | 配置；装配后只读。状态、目标及结果使用各自的数据结构 |

```{toctree}
:maxdepth: 1

task
world
scene
expert
motion
recording
```
