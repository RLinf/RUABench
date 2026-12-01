# 架构与执行

## 目录职责

```text
RBench/
  rbench/
    cli.py, runner.py       命令入口与一次配置装配
    configs/                 七组公共 YAML；curobo.yaml 补齐运动默认值
    task/                    注册表、任务代码和任务 YAML
    env/                     World、机器人、相机、场景和 SDK 接入
      scene/                 objects.py、mechanisms.py、scene_manager.py 等
    experts/                 原子操作与一个 YAML 序列解释器
    motion/                  目标、独立规划进程、轨迹执行与反馈
    runtime/                 时钟、回合调度和资源回收
    recording/               配置、事件、状态视频与结果
    utils/                   确有多个消费者的通用工具
  assets/                    USD、纹理、参数文件、标注和索引数据
  scripts/build_assets/            离线资产准备工具
  templates/task/             新任务模板
  tests/                     软件检查
```

`assets/` 保存数据；`env/scene/` 保存加载及操作这些数据的代码。专家决定做什么，运动模块完成规划和执行；任务自己判分，不能以专家阶段代替成功条件。

## 一次启动经过什么

```mermaid
sequenceDiagram
    participant CLI
    participant Runner
    participant Task
    participant World
    participant Runtime
    participant Planner
    CLI->>Runner: 转发显式命令行参数
    Runner->>Runner: resolve_episode：YAML 合并、校验、资产解析、冻结
    Runner->>Task: 采样及资源预检查
    Runner->>World: SimulationSession 启动 Isaac
    Runner->>Runtime: 创建专家、记录器和回合调度
    Runtime->>Task: sample_episode(seed)
    Runtime->>World: build(scene_spec)，reset()
    Runtime->>Task: reset(context, Random(seed))
    Runtime->>Planner: 启动并暖机
    loop 每个物理步
        Runtime->>Runtime: 处理专家决定及规划反馈
        Runtime->>Task: update(state, dt)
        Runtime->>World: apply_devices，step(dt)，get_state
        Runtime->>Task: evaluate(state)
    end
    Runtime-->>Runner: EpisodeResult
    Runner->>Runner: 关闭记录器、写报告、回收资源
```

配置装配和运行准备会分别进行采样。采样使用同一 seed，应保持确定性；不能在 `sample_episode()` 中启动资源或依赖系统时间。

## 单环境 realtime 主循环示意

```python
state = world.get_state()
while not finished:
    motion.update(state)
    decision = expert.step(state, motion.feedback(state))
    handle_decision(decision)
    world.apply_devices(task.update(state, dt))
    world.step(dt)
    state = {**world.get_state(), **task.state_fields()}
    result = task.evaluate(state)
    if camera_boundary:
        frame = world.capture()
        recorder.submit(frame, state['sim_time_s'], block=False,
                        labels=task.video_labels(state))  # realtime 不等待录像队列
```

示意省略了调度和错误处理，不是可直接执行的脚本。上述 realtime 路径等待新的规划结果时仍进入物理步；传送带和过程模型继续变化。`wait` 保留活动动作，`cancel` 中止动作。接触完成检查可以每步触发，技能内常规决策间隔默认为 0.05 s。

特权 offline 在规划等待期间暂停物理、过程和仿真时钟，详见[时间与频率](timing.md)。并行执行另见[运行配置](../configuration/execution.md)。

## 哪些接口需要扩展

| 新需求 | 修改位置 | 一般无需修改 |
|---|---|---|
| 新任务的过程与判分 | 任务类、任务 YAML、catalogue.json | 主循环、通用报告 |
| 新的原子操作 | experts 中所属操作文件及 SKILLS 登记 | 任务装配入口 |
| 普通预制 USD | 资产声明、实例参数、必要标注 | 新建几何创建器 |
| 新相机机位 | 独立相机 YAML、任务 defaults | CameraManager |
| 新机器人或模型服务 | 当前尚需扩展控制与运行接口 | 不能仅换 USD 或 policy 字符串 |
