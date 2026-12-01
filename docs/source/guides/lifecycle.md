# 生命周期与资源回收

本页描述单环境路径，一会话运行一个回合。并行路径及其回合重置能力见[运行配置](../configuration/execution.md)。`RealtimeEnvironment.run()` 是一次性入口；不能直接对同一实例连续调用以复用 Isaac、规划器或录像资源。

```mermaid
stateDiagram-v2
    [*] --> Configured: 加载、检查和冻结配置
    Configured --> Built: 启动 Isaac，创建场景
    Built --> Reset: 任务与机器人初始化
    Reset --> Running: 规划暖机后开始计时
    Running --> Finalizing: 成功、失败、超时或取消
    Configured --> Cleaning: 初始化异常
    Built --> Cleaning: 资源或场景异常
    Running --> Cleaning: 执行异常
    Finalizing --> Cleaning: 写盘完成并保存报告
    Cleaning --> [*]: 关闭所有已取得资源
```

## 所有权

```mermaid
flowchart TD
    R[runner] --> S[SimulationSession]
    S --> A[Isaac 应用]
    S --> W[World 与 Managers]
    R --> Q[ResourceScope]
    Q --> E[事件记录线程]
    Q --> V[视频编码线程]
    Q --> M[MotionExecutor 与规划进程]
    R --> T[RealtimeEnvironment 单回合调度]
```

`ResourceScope` 防止同一资源重复登记，并尽力关闭所有资源，不能因一个关闭异常跳过后续资源。初始化失败也进入清理路径。完整方法签名见 [世界 API](../api/world.md)和[记录 API](../api/recording.md)。

## 正常退出

1. 运行层停止本回合并回收运动/规划资源。
2. 入口关闭图像和事件记录器，确认后台写入结束。
3. 保存 `result.json`；编码失败不能被当作有效成绩。
4. finally 关闭 ResourceScope 和 SimulationSession。

`stop()` 请求取消，在循环边界观察；它不会把任务结果改成成功。关闭错误通过异常与诊断文件保留。批量脚本另外记录退出状态和清理错误；失败回合的视频与日志保留供排查。
