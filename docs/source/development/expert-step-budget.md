# 历史专家环境步骤预算

找到最长的成功任务记录是 `R-ELECTRORECOVERY-01`：371.206 模拟秒，相当于 **185,603 环境步数（采样频率为 500 Hz）**。PR 61 的集成报告记录了种子 0 和 1 的情况。这步计数是从报告的模拟时间转换而来的。一份单独的先前电恢复报告直接记录了 **185,593 物理步骤** 和 371.186 秒。

这些是历史离线专家运行，专家可读取内部状态，规划期间暂停仿真。它们没有测量 VLA 推理延迟，也不是当前源码的新回合。该历史扫描覆盖移除头盔前 47 个任务 ID 中的 26 个；本次扫描没有记录的任务单独列出，不代表其他位置一定没有专家运行记录。

对于初始VLA实验，一个临时的公共限制是**400,000环境步骤**，这相当于800秒（500 Hz）。这超过了历史上的最大成功次数和现有最大配置预算（`WORD-ASSEMBLY-01`：325,000步 / 650秒），对此扫描未找到任何成功的专家记录。使用`--steps 400000`来选择它。现有的任务预算在时长上保持不变，并已更新为`max_env_steps`。最终的基准预算应与当前头专家和VLA运行中的每个任务及代表性种子进行确认。扩展任务预算不会影响先前皮带输送机的出发时间，也不会移除特定任务的失败条件。

Sources:

- [PR 61 实际仿真验证记录](../_static/pr61-integration-validation.json)，`/native/episodes_detail/8` 和 `/native/episodes_detail/29`。
- [早期电解回收验证](../_static/electrorecovery-validation.json)，对应 `/native` 和 `/native_configuration`。
- [机器可读扫描和覆盖范围](expert-step-budget.json)。

从仓库根目录重现文档扫描：

```bash
python -m scripts.reports.expert_step_budget --output docs/source/development/expert-step-budget.json
```

历史扫描文件按生成时的任务目录保留，其中可能包含已停用的头盔任务，不能用作当前可运行任务清单。当前任务以 `catalogue.json` 为准。
