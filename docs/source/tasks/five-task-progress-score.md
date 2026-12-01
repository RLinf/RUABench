# 五任务的子任务进度分

采用 PR #144 的整数评分接口：`check_subtasks(state)` 每步检查，`verify` 用同一份
检查决定状态，`calculate_score` 返回总分与明细。`TaskResult.score` 和
`info["score"]` 均为 0–100 整数，稀疏成功 reward 不变。

| 任务 | 子任务权重 |
| --- | --- |
| L-TITRATE-01 | T1 终局杯口对准并保留样品25；T2 剂量达标35；T3 混匀及残余20；T4 松手、稳定、关阀10；T5 连续完成10 |
| L-EXTRACT-01 | E1 实际倒入漏斗20；E2 回收量及纯度50；E3 清空源杯、关阀、接收杯就位20；E4 连续完成10 |
| BOOK-EXTRACT-01 | B1 邻书保护25；B2 目标书取出平放释放35；B3 邻书直立稳定30；B4 连续完成10 |
| BASKET-RECOVER-01 | R1/R2/R3 当前合规球至少1/2/3个各30；R4 篮筐就绪且连续完成10 |
| C-EXTRACT-TITRATE | C1 实际倒入漏斗15；C2 分液质量及停流25；C3 同杯就位20；C4 滴定及混匀质量30；C5 两阀释放、连续完成10 |

各项内的条件全部成立才取得该项权重。每步重算当前分，不累加，不因反复进出目标
区域重复得分；条件失效撤分，恢复后可重新获得。最终连续保持条件仍使用原任务门限
和计时逻辑。L-TITRATE-01 已有的终局锁存不变，终止后保留当时的结果和分数。
其余任务的正式回合由运行器在终态停止，失败时保留当时有效部分的分数。

E1/C1 的过程分要求源杯剩余<1mL、实际累计接收≥79mL、倒样累计洒失≤1mL。
这些门限用于过程分，不新增整任务成功条件，也不强制五阶段顺序解锁。
**原生 SUCCESS 一律结算100分。** 例如 C1未满足但原生成功，C1依然显示未通过、
贡献0分，其余项合计85分，成功结算额外补足15分。不能从100分倒推每个过程项均完成。

## 读取示例

```python
result = task.evaluate(state)
score = result.score                 # 0..100 integer
passed = result.metrics["subtask_C1"] # bool: this subtask currently passes
points = result.metrics["score_C1"]   # 0 or 15; not an independent 100-point reward
adjustment = result.metrics["score_completion_adjustment"]
# sum(score_<subtask>) + adjustment == result.score
```

SDK中同样通过 `info["metrics"][env_index]` 读取明细。原生化学、几何及历史指标继续保留。
非成功的总分最多90分，最后10分只在原生整任务成功时获得；未完成E1/C1等过程分的
成功回合使用补足分满足统一100分约定。

原归档JSON及其 `proposed_score` 保留历史含义；新运行的测试报告统一读取原生分，以 `TaskResult.score`
为准。以 `tests/unit/test_five_task_scores.py` 验证部分完成、条件失效恢复、计时重置、
失败保留部分分、成功统一100分以及滴定终态锁存。几何判定及物理资产本次不改动。

L-TITRATE-01 的T1只在原生终止步结算：成功或失败终止时，当前杯口对准且样品仍保留才得25分。
运行中即使对准也为0分；原生接液几何检查、成功保持时间和样品丢失判定不变。
因此滴定在运行中的最高分为65分，其余任务最高90分。提前中断或截断而未调用原生终止判定不会结算T1。

E2 回收进度改为比例计分：杂质<2mL时，`floor(50 * clamp(target_recovered / 0.72, 0, 1))`；
杂质≥2mL时为0分。0.36回收得25分，0.72得50分。原生E2通过与成功仍要求回收严格>0.72；
因此边界0.72可能得到该项50分但尚未通过，明细保持分数与通过状态分开。倾倒损失后按当前保有量重新计分。

报告适配器 `scripts/reports/task_subtasks.py` 只读取原生得分和通过标记，不重新执行判定，也不重算分数公式。
公共计分层只聚合任务提供的分项；二值项使用默认权重，比例项由任务覆盖 `_subtask_points`。
任务每次 `check_subtasks` 更新 `_score_metrics`，同一次评估的 `calculate_score` 读取这份快照；报告读取返回结果，不依赖再次推进计时。
