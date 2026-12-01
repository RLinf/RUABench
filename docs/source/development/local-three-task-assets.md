# 多任务资产集成

`DRAWER-DISPATCH-01` (任务45)，`W-CUP-RESCUE-01` (任务46)，以及`L-COLD-CRYSTALLIZE-01` (任务47) 使用连续的目录编号；它们的稳定任务ID和名称保持不变。PR #83 已与后续的水渲染、共享过程、基于种子的布局和专家修复整合。结晶过程位于`rbench/task/shared/cold_crystallization.py`。

资产通过私有数据集 `EDuoLong/Rondo` 分发，下载方法见[资产下载说明](../assets/storage.md)；不要将 PR #83 中的较旧资产叠加到当前发行版上。 随附的 `local-three-task-assets.json` 记录了历史 PR 载荷以供追溯，而不是当前的下载清单。 请遵循 [资产发布指南](asset-publishing.md) 来发布后续的资产更改。

CPU测试检查任务谓词、接触历史和校准合同。需要单独验证集成版本中的专家成功率。
