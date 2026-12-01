# 离线资产准备与整理

现有任务继续沿用运行加载器。这里的工具用于离线生成、转换和打包当前资产；资产检查在相邻的 `../check_assets/`，环境运行在 `../run/`，结果报告在 `../reports/`。

完整命令、输入清单、目标格式和验证要求见[资产整理工具指南](../../docs/source/assets/import.md)，包内文件职责见[资产总览](../../assets/README.md)。

| 文件 | 当前职责 | 使用边界 |
| --- | --- | --- |
| `asset_bulk.py` | 整理已有 USD 包，复制依赖并本地化引用 | 推荐的分层整理入口；需已有 `asset.json` 和可解析的 USD，不转换任意原始网格 |
| `asset_readable_names.py` | 整理候选文件名并同步引用 | 目标须已存在；修改候选前备份到外部输出目录 |
| `asset_supplement.py` | 根据显式清单或覆盖审计补整理 | 使用 `--manifest` 或 `--audit`，数量来自输入 |
| `asset_batch.py` | 首轮批次的打包和对照实现 | 保留复现用途；新批次优先用 `asset_bulk`，不能随意混用结果与队列 |
| `../check_assets/asset_bulk_gpu.py`、`../check_assets/asset_batch_gpu.py` | 读取对应批次队列，做新旧渲染及短功能对照 | 需要 Isaac/GPU；不等于正式机器人任务验收或多卡性能认证 |
| `../check_assets/asset_package_audit.py` | USD 结构、材质和物理对照函数 | 由整理器调用，没有独立审计 CLI |
| `asset_intake_mvp.py`、`source_formats_mvp.py` | 受限来源格式导入/核对函数 | Python 辅助模块，没有通用转换 CLI；限制见主文档 |
| `asset_candidate.py` | 创建可编辑的新版本 | 会调用 `Flatten()`；只在有意展开 USD 层时使用，分层迁移使用 `asset_bulk` |

在已有 USD Python 依赖的环境中，从项目根目录执行：

```sh
python -m scripts.build_assets.asset_bulk --help
python -m scripts.build_assets.asset_bulk \
  --root /path/to/RBench \
  --manifest /path/to/package-list.json \
  --output /path/to/artifacts/batch \
  --workers 12
```

源包和新候选目录位于 `--root` 内；报告目录位于工作树外。批处理拒绝覆盖源包或已存在的新目标。并行数根据实际 CPU 配额、内存与 I/O 设置。

成品统一使用 `asset.usd` 入口，内部可保留 USD 子层、贴图和材质依赖。文件名使用用途、外形和版本；哈希只用于校验记录。整理不会自动登记新包、切换正式任务、补造功能标注或证明机器人成功。

`feed_assets.py`、`../check_assets/inspect.py`、`package.py`、`../check_assets/check_usd_assets.py` 等既有工具沿用各自入口。包检查不能代替物理和任务验收。任务配置见[clean/random 指南](../../docs/source/configuration/task.md)。

## 选择性跟踪和杯搜索模块

维护的离线作者模块包括`selective_search_assets`、`track_obstacle_assets`、`cup_obstacle_variants`和`catch_track_pools`。它们的输入布局、所需的许可证参数以及完整的命令文档在[任务和资产指南](../../docs/source/tasks/CUP-SEARCH-01.md)中。这些模块会生成标准的`asset.usd`包供现有加载器使用。它们不会启动模拟器。历史上的杯赛成绩、处理过的杯子和低磁盘空间需要显式选择`--include-historical`选项，并且被排除在维护的池子之外。

## 可搬杂物与挡板尺寸变体

`interaction_assets.py` 为反弹、揭杯找球和戴帽场景派生候选成品，复用现有加载器。
从项目根目录使用模块入口：

```sh
python -m scripts.build_assets.interaction_assets --help
python -m scripts.build_assets.interaction_assets --assets /path/to/RBench/assets
```

命令生成或重建三个挡板宽度包和一个动态杯包，并更新资产登记表；不会启动仿真或
自动登记任务通过。源模型、材质、碰撞及来源许可通过依赖清单保留。
运行任务直接使用成品，无需重复执行生成命令。
目录、共享池、随机化和当前未通过项见[任务与资产说明](../../docs/source/development/background-clutter.md)。
