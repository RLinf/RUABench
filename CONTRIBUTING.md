# 为 RBench 贡献代码

使用 Python 3.11，在源码目录执行 `pip install -e '.[dev,usd]'` 准备软件检查环境；实际仿真另行安装 Isaac Sim / Isaac Lab。按 [README](README.md) 下载已有资产，任务启动时直接加载这些预制资产。

## 职责划分

| 地点 | 责任 |
| --- | --- |
| `rbench/task/catalogue.json` | 任务编号、稳定ID、显示名称和实现类名称 |
| `rbench/task/tasks/` and `rbench/task/config/<ID>/task.yaml` | 每个任务有一个实现和一个YAML文件；采样、处理和评分 |
| `rbench/env/scene/` | 共享场景加载、对象、机制和接触信息 |
| `rbench/experts/` and `rbench/motion/` | 观测衍生的目标、执行、规划和碰撞处理 |
| `rbench/runtime/` and `rbench/recording/` | 环境生命周期、并行调度、时间和保存结果 |
| `scripts/build_assets/` and `scripts/check_assets/` | 显式离线资产生产和检验 |
| `scripts/run/` and `scripts/reports/` | 官方运行器编排和报告从保存结果生成 |

## 添加或更改任务

使用现有的[任务模板](templates/task/README.md)和[任务指南](docs/source/guides/new-task.md)。添加一个任务Python模块、一个任务YAML文件以及现有目录中的一个新条目。保留现有条目和编号，附加新的条目。对这个内部任务列表所做的更改不需要重新安装项目。

类路径使用 `module:ClassName`，注册表在创建任务时导入该类。项目安装信息不承担任务注册功能。单次、批量和端到端（e2e）测试均通过 `python -m rbench run` 执行任务。

仅当多个当前任务需要时才重用共享实现。保持随机选择在任务或环境的随机流中，并以种子方式初始化。在结构重构期间保留碰撞、抓取、接触和评分行为。

## 资产和封装

资产分别在HF中分发，并且仍然保留在检出目录的`assets/`目录下。资产制作工具是离线开发工具。在生成新资产时，保留来源引用、许可证、相对依赖关系和任务的物理属性。

查看[场景与资产开发](docs/source/assets/index.md)和[离线组织工具](docs/source/assets/import.md)。资产的成功导入或预览并不能证明存在物理交互或专家完成。

打包仅使用`pyproject.toml`。分发包包含Python代码、所需任务/公共YAML文件、任务目录、渲染的C++源码以及许可证通知。它们不会捆绑HF资产或重写YAML中的资产路径。对于发布构建，请使用干净的临时源目录；离线脚本、模板和完整文档从Git获取。

## 验证方法

```bash
ruff check rbench tests scripts
ruff format --check rbench tests scripts
python -m rbench run --task C-TR-01 --check-config
```

使用现有功能测试来验证有意义的行为变化。对于任务执行，在Isaac 环境中运行 `RBENCH_TEST_TASK=C-TR-01 RBENCH_TEST_SEED=0 python -m pytest tests/e2e -q`。保留失败的运行记录，并声明种子、配置和实际结果。静态配置检查、预览、任务完成和实时性能分别作为独立的验证记录。
