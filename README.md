# RBench

RBench 在 Isaac Sim / Isaac Lab 中实现具有时间压力的机器人任务。当前目录注册 44 个单臂任务：32 个基础任务和 12 个组合任务，使用 Panda、共用工作区、YAML 专家序列和 cuRobo 规划。注册任务不代表已经通过物理执行或实时性能验收。

32 个基础任务按当前顺序编号为 `01`–`32`，12 个组合任务保留编号 `36`–`47`。新的数字别名替代旧编号映射；历史录像仍保留录制时编号，跨版本引用使用稳定任务 ID。

稳定任务 ID、名称、编号和实现类统一维护在 `rbench/task/catalogue.json`。命令中使用 `C-TR-01` 等稳定 ID。

## 从这里开始

按以下顺序操作，每一步只在对应页面维护完整说明：

1. [安装环境](docs/source/installation.md)：获取代码，准备 Python 3.11、Isaac Sim / Isaac Lab 和独立 cuRobo 环境。
2. [下载资产](docs/source/assets/storage.md)：从HF下载资产，或复用已有本地资产库。
3. [快速上手](docs/source/quickstart.md)：检查配置，运行一个离线专家回合，查看结果和双路录像。

已有匹配环境和资产的 Linux 用户，可从仓库根目录运行：

```bash
source .venv-isaac/bin/activate
python -m rbench run --task C-TR-01 --seed 0 --mode offline --expert --device cpu --camera --planner-python .venv-planner/bin/python --planner-cache outputs/planner_cache --output outputs/c_tr_01_seed0
```

`.venv-*` 是示例环境名，需替换为本机实际路径；输出目录必须不存在或为空。CPU 指物理计算，渲染和规划仍需要受支持的 GPU。离线专家成功不代表实时策略性能达标。

Isaac 环境已有 USD，不要向其中安装 `usd` 扩展或独立的 `usd-core`。项目支持源码目录与 editable 安装；代码 wheel 不含外部资产，也不提供脱离源码目录的独立任务运行。

## 文档与开发

- [文档首页](docs/source/index.md)：配置、架构和接口。
- [任务目录](docs/source/tasks/index.md)：任务描述和验证记录的适用范围；12 个组合任务的概览见[组合任务](docs/source/tasks/compositions.md)。
- [贡献指南](CONTRIBUTING.md)与[任务模板](templates/task/README.md)：开发流程。
- [资产工具](docs/source/assets/import.md)：离线制作和检查。
- [背景杂物](docs/source/development/background-clutter.md)：十三类带 seed 场景的安装与验证。
- [资产发布](docs/source/development/asset-publishing.md)：资产与代码分别发布，来源和版本见资产发布说明。

## 检查与专家采集

配置检查、单元测试和原生任务回合是不同层次的验证。对应环境、命令和结果解释见[测试与验收](docs/source/guides/testing.md)。配置检查不会启动 Isaac，也不能证明物理抓取成功。

采集 HDF5 时，在 Isaac 环境安装 `dataset` 扩展，并使用 `python -m scripts.run.collect_hdf5`。参数、实际相机设置及 SSH 预览见[专家数据采集](docs/source/development/expert-hdf5.md)。分辨率与频率可能被任务或命令覆盖，以最终配置为准。

## 固定评测布局

固定布局是单环境评测的公共入口。各任务共用同一种布局格式。采集和回放使用相同的任务资产。

```bash
python -m rbench run --task C-TR-01 --scene warehouse --seed 0 --mode offline --expert --camera --save-layout --planner-python .venv-planner/bin/python --output outputs/ctr01-seed0
python -m rbench run --layout outputs/ctr01-seed0/eval_layout.json --mode realtime --expert --planner-python .venv-planner/bin/python --output outputs/ctr01-replay
python -m rbench run --layout outputs/ctr01-seed0/eval_layout.json --mode realtime --control-hz 20 --policy-factory policy.openvla_oft.client:create --planner-python .venv-planner/bin/python --output outputs/ctr01-oft
```

只有有效且成功的专家回合会导出 `eval_layout.json`。回放只需这一个布局文件，由任务按保存的配置和随机数状态原生初始化。相机和渲染沿用保存的配置。动作开始前核对场景、沉降后的物理初态、指令和外观状态，失败时中止并写出 `differences.json`。运行 OpenVLA-OFT 前按 [模型适配器说明](policy/openvla_oft/README.md) 启动推理服务。回放默认使用保存的动作频率。可以用 `--control-hz` 匹配模型的动作频率，物理和相机频率仍取自保存的布局。评测时给各模型传入同一份文件，用输出里的 `layout_id` 关联分数和录像。

## 验证边界

历史视频和实验只适用于其记录的源码、资产及配置版本，不能证明当前组合代码成功。完整任务回归、严格实时相机性能及通用视觉策略评测仍需对应实验。各任务限制见任务页；酸洗离线成功不代表实时运行有效。

## 许可

项目代码使用 Apache-2.0。外部资产保留原许可与署名，见[第三方声明](THIRD_PARTY_NOTICES.md)及资产包中的来源记录。
