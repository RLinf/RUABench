# 添加一个本地任务

这是完整的**开发示例**，没有注册为正式基准任务。它复用仓库工作区、Panda、相机以及 YAML 抓取与放置序列，将一个方块放入一个容器。附带的 test_task.py 仅供开发参考，可在不启动 Isaac 时检查配置、重置和判分。本示例尚未验证实际接触操作能成功。

## 1. 请复制具体的任务Python代码和YAML配置文件。

从仓库根目录运行此跨平台的Python命令。该命令拒绝覆盖现有文件：

```bash
python -c "from pathlib import Path; import shutil; pairs = [('templates/task/task.py', 'rbench/task/tasks/example_pick.py'), ('templates/task/task.yaml', 'rbench/task/config/EXAMPLE-PICK-01/task.yaml')]; assert not any(Path(dst).exists() for _, dst in pairs), 'Example files already exist'; [(Path(dst).parent.mkdir(parents=True, exist_ok=True), shutil.copyfile(src, dst)) for src, dst in pairs]"
```

| Source | Destination | 需要编辑的内容 |
| --- | --- | --- |
| [task.py](task.py) | `rbench/task/tasks/example_pick.py` | 初始状态、失败规则和成功规则 |
| [task.yaml](task.yaml) | `rbench/task/config/EXAMPLE-PICK-01/task.yaml` | 资产、摆放位置、参数、专家和环境覆盖 |

路径属于声明的 YAML 文件。YAML 模板在 `rbench/task/config/<ID>/` 目标路径下包含资产路径，请在加载前将其复制到该路径。参考资产是共享的配方；不会复制或下载任何网格。

## 2. 注册一次（首次使用时）

在现有的 `rbench/task/catalogue.json` 中添加一条记录。请使用下一个编号，并保持现有条目不变。

```json
{
  "number": 38,
  "task_id": "EXAMPLE-PICK-01",
  "name": "Example cube placement",
  "class": "rbench.task.tasks.example_pick:PickTask"
}
```

内部注册表直接读取此文件。无需进行安装刷新或设置项目入口点。

无需对`runner`、配置加载、`world`或序列运行器进行任何更改。要重命名示例，请在其类、YAML文件、YAML目录、相关测试引用和分类表条目中更改其ID。如果重命名其模块，则需更新导入路径。

## 3. 不使用Isaac进行检查

```bash
python -m rbench run --task EXAMPLE-PICK-01 --check-config
python -m rbench run --task EXAMPLE-PICK-01 --resolve-only --output outputs/example-pick-config
```

Inspect `resolved.yaml`: 解析后的配置中的房间、机器人、相机和资产声明应与预期场景匹配。静态配置检查不验证滞留时间、重置、物体丢失或实际物理抓取。

## 4. 使用Isaac运行

先安装[项目指南](../../docs/README.md)中的外部资产，再使用具备 Isaac 的 Python 环境：

```bash
python -m rbench run --task EXAMPLE-PICK-01 --panda-usd /path/to/panda_instanceable.usd --seed 0 --output outputs/example-pick-native
```

模板使用了共享的HDR配置文件在`rbench/configs/rendering.yaml`；请使用`--hdr`选择其他纹理。检查`result.json`中的`valid`和`outcome`；审查`review.mp4`以查看接触情况。每个运行应使用一个新的输出目录。内部成功只有通过此步骤才能得到验证。

## 在哪里进行个性化定制

保持每个任务的场景声明、采样和评分都在其单一的实现模块中。将其默认选择和命名选择放在一个task.yaml文件中。使用`rbench/task/shared/configuration.py`进行任务和变体的扁平化组合，以及`rbench/env/scene/scene_manager.py`进行共享的USD加载。重用现有的专家模块；不要添加单独的样本适配器或运行时。

- 规则：`parameters` 按 `DictConfig` 使用，允许字段由 `PickTask.config_fields` 声明。任务约束写在 `validate_config` 中，无需增加加载、解析或恢复包装。
- 对象：`entities` 和 共享配方。为每个实体的 `parameters` 固定任务特定的尺寸和质量；不要通过修改共享配方来配置特定任务。
- 环境：`overrides.camera`、`overrides.runtime`、`overrides.robot` 等
- 目标：同时更新任务和专家 `object_id` / `target_id`。测试检查一致性；评估器永远不会读取专家阶段。
- 连续过程：重写 `update(state, dt)` 以返回设备命令。运行时管理物理行为和超时；普通的拾取和放置操作无需重写。

该示例没有初始抖动，并使用了共享场景中的固定传送带。请参阅[BaseTask](../../rbench/task/base.py)了解接口信息，以及[贡献指南](../../CONTRIBUTING.md)获取其他更改详情。
