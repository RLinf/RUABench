# 配置加载、继承与路径

## 配置指南

配置内部使用 OmegaConf 的 `DictConfig`。入口加载一次，完成合并、资产解析、相机朝向计算和业务检查后冻结；Manager 直接使用结果。

```mermaid
flowchart TD
    A[task.yaml 默认与 variants] --> B[加载声明与相对路径]
    C[公共对象 YAML] --> D[OmegaConf 合并]
    E[defaults 选定的对象 YAML] --> D
    B --> D
    F[CLI 显式参数] --> D
    D --> G[检查基础输入]
    G --> H[展开场景、资产与相机派生朝向]
    H --> I[任务及跨模块业务校验]
    I --> J[只读 DictConfig]
    J --> K[Managers 直接使用]
    J --> L[保存 resolved.yaml 供查看]
```

## 覆盖顺序与路径

公共默认值 → `defaults` 选定文件的显式字段 → 任务和变体覆盖 → CLI。字典合并、列表整体替换；变体不能改变 `task_id`。资产参数覆盖采用完整字段替换，不能把部分 `parts` 列表当成按名称修改。

| 写法 | 路径依据 |
|---|---|
| `defaults.camera: camera.yaml` | `rbench/configs/` |
| `defaults.camera: ./camera.yaml` | 声明它的任务/变体 YAML 所在目录 |
| `parameters.usd_path`、`asset`、`hdr` | 所属声明文件，在合并前定位 |
| `--output`、`--hdr` | 命令的当前工作目录 |

布尔写 `enabled: false`，不要加引号；`"false"` 是字符串。坐标使用数值列表。内部不反复字典/数据类往返；需要 Tensor、Path 或普通容器时在 SDK/记录边界转换。




## 任务 YAML 与实例覆盖

任务配置使用[单文件与命名变体](task.md)：`task.yaml` 保存默认配置，并在 `variants` 中声明支持的变体。历史独立的 task_random.yaml 已合并，不作为当前新增任务的模板。以下基础字段与实例覆盖规则继续适用。

## C-TR-01 声明

```{literalinclude} ../../../rbench/task/config/C-TR-01/task.yaml
:language: yaml
```

| 分组 | 责任 |
|---|---|
| task_id | 与 catalogue.json 和 Python 类一致的稳定任务ID |
| defaults | 选择公共场景、相机等配置文件 |
| parameters | 任务规则与过程参数，例如带速和稳定持续时间 |
| randomization | 各任务实际实现的采样范围 |
| asset_pool | 已适配任务的按物体候选；按该任务的 seed 和采样规则选择 |
| layout | 将已有独立位置或原生采样器参数写成可读声明，不新增采样行为 |
| appearance / lighting / distractors | 声明已支持的额外变化，不能通过开关启用尚未适配的功能 |
| entities | 物体 ID、角色、初始布局、资产引用及实例参数 |
| expert.steps | 技能顺序与参数；不代替任务判分 |
| overrides | 环境、运行或规划等对象的任务级覆盖 |

任务期限由 `runtime.max_sim_time_s` 唯一定义。入口向任务派生 `timeout_s`，不要在任务 parameters 中重复写它。

## 质量覆盖不会修改共享资产

```mermaid
flowchart LR
    A[共享碗参数：0.5 kg] --> B[任务 A：mass_kg 0.08]
    A --> C[任务 B：沿用 0.5]
    B --> D[实例 A：0.08 kg]
    C --> E[实例 B：0.5 kg]
```

例如修改 W-U01 碗实体 plate 的 `parameters.mass_kg`，只影响当前场景实例。`expand_entity()` 复制资产默认值后覆盖；`apply_instance_physics()` 写入 USD 实例层，不改共享文件。

尺寸参数有不同含义：改 `half_size` 不能自动使已有 USD 的网格缩放。需要对应预制模型与正确标注；详见[场景与资产](../assets/scenes.md)。

## 变体

默认入口读取 `task.yaml`；只有该文件声明了 `variants.random` 时才使用 `--variant random`。资产款式和 seed 不各建一份 YAML，候选放入任务支持的资产池。诊断机位或时限覆盖也应使用当前配置解析器支持的结构，不能假设任意任务都提供 `review` 变体。

变体解析和随机化边界见[任务配置与随机化](task.md)，相机字段见[相机配置](capture.md)。历史任务页中的独立变体文件名仅用于定位当时证据；复现前应对照当前配置和源码。


需要独立诊断变体时，在任务文件已有 `variants` 映射中合入下面的 `review`，保留其他变体。当前文件组织采用单文件；`read_task_layers()` 仍有同级 `task_review.yaml` 的兼容回退，不能把“仓库不再提供旧文件”说成“解析器不支持旧文件”。新示例使用单文件结构：

```yaml
variants:
  review:
    overrides:
      camera:
        width: 960
        height: 720
      runtime:
        max_sim_time_s: 40.0
```

这是示例诊断配置，不是现成的正式验收组合；时限覆盖也不适用于改变正式任务标准。先保存完整任务副本并用 `--config /path/to/task.yaml --variant review --check-config` 检查选择结果。未显式选择 `review` 时默认值不改变。这里保留原说明的相机/时限覆盖能力，并将其改为当前单文件语法。
