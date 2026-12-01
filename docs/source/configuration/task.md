# 任务实体、资产选择与随机化

## 场景与实体

公共 `rbench/configs/scene.yaml` 默认 `kind: warehouse`，工作区入口为 `assets/scenes/warehouse/configs/warehouse_workcell.yaml`。`imports` 是额外USD引用，`entities` 是可参与状态/判分的对象声明，`bindings` 绑定预加载对象；加载和实例覆盖见[场景接入](../assets/scenes.md)。旧source/layout_key/outfeed等字段不作为当前公共默认字段。

## 在任务或变体中修改

```yaml
defaults:
  scene: ../../../../assets/scenes/warehouse/configs/warehouse_conveyor.yaml
```

保存后使用 `--check-config` 查看最终值；仅改公共 YAML 时，任务、变体或 CLI 仍可能覆盖它。


## 任务配置与随机化

当前每个任务只有一份 `task.yaml`。默认配置直接写在文件内；如果 `variants` 中声明了 `random`，使用 `--variant random` 选择它。不同任务支持的变体和覆盖字段以该文件为准，完整历史配置通过 `inherit: false` 保持独立。

```text
rbench/task/config/<ID>/
└── task.yaml           # 默认配置与 variants.random 等命名选择
```

例如，保留的 W-U08 可以使用：

```sh
python -m rbench run --task W-U08 --seed 0 --resolve-only --output /path/to/default-config
python -m rbench run --task W-U08 --variant random --seed 0 --resolve-only --output /path/to/random-config
```

配置解析只检查配置与场景声明，不启动 Isaac，也不证明机器人能完成任务。任务默认入口本身可以包含位置、物体或题目的随机化；变体是否另外改变外观、光照或其他字段，应查看该任务声明，不应推断所有任务相同。

`asset_pool`、`layout`、`appearance`、`lighting` 和 `distractors` 等字段仅适用于实际声明它们的任务。资产候选或别名能否使用，也以对应任务的当前 YAML 为准。重放应记录任务英文 ID、变体、seed、最终配置、代码和资产版本。

此前 W-U05、W-U13 的接球双配置和具体命令已随任务退役，不作为当前运行入口。历史实验记录的数字编号不会随当前任务表变更，请按英文 ID 对照。

## 公共渲染随机化

没有显式选择 `defaults.rendering` 的任务会自动继承 `rbench/configs/rendering.yaml`，不需要在每个任务中复制材质和 HDR 参数。
当前注册任务默认均启用桌面、墙面和地面材质随机化；HDR 从共享目录采样，同一批并行环境共用一盏固定强度的 DomeLight。
`appearance.enabled` 控制表面材质，`background.random` 控制 HDR 贴图；显式 `--hdr` 固定 HDR。
每个环境的任务资产、布局和表面材质按自己的 seed 采样，HDR 按批次 seed 选择一次。

任务中的 `asset_pool` 定义兼容的任务物体候选；没有候选池并不表示环境外观未随机化。
任务中的 `randomization` 保留该任务支持的位置、题目、数量等采样；`lighting` 只用于额外补光灯，不是 HDR 开关。
没有已适配的候选或位置范围时，不凭空增加任务资产和几何随机化。

任务配置目录只存放任务 YAML，以及实际共用的 YAML 数据。说明、资产审核和历史证据位于 `docs/` 与资产来源记录中，不作为运行时开关或验收标记。

## 随机数生成器

每个环境只用传入的 seed 初始化一次标准 `Random`。任务资产、补光、桌面/墙面/地面材质及任务位置按固定调用顺序使用同一个生成器；不再派生子种子或为每个部件重建生成器。配置解析先选择成品资产和环境材质，并保存内部随机状态；任务从该状态继续采样，重置位置也沿用同一个生成器。

HDR 使用批次 seed 单独选择一次，所有并行环境共享该结果。相同代码、配置、候选顺序和 seed 可复现；增加随机调用或调整候选池后，后续选择会随之变化。旧 seed 的具体选择序列不再兼容。

## 任务级外观与补光

公共渲染配置的 `appearance.enabled` 控制桌面、墙面和地面材质；任务 YAML 中的同名字段只对已支持的任务适配器生效，目前仅支持 `catch_surfaces`，不是所有任务物体外观的总开关。未适配任务中的 `false` 声明不会关闭公共环境材质随机化。

任务级 `lighting.enabled` 只控制 `intensity_scale` 对额外补光灯的倍率采样，不控制 HDR，也不关闭补光灯。`C-TR-01` 还保留任务自身的 `light_scale_range`，同样会缩放补光；因此该开关不是全部灯光随机化的统一开关。

HDR 使用目录选图、固定配置强度和共享 DomeLight，与所对照的 RoboDojo Background 路径一致。额外补光仍采用本仓库的固定矩形灯和强度倍率；RoboDojo Light 支持的灯型、位置、朝向、颜色、色温和尺寸随机化尚未完整对齐。仓库几何保持固定，墙面替换材质的方式也不同于随机选择整间房间 USD。


## 候选迁移、重放与接触证据

以下整合旧接球配置指南中仍通用的检查方法。读取候选时须一并检查实际支持的 `asset_adaptations` 抓放参数与配方；组合数量不证明每组均有可用的指尖空间。显式资产选择只固定选择，布局仍按任务与 seed 采样。每个 seed 重新解析并创建场景；复用旧场景会遗漏候选几何变化。旧 `task_groups.asset_selection`、独立部件随机流及 W-U05/W-U13 别名是旧接口，不保证现行解析仍提供这些字段。

模式配对需比较解析后的资产、基础布局和规则；当前同一个顺序 RNG 会使新增随机调用影响后续选择，不保证旧版 clean/random 的配对结论自动成立。碰撞失败、真实双指接触、任务完成与人工结论分别记录。`source_validated` 只标识来源证据，不等于新配置全矩阵通过。

旧接球试点（2026-10-24，CPU PhysX、离线专家、seed 0）的接触数据仅作为方法来源：W-U05 B+00007 在 clean/random 两次搬运各143个离桌样本满足双指杯柄接触；W-U13 B 在两种模式和旧配置中均27.596秒漏接，552个状态记录一致，各252个抬杯样本有双指接触，整体未通过。它们不是 final 第26–27页 C-MOVING-CUP-WATER 的成功证据，也不恢复退役入口。

该试点还对旧配方摘要不一致做过721个节点属性/材质/关系、354片碰撞和968球包络对照，确认一致后才更新摘要；这不是允许跳过依赖校验。现行资产版本与物理接口须独立验证，迁移边界见[配置迁移说明](task.md)。


## 随机化与种子

PR13的29个任务先看[clean/random YAML](task.md)：两种模式都保留各任务已有的资产、位置与内容采样；random 只增加显式支持的显示变化。下面以 C-TR-01 的原生参数解释底层采样，不代表所有任务都支持同一组随机项或同一位置范围。

相同 seed 和相同配置产生可重复采样；不同 seed 不保证每个参数都变化。固定范围、只有一个候选的列表，始终得到相同值。

```mermaid
flowchart TD
    A[回合 seed] --> B[独立采样流：物体、机器人、光照、背景、干扰物]
    B --> C[SceneSpec.sampled]
    B --> D[reset 初始操作物位姿]
    C --> E[布局与光照装配]
    D --> F[真实物理执行]
    E --> G[报告 sampled_randomization]
```

| C-TR-01 参数 | 当前行为 |
|---|---|
| pickup_jitter_m | reset 时方块 XY 初始扰动 |
| box_jitter_m | 容器 XY 扰动 |
| robot_jitter_m | Panda 基座 XY 扰动 |
| light_scale_range | DomeLight 强度乘数；默认 0.85–1.15 |
| distractor_count_range | 在已有槽位添加 0–2 个干扰物 |
| background_styles | 当前只有 source；不会自动产生新背景 |
| material_roughness_range | 为 null 时不采样；支持程度取决于任务和场景实现 |

查看实际布局要结合 `sampled_randomization`、`entity_specs`、`layout.json` 和初始状态事件。仅查看 seed 编号不能断言每个物体改变了位置。

新增随机项需要任务采样并让场景使用方应用它；在 YAML 添加字段并不会自动实现随机化。不要因字段存在就宣称纹理、机器人型号或背景已经支持任意随机替换。


## 资产、布局和模式配对

- clean 不等于固定资产或固定位置；配置中没有随机范围/候选时，也不能声称已经实现随机化。
- 保留成套资产及对应原生抓取设置；更换候选后核对配方、碰撞、操作点、接触权限和专家参数的使用方。候选数的交叉乘积不是物理验收覆盖率。
- 显式选择资产只固定已声明的选择，不自动锁定布局或其他过程。每个 seed 重新解析配置并创建场景，避免把旧几何当作新候选运行。
- 位置范围按任务声明，不统一改成全局±5厘米。不要为了配置等价而改变物理后端、碰撞、评分或动作条件。
- 比较 clean/random 时保存两份最终配置，核对资产和基础布局是否配对；不能仅凭相同 seed 宣称配对。当前解析与任务采样共享一个顺序随机流，增加调用或改变候选顺序可能改变后续结果。
