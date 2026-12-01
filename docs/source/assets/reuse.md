# 资产复用与创建流程

本文规定拿到任务后如何选择和制作资产。具体文件格式、任务接入和验收操作见[资产开发者指南](authoring.md)；任务专属约束和证据写入已有任务页。

## 一、如何开发

```text
明确任务需要的物体、尺寸与操作功能
        ↓
先检查本仓库现有资产、场景及任务，能否直接复用或适配
        ↓ 不满足时
检查 ArtVIP / RoboDojo / LabUtopia 等开源资产库
        ↓ 仍不满足时
使用 EmbodiedGen 或程序建模创建缺少的资产
        ↓
修正尺寸、功能空隙、碰撞体、质量与关节参数
        ↓
补齐专家操作点、内部区域和功能状态，接入任务 YAML
        ↓
按三项标准验收并记录证据
```

### 1. 先明确需求

先列出任务中的资产实例及其功能，不要把实例数量当成资产家族数量。同一篮子资产可以用于多个实例；不同任务也可以引用同一版本。

| 需要确认 | 示例 |
| --- | --- |
| 物体及用途 | 杯子用于盛液，搅拌杆用于搅拌，支架用于停放工具 |
| 操作功能 | 抓取、插入、搅拌、放回、释放；抽屉还需要滑动关节 |
| 尺寸与配合 | 夹爪能抓住杆，杆能穿过支架孔，运动路径不碰杯壁 |
| 可见反馈 | 颗粒随溶解减少，颜色随均匀度变化 |
| 外观属性 | 外形、纹理/材质、颜色；尺寸按任务需要设置，不强制增加尺寸变体 |

### 2. 优先复用本仓库资产

**创建或下载模型前，必须先检查当前代码仓库。** 不仅搜索名称，还要检查现有任务如何使用它以及是否已有验证证据。

| 检查位置 | 要看什么 |
| --- | --- |
| `assets/catalog/` | 分类索引中是否已有合适的资产家族、变体与版本 |
| `assets/models/` | 成品模型、加载参数、元数据、来源和实际依赖 |
| `assets/scenes/` | 是否已有合适的工位、背景、灯光和相机配置 |
| `rbench/task/config/` | 哪些任务已经使用该资产，抓取和交互参数如何配置 |
| `docs/source/tasks/` | 当前使用范围、验收结果与限制 |

可在仓库根目录按实际关键词搜索，例如：

```bash
rg -n 'beaker|stirring_rod|stirring_stand' assets/catalog rbench/task/config
rg --files assets/models | rg 'beaker|stirring_rod|stirring_stand'
```

找到候选后，检查 `parameters.yaml`、`metadata.json`、`asset.json` 和 `asset.usd`，确认外观、碰撞、关节和功能点真实存在且有代码使用方。不能仅凭文件名或元数据声明认定支持某个功能。

- **直接适用**：任务 YAML 引用现有 `parameters.yaml`，只配置实例位姿和任务参数，不复制模型。
- **仅布局或已有属性不同**：使用资产支持的参数或已有变体；确认参数确实影响运行时，不写无使用方的字段。
- **需要改变几何、碰撞或关节**：创建独立变体或版本，保留原任务引用，验证受影响的操作。
- **不能满足功能**：说明缺口，再查外部资产库。

例如新搬运任务可以检查 C-TR-01 已使用的包裹、接收容器和工位。复用同一参数文件会沿用该文件选择的外形、材质和颜色；不会自动继承另一个任务的随机化、专家步骤或所有属性组合。

### 3. 再查开源资产库

优先检索 [ArtVIP](https://huggingface.co/datasets/X-Humanoid/ArtVIP)、[RoboDojo](https://huggingface.co/datasets/RoboDojo-Benchmark/RoboDojo/tree/main/Assets) 和 LabUtopia 等与任务相关的资产库。记录实际来源和版本；各库提供哪些功能，以下载的具体文件为准。

| 检查项 | 采用要求 |
| --- | --- |
| 来源与许可 | 保留来源链接、版本/哈希、作者、许可和修改说明，确认可按许可共享 |
| 模型与尺寸 | 检查单位、轴向、真实尺寸、开口、壁厚和内部空间 |
| 操作支持 | 检查实际关节、限位、活动部件与碰撞；不要假设视觉网格天然可交互 |
| 资源完整性 | 模型及贴图等依赖齐全，共享引用使用相对路径 |

优先保留原模型、可用关节和碰撞，再做任务适配。原资产缺少底面、碰撞或标注时，应明确记录补充内容。不要把自行增加的功能说成原资产已提供。

### 4. 缺少合适资产时才生成

使用 EmbodiedGen 或程序建模创建缺少的模型；有必要时可辅助拆分部件和制作关节。先制作一个满足功能和尺寸要求的版本，再扩展外观属性。

生成结果是候选资产。即使生成工具提供几何修复或功能点建议，仍需核查孔洞、内腔、碰撞、质量、惯量和关节。自动生成的抓取点也需要通过实际机器人动作验证。

保留可复现的制作脚本、输入或来源记录。模型、参数、元数据和清单按现有资产目录约定组织；不要把缓存、失败输出和大视频放进资产成品目录。

### 5. 接入任务与专家动作

资产负责可复用的几何、物理参数及功能标注；任务 YAML 负责资产选择、实例布局、目标和专家步骤。

专家点至少说明：**参考系、位置/姿态、语义、实际读取它的配置或代码**。例如杆的抓取点、杆尖、杯内区域、支架停放点。元数据采用字典组织，但只有对应使用方存在时才会影响动作和判定。

修改尺寸或朝向后，要一起检查抓取点、接近/撤离距离、插入路径、判定区域。优先复用现有技能与规划器；确实缺少能力时，再增加可复用的实现和必要测试。不要为通过验收放宽任务成功规则。

## 二、如何验收

三项标准及判定边界统一见[资产开发者指南](authoring.md#三项验收)：外观与碰撞叠加、全部声明功能、机器人完整任务。自动检查和人工结论分别记录。

### 每次提交附一张简表

| 项目 | 开发者填写 |
| --- | --- |
| 任务与资产实例 | 任务编号/ID、实例用途、引用的资产版本 |
| 本仓库复用检查 | 检查过哪些候选，复用了什么，不能复用的原因 |
| 外部来源或生成方式 | 来源/许可/修改，或制作脚本；无需新增时填“复用现有资产” |
| 标注与接入 | 专家点、参考系、使用方及任务 YAML 路径 |
| 三项验收 | 各项证据链接、结论、审查人和未覆盖范围 |
| 复现 | 运行命令、环境、seed、冻结配置和结果位置 |

几何、碰撞、关节、尺寸或专家点改变后，重新检查受影响的功能。未变更的来源记录可以继承，旧视频不能当成新外观或新动作的验证。失败记录保留；大视频放输出目录或共享存储/Release，仓库保留代码、配置及可访问的证据索引。


(desktop-clutter-pool)=
## W-U07 / W-U12 共用的候选资产

下列路径相对仓库根目录，任务引用各目录内的 `parameters.yaml`。每个包沿用 `asset.usd`、`metadata.json`、`asset.json` 及源模型、纹理依赖；不另建一份干扰物资产库。来源、修订和许可证以各包清单为准。

| 物品 | 正式资产包 | 来源 | 本用途候选姿态 |
|---|---|---|---|
| 鼠标 | `assets/models/objects/computer_mouse/variants/robodojo_00006/v1` | RoboDojo | 原始姿态 |
| 订书机 | `assets/models/objects/stapler/variants/robodojo_00000/v1` | RoboDojo | 原始姿态、侧放 |
| 卷尺 | `assets/models/objects/tape_measure/variants/robodojo_00000/v1` | RoboDojo | 原始姿态、侧放 |
| 游戏机 | `assets/models/objects/game_machine/variants/robodojo_00000/v1` | RoboDojo | 原始姿态 |
| 玩具车 | `assets/models/objects/toy_car/variants/robodojo_00000/v1` | RoboDojo | 原始姿态 |
| 修正带 | `assets/models/objects/correction_tape/variants/compact/v1` | RoboDojo | 原始姿态 |
| 笔 | `assets/models/objects/pen/variants/marker_low/v1` | RoboDojo | 原始姿态 |
| 胶带卷 | `assets/models/objects/adhesive_tape/variants/robodojo_tabletop/v1` | RoboDojo | 原始姿态 |
| 玩具熊 | `assets/models/objects/desk_toy/variants/robodojo_teddy/v1` | RoboDojo | 原始姿态、侧放 |
| 人偶 | `assets/models/objects/desk_figurine/variants/robodojo_hat_child/v1` | RoboDojo | 原始姿态、侧放 |
| 相机 | `assets/models/objects/action_camera/variants/robodojo_00000/v1` | RoboDojo | 原始姿态、侧放 |
| 易拉罐 | `assets/models/containers/drink_can/variants/robodojo_energy_desk/v1` | RoboDojo | 原始姿态、侧放 |
| 饮料瓶 | `assets/models/containers/soda_bottle/variants/recovery_tea/v2` | RoboDojo | 原始姿态、侧放 |
| 无把柄杯（黄色） | `assets/models/containers/drinking_cup/variants/robodojo_yellow_desk/v1` | RoboDojo | 原始姿态、侧放、倒扣 |
| 无把柄杯（橙色） | `assets/models/containers/tumbler/variants/tapered_compact/v1` | YCB / ai-habitat | 原始姿态、侧放、倒扣 |
