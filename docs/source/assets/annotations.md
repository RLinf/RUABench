# 功能标注、参考系与共享资产标定

## 共享抽屉资产的版本化制作与标定参考

以下保留原指南中具体家族、属性选择、尺寸与使用方说明。C-TR-03 已退役，示例数值属于所列旧资产版本；Rondo-final.pdf 第2页的 C-TR-01 可选抽屉接收和第28–29页的 DRAWER-DISPATCH-01 仍需这些功能，但不能直接继承旧布局或成功结论。当前入口仍用单文件 variants。

### 1.4 管理外形、纹理、颜色和可选尺寸

每个资产用 **外形（design）× 纹理（texture）× 颜色（color）** 三个属性描述。当前每个属性各有五种选择，可组成 125 种组合。**尺寸可选**：只有需要大、小型号时才增加尺寸选择；只有一种尺寸的资产直接记录实际尺寸即可。

资产家族目录是总目录；属性资源和具体组合都放在它下面。以 `assets/models/containers/drawer/` 为例：

| 文件夹／文件 | 与资产的关系 | 什么时候使用 |
| --- | --- | --- |
| `designs/` | 制作外形的源模型 | 制作或生成资产时使用；修改源模型后需要生成候选成品 |
| `surfaces/` | 家族共享的纹理图片 | 成品 USD 的材质引用这些图片 |
| `variants/<外形>_<纹理>_<颜色>/` | 一个属性组合对应的成品目录 | 任务选择这里的 `parameters.yaml` |
| `catalog/warehouse/manufactured_designs.yaml`（相对于 `assets/`） | 属性选项的目录表 | 查有哪些组合、颜色 RGB 和整场样式 |

加载关系是：**任务／场景 YAML → 组合目录的 parameters.yaml → asset.usd → 共享纹理**。当前参考资产的完整几何已包含在 `asset.usd` 中。颜色是配置和材质中的值，不需要单独的颜色文件夹。

以当前抽屉 `slab_bar_powder_coat_blue` 为例：

| 要看／修改什么 | 文件 | 具体内容 |
| --- | --- | --- |
| 有哪些属性可选 | `assets/catalog/warehouse/manufactured_designs.yaml` | `families.drawer.designs`、`textures` 和 `colors` 列出选项；顶层 `colors.blue` 定义蓝色 RGB |
| 当前组合是什么 | `assets/models/containers/drawer/variants/slab_bar_powder_coat_blue/v2/metadata.json` | `visual.attributes` 为 `design: slab_bar`、`texture: powder_coat`、`color: blue` |
| 外形、碰撞、关节和实际材质 | 同目录 `asset.usd` | 当前完整抽屉；用 USD 编辑工具修改实际几何和材质，元数据名称本身不会改变模型 |
| 纹理图片 | `assets/models/containers/drawer/surfaces/powder_coat_color.png`、`powder_coat_normal.png`、`powder_coat_roughness.png` | 颜色底图、法线、粗糙度；由 USD 材质引用 |
| 尺寸与交互参数 | 同目录 `parameters.yaml` | 尺寸、关节行程、把手位置、放置参考；改变外形后同步更新 |
| 可供任务选择的组合 | `assets/catalog/warehouse/manufactured_assets.yaml` | 资产名称到具体目录的映射 |
| 任务选择哪一个抽屉 | `assets/scenes/warehouse/configs/c_tr_03_manufactured.yaml` | `drawer` 条目的 `asset` 指向该目录的 `parameters.yaml` |

当前抽屉目录如下；已选版本可以独立加载：

```text
assets/models/containers/drawer/
├── designs/                 # 外形制作源模型
├── surfaces/
│   ├── powder_coat_color.png
│   ├── powder_coat_normal.png
│   └── powder_coat_roughness.png
└── variants/slab_bar_powder_coat_blue/v2/
    ├── asset.usd
    ├── parameters.yaml
    ├── metadata.json
    └── asset.json
```

其他资产使用相同结构，家族根目录分别为：

| 资产 | 目录 | 尺寸选择 |
| --- | --- | --- |
| 包裹 | `assets/models/objects/parcel/` | 可选 small、large、extra_large；实际使用前检查夹爪和容器尺寸 |
| 收纳容器 | `assets/models/containers/receptacle/` | 可只提供一种尺寸 |
| 缓冲垫 | `assets/models/furniture/support_mat/` | 可只提供一种尺寸 |
| 传送带 | `assets/models/conveyors/conveyor/` | 可只提供一种尺寸 |

修改共享纹理图片会影响引用它的组合；只修改一个组合时，创建单独纹理并更新该组合 USD 的材质引用。颜色最终由 USD 材质决定；改 `metadata.json` 中的 `color` 名称不会自动变色。仅改外观且物理不变时可复用功能证据；改尺寸、碰撞或关节后重新检查相关功能。

### 1.5 检查尺寸并制作几何

当前基准包裹为 **0.14 × 0.064 × 0.10 m**；Panda 最大夹爪开度为 **0.08 m**。夹持宽度小于开度只是必要条件，还要为接近误差、手指厚度、指尖插入和手掌留空间。

当前抽屉可用底面约 **0.24125 × 0.205 m**，闭合后的底面到顶板净空约 **0.1496 m**，行程 **0.24 m**，任务要求打开 **0.23 m**。这些是所选 v2 的参考值，不能套用到所有变体。

先画出闭合、半开、全开三个状态，核对：

- 包裹完整碰撞外形能放进内腔，关闭时不会撞顶或卡住；不能只检查中心点。
- 夹爪能接近把手和包裹，机械臂有可行的进入、抬升、退出路径。
- 载物移动和释放后的撤离不被柜体、护栏或其它容器阻挡。
- 随机摆放范围的边界仍有操作空间；不可达种子不能被静默替换成成功种子。

外观制作包括正确尺寸、倒角、UV、纹理、颜色和材质。物理制作包括刚体、质量、惯量、摩擦、碰撞、关节轴/限位/驱动。允许简化碰撞，但内腔、把手间隙和功能接触面不能被一个大凸包封死。纸袋和软垫若采用刚体近似，要写明。

改变尺寸时一起更新几何、碰撞、局部标注、区域、质量/惯量假设与生成高度。当前标注查询不支持任意缩放/剪切的 owner；优先烘焙出明确版本，再重新标定。

### 1.6 标注操作点

“专家点”至少包含**位置、方向、所属部件和语义**，不是一个世界坐标 XYZ。为每个被实际使用的标注记录：标签、所属运动部件、局部 XYZ、单位、四元数顺序、参考点含义、接近/夹持方向，以及哪个加载器或技能使用它。姿态候选可以有多个，不保证每个都可达。

当前约定为米、局部 XYZ、四元数 WXYZ。标注应绑定实际运动部件，例如把手绑定 `/Model/moving`，随抽屉运动。世界位姿为 `T_world_link × T_link_annotation`；仿真中使用当前刚体变换，不能只读初始 USD 位姿。

下面是当前抽屉元数据的字段摘录，可在对应 `metadata.json` 中找到：

```json
{
  "passive": {
    "functional": {
      "handle": {
        "base_link": "/Model/moving",
        "frame": [[-0.2175, 0, 0.14008, 0, 1, 0, 0]],
        "approach_axis": [0, 0, -1]
      }
    }
  }
}
```

这里的把手表面参考位姿与 Panda 控制目标不同。当前专家还使用 **0.045 m 的 finger-mid 高度偏移**。包裹的 `[0, 0, 0.08] m` 标注则已经是 **Panda 两指中点目标**，不是表面接触点。把两者当作同一种点，会把手掌推入包裹或让手指夹空。

当前代码并非自动消费全部 metadata，必须核对这张映射：

| 数据 | 当前主要使用方/配置入口 |
| --- | --- |
| 抽屉把手位置、轴、行程、放置参考 | 抽屉 `parameters.yaml` 的 `handle_offset_m`、`axis`、`travel_m`、`placement_offset_m` |
| 包裹抓取和放置参数 | 包裹 `parameters.yaml` 的 `grasp_local_offset_m`、`grasp_offset_m`、`place_offset_m` |
| Panda 的接近、姿态、抬升、松手、撤离 | `task.yaml` 的 `expert.steps[*].settings` |
| 字典位姿和区域查询 | 旧独立annotations模块已退役；当前抓取点由 `rbench/env/scene/objects.py:SceneObject.get_state` 读取参数并按实测旋转/位置变换，机构把手由 `rbench/env/scene/mechanisms.py:Slider.get_state` 提供；不能把旧通用查询当现行API |
| 是否成功打开、装入、关闭 | 任务 goals 和对应判定代码；标注本身不判成功 |

修改一处标注后检查其运行时参数与生成脚本是否同步。不要宣称“改 metadata 就会改变专家轨迹”。新增通用标注使用方需要实现并测试后才能交付。

### 1.7 标定完整操作链

先用一个固定布局和一套资产，按下面顺序逐段运行；不要一开始就展开所有样式和 seed。

| 阶段 | 开发者需要检查 |
| --- | --- |
| 把手预接近 → 接触 → 闭合夹爪 | 实际手指是否包住把手；姿态和参考坐标是否正确 |
| 沿滑动方向打开 → 松手 → 撤离 | 运动来自真实接触；关节达到目标；抽屉没有异常飞出 |
| 包裹预抓取 → 夹持 → 抬升 | 两指接触与物体随动；抓起后不撞皮带护栏和柜体 |
| 搬运 → 放置 → 松手 → 等待稳定 → 撤离 | 完整包裹进入可用空间；释放后仍受支撑；撤离不撞包裹 |
| 重新接近把手 → 关闭 → 撤离 | 包裹保留在内腔；柜体、夹爪和包裹无异常穿插 |

cuRobo 负责几何路径规划，不会单凭一个接触点保证夹持和关节操作成功。先检查接触、参考系、姿态、可达性和撤离空间，再调整候选或几何；不能靠放宽成功条件、放开所有碰撞或瞬移来修复。

当前标定中使用了抬升 XY 偏移 `[-0.15, 0] m`、放置后撤离 XY 偏移 `[-0.06, 0] m`、释放等待 `1.0 s`。它们是所选 Panda 工位的配置，不是所有资产通用常数。

固定布局成功后测试不同 seed、摆放边界和受影响几何变体。保持失败记录，说明验证覆盖范围；本流程不新增统一次数门槛。专家数据点通过不等于 VLA 已训练成功。


## C-TR-03 参考参数列表

> 历史共享资产校准。C-TR-03 已作为独立任务退役；Rondo-final.pdf p. 2 仍需要一个可选的抽屉接收器以配合 C-TR-01，而 pp. 28–29 描述了抽屉分发。这些尺寸和框架属于命名的历史变体，而不是新流程中的自动设置或验证。使用当前的注册表和任务 YAML 文件进行启动命令。

历史上的`rbench/task/config/C-TR-03/task.yaml`选择了资产用于开放-抓取-放置-关闭任务。该任务配置不再存在，但这些测量结果仍然有助于识别并适应命名的源变体，而不是用于启动已退役的任务。

| 资产或设置 | 历史测量值 | 参数所有者 |
| --- | --- | --- |
| Drawer | `slab_bar_powder_coat_blue/v2` | `assets/models/containers/drawer/variants/` |
| 可用地板面积 | 0.24125 × 0.205 m² | USD 几何和字典区域 |
| 封闭内间隙 | 0.1496 m | USD 几何和字典区域 |
| 滑块行程/打开阈值 | 0.24 / 0.23 m | 资产参数 / 任务目标 |
| 处理引用 | [-0.2175, 0, 0.14008] m，相对于 `/Model/moving` | 资产元数据和 `handle_offset_m` |
| 调整指尖中点偏移量 | 垂直方向上+0.045 m | `expert.steps[*].settings.grasp_height_offset_m` |
| Parcel | `large_sealed_carton_kraft_fiber_kraft/v2` | `assets/models/objects/parcel/variants/` |
| 包尺寸 | 0.14 × 0.064 × 0.10 m | USD 及参数 |
| 包裹手指中部目标 | [0, 0, 0.08] m（局部） | 元数据和 `grasp_local_offset_m` |
| Panda 夹爪开口尺寸 | 0.08 m | 机器人配置 |
| 提升XY偏移量 | [-0.15, 0] m | 抓取/放置技能设置 |
| 放置后撤离的 XY 偏移 | [-0.06, 0] m | 抓取与放置技能设置 |
| 释放等待 | 1.0 秒 | 抓取/放置技能设置 |

使用 `python -m scripts.build_assets.asset_candidate --source <selected-directory> --output <candidate-directory>` 创建候选。同步更新几何、碰撞、参数和标注，在场景或任务 YAML 中选择该候选，再检查配置、运行专家并完成[资产流程](authoring.en.md)中的三项检查。

尺寸选择是可选的。单个尺寸的资产仍然记录其实际物理尺寸。更改尺寸需要重新检查适配性、抓取能力和运动间隙。

## 针对228d01a3和最终设计进行重用检查

| 使用方 | 观察到的选取 | 这次校准是否可转移？ |
| --- | --- | --- |
| C-TR-01 默认配置 | `selected_user_work/transport` 中的 `wire_basket_brushed_metal_ivory/v1` 接收篮；抽屉接收方案来自 PDF 第 2 页的要求。 | 尚无记录证明当前默认使用该抽屉、把手点或 0.24 m 行程。 |
| D-ROLL-02 默认 | `furniture/three_drawer_cabinet/variants/artvip_passive_sliders/v2/{housing,bottom,middle,top}.yaml` | 不同资产和帧：滑动距离为0.3 m，本地把手位置为`[0.23636,-0.02001,0.08415]` m；使用[运行时抽屉报告](../tasks/D-ROLL-02.md)，而不是此表。 |
| DRAWER-DISPATCH-01 | PDF pp. 28–29 规定了抽屉搜索和包裹快递；但在审计的 Git 目录中没有相应的条目或配置。 | 在这里未建立资产版本、目标帧和画刷。类似的功能也没有实现参数重用。 |

作者源码 `scripts/build_assets/author_manufactured_assets.py` 和 `scripts/build_assets/author_c_tr_03_assets.py` 仍然记录了这些共享家族。资产本身位于 Git 外部；此次文档审计并未下载或测量该库。保留所有版本化的校准，直到其使用方和源捆绑包可以进行比较，并重新测量任何不同的设计。它既不会仅仅因为 C-TR-03 已退役而被丢弃，也不会仅仅因为抽屉仍存在于 PDF 中而被认定为活跃。

上游集成说明(`50080230`)：上述作者路径遵循当前的`scripts/build_assets/`布局。校准和原始结果仍然标识其原始版本；路径迁移不会创建新的物理运行。使用固定版本的源代码/配置进行精确的历史复现。

## 可复用容器与工具：制作参数不等于已接入任务

退役L-MIX-01的制作经验保留为资产参考，现行任务入口见任务目录。杯来自X-Humanoid/ArtVIP revision `d22f2095bc9db29fdd4b60f4a3c4f8177e1f5e9e`，来源声明Apache-2.0；保留杯壁并等比放大1.25，加底板、碰撞和项目材质。搅拌杆来自miqdadnaduthodi的Basic Chemistry Lab Equipments，经Objaverse获取，CC BY4.0；124源三角形焊接重复顶点，轴转Z、长230 mm、直径由2.49扩为8 mm。磨砂不透明材质规避旧渲染透明深度伪影。木架是项目独立建模和程序纹理，Apache-2.0，没有分发参考网站素材。

| 旧资产标注 | 参数与实际含义 | 迁移约束 |
|---|---|---|
| 杆 `active.grasp=[0,0,0.065]` m | `grasp_local_offset_m`，指link原点中点，并非指垫表面中心；`SceneObject.get_state`变换为抓取目标 | 改杆长/夹持段后重测 |
| 杆 `passive.tip=[0,0,-0.185]` m | 旧任务 `rod_tip_local_m`；当前共享实验室逻辑位于 `rbench/task/tasks/l_distill_01.py:LaboratoryTask`，按任务参数计算实际尖端 | 不自动读取所有metadata，不表示蒸馏任务使用此杆 |
| 架 `passive.parking=[0,0,0.211]` m | 26 mm底托上的竖直杆根位置，`support_height_m`用于支撑高度 | 旧固定布局架/杯Z=0.81、杆根1.021、尖端0.836、杯沿0.9375 m |
| 杯 `passive.interior` | 内底、半径、杯沿；旧 `mixing_volume`和杆半径共同约束有效浸入 | 局部点必须变换到实测容器系，改尺寸同步改使用方 |

旧竖直拾取最低杆根1.16 m、转运1.25 m、搅拌尖端0.86 m、撤离尖端1.01 m，均是旧Panda布局标定，不作为当前默认命令。旧53.738 s完整成功属于旧液体外观；新16区渐变/颗粒版在42.258 s规划墙钟超时，人工验收pending。静态设定100%进程和重建末态均不等于原生完成；现行保留资产复用时需重新验证。

现存制作模块为 `scripts.build_assets.author_artvip_mixing_cup`、`author_open_stirring_rod`、`author_wooden_stirring_rack`（同一包）。前两者直接写脚本指定的资产目录，没有通用 `--output`；先检查代码中的来源路径与输出目录。木架可创建独立候选：

```bash
python -m scripts.build_assets.author_wooden_stirring_rack --output outputs/wooden-rack-review
```

`author_pipette_assets` 与 `author_supernatant_assets` 也仍在 `scripts.build_assets`，直接生成其固定资产目录；它们不是当前固定滴定管任务的执行器。移液器的泵行程/容量、抓取点/吸头点必须由任务实现消费；退役流程中的“泵与夹爪独立、失去接触停止泵送”不能只靠资产元数据恢复。旧上清液容器有效截面64×64/30×30 mm、刻度20/5 mL、内底局部Z=0.003 m；刻度/液面/沉淀无碰撞，生成纹理用Pillow内置字体，Apache-2.0。旧容器结果限于2026-10-16/17固定seed0；不转写成当前L-TITRATE-01通过。

## 命名接触、容纳边界与依赖

固定容器若参与按对象命名的支撑力检查，应在接触过滤路径设置真实的kinematic刚体根，并让碰撞体归属于该根。单纯静态碰撞可能有总接触力，但命名过滤结果为零；`contact_target` 参数不会自动创建RigidBodyAPI。PANCAKE旧支架的局部探针及限制见对应任务页。

不规则/倒角模型的边界须从完整网格测量。旧篮子实现曾用局部 `containment_points_m` 凸包点替代旋转包围盒的不存在角点；当前 `BasketRecoveryTask` 已无该字段使用方，不能只补metadata就改变当前容纳判定。选用候选前核对具体任务的判定代码。USDZ依赖应登记外层归档，包内纹理不视为独立磁盘文件；当前 `scripts.build_assets.package.refresh_dependencies()` 处理依赖，详细方法见[场景接入](scenes.md#usdz-与外部纹理的打包)。

## 离线抓取候选的记录与复用

现有专家点和技能参数不等于已经实现了通用抓取候选库。下面是制作/验收记录要求，不是可直接交给当前加载器的新字段或已接入的自动采集流水线。

| 应记录的信息 | 用途 |
| --- | --- |
| 资产 ID、版本、几何/碰撞哈希与缩放 | 确认候选对应的物理对象 |
| 机器人/夹爪型号、碰撞和物理参数版本 | 区分同一物体在不同夹持条件下的结果 |
| 所属运动部件、局部位姿、米制/WXYZ、TCP 定义 | 将候选变换到实测运动部件，避免混淆表面点、指中点和手部原点 |
| 开度、接近方向/距离、允许夹持区域 | 检查指垫接触、掌部间隙和功能部位是否被遮挡 |
| 候选 ID、生成方法/版本、seed、全部尝试及失败原因 | 可追溯地比较和复现候选，不只保存成功样本 |

先做几何和碰撞检查，再验证闭合、抬升、保持及必要扰动；最后验证任务需要的搬运、倾倒、放置和撤离。物体可稳定夹持，不代表机械臂能到达或完整任务有足够间隙；规划成功也不证明物理夹持成立。

只改颜色/纹理且接触几何和物理属性不变时，可以复用候选作为待验证起点。改变尺度、碰撞、夹爪或相关物理设置后重新验证，不直接继承旧通过率。来源、许可与制作参数随资产包保存，完整回合的证据要求见[测试与验收](../guides/testing.md#采集与复现记录)。
