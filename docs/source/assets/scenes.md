# 场景加载与任务资产接入

先按[资产下载](storage.md)恢复本地资产。任务资产选择、随机布局与验证分别见各[任务页](../tasks/index.md)。

## 数据与运行对象

```mermaid
flowchart TD
    A[公共场景配置：房间、桌面、支架] --> S[SceneLoader]
    B[任务 entities：ID、角色、布局] --> R[AssetResolver]
    C[资产参数文件、目录索引、USD] --> R
    R --> F[ObjectFactory：实例化预制 USD]
    S --> M[SceneManager]
    F --> M
    M --> O[SceneObject / 关节 / 传送带 / 挂载工具]
    O --> W[状态、接触、设备命令]
```

场景声明回答“用什么物体、放在哪里”；USD 保存实际几何、碰撞与材质；对象类提供运行行为。例如传送带对象负责表面速度，关节对象负责机构驱动，不是另一份资产文件。

## assets 目录

```text
assets/
  models/
    objects/red_cube/
      parameters/             可复用参数 YAML：asset_id、parameters
      variants/.../v1/        具体预制 USD 及对应 asset.json
    containers/               容器、抽屉等模型
    robots/panda/v1/           Panda 入口和引用依赖
  scenes/warehouse/
    configs/                  工作区、公共场景与相机配置
    conveyor/、closed/        场景资产包、布局与清单
    backgrounds/              已有背景资产变体
  shared/textures/             HDR 与共享纹理
  shared/provenance/           来源和许可证
  catalog/
    models.json               资产类型与默认参数
    native.json               参数配方与已生成 USD 的对应关系
    warehouse/registry.json   工作区资产包 ID@版本索引
```

当前目录里的 version / @版本仍参与资产包查找，不能理解成已经全部删除。格式标签检查部分已清理，实际文件结构和单位要求仍需满足。

| 文件/字段 | 存什么 | 使用方 |
|---|---|---|
| parameters/*.yaml | 通用默认值；不保存某任务的布局 | expand_entity |
| task entities.parameters | 当前实例的质量、摩擦、标注或 USD 选择 | AssetResolver、ObjectFactory |
| asset.usd | 几何、视觉、碰撞、关节等 | USD 引用与 Isaac |
| asset.json | 单位、入口、依赖、部件和功能信息 | AssetLibrary / 对象装配 |
| catalog/native.json | 精确配方或几何配方 → 已生成 USD | select |
| 纹理及引用层 | USD 的依赖；保持相对路径 | USD 解析器 |

## 接入普通 USD

已有 USD 可以直接通过实例 parameters.usd_path 选择，不要求给每个普通物体注册一个新的几何类型：

```yaml
entities:
- entity_id: cup
  role: movable_container
  position: [0.1, -0.2, 0.85]
  asset_id: template/compound
  parameters:
    usd_path: ./models/cup.usd
    mass_kg: 0.08
```

这是路径与加载声明示例，不是可直接替换 C-TR-01 的抓放物体。普通 USD 必须已有适当碰撞和刚体结构；专家/判分需要的 half_size、开口、支撑面或工具端点还要正确提供。仅视觉网格不保证能抓取、接触或装液体。

## 新建共用场景配置

最少修改方式是复制 `assets/scenes/warehouse/configs/warehouse_conveyor.yaml`，保留已有工作区与传送带，增加 USD 引用。以下保存为同目录的 `warehouse_backdrop.yaml`；先准备 `assets/scenes/warehouse/models/backdrop.usd` 及依赖：

```yaml
schema: rbench.scene_template.v1
instance:
  kind: warehouse
  workcell_path: warehouse_workcell.yaml
  entities:
  - entity_id: conveyor
    role: conveyor
    asset_id: template/cuboid
    position: [0.1, 0, 0.82]
    parameters:
      half_size: [0.14, 2.05, 0.02]
      reuse_prim: true
  imports:
  - asset_path: ../models/backdrop.usd
    prim_path: /World/Backdrop
    position: [0, 0, 0]
    scale: [1, 1, 1]
    visual_only: true
```

任务 `defaults.scene` 改为该文件的相对路径。`scene_template.v1` 是当前仍实际使用的场景模板字段，和已经移除的任务/回合标签不同。`visual_only: true` 会禁用这份背景的碰撞和刚体，不能拿它作为操作物的物理支撑。

公共工作区决定房间、桌面和机器人支架；任务 entities 决定操作物的布局。需要参加状态查询、接触或判分的物体放在 entities 中，不能只 import 一个不可查询的背景 Prim。

`kind: usd` 可用 layout_path 引用整个场景，`kind: description` 只建立显式实体；它们不会自动继承 warehouse 的桌面和机器人支架。本轮只核对入口，不宣称任意新场景已经通过原生验证。

## 实例覆盖与尺寸

质量、摩擦在当前场景实例上应用；不同任务覆盖不会改写共享 USD。参数文件默认值也复制后才合并。

```mermaid
flowchart TD
    D[共享资产默认值与 USD] --> A[任务 A 实例覆盖]
    D --> B[任务 B 实例覆盖]
    A --> X[USD 引用 A + 本地物理参数]
    B --> Y[USD 引用 B + 本地物理参数]
```

尺寸/parts 是几何选择参数。若没有显式 usd_path，运行时查已有预制变体；找不到会要求离线生成。若指定已有 usd_path，改 half_size 只改标注，不会自动改网格；应提供匹配的新 USD 和标注。不能通过改判分尺寸来假装模型已缩放。

## 添加、替换与移除

添加：准备 USD 与依赖 → 核对 m/kg/s、碰撞和标注 → 在任务声明实例 → 配置与资源检查 → 原生检查接触。参数型模型的新几何组合通过 `scripts/build_assets/` 离线生成，不在运行时生成。

替换：保持 entity_id 和角色，选择新模型并核对功能标注。所有碰撞/运动接口不保证不同形状可无条件替换。

移除：先检索任务、场景、索引与 USD 引用，迁移使用方，再移除不再被引用的资产。共享纹理和机器人引用层不能只按“该目录看起来没用”删除。

```bash
rg "cup.usd|source/red_cube" rbench assets
python -m scripts.build_assets.package verify --package assets
python -m scripts.build_assets.build_workcell_profile --check
python -m scripts.build_assets.build_asset_index --check
```

功能标注随资产数据保存，供专家与判分共享。来源、许可证和生成参数保留；运行链不对每个文件增加内容哈希扫描。


### 复用已有 USD Prim 的位姿

`reuse_prim: true` 绑定已经加载的 Prim，声明不会重新移动这份 USD。声明的 `position` 和 `initial_orientation_wxyz` 应对应绑定刚体的世界位姿，`half_size` 使用该刚体坐标系中的尺寸；支撑高度则对应真实碰撞表面。

当前场景采用原传送带的世界位置 `[0.1, 0, 0.82]` 和单位朝向，半尺寸为 `[0.14, 2.05, 0.02]`。支撑高度显式为 `0.02` m，使状态中的顶面高度与 USD 碰撞面同为 `0.84` m。

更换这类资产后，使用 `scripts/check_assets/` 的几何与物理检查，并通过 `RBENCH_TEST_TASK=<任务ID> python -m pytest tests/e2e` 运行相关任务。需要核对状态接口与 USD 的位姿、边界和表面高度；外观预览不能替代坐标核对。

### USDZ 与外部纹理的打包

USDZ 内部纹理留在归档中。依赖清单记录外层 `.usdz` 文件；普通 USD 引用的外部纹理和子层则逐个记录。离线工具 `refresh_dependencies()` 已按这一规则处理包内路径，导出和安装检查同时覆盖 USDZ 资产与传送带的外部纹理。

任务 68 使用完整原生纸箱结构，统一缩放系数为 0.1445729549556387，箱体约 80.24×65×40.22 mm。原网格、拓扑、UV 和纹理保留；刚体变换烘焙进网格，关节锚点同步转换。箱体质量 18 g，每盖 1.5 g。原碰撞中的一片零厚度面改用独立 0.6 mm 薄片碰撞，外观不变。其他原碰撞继续使用。四盖间的碰撞过滤沿用源关节机构的自碰撞方式，机器人和外部物体碰撞保持启用。

纸箱铰链只提供速度阻力：刚度 0、目标速度 0、阻尼 0.001 N·m/(°/s)、最大阻力矩 0.015 N·m，没有自动闭合角度。摩擦系数与此前纸箱均为 1。抓取采用正向顶抓，夹爪目标宽度 55 mm，降低对轻质箱体的持续挤压力；它是位置目标，不是恒力控制。

任务期限仍为 300 秒，闭合角度、角速度、托盘承重、松手与稳定 0.6 秒的要求保持原值。规划单次超时为 60 秒。完整网格持物包络使用 6 mm 球半径，覆盖共 1566 球，配置容量 1792；这只影响规划包络，不改变 PhysX 碰撞或成功条件。

任务中的桌面接触声明绑定已有中心节点 `/World/Workcell/TableSupport`，中心高度 0.775 m，顶面 0.8 m。此前误将以底面为原点的桌板网格绑定到中心高度，导致规划桌面高出 25 mm。该修正只改任务 68 的声明，不移动共享桌板。

通用放置技能对持物旋转应用相同的刚体变换：物体转正后，手指到物体的偏移也必须旋转，随后计算落点与下降高度。对应软件测试检查 45° 转正后的实际物体目标位置。其他任务的原生运行效果尚未重新验证。

载箱在当前缩放与轻纸箱接触下，源 SDF 未通过闭箱稳定检查。当前变体保留 250×316×60 mm 的源外观、纹理与 0.23 kg 质量，将碰撞改为一个平整底面和四个侧壁；内腔保持开放，底面高度不变。当前数据资产的独立接触探针连续 2.54 秒满足原闭合与承托条件；完整任务仍需按正式结果验收。原 SDF 在源文件中保留，选定变体显式关闭它的碰撞。

本批载箱将刚体根节点的 X 缩放合并到 Source 外观子节点，保持可见网格不变，并使刚体坐标系为单位尺度。拟合碰撞在同一米制坐标系中声明；软件检查同时比较可见网格、碰撞边界和参数尺寸，避免碰撞再次被缩小。

恢复原传送带后，当前正面相机下的 WORD-ASSEMBLY-01 成品字母下缘会被前护栏部分遮挡；本轮没有调整目标布局或相机。原生专家成功结果不等于这一可见性问题已解决。

任务 65 已退役，编号暂留空位，待并行工作树合并后统一整理。此前的成功记录属于历史证据，不代表该任务仍可运行。
