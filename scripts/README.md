# 辅助脚本

在仓库根目录下运行带有已安装项目依赖的命令。离线USD工具需要`usd-core`；模拟和RTX工具需要Isaac Sim / Isaac Lab。这些脚本是可选的开发工具，而不是任务启动自动运行的步骤。

对于当前包迁移，从[准备入口点](build_assets/README.md)和[组织工具/目标格式](../docs/source/assets/import.md)开始。现有USD包使用`asset_bulk`来保留层并本地化依赖关系。源格式MVP助手有明确的限制；它们不是通用的运行时转换器。任务资产选择和随机布局/显示设置在[清洁/随机YAML](../docs/source/configuration/task.md)中进行了文档化。

## 目录结构

- `build_assets/`: 离线资产构建、源文件转换、打包及依赖辅助工具。
- `check_assets/`：资产层级结构、材料、碰撞和物理检查。
- `run/`：仿真运行、预览渲染及当前专家的批量执行。
- `reports/`：保存的结果比较、HTML画廊和视频打包。
- `install_runtime.py`, `check_docs.py`: 运行时安装和文档检查。

任务直接加载现有资产。资产构造与检查是显式的开发命令。当前资产配方导入时，共享几何构建器仍然存在；已退役的任务激活和任务-YAML生成已被移除。

集成与端到端测试保留在`tests/e2e/`，通过公开运行入口执行所选任务。单元测试及其状态数据已从当前仓库移除；历史验证记录继续保留。

```bash
RBENCH_TEST_TASK=C-TR-01 RBENCH_TEST_SEED=0 python -m pytest tests/e2e -q
RBENCH_TEST_TASK=C-TR-02 RBENCH_TEST_SEED=3 python -m pytest tests/e2e -q
```

端到端（E2E）测试需要已安装的 Isaac 运行环境和本地资产。每个选定任务均通过 `python -m rbench run` 运行专家并检查实际结果；没有设置 `RBENCH_TEST_TASK` 时跳过，`RBENCH_TEST_SEED` 默认为0。日志和回合文件保存在 pytest 临时目录，失败信息会打印路径。这些测试检查任务完成，不重现所有已停用的详细回归测试。

## 资产核查

| 脚本 | 输入 | 输出/用途 |
| --- | --- | --- |
| `check_assets/inspect.py` | 一个USD文件 | JSON层次结构、边界、物理属性和材料；不包含Isaac |
| `check_assets/check_usd_assets.py` | 资产库和任务配置 | 依赖关系和任务变体覆盖报告；不包含Isaac|
| `check_assets/check_usd_drop.py` | 在 `catalog/native.json` 中自由释放刚性资产 | Isaac 自由落体与支撑 结果；无相机 |
| `check_assets/check_usd_physics.py` | `catalog/native.json` 中的滑块、铰链和关节链资产 | Isaac 关节运动结果；无相机 |

```bash
python -m scripts.check_assets.inspect assets/models/objects/carton_red/v4/asset.usd --output usd-report.json
python -m scripts.check_assets.check_usd_assets --output outputs/usd-validation.json
python -m scripts.check_assets.check_usd_drop --assets target_cube_0000 --output outputs/drop-selected.json
python -m scripts.check_assets.check_usd_physics --assets drawer_0010 --output outputs/joints-selected.json
```

对于落料和关节检查，`--assets` 接受来自 `assets/catalog/native.json` 的一个或多个精确 `asset_id` 值，且不需要带有 `@version` 后缀。上述示例存在于当前库中。在 Isaac 开始之前，未知的 ID 和不适合进行该检查的 ID 会被拒绝。省略 `--assets` 会检查所有符合条件的资产。省略 `--output` 会保留 `outputs/usd-drop.json` 或 `outputs/usd-physics.json`。报告包含每项资产的结果；如果检查失败，则返回非零退出代码。重复使用输出路径会覆盖旧报告。

检测打印JSON到标准输出，并可选地将相同的JSON保存为`--output`。 文本和二进制USD都可接受。 边界是世界坐标系中的米。 缺少依赖项或无效的物理值会导致命令失败。

## 场景预览

| 脚本 | 输入 | 输出/用途 |
| --- | --- | --- |
| `run/export_task_previews.py` | 选择的任务配置和现有的USD文件 | 每个任务对应的`scene.usd`、`asset_bindings.json`、`resolved_config.json`；未包含Isaac |
| `check_assets/audit_task_previews.py` | 导出预览目录 | `geometry_audit.json`：相机构图、墙面交界处和桌边超出部分 |
| `reports/build_task_gallery.py` | 预览元数据及可选的逐任务 `agent.png` | 可搜索的 `index.html`，不负责渲染图像 |
| `check_assets/render_usd_assets.py` | 现有的USD入口点 | 使用Isaac RTX 的资产缩略图 |
| `run/check_usd_scenes.py` | 选择的任务、随机种子和步数 | Isaac 加载/重置/步进结果及可选截图 |

```bash
python -m scripts.run.export_task_previews --tasks C-TR-01 --output outputs/previews
python -m scripts.check_assets.audit_task_previews outputs/previews
python -m scripts.reports.build_task_gallery outputs/previews
python -m scripts.run.check_usd_scenes --tasks C-TR-01 --steps 120 --screenshots --output outputs/scene-check
```

预览导出需要一个新的输出目录。gallery 图像从每个任务的 `agent.png` 中读取；缺失图像被标记为待处理。静态预览和场景检查无法证明专家的成功。静态审计中的桌面悬挑是一个信息性问题，而非接触测试。截图检查会使用单独的过程对场景进行分批处理。

## 专家 HDF5 集合

在Isaac环境激活且已安装额外数据集的情况下：

```bash
python -m scripts.run.collect_hdf5
```

这会使用随机 seed 采集任务 1，按所选任务及公共配置启用双路相机；专家离线规划时暂停仿真，并输出 HDF5、视频和 HTML 预览。用 --seeds 0 1 2 在多个回合间复用同一 SDK；用 --startup-only 只检查场景准备，不执行专家或生成数据集。安装、GPU 与 seed 选择、规划器路径、失败处理及 SSH 预览见[采集说明](../docs/source/development/expert-hdf5.md)。

## 任务运行和报告

完整集使用一个执行入口点：

```bash
python -m rbench run --task C-TR-01 --seed 0 --camera --output outputs/c-tr-01-seed0
```

运行时配置选择单个或并行环境。批处理工具调度相同的命令；它们并不实现自己的任务重置、解析后的配置、评分或记录。

| 脚本 | 责任 |
| --- | --- |
| `run/run_task_batch.py` | 在种子范围内运行任务YAML文件，并可选地包含视频和恢复功能 |
| `run/run_expert_queue.py` | 在两个独立的GPU通道上调度当前任务，并进行CPU分配和限定进程清理 |
| `run/probe_parallel.py` | 测量并行环境容量及记录超时情况 |
| `run/inspect_task_scene.py` | 在预览、冒烟测试或关节运动模式下检查声明的候选资产。 |
| `run/inspect_contacts.py` | 使用附加接触分离记录调用常规运行器 |
| `reports/build_batch_report.py` | 从保存的批次结果生成HTML报告 |

```bash
python -m scripts.run.run_task_batch --configs rbench/task/config/C-TR-02/task.yaml rbench/task/config/C-TR-01/task.yaml --panda-usd /path/to/panda_instanceable.usd --planner-python /path/to/planner/python --planner-cache /path/to/planner/cache --output outputs/batch --count 3 --video first
python -m scripts.run.run_expert_queue --tasks C-TR-01 C-TR-02 --gpu-ids 0 1 --seed 0 --plan-only --output outputs/queue-plan
python -m scripts.reports.build_batch_report --directory outputs/batch --batch 1 --shell /path/to/SHELL.html
```

省略 `--plan-only` 在安装的 Isaac 环境中运行专家队列。`--isaac-python` 和 `--planner-python` 用于选择外部解释器。队列记录失败并在其运行时间或 GPU 身份不可用时停止车道。每个任务都会保留其结果和视频在 `<output>/<task>/run/<task>/expert/`。

任务条目位于`rbench/task/config/<ID>/task.yaml`。顺序批次运行默认使用三个随机种子和`--video none`；选择`first`或`all`以生成视频。恢复检查会记录任务、种子以及请求的运行选项。现有的episode文件不会被覆盖。

早期的单任务和EVA特定的包装器已被移除。源代码冻结、任务特定资产审批门和被动结果视频尾部不再包含在专家执行中。资产检查仍然是一个明确的离线或诊断命令。历史审查文档保留了用于那些记录运行的命令和输出路径。

## 配置准备

| 脚本 | 输入 | 输出/用途 |
| --- | --- | --- |
| `build_assets/build_asset_index.py` | 模型描述和仓库目录 | 位于 `assets/catalog/` 的浏览/分类 YAML 文件，用于资产 CLI |
| `build_assets/build_workcell_profile.py` | 仓库模板和选定资产 | 共享的工作台和相机 YAML 文件位于 `assets/scenes/warehouse/configs/`。 |

```bash
python -m scripts.build_assets.build_asset_index --check
python -m scripts.build_assets.build_workcell_profile --check
```

`--check` 用于比较现有文件与生成的配置文件而不重新写入它们。如果没有 `--check`，这些命令会直接写入 `assets/`。仅在有意更新相应配置时才使用它们。这两个命令都不会创建对象几何形状，也不会在任务启动时自动运行。

## 场景装配、纹理和封装

任务加载现有的USD文件，包括准备好的YCB茶杯视觉效果。保持USD文件、纹理、manifest文件和资产索引放在一起。旧的对象、家具和茶杯生成器已被移除；任务启动时不重新创建缺失的资产。

| 脚本 | 输入 | 输出/用途 |
| --- | --- | --- |
| `build_assets/build_scenes.py` | 既有资产与场景配置 | 组建共享USD场景 |
| `build_assets/textures.py` | 现有资产纹理 | 整合纹理并更新引用 |
| `build_assets/package.py` | 资产库或导出包 | 导出、验证或安装仓库中的资产 |

场景装配(`python -m scripts.build_assets.build_scenes --replace`)和纹理整合(`python -m scripts.build_assets.textures`)会写入资产文件。仅在有意重建场景或纹理时运行这些脚本。

```bash
python -m scripts.build_assets.package export --library assets --output /path/to/new-package
python -m scripts.build_assets.package verify --package /path/to/new-package
python -m scripts.build_assets.package install --package /path/to/new-package --output /path/to/library
```

导出选择仓库分类模型，复制依赖项，检查源文件和目标文件，并以JSON格式打印计数。其输出目录必须不存在。验证打印资产/资源计数。安装打印计数和目标位置，保留现有资产文件并验证其内容而不覆盖本地编辑。

`build_assets/geometry.py` 用于现有的 USD 和运动测试。它不是任务启动依赖项，也不是独立的生成命令。有限规则布局覆盖是 `check_assets/check_usd_assets.py` 的一部分。

## 使用Hunyuan生成可视化网格

### 准备家用模型

`scripts/build_assets/household.py` 在离线构建任务拥有的杯子、餐具、转盘、工具、迷宫和空头盔网格。它还适配了混沌图和煎饼。任务启动时不生成这些网格。现有源资产会被读取；输出将存入此脚本中指定的新模型文件夹中。从仓库根目录运行：

```bash
python -m scripts.build_assets.household geometry --repo . --output /path/to/work/geometry.json
blender --background --python scripts/build_assets/household.py -- visuals --repo /path/to/repo --generated /path/to/work --spec /path/to/work/geometry.json --output /path/to/work/visuals
python -m scripts.build_assets.household assemble --repo . --visuals /path/to/work/visuals --generated /path/to/work
```

生成的输入文件位于`--generated`目录下，分别为`nodding_figure_mesh_paint/visual.usdc`和`pancake_mesh_paint/visual.usdc`，它们对应的Shape/Paint元数据保存在相应的`_shape/shape.json`和`_paint/generation.json`文件中。请使用Shape、Paint和USD命令准备这些输入。将两个参考图像保存为结果模型文件夹中的`reference.png`。

视觉效果在独立的Blender中运行；几何提取和装配使用Python结合NumPy、SciPy、PyYAML和OpenUSD。使用`python -m`标记Python阶段以便从仓库根目录解析导入。工作台和迷宫布局从现有USD中提取。曲面抓手使用其可见几何体创建新的凸形碰撞器。杯壁和头盔壳体在物理模拟和规划中保持为空心；整个对象上的单个凸包可以封闭它们的开口。

只有新的 Pancake 材料在其 `UsdUVTexture` 节点上使用了 `rbench:colorReference`。视觉更新将请求的热颜色除以该参考值来设置纹理乘数。它保持了图像连接；其他材料则保持原有的常色行为。

新变体携带相对USD引用和一个`SOURCE.json`。 图和煎饼源记录包含实际生成器设置。 连续的CAD网格和生成的网格分别进行识别；一个简单的球体仍然保持为解析球体。`assemble` 重写了这些任务的所有输出，因此在重新生成之前，请保留其他地方的手动编辑或更新作者指南。

`python -m scripts.build_assets.hunyuan` 提供了四个离线阶段：`shape`、`paint`、`usd` 和 `fit`。它不会在启动时导入 Isaac。Shape 和 Paint 在一个隔离的 Hunyuan3D-2.1 环境中运行；USD 转换和拟合则在独立的 Blender 中运行。请将模型权重和中间文件保存在仓库之外。

```bash
python -m scripts.build_assets.hunyuan shape --hunyuan-root /path/to/Hunyuan3D-2.1 --model /path/to/models --image reference.png --output /path/to/shape --remove-background
python -m scripts.build_assets.hunyuan paint --hunyuan-root /path/to/Hunyuan3D-2.1 --mesh /path/to/shape/shape.obj --image /path/to/shape/reference_cutout.png --output /path/to/paint
blender --background --python scripts/build_assets/hunyuan.py -- usd --input /path/to/paint/textured.obj --output /path/to/paint/visual.usdc
blender --background --python scripts/build_assets/hunyuan.py -- fit --input /path/to/paint/visual.usdc --output /path/to/fitted --size-m 0.13 0.06 0.15
```

形状重建几何；仅油漆为提供的网格生成PBR纹理。涂漆一个盒子并不能使其变成一个细节丰富的物体。显式背景移除可以防止软阴影图像变成几何形状。当前形状的默认设置为50步，分辨率384，种子0，最多50,000三角形。油漆保持网格边界，并使用一个1,024像素的纹理图集。

Blender 将 Y-up OBJ/GLB 转换为 Z-up USD。`fit` 会压缩导入变换并使视觉元素适应明确的米制尺寸；`--origin bottom` 适用于夹具，而 `--rotate-degrees` 可以对齐坐标轴。`--color`、`--metallic` 和 `--roughness` 用于在生成的纹理映射不适用时指定一致的制造表面处理。请将 USD 纹理依赖项保留在与视觉文件相同的目录中。

生成的几何体仍需检查：移除浮动/背景几何体，检查容器开口，分离移动链接后密封切割，并对齐碰撞代理、关节和抓取注释。 形状不提供这些模拟属性。 创建新的资产条目并仅更改意图任务引用。 刷新任务中的可见网格与简化隐藏碰撞形状分开；任务实例覆盖不会重写共享资产。 每个生成的模型都会记录其来源在`SOURCE.json`。

Hunyuan3D-2.1拥有自己的许可协议，允许在此使用这些资产。在采用渲染专家数据作为无限制训练数据之前，需要澄清其条款，即使用输出来改进其他AI模型。本批次的评估并未授予这一权限。

### 平衡悬挂拟合

运行`python -m scripts.build_assets.author_candidate_assets balance_suspension`之后，当生成的平衡已拟合时，它仅重新连接六个现有的实心杆到测量的安装垫片，并在`balance_generated/SOURCE.json`中记录作者坐标。它保留了翻转几何形状、物理设置和材料引用。


### 轮廓字母与数字文档

`python -m scripts.build_assets.feed_assets` 准备了 WORD-ASSEMBLY-01 和 BOOK-EXTRACT-01 模型。`--stage letters` 使用本地 RoboDojo USDZ 源文件夹中的 `b/d/j/o/r/t` 文件夹和 Noto Sans Bold 字体。`--select ABC` 限制重新构建。`--stage documents` 准备了三张打印的刚性卡片、一个剪贴板底座和一个被动夹具。两个阶段都需要 `--repo`、`--sources`、`--font` 和 `--output`。保持字体许可权与衍生资产。该工具生成 USD、凸多边形碰撞器、参数和出处信息；它不会修改共享模型，也不会创建信封托盘。在采用资产前，需验证手指接触、孔洞和支撑情况；预览渲染不足。


## 家族作者入口点

| 家族 | 入口点 | 保留预处理 |
| --- | --- | --- |
| Burette | `build_assets/burette_current_series.py` | 最终的固定装置、阀门和接收器变体；几何结构、光学和便携式归因辅助工具 |
| Electrorecovery | `build_assets/electrorecovery_series.py` | 四家族系列；`--finish-liquid` 应用现有的细胞表面配方到已安装的源捆綁中 |
| Rust 的序列化（pickling） | `build_assets/rust_pickling_variants.py` | 变体生成；`--finish-baths --library PATH --report FILE` 应用现有的浴清配置 |
| Limewater | `build_assets/limewater_assets.py` | 基准硬件、凹陷烧杯和过程显示。 |
| 澄清石灰水管 | `build_assets/limewater_tubing_route.py` | 端点路由、封闭碰撞网格和抓手间隙以确保安全。 |
| limewater 变体 | `build_assets/limewater_*_series.py` | 不同的烧杯、圆柱体、计量阀和支架族；现有的源网格保持不变。 |

这些命令是离线生产者。当前任务加载已准备的资产但不会调用它们。Blender源网格生成与CPU USD装配以及Isaac GPU检查保持分离。

迁移的一次性检出命令以及过时的 `task_attributes_shape_*.yaml` 选择器/检查器已退役。请使用通过 HF 分发的本地资产和当前任务中的单个 YAML 文件。现有的资产清单可以保留历史作者脚本名称作为出处；这些字符串不是 Python 导入。当最终的配方重新生成不可变共享资源时，材料/出处字节会被保留。

报告命令包括 `build_batch_report`、`build_task_gallery`、`compare_runs`、`package_videos` 和 `score_difficulty`。它们消耗已保存的结果和媒体。`package_videos` 还向专家队列提供了共享的视频索引辅助工具；它不再依赖于该队列模块。`score_difficulty` 用于按时间流速档位聚合 `result.json` 并计算难度曲线、`S` 与 `R`，详见[难度曲线打分与汇总](../docs/source/guides/difficulty-scoring.md)。
