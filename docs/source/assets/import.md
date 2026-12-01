# 离线资产整理工具与目标格式

现有运行加载器不变。资产整理在离线完成，成品保留一个 `asset.usd` 加载入口，允许保留内部 USD 分层和贴图。来源、许可和历史版本保留。

目录职责见下载资产库内的 `assets/README.md`（安装方法见[资产存储](storage.md)），任务引用见[clean/random 配置](../configuration/task.md)。

## 成品格式

```text
assets/models/<category>/<family>/variants/<style>/vN/
├── asset.usd          # 成品加载入口，可引用内部 USD 层
├── parameters.yaml    # 已适配任务的加载配方、相对 usd_path 和功能参数
├── asset.json         # 成品 ID、版本、入口、依赖、来源和许可
├── metadata.json      # 已有功能标注需要时保留
├── parts/            # 可选：实际引用的子层、网格和材质依赖
└── textures/         # 可选：本包贴图，也可保留原有效子目录
```

这是职责示意，不要求把所有贴图搬到 `textures/`。纯模型候选可以没有配方，但不能因此视为已经适配任务。统一入口不等于强制单文件：抽屉、传送带等保留层次、刚体归属、关节与驱动。

`.usd` 可使用文本或二进制编码，内部 `.usda`、`.usdc` 及必要的 USDZ 引用仍可使用。改后缀不等于转换；需要修改层内容时由 USD SDK 读写并检查依赖与物理信息。

`parameters.yaml` 中的 `asset_id` 是加载类型，`asset.json` 中的 `asset_id` 是具体成品身份；中央登记的 `ID@版本` 必须与成品清单一致。任务位置、随机范围、目标和专家步骤放在任务 YAML，共享包保存局部标注和默认物理设置。

按用途、外形和版本命名，例如 `containers/mug/variants/round_handle_001/v2/`。任务编号、数据集名和哈希不作为通用成品命名要求；来源 ID 和校验哈希留在记录字段。保留许可与实际运行依赖。删除旧包前检查任务、场景、配方、登记和间接 USD 引用，历史备份继续保留。

## 当前批处理入口：已有 USD 包

`asset_bulk` 接收已有 `asset.json` 指定的可运行 USD 及依赖，不是任意原始格式的一键转换器。资产工具环境需要 USD、YAML 和网格依赖，项目可选依赖见 `pyproject.toml`；不要在 Isaac 内置 Python 中混装另一份 `usd-core`。

从任意目录运行时，将该工作树加入 `PYTHONPATH`：

```sh
PYTHONPATH=/path/to/RBench python -m scripts.build_assets.asset_bulk \
  --root /path/to/RBench \
  --manifest /path/to/package-list.json \
  --output /path/to/artifacts/batch \
  --workers 12
```

清单是数组。每项包含 `key`（可读名称）、`source`、`target`（工作树相对目录）、`asset_id`、`version` 和 `category`。候选目标必须是独立的新目录。重叠、越界或重复目标会在批次启动前报错。输出目录在工作树外，原始包不会被覆盖。

以下清单选取真实已接入的源杯子，创建未存在的新候选。使用前核对目录、ID 与版本，不将示例 ID 直接当正式登记：

```json
[
  {
    "key": "mug_round_handle_demo",
    "source": "assets/models/containers/mug/variants/round_handle_001/v2",
    "target": "assets/models/containers/mug/variants/round_handle_demo/v1",
    "asset_id": "mug_round_handle_demo",
    "version": 1,
    "category": "containers"
  }
]
```

工具写入候选目录和外部 `batch.json`、逐包记录。检查每项 `status`、`error` 及对照信息；任一包未通过会返回非零状态，不能只看文件是否生成。候选不会自动登记或切换正式任务。并发根据实际 CPU 配额、内存和 I/O 设置，这一步主要处理文件与 USD 层，不靠 GPU 加速。

若模型引用 Isaac MDL，使用其安装环境或显式设置 `RBENCH_MDL_ROOT=/path/to/isaacsim/kit/mdl/core`。没有 MDL 依赖的模型不要求安装该 SDK。缺失依赖仍然失败，不回退成另一种材质。

- `asset_supplement`：使用 `--manifest`，或以 `--audit` 指定已有覆盖审计目录。批次数量由清单计算。
- `asset_readable_names`：使用 `--manifest`、可选 `--scope`、`--root`、`--output` 和 `--workers`。这是对候选副本的命名整理，原候选备份保留在外部输出目录；MDL/贴图引用只作路径替换并检查可逆性。
- `asset_batch_gpu` / `asset_bulk_gpu`：指定 `--root`、`--output`、`--gpu`；读取该输出目录现有队列。它们是离线对照场景，不是正式任务控制入口。当前工具清理没有重新认证 GPU 批处理性能。
- `asset_batch`：首轮批次复现入口；新批次优先使用 `asset_bulk`。
- `asset_package_audit`：由整理器调用的对照函数，没有独立审计 CLI。
- `asset_candidate`：可编辑副本入口，**会调用 `Flatten()`**。仅在明确需要展开层时使用；保留分层的迁移应使用 `asset_bulk`。
- `asset_intake_mvp` / `source_formats_mvp`：受限的 Python 辅助函数模块，没有通用转换 CLI，不进入任务运行时。

制作工具使用 `scripts.build_assets.<模块>`，GPU 资产检查工具使用 `scripts.check_assets.<模块>`；可用 `--help` 核对各自参数。GPU 工具只读取各自批次输出中的队列，不能随意混用两套队列。

## 原始格式的导入范围

已有可运行 USD 时优先整理成品，不重复重建。不同来源格式需要离线适配：

| 来源格式 | 当前实现 | 边界 |
| --- | --- | --- |
| USD / USDA / USDC / 分层 USD | `asset_bulk` 整理已有包及依赖 | 不修复源模型本来缺失的 UV、碰撞或关节 |
| USDZ | 已可运行包由依赖整理器处理；`source_formats_mvp.unpack_usdz()` 可解包并导出入口 | 该函数只接受顶层 USD 入口及无歧义安全路径 |
| GLB / OBJ | Blender 等来源工具离线导入；`scripts.build_assets.hunyuan` 保留外观导入实现 | 外观导入不自动补齐碰撞、功能标注或原生抓取，没有任意模型一键成品转换保证 |
| STL | `source_formats_mvp.stl_to_usd()` | 只导入三角网格；STL 不提供 UV、贴图或物理信息 |
| 3MF | `asset_intake_mvp.import_single_mesh_3mf()` | 只覆盖单模型文档、单 构建项；拒绝装配变换、逐面颜色和样本范围外扩展 |
| MJCF / XML | `asset_intake_mvp.rebuild_static_mjcf()` | 仅为既有静态托盘样本核对视觉及19片碰撞；不是任意 MJCF 动力学、关节或驱动转换器 |
| STEP | 外部 CAD 工具离线网格化后适配成品 | 本仓库没有通用 STEP CLI 或完整 CAD 语义转换保证 |

这些 MVP 函数的输入限制由实现显式检查。新增格式或特征先在独立候选中验证，不通过改后缀或新增运行时兼容分支绕过适配。

## 按格式运行

以下命令在仓库根目录执行。把 `/path/to/...` 换成真实路径，输出使用工作树外的新目录。Python 函数通过 heredoc 调用；不要给没有 `main()` 的模块传 `--input`，那不会执行转换。

离线 Python 环境可单独安装，勿改动 Isaac 自带环境：

```sh
python3.11 -m venv /path/to/asset-tools-env
/path/to/asset-tools-env/bin/python -m pip install -e '.[open-assets,usd]'
. /path/to/asset-tools-env/bin/activate
```

Blender 和下面 STEP 示例的 CadQuery 是独立工具，不由上述 extras 安装。下列“导入外观”只产出几何或材质候选，不自动生成碰撞、关节、任务配方、许可证或抓取标注。

### USD、USDA、USDC：整理已有成品

已有 `asset.json` 的包直接使用上面的 `asset_bulk` 清单命令。不要为了后缀统一先重导出、展开分层或重新生成碰撞。

只有一个来源 USD、还没有成品清单时，可先复制完整依赖图进行检查：

```sh
python - /path/to/source/model.usdc /path/to/new/usd-candidate <<'PY'
import sys
from pathlib import Path
from scripts.build_assets.asset_bulk import copy_graph

source = Path(sys.argv[1]).resolve()
target = Path(sys.argv[2]).resolve()
files, mapping, runtime = copy_graph(source.parent, target, source.name)
print("entry:", target / "asset.usd")
print("copied files:", len(files), "runtime materials:", runtime)
PY
```

`copy_graph()` 不替用户编写成品身份、来源、加载配方或功能标注；检查完成后才能建立对应清单。透明玻璃 USD、ArtVIP 关节资产、LabUtopia 和 Poly Haven USD 都走这一条路径；材质或关节不同不意味着换一个文件格式转换器。透明度、折射、关节限位等另做针对性对照。

### USDZ：解包，保留层和贴图

```sh
python - /path/to/source/cup.usdz /path/to/new/cup-unpacked <<'PY'
import sys
from scripts.build_assets.source_formats_mvp import unpack_usdz

print(unpack_usdz(sys.argv[1], sys.argv[2]))
PY
```

输出入口为 `asset.usd`，包内层和贴图保留。输入必须满足函数的顶层入口、安全路径和无重复目标要求。随后检查外部引用；解包成功不证明所有来源依赖已经闭合。此操作不调整杯子尺寸、根姿态或碰撞，不自动执行针对个别样本的姿态修补。

### GLB、glTF：Blender 导入外观

```sh
blender --background --python scripts/build_assets/hunyuan.py -- usd \
  --input /path/to/source/model.glb \
  --output /path/to/new/glb-export/visual.usdc
```

`.gltf` 也经过同一 glTF 导入分支，但需要其引用的 `.bin` 和图片一起存在；不要只复制 JSON 文件。该子命令只使用 Blender，不启动 Hunyuan 生成模型，也不需要生成模型权重。需要 Blender 提供 `import_scene.gltf` 和 `wm.usd_export`。

输出包括外观 USD、导出的贴图及 `visual.json`（导出器版本、包围盒记录）。`visual.json` 是临时导入记录，不是成品必需文件；将它保存到外部检查记录即可。脚本不导出动画、相机或灯光，不保证任意 glTF 扩展或材质都能等价转换；必须检查 UV、贴图、透明度、法线、尺度和朝向。

### OBJ + MTL + 图片：同一 Blender 入口

```sh
blender --background --python scripts/build_assets/hunyuan.py -- usd \
  --input /path/to/source/textured.obj \
  --output /path/to/new/obj-export/visual.usdc
```

例如 YCB 物体，输入目录必须包含 OBJ 所引用的 MTL 和图片，并保留相对路径。当前 OBJ 导入参数固定为 `forward_axis=NEGATIVE_Z, up_axis=Y`；源坐标不符合时不能直接当作已适配结果。OBJ 本身不能可靠表达物理单位，需与已知尺寸或原成品核对。ABC 已有蓝色成品的整理应走 USD 包整理，不通过此命令顺便恢复原 MTL、改颜色或重做碰撞。

### STL：导入三角网格，明确单位

以下示例的 `0.001` 表示源坐标使用毫米；若源坐标已经是米，填 `1`。这是必要输入，不能根据扩展名猜测。

```sh
python - /path/to/source/part.stl /path/to/new/stl-export/visual.usd 0.001 <<'PY'
import sys
from pathlib import Path
import numpy as np
from pxr import Usd, UsdGeom
from scripts.build_assets.source_formats_mvp import stl_to_usd, replace_mesh

source, output = Path(sys.argv[1]), Path(sys.argv[2])
scale = float(sys.argv[3])
if not np.isfinite(scale) or scale <= 0:
    raise ValueError("Source unit scale must be finite and positive")
output.parent.mkdir(parents=True, exist_ok=True)
mesh = stl_to_usd(source, output)
stage = Usd.Stage.Open(str(output))
replace_mesh(UsdGeom.Mesh(stage.GetPrimAtPath("/Model/Visual")),
             mesh.vertices * scale, mesh.faces)
stage.GetRootLayer().Save()
print(output)
PY
```

函数原样读入 STL 坐标并将 USD 标为米，因此例子显式缩放顶点及包围盒。输出采用中性灰材质，不含碰撞；STL 源本身不提供 UV、纹理、刚体或关节。坐标轴仍需确认，示例不自动转轴。

### 3MF：单网格读取与已接入成品对照

当前支持的是 LeSlider 一类已接入的单网格来源复核。下面先复制既有成品的依赖，再用来源网格检查候选中的对应节点；源与成品几何不一致会报错，不强行覆盖。

```sh
python - /path/to/source/part.3mf /path/to/existing/package \
  /path/to/new/3mf-candidate /Model/Visual <<'PY'
import sys
from pathlib import Path
from pxr import Usd
from scripts.build_assets.asset_intake_mvp import (
    copy_layer_graph, import_single_mesh_3mf, replace_identical_mesh,
)

raw, source, target = map(Path, sys.argv[1:4])
vertices, faces, info = import_single_mesh_3mf(raw)
copy_layer_graph(source, target)
stage = Usd.Stage.Open(str(target / "asset.usd"))
print(replace_identical_mesh(stage, sys.argv[4], vertices, faces))
stage.GetRootLayer().Save()
print(info)
PY
```

`/Model/Visual` 要替换成真实对应网格路径。函数按 3MF 声明的单位转换为米；不支持多 构建项、组件装配变换、逐面颜色或所拒绝的扩展。这里保留既有成品材质和物理设置，不将来源默认颜色自动覆盖到成品。`info` 中的灰色外观策略是旧样本记录，不是所有 3MF 的通用规定。没有对应成品的新 3MF 仍需编写外观输出和物理适配，当前没有一键入口。

### MJCF / XML：已有静态托盘的来源复核

该函数要求既有成品、一个视觉网格、19片源碰撞网格及特定节点结构。下列三个缩放值必须从原成品记录中读取，`1 1 1` 仅表示未缩放示例。

```sh
python - /path/to/source/tray.xml /path/to/existing/package \
  /path/to/new/mjcf-candidate 1 1 1 <<'PY'
import sys
from pathlib import Path
from pxr import Usd
from scripts.build_assets.asset_intake_mvp import copy_layer_graph, rebuild_static_mjcf

xml, source, target = map(Path, sys.argv[1:4])
scale = [float(v) for v in sys.argv[4:7]]
if len(scale) != 3 or any(not (0 < v < float("inf")) for v in scale):
    raise ValueError("Provide the three positive scales from the original package")
copy_layer_graph(source, target)
stage = Usd.Stage.Open(str(target / "asset.usd"))
print(rebuild_static_mjcf(xml, stage, scale))
stage.GetRootLayer().Save()
PY
```

源 XML 的 OBJ/MTL 等依赖保持原目录结构。函数会计算来源碰撞网格的凸包用于与已有网格逐点比较，不重新做碰撞分解，也不接受改变后的几何。带关节、执行器、接触规则、嵌套刚体或 include 的 MJCF 不在支持范围。已接入 RoboCasa／Objaverse 静态托盘优先整理现有 USD；不能将这个复核函数当作通用 MuJoCo→Isaac 转换器。

以上两个 `copy_layer_graph` 示例只复制运行模型及依赖，不复制成品清单或配方；用于外部复核。正式候选包应使用前述 `asset_bulk` 流程保留并更新已有登记字段。

### STEP：外部 CAD 网格化示例，尚非仓库通用转换器

仓库没有通用 STEP 导入 CLI。若需要导入新的**静态单体零件**，可在独立 CadQuery 环境先导出 STL，再执行上面的 STL→USD 示例。以下是外部工具示例，不是本仓库已验收的转换命令，不适用于落球器整机、关节装配或需要保留 CAD 颜色的资产。

```sh
python3.11 -m venv /path/to/cad-tools-env
/path/to/cad-tools-env/bin/python -m pip install 'cadquery==2.8.0'
/path/to/cad-tools-env/bin/python - /path/to/source/part.step \
  /path/to/new/step-export/part.stl <<'PY'
import sys
from pathlib import Path
import cadquery as cq

output = Path(sys.argv[2])
if output.exists():
    raise FileExistsError(output)
shape = cq.Shape.importStep(sys.argv[1], unit="MM")
if len(shape.Solids()) != 1:
    raise ValueError("This example accepts one solid only; preserve assemblies separately")
output.parent.mkdir(parents=True, exist_ok=True)
cq.exporters.export(shape, str(output), tolerance=0.05, angularTolerance=0.1)
print(output)
PY
```

此例指定 CAD 输出坐标为毫米，后续 STL 示例须使用 `0.001`；`tolerance=0.05` 是网格化弦差参数，不是碰撞或任务容差。它会损失 CAD 参数、面颜色和装配语义，只有无此保留需求的单体可采用。已有 STEP 派生成品直接整理其 USD，保留原来的层次、碰撞、转轴和驱动。API 依据：[CadQuery 类参考](https://cadquery.readthedocs.io/en/latest/classreference.html)。当前文档更新未安装或实跑 CadQuery，此段需在选定 CAD 环境中验证后再用于生产导入。

### 贴图、MTL、MDL、HDR/EXR 与未覆盖格式

图片和材质文件不是独立物体转换入口：MTL 随 OBJ 导入；PNG/JPG 等随 USD 依赖收拢；MDL 保留实际实现和依赖；HDR/EXR 保留照明用途及原动态范围。不为了统一后缀将它们全部转成 PNG，也不将玻璃着色器替换为普通不透明材质。

PLY、URDF、FBX、任意动态 MJCF、复杂 3MF 装配目前没有本文已验证的通用入口。遇到这些来源先做小样本适配，不能套用 STL 方法丢掉颜色、关节或装配后宣称转换完成。来源数据集名称不决定导入方法，应以实际文件和功能特征选择以上路径。

## 从外观导出到正式包还差什么

| 阶段 | 产出与要求 |
| --- | --- |
| 来源导入 | 外观 USD 与依赖；保存导入工具版本、来源和许可到外部记录 |
| 功能适配 | 复用与外观匹配的已有碰撞、关节、质量和功能标注；新资产缺失时需要单独制作，不能由导出命令推断 |
| 成品登记 | 建立真实 `asset.json`、需要的 `parameters.yaml`／`metadata.json`；来源与许可进入现有字段，不新增平行清单体系 |
| 包整理 | 通过 `asset_bulk` 将成品及依赖收拢到新版本，检查搬迁、引用、身份与数值等价 |
| 任务接入 | 显式选择候选配方，验证所改变的外观、物理功能及任务行为 |

`hunyuan package` 是另一条受限的刚性 compound 外观替换工具，会写 `VISUAL.json`，含生成模型专用来源描述且不收拢全部外部引用；不能直接当成任意开源格式的最终打包命令。本页不建议用它替代正式包整理。

## 检查与任务接入

审计通过要求包括依赖可解析、材质及贴图内容一致、几何／碰撞／关节数值一致、搬迁后可加载。旧配方自身失败要单独标记，不能把新旧同样失败当成功能通过。所有数值容差和任务验收标准保持原有设置。

通过后显式登记成品身份和路径，再将任务的 `asset` 指向候选 `parameters.yaml`。中央登记、包内身份和预导出工位清单需要一致。实际缓存场景可能位于 `designs/`，不能只按目录名忽略它。

```sh
python -m scripts.build_assets.package verify --package assets
python -m scripts.build_assets.build_asset_index --check
```

以上是软件和包检查。材质变化、碰撞或机构变化另需相应渲染、承载、开合等对照；任务适配还需真实抓取、支撑和判分证据。静态整理、物理功能和完整任务分别记录，失败录像、来源和许可证继续保留。

## W-U03、W-U08 的资产适配

两个任务复用分类目录中的独立变体，任务配置只选择配方和实例参数。原始 RoboDojo USDZ、纹理、来源版本及许可说明随依赖保留，不把数据集代码许可当作模型许可。未用于当前任务的候选不能仅凭任务 YAML 未引用就删除，仍需检查 USD、配方及工具的间接引用。

W-U03 的加宽插片制作集中在一个离线入口，原有凸单元辅助实现已并入其中：

```sh
python -m scripts.build_assets.tool_recess_clearance \
  assets/models/mechanisms/tool_transfer/variants/moving_w01/v1 \
  /path/to/evidence/candidates/moving_w01_roomy/v1 \
  --clearance-m 0.004
```

源包只读，输出目录必须不存在且位于正式 `assets/` 目录外。候选使用相对路径引用源包；搬入正式位置时必须重新定位引用并检查完整依赖，不能直接移动后假定仍可加载。配方记录保存在家族的 `designs/roomy_recess/recipe.json`。

W-U08 的 `s02_contact_area` 纸张层依赖 `s02_high_contrast` 和原纸张、印迹纹理，三者均保留。纸张外观和功能在资产中声明，接触触发印迹、实际印面投影及越界面积计算在任务中实现。材质所引用的 `gltf/pbr.mdl` 为 Isaac 材质库运行依赖，单独记录，不冒充包内纹理。

浏览索引由 `python -m scripts.build_assets.build_asset_index` 生成，并用 `--check` 核对。清单、软件检查与原生操作验收分别记录：源码可打开、碰撞已声明或预览正常，都不能代表该款杂物已经通过机器人接触测试。当前原生结果及已知失败见[装配任务说明](../tasks/index.md)。

## 翻牌与开盖任务的制作入口

W-U15、W-U17 的当前成品沿用本页成品格式；不增加运行时格式兼容分支。`asset.usd` 保存真实几何、碰撞、关节和材质，`parameters.yaml` 保留现有加载配方。`metadata.json` 按已有 `geometry`、`physics`、`visual`、`active`、`passive` 字典记录，必要的历史测量字段仍保留；`passive.functional` 的把手或支撑点使用所属刚体局部米制坐标、WXYZ 四元数。

`functional_metadata.complete_metadata()` 是供离线制作脚本调用的辅助函数，没有独立 CLI。它从已有 USD 和测量记录补齐字典，不能计算新抓取姿态或代替物理验证。

在独立候选工作树中制作，输出版本必须尚不存在。已有版本会被拒绝覆盖；不要重新生成已经验证的模型来完成命名或清单整理。

### 独立生成盒盖

```sh
python -m scripts.build_assets.generated_cover \
  --root /path/to/candidate-worktree \
  --source /path/to/embodiedgen-output \
  --reference /path/to/approved-reference.png \
  --variant oval_handle --version 2 \
  --finger-origin-offset-m 0.032
```

`--source` 需要 `generated_raw.npz`、`generated_raw.glb`、`generation.json`。当前支持 `oval_handle`、`fin_handle`；立片款使用其自己的测量和抓取参数。新命令不继续制作已淘汰的圆弧盖。

制作需要 USD Python、NumPy、trimesh、Shapely、rtree、PyYAML、CoACD。CoACD 由 `generated_cover_collision` 子进程运行，避免与 USD 原生库冲突。原始网格及缓存保留在外部 `--source` 目录；成品只保存运行 USD、配方、统一标注、参考图、便携的生成记录和来源说明。代码许可证不自动构成生成物的重新许可。

### 空腔与实心干扰盒

```sh
python -m scripts.build_assets.covered_sorting --root /path/to/candidate-worktree
```

从已存在的 `sorting_carrier/variants/length_160/v2` 制作 `empty/v1` 和 `solid/v1`，保留源壳与实际依赖。该入口不再顺带生成旧侧边抓取盖；已有目标目录时停止。来源说明区分当前 RoboDojo 外壳与历史内部通道生成记录。需要 USD Python、trimesh、Shapely、mapbox-earcut、PyYAML。

### 托盘造型及颜色变体

```sh
python -m scripts.build_assets.rule_asset_variety \
  --root /path/to/candidate-worktree --report /path/to/artifacts/packages.json
python -m scripts.build_assets.rule_asset_variety \
  --root /path/to/candidate-worktree --report /path/to/artifacts/packages.json \
  --register-only
python -m scripts.build_assets.build_asset_index
```

先准备两款基础盖、空腔／实心盒和现有 ArtVIP 托盘来源包。工具复用当前三槽载台及源碰撞，创建两种完整托盘造型和纯颜色包。`--resume` 只校验并续接身份匹配的产物；`--register-only` 更新既有登记与索引，不建立另一套目录。工具需要 USD Python、NumPy、PyYAML、OmegaConf。

资产身份、版本与登记必须一致。纯颜色包保留来源证据，但不直接继承原模型“当前任务已通过”的结论；最新任务状态分别见 [W-U15](../tasks/W-U15.md) 和 [W-U17](../tasks/W-U17.md)。

旧候选、旧制作脚本和原始生成 GLB 保存在外部历史归档，不随正式任务包进入提交范围。归档恢复命令与文件清单保存在本轮外部整理报告，原工作树继续保留。


## 资产格式和离线创作

运行时使用现有的加载器，并遵循以下包合同：

```text
assets/models/<category>/<family>/variants/<descriptive-name>/vN/
  asset.usd             # One runtime entry; layers are allowed
  parameters.yaml       # Existing loader recipe and local functional parameters
  asset.json            # Identity, files, dependencies and provenance
  metadata.json         # Geometry and functional annotations, when applicable
  designs/              # Notices, license text and preserved source metadata
  parts/                # Required USD/USDZ layers and their textures
```

USDZ 是一个必需的源模型依赖项，通过 `asset.usd` 引用，而不是第二个运行时加载器。YCB GLB 转换是离线进行的。不要仅仅为了规范化文件名而更改扩展名或重新构建现有的碰撞几何体。

在空候选检出目录中运行作者工具；工具拒绝现有目标。源下载和验证记录应位于仓库之外。

| 模块 | 功能及所需输入 |
| --- | --- |
| `scripts.build_assets.selective_search_assets` | 当前过山车、连续旋转台和更大白色篮子；需要 `--root` 目录下的现有源代码包 |
| `scripts.build_assets.track_obstacle_assets` | 紧凑障碍物包；源树 `<key>/object.usdz` 及 `upstream-metadata.json`，修订版和许可；`--only-tall-vehicles` 重用了现有的完整车辆包 |
| `scripts.build_assets.cup_obstacle_variants` | 嵌面倒置杯和微型/宽车辆；RoboDojo相关的源树、修订和许可 |
| `scripts.build_assets.catch_track_pools` | 更多的YCB/RoboDojo杯具、餐具、钢笔、瓶子和ABC回收托盘；输入布局如下 |

```sh
python -m scripts.build_assets.selective_search_assets --root /path/to/candidate
python -m scripts.build_assets.track_obstacle_assets --root /path/to/candidate \
  --sources /path/to/compact-obstacle-sources --revision SOURCE_REVISION \
  --license-file /path/to/LICENSE-RoboDojo.txt
python -m scripts.build_assets.track_obstacle_assets --root /path/to/candidate \
  --only-tall-vehicles --license-file /path/to/LICENSE-RoboDojo.txt
python -m scripts.build_assets.cup_obstacle_variants --root /path/to/candidate \
  --sources /path/to/RoboDojo --revision SOURCE_REVISION \
  --license-file /path/to/LICENSE-RoboDojo.txt
python -m scripts.build_assets.catch_track_pools --root /path/to/candidate \
  --sources /path/to/sources --converted /path/to/converted \
  --abc-tray /path/to/existing/abc-tray-package
```

对于最后的命令，`sources/Rigid/<category>/<id>/` 包含 `object.usdz` 和 `metadata.json`；`sources/YCB/065-a_cups/` 和 `065-e_cups/` 包含 `textured.glb` 和 `collision.glb`；源根目录包含 `LICENSE-RoboDojo.txt` 和 `LICENSE-YCB.txt`。`converted/YCB/<name>/source.usdc` 及其纹理使用现有的 Blender USD 导出器准备。请参阅[格式导入命令](import.md)。

两个较旧工具的`--include-historical`选项仅重新创建已退役的实验：纯色杯子、带柄倒置杯子或低盘子。它们不包括在默认生成和当前目录册中。对于维护的任务资产池，请勿使用该选项。

RoboDojo的源代码修订版是`269457a3b42d8d0ae69898a601f2c1487c2f826e`，用于最新的添加内容；早期的源代码版本仍保留在其manifest中。YCB的源代码修订版是`29be64fdd95b4881f244152ad653058e0a48c28f`。源记录：[RoboDojo](https://huggingface.co/datasets/RoboDojo-Benchmark/RoboDojo)，[Habitat YCB](https://huggingface.co/datasets/ai-habitat/ycb)。


## 支盖与挡风的现行制作工具

`scripts.build_assets` 中保留 `straight_support_rods`、`fit_fan_guard`、`repair_toolbox_shell`、`lid_wind_appearance_variants`、`wrench_variants`、`wrench_access_insert` 和 `lid_prop_appearance`。各模块对新候选目录、源数据和许可有独立要求，先读实际参数；不得将旧 `scripts/build_assets/` 当成现行位置。

```bash
python -m scripts.build_assets.lid_prop_appearance --help
```

成对箱体/盖的颜色版本和静态盘适配不改变任务配方；制作后仍需依赖、碰撞、功能和完整任务验证。源RoboDojo模型ID、修订、PBR与许可随包保留。
