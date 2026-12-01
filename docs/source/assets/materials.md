# 材质、共享贴图与许可

## 任务退休后共享涂层资源保留不变

退役D-BOND任务文档并不会取消其共享表面输入。在`50080230`处，`scripts/build_assets/limewater_asset_surfaces.py`（此前在`228d01a3`处名为`scripts/prepare/limewater_asset_surfaces.py`）读取`assets/models/laboratory/bond_cover/surfaces`；圆柱体、计量表/阀门和支架作者模块调用其`apply_surface()`方法。L-CARBONATE-01仍然保留在最终页面的第25行。这是一项已验证的作者依赖关系，而不是证明当前所有默认设置或所有预烘焙组合都已被物理接受的证据。文档变更不会移除任何源纹理或资产。

| 资源 | 从源记录保留的出处 | 通道/使用方 |
| --- | --- | --- |
| `assets/models/laboratory/bond_cover/surfaces/{satin,crosshatch,beadblast,cast,brushed}_{gray,roughness}.png` | RBench 随机生成表面贴图，Apache-2.0；历史生成脚本位于 `scripts.prepare.bond_inserts` / `bond_fixtures`（在 50080230 版本后移除；烘焙贴图仍作为输入使用） | 液态石灰表面分别对应平滑珐琅、哑光珐琅、细腻粉末、纹理涂层和定向涂层。`apply_surface()` 使用原始灰度漫反射和原始粗糙度。这些是表面涂层，而非质量、惯性、摩擦或压力属性的改变。 |
| `assets/shared/textures/Metal012_2K-JPG_{NormalGL,Roughness,Metalness}.jpg` | ambientCG, Lennart Demes, CC0-1.0; `assets/shared/provenance/warehouse_pbr.json` | OpenGL法线和标量数据使用原始空间。Limewater作者工具使用NormalGL；保留的材料构建器在声明的其他通道中使用。历史本地集缺乏基础颜色和位移图；不要声称这些映射存在。 |
| `assets/shared/textures/coat.png` | RBench 随机生成，Apache-2.0；`assets/models/furniture/wc_workbench_frame_graphite/v3/asset.json` | sRGB 基础色在 `bond_materials.py`；这不是上面原始程序生成灰涂层的相同输入。 |
| `assets/shared/textures/walnut.png` | 黑核桃木饰面 的 Poly Haven，Jenelle van Heerden，CC0-1.0 | 仅记录了sRGB基础颜色；未记录局部木材的法线、粗糙度和金属度通道。原始报告引用了 `design_drawer_raised_bow_bar/v3/asset.json`；当前 `bond_materials.py` 的来源记录引用的是v2。在重新分发之前，请验证实际安装的资产清单 文件，而不是默默地选择一个版本。 |

水垢助手保留了现有的UV；只有缺失的网格`st`在0.04米的尺度上进行面变异性度量投影。它的法线解码将XY轴缩放至光泽强度，并使用重复卷绕。它检查文件是否存在，写入相对Sdf路径并绑定到显式的不透明渲染目标；它不会重新着色透明处理表面。这些代码事实并不能证明当前纹理文件的存在性：该库是外部分发的，在这次审查中并未重新生成或下载。

旧的网格族（`objects/bond_insert`，`laboratory/bond_cover`，`tools/bond_fixture`，`objects/bond_weight`）在资产库中保留了其源记录。历史源映射是`Rigid/factory_nut/00000`，用于盖子/支架的平板是`Rigid/plate/00002`，重量为`Rigid/bell/00000`。这些信息在RoboDojo修订版`35efbc7dedfdbeeb6e95fb749bd885d73d483e41`中有所记载。Apache-2.0发布的声明和SHA锁定仍然保留在`source/provenance.json`中，原始模型元数据和`LICENSE.Apache-2.0`文件中；该声明并未确立原始创作者的归属。六边形/方形/圆形/三叶形/法兰形是本地衍生品，而不是五个独立的上游模型。当前保留的任务YAML并未直接选择这些已退休任务的网格，但它们仍需使用的表面目录必须保持可用。不要仅凭任务的退休来推断安全的资产删除。
