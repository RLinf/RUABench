# R-FOAM-01：培养过程消泡剂按需滴加

配置标识：`R-FOAM-01`。

当前编号：**task 28**。当前默认通过真实推压手动消泡注射器维持120秒连续控制，显示溶氧始终须在[30%,50%)内；结束时没有额外停滴或撤手阶段。

## 场景、操作与判分

当前默认培养持续120仿真秒（continuous_control）。真实推压固定直立的25 mL注射器，按0.1个百分点舍入后的DO显示值须始终≥30.0%且<50.0%；任一过程子步越界即锁存失败，之后恢复合格读数也不能补救。泡沫高度随DO显示值映射，没有独立的94 mm毫米判定。120秒结束，无额外等待、停滴或撤手要求；历史300秒/末30秒观察条件不适用于当前默认。

被动滑轨实测前进行程决定投量，无电动位置驱动、无补液；接触不能直接触发固定剂量。帽直径34 mm、有效行程60.015 mm、内径23.03 mm；3 mL参考量约对应7.20 mm推进。slow_press控制轴向末端路径速度，但判分仍按实测运动和过程。

消泡剂逐渐混匀、降低泡沫也降低氧传递；活性衰减但物料不凭空消失。DO显示与阈值共用0.1%精度。固定通气和浸入探头是装置条件，不是额外控制。单次中等投量或固定时序也可能成功，不能宣称强制反复干预；工程模型不代表真实生物培养。

## 运行和选择几何体

```bash
python -m rbench run --task R-FOAM-01 --check-config
python -m rbench run --task R-FOAM-01 --seed 0 --mode offline --camera \
  --planner-python /path/to/curobo/bin/python --output outputs/foam-default
python -m rbench run --task R-FOAM-01 --variant design_02 --check-config
```

默认以及`design_02`至`design_05`提供了五种完整的几何配对。每种配对选择每个家族中的五种设计之一；这种覆盖并不包括每种跨家族组合。

| 资产家族 | 设计 × 纹理 × 颜色 | 变异与保留功能 |
| --- | --- | --- |
| `manual_syringe` | 5 × 1 × 5 = 25 | 固定手指翼轮廓和局部聚合物颜色；透明枪管、23.03 mm 内径、25 mL 冲程和移动盖子几何形状保持不变。 |
| `manual_syringe_stand` | 5 × 5 × 5 = 125 | 钢质底座印记、涂层和颜色；两个筒夹、金属杆和橡胶衬套仍保持其功能。 |
| `foam_manual_reactor` | 5 × 1 × 5 = 25 | 外部支撑和电机/底座的颜色；透明容器、工艺液体、湿泡沫、探针和气体管线保持原有材料。 |
| `foam_manual_display` | 5 × 5 × 5 = 125 | 容器形状、表面处理 和容器颜色；LCD 数字和功能标签保持其含义。 |

这是300种可选的家族组合，每种家族有一个校准的尺寸。仅包含材料的组合共享相应的物理结构。五对几何形状在种子0的实际仿真运行中有完整的结果；默认设置也通过独立的`R-FOAM-01`条目进行了验证。设计具有三视图的外观和碰撞检查以及基准设计的材料矩阵。

注射器使用了一个直径为34毫米的圆顶帽和一个可用行程为60.015毫米的行程。3 mL的标准添加对应于大约7.20 mm的实际前向移动。这仅作为专家参考值，而不是固定剂量执行器。重定时的轴向 `slow_press` 技能明确限制了末端执行器路径的速度；普通运动目标则保持其原有行为。

## 资产重用与来源追踪

实验室支持和注射器均基于每家族元数据/源记录中记录的真实设备参考设计。导入的浸入式探头和仪器衍生几何形状来自[ChemLab-Assets](https://huggingface.co/datasets/MBZUAI/ChemLab-Assets)，并且交付包中保留了来源修订版、作者信息、修改记录以及**CC-BY-NC-4.0**许可声明。本地作者的注射器/支撑几何形状保留其Apache-2.0许可声明。属性颜色永远不会重新着色过程中的液体或泡沫。

当前的变体引用固定版本的源几何形状和共享材料；所引用的基础包是必需的依赖项，而不是额外的任务变体。它们的作者脚本字段保留了历史出处。属性构造脚本位于 `scripts/build_assets/foam_syringe_series.py` 和 `foam_reactor_display_series.py`；这三种更宽的反应器基础使用 `foam_reactor_clearance.py` 的修订版以保持与仪表旁的间隙。

旧R-PHOTO-01已退役；R-FOAM-01为当前独立注册任务，不再指向旧光生产任务。

## 配置入口与最小运行

配置：`rbench/task/config/R-FOAM-01/task.yaml`；实现：`rbench.task.tasks.r_foam_01:Task`。当前编号来自 `rbench/task/catalogue.json`，跨版本引用使用稳定ID。

```bash
python -m rbench run --task R-FOAM-01 --seed 0 --check-config
python -m rbench run --task R-FOAM-01 --seed 0 --mode offline --expert --output outputs/r-foam-01-seed0
```

第一条仅配置检查，不启动Isaac；第二条需要[运行环境和资产](../quickstart.md)，本次文档迁移未执行。需要录像时按[相机与录制](../configuration/capture.md)启用，独立cuRobo环境使用 `--planner-python`。

本任务支持的命名变体：`design_02`, `design_03`, `design_04`, `design_05`。用 `--variant <名称>` 选择，省略时使用默认层；`inherit: false` 的历史/诊断变体自包含，不能视为默认任务已验收。默认布局本身也可能随机，seed复现须固定代码、资产和候选顺序，见[随机化规则](../configuration/task.md)。

## 视频／示例

当前基线匹配的视频待补。下方历史运行标识用于查找原证据包，不提供未经确认的播放链接；静态截图和重渲染不等于新增原生成功。

## 验证情况与已知限制

```{warning}
本页对应源码基线 `00161697d`。本次只做文档和软件检查，未运行Isaac/GPU。以下成功、失败与局部诊断均属于各自冻结版本；未注明覆盖的种子、变体、视觉策略和人工验收保持未验证。离线专家规划等待暂停仿真，不代表实时策略成绩。
```

### 来源版本媒体

[观看60秒、5×预览](../_static/foam-control-preview.mp4)。![实际仿真的消泡场景](../_static/foam-control-preview.png)

以上为源版本材料；对应物理/重渲染范围以原验证摘要为准，未作为00161697d的新运行。
