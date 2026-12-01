# PANCAKE-FLIP-01：单面煎牛排、装盘并归还锅铲

配置标识：`PANCAKE-FLIP-01`。

当前编号：**task 27**。目标：单面煎牛排、装盘并归还锅铲。

## v19 离线采集专家

当前专家同步自本地冻结版本 `e4e4b0ed7e24ab3c2d4ecc3567ae9603201b8fe4`（v19），以首次采集版本 `c500ee62eaef6ef3f5aed5e3438defed17afeeca` 为对照。配置包含51个步骤，任务可按实测状态跳过已满足的阶段；配置步骤数不等于每回合实际提交的命令数。

| 设置 | 当前值与作用 |
|---|---|
| 采集协议 | offline单环境；物理与密集关节控制200Hz，专家25Hz；主视角/腕视角RGB 640×480、20Hz |
| 总预算 | 36000物理步，即180仿真秒；原热学、熟度和成功/失败判据保持 |
| 规划预算 | 单请求默认60墙钟秒，规划初始化300墙钟秒；离线等待暂停物理推进。显式CLI/环境超时覆盖仍按共享入口生效 |
| 拾铲与握持 | 利用夹爪对称性统一拾取朝向；携持时每指额外4N闭合力，释放前显式清零，失败/终止清理 |
| 锅沿接近 | 第一段高度偏移85mm、轨迹时间倍率 2.0；保留锅碰撞检查，按实测工具位姿进行有界恢复 |
| 固定铲尖 | 12.5°/10°/7.5°/5°四段共享20秒；完整轨迹后保持0.1秒，计划尖端路径6mm和执行8mm/0.05秒保护；专用TCP路径目标权重5 |
| 补插 | 中间对准容差5mm/0.035rad；补插上限25mm。后续v20试过的65mm上限不在此版本中 |
| 装盘 | 高位转移和平铲下降Y偏移15mm；仅10°/20°/30°倾转改为65mm，完整轨迹后保持并按当前物理装盘条件提前结束 |
| 归还工具 | 松爪后沿固定方向撤15/30/50mm，再上撤；评测在原生终态步结算 |

评测使用同一原生终态。食品在盘内、工具释放并受到稳定承托等条件须联合持续 0.6 秒，达到要求的物理步即结算。专家与策略均可运行本任务。

迁入新共享运动逻辑时，28个普通移动阶段显式设置 `require_motion_complete: false`，复现冻结v19的实测位姿到达结束时机。其他任务保留默认等待轨迹完成；本任务启用 `object_pose_recovery` 和 `trajectory_completion_dwell_s` 的阶段仍执行完整轨迹和保持检查，这个兼容选项不会绕过这些保护。

回放必须同时应用8维关节/夹爪位置目标及独立的 `gripper_closing_effort_n` 字段，包括释放时的0；4N是每指额外控制力，不能解释成测得的接触力或总夹紧力。事件新增专家阶段、实测握持关系、纠偏反馈和专家完成记录，便于对照失败阶段；它们不参与评分。

### v19 的验证范围

本地正式成功清单共20条，包含8个历史源码版本，其中10条来自冻结v19。最后一次固定v19补采15个预选布局，接纳6条，失败9条：铲取承托不足4条、撤铲IK无解2条、归还后的工具稳定条件不满足3条。原生成功之后还经过格式、动作、双视角和实际布局审核；旧7条沿用用户明确接纳及原质量标签。

这些物理结果属于冻结v19。本次向最新上游迁移使用配置/评分/布局对照和软件回归验证，未在迁移提交上重新运行Isaac完整回合，不能据旧轨迹宣称迁移后的原生回归已通过。原始HDF5、视频和实验缓存保存在仓库外，不随源码PR提交。

当前判据允许装盘过程中翻面、偏盘边或倾斜；文字指令中的 `without flipping it` 与装盘动作的约束范围仍需进一步明确。补足成功数量不代表所有布局已经稳定，失败机制仍保留。下面的旧版本记录作为历史证据阅读。

## 牛排任务（PANCAKE-FLIP-01）

当前目标是单面煎制、铲起一次、低位滑落装盘、归还锅铲。任务注册ID和原有调用接口保留；不再要求当前单面模式翻面煎两面。牛排整块随熟化连续显色，超过合格上限后加深焦黑。

## 单一任务文件与配置

只注册一个任务：`PANCAKE-FLIP-01 → rbench.task.tasks.pancake_flip:PancakeFlipTask`。
任务流程、盘内与碰桌判定、锅铲落座和抓取适配、连续熟化显色、干扰物采样都在同一文件内，以私有函数和辅助类组织。
USD读取仍延迟到原来的运行阶段，任务身份与共享运行接口保留。

| 文件 | 职责 |
|---|---|
| `rbench/task/tasks/pancake_flip.py` | 任务及全部专用辅助行为；保留原有双面兼容验证分支 |
| `rbench/task/config/PANCAKE-FLIP-01/task.yaml` | 当前clean配置、显式成品资产池及专家流程 |
| `rbench/task/config/PANCAKE-FLIP-01/task.yaml` 的 `variants.random` | 继承clean，声明光照、干扰物和分高度操作保护区 |

25个操作区及其量取来源逐值迁入`distractors.clearance`；模型自身轮廓与校验值继续归属资产元信息。
配置目录只维护一个task.yaml，random放在variants内。现用成品由原加载器直接读取，制作代码不作为任务运行依赖交付。

## 清洁 / 随机

clean使用正式池和已有合法位置/朝向采样。目前核心实体池各保留一款，不能据此宣称已经随机两款锅或支架。锅铲与支架维持现有共同偏移关系。

random继承clean的操作资产和位置规则，继续使用0.85–1.15光照强度变化，并从12款完整物品中不重复抽取4–6件干扰物。4件时至少2件、5–6件时至少3件分布在锅、盘子和铲架附近，轮廓间距2–16厘米；完整物体距桌边至少8厘米，干扰物之间至少3厘米。真实碰撞和规划碰撞检查继续生效。

来源记录中移除了已经不再被当前采样器读取的`corridor_half_width_m`和`tool_approach_clearance_m`两个声明。18个执行/几何函数的AST与整理前一致；没有借整理改变实际采样、专家、抓取或判分。

## 当前保留的锅铲

成品库、正式任务和浏览目录统一保留红柄开槽铲v5。其余4款未用成品与红柄铲3个旧版本移出当前工作树、归档保留，不再显示为可用随机款式。保留版的几何、物理配方、来源和许可内容没有改变。

## 正式入口已统一

默认与random共用等比例分离锅、红柄铲v5、白色方盘和15.5厘米支架，以及上述v19的51步配置、实际落座和抓柄适配。支架与铲子的适配标注归属资产配方，执行逻辑在 `pancake_flip.py`；不再导入工作树外的试验补丁。

装盘与归位统一启用已讨论的物理判分：牛排过半在盘内并由盘支撑、无桌面接触，锅铲放回后由支架承重并在松手后稳定。旧6毫米/5度归位约束只保留于未启用该模式的兼容分支，当前正式入口不使用。详见统一入口与具体门槛（见本页）。

## 单面煎牛排：过熟与碰桌判分

来源记录中只修改单面煎制模式的两项失败规则。抓取、碰撞、装盘和锅铲归位条件未调整；旧双面模式保留原规则。

| 项目 | 规则 |
| --- | --- |
| 熟化成功范围 | `cooked_range`，当前为闭区间 `[0.55, 1.25]` |
| 过熟失败 | 熟化值严格大于 `cooked_range[1]`，立即返回 `steak_overcooked`，即使已经装盘、归还工具也失败 |
| 严重焦黑参考 | `burn_limit: 1.35` 留给热外观；单面任务不再等到这一值才失败 |
| 碰桌确认 | 牛排任意真实碰撞体与桌板或桌面支撑碰撞体连续接触 `table_contact_dwell_s: 0.10` 秒 |
| 碰桌失败 | 确认后返回 `steak_touched_table`；部分搭盘、部分碰桌同样失败 |
| 接触噪声 | 短于确认时间的接触不会锁存失败；脱离接触后计时清零，不累加多次短接触 |
| 信息缺失 | 缺失接触数据不能作为连续接触证据；原有装盘检查仍拒绝在缺失数据时成功 |
| 锁存和重置 | 已确认碰桌后移回盘内仍失败；新回合 reset 清除锁存和计时 |
| 掉出桌面 | 原有中心高度低于0.78米的失败检查保留，和碰桌检查分别工作 |

接触时间使用仿真时间，在任务物理更新中记录；同一时间戳重复调用不会累计时间。若所有成功条件持续满足0.6秒，仍按原规则成功。

正常回合在过熟后即终止，因此不会继续运行到1.35来展示更深焦黑；1.35外观可通过离线材质预览检查。此轮保留原有连续显色，不修改材质。

改动文件：`rbench/task/tasks/pancake_flip.py`、`rbench/task/config/PANCAKE-FLIP-01/task.yaml`、`tests/tasks/test_steak_single_scoop.py`、`tests/tasks/test_steak_failure_rules.py`。`task.yaml` 的 `variants.random`继承相同判分，不另设阈值。

阈值、短接触、间歇接触、部分搭盘、锁存、重置和旧双面模式由软件检查覆盖。完整回合结果及其适用版本见交付状态（见本页）。

## 牛排任务的运行资产

正式入口引用5个核心包和12个已有干扰物包。核心池各保留一款；新锅、支架、盘子及其他锅铲的历史候选没有加入正式池。当前任务交付固定成品及其运行依赖，原历史资产和实验保留在原工作树及外部归档。

成品沿用asset.usd、parameters.yaml、asset.json和SOURCE.json或designs内的来源/许可记录；允许包内USD子层与贴图，不增加运行格式加载器。加热炉与锅是分离的几何部件，锅保留完整锅腔碰撞。

## 默认引用

| 实体或干扰物 | 包路径 |
|---|---|
| `distractor:bottle_022` | `assets/models/containers/bottle/variants/profile_00022/v3` |
| `distractor:bottle_041` | `assets/models/containers/bottle/variants/profile_00041/v3` |
| `distractor:mug_003` | `assets/models/containers/mug/variants/native_profile_00003/v6` |
| `distractor:mug_001` | `assets/models/containers/mug/variants/whole_00001/v2` |
| `distractor:mug_002` | `assets/models/containers/mug/variants/whole_00002/v2` |
| `plate` | `assets/models/containers/serving_plate/variants/white_porcelain_square/v2` |
| `tool_pad` | `assets/models/containers/utensil_rest/variants/raised_open_cradle/v1` |
| `hotplate` | `assets/models/mechanisms/griddle/variants/skillet_proportional_separate_fixed/v1` |
| `distractor:book_small` | `assets/models/objects/book/variants/polyhaven_cover_15/v2` |
| `distractor:book_blue` | `assets/models/objects/book/variants/polyhaven_cover_24/v2` |
| `distractor:book_red` | `assets/models/objects/book/variants/polyhaven_cover_37/v2` |
| `distractor:gelatin` | `assets/models/objects/food_box/variants/gelatin/v1` |
| `distractor:pudding` | `assets/models/objects/food_box/variants/pudding/v1` |
| `distractor:tomato_soup` | `assets/models/objects/food_can/variants/tomato_soup/v2` |
| `distractor:tuna` | `assets/models/objects/food_can/variants/tuna_fish/v1` |
| `pancake` | `assets/models/objects/steak/variants/regular_cut_thermal/v5` |
| `spatula` | `assets/models/tools/spatula/variants/slotted_steel_red/v5` |

## 功能标注与来源

支架parameters.yaml的metadata.utensil_seating保存局部落座姿态；锅铲metadata.pickup_calibration保存原生柄抓取标定。采样后按实际物体位姿组合目标，模型哈希仅用于核对标注匹配，文件名不使用哈希。

包内SOURCE.json（或designs/SOURCE.json）保留原模型、作者、许可及生成记录。派生包的几何许可不能替代嵌套来源记录中的贴图许可；使用及再分发应一并保留实际来源链。生成服务的工具许可也不能直接当作输出模型许可。

已淘汰锅铲成品从当前变体库移除。其来源与许可文本仍保留在tools/spatula/designs/archive；原始几何可从原工作树及已有外部归档追溯。当前任务、浏览索引与配方只登记红柄开槽铲v5。

## 牛排任务：目标附近的随机干扰物

来源记录中只调整 PANCAKE-FLIP-01 的 random 干扰物布局。保留 12 款现有资产，每回合不重复抽取 4–6 件；clean 配置不增加干扰物。

## 新的摆放规则

- 4 件时至少 2 件靠近操作物体；5–6 件时至少 3 件靠近。分别覆盖锅、装盘用盘子，第三件覆盖铲架。近邻按完整外轮廓之间 2–16 厘米计算，不以根节点中心距离代替。
- 其余物体在可用桌面内随机，不强制排到边缘。数量、款式、朝向和位置来自独立随机流；几何布局重试不重新抽取款式、不改变任务布局。
- 完整物体离桌边至少 8 厘米，干扰物相互至少 3 厘米，目标物体外轮廓初始净空至少 2 厘米。
- 用目标模型的实际凸轮廓替代原来过大的对称矩形；用分高度的手掌、手指和持铲经过区替代整条平面矩形通道。低物体只有低于对应经过区时才能放在其下方。操作区仍额外留 1 厘米布置间隙。
- 手部经过区由原成功回合及已发现的低位装盘碰撞位置量取，随相应实体平移。它是放置采样的保守保护，不能代替完整机器人验证，也不代表所有新资产或所有布局均已验证。

## 代码及数据

`rbench/task/tasks/pancake_flip.py` 复用现有 expand_entity 加载器；`task.yaml` 的 `variants.random` 指定候选池、近邻距离及`distractors.clearance`中的25个分高度操作区和量取来源；目标模型轮廓和USD校验值保存在各资产metadata.json的geometry.clutter_outline中；文件不以哈希或 seed 命名。哈希仅用于检查量取轮廓对应的模型内容。模型未知时明确报错，不能套用不匹配的轮廓。

轮廓的 32 边支撑多边形包在真实凸轮廓外侧，避免缩小模型禁放范围。这里只改变干扰物初始摆放策略，不修改模型碰撞、规划碰撞容差、抓取许可、熟化和接触判分。

## 配置入口与最小运行

配置：`rbench/task/config/PANCAKE-FLIP-01/task.yaml`；实现：`rbench.task.tasks.pancake_flip:PancakeFlipTask`。当前编号来自 `rbench/task/catalogue.json`，跨版本引用使用稳定ID。

```bash
python -m rbench run --task PANCAKE-FLIP-01 --seed 0 --check-config
python -m rbench run --task PANCAKE-FLIP-01 --seed 0 --mode offline --expert --output outputs/pancake-flip-01-seed0
```

第一条仅配置检查，不启动Isaac；第二条需要[运行环境和资产](../quickstart.md)，本次文档迁移未执行。需要录像时按[相机与录制](../configuration/capture.md)启用，独立cuRobo环境使用 `--planner-python`。

本任务支持的命名变体：`random`。用 `--variant <名称>` 选择，省略时使用默认层；`inherit: false` 的历史/诊断变体自包含，不能视为默认任务已验收。默认布局本身也可能随机，seed复现须固定代码、资产和候选顺序，见[随机化规则](../configuration/task.md)。

## 视频／示例

当前基线匹配的视频待补。下方历史运行标识用于查找原证据包，不提供未经确认的播放链接；静态截图和重渲染不等于新增原生成功。

## 验证情况与已知限制

```{warning}
以下历史记录对应源码基线 `00161697d`；当前v19迁移的范围见上文。本次迁移只做软件检查，未运行Isaac/GPU。以下成功、失败与局部诊断均属于各自冻结版本；未注明覆盖的种子、变体、视觉策略和人工验收保持未验证。离线专家规划等待暂停仿真，不代表实时策略成绩。
```

### 验证状态

最近正式入口的原生录像来自整合前的冻结工作树：clean seed10成功；random seed1、4成功，seed2在转运时未能稳定，三回合为2/3。seed1覆盖松手后完整撤离；seed4在撤离过程中触发成功，未覆盖撤离结束。random seed10曾在撤离时碰到工具并脱架，记录继续保留。不能把这些少量样本写成所有布局稳定通过。

历史牛排集成分支以当时的feat/Isaac为基准整合，保留上游渲染、速度缩放和规划改动。软件与静态检查见交付状态（见本页）；该次未在整合后的提交上重跑原生完整回合。历史工作树、配置、原始视频、失败记录保留在外部归档，不作为运行资产提交。

### 成品与制作历史

该次收拢沿用上表5个成品包，不重新生成USD、贴图、碰撞或物理配方。
任务通过原有parameters.yaml选择固定版本；运行时继续执行相同的随机摆放和熟化显色。
各包metadata.json的geometry.clutter_outline保存自身轮廓和USD校验值，缺失或过期标注仍拒绝采样。

当前任务不维护牛排专用制作命令。制作代码、原始输入和整理前快照可从历史提交
2f26217dbd2abb1d187beef63492b01ad83dbc8c、8e1070c8beecd26bda90e20b8e96be120788ce9c
及原有外部steak-tooling-consolidation-20261029归档恢复。历史SOURCE.json中的脚本路径保留原文，
不改写来源链或将新流程冒充原作者制作流程。

15.5厘米支架保留现用成品及原始h155-clean输入。从生成种子到最终成品的完整重建尚未验证；
固定成品交付不宣称具备已验证的一键重建能力。已有通用asset_bulk工具继续用于依赖整理。

### 验证边界

布局测试覆盖边距、近邻数量、轮廓距离、重放、目标随动、clean随机流独立及高度相关净空。已有三组5秒CPU PhysX静置场景，seed1/7/19共15件，覆盖全部12款。完整机器人结果见交付状态（见本页），静置通过不等于所有机器人路线通过。

### 运行与验证记录的适用范围

运行方法沿用[clean/random指南](../configuration/task.md)。原生完整回合来自整合前的冻结工作树RBench-steak-code-asset-cleanup-20261029，底层提交05bb332cd037742c5aef6df5fdd26e5166f6f8d2及其已记录改动。

| 模式与seed | 原生结果 | 实际覆盖范围 |
|---|---|---|
| clean 10 | 成功，60.396s | 成功发生在撤离过程中，未覆盖撤离结束 |
| random 1 | 成功，61.280s | 完整撤离完成；短暂撤离接触没有造成脱架 |
| random 2 | 未通过，54.368s | 转运move_object未能稳定，未到归位阶段 |
| random 4 | 成功，61.216s | 成功发生在撤离过程中，未覆盖撤离结束 |
| random 10 | 未通过 | 专家执行完后工具脱架，主动结束诊断，未冒充原生终态 |

最近random三回合为2/3，仅表示这三次实际结果，不是可靠性承诺，也不与历史十seed的3/10合并。撤离碰撞和转运稳定性仍是已知问题。

该次发布基准为feat/Isaac的696079b2acb9fbad7c2559d1fb1c95239e6e7fb6。合并保留上游UV/发光材质、运动速度缩放和规划设备设置，并补充顶点颜色跨渲染进程传输检查。此次整合只做加载、软件与USD静态检查，未重新执行该整合版本的原生完整回合；不得据旧视频宣布整合后物理回归通过。

历史牛排集成分支仅调整PANCAKE-FLIP-01及其必要共享接口；其他任务配置和头盔修改未迁入。逐文件清单、检查输出、实际提交与PR链接记录在外部TiPlus7100交付报告。

### 旧煎饼资产的接触标定与验证记录的适用范围

以下来自2026-10-20–21的 `refinement40`、`pancake-repair81/native133`、`pancake-layout139`、`pancake-upright152` 冻结记录。旧 task 77 是本任务的历史编号；当前使用单面牛排和 `raised_open_cradle`。旧煎饼、双面热响应、直立架和工具池不是当前默认，不恢复为启动变体。

- 红柄漏铲 `slotted_steel_red` 的抓取接触位于钢框 `part2_15/16`，夹持区与铲面分别设置物理材质和有限扭转接触斑。系数是仿真假设，未做硬件标定。`grasp_local_offset_m` 为模型局部参考，技能 `grasp_clearance_m` 增加世界Z偏移，目标是两指中点。
- `solid_metal` 和 `wooden_wide` 未通过完整任务，不进入已验收随机池。历史实心金属夹持面约0.32 mm碰撞内缩；空载漂移降低不代表带载插入通过。默认工具仍有带载滑移和第二次插入失败。
- 银色/黄色炉面的XY分别按约1.135/1.326适配175.5 mm工作面；渲染、碰撞、标注须同变换。旧煎饼两面接触直径80 mm，独立温度/烹饪剂量驱动可视颜色，属于集中参数显示而非热传导场。它们的双面成功条件不能套到当前单面牛排。
- 旧工具直立架 `upright_open_cradle/v1` 来自EmbodiedGen/TRELLIS，源网格/生成版本位于其 `designs/upright_open_cradle`；347个凸组件、90°架偏航、约65°工具倾角。底托 `support_height_m ≈ 0.01544` m；上托rest/contact偏移0.8/1.2 mm、底托2/3 mm，工具实例128位置迭代。修改架体后须重测，不能沿用当前抬高托架参数。
- 固定承托物须在命名接触过滤路径有实际kinematic RigidBodyAPI根。只有静态碰撞或设置 `contact_target` 不会自动产生该刚体；可能出现物理承托但命名支撑力为零。旧8秒空载探针末2秒为1.114–1.117 N、支撑识别100%，仅验证该资产声明。
- 旧放回动作为先对齐架上方再竖直下降，斜下可能卡托盘边。旧卸料在竖直支撑力超过食物重量一半时停止下降，再水平撤铲；阶段支撑不替代最终释放、分离与稳定检查。
- 旧低位进入容差3 mm匹配运动命令deadband；1 mm曾在1.1 mm残差处停滞。旧精细插入姿态容差0.01 rad、抬升0.025 rad/6 mm，普通运动0.09 rad；全局轨迹时间倍率为1。
- 旧采样范围：炉X 0.05–0.20/Y -0.10–0.05 m，工具X -0.10–0.05/Y -0.38–-0.25 m，盘X -0.10–0.06/Y 0.25–0.40 m；条件采样保持工作组间至少0.03 m。1000布局检查只覆盖网格/桌面/视野/间隙，不等于机器人完整接触验收；旧独立随机流描述已由[现行配置规则](../configuration/task.md)替代。

`refinement40`：seed0成功85.486 s，seed1在87.576 s第二次拾取支撑等待失败。后续 `native133`：seed0成功96.422 s，seed1在147.710 s第二次插入失败。两组分别属于冻结版本，不能合并成功率或宣称当前基线通过。其他四种铲/炉候选仍未完成成功回合。原视频和报告保存在仓库外 `C:/Users/Public/RBenchAssetRefresh/2026-10-20/opensource77-79/` 对应输出中，尚未确认可发布链接。

## 子任务计分

回合成功直接结算 100 分。其余有效回合按已完成动作和当前仍满足的状态计分，运行时与回合 JSON 均报告整数总分及分项。 确认夹爪直接夹住牛排时，保留上一合法物理步的分项并锁定失败，随后松手也不能恢复。

| 子任务 | 分值 | 判定 |
|---|---:|---|
| 单面熟度 | 25 | 合法操作过食材，计分侧熟度在 0.55 至 1.25 范围内，含端点。 |
| 用锅铲实际铲起 | 25 | 锅铲实际铲起。两指对牛排的实测接触力同时超过 0.1 N 时立即判负，保留上一合法步得分。 |
| 装盘并释放 | 25 | 牛排投影面积超过一半落在盘内，盘面承托，离铲、松手、稳定且未触桌。 |
| 归还使用过的锅铲 | 15 | 铲起后归还锅铲。铲架承担超过一半铲重，已松手，线速度和角速度均达标。 |
| 整项成功 | 10 | 合法熟度、装盘和归铲共同保持 0.60 秒。 |
