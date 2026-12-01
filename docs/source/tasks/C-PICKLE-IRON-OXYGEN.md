# C-PICKLE-IRON-OXYGEN：同一铁丝除锈、加热与富氧燃烧

配置标识：`C-PICKLE-IRON-OXYGEN`。

当前编号：**task 44**。

## 场景与任务目标

机器人取出同一带锈铁丝夹具，先在酸槽中除锈，随后直接加热，再将同一铁丝置于富氧环境使其持续燃烧。氧气瓶可以提前开盖，也可以利用支架暂放夹具后开盖；支架与盖垫是操作辅助。

当前默认 `preparation_requires_rinse=false`，是无清水冲洗的虚拟任务版本。酸蚀、残液、温度、剩余铁量和有限氧气库存跨阶段保留，不能在酸洗后生成新铁丝或补回已消耗物料。

## 测试集调优范围

| 要求 | 本任务实现 |
| --- | --- |
| 随机资产替换 | 五组核心器具各有两种已发布配方，按回合 seed 选择，共 32 种兼容组合。 |
| 随机增加干扰物 | 2–4 个实体实验器具，至少两类；数量、资产与已有配色均参与采样。 |
| 物体和干扰物位置随机初始化 | 五组核心器具及两个干扰物分区分别采样位置，检查足迹、边界、抽屉行程与操作间距。 |
| 描述与语言优化 | 10 条等价指令描述同一实验目标，使用器具功能区分目标与背景物，不依赖固定颜色和摆放坐标。 |
| 子任务与成功判定检查 | 未通过原生联合成功判定时，按已完成的六个物理里程碑累计得分；通过时总分直接为 100 分，允许子任务记录不完整。记录当前条件、完成历史及时间，最终成功继续检查同一线圈的准备质量、合格瓶内转化和连续反应。 |
| 专家可行性 | 旧版 seed 0–9 有 10 次原生成功记录。本轮最新运行器的 seed 0（上抽屉）及 seed 3（下抽屉）均成功并得 100 分；32 种资产组合仍需扩大专家覆盖。 |

资产替换使用库中已有模型，不包含新模型设计或资产美化。

## 核心器具随机替换

`asset_pool` 在正式配置解析时使用回合随机流选择完整配方，随后才采样器具布局。选择与候选池记录在 `resolved_config.json` 的 `task.asset_selection` 中；复现须固定代码、资产版本与 seed。

| 组 | 候选一 | 候选二 | 配套约束 |
| --- | --- | --- | --- |
| cabinet | 象牙色凸框抽屉 | 蓝色平板抽屉 | 上下抽屉成套替换，保留把手、载物平台与滑动行程。 |
| lamp | 象牙色酒精灯 | 蓝色酒精灯 | 火焰几何及加热模型一致。 |
| stand | 象牙色双滑橇脚支架 | 绿色交叉支撑四柱架 | 保留网面、陶瓷中心及 0.08 m 网面高度，使用各自底架碰撞结构。 |
| lid_pad | 象牙色方形盖垫 | 灰色圆盘盖垫 | 方形／圆形碰撞体均保留 0.012 m 支撑高度。 |
| oxygen | 象牙色氧气瓶及盖 | 蓝色氧气瓶及盖 | 瓶盖与瓶体成套替换，保留容积与入瓶判定几何。 |

所有候选均来自已发布的 Rondo 快照，使用对应配方的质量、惯性和碰撞参数；不以旧模型参数覆盖新模型。铁丝样本与酸槽固定，避免任意替换线圈几何或液体区域却继续沿用原化学模型。

## 过程与专家流程

参考专家找夹具、浸入并提起，确认除锈后离开酸槽，加热铁丝，使用网架暂放，开瓶，再入瓶完成反应。酸洗接触按实际线圈几何和液体区域采样；取出、加热或移动仍会推进过程。

专家把夹具放到支架或把盖子放到盖垫后，必须松手、离开机器人接触、获得向上支撑并保持低相对线速度。`stable_s: 0.3` 要求连续观测到相对位置变化不超过 2 mm、相对姿态变化不超过 0.03 rad；观测中断超过 0.1 秒或支撑失效会重新计时。该计时使用仿真时间，规划等待不增加稳定时间。

细杆在网格支架上的接触抖动可能产生瞬时角速度尖峰，因此判稳使用实际位姿变化窗口。该规则只服务参考专家的放置阶段，不把使用支架或盖垫写成任务成功的必要路线。

除锈资格必须在瓶外、火焰外且不在酸液中成立后才被记录。先让带锈铁丝燃烧、之后再除锈，不能追溯使前面的反应量有效。

## Seeded initialization and distractors

The cabinet and its loaded holder, acid bath, lamp, stand, and oxygen assembly
are sampled as five groups using the episode RNG. Heights and authored
orientations remain fixed; the holder can start in either drawer. Coordinates
below are absolute anchor ranges in metres.

| Group | Anchor | X range | Y range |
| --- | --- | --- | --- |
| Both drawers and holder | lower | -0.225 to -0.175 | -0.485 to -0.415 |
| Acid bath | acid_bath | 0.135 to 0.185 | -0.330 to -0.270 |
| Alcohol lamp | lamp | 0.175 to 0.225 | 0.025 to 0.075 |
| Support stand | stand | -0.015 to 0.015 | 0.280 to 0.320 |
| Oxygen jar, lid and lid pad | jar | -0.295 to -0.245 | 0.450 to 0.510 |

The shared tabletop sampler uses recipe envelopes, rejects overlapping groups
and table overflow, and reserves the cabinet's full 0.27 m opening travel.
The task additionally requires the acid-bath anchor to be at least 0.34 m to
the right of the cabinet anchor (`minimum_cabinet_acid_dx_m`). Up to 64 seeded
layout draws are allowed; an impossible constraint raises a configuration
error. This operating clearance addresses a reproducible seed-7 descent
failure: nonoverlapping assets still blocked the held-object hand pose beside
the open drawer. Full collision-scene replay rejected the original layout
and a 10 mm cabinet shift, but accepted 20 mm and 30 mm shifts with no
unpermitted penetration. All collision checks remain enabled in acceptance.
Clutter exclusions add a 0.035 m margin around the sampled apparatus. Each
scene contains two to four physical laboratory props from at least two
instrument families, confined to the two side regions outside the reserved
manipulation corridors. Exactly one prop occupies the preparation-side region;
at least one occupies the oxygen-side region. All props have dynamic bodies,
gravity, collision geometry, and measured robot/support contacts. Positions and selected props are recorded in the
sampled scene and reproduce with the same seed and inputs.

干扰物分区向默认主视角内部收拢，完整测量包络保留画面边缘间距，并避开底部两行字幕预留区；核心器具的布局范围与操作走廊不变。用户自行更改相机后需重新检查取景。

Shared table/wall/floor appearance remains disabled. Its optional sampler uses
an independent seeded stream, so enabling it later does not consume task RNG
draws or change physical initialization. The HDR remains fixed. No visual asset
or material redesign is included in this refinement.

All 13 expert `move_object` targets for acid exposure, heating and jar insertion
now follow the observed apparatus positions through `target_id` and offsets.
This change does not alter the process model or completion thresholds.
11 个过渡／入瓶移动使用实测夹具位姿完成条件与最多三次有界纠偏，每次等待 0.3 秒；原有酸槽过渡 5 mm、一般接近 8 mm、入瓶 3 mm 目标容差均保留。

酸洗浸入与火焰加热则各自合并成一个保持型过程步骤：

- 酸洗仅在线圈实际浸润比例至少 99%、旧锈比例不超过原有专家阈值 4%，且没有酸蚀断裂时结束，随后提起。避免已经实际浸润的线圈继续等待电机关节收敛而过度酸蚀。
- 加热仅在准备完成、离开酸液、实际处于火焰中且达到原有专家温度 1025 K 时结束。仅移动到参考坐标或达到高温但不在火焰中不能完成该专家阶段。
- 两个步骤均保留原规划目标与碰撞检查，达到目标后保持驱动位置等待过程条件；合并后的阶段超时分别为原移动与等待上限之和 155 s、180 s。最终任务的化学成功／失败规则和 360 s 回合预算未改变。

## 操作目标与背景物

Agent 沿用上游的任务描述和十条英文指令。实际操作从抽屉取出带线圈的夹具，在酸槽内除锈，取出后经酒精灯加热，再把同一线圈放入已开盖的氧气瓶并离开火焰，直到自持反应达标。氧气瓶可在加热前或加热后打开。单夹爪可用支架暂放夹具，取下的瓶盖可放在盖垫上。其他实验器具作为背景物。

## 成功与失败条件

| 条件 | 当前实现 |
| --- | --- |
| 除锈 | 旧锈剩余比例不超过 5%，并在有效位置建立准备完成记录。 |
| 有效反应量 | 准备完成后，至少 15% 的回合初始反应性金属铁在氧气瓶内氧化；默认初始库存为 1 g。 |
| 持续反应 | 同时满足准备质量、瓶内且离开火焰，连续自持反应至少 5 秒。 |
| 物体连续性 | 全程使用同一夹具和铁丝，酸蚀损失不从反应量分母中扣除。 |

酸蚀断裂、剩余金属与已合格反应量之和不足以达到目标、夹具掉落或到时未完成均会失败。火花表示当前燃烧，不能代替累计反应量。

## 子任务设计与检查

| 子任务／成功奖励 | 分值 | 基于实际状态的完成检查 |
| --- | --- | --- |
| `retrieve_holder`：取出铁丝夹具 | 10 | 记录来源抽屉的真实向上支撑及实测开屉可达历史后，夹具完整碰撞包络离开来源抽屉移动部件的局部包围盒，来源支撑法向力低于 0.05 N。仅打开抽屉、在抽屉内抓持或直接放到终点不能建立取出历史。 |
| `derust_coil`：酸洗除锈并提起离酸 | 25 | 已建立有效的准备完成记录：旧锈比例符合要求，并在瓶外、火焰外和酸液外完成确认。 |
| `heat_coil`：除锈后实际加热铁丝 | 20 | 准备完成后，线圈离开酸液并实际位于火焰中，模型累计火焰能量较准备完成时增加。准备前的热量不计入此里程碑；不额外强制温度或停留时长。 |
| `open_jar`：打开氧气瓶 | 10 | 瓶盖实际离座，允许在加热前完成。 |
| `insert_coil`：同一铁丝线圈完整入瓶 | 10 | 准备完成的同一线圈完整进入瓶内，远离火焰和酸液；仅夹具把手入瓶不算完成。 |
| `sustain_reaction`：完成持续富氧反应 | 15 | 达到最终化学成功条件，包括合格反应量与连续反应时间，而非仅观察到火花。 |
| 原生联合成功判定 | 名义 10；成功后总分直接为 100 | 原有 `evaluate()` 返回 `TaskStatus.SUCCESS`，即准备质量、合格瓶内转化率至少 15%、连续自持反应至少 5 秒等原生规则联合成立。即使部分子任务未记录完成，也直接获得满分。 |
| **满分** | **100** | 六个子任务名义共 90 分；原生成功时以满分覆盖累计总分。 |

`process.subtasks` 分别保存 `completed`、`condition_met`、首次 `completed_at_s`、已得 `score` 与该项 `max_score`。完成历史及分数保留，当前条件随状态改变；例如离开火焰后加热里程碑仍已完成。每项只计一次，不按更新频率累计分数，每个回合重置这些记录。

`TaskResult.score` 和 SDK 的 `info["score"]` 返回 0–100 整数。评分经 `check_subtasks → verify → calculate_score` 发布；每个物理步仅推进一次化学模型。指标保留原有 `subtask_{name}_score` 和 `metrics.score`，并输出统一的 `score_{name}`、`current_subtask_{name}`、`score_native` 与 `score_completion_adjustment`。原生成功总分为 100，缺失过程分由补足项明确记录，已完成标志保持实际记录。普通失败或专家中止保留已获得的过程分。

持续富氧反应里程碑沿用原生联合成功条件，正常更新中会与原生成功同时触发。无论前面记录了多少项，原生成功均直接得到 100 分。例如，累计只有取出与开盖的 20 分记录，但原生联合条件已经成立，总分仍为 100。各子任务的完成标记、小计和时间保持实际记录，不把缺失项自动标为完成；六项完成比例仍以六个物理里程碑计算。

取件先观测本回合指定源抽屉对原夹具的真实向上支撑，再观测夹具随抽屉进入柜前可达开口，最后确认整个夹具包络离开源抽屉且原抽屉不再承力。开口按当前配方的轴向、固定柜体前沿、物体姿态与抽屉实际开度计算。已经高悬在抽屉外后再开抽屉，不能补取件历史。缺少取件历史时不给取出分，也不能完成整项任务；其他已获得过程分保留。没有规定固定开度、双指抓取或开盖顺序。这些快照证据覆盖已观测的来源和取出事件，连续穿壁或瞬移还需更完整的轨迹审计。

任务成功仍要求同一线圈准备合格、合格瓶内转化率至少 15%、连续自持反应至少 5 秒，且未发生不可逆材料损失失败。恰好达到回合截止时刻的有效成功可结算，首次在截止后达标会失败。

## 观察信息与模型范围

任务记录旧锈剩余比例、酸蚀损失、合格瓶内转化率、连续反应时间、温度和氧气比例。结果指标还记录准备是否完成、线圈是否在瓶内或火焰中、酸液浸润比例，便于核对完成条件。内部专家状态保留放稳交接的仿真时间；公共策略观测由语言、图像与机器人反馈组成，深度图按配置启用。

1 g 有效金属库存映射到放大的显示几何，夹具质量固定，碰撞采用原保守几何。残液蒸发耗热，盐库存保留；无冲洗是任务简化，不表示加热能够去净酸盐。详见[组合任务说明](compositions.md)。

## 配置入口与最小运行

配置：`rbench/task/config/C-PICKLE-IRON-OXYGEN/task.yaml`；实现：`rbench.task.tasks.pickle_iron_oxygen:Task`（`rbench/task/tasks/pickle_iron_oxygen.py`）。当前默认没有命名变体；参数和资产选择以本任务配置为准。

```bash
python -m rbench run --task C-PICKLE-IRON-OXYGEN --seed 0 --check-config
python -m rbench run --task C-PICKLE-IRON-OXYGEN --seed 0 --mode offline --expert \
  --planner-python /path/to/curobo/bin/python --output outputs/c-pickle-iron-oxygen-seed0
```

第一条只核对配置与依赖，不启动仿真；缺少外置场景或资产时也会失败。第二条运行完整离线专家，需要已安装的 [Isaac 与规划环境](../installation.md)、[对应资产](../assets/storage.md)；双路图像与录像配置见[相机与录制](../configuration/capture.md)。offline 模式的规划等待暂停仿真，不代表实时推理性能。回合时限按解析后的运行配置执行，不能用外部筛查预算替换任务规则。

## 资产与复现

基础资产为 `EDuoLong/Rondo@d43960a776a48b266b98a3d58697270401374c98`。本版直接在原始快照上运行，不依赖前一版额外的动态烧杯包装文件。`task.yaml` 的 `distractors.pool` 内联候选池，从已发布资产中选取试剂瓶、两种样品瓶、称量舟与吸头盒，共五个来源模型、四类器具和 17 个独立 USD／配色候选；保留来源中测量的边界及物理属性，不改动其他任务的共享池。

外观材质随机化仍默认关闭。现有房间资产的贴图缺失和外部材质引用问题未在本次处理。


## 2026-11-24 复查记录

本轮同步运行器基线 509478390，参考 PR145 的测试集与资产记录方式、PR156 的来源历史和重置检查、PR157 的组合任务兼容边界，以及 PR160 的整数分项接口。随机资产池、干扰物池和布局范围与 47d6ab6b 相同。Agent 语言沿用上游版本。原版的 256 个布局检查、32 种组合覆盖和 seed 0–9 专家录像作为对应版本的证据保留。

本轮完整专家使用当前运行器及任务的取件/化学判定。seed 0 来自上抽屉，在 154.565 秒成功；seed 3 来自下抽屉，在 143.375 秒成功。两次均 valid=true、100 分，三项取件历史完整，合格转化率均超过 15%，连续合格反应分别约 9.965 和 9.500 秒。四段主视角/腕部录像共 11,928 帧，完整解码通过。原生回合录制后另补终止帧取出积分，专项 CPU 回归覆盖该边界。

当前代码的同会话 0 → 1 → 0 初始化检查通过，布局恢复、化学状态清空。每个种子执行 50 个保持动作、共 2 秒仿真；该项覆盖初始化和重置。两次 seed 0 初始画面的平均像素绝对差为 1.857/255。

本轮沿用已存在的 SDK 渲染缓存。全部 32 种组合的完整专家回合、冷缓存启动及视觉策略成功率仍待验证。逐回合状态、录像、源文件指纹及复查汇总存于 EVA12 的 outputs/task44-review-20261124，既有历史输出保留。

## 原生评分接口与测试

本任务使用 #144 的 `check_subtasks → verify → calculate_score` 调用链，参考 #161 区分当前条件与累计里程碑。`TaskResult.score` 为 0–100 整数，SDK 的 `info["score"]` 输出同一分数；成功的稀疏 reward 仍只发放一次。失败保留已得过程分，reset 清空本回合里程碑、原生成功奖励及取件历史。

`subtask_weights` 声明六个过程分项及 `native` 奖励。`subtask_<id>`、`score_<id>`、`current_subtask_<id>` 分别报告已完成、已得分和当前条件。分项总和加 `score_completion_adjustment` 等于总分，原生成功允许补足未记录的里程碑。既有 `process.subtasks` 与旧指标继续输出。

`scripts.reports.task_subtasks.assess` 支持本任务，直接读取原生结果，不重复运行成功判定或推进化学过程。CPU 接口回归命令如下。

```bash
python -m pytest -q tests/unit/test_pickle_iron_oxygen_score.py tests/unit/test_task_evaluation.py tests/unit/test_subtask_score.py
```

该组覆盖注册入口、运行中/失败/成功分项核算、重复读取、评分报告、SDK 导出、专家中止保分与真实任务 reset；物理来源、化学阈值及专家回合证据见同页其他检查记录。

本轮接口与相关回归共 90 项通过，其中新增接口用例 14 项、公共评分生命周期 21 项、原五任务报告回归 35 项、任务 44 专项 20 项。Ruff、格式检查、编译及差异空白检查通过。本轮未重新运行完整 GPU 专家回合，既有 seed 0、3 证据对应上文记录的版本。


## 干扰物候选池配置

本任务的候选资产、配色、实测边界、桌面碰撞体与放置间距集中声明于 `task.yaml` 的 `distractors.pool`，无需额外的任务私有池文件。池内资产路径相对于声明它的 `task.yaml` 解析。公共加载器同时支持外置池文件路径、内联映射及背景干扰物的混合池列表；外置池内的资产仍相对于各自池文件解析。
