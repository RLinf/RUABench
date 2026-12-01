# 现行任务

语言指令与给 Agent 的任务描述见[语言指令清单](../task-language.md)，按 `task-id-mapping.md` 中的当前任务编号与稳定 Task ID 对照。

当前 `rbench/task/catalogue.json` 注册 **44 个任务**：
**32 个基础任务 + 12 个组合任务**。基础任务按当前顺序重新编号为 `01`–`32`；组合任务使用编号 `36`–`48`（`42` 暂未分配）。
数字别名（如 `01`、`task 01`）和稳定任务 ID（如 `C-TR-01`）均可用于运行。
基础任务的新数字别名替代旧编号映射，历史录像仍保留录制时编号；自动化脚本和跨版本引用建议使用稳定任务 ID。

本目录已按 `Rondo-final.md` 的保留范围整理：移除评审表划掉的 `R-CSTR-01`、
`R-BATCH-01`，以及没有独立列出的 `L-INCUBATE-01`。表内 11 个组合，加上订单修改、装箱出货（`C-ORDER-CARTON-LAPTOP`）和冷柜取牛排、单面煎制、装盘（`C-STEAK-SERVICE`），共 13 个组合。
移除独立任务不删除其他任务仍需复用的共享资产或过程模型。

W-U01、WORD-ASSEMBLY-01、BASKET-RECOVER-01等注册名称与实际默认行为存在差异，下表按当前配置和实现写目标，名称差异在各页说明。注册不代表通过验收，视频按任务逐页补充。

| 当前编号 | 稳定ID | 当前目标 |
| --- | --- | --- |
| 01 | [C-TR-01](C-TR-01.md) | 传送带包裹入篮 |
| 02 | [C-TR-02](C-TR-02.md) | 传送带分类分拣 |
| 03 | [W-U15](W-U15.md) | 组成最大三位数 |
| 04 | [W-U17](W-U17.md) | 杆长与槽道匹配 |
| 05 | [W-U12](W-U12.md) | 未知按钮映射探查与分流 |
| 06 | [F-DEV-01](F-DEV-01.md) | 持续接液与整杯交付 |
| 07 | [D-LEAK-02](D-LEAK-02.md) | 救两纸包到各自垫上并关闭长柄水龙头 |
| 08 | [L-DISTILL-01](L-DISTILL-01.md) | 蒸馏馏分收集与接收杯切换 |
| 09 | [W-U01](W-U01.md) | 移动碗取下、接触切开香蕉、刀归架、两半回碗后返带 |
| 10 | [W-U02](W-U02.md) | 多碗收集与嵌套 |
| 11 | [W-U03](W-U03.md) | 工具归位与入槽 |
| 12 | [W-U07](W-U07.md) | 移动挂钩挂杯 |
| 13 | [W-U08](W-U08.md) | 移动卡片压印 |
| 14 | [W-U14](W-U14.md) | 订单变更装载 |
| 15 | [L-TITRATE-01](L-TITRATE-01.md) | 分次滴加，等待混匀后停滴 |
| 16 | [L-EXTRACT-01](L-EXTRACT-01.md) | 混合、分层并提前关阀收集 |
| 17 | [BOOK-EXTRACT-01](BOOK-EXTRACT-01.md) | 取出黄色书并平放桌面 |
| 18 | [BASKET-RECOVER-01](BASKET-RECOVER-01.md) | 五颗发射球至少回收三颗，并使回收篮稳定 |
| 19 | [COLD-RETRIEVE-01](COLD-RETRIEVE-01.md) | 取出瓶装饮料并关闭小冰箱 |
| 20 | [CARTON-SHIP-01](CARTON-SHIP-01.md) | 四件物品装箱、合盖并交付移动载盘 |
| 21 | [LID-PROP-01](LID-PROP-01.md) | 取出扳手并放到指定位置 |
| 22 | [WORD-ASSEMBLY-01](WORD-ASSEMBLY-01.md) | 从带上取字母并拼出 RONDO |
| 23 | [WIND-SHIELD-01](WIND-SHIELD-01.md) | 放稳挡风板保护两颗小球 |
| 24 | [BALL-REFLECT-01](BALL-REFLECT-01.md) | 摆放反弹板使小球入篮 |
| 25 | [TRACK-CLEAR-01](TRACK-CLEAR-01.md) | 清理环轨并让机车完成一圈 |
| 26 | [CUP-SEARCH-01](CUP-SEARCH-01.md) | 旋转转盘揭杯找球送入碗 |
| 27 | [PANCAKE-FLIP-01](PANCAKE-FLIP-01.md) | 单面煎牛排、装盘并归还锅铲 |
| 28 | [R-FOAM-01](R-FOAM-01.md) | 培养过程消泡剂按需滴加 |
| 29 | [R-PICKLE-01](R-PICKLE-01.md) | 酸洗除锈与及时取出 |
| 30 | [R-ELECTRORECOVERY-01](R-ELECTRORECOVERY-01.md) | 选择性电解回收铜 |
| 31 | [R-IRON-OXYGEN-01](R-IRON-OXYGEN-01.md) | 氧气中的铁丝燃烧 |
| 32 | [L-CARBONATE-01](L-CARBONATE-01.md) | 石灰水碳酸化终点控制 |
| 36 | [TRACK-PACK-01](TRACK-PACK-01.md) | 清理轨道并装箱回收 |
| 37 | [CUP-BOUNCE-01](CUP-BOUNCE-01.md) | 揭杯找球并反弹入篮 |
| 38 | [CONVEYOR-DISTILL-01](CONVEYOR-DISTILL-01.md) | 取接收杯并完成蒸馏 |
| 39 | [CONVEYOR-OXYGEN-01](CONVEYOR-OXYGEN-01.md) | 取酒精灯并完成铁丝燃烧 |
| 40 | [C-ORDER-CARTON-LAPTOP](C-ORDER-CARTON-LAPTOP.md) | 随机订单装箱与移动载盘出货 |
| 41 | [C-BOWL-SETS](C-BOWL-SETS.md) | 餐具分类套叠与移动托盘交付 |
| 43 | [C-EXTRACT-TITRATE](C-EXTRACT-TITRATE.md) | 分液收集后滴定质检 |
| 44 | [C-PICKLE-IRON-OXYGEN](C-PICKLE-IRON-OXYGEN.md) | 同一铁丝除锈、加热与富氧燃烧 |
| 45 | [DRAWER-DISPATCH-01](DRAWER-DISPATCH-01.md) | 抽屉找件与托盘发货 |
| 46 | [W-CUP-RESCUE-01](W-CUP-RESCUE-01.md) | 两杯避水与固定挂架收纳 |
| 47 | [L-COLD-CRYSTALLIZE-01](L-COLD-CRYSTALLIZE-01.md) | 硫酸铜热浓缩与冷藏结晶 |
| 48 | [C-STEAK-SERVICE](C-STEAK-SERVICE.md) | 冷柜取牛排、单面煎制和装盘 |

```{toctree}
:maxdepth: 1
:hidden:

C-TR-01
C-TR-02
W-U15
W-U17
W-U12
F-DEV-01
D-LEAK-02
L-DISTILL-01
W-U01
W-U02
W-U03
W-U07
W-U08
W-U14
L-TITRATE-01
L-EXTRACT-01
BOOK-EXTRACT-01
BASKET-RECOVER-01
COLD-RETRIEVE-01
CARTON-SHIP-01
LID-PROP-01
WORD-ASSEMBLY-01
WIND-SHIELD-01
BALL-REFLECT-01
TRACK-CLEAR-01
CUP-SEARCH-01
PANCAKE-FLIP-01
R-FOAM-01
R-PICKLE-01
R-ELECTRORECOVERY-01
R-IRON-OXYGEN-01
L-CARBONATE-01
TRACK-PACK-01
CUP-BOUNCE-01
CONVEYOR-DISTILL-01
CONVEYOR-OXYGEN-01
C-ORDER-CARTON-LAPTOP
C-BOWL-SETS
C-EXTRACT-TITRATE
C-PICKLE-IRON-OXYGEN
DRAWER-DISPATCH-01
W-CUP-RESCUE-01
L-COLD-CRYSTALLIZE-01
C-STEAK-SERVICE
compositions
task1-review
```

## 六任务干扰物与资产集成（2026-10-29）

本批按英文任务 ID 集成三个工作树的已验收版本；当前任务编号以上表为准；历史实验记录沿用当时的编号。任务 YAML 选择资产、设置布局及实例覆盖，版本化资产包保留模型、材质、来源和功能标注。

| 任务 ID | 本批设置 |
| --- | --- |
| `BASKET-RECOVER-01` | 每回合1–2个初始静止干扰球、1–2件小物品；二维布局避开发球扇区，干扰球距桌边至少8厘米；干扰球不计回收数量。 |
| `COLD-RETRIEVE-01` | 柜外1瓶饮料、5–6件外围小物品和1件中央物品；按seed选择资产、姿态和位置，避开柜门；柜外瓶不能代替柜内目标，温度限制保留。 |
| `W-U07` | 5–8件桌面干扰物，包含两款无把柄杯；仅一个有把柄目标杯，候选姿态和二维混排按seed采样。 |
| `W-U12` | 两个有效按钮从五种颜色选择不同款，按钮附近两侧采样5–8件干扰物；保留回合内固定的路线映射和30秒放球。 |
| `LID-PROP-01` | 支撑杆在可操作桌面内随机摆放，增加桌面干扰物，保留原有支撑和取物判定。 |
| `WIND-SHIELD-01` | 增加小挡板及风区之外的桌面干扰物；两球间距13–13.2厘米，小挡板不能同时保护两球；保留弧形、编织大挡板的对应版本。 |

集成源版本的相关软件检查为212项通过；在共同基线上，37个任务的138份默认／现有随机配置及seed 0、1场景与各自来源或未改基线一致。此记录的任务数描述该次源版本检查，不替代本页当前注册清单。三个原工作树和验收资料保留；本次集成未新增GPU回合，原生与人工验收范围仍按对应记录区分。

78个候选包中，77个包、486项声明资源通过独立导出和安装检查。`source_rack_carrier_u01_h02@4` 是既有例外：未登记且USD声明为0.01米/单位、Y向上，不符合统一打包规则；文件与原基线相同，未修改或计为打包通过。未穷举全部随机组合，也未以任务成功替代全部资产的人工碰撞叠加验收。

详见[冷柜](COLD-RETRIEVE-01.md)、[装配与挂杯](W-U07.md)和[按钮导流](W-U12.md)说明。模型、贴图和碰撞保持所选源版本；补全资产描述不引入新的操作能力或扩大验收结论。

## 技能组合任务

沿用当前任务与资产，组合任务使用编号36–47；具体规则与复用范围见[技能组合](compositions.md)。

|编号|任务代码|名称|
|---|---|---|
| 40 |[C-ORDER-CARTON-LAPTOP](C-ORDER-CARTON-LAPTOP.md)|随机订单装箱与移动载盘出货|
| 41 |[C-BOWL-SETS](C-BOWL-SETS.md)|餐具分类套叠与移动托盘交付|
| 43 |[C-EXTRACT-TITRATE](C-EXTRACT-TITRATE.md)|分液收集后滴定质检|
| 44 |[C-PICKLE-IRON-OXYGEN](C-PICKLE-IRON-OXYGEN.md)|同一铁丝除锈、加热与富氧燃烧|
