> [文档首页](../README.md) · [仿真任务](README.md) · [在线网页版 ↗](https://ruabench.github.io/docs/zh/embodiments.html) · [English](../../en/simulation/embodiments.md)

# 本体与任务划分

RUABench 覆盖四种机器人本体。跨本体任务在不同机器人上采用相同的动态设定，专属任务则考察双臂协作与多指灵巧操作。

<a id="platforms"></a>
## 平台

单臂 FR3 搭配 Sharpa Wave W01 灵巧手的训练数据由 VR 遥操作采集，再用 MimicGen 扩增。其余训练轨迹均由程序化专家生成，覆盖单臂 Panda 和双臂 ARX5 两种夹爪平台，运动规划使用 cuRobo。

| 本体 | 图标 | 训练轨迹数 |
| :--- | :---: | ---: |
| 单臂 Franka Panda + 平行夹爪 | `1G` | 3,840 |
| 单臂 FR3 + Sharpa Wave W01 灵巧手 | `1D` | 864 |
| 双臂 ARX5 + 平行夹爪 | `2G` | 1,560 |
| 双臂 ARX5 + Sharpa Wave W01 灵巧手 | `2D` | 0 |

<a id="task-splits"></a>
## 任务划分

| 任务类型 | 图标 | 评测目的 |
| :--- | :---: | :--- |
| 原子任务 | `原子任务` | 在有时间约束的独立任务中评测基本操作技能。 |
| 组合任务 | `组合任务` | 检验机器人能否将已学技能组合成未见过的任务序列，阶段之间不重置物理状态或仿真时间。 |
| 跨本体任务 | `跨本体任务` | 在相同动态条件下，用其他本体重复单臂夹爪任务，比较本体差异对表现的影响。 |
| 专属任务 | `专属任务` | 评测必须依靠双臂协作或多指控制才能完成的操作。 |

<a id="compositional-workflows"></a>
### 组合任务构成

| 任务 | 组成 |
| :--- | :--- |
| [随机订单装箱与移动载盘出货](tasks/target-selection.md#pack-order) | [订单变更装载](tasks/target-selection.md#reload-order) + [合上纸箱并装上移动载盘](tasks/long-horizon-planning.md#pack-and-ship-carton) |
| [抽屉找件与托盘发货](tasks/target-selection.md#dispatch-parcels) | 抽屉找件 + 托盘发货 |
| [按序悬挂两只马克杯](tasks/precise-execution.md#rack-two-mugs) | 杯子救援 + [移动挂钩挂杯](tasks/motion-prediction.md#hang-mug) |
| [餐具分类套叠与移动托盘交付](tasks/precise-execution.md#nest-bowl-sets) | [收集并叠放三只碗](tasks/precise-execution.md#stack-bowls) + 颜色匹配托盘 |
| [揭杯找球并反弹入篮](tasks/motion-prediction.md#bank-hidden-ball) | [转盘揭杯找球](tasks/target-selection.md#find-ball) + [摆放反弹板使小球入篮](tasks/motion-prediction.md#bank-ball) |
| [同一铁丝除锈、加热与富氧燃烧](tasks/long-horizon-planning.md#process-iron-wire) | [酸洗除锈与及时取出](tasks/reactive-control.md#derust-plate) + [氧气中的铁丝燃烧](tasks/long-horizon-planning.md#burn-iron) |
| [撑箱备料与移动盒匹配收纳](tasks/long-horizon-planning.md#prop-and-sort-tools) | [取出扳手并放到指定位置](tasks/precise-execution.md#fetch-wrench) + [工具归位与入槽](tasks/precise-execution.md#slot-tools) |
| [冷柜备料与牛排装盘](tasks/long-horizon-planning.md#fetch-and-serve-steak) | [取出冷藏饮料](tasks/reactive-control.md#fetch-iced-drink) + [煎牛排](tasks/reactive-control.md#sear-steak) |
| [清理轨道并装箱回收](tasks/long-horizon-planning.md#clear-and-pack-obstacles) | [清理环轨并让机车完成一圈](tasks/motion-prediction.md#clear-track) + [合上纸箱并装上移动载盘](tasks/long-horizon-planning.md#pack-and-ship-carton) |
| [分液收集后滴定质检](tasks/long-horizon-planning.md#separate-and-assay-sample) | [混合、分层并提前关阀收集](tasks/reactive-control.md#separate-layers) + [分次滴加，等待混匀后停滴](tasks/reactive-control.md#titrate-solution) |

<a id="skills"></a>
## 操作技能

RUABench 共涵盖 **36 项操作技能**，按适用本体分类如下：

![36 项操作技能，按单臂夹爪、双臂夹爪和灵巧手分组](../../readme_assets/skills_fig4-dark.png)

---

← 上一篇：[任务 ID 与名称对照](task-id-map.md) &nbsp;|&nbsp; 下一篇：[域随机化](domain-randomization.md) →
