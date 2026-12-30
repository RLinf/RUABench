> [文档首页](../../README.md) · [仿真任务](../README.md) · [在线网页版 ↗](https://ruabench.github.io/docs/zh/simulation.html#lh) · [English](../../../en/simulation/tasks/long-horizon-planning.md)

# 长程规划任务（8 项）

本页汇总全部 **8** 项「长程规划」任务的完整离线说明（任务指令、场景描述、0–100 分段里程碑评分细则及三档在线墙钟预算）。

| 编号 | Task ID | 任务名称 | 本体 | 划分 |
| :---: | :--- | :--- | :---: | :--- |
| 20 | `pack_and_ship_carton_single` | [合上纸箱并装上移动载盘](#pack-and-ship-carton) | `1G` | 原子任务 |
| 31 | `burn_iron_single` | [氧气中的铁丝燃烧](#burn-iron) | `1G` | 原子任务 |
| 33 | `clear_and_pack_obstacles_single` | [清理轨道并装箱回收](#clear-and-pack-obstacles) | `1G` | 组合任务 |
| 37 | `separate_and_assay_sample_single` | [分液收集后滴定质检](#separate-and-assay-sample) | `1G` | 组合任务 |
| 38 | `process_iron_wire_single` | [同一铁丝除锈、加热与富氧燃烧](#process-iron-wire) | `1G` | 组合任务 |
| 41 | `fetch_and_serve_steak_single` | [冷柜备料与牛排装盘](#fetch-and-serve-steak) | `1G` | 组合任务 |
| 42 | `prop_and_sort_tools_single` | [撑箱备料与移动盒匹配收纳](#prop-and-sort-tools) | `1G` | 组合任务 |
| 46 | `light_lamp_and_recycle_match_dual` | [点燃酒精灯与回收火柴](#light-lamp-and-recycle-match) | `2G` | 专属任务 |

---

<a id="pack-and-ship-carton"></a>
<a id="pack_and_ship_carton_single"></a>
## 20. 合上纸箱并装上移动载盘 (`pack_and_ship_carton_single`)

- **本体**：`1G` · **划分**：`原子任务` · **在线详情与参考视频**：[pack-and-ship-carton.html ↗](https://ruabench.github.io/docs/zh/pack-and-ship-carton.html)
- **任务指令**：将四件物品全部装入纸箱并合上四个箱盖折页，随后将纸箱稳妥放到移动载盘上
- **任务描述**：场景中有四件指定货物、一只带四个折盖的敞口纸箱，以及在仓库传送带上缓慢移动的发运载盘。机器人需要将四件物品全部装入箱内、折合四片箱盖，并在载盘离开装运区前将封好的纸箱放到载盘上

| 分数 | 达成条件 |
| :---: | :--- |
| **0** | 尚未完成任何关键阶段目标 |
| **10** | 装入第一件货物并松手 |
| **20** | 装入第二件货物并松手 |
| **30** | 装入第三件货物并松手 |
| **40** | 装入第四件货物并松手 |
| **60** | 货物齐全，四片箱盖合拢 |
| **90** | 发货前把封好的箱子放上托盘 |
| **100** | 箱子稳定，货物无掉落 |

**在线墙钟预算**：**Online-Slow (0.125×)**: 2,400 秒 · **Online-Medium (0.25×)**: 1,200 秒 · **Online-Real-Time (1×)**: 300 秒

---

<a id="burn-iron"></a>
<a id="burn_iron_single"></a>
## 31. 氧气中的铁丝燃烧 (`burn_iron_single`)

- **本体**：`1G` · **划分**：`原子任务` · **在线详情与参考视频**：[burn-iron.html ↗](https://ruabench.github.io/docs/zh/burn-iron.html)
- **任务指令**：从抽屉中取出螺旋铁丝夹具，用酒精灯加热至红热后揭开集气瓶盖，并将铁丝伸入纯氧瓶内持续剧烈燃烧
- **任务描述**：场景中的实验室工作台上设有一只双层抽屉柜（内藏铁丝夹具）、酒精灯、石棉网支架以及带盖的 2.53 升集气瓶。机器人需要找出并加热铁丝至红热，在石棉网支架上置放夹具并单独揭盖，再迅速将红热铁丝伸入瓶内持续氧化燃烧

| 分数 | 达成条件 |
| :---: | :--- |
| **0** | 尚未完成任何关键阶段目标 |
| **15** | 拉开抽屉并抓住铁丝夹具 |
| **35** | 将铁丝伸入火焰加热 |
| **50** | 把夹具放稳在网上，禁止用铁丝撬盖 |
| **70** | 将热铁丝移离火焰并送入集气瓶 |
| **90** | 铁的转化率达标 |
| **100** | 按要求揭盖，持续燃烧且转化率达标 |

**在线墙钟预算**：**Online-Slow (0.125×)**: 2,400 秒 · **Online-Medium (0.25×)**: 1,200 秒 · **Online-Real-Time (1×)**: 300 秒

---

<a id="clear-and-pack-obstacles"></a>
<a id="clear_and_pack_obstacles_single"></a>
## 33. 清理轨道并装箱回收 (`clear_and_pack_obstacles_single`)

- **本体**：`1G` · **划分**：`组合任务` · **在线详情与参考视频**：[clear-and-pack-obstacles.html ↗](https://ruabench.github.io/docs/zh/clear-and-pack-obstacles.html)
- **组成**：[清理环轨并让机车完成一圈](motion-prediction.md#clear-track) + [合上纸箱并装上移动载盘](#pack-and-ship-carton)
- **任务指令**：将轨道上的高障碍物清理并装入纸箱、合上箱盖，在移动托盘越过出货线前将纸箱稳妥放上托盘并松手，同时让巡逻小火车独立完成一整圈无碰撞行驶
- **任务描述**：场景中有一条带有自主巡逻小火车及高低障碍物的环形轨道、一个敞口四折盖纸箱以及一条向出货线匀速行进的托盘传送带。机器人需要将轨道上的全部高障碍物清出并装入纸箱、折合箱盖并在越过出货线前稳妥放到移动托盘上，同时确保小火车安全跑完一整圈

| 分数 | 达成条件 |
| :---: | :--- |
| **0** | 尚未完成任何关键阶段目标 |
| **40** | 将高障碍物收进纸箱 |
| **50** | 妥善保留低矮物品 |
| **70** | 让列车自主无碰撞跑完一圈 |
| **80** | 货物齐全并合上所有箱盖 |
| **90** | 发货前把封好的箱子放上托盘 |
| **100** | 列车无碰撞完成一圈，纸箱稳定发出 |

**在线墙钟预算**：**Online-Slow (0.125×)**: 2,400 秒 · **Online-Medium (0.25×)**: 1,200 秒 · **Online-Real-Time (1×)**: 300 秒

---

<a id="separate-and-assay-sample"></a>
<a id="separate_and_assay_sample_single"></a>
## 37. 分液收集后滴定质检 (`separate_and_assay_sample_single`)

- **本体**：`1G` · **划分**：`组合任务` · **在线详情与参考视频**：[separate-and-assay-sample.html ↗](https://ruabench.github.io/docs/zh/separate-and-assay-sample.html)
- **组成**：[混合、分层并提前关阀收集](reactive-control.md#separate-layers) + [分次滴加，等待混匀后停滴](reactive-control.md#titrate-solution)
- **任务指令**：将源烧杯中的双相待测液倒入分液漏斗并静待分层，只将下层水相接取到接收烧杯中并在上层有机相进入前关闭漏斗活塞；随后将同一只接收烧杯直立搬运至滴定管下方垫片上，边滴定边留出混匀停顿直到呈青色终点，最后保持双阀关闭且烧杯与阀门均完全松手
- **任务描述**：场景中放置着装有双相混合液的源烧杯、带阀门的分液漏斗与接收烧杯，以及滴定垫片上方的带阀滴定管。机器人需要将样液分液并仅收集下层水相，将同一只接收烧杯直立移至滴定管下滴定至青色终点，并在结束时保持双阀关闭与全器具松手

| 分数 | 达成条件 |
| :---: | :--- |
| **0** | 尚未完成任何关键阶段目标 |
| **15** | 将混合液倒入漏斗 |
| **40** | 回收足量水相并控制杂质 |
| **60** | 将同一烧杯放稳在滴嘴下并松手 |
| **90** | 将回收的样液滴定至终点 |
| **100** | 关紧两个阀门并撤手，样品质检达标 |

**在线墙钟预算**：**Online-Slow (0.125×)**: 2,400 秒 · **Online-Medium (0.25×)**: 1,200 秒 · **Online-Real-Time (1×)**: 300 秒

---

<a id="process-iron-wire"></a>
<a id="process_iron_wire_single"></a>
## 38. 同一铁丝除锈、加热与富氧燃烧 (`process_iron_wire_single`)

- **本体**：`1G` · **划分**：`组合任务` · **在线详情与参考视频**：[process-iron-wire.html ↗](https://ruabench.github.io/docs/zh/process-iron-wire.html)
- **组成**：[酸洗除锈与及时取出](reactive-control.md#derust-plate) + [氧气中的铁丝燃烧](#burn-iron)
- **任务指令**：从抽屉取出铁丝支架，在酸洗槽中除去表面铁锈并沥干，再放到酒精灯火焰中加热，最后放入打开的纯氧集气瓶中维持氧化反应
- **任务描述**：场景中放置着装有生锈铁丝支架的双层抽屉柜、酸洗槽、酒精灯和带盖纯氧集气瓶。机器人需要找出并取出铁丝支架，在酸洗槽内除锈并沥干酸膜后于火焰中预热，揭开氧瓶盖并将预热铁丝伸入瓶内维持充分燃烧

| 分数 | 达成条件 |
| :---: | :--- |
| **0** | 尚未完成任何关键阶段目标 |
| **10** | 从抽屉取出锈铁丝支架 |
| **35** | 给同一根铁丝除锈并保持完好 |
| **55** | 干燥后用火焰加热铁丝 |
| **65** | 揭开集气瓶盖 |
| **75** | 将热铁丝移离火焰并送入瓶内 |
| **90** | 在瓶内持续燃烧 |
| **100** | 同一根铁丝完成取样、除锈、预热和燃烧 |

**在线墙钟预算**：**Online-Slow (0.125×)**: 2,880 秒 · **Online-Medium (0.25×)**: 1,440 秒 · **Online-Real-Time (1×)**: 360 秒

---

<a id="fetch-and-serve-steak"></a>
<a id="fetch_and_serve_steak_single"></a>
## 41. 冷柜备料与牛排装盘 (`fetch_and_serve_steak_single`)

- **本体**：`1G` · **划分**：`组合任务` · **在线详情与参考视频**：[fetch-and-serve-steak.html ↗](https://ruabench.github.io/docs/zh/fetch-and-serve-steak.html)
- **组成**：[取出冷藏饮料](reactive-control.md#fetch-iced-drink) + [煎牛排](reactive-control.md#sear-steak)
- **任务指令**：取出冷柜中的备料托盘并及时关门维持余下食材低温，将牛排滑入预热平底锅单面煎制，再用锅铲把煎好的牛排铲至餐盘中装盘
- **任务描述**：场景中有一台玻璃门冷藏柜（柜内放有盛着牛排的备料托盘及其他三件冷链食材）、一只预热煎锅、一把锅铲和一只餐盘。机器人需要取出托盘并迅速关严柜门保温，随后把牛排滑入煎锅单面煎熟并用锅铲盛放至餐盘上

| 分数 | 达成条件 |
| :---: | :--- |
| **0** | 尚未完成任何关键阶段目标 |
| **15** | 打开冷柜并取出牛排托盘 |
| **25** | 关好柜门，留存食品保持低温 |
| **45** | 倾斜托盘让牛排滑入锅中，不直接触碰 |
| **65** | 单面煎至目标熟度 |
| **90** | 用锅铲装盘并撤手 |
| **100** | 牛排稳放盘内，柜门关闭且温控达标 |

**在线墙钟预算**：**Online-Slow (0.125×)**: 960 秒 · **Online-Medium (0.25×)**: 480 秒 · **Online-Real-Time (1×)**: 120 秒

---

<a id="prop-and-sort-tools"></a>
<a id="prop_and_sort_tools_single"></a>
## 42. 撑箱备料与移动盒匹配收纳 (`prop_and_sort_tools_single`)

- **本体**：`1G` · **划分**：`组合任务` · **在线详情与参考视频**：[prop-and-sort-tools.html ↗](https://ruabench.github.io/docs/zh/prop-and-sort-tools.html)
- **组成**：[取出扳手并放到指定位置](precise-execution.md#fetch-wrench) + [工具归位与入槽](precise-execution.md#slot-tools)
- **任务指令**：打开工具箱并挑选合适长杆支撑箱盖，将箱内障碍物移开至桌面，按序揭开传送带载箱检查槽位，并将匹配的零件分别嵌入三个对应凹槽或长度槽道中
- **任务描述**：场景中有一只带自闭箱盖的工具箱（内含两件 L 形块、一根长条块及香蕉障碍物）、若干桌面撑杆与候选直杆，以及传送带上五只加盖移动载箱（其中两只为实心空箱、三只带槽）。机器人需要撑住箱盖、清出障碍、按序揭盖检查并将匹配的零件与等长直杆嵌入对应槽位

| 分数 | 达成条件 |
| :---: | :--- |
| **0** | 尚未完成任何关键阶段目标 |
| **10** | 打开工具箱 |
| **20** | 用长撑杆支住箱盖 |
| **30** | 取出香蕉并放稳在桌面 |
| **50** | 不等臂 L 形件入槽 |
| **70** | 等臂 L 形件入槽 |
| **90** | 选对直杆并放入匹配槽道 |
| **100** | 三件零件同时稳固入槽，箱盖仍有支撑 |

**在线墙钟预算**：**Online-Slow (0.125×)**: 4,800 秒 · **Online-Medium (0.25×)**: 2,400 秒 · **Online-Real-Time (1×)**: 600 秒

---

<a id="light-lamp-and-recycle-match"></a>
<a id="light_lamp_and_recycle_match_dual"></a>
## 46. 点燃酒精灯与回收火柴 (`light_lamp_and_recycle_match_dual`)

- **本体**：`2G` · **划分**：`专属任务` · **在线详情与参考视频**：[light-lamp-and-recycle-match.html ↗](https://ruabench.github.io/docs/zh/light-lamp-and-recycle-match.html)
- **任务指令**：拉开抽屉取出火柴和火柴盒，划燃火柴并点燃酒精灯，接着将残余火柴丢入废料杯、把火柴盒放回抽屉并关好抽屉
- **任务描述**：场景中有一盏未点燃的酒精灯、一只废料回收杯以及一只内部装有火柴和火柴盒的闭合抽屉，周围伴有实验室杂物。机器人需要拉开抽屉取出火柴与火柴盒，擦燃火柴去点燃酒精灯，随后将残柴丢入回收杯、放回火柴盒并推紧抽屉，全程避免机械臂触碰火焰

| 分数 | 达成条件 |
| :---: | :--- |
| **0** | 尚未完成任何关键阶段目标 |
| **10** | 拉开底层抽屉 |
| **15** | 取出火柴 |
| **20** | 取出火柴盒 |
| **40** | 在摩擦面划燃火柴 |
| **65** | 火柴熄灭前点燃灯芯 |
| **80** | 将残柴放稳在回收处 |
| **85** | 火柴盒放回抽屉 |
| **90** | 归还火柴盒后关好抽屉 |
| **100** | 灯已点燃，残柴已回收，盒子归位且抽屉关闭 |

**在线墙钟预算**：**Online-Slow (0.125×)**: 1,920 秒 · **Online-Medium (0.25×)**: 960 秒 · **Online-Real-Time (1×)**: 240 秒

---

← 上一篇：[反应控制](reactive-control.md) &nbsp;|&nbsp; 下一篇：[常见问题](../../troubleshooting/README.md) →
