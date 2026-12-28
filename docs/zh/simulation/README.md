> [文档首页](../README.md) · [在线网页版 ↗](https://ruabench.github.io/docs/zh/simulation.html) · [English](../../en/simulation/README.md)

# 仿真任务总览

RUABench 覆盖 **5 维操作能力**、**4 类机器人本体**下的全部 **73 项动态任务配置**。下方按能力分类索引全部离线任务说明；也可直接查看 [任务 ID 与名称对照](task-id-map.md)、[本体与任务划分](embodiments.md)、[域随机化](domain-randomization.md) 与 [并行环境](parallel-environments.md)。

<a id="task-catalog"></a>
## 任务目录

[目标选择（18）](#ts) · [精细执行（15）](#pe) · [运动预测（11）](#mp) · [反应控制（21）](#rc) · [长程规划（8）](#lh)

| 标识 | 机器人本体 | 配置数 |
| :---: | :--- | :---: |
| `1G` | 单臂夹爪（Franka Panda） | 42 |
| `1D` | 单臂灵巧手（FR3 + Sharpa） | 8 |
| `2G` | 双臂夹爪（双臂 ARX5） | 18 |
| `2D` | 双臂灵巧手（双臂 ARX5 + Sharpa） | 5 |

<a id="ts"></a>
### 目标选择（18 项任务）— [完整离线细则](tasks/target-selection.md)

| 编号 | Task ID | 任务名称 | 本体 | 划分 | 在线参考视频 |
| :---: | :--- | :--- | :---: | :--- | :---: |
| 01 | `C-TR-01` | [传送带包裹入篮](tasks/target-selection.md#pick-parcel) | `1G` | 原子任务 | [网页 ↗](https://ruabench.github.io/docs/zh/pick-parcel.html) |
| 02 | `C-TR-02` | [包裹分类分拣](tasks/target-selection.md#sort-parcels) | `1G` | 原子任务 | [网页 ↗](https://ruabench.github.io/docs/zh/sort-parcels.html) |
| 03 | `W-U15` | [组成最大三位数](tasks/target-selection.md#build-largest-number) | `1G` | 原子任务 | [网页 ↗](https://ruabench.github.io/docs/zh/build-largest-number.html) |
| 05 | `W-U12` | [未知按钮映射探查与分流](tasks/target-selection.md#probe-buttons) | `1G` | 原子任务 | [网页 ↗](https://ruabench.github.io/docs/zh/probe-buttons.html) |
| 14 | `W-U14` | [订单变更装载](tasks/target-selection.md#reload-order) | `1G` | 原子任务 | [网页 ↗](https://ruabench.github.io/docs/zh/reload-order.html) |
| 22 | `WORD-ASSEMBLY-01` | [拼写 RONDO](tasks/target-selection.md#spell-rondo) | `1G` | 原子任务 | [网页 ↗](https://ruabench.github.io/docs/zh/spell-rondo.html) |
| 26 | `CUP-SEARCH-01` | [转盘揭杯找球](tasks/target-selection.md#find-ball) | `1G` | 原子任务 | [网页 ↗](https://ruabench.github.io/docs/zh/find-ball.html) |
| 35 | `C-ORDER-CARTON-LAPTOP` | [随机订单装箱与移动载盘出货](tasks/target-selection.md#pack-order) | `1G` | 组合任务 | [网页 ↗](https://ruabench.github.io/docs/zh/pack-order.html) |
| 39 | `DRAWER-DISPATCH-01` | [抽屉找件与托盘发货](tasks/target-selection.md#dispatch-parcels) | `1G` | 组合任务 | [网页 ↗](https://ruabench.github.io/docs/zh/dispatch-parcels.html) |
| 44 | `B-LABEL-UP-03` | [将包裹翻至标签朝上](tasks/target-selection.md#flip-parcel) | `2G` | 专属任务 | [网页 ↗](https://ruabench.github.io/docs/zh/flip-parcel.html) |
| 47 | `B-KIT-COMPLETE-01` | [检查套件并补齐缺件](tasks/target-selection.md#complete-kit) | `2G` | 专属任务 | [网页 ↗](https://ruabench.github.io/docs/zh/complete-kit.html) |
| 48 | `B-ORDER-KIT-01` | [按工单组装两件式套件](tasks/target-selection.md#assemble-kit) | `2G` | 专属任务 | [网页 ↗](https://ruabench.github.io/docs/zh/assemble-kit.html) |
| 54 | `W-U15-DUAL` | [组成最大三位数](tasks/target-selection.md#build-largest-number-dual-arm) | `2G` | 跨本体 | [网页 ↗](https://ruabench.github.io/docs/zh/build-largest-number-dual-arm.html) |
| 56 | `B-WORD-ASSEMBLY-01` | [拼写 RONDO](tasks/target-selection.md#spell-rondo-dual-arm) | `2G` | 跨本体 | [网页 ↗](https://ruabench.github.io/docs/zh/spell-rondo-dual-arm.html) |
| 57 | `B-CUP-SEARCH-01` | [转盘揭杯找球](tasks/target-selection.md#find-ball-dual-arm) | `2G` | 跨本体 | [网页 ↗](https://ruabench.github.io/docs/zh/find-ball-dual-arm.html) |
| 66 | `W-U15-DEX` | [组成最大三位数](tasks/target-selection.md#build-largest-number-dex) | `1D` | 跨本体 | [网页 ↗](https://ruabench.github.io/docs/zh/build-largest-number-dex.html) |
| 72 | `WORD-ASSEMBLY-01-DEX` | [拼写 RONDO](tasks/target-selection.md#spell-rondo-dex) | `1D` | 跨本体 | [网页 ↗](https://ruabench.github.io/docs/zh/spell-rondo-dex.html) |
| 73 | `CUP-SEARCH-01-DEX` | [转盘揭杯找球](tasks/target-selection.md#find-ball-dex) | `1D` | 跨本体 | [网页 ↗](https://ruabench.github.io/docs/zh/find-ball-dex.html) |

<a id="pe"></a>
### 精细执行（15 项任务）— [完整离线细则](tasks/precise-execution.md)

| 编号 | Task ID | 任务名称 | 本体 | 划分 | 在线参考视频 |
| :---: | :--- | :--- | :---: | :--- | :---: |
| 04 | `W-U17` | [杆长与槽道匹配](tasks/precise-execution.md#match-rod-and-groove) | `1G` | 原子任务 | [网页 ↗](https://ruabench.github.io/docs/zh/match-rod-and-groove.html) |
| 09 | `W-U01` | [切分香蕉](tasks/precise-execution.md#slice-banana) | `1G` | 原子任务 | [网页 ↗](https://ruabench.github.io/docs/zh/slice-banana.html) |
| 10 | `W-U02` | [收集并叠放三只碗](tasks/precise-execution.md#stack-bowls) | `1G` | 原子任务 | [网页 ↗](https://ruabench.github.io/docs/zh/stack-bowls.html) |
| 11 | `W-U03` | [工具归位与入槽](tasks/precise-execution.md#slot-tools) | `1G` | 原子任务 | [网页 ↗](https://ruabench.github.io/docs/zh/slot-tools.html) |
| 17 | `BOOK-EXTRACT-01` | [取出黄色书](tasks/precise-execution.md#pull-yellow-book) | `1G` | 原子任务 | [网页 ↗](https://ruabench.github.io/docs/zh/pull-yellow-book.html) |
| 21 | `LID-PROP-01` | [取出扳手并放到指定位置](tasks/precise-execution.md#fetch-wrench) | `1G` | 原子任务 | [网页 ↗](https://ruabench.github.io/docs/zh/fetch-wrench.html) |
| 23 | `WIND-SHIELD-01` | [放稳挡风板保护两颗小球](tasks/precise-execution.md#block-wind) | `1G` | 原子任务 | [网页 ↗](https://ruabench.github.io/docs/zh/block-wind.html) |
| 36 | `C-BOWL-SETS` | [餐具分类套叠与移动托盘交付](tasks/precise-execution.md#nest-bowl-sets) | `1G` | 组合任务 | [网页 ↗](https://ruabench.github.io/docs/zh/nest-bowl-sets.html) |
| 40 | `W-CUP-RESCUE-01` | [按序悬挂两只马克杯](tasks/precise-execution.md#rack-two-mugs) | `1G` | 组合任务 | [网页 ↗](https://ruabench.github.io/docs/zh/rack-two-mugs.html) |
| 50 | `B-LEGO-PYRAMID-CONVEYOR-01` | [用传送带送料搭建乐高金字塔](tasks/precise-execution.md#build-pyramid) | `2G` | 专属任务 | [网页 ↗](https://ruabench.github.io/docs/zh/build-pyramid.html) |
| 53 | `W-U02-DUAL` | [收集并叠放三只碗](tasks/precise-execution.md#stack-bowls-dual-arm) | `2G` | 跨本体 | [网页 ↗](https://ruabench.github.io/docs/zh/stack-bowls-dual-arm.html) |
| 55 | `BOOK-EXTRACT-DUAL-01` | [取出黄色书](tasks/precise-execution.md#pull-yellow-book-dual-arm) | `2G` | 跨本体 | [网页 ↗](https://ruabench.github.io/docs/zh/pull-yellow-book-dual-arm.html) |
| 58 | `B-TOMATO-CONVEYOR-01` | [采摘传送带上的番茄](tasks/precise-execution.md#harvest-tomato) | `2G` | 专属任务 | [网页 ↗](https://ruabench.github.io/docs/zh/harvest-tomato.html) |
| 68 | `W-U02-DEX` | [收集并叠放三只碗](tasks/precise-execution.md#stack-bowls-dex) | `1D` | 跨本体 | [网页 ↗](https://ruabench.github.io/docs/zh/stack-bowls-dex.html) |
| 70 | `BOOK-EXTRACT-01-DEX` | [取出黄色书](tasks/precise-execution.md#pull-yellow-book-dex) | `1D` | 跨本体 | [网页 ↗](https://ruabench.github.io/docs/zh/pull-yellow-book-dex.html) |

<a id="mp"></a>
### 运动预测（11 项任务）— [完整离线细则](tasks/motion-prediction.md)

| 编号 | Task ID | 任务名称 | 本体 | 划分 | 在线参考视频 |
| :---: | :--- | :--- | :---: | :--- | :---: |
| 12 | `W-U07` | [移动挂钩挂杯](tasks/motion-prediction.md#hang-mug) | `1G` | 原子任务 | [网页 ↗](https://ruabench.github.io/docs/zh/hang-mug.html) |
| 13 | `W-U08` | [传送带盖章](tasks/motion-prediction.md#stamp-sheets) | `1G` | 原子任务 | [网页 ↗](https://ruabench.github.io/docs/zh/stamp-sheets.html) |
| 18 | `BASKET-RECOVER-01` | [拦住滚动小球并扶正回收篮](tasks/motion-prediction.md#catch-balls) | `1G` | 原子任务 | [网页 ↗](https://ruabench.github.io/docs/zh/catch-balls.html) |
| 24 | `BALL-REFLECT-01` | [摆放反弹板使小球入篮](tasks/motion-prediction.md#bank-ball) | `1G` | 原子任务 | [网页 ↗](https://ruabench.github.io/docs/zh/bank-ball.html) |
| 25 | `TRACK-CLEAR-01` | [清理环轨并让机车完成一圈](tasks/motion-prediction.md#clear-track) | `1G` | 原子任务 | [网页 ↗](https://ruabench.github.io/docs/zh/clear-track.html) |
| 34 | `CUP-BOUNCE-01` | [揭杯找球并反弹入篮](tasks/motion-prediction.md#bank-hidden-ball) | `1G` | 组合任务 | [网页 ↗](https://ruabench.github.io/docs/zh/bank-hidden-ball.html) |
| 43 | `B-TOOLBOX-01` | [从移动工具箱中取物](tasks/motion-prediction.md#fetch-tool-from-box) | `2G` | 专属任务 | [网页 ↗](https://ruabench.github.io/docs/zh/fetch-tool-from-box.html) |
| 49 | `B-ROT-INSERT-01` | [动态双销插入](tasks/motion-prediction.md#insert-pins) | `2G` | 专属任务 | [网页 ↗](https://ruabench.github.io/docs/zh/insert-pins.html) |
| 59 | `W-U08-DUAL` | [传送带盖章](tasks/motion-prediction.md#stamp-sheets-dual-arm) | `2G` | 跨本体 | [网页 ↗](https://ruabench.github.io/docs/zh/stamp-sheets-dual-arm.html) |
| 61 | `DX-EGG-01` | [移动托盘装蛋与次品分拣](tasks/motion-prediction.md#load-eggs) | `2D` | 专属任务 | [网页 ↗](https://ruabench.github.io/docs/zh/load-eggs.html) |
| 69 | `W-U08-DEX` | [传送带盖章](tasks/motion-prediction.md#stamp-sheets-dex) | `1D` | 跨本体 | [网页 ↗](https://ruabench.github.io/docs/zh/stamp-sheets-dex.html) |

<a id="rc"></a>
### 反应控制（21 项任务）— [完整离线细则](tasks/reactive-control.md)

| 编号 | Task ID | 任务名称 | 本体 | 划分 | 在线参考视频 |
| :---: | :--- | :--- | :---: | :--- | :---: |
| 06 | `F-DEV-01` | [持续接液与整杯交付](tasks/reactive-control.md#fill-cup) | `1G` | 原子任务 | [网页 ↗](https://ruabench.github.io/docs/zh/fill-cup.html) |
| 07 | `D-LEAK-02` | [抢救包裹并关阀](tasks/reactive-control.md#stop-leak) | `1G` | 原子任务 | [网页 ↗](https://ruabench.github.io/docs/zh/stop-leak.html) |
| 08 | `L-DISTILL-01` | [固定接液，提前盖灭酒精灯](tasks/reactive-control.md#collect-distillate) | `1G` | 原子任务 | [网页 ↗](https://ruabench.github.io/docs/zh/collect-distillate.html) |
| 15 | `L-TITRATE-01` | [分次滴加，等待混匀后停滴](tasks/reactive-control.md#titrate-solution) | `1G` | 原子任务 | [网页 ↗](https://ruabench.github.io/docs/zh/titrate-solution.html) |
| 16 | `L-EXTRACT-01` | [混合、分层并提前关阀收集](tasks/reactive-control.md#separate-layers) | `1G` | 原子任务 | [网页 ↗](https://ruabench.github.io/docs/zh/separate-layers.html) |
| 19 | `COLD-RETRIEVE-01` | [取出冷藏饮料](tasks/reactive-control.md#fetch-iced-drink) | `1G` | 原子任务 | [网页 ↗](https://ruabench.github.io/docs/zh/fetch-iced-drink.html) |
| 27 | `PANCAKE-FLIP-01` | [煎牛排](tasks/reactive-control.md#sear-steak) | `1G` | 原子任务 | [网页 ↗](https://ruabench.github.io/docs/zh/sear-steak.html) |
| 28 | `R-FOAM-01` | [培养过程消泡剂按需滴加](tasks/reactive-control.md#dose-antifoam) | `1G` | 原子任务 | [网页 ↗](https://ruabench.github.io/docs/zh/dose-antifoam.html) |
| 29 | `R-PICKLE-01` | [酸洗除锈与及时取出](tasks/reactive-control.md#derust-plate) | `1G` | 原子任务 | [网页 ↗](https://ruabench.github.io/docs/zh/derust-plate.html) |
| 30 | `R-ELECTRORECOVERY-01` | [选择性电解回收铜](tasks/reactive-control.md#plate-copper) | `1G` | 原子任务 | [网页 ↗](https://ruabench.github.io/docs/zh/plate-copper.html) |
| 32 | `L-CARBONATE-01` | [石灰水碳酸化终点控制](tasks/reactive-control.md#carbonate-limewater) | `1G` | 原子任务 | [网页 ↗](https://ruabench.github.io/docs/zh/carbonate-limewater.html) |
| 45 | `B-COFFEE-01` | [手冲咖啡](tasks/reactive-control.md#brew-coffee) | `2G` | 专属任务 | [网页 ↗](https://ruabench.github.io/docs/zh/brew-coffee.html) |
| 51 | `COLD-RETRIEVE-DUAL-01` | [取出冷藏饮料](tasks/reactive-control.md#fetch-iced-drink-dual-arm) | `2G` | 跨本体 | [网页 ↗](https://ruabench.github.io/docs/zh/fetch-iced-drink-dual-arm.html) |
| 52 | `D-LEAK-02-DUAL` | [抢救包裹并关阀](tasks/reactive-control.md#stop-leak-dual-arm) | `2G` | 跨本体 | [网页 ↗](https://ruabench.github.io/docs/zh/stop-leak-dual-arm.html) |
| 60 | `B-TRAY-BALL-01` | [倾斜托盘控制小球到达目标](tasks/reactive-control.md#tilt-tray) | `2G` | 专属任务 | [网页 ↗](https://ruabench.github.io/docs/zh/tilt-tray.html) |
| 62 | `DX-JET-01` | [小孔射流收集](tasks/reactive-control.md#catch-jet) | `2D` | 专属任务 | [网页 ↗](https://ruabench.github.io/docs/zh/catch-jet.html) |
| 63 | `DX-PETRI-01` | [琼脂分装](tasks/reactive-control.md#pour-agar) | `2D` | 专属任务 | [网页 ↗](https://ruabench.github.io/docs/zh/pour-agar.html) |
| 64 | `DX-TITRATE-01` | [双手协同滴定](tasks/reactive-control.md#swirl-flask) | `2D` | 专属任务 | [网页 ↗](https://ruabench.github.io/docs/zh/swirl-flask.html) |
| 65 | `DX-TEA-01` | [固定壶盖并均匀分茶](tasks/reactive-control.md#pour-tea) | `2D` | 专属任务 | [网页 ↗](https://ruabench.github.io/docs/zh/pour-tea.html) |
| 67 | `D-LEAK-02-DEX` | [抢救包裹并关阀](tasks/reactive-control.md#stop-leak-dex) | `1D` | 跨本体 | [网页 ↗](https://ruabench.github.io/docs/zh/stop-leak-dex.html) |
| 71 | `COLD-RETRIEVE-01-DEX` | [取出冷藏饮料](tasks/reactive-control.md#fetch-iced-drink-dex) | `1D` | 跨本体 | [网页 ↗](https://ruabench.github.io/docs/zh/fetch-iced-drink-dex.html) |

<a id="lh"></a>
### 长程规划（8 项任务）— [完整离线细则](tasks/long-horizon-planning.md)

| 编号 | Task ID | 任务名称 | 本体 | 划分 | 在线参考视频 |
| :---: | :--- | :--- | :---: | :--- | :---: |
| 20 | `CARTON-SHIP-01` | [合上纸箱并装上移动载盘](tasks/long-horizon-planning.md#pack-and-ship-carton) | `1G` | 原子任务 | [网页 ↗](https://ruabench.github.io/docs/zh/pack-and-ship-carton.html) |
| 31 | `R-IRON-OXYGEN-01` | [氧气中的铁丝燃烧](tasks/long-horizon-planning.md#burn-iron) | `1G` | 原子任务 | [网页 ↗](https://ruabench.github.io/docs/zh/burn-iron.html) |
| 33 | `TRACK-PACK-01` | [清理轨道并装箱回收](tasks/long-horizon-planning.md#clear-and-pack-obstacles) | `1G` | 组合任务 | [网页 ↗](https://ruabench.github.io/docs/zh/clear-and-pack-obstacles.html) |
| 37 | `C-EXTRACT-TITRATE` | [分液收集后滴定质检](tasks/long-horizon-planning.md#separate-and-assay-sample) | `1G` | 组合任务 | [网页 ↗](https://ruabench.github.io/docs/zh/separate-and-assay-sample.html) |
| 38 | `C-PICKLE-IRON-OXYGEN` | [同一铁丝除锈、加热与富氧燃烧](tasks/long-horizon-planning.md#process-iron-wire) | `1G` | 组合任务 | [网页 ↗](https://ruabench.github.io/docs/zh/process-iron-wire.html) |
| 41 | `C-STEAK-SERVICE` | [冷柜备料与牛排装盘](tasks/long-horizon-planning.md#fetch-and-serve-steak) | `1G` | 组合任务 | [网页 ↗](https://ruabench.github.io/docs/zh/fetch-and-serve-steak.html) |
| 42 | `C-PROP-TOOL-SORT-01` | [撑箱备料与移动盒匹配收纳](tasks/long-horizon-planning.md#prop-and-sort-tools) | `1G` | 组合任务 | [网页 ↗](https://ruabench.github.io/docs/zh/prop-and-sort-tools.html) |
| 46 | `B-MATCH-LAMP-01` | [点燃酒精灯与回收火柴](tasks/long-horizon-planning.md#light-lamp-and-recycle-match) | `2G` | 专属任务 | [网页 ↗](https://ruabench.github.io/docs/zh/light-lamp-and-recycle-match.html) |

---

← 上一篇：[榜单提交](../usage/submission.md) &nbsp;|&nbsp; 下一篇：[任务 ID 与名称对照](task-id-map.md) →
