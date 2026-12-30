> [文档首页](../README.md) · [在线网页版 ↗](https://ruabench.github.io/docs/zh/simulation.html) · [English](../../en/simulation/README.md)

# 仿真任务总览

RUABench 覆盖 **5 维操作能力**、**4 类机器人本体**下的全部 **73 项动态任务配置**。下方按能力分类索引全部离线任务说明；也可直接查看 [任务 ID 与名称对照](task-id-map.md)、[本体与任务划分](embodiments.md)、[域随机化](domain-randomization.md) 与 [并行环境](parallel-environments.md)。

<a id="task-catalog"></a>
## 任务目录

[目标选择（18）](#ts) · [精确执行（15）](#pe) · [运动预测（11）](#mp) · [反应控制（21）](#rc) · [长程规划（8）](#lh)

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
| 01 | `pick_parcel_single` | [传送带包裹入篮](tasks/target-selection.md#pick-parcel) | `1G` | 原子任务 | [网页 ↗](https://ruabench.github.io/docs/zh/pick-parcel.html) |
| 02 | `sort_parcels_single` | [包裹分类分拣](tasks/target-selection.md#sort-parcels) | `1G` | 原子任务 | [网页 ↗](https://ruabench.github.io/docs/zh/sort-parcels.html) |
| 03 | `build_largest_number_single` | [组成最大三位数](tasks/target-selection.md#build-largest-number) | `1G` | 原子任务 | [网页 ↗](https://ruabench.github.io/docs/zh/build-largest-number.html) |
| 05 | `probe_buttons_single` | [未知按钮映射探查与分流](tasks/target-selection.md#probe-buttons) | `1G` | 原子任务 | [网页 ↗](https://ruabench.github.io/docs/zh/probe-buttons.html) |
| 14 | `reload_order_single` | [订单变更装载](tasks/target-selection.md#reload-order) | `1G` | 原子任务 | [网页 ↗](https://ruabench.github.io/docs/zh/reload-order.html) |
| 22 | `spell_rondo_single` | [拼写 RONDO](tasks/target-selection.md#spell-rondo) | `1G` | 原子任务 | [网页 ↗](https://ruabench.github.io/docs/zh/spell-rondo.html) |
| 26 | `find_ball_single` | [转盘揭杯找球](tasks/target-selection.md#find-ball) | `1G` | 原子任务 | [网页 ↗](https://ruabench.github.io/docs/zh/find-ball.html) |
| 35 | `pack_order_single` | [随机订单装箱与移动载盘出货](tasks/target-selection.md#pack-order) | `1G` | 组合任务 | [网页 ↗](https://ruabench.github.io/docs/zh/pack-order.html) |
| 39 | `dispatch_parcels_single` | [抽屉找件与托盘发货](tasks/target-selection.md#dispatch-parcels) | `1G` | 组合任务 | [网页 ↗](https://ruabench.github.io/docs/zh/dispatch-parcels.html) |
| 44 | `flip_parcel_dual` | [将包裹翻至标签朝上](tasks/target-selection.md#flip-parcel) | `2G` | 专属任务 | [网页 ↗](https://ruabench.github.io/docs/zh/flip-parcel.html) |
| 47 | `complete_kit_dual` | [检查套件并补齐缺件](tasks/target-selection.md#complete-kit) | `2G` | 专属任务 | [网页 ↗](https://ruabench.github.io/docs/zh/complete-kit.html) |
| 48 | `assemble_kit_dual` | [按工单组装两件式套件](tasks/target-selection.md#assemble-kit) | `2G` | 专属任务 | [网页 ↗](https://ruabench.github.io/docs/zh/assemble-kit.html) |
| 54 | `build_largest_number_dual` | [组成最大三位数](tasks/target-selection.md#build-largest-number-dual-arm) | `2G` | 跨本体 | [网页 ↗](https://ruabench.github.io/docs/zh/build-largest-number-dual-arm.html) |
| 56 | `spell_rondo_dual` | [拼写 RONDO](tasks/target-selection.md#spell-rondo-dual-arm) | `2G` | 跨本体 | [网页 ↗](https://ruabench.github.io/docs/zh/spell-rondo-dual-arm.html) |
| 57 | `find_ball_dual` | [转盘揭杯找球](tasks/target-selection.md#find-ball-dual-arm) | `2G` | 跨本体 | [网页 ↗](https://ruabench.github.io/docs/zh/find-ball-dual-arm.html) |
| 66 | `build_largest_number_single_dex` | [组成最大三位数](tasks/target-selection.md#build-largest-number-dex) | `1D` | 跨本体 | [网页 ↗](https://ruabench.github.io/docs/zh/build-largest-number-dex.html) |
| 72 | `spell_rondo_single_dex` | [拼写 RONDO](tasks/target-selection.md#spell-rondo-dex) | `1D` | 跨本体 | [网页 ↗](https://ruabench.github.io/docs/zh/spell-rondo-dex.html) |
| 73 | `find_ball_single_dex` | [转盘揭杯找球](tasks/target-selection.md#find-ball-dex) | `1D` | 跨本体 | [网页 ↗](https://ruabench.github.io/docs/zh/find-ball-dex.html) |

<a id="pe"></a>
### 精确执行（15 项任务）— [完整离线细则](tasks/precise-execution.md)

| 编号 | Task ID | 任务名称 | 本体 | 划分 | 在线参考视频 |
| :---: | :--- | :--- | :---: | :--- | :---: |
| 04 | `match_rod_and_groove_single` | [杆长与槽道匹配](tasks/precise-execution.md#match-rod-and-groove) | `1G` | 原子任务 | [网页 ↗](https://ruabench.github.io/docs/zh/match-rod-and-groove.html) |
| 09 | `slice_banana_single` | [切分香蕉](tasks/precise-execution.md#slice-banana) | `1G` | 原子任务 | [网页 ↗](https://ruabench.github.io/docs/zh/slice-banana.html) |
| 10 | `stack_bowls_single` | [收集并叠放三只碗](tasks/precise-execution.md#stack-bowls) | `1G` | 原子任务 | [网页 ↗](https://ruabench.github.io/docs/zh/stack-bowls.html) |
| 11 | `slot_tools_single` | [工具归位与入槽](tasks/precise-execution.md#slot-tools) | `1G` | 原子任务 | [网页 ↗](https://ruabench.github.io/docs/zh/slot-tools.html) |
| 17 | `pull_yellow_book_single` | [取出黄色书](tasks/precise-execution.md#pull-yellow-book) | `1G` | 原子任务 | [网页 ↗](https://ruabench.github.io/docs/zh/pull-yellow-book.html) |
| 21 | `fetch_wrench_single` | [取出扳手并放到指定位置](tasks/precise-execution.md#fetch-wrench) | `1G` | 原子任务 | [网页 ↗](https://ruabench.github.io/docs/zh/fetch-wrench.html) |
| 23 | `block_wind_single` | [放稳挡风板保护两颗小球](tasks/precise-execution.md#block-wind) | `1G` | 原子任务 | [网页 ↗](https://ruabench.github.io/docs/zh/block-wind.html) |
| 36 | `nest_bowl_sets_single` | [餐具分类套叠与移动托盘交付](tasks/precise-execution.md#nest-bowl-sets) | `1G` | 组合任务 | [网页 ↗](https://ruabench.github.io/docs/zh/nest-bowl-sets.html) |
| 40 | `rack_two_mugs_single` | [按序悬挂两只马克杯](tasks/precise-execution.md#rack-two-mugs) | `1G` | 组合任务 | [网页 ↗](https://ruabench.github.io/docs/zh/rack-two-mugs.html) |
| 50 | `build_pyramid_dual` | [用传送带送料搭建乐高金字塔](tasks/precise-execution.md#build-pyramid) | `2G` | 专属任务 | [网页 ↗](https://ruabench.github.io/docs/zh/build-pyramid.html) |
| 53 | `stack_bowls_dual` | [收集并叠放三只碗](tasks/precise-execution.md#stack-bowls-dual-arm) | `2G` | 跨本体 | [网页 ↗](https://ruabench.github.io/docs/zh/stack-bowls-dual-arm.html) |
| 55 | `pull_yellow_book_dual` | [取出黄色书](tasks/precise-execution.md#pull-yellow-book-dual-arm) | `2G` | 跨本体 | [网页 ↗](https://ruabench.github.io/docs/zh/pull-yellow-book-dual-arm.html) |
| 58 | `harvest_tomato_dual` | [采摘传送带上的番茄](tasks/precise-execution.md#harvest-tomato) | `2G` | 专属任务 | [网页 ↗](https://ruabench.github.io/docs/zh/harvest-tomato.html) |
| 68 | `stack_bowls_single_dex` | [收集并叠放三只碗](tasks/precise-execution.md#stack-bowls-dex) | `1D` | 跨本体 | [网页 ↗](https://ruabench.github.io/docs/zh/stack-bowls-dex.html) |
| 70 | `pull_yellow_book_single_dex` | [取出黄色书](tasks/precise-execution.md#pull-yellow-book-dex) | `1D` | 跨本体 | [网页 ↗](https://ruabench.github.io/docs/zh/pull-yellow-book-dex.html) |

<a id="mp"></a>
### 运动预测（11 项任务）— [完整离线细则](tasks/motion-prediction.md)

| 编号 | Task ID | 任务名称 | 本体 | 划分 | 在线参考视频 |
| :---: | :--- | :--- | :---: | :--- | :---: |
| 12 | `hang_mug_single` | [移动挂钩挂杯](tasks/motion-prediction.md#hang-mug) | `1G` | 原子任务 | [网页 ↗](https://ruabench.github.io/docs/zh/hang-mug.html) |
| 13 | `stamp_sheets_single` | [传送带盖章](tasks/motion-prediction.md#stamp-sheets) | `1G` | 原子任务 | [网页 ↗](https://ruabench.github.io/docs/zh/stamp-sheets.html) |
| 18 | `catch_balls_single` | [拦住滚动小球并扶正回收篮](tasks/motion-prediction.md#catch-balls) | `1G` | 原子任务 | [网页 ↗](https://ruabench.github.io/docs/zh/catch-balls.html) |
| 24 | `bank_ball_single` | [摆放反弹板使小球入篮](tasks/motion-prediction.md#bank-ball) | `1G` | 原子任务 | [网页 ↗](https://ruabench.github.io/docs/zh/bank-ball.html) |
| 25 | `clear_track_single` | [清理环轨并让机车完成一圈](tasks/motion-prediction.md#clear-track) | `1G` | 原子任务 | [网页 ↗](https://ruabench.github.io/docs/zh/clear-track.html) |
| 34 | `bank_hidden_ball_single` | [揭杯找球并反弹入篮](tasks/motion-prediction.md#bank-hidden-ball) | `1G` | 组合任务 | [网页 ↗](https://ruabench.github.io/docs/zh/bank-hidden-ball.html) |
| 43 | `fetch_tool_from_box_dual` | [从移动工具箱中取物](tasks/motion-prediction.md#fetch-tool-from-box) | `2G` | 专属任务 | [网页 ↗](https://ruabench.github.io/docs/zh/fetch-tool-from-box.html) |
| 49 | `insert_pins_dual` | [动态双销插入](tasks/motion-prediction.md#insert-pins) | `2G` | 专属任务 | [网页 ↗](https://ruabench.github.io/docs/zh/insert-pins.html) |
| 59 | `stamp_sheets_dual` | [传送带盖章](tasks/motion-prediction.md#stamp-sheets-dual-arm) | `2G` | 跨本体 | [网页 ↗](https://ruabench.github.io/docs/zh/stamp-sheets-dual-arm.html) |
| 61 | `load_eggs_dual_dex` | [移动托盘装蛋与次品分拣](tasks/motion-prediction.md#load-eggs) | `2D` | 专属任务 | [网页 ↗](https://ruabench.github.io/docs/zh/load-eggs.html) |
| 69 | `stamp_sheets_single_dex` | [传送带盖章](tasks/motion-prediction.md#stamp-sheets-dex) | `1D` | 跨本体 | [网页 ↗](https://ruabench.github.io/docs/zh/stamp-sheets-dex.html) |

<a id="rc"></a>
### 反应控制（21 项任务）— [完整离线细则](tasks/reactive-control.md)

| 编号 | Task ID | 任务名称 | 本体 | 划分 | 在线参考视频 |
| :---: | :--- | :--- | :---: | :--- | :---: |
| 06 | `fill_cup_single` | [持续接液与整杯交付](tasks/reactive-control.md#fill-cup) | `1G` | 原子任务 | [网页 ↗](https://ruabench.github.io/docs/zh/fill-cup.html) |
| 07 | `stop_leak_single` | [抢救包裹并关阀](tasks/reactive-control.md#stop-leak) | `1G` | 原子任务 | [网页 ↗](https://ruabench.github.io/docs/zh/stop-leak.html) |
| 08 | `collect_distillate_single` | [固定接液，提前盖灭酒精灯](tasks/reactive-control.md#collect-distillate) | `1G` | 原子任务 | [网页 ↗](https://ruabench.github.io/docs/zh/collect-distillate.html) |
| 15 | `titrate_solution_single` | [分次滴加，等待混匀后停滴](tasks/reactive-control.md#titrate-solution) | `1G` | 原子任务 | [网页 ↗](https://ruabench.github.io/docs/zh/titrate-solution.html) |
| 16 | `separate_layers_single` | [混合、分层并提前关阀收集](tasks/reactive-control.md#separate-layers) | `1G` | 原子任务 | [网页 ↗](https://ruabench.github.io/docs/zh/separate-layers.html) |
| 19 | `fetch_iced_drink_single` | [取出冷藏饮料](tasks/reactive-control.md#fetch-iced-drink) | `1G` | 原子任务 | [网页 ↗](https://ruabench.github.io/docs/zh/fetch-iced-drink.html) |
| 27 | `sear_steak_single` | [煎牛排](tasks/reactive-control.md#sear-steak) | `1G` | 原子任务 | [网页 ↗](https://ruabench.github.io/docs/zh/sear-steak.html) |
| 28 | `dose_antifoam_single` | [培养过程消泡剂按需滴加](tasks/reactive-control.md#dose-antifoam) | `1G` | 原子任务 | [网页 ↗](https://ruabench.github.io/docs/zh/dose-antifoam.html) |
| 29 | `derust_plate_single` | [酸洗除锈与及时取出](tasks/reactive-control.md#derust-plate) | `1G` | 原子任务 | [网页 ↗](https://ruabench.github.io/docs/zh/derust-plate.html) |
| 30 | `plate_copper_single` | [选择性电解回收铜](tasks/reactive-control.md#plate-copper) | `1G` | 原子任务 | [网页 ↗](https://ruabench.github.io/docs/zh/plate-copper.html) |
| 32 | `carbonate_limewater_single` | [石灰水碳酸化终点控制](tasks/reactive-control.md#carbonate-limewater) | `1G` | 原子任务 | [网页 ↗](https://ruabench.github.io/docs/zh/carbonate-limewater.html) |
| 45 | `brew_coffee_dual` | [手冲咖啡](tasks/reactive-control.md#brew-coffee) | `2G` | 专属任务 | [网页 ↗](https://ruabench.github.io/docs/zh/brew-coffee.html) |
| 51 | `fetch_iced_drink_dual` | [取出冷藏饮料](tasks/reactive-control.md#fetch-iced-drink-dual-arm) | `2G` | 跨本体 | [网页 ↗](https://ruabench.github.io/docs/zh/fetch-iced-drink-dual-arm.html) |
| 52 | `stop_leak_dual` | [抢救包裹并关阀](tasks/reactive-control.md#stop-leak-dual-arm) | `2G` | 跨本体 | [网页 ↗](https://ruabench.github.io/docs/zh/stop-leak-dual-arm.html) |
| 60 | `tilt_tray_dual` | [倾斜托盘控制小球到达目标](tasks/reactive-control.md#tilt-tray) | `2G` | 专属任务 | [网页 ↗](https://ruabench.github.io/docs/zh/tilt-tray.html) |
| 62 | `catch_jet_dual_dex` | [小孔射流收集](tasks/reactive-control.md#catch-jet) | `2D` | 专属任务 | [网页 ↗](https://ruabench.github.io/docs/zh/catch-jet.html) |
| 63 | `pour_agar_dual_dex` | [琼脂分装](tasks/reactive-control.md#pour-agar) | `2D` | 专属任务 | [网页 ↗](https://ruabench.github.io/docs/zh/pour-agar.html) |
| 64 | `swirl_flask_dual_dex` | [双手协同滴定](tasks/reactive-control.md#swirl-flask) | `2D` | 专属任务 | [网页 ↗](https://ruabench.github.io/docs/zh/swirl-flask.html) |
| 65 | `pour_tea_dual_dex` | [固定壶盖并均匀分茶](tasks/reactive-control.md#pour-tea) | `2D` | 专属任务 | [网页 ↗](https://ruabench.github.io/docs/zh/pour-tea.html) |
| 67 | `stop_leak_single_dex` | [抢救包裹并关阀](tasks/reactive-control.md#stop-leak-dex) | `1D` | 跨本体 | [网页 ↗](https://ruabench.github.io/docs/zh/stop-leak-dex.html) |
| 71 | `fetch_iced_drink_single_dex` | [取出冷藏饮料](tasks/reactive-control.md#fetch-iced-drink-dex) | `1D` | 跨本体 | [网页 ↗](https://ruabench.github.io/docs/zh/fetch-iced-drink-dex.html) |

<a id="lh"></a>
### 长程规划（8 项任务）— [完整离线细则](tasks/long-horizon-planning.md)

| 编号 | Task ID | 任务名称 | 本体 | 划分 | 在线参考视频 |
| :---: | :--- | :--- | :---: | :--- | :---: |
| 20 | `pack_and_ship_carton_single` | [合上纸箱并装上移动载盘](tasks/long-horizon-planning.md#pack-and-ship-carton) | `1G` | 原子任务 | [网页 ↗](https://ruabench.github.io/docs/zh/pack-and-ship-carton.html) |
| 31 | `burn_iron_single` | [氧气中的铁丝燃烧](tasks/long-horizon-planning.md#burn-iron) | `1G` | 原子任务 | [网页 ↗](https://ruabench.github.io/docs/zh/burn-iron.html) |
| 33 | `clear_and_pack_obstacles_single` | [清理轨道并装箱回收](tasks/long-horizon-planning.md#clear-and-pack-obstacles) | `1G` | 组合任务 | [网页 ↗](https://ruabench.github.io/docs/zh/clear-and-pack-obstacles.html) |
| 37 | `separate_and_assay_sample_single` | [分液收集后滴定质检](tasks/long-horizon-planning.md#separate-and-assay-sample) | `1G` | 组合任务 | [网页 ↗](https://ruabench.github.io/docs/zh/separate-and-assay-sample.html) |
| 38 | `process_iron_wire_single` | [同一铁丝除锈、加热与富氧燃烧](tasks/long-horizon-planning.md#process-iron-wire) | `1G` | 组合任务 | [网页 ↗](https://ruabench.github.io/docs/zh/process-iron-wire.html) |
| 41 | `fetch_and_serve_steak_single` | [冷柜备料与牛排装盘](tasks/long-horizon-planning.md#fetch-and-serve-steak) | `1G` | 组合任务 | [网页 ↗](https://ruabench.github.io/docs/zh/fetch-and-serve-steak.html) |
| 42 | `prop_and_sort_tools_single` | [撑箱备料与移动盒匹配收纳](tasks/long-horizon-planning.md#prop-and-sort-tools) | `1G` | 组合任务 | [网页 ↗](https://ruabench.github.io/docs/zh/prop-and-sort-tools.html) |
| 46 | `light_lamp_and_recycle_match_dual` | [点燃酒精灯与回收火柴](tasks/long-horizon-planning.md#light-lamp-and-recycle-match) | `2G` | 专属任务 | [网页 ↗](https://ruabench.github.io/docs/zh/light-lamp-and-recycle-match.html) |

---

← 上一篇：[榜单提交](../usage/submission.md) &nbsp;|&nbsp; 下一篇：[任务 ID 与名称对照](task-id-map.md) →
