# 任务编号与 Task ID 对照表

当前共 **44 个任务**：32 个基础任务、12 个组合任务。基础任务按当前顺序重新编号为 `01`–`32`；组合任务使用编号 `36`–`48`，`33`–`35`、`42` 暂未分配。

本表依据 `rbench/task/catalogue.json` 生成，名称与注册表一致。

| 当前编号 | 运行编号 | 稳定 Task ID | 注册名称 | 类型 |
| ---: | --- | --- | --- | --- |
| 01 | task 01 | `C-TR-01` | 传送带包裹入篮 | 基础任务 |
| 02 | task 02 | `C-TR-02` | 传送带分类分拣 | 基础任务 |
| 03 | task 03 | `W-U15` | 组成最大三位数 | 基础任务 |
| 04 | task 04 | `W-U17` | 杆长与槽道匹配 | 基础任务 |
| 05 | task 05 | `W-U12` | 未知按钮映射探查与分流 | 基础任务 |
| 06 | task 06 | `F-DEV-01` | 持续接液与整杯交付 | 基础任务 |
| 07 | task 07 | `D-LEAK-02` | 多目标泄漏处置 | 基础任务 |
| 08 | task 08 | `L-DISTILL-01` | 固定接液，提前盖灭酒精灯 | 基础任务 |
| 09 | task 09 | `W-U01` | 移动杯抓取与转移 | 基础任务 |
| 10 | task 10 | `W-U02` | 多碗收集与嵌套 | 基础任务 |
| 11 | task 11 | `W-U03` | 工具归位与入槽 | 基础任务 |
| 12 | task 12 | `W-U07` | 移动挂钩挂杯 | 基础任务 |
| 13 | task 13 | `W-U08` | 移动卡片压印 | 基础任务 |
| 14 | task 14 | `W-U14` | 订单变更装载 | 基础任务 |
| 15 | task 15 | `L-TITRATE-01` | 分次滴加，等待混匀后停滴 | 基础任务 |
| 16 | task 16 | `L-EXTRACT-01` | 混合、分层并提前关阀收集 | 基础任务 |
| 17 | task 17 | `BOOK-EXTRACT-01` | 取出黄色书并平放桌面 | 基础任务 |
| 18 | task 18 | `BASKET-RECOVER-01` | 拦住滚动小球并扶正回收篮 | 基础任务 |
| 19 | task 19 | `COLD-RETRIEVE-01` | 取出瓶装饮料并关闭小冰箱 | 基础任务 |
| 20 | task 20 | `CARTON-SHIP-01` | 合上纸箱并装上移动载盘 | 基础任务 |
| 21 | task 21 | `LID-PROP-01` | 取出扳手并放到指定位置 | 基础任务 |
| 22 | task 22 | `WORD-ASSEMBLY-01` | 拼出大写 RONDO | 基础任务 |
| 23 | task 23 | `WIND-SHIELD-01` | 放稳挡风板保护两颗小球 | 基础任务 |
| 24 | task 24 | `BALL-REFLECT-01` | 摆放反弹板使小球入篮 | 基础任务 |
| 25 | task 25 | `TRACK-CLEAR-01` | 清理环轨并让机车完成一圈 | 基础任务 |
| 26 | task 26 | `CUP-SEARCH-01` | 旋转转盘揭杯找球送入碗 | 基础任务 |
| 27 | task 27 | `PANCAKE-FLIP-01` | 单面煎牛排、装盘并归还锅铲 | 基础任务 |
| 28 | task 28 | `R-FOAM-01` | 培养过程消泡剂按需滴加 | 基础任务 |
| 29 | task 29 | `R-PICKLE-01` | 酸洗除锈与及时取出 | 基础任务 |
| 30 | task 30 | `R-ELECTRORECOVERY-01` | 选择性电解回收铜 | 基础任务 |
| 31 | task 31 | `R-IRON-OXYGEN-01` | 氧气中的铁丝燃烧 | 基础任务 |
| 32 | task 32 | `L-CARBONATE-01` | 石灰水碳酸化终点控制 | 基础任务 |
| 36 | task 36 | `TRACK-PACK-01` | 清理轨道并装箱回收 | 组合任务 |
| 37 | task 37 | `CUP-BOUNCE-01` | 揭杯找球并反弹入篮 | 组合任务 |
| 38 | task 38 | `CONVEYOR-DISTILL-01` | 取接收杯并完成蒸馏 | 组合任务 |
| 39 | task 39 | `CONVEYOR-OXYGEN-01` | 取酒精灯并完成铁丝燃烧 | 组合任务 |
| 40 | task 40 | `C-ORDER-CARTON-LAPTOP` | 随机订单装箱与移动载盘出货 | 组合任务 |
| 41 | task 41 | `C-BOWL-SETS` | 餐具分类套叠与移动托盘交付 | 组合任务 |
| 43 | task 43 | `C-EXTRACT-TITRATE` | 分液收集后滴定质检 | 组合任务 |
| 44 | task 44 | `C-PICKLE-IRON-OXYGEN` | 同一铁丝除锈、加热与富氧燃烧 | 组合任务 |
| 45 | task 45 | `DRAWER-DISPATCH-01` | 抽屉找件与托盘发货 | 组合任务 |
| 46 | task 46 | `W-CUP-RESCUE-01` | 两杯避水与固定挂架收纳 | 组合任务 |
| 47 | task 47 | `L-COLD-CRYSTALLIZE-01` | 硫酸铜热浓缩与冷藏结晶 | 组合任务 |
| 48 | task 48 | `C-STEAK-SERVICE` | 冷柜备料与牛排装盘（演示） | 组合任务 |

## 使用方式

以下三条命令选择同一个任务：

```bash
python -m rbench run --task 17 --expert
python -m rbench run --task "task 17" --expert
python -m rbench run --task BOOK-EXTRACT-01 --expert
```

基础任务可以使用两位数字别名（如 `01`、`task 01`），也接受不补零的同值输入（如 `1`、`task 1`）。数字别名按本表的新映射解释，不兼容旧编号所指任务；例如 `task 19` 现在指向 `COLD-RETRIEVE-01`，`BOOK-EXTRACT-01` 的新编号是 `17`，`task 30` 现在指向 `R-ELECTRORECOVERY-01`。

自动化脚本和跨版本引用建议使用稳定 Task ID；历史录像保留录制时编号。组合任务可用 `task 36`–`task 48` 或稳定 Task ID 运行。
