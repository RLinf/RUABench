# W-CUP-RESCUE-01：传送带双杯顺序抓取与固定挂架收纳

配置标识：`W-CUP-RESCUE-01`。

当前编号：**task 46**。

## 场景与任务目标

两只带柄马克杯沿移动传送带一前一后依次送入工作区，左侧桌面放置固定的多钩挂杯架。机器人须在杯子越过离场线前按到达顺序将它们取下。挂杯也按相同顺序，杯柄分别挂在不同挂钩上并松手放稳。可以逐只取下并挂好，也可以先取下两只杯子再依次挂好。

本任务复用 [W-U07](W-U07.md) 的审核马克杯（默认从动带抓取裕度充足的 `M01` 白杯 / `M04` 红杯配对，代码亦兼容 `M02`）与真实穿孔、支撑、离手挂杯证据，但将载体改为传送带连续上料、挂架固定于桌面且带有每回合随机位姿。

## 参数与回合随机化

| 参数 | 默认值 / 范围 |
| --- | --- |
| 传送带速度 (`belt_speed_m_s`) | 12–16 mm/s 随机 |
| 离场失败线 (`departure_y_m`) | `y = 0.65 m` |
| 杯子款式池 (`mug_variants`) | 默认从 `M01`（白）、`M04`（红）中每回合随机分配领头杯与后方杯款式 |
| 到达顺序 (`feed_order`) | `cup0` / `cup1` 每回合随机打乱，避免实体 ID 泄露先后顺序 |
| 杯子初始位置与朝向 | 领头杯 `y ∈ [-0.30, -0.20] m`，两杯间距 `[0.34, 0.44] m`，`x ∈ [0.10, 0.16] m`，`yaw ∈ [1.25, 1.85] rad` |
| 挂杯架位姿 | `x ∈ [-0.20, -0.15] m`，`y ∈ [0.18, 0.30] m`，`yaw ∈ [0.40, 0.70] rad` |
| 挂杯稳定保持时间 | 0.6 秒（双杯同时满足） |
| 任务时限 | 120 秒 |

`variants.random` 额外启用光照强度随机（`0.85–1.15`）以及桌面非工作通道区域的餐饮干扰物（并动态避让随机化后的挂杯架包络与传送带走廊）。

## 成功与失败条件

- **成功**：取杯和挂杯各自遵循传送带到达顺序。两只杯子都通过真实穿孔几何、杯柄接触挂钩、不接触底座、机械臂与夹爪完全离开、相对速度小于 0.05 m/s 的稳定挂杯检查，分别位于不同挂钩上并同时保持 0.6 秒。
- **失败**：
  - `out_of_order_pickup`：领头杯尚未从传送带抓起，便先抓起后方杯子；
  - `out_of_order_hang`：领头杯尚未挂上挂架，便先将后方杯子挂上挂架；
  - `cup_missed_window:<cup>`：未抓起的杯子越过离场线 `y > 0.65 m`；
  - `cup_lost:<cup>`：杯子掉落至 `z < 0.65 m`；
  - `rescue_timeout`：超过 120 秒仍未完成双杯稳定挂稳。

## 配置入口与最小运行

配置：`rbench/task/config/W-CUP-RESCUE-01/task.yaml`；实现：`rbench.task.tasks.water_cup_rescue:Task`（`rbench/task/tasks/water_cup_rescue.py`）。

```bash
python -m rbench run --task W-CUP-RESCUE-01 --seed 0 --check-config
python -m rbench run --task W-CUP-RESCUE-01 --seed 0 --mode offline --expert \
  --planner-python /path/to/curobo/bin/python --output outputs/w-cup-rescue-01-seed0
```
