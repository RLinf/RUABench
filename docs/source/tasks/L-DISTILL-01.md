# L-DISTILL-01：固定接液，提前盖灭酒精灯

配置标识：`L-DISTILL-01`。

## 子得分

以下规则适用于默认 `distillation_shutdown` 灭灯配置。

| 得分点 | 分值 | 证据与保留规则 |
| --- | ---: | --- |
| 实际接液完成 | **50** | 实际接收量持续处于 **1.8–2.2 mL**（含端点），实际入液流量持续不超过 **0.001 mL/s**，最近 **0.7 s** 实际液量极差不超过 **0.001 mL**。与整体成功共用 `collection_complete`；不读取预计余液或模型的预测稳定标志。继续滴液、液量明显变化或出界会撤回此分。 |
| 有效拿起灭火帽 | 10 | 实际抓持、有机器人接触，帽子相对本回合初始高度抬升超过 20 mm；仅接触或闭夹不算，达成后保留。 |
| 真实灭火 | 20 | 热过程模型确认火焰已熄灭；视觉遮挡、短暂盖住或自动收集到液体不算。 |
| 释放并稳定落座 | 10 | 当前帽口覆盖成立、已释放、低速、机器人接触清除并有真实向上支撑；拿走或重新抓住会撤销此项。 |
| 整体成功 | 补足至 100 | 最终液量、余流、帽子放置及 0.7 s 确认期全部通过。 |

不要求等到液量达标才盖帽。实际收集到约 2 mL 是主要结果得分。实际流量与液量稳定观察独立于盖帽和拿起历史；整体还需要明确熄火、盖帽正确落座、松手及机器人离开。接液观察和整体盖帽确认同时计时，默认都是 0.7 s，不串成两个观察期。失败仍保留当时有效的部分分；整体成功补至 100。

`collection_max_flow_ml_s` 和 `collection_stability_ml` 分别配置近零流量和实际液量变化容差。稳定是有限观察窗的结果，不是对未来再无滴液的预测。重复读取同一帧不积累时间；新回合和时间回退清除接液观察历史。预计余液及热模型 `settled` 保留作诊断，不参与这 50 分、整体成功或 `distillation_settled` 专家等待条件。

当前编号：**task 08**；跨版本引用使用稳定ID。

## 任务语言指令

将蓝色馏出液收集到固定接收器中，最终收集量为1.8–2.2 mL。完成后用灯帽熄灭酒精灯，松手并撤离，等待余流停止。保持装置与接收器原位，避免过量收集或烧干。注意停止加热后，仍可能有冷凝液流入接收器。

代码使用上述指令的英文对应版本。这里的“完成后”指收尾操作；1.8–2.2 mL是余流结束后的最终收集量，不是要求等到该体积再开始盖灯。

默认任务使用固定接收器。装置起始已预热并开始冷凝，冷却回路已连接；机械臂观察接收液位与滴液，夹取隔热灯帽柄，将中空灯帽盖到酒精灯灯口，松夹并撤离，等待管内余液排尽。酒精灯与接收器保持原位，不需要中途更换杯子。温度计显示蒸汽温度，不直接表示已收集体积。

## 时间因素与判定

盖帽动作期间仍会产生冷凝液；停止加热后，热惯性和有限管内存液仍会增加收集量。因此必须提前盖灭，不能等到目标上限才开始操作。当前为工程化热量与冷凝模型，画面颜色用于增强液量线索，不据此推断真实馏分组成。

成功要求同时满足：

- 实际接收量为 **1.8–2.2 mL**，实际入液流量持续不超过 **0.001 mL/s**，最近 **0.7 秒**液量极差不超过 **0.001 mL**；锅内保留至少20 mL液体。预计余液不参与成功门槛。
- 灯帽直立覆盖灯口并发生真实接触，火焰已熄灭；灯体对灯帽提供向上承托，不能用“靠近火焰”或手持续压住代替。
- 灯帽已松手，线速度低于0.03 m/s、角速度低于0.30 rad/s；机器人接触力低于0.03 N，灯体向上承托力大于0.05 N。不再要求机械臂与抓取点保持0.10 m距离。
- 上述条件连续保持 **0.7秒**。默认整局上限 **180秒**。

收集量超过2.2 mL即过量失败；盖帽过早可能收集不足，未正确落座、未松手、尾流未结束或未撤离时不能成功。持续加热造成锅内余量不足也会失败。

## 资产与操作

| 实例 | 角色 | 操作或观察重点 |
|---|---|---|
| `apparatus` | 固定蒸馏装置与接收器 | 温度显示、滴液、接收液位及刻度 |
| `lamp` | 固定酒精灯 | 灯口配合、燃烧与灭火状态 |
| `snuffer` | 可抓取中空灯帽 | 夹取隔热柄，盖灯后松手与撤离 |
| `cap_pad` | 灯帽初始承托 | 提供初始稳定摆放位置 |

默认配置：`rbench/task/config/L-DISTILL-01/task.yaml`。工厂入口仍为 `rbench.task.tasks.l_distill_01:Task`，通过 `distillation_shutdown: true` 分派到 `DistillationShutdownTask`；反应、接收器几何与火焰显示分别位于 `distillation_shutdown_model.py`、`distillation_receiver_geometry.py` 和相关visuals模块。

## 配置入口与历史变体

```bash
python -m rbench run --task L-DISTILL-01 --seed 0 --check-config
python -m rbench run --task L-DISTILL-01 --seed 0 --mode offline --expert --output outputs/l-distill-01-seed0
```

运行与录像依赖[环境和资产](../quickstart.md)及[相机与录制配置](../configuration/capture.md)。离线专家在规划期间暂停仿真，其视频不代表VLA或实时推理成绩。

`random` 使用当前默认任务的随机设置。旧“先接前馏分、切换产品杯、尾馏前移开”的流程仅为 **`legacy` 变体**；其10 mL、80%纯度等旧规则不适用于默认盖灯任务。

默认装置随 seed 在桌面 X、Y 方向分别作最多±2 cm的小幅整体平移。蒸馏装置、酒精灯、灯帽及灯帽承托同步移动，相对位置、朝向和高度保持不变；桌子、机械臂和相机不移动。采样偏移记录在 `assembly_translation_xy_m`，相同 seed 可复现。专家的绝对路径点和失败重试坐标随装置偏移，盖帽接触判定仍使用实际姿态与接触力；反应、液量与成功阈值不变。历史采集文件及显式旧配置不回写。

默认任务使用 `task10_clear_receiver_scale/v1` 的专用仪器覆盖层，将下方蓝色冷却软管中段改为从接收器读数区上方绕行。原冷凝器与冷却机的两个接点、软管直径、材质和真实碰撞保留；不移动接收器或刻度，不修改共享仪器源模型。该走线随整套装置平移，原主相机不变。几何回归检查两端与各管节连续，并检查±2 cm随机范围四角的2 mL读数区不被该软管投影覆盖。

该走线已在默认实验室场景完成 seed 2 的完整物理运行：98.325秒成功，最终收集1.848785843 mL，灯帽真实接触盖灭、松手撤离及尾流稳定均通过。seed 4另有原主相机初始化画面检查，确认另一随机位置的刻度可见；它不是完整成功轨迹。证据目录为 `outputs/distillation-mark-visibility-20261113/`；6项软管几何与可见性测试通过，不代表所有seed均已完成运行。

默认实验室背景使用 `assets/scenes/distillation_shutdown/v2` 的专用场景绑定。该薄USD层保留原私有工作台、机器人底座和照明，将原有碰撞地板引用到房间加载器要求的路径，并停用旧房间外壳，避免两份地板重叠；不替换已经审阅的工作台外观。实验室背景仍需按[房间资产说明](../development/room-backgrounds.md#下载布局并预览)安装独立场景包。

```bash
python -m rbench run --task L-DISTILL-01 --variant legacy --seed 0 --check-config
```

仓库保留 `task_shutdown.yaml`、`task_legacy.yaml` 及五个 `task_attributes_shape_*.yaml` 配置入口。PR #78 的属性选择工具、矩阵检查和交付清单在本次整合中补齐；属性资产须按下节单独安装。375 个组合的配置、元数据和资产验证，不等于375次完整物理运行。

## 验证情况与已知限制

本次合并保留默认盖灯实现及已有模型、接收器、视觉、支承回归测试。当前默认任务已有 PR #90 整合后的200 Hz真实运行：seed 0在100.695秒、20139步成功，最终接收1.898827935 mL；证据位于 `outputs/pr90-integration-20261105/native/L-DISTILL-01-seed0-full-r1`。本次复用该运行的默认任务代码与资产，没有把它称为新的重跑。另五种外形的历史成功证据使用500 Hz，只适用于各自记录版本；不表示当前375个组合全跑，也不把旧换杯任务的十种子成绩计入默认盖灯任务。


## 完整属性资产补丁安装

以下流程用于完整源码 checkout。先按[资产下载说明](../assets/storage.md)安装HF资产，或复用完整的本地资产库；无需从Git恢复资产。默认任务需要 `assets/scenes/distillation_shutdown/v1/library/scenes/rust_pickling/bench/v3/asset.json`。若本地资产库缺少该文件，启动默认任务前也须安装下列 V3 补丁。安装后先运行 `--check-config` 验证。

已发布的 [V3 资产补丁](https://github.com/huanming99/RBench/releases/tag/task43-distillation-redesign-20261102) 位于私有 fork，需要该仓库访问权限。压缩包112235853字节，SHA256为 `5ccc6cffbe88c6960875c54cd9d27cf549058131958af97bca3a790571d7eb71`；含3359个资产文件、375个可选规范组合，以及4个私有场景绑定。继承资产许可证及来源记录一并保留。

从项目根目录执行（Python 3.11及以上）：

```bash
mkdir -p /tmp/rbench-distillation-v3-download
gh release download task43-distillation-redesign-20261102 \
  --repo huanming99/RBench \
  --pattern distillation-375-canonical-assets-runtime-patch-v3-20261102.zip \
  --dir /tmp/rbench-distillation-v3-download
python - <<'PYVERIFY'
from pathlib import Path
import hashlib
p = Path('/tmp/rbench-distillation-v3-download/distillation-375-canonical-assets-runtime-patch-v3-20261102.zip')
assert p.stat().st_size == 112235853
assert hashlib.sha256(p.read_bytes()).hexdigest() == '5ccc6cffbe88c6960875c54cd9d27cf549058131958af97bca3a790571d7eb71'
PYVERIFY
python -m zipfile -e \
  /tmp/rbench-distillation-v3-download/distillation-375-canonical-assets-runtime-patch-v3-20261102.zip \
  /tmp/rbench-distillation-v3-extracted
python /tmp/rbench-distillation-v3-extracted/patch/merge_assets_patch.py \
  --source /tmp/rbench-distillation-v3-extracted --target .
python /tmp/rbench-distillation-v3-extracted/patch/merge_assets_patch.py \
  --source /tmp/rbench-distillation-v3-extracted --target . --apply
python scripts/prepare/install_background_clutter_assets.py \
  --manifest rbench/task/config/shared/distillation_attributes_delivery.json
python scripts/prepare/install_background_clutter_assets.py \
  --manifest rbench/task/config/shared/distillation_attributes_delivery.json --apply
```

第一步合并器逐文件验证3359个SHA256和大小，只补缺失文件；已有同字节文件保留，已有不同字节文件会在复制前拒绝。本流程不启用任务目录覆盖选项。第二步复用仓库的安全安装工具，按新清单检查全部文件并只增加缺少的注册；已有不同绑定拒绝，原registry有备份且原子替换，无关注册不变。重复执行是幂等的；遇冲突应检查实际基包版本，不要删掉现存文件来绕过检查。

原V3 ZIP还包含说明与安装脚本，因此不能直接作为这个严格工具的 `--supplement`（仅允许清单内的 `assets/` 文件）。不要把历史registry整体覆盖到当前基包。完整清单位于 `rbench/task/config/shared/distillation_attributes_delivery.json`；其检查范围是资产交付和注册，不是新的GPU运行成绩。


## 选择属性组合

安装上述可选资产补丁后，从仓库根目录运行：

```bash
python -m scripts.build_assets.select_distillation_attributes \
  --family lamp --design octagonal --texture grain --color sage \
  --output /tmp/distill-demo.yaml
python -m rbench run --config /tmp/distill-demo.yaml --seed 0 --check-config
```

默认读取当前 `task.yaml`，保留200 Hz运行时、36000步预算、主相机和杂物规则，只替换指定资产组合。工具同时重定位资源与嵌套变体路径；已有输出文件不会被覆盖。

可用 `--source /tmp/distill-demo.yaml` 连续选择另一家族，写入新的 `--output` 文件。例如第二次改 `--family snuffer`，第三次改 `--family assembly`；外形、纹理和颜色名称以安装后的 `assets/catalog/warehouse/distillation_attributes.yaml` 为准。这样会保留前一步已经选择的其它家族。工具是源码checkout中的离线辅助命令，不由任务启动自动执行。

[验证元数据](../_static/distillation-validation.json) 将当前200 Hz继承证据和2026-11-02的历史500 Hz记录分开；历史SHA、运行值及人工审阅状态不改写。

### 私有工作台前提条件

v2 的房间绑定层引用了 `assets/scenes/distillation_shutdown/v1/library/scenes/rust_pickling/bench/v3/asset.usd`。固定的基底HF快照 `d004328ff575654138c4a1d69a2422c6807ee3b6` 并未包含这个私有捆绑包。在进行实际执行之前，需要安装原始的蒸馏工作站及其相关依赖项；仅仅下载实验室房间是不够的。不要用无关的工作站来替换以使资产验证通过。目标脚本 `test_distillation_workcell_binding.py` 在安装后会检查实际源几何形状和地板碰撞。
