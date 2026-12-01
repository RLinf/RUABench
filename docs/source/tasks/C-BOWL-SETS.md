# C-BOWL-SETS：餐具分类套叠与移动托盘交付

配置标识：`C-BOWL-SETS`，当前编号 task 41。本轮审核基线为 PR #145 的 `a94647038d0359aea7232d2b97ddf38117da8622`；下文描述候选修改后的条件。

## 场景与任务目标

传送带上有两种颜色的大小碗、匹配的移动托盘及干扰物。机器人需要将同色大小碗套叠，并把每套碗放到匹配的托盘上。

可先在桌面套叠再整套搬运，也可先放大碗再放小碗；不固定颜色顺序、抓取次数或专家暂存路线。

## 原生子任务与计分

| 每种颜色的子任务 | 分数 | 当前状态条件 |
| --- | ---: | --- |
| 大碗位于匹配托盘 | 20 | 大碗松手、倾角小于45°，碗足中心位于配置的盘内多边形，具有向上承重及盘底/内壁接触，相对稳定。 |
| 小碗在大碗内套叠，且整套位于匹配托盘 | 25 | 小碗松手，同色大碗的向上法向支撑读数超过0.02 N，并大于其余已报告向上法向分量之和；大小碗轴夹角小于45°，根位置符合套叠范围；整套盘上承托及接触合格。 |
| 两套同时完成输送端共同终态 | 额外10 | 两套同时由传送带上的对应托盘承托、稳定0.5秒，整项成功。 |

两种颜色的四项当前状态分共90分。整项失败时保留当时有效部分分。把套叠碗仅放在桌上没有盘上分；单个条件失效时相应当前分数会下降，恢复后重新获得，不是历史累计奖励。整项结束后结果冻结，reset开始新的回合。

盘内多边形覆盖盘底与倾斜内壁，中心线跨度约218×236 mm；不缩回旧平底矩形。允许大碗沿倾斜内壁承托，不要求碗口全部投影都落在盘底矩形内。大碗承托阈值仍为其所承重量的30%；小碗承托采用已报告法向支撑来源的优势判据。本版传感器未包含完整摩擦力，不把法向Z读数除以重力当作真实承重份额；验证范围见本轮审核报告。

## 具体边界

- 小碗相对大碗的局部高度为 `0 < z <= 2 * 大碗half_height`，归一化水平半径 `hypot(x/rx, y/ry) < 1`。这是一组现有几何近似，不能据此宣称所有真实碗沿搭放均已验证。
- 大碗倾角及大小碗轴夹角须严格小于45°，托盘朝上余弦至少0.98。
- 各轴相对线速度小于0.04 m/s，角速度差小于0.2 rad/s；小碗也须相对托盘稳定。
- 已解算的外部接触会使相关盘上条件当前失效，并重置两套共同稳定计时；本轮保留此机制，未把一帧失效自动归为作弊。
- 任意目标碗低于 `z=0.65 m`、任意托盘 `y>0.65 m` 或超时会失败。失败分支优先于同一帧成功；超时界限与出货阈值沿用本任务配置和原生实现。

## 随机化与初始化

四碗来料顺序、两托盘顺序、带上X/Y位置及碗的轻微偏航随episode seed采样。颜色和大小保留其任务身份含义，现有四个碗资产不做任意跨外形替换。干扰物从已有官方资产池抽取11–12件，其中6–7件在近处，至少四类，包含带上混合来料；专家暂存区留空。

本轮候选在既有托盘采样带内增加包络间距约束：前一个物体队列尾部与后一个托盘前沿至少相隔10 mm，后续托盘同样检查。原采样带完全无可行位置时明确报配置错误。该检查是保守包络检查，不等价于完整碰撞/规划可达性证明。

共享工位支持warehouse、home和laboratory手动选房间，外观采用已有材质池；具体初始化抽样数量、seed复现和房间一致性以审核记录为准。

## 运行及验证界限

配置：`rbench/task/config/C-BOWL-SETS/task.yaml`；实现：`rbench/task/tasks/bowl_sets.py`；语言：同目录 `language.yaml`。英文description采用简短的工作区说明加机器人目标；十条instruction仅描述同色套叠和匹配托盘，使用连词或逗号连接动作，句号结尾。

```bash
python -m rbench run --task C-BOWL-SETS --scene warehouse --seed 0 --check-config
```

外置托盘使用PR #145固定的HF资产提交 `7a43637638db69556e04f572d39be21b183601df`，四个文件已下载并记录SHA-256；其他原资产继续来自既有授权缓存。

本轮新增原生受控状态压力测试、初始化抽样与原资产短时沉降脚本。构造接触力的CPU反例、真实引擎状态、录像、完整专家回合分开登记。未执行的新专家回合、全部资产款式可解性与实时策略性能不登记为通过。完整范围见本轮审核报告与原始JSON/XML记录。

法向力字段含义参照本机IsaacLab接触传感器源码及[相应版本官方文档](https://isaac-sim.github.io/IsaacLab/v2.3.2/source/api/lab/isaaclab.sensors.html)。该相对判据仍是观测代理，未证明所有摩擦支撑/多接触情形的实际承重分配。

## Public scoring interface

`check_subtasks(state)` exposes the same native delivered, nested and bottom-placement checks plus joint completion. `verify(state, checked)` and `calculate_score(subtasks, status)` consume those checks without repeating geometry or advancing the shared stability timer. Native `evaluate` remains authoritative; the public interface preserves its current-state partial credit and terminal result.
