> [文档首页](../README.md) · [使用指南](README.md) · [在线网页版 ↗](https://ruabench.github.io/docs/zh/interactive-console.html) · [English](../../en/usage/interactive-console.md)

# 仿真操控台

仿真操控台支持 Skydive。请在 Linux 主机上运行仿真，然后在本机或另一台 Linux、macOS 或 Windows 电脑上用浏览器打开操控台。

<a id="install"></a>
## 环境安装

在 Linux 主机上使用包含 `scripts/skydive/` 的 [RUABench](https://github.com/RLinf/RUABench/tree/1dec5a91e447f012cf9772216675380ac7c92042) 代码，在仓库根目录运行下面的命令。如果已经按[安装指南](installation.md#installation-simulator)装好 Isaac Sim 并[下载了场景资产](installation.md#installation-download-the-assets)，可以跳过第一行和最后一行。

```bash
bash scripts/install.sh isaac
bash scripts/install.sh planner
export PATH="$HOME/.local/bin:$HOME/.cargo/bin:$PATH"
uv pip install --python .venv-isaac/bin/python Pillow av==16.1.0
bash scripts/download_assets.sh --dir ./assets
```

打开浏览器的电脑需要 Python 3.9 或更高版本；如果远程连接，还要装好 OpenSSH 客户端，并保持本地 RUABench 代码版本与仿真机一致。

<a id="connect"></a>
## 配置

<a id="connect-host"></a>
### 仿真机

首次使用时，在仓库根目录创建 `~/.config/ruabench/skydive.env`：

```bash
mkdir -p "$HOME/.config/ruabench"
cp -n scripts/skydive/remote-env.example.sh "$HOME/.config/ruabench/skydive.env"
chmod 600 "$HOME/.config/ruabench/skydive.env"
```

模板默认仓库放在 `~/RUABench`、资产放在 `~/RUABench/assets`；路径不同就把 `RUABENCH_PROJECT_ROOT` 改成仓库的绝对路径，资产单独存放时再把 `RUABENCH_USD_ASSETS` 指向包含 `scenes/` 和 `robots/` 的目录。

<a id="connect-client"></a>
### 远程操控端

直接在这台 Linux 仿真机上开浏览器，可以跳过这一步。远程使用时，先确认能通过 SSH 登录仿真机，再在 `scripts/skydive/` 下把 `settings.example.json` 复制为 `settings.json`，把 `host` 填成 SSH 别名、主机名或 IPv4 地址。`idle` 保持 `true`，打开页面后就能先选任务：

```json
{
  "host": "simulation-host",
  "idle": true
}
```

<a id="start"></a>
## 启动操控台

在运行浏览器的电脑上进入 `scripts/skydive/` 目录。如果就在 Linux 仿真机本机使用，加上 `--local` 启动，忽略 `settings.json` 里保存的 `host`：

```bash
./start.sh --local --idle
```

远程连接时按系统运行对应的脚本，都会读取同目录下的 `settings.json`：

| 操控端系统 | 启动方式 |
| --- | --- |
| **Linux** | 终端运行 `./start.sh` |
| **macOS** | 双击 `Start-Mac.command`，或在终端运行 `./Start-Mac.command` |
| **Windows** | 双击 `Start-Windows.cmd`，或在 PowerShell 运行 `.\Start-Windows.cmd` |

启动后会自动打开浏览器，默认地址为 `http://127.0.0.1:8765/`。请保持终端运行。

<a id="prompts"></a>
## Skydive 提示词

启动操控台无需提示词。以下两种方式任选其一。

<a id="automatic"></a>
### 自动测试

在回合开始前，将下面的提示词连同任务 ID、布局种子和时间档位发给 Codex，让它启动回合、把任务交给 Skydive 并收集评测结果。

```text
请用 Skydive 在 RUABench 中测一轮。你负责启动、交接、观察和归档。机械臂的所有动作都交给 Skydive，不能代操或补充解题步骤。

1. 在操作电脑上进入仓库的 scripts/skydive。按我的要求核对任务完整 ID、种子、档位、触觉设置和录屏要求。运行 python3 start.py --show-config 核对服务器和本机端口。缺少配置或权限时说明缺项。不得关闭 SSH 主机校验，密码和私钥不要写进提示词。
2. 先看终端给出的本机地址上是否已有操控台。已有回合时核对任务、种子、档位和回合编号。只接手我明确指定且尚未交给 Skydive 的回合。遇到不符、正在加载或状态不明时先核实，不重启、不重置。
3. 需要新回合时，先运行 python3 start.py --list-tasks 确认任务，再运行 python3 start.py --check --task TASK_ID --seed SEED --mode MODE。把大写占位符替换为本轮参数。预检和启动时按本轮要求加上 --tactile 或 --no-tactile。检查失败或没有空闲 GPU 时停止并报告。若本机服务尚未运行，在独立终端运行 python3 start.py --idle --open 并保持进程在线。已有空闲服务时直接使用。如指定了 --config 或 --remote-profile，每次运行 start.py 都沿用相同的参数。使用独立操控台包时，在 start.py 所在目录执行这些命令。
4. 为 Skydive 新建独立会话，选中本机操控台窗口，确认它能查看页面并操作键鼠。按要求提前开始录屏。如果界面显示英文，先点击 ZH 切换到中文。在“仿真会话”选定任务、档位、布局种子和感知方式，只点击一次“启动新回合”。已有指定回合时跳过启动。实时档加载完成后持续计时。
5. 双相机和状态就绪后，在同一目录运行 python3 -m app.prompt --lang zh。端口被覆盖时带上 --port 和实际端口。核对输出与当前任务和回合一致，把完整输出原样发给 Skydive 一次。不要把这段启动说明发给它。交接后保持操控台可见，不抢焦点。
6. 观察画面时刻、仿真时间和回执。遇到慢连接提示时分别检查 Skydive 的活动和操控台的状态。结果未知时不重复发送指令，不替它结束回合、换种子或补跑。记录异常并报告。
7. 回合结束后等待原生报告，在“操作记录”下载 JSON。核对 run.episode 和 run.report.episode_id。汇报任务、种子、档位、回合编号、操作数（actions 条数）、键盘操作数（source 为 keyboard）、valid、success、score、at_score 和异常。成绩只用本轮 run.report，缺失项留空。如果录了屏，请停止录制并核对文件和路径。保留记录和本机服务，停止操作。
```

<a id="manual"></a>
### 自己启动回合

点击顶栏的时间档位，选择任务，再点击**启动新回合**。等全局相机和腕部相机都有画面后，在 Skydive 中选中操控台窗口，把下面的提示词发给 Skydive。

```text
请操作当前打开的 RUABench 仿真操控台，完成本回合的任务。以页面顶部的任务原文为准。若文字显示不全，点“任务信息”查看完整目标后关闭弹窗。核对任务和回合编号，如与给定信息不符就停止。

观察全局和腕部画面以及实测位姿。实时模式持续计时，请立即操作，不用先复述计划。逐步模式会在指令之间停表。
点任务标题聚焦。键控关闭时按 K 开启。需要查键位时按 /，看完后关闭键位表。每次短按一个键，等执行回执再继续。按英文逗号键查询机械臂状态。失焦后先检查键控是否开启。
点画面可读取该点相对当前机械臂基座的坐标。按界面显示的步长和单位移动，也可使用右侧“快速移动”。双臂任务从顶栏选择左右臂，切换后核对腕部画面、重新取点并开启键控。键盘只控当前臂。需要同时操作时，在“双臂同步”中各选一个动作，点一次“同步执行”，核对两侧回执。两臂各用自己的基座坐标，避免轨迹交叉。
如果画面过期或动作结果未知，先停止操作，核对“操作记录”和当前状态。不要重复发送未确认的动作。无法确认时报告卡点。
只使用操控台可见控件。禁止重置、另开回合、访问后台或运行脚本。确认目标完成且回合仍在运行时，点“结束回合”并确认。回合结束或编号改变后立即停止，简短报告最后一条回执和页面结果。
```

---

← 上一篇：[策略接入](policy-integration.md) &nbsp;|&nbsp; 下一篇：[配置说明](configuration.md) →
