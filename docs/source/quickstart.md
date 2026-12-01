# 快速上手

本页只负责安装完成后的首次运行。先完成[安装环境](installation.md)和[下载资产](assets/storage.md)。以下命令从已有仓库根目录执行，无需再次克隆或重复安装依赖。

## 1. 检查配置

先激活安装页的软件检查环境（包含 USD 检查依赖），再执行：

```bash
source .venv-check/bin/activate
```

Windows 激活 `.venv-check/Scripts/Activate.ps1`；已有环境填入实际路径。

```bash
python -m rbench list --json
python -m rbench run --task C-TR-01 --check-config
```

第一条确认任务发现，第二条解析配置，不启动 Isaac、不生成录像。需要保存解析结果时，指定一个新目录：

```bash
python -m rbench run --task C-TR-01 --resolve-only --output outputs/c_tr_01_preview
```

配置检查通过后应切换 Isaac 环境，不能在软件检查环境直接启动仿真。配置检查不能证明 USD 引用全部可加载或抓取成功。`resolved.yaml` 与 `resolved_config.json` 用于查看，不是重启输入。可选的本地资产检查见[资产存储](assets/storage.md)。

## 2. 运行一个离线专家回合

C-TR-01 启动前需要读取 USD 标注，本分支由独立进程完成这一步，避免提前加载主进程的 SDK。复用旧环境时如有 `pxr` 或 CUDA 库错误，按 {ref}`isaac-import-repair` 处理，不在 Isaac 环境混装独立 `usd-core`。配置检查通过仍不能代替完整回合验证。

切换到 Isaac 环境，并指定独立规划环境的解释器。Linux：

```bash
source .venv-isaac/bin/activate
python -m rbench run --task C-TR-01 --seed 0 --mode offline --expert --device cpu --camera --planner-python .venv-planner/bin/python --planner-cache outputs/planner_cache --output outputs/c_tr_01_seed0
```

Windows PowerShell：

```powershell
.venv-isaac/Scripts/Activate.ps1
python -m rbench run --task C-TR-01 --seed 0 --mode offline --expert --device cpu --camera --planner-python .venv-planner/Scripts/python.exe --planner-cache C:/Users/Public/RBenchPlannerCache --output outputs/c_tr_01_seed0
```

`.venv-*` 是示例目录，已有服务器环境请填入实际路径。输出目录必须不存在或为空。CPU 选择物理设备；RTX 渲染和 cuRobo 仍使用 GPU。离线模式在规划等待期间暂停仿真，不能用于证明实时运行能力。

当前公共配置是物理 200 Hz、关节目标更新 200 Hz、动作控制 20 Hz，双路 RGB 为 640×480、20 Hz，默认关闭深度。任务、变体和 CLI 可以覆盖这些值，请检查最终配置。机位、深度与录制选项见[相机配置](configuration/capture.md)。

## 3. 查看结果与录像

| 输出文件 | 内容 |
| --- | --- |
| `resolved.yaml`、`resolved_config.json` | 最终配置、来源和专家步骤 |
| `events.jsonl` | 初始状态、目标、反馈、任务状态、结果及错误 |
| `frames.jsonl` | 帧编号、仿真采集时间和显示文字 |
| `review.mp4` 及其他机位录像 | RGB 检查视频；各视角具体输出见[相机配置](configuration/capture.md) |
| `result.json` | 有效性、任务结果、判分原因、设备、布局及统计 |
| `failure.txt`、`cleanup_failure.txt` | 发生执行或清理异常时保存的错误 |

成功需要 `valid=true`、`outcome=success`，并核对实际抓取、释放和放置。专家结束、存在 MP4 或退出码为 0，都不能单独证明任务成功。

```mermaid
flowchart LR
    A[安装环境] --> B[下载固定版本资产]
    B --> C[检查配置]
    C --> D[运行离线专家]
    D --> E[检查结果和双路录像]
```

本入口已在新建的 Linux Isaac／planner 环境中跑通 C-TR-01 seed 0：`valid=true`、`outcome=success`，仿真 57.52 秒，双路录像均完整解码。使用已有资产总库，不包含 HF 下载、全任务或实时验收，详见[干净环境验证记录](installation.md#linux-干净环境验证记录2026-11-14)。

遇到启动、CUDA 或资产问题，见[排查说明](troubleshooting.md)。首次回合正常后，再按[HDF5 采集说明](development/expert-hdf5.md)配置正式数据采集。
