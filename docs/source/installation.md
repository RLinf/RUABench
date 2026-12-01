# 安装

项目要求 Python 3.11。除另有说明，命令均从源码仓库根目录执行。本页只安装软件；完成后继续[下载资产](assets/storage.md)，再按[快速上手](quickstart.md)运行，不必重复克隆和安装。

## 先确定要准备哪些环境

| 环境 | 用途 | 安装内容 | 注意事项 |
| --- | --- | --- | --- |
| `.venv-isaac` | 仿真与相机 | Isaac Sim、Isaac Lab、RBench；采集时加 `dataset` 扩展 | 不安装独立 `usd-core` |
| `.venv-planner` | 专家运动规划 | 固定版本 cuRobo、PyTorch 和 CUDA 组件 | 与 Isaac 环境分开 |
| `.venv-check`，可选 | 单元测试、配置与 USD 检查 | RBench 的 `dev,usd` 扩展 | 不用于启动仿真 |
| `.venv-assets`，可选 | 私有资产下载 | HF 客户端，见[资产下载](assets/storage.md) | 不放入 SDK 环境 |
| 文档环境，可选 | 构建本站 | `docs` 扩展，见[文档维护](documentation.md) | 不需要 Isaac 或任务资产 |

运行专家回合需要前两个运行环境；其余是按用途选择的工具环境，不是额外的仿真进程。环境名和位置只是示例，已有匹配环境可复用。先核对实际解释器和 editable 源码路径，不要在正在采集的环境中直接升级。

如果复用或迁移过旧环境，出现 `libcudnn.so.9`、`pxr` 等错误，先看 {ref}`isaac-import-repair`。完整修复命令只在该处维护，正常新安装无需重复执行。

## 1. 获取代码

首次使用建议浅克隆，避免下载历史提交中已取消跟踪的资产：

```bash
git clone --depth 1 --branch feat/Isaac https://github.com/Elessar123/RBench.git
cd RBench
```

核验尚未合并的 PR 时，将上方 `--branch feat/Isaac` 改为该 PR 的头分支，并使用对应 fork 地址；执行 `git rev-parse HEAD` 记录实际提交。不要把目标分支的旧源码与 PR 文档混用。

已有源码目录无需再克隆。当前支持源码与 editable 安装；代码 wheel 不包含外部资产，也不提供脱离源码目录的独立任务运行。

## 2. 准备 Isaac 环境

| 依赖 | 固定基线与用途 |
| --- | --- |
| Isaac Sim | 5.1.0：应用、PhysX、RTX |
| Isaac Lab | Git tag v2.3.2：机器人、传感器、`SimulationCfg` |
| PyTorch / torchvision | 2.7.0 / 0.22.0，CUDA 12.8 轮子 |
| cuRobo | V2 API，放入下一节的独立规划环境 |

Linux：

```bash
python3.11 -m venv .venv-isaac
source .venv-isaac/bin/activate
```

Windows PowerShell：

```powershell
py -3.11 -m venv .venv-isaac
.venv-isaac/Scripts/Activate.ps1
```

激活后安装：

```bash
python -m pip install --upgrade pip
python -m pip install "isaacsim[all,extscache]==5.1.0" --extra-index-url https://pypi.nvidia.com
python -m pip install torch==2.7.0+cu128 torchvision==0.22.0+cu128 --index-url https://download.pytorch.org/whl/cu128
git clone --branch v2.3.2 --depth 1 https://github.com/isaac-sim/IsaacLab.git ../IsaacLab
```

必须保留版本号中的 `+cu128`。Isaac Sim 可能先安装 `2.7.0+cu126`；仅写 `torch==2.7.0` 时，即使指定 cu128 下载源，pip 仍可能把已装的 cu126 判为满足要求而不替换。安装后应检查 `torch.__version__` 为 `2.7.0+cu128`、`torch.version.cuda` 为 `12.8`，不能只看 pip 退出码。

安装 Isaac Lab 前限制隔离构建工具。`flatdict==4.0.1` 使用 `pkg_resources`，新版 setuptools 移除该模块后可能导致核心安装失败。Linux：

```bash
printf 'setuptools<81\n' > /tmp/rbench-build-constraints.txt
export PIP_BUILD_CONSTRAINT=/tmp/rbench-build-constraints.txt
export UV_BUILD_CONSTRAINT=/tmp/rbench-build-constraints.txt
```

Windows PowerShell：

```powershell
$constraintFile = Join-Path $env:TEMP "rbench-build-constraints.txt"
Set-Content -Path $constraintFile -Value "setuptools<81" -Encoding ascii
$env:PIP_BUILD_CONSTRAINT = $constraintFile
$env:UV_BUILD_CONSTRAINT = $constraintFile
```

约束仅作用于构建工具，不改变固定的 Lab 源码。在 `../IsaacLab` 目录，Linux 执行 `./isaaclab.sh -i none`，Windows 执行 `isaaclab.bat -i none`。然后回到 RBench 根目录安装运行依赖：

```bash
python -m pip install -e .
```

采集 HDF5 时另外执行 `python -m pip install -e '.[dataset]'`。普通运行不要求 `dev` 扩展；Isaac 自带 USD，不要在此环境安装 `usd`、`open-assets` 扩展或独立 `usd-core`。首次启动还需要 NVIDIA 许可接受和扩展准备，见[上游安装说明](https://isaac-sim.github.io/IsaacLab/v2.3.0/source/setup/installation/pip_installation.html)。

### 在 Isaac 环境核对辅助依赖

继续在当前 Isaac 环境执行，完成后再创建下一节的 planner 环境。Sim 5.1 / Lab 2.3.2 组合此前采用的辅助依赖为：

```bash
python -m pip install "packaging==23.0" "psutil==5.9.8" "pytest==8.4.2" "ipython==8.39.0" "wheel==0.45.1" "build==1.2.2.post1" "fastapi==0.121.3" "starlette==0.49.1"
python -m pip check
```

此组合保留一项已知上游声明冲突：Sim 的 `isaacsim-kernel` 固定 FastAPI 0.115.7（要求 Starlette <0.46），Lab 固定 Starlette 0.49.1；上方选择兼容后者的 FastAPI 0.121.3，因此不满足 Sim 的 FastAPI 固定版本。必须明确记录，不能修改元数据隐藏冲突。当前本地仿真和独立规划不启动 FastAPI 服务；使用 Isaac Web 服务需额外验证。其他冲突应解决后再验收；planner 环境应无依赖冲突。

### 核对真正使用的 SDK 与 GPU

```bash
python -c "import importlib.metadata as m; d=m.distribution('isaaclab'); print(d.version); print(d.read_text('direct_url.json'))"
git -C ../IsaacLab rev-parse HEAD
git -C ../IsaacLab rev-parse 'v2.3.2^{commit}'
python -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available()); torch.zeros(1, device='cuda:0'); torch.cuda.synchronize()"
```

editable URL 应指向本次源码，两条 Git commit 输出应一致。Git tag 与 Python 包元数据版本可能不同，不能只根据环境名或 Isaac Sim 版本判断 Lab 已更新。GPU 检查必须实际分配并同步，不能只看 `is_available()`。

若报告 `libcudnn.so` 等动态库缺失，按 {ref}`isaac-import-repair` 区分依赖缺失与共享目录的搜索路径问题，不照抄其他机器的绝对路径。

如果核心 Lab 安装失败，上游脚本仍可能继续安装其他扩展。不要用最后一行或退出码代替核心核验。已安装 `uv` 时，可在 Linux 的 Isaac 环境重试核心：

```bash
uv pip install --python "$VIRTUAL_ENV/bin/python" --build-constraint /tmp/rbench-build-constraints.txt -e ../IsaacLab/source/isaaclab
python -c "import importlib.metadata as m; print(m.version('isaaclab'))"
```

旧 Lab 提交 `3c6e67b`（包元数据 `0.47.2`）缺少 `RigidObject.instantaneous_wrench_composer`；官方 v2.3.2 提供该接口。公共外力适配会回退到 `set_external_force_and_torque` 并按步重建外力，但不代表所有旧 SDK API 均受支持。新环境仍按上表版本准备。

## 3. 准备独立规划环境

退出前一环境后，Linux 执行：

```bash
deactivate
python3.11 -m venv .venv-planner
source .venv-planner/bin/activate
```

Windows 使用 `py -3.11 -m venv .venv-planner`，再激活 `.venv-planner/Scripts/Activate.ps1`。

RBench 不自动安装 cuRobo。当前导入 `curobo.motion_planner.MotionPlanner`、`MotionPlannerCfg` 与 `curobo.runtime`，旧 v0.7.8 的 `MotionGen` 不能满足要求。固定源码，不跟随变化中的 main：

```bash
python -m pip install --upgrade pip
python -m pip install torch==2.7.0+cu128 --index-url https://download.pytorch.org/whl/cu128
python -m pip install "cuda-core[cu12]==1.2.1" "cuda-toolkit[nvcc]==12.9.2.0" "nvidia-cuda-nvrtc-cu12==12.8.61"
git clone https://github.com/NVlabs/curobo.git ../curobo
git -C ../curobo checkout 78fd485fa82d9b9a063fb4985e371814587e666a
python -m pip install "../curobo[cu12]"
python -c "import torch; from curobo.motion_planner import MotionPlanner, MotionPlannerCfg; import curobo.runtime; print(torch.__version__, torch.version.cuda, torch.cuda.is_available()); torch.zeros(1, device='cuda:0'); torch.cuda.synchronize()"
```

检查应输出版本和 `True`，且分配与同步成功。NVRTC 保持 PyTorch 要求的 12.8.61；不要用 `cuda-toolkit[nvrtc]==12.9.2.0` 覆盖它。NVCC 编译组件保持 12.9.2.0。依赖依据见固定 cuRobo 的[配置](https://github.com/NVlabs/curobo/blob/78fd485fa82d9b9a063fb4985e371814587e666a/pyproject.toml)与[安装说明](https://github.com/NVlabs/curobo/blob/78fd485fa82d9b9a063fb4985e371814587e666a/docs/getting-started/installation.rst)。

运行 RBench 时，将此解释器传给 `--planner-python`。规划缓存路径需要可写且不含中文。首次规划会编译内核；导入和 GPU 分配通过还不代表完整碰撞规划成功。

### 检查 Warp 与依赖冲突

在 Isaac 与 planner 两个环境中分别执行：

```bash
python -c "import warp as wp; wp.init(); assert wp.is_cuda_available(); wp.zeros(1, device='cuda:0'); wp.synchronize()"
python -m pip check
```

PyTorch 可以访问 GPU，不代表 Warp 同样正常。Warp 1.18 的默认 PyPI 轮子使用 CUDA 13；只支持 CUDA 12 的驱动需使用官方 `+cu12` 轮子。以下仅适用于 Linux x86_64：

```bash
python -m pip install "https://github.com/NVIDIA/warp/releases/download/v1.18.0/warp_lang-1.18.0%2Bcu12-py3-none-manylinux_2_28_x86_64.whl"
```

参考 [Warp 兼容说明](https://nvidia.github.io/warp/v1.18/user_guide/compatibility.html)，更换后重新执行分配检查；Windows 需选择对应受支持的包。

(renderer-preparation)=
## 4. 按需准备 Linux HIGH 渲染层

仅在运行入口请求 HIGH 优先级时需要这一层。`scripts.install_runtime` 为**当前 Linux 环境**安装项目运行依赖并编译 HIGH 层，不安装 Python、Isaac、cuRobo、驱动或资产，不是完整安装入口。

需要 `uv`、支持 C++17 的 `c++` 或 `g++`，以及包源与 GitHub codeload 访问。缺少 `uv` 时可在目标环境执行 `python -m pip install uv`。激活 Isaac 环境后运行：

```bash
source .venv-isaac/bin/activate
python -m scripts.install_runtime
```

脚本没有 CLI 参数，执行 `--help` 也会真正安装，不要用它探测帮助。脚本约束已有非 editable 包版本后安装 RBench，并检查基础导入；约束冲突必须报错，不能随意覆盖 SDK 依赖。

脚本下载 Vulkan-Headers v1.3.239、编译并检查动态库符号，输出到当前解释器环境：

```text
<sys.prefix>/share/rbench/install.log
<sys.prefix>/share/rbench/vulkan/librbench_queue_priority.so
<sys.prefix>/share/rbench/vulkan/implicit_layer.d/VK_LAYER_RBENCH_queue_priority.json
```

构建成功不代表驱动接受 HIGH，也不代表任务或实时性能通过。保留非零退出状态并检查日志。该入口不支持 Windows，不能由手动 SDK 安装步骤推断 Windows HIGH 可用。

## 可选开发检查

需要软件测试或独立 USD 检查时，Linux 创建并激活 Python 3.11 的 `.venv-check`：

```bash
python3.11 -m venv .venv-check
source .venv-check/bin/activate
python -m pip install -e '.[dev,usd]'
```

Windows 用 `py -3.11 -m venv .venv-check` 创建，再激活 `.venv-check/Scripts/Activate.ps1`。

它不用于原生仿真。切换不同工具环境前先 `deactivate`。HF 客户端安装集中在[资产下载](assets/storage.md)，文档依赖集中在[文档维护](documentation.md)。

## 继续运行

下载匹配的[资产](assets/storage.md)，切回 Isaac 环境，执行[快速上手](quickstart.md)。机器人入口在 `assets/models/robots/panda/v1/`，还需要任务与场景 USD、HDR 及全部相对引用。

环境、缓存、`TMPDIR`、资产和录像均应使用空间充足的磁盘。安装依赖、配置解析、GPU 初始化和完整任务回合是分别验证的步骤；应报告实际完成的层次。启动失败见[排查说明](troubleshooting.md)。

## Linux 干净环境验证记录（2026-11-14）

在已有 NVIDIA 驱动和系统图形库的 Ubuntu 22.04 x86_64 服务器上，新建独立源码目录、Isaac 与 planner 虚拟环境，从安装包和固定源码安装，没有复制旧环境的 Python 包。Python 3.11.13；Isaac Sim 5.1.0；Lab tag v2.3.2（源码提交 `37ddf626`，包版本 0.54.2）；两环境均为 PyTorch 2.7.0+cu128；cuRobo 固定提交 `78fd485f`。本机使用的 Warp 1.19.0 已通过 GPU 内核编译、执行和读回检查。

源码使用 PR #120 的 `c68a696`，随后仅修正文档中的 CUDA 轮子指定方式；任务与运行代码未改变。资产按[已有总库复用说明](assets/storage.md)挂载，保留分支跟踪的资产；本次没有验证私有 HF 下载，也不是全新操作系统验收。

| 验证项 | 结果 |
| --- | --- |
| SDK、Lab 与独立规划环境 | 新安装完成，解释器、模块路径和固定源码已核对；无旧环境包路径。 |
| CUDA 轮子 | 原来的仅版本号命令误保留 cu126；显式指定 `+cu128` 后，实际 CUDA 为 12.8，并支持此 GPU 的 sm_120。 |
| 配置与 HIGH 启动层 | C-TR-01 seed 0 配置检查通过；新环境编译并安装 HIGH 层。 |
| 完整离线专家回合 | 使用[快速上手](quickstart.md)的官方入口，C-TR-01 seed 0 得到 `valid=true`、`outcome=success`、`reason=delivered`，仿真 57.52 秒，退出码 0。 |
| 双路 RGB 录像 | 主视角与腕部各 1151 帧，640×480、20 fps，均完整解码，并抽帧核对画面。 |

该回合由运行器记录的墙钟时间为 205.03 秒，含初始化与退出的进程总耗时为 389.22 秒；首次运行包含 SDK、材质和规划内核准备。offline 会在规划等待时暂停仿真，这些耗时不用于证明实时运行能力。

planner 的 `pip check` 通过；Isaac 环境仍有上文已说明的 FastAPI 固定版本冲突，未修改元数据隐藏它。该结果验证本机上的一个完整本地仿真回合，不覆盖 Isaac Web 服务、Windows、全部任务、所有 seed 或实时性能。原环境及原资产库保留。
