# 排查与已知限制

| 现象 | 检查顺序 |
|---|---|
| YAML 修改没生效 | 看 resolved.yaml → config_sources → 任务/变体/CLI 的更高优先级 |
| 找不到新任务 | 检查 catalogue.json 的 task_id/class、类和配置是否一致；确认使用当前源码或安装包 |
| 新物体没有预制变体 | 查最终 `usd_path`、资产清单和配方；按[资产指南](assets/import.md)准备真实候选，不猜测替代路径 |
| 模型尺寸与判分不同 | 查实际 USD 与 half_size/开口/支撑标注；不要只改标注 |
| 规划进程启动失败 | 查 planner-python、CUDA、cuRobo 导入、cache 可写及启动日志 |
| 规划返回起点过期 | 查 max_start_error_rad、实测 qpos 和规划等待；不自动降级直接执行 |
| 物体没抓住 | 查双指接触、夹爪实测开度、支撑和技能失败，而非只看阶段名称 |
| 视频没有状态字 | 查 task.video_labels、frames.jsonl labels；无标签帧显示仿真时间 |
| 相机姿态不一致 | 改 target_m 后清空 orientation_wxyz，检查上方向 |
| 任务成功但 result 无效 | 查运行滞后、事件/编码器关闭与清理日志 |
| 重跑输出被拒绝 | 用新的或空目录；不覆盖旧回合 |
| scene.kind=source 被拒绝 | 已停用；选择真实 warehouse、usd 或 description 配置 |

## 当前边界

- 只支持当前单 Panda，双臂和其他型号需接口与原生验证。
- 普通 CLI 的 `policy.kind` 仅支持 expert/none，`policy.delay_s` 只能为 0；并行源码另有 `source_factory` 策略接入，已有预设动作测试不能当作真实模型端到端验收。
- 单环境相机 capture 同步执行；并行路径使用独立渲染进程，已有特定负载的验证记录，范围见[运行配置](configuration/execution.md)。不能将局部结果推广到任意负载。
- 单环境 `RealtimeEnvironment` 是一次性入口；并行运行器另有环境与重置管理，不能用同一生命周期描述全部路径。
- 过程模型是简化方程，液体视觉不证明完整流体仿真。
- 跨 MuJoCo/Isaac 材质、曝光和色调映射未证明等效。
- 新默认 4K HDR 的配置与 USD 灯光绑定已检查，未做新的原生视频对照。

背景/HDR、曝光、材质粗糙度和抗锯齿分别影响画面。排查泛白要看运行设置和资产，不能仅凭更换 HDR 分辨率推断已解决。

## 透明器皿看似穿透不透明物体


使用OptiX降噪时检查运行库与权重是否匹配、日志是否报告 `Unable to load denoiser weights`。提高渲染质量会影响耗时，不能把更清晰的重渲染当作新的物理成功。

## 缺少资产或安装依赖

先检查错误中的具体路径与 `resolved.yaml`、`config_sources`，确认已按[资产下载](assets/storage.md)下载对应固定版本，且本地没有多套一层 `assets/`。不要用旧库同名文件替换缺失配置后宣称当前版本通过；目录存在也不证明 USD 的引用和纹理齐全。

Linux 一键运行准备失败时，查当前解释器环境的 `<sys.prefix>/share/rbench/install.log`：依次确认 `uv`、已有依赖约束、C++17 编译器和固定 Vulkan-Headers 下载。HIGH 层缺失时应在运行解释器对应的环境准备，不能只在独立规划器环境安装。具体步骤见{ref}`renderer-preparation`。安装脚本没有只读 `--help` 模式。

## 黑帧、初始化中断与缺少结果

保留原输出目录、退出码、初始化和工作进程日志、`failure.txt` 和可用的事件/结果。先区分没有完成初始化、帧采集失败和任务执行失败；检查是否真正收到首帧、是否存在可解码图像及有效任务结果。没有结果或只有退出码 0 都不构成成功证据。历史批次曾出现相机初始化无有效事件、无完整结果的情况；换目录后成功不能证明已经定位并修复根因。

## 复现规划失败

固定同一版本、实际状态快照、全部障碍物、实测关节/夹爪状态及持物碰撞包络，保存对应配置、规划请求和失败日志。先确认失败是启动、求解、起点过期还是执行/接触阶段；一次只改一个因素。仅在去掉障碍物或持物几何后能求解，不说明原任务已解决；只做规划器离线复现也不能替代原生接触验证。未确定根因时保留这一限制。

(isaac-import-repair)=
## 共享或迁移环境的导入错误

以下补充步骤面向已经复制、链接或迁移过的 Linux 环境。正常新安装优先使用同一个 Python 3.11 虚拟环境安装成套的 PyTorch 与 NVIDIA 依赖，不要复制其他环境中的 `torch/` 目录。

### `libcudnn.so.9` 找不到

这不一定是显卡驱动缺失。PyTorch 需要的 cuDNN 可能已经安装，但位于另一套 Python 包目录，当前动态库搜索路径没有包含它。本次核查就属于这种情况：PyTorch 被链接到共享目录，cuDNN 和 cuSPARSELt 则位于基础 Python 的包目录。

先激活 Isaac 环境，核对当前解释器与依赖：

```bash
python -c "import sys; print(sys.executable); print(sys.prefix)"
python -m pip show torch nvidia-cudnn-cu12 nvidia-cusparselt-cu12
python -m pip check
```

如果包确实缺失或版本不符，应按[安装页的固定版本](installation.md)，在新的 Isaac 环境完整安装 PyTorch 及其依赖。不要只下载一个同名 `.so`，也不要用另一套 CUDA 版本的库冒充缺失文件。

如果依赖已齐全，只是共享目录没有进入搜索路径，可以按当前 PyTorch 的安装记录生成环境脚本：

```bash
python - <<'PY'
import importlib.metadata as metadata
import re
import shlex
import sys
import sysconfig
from pathlib import Path

if sys.prefix == sys.base_prefix:
    raise RuntimeError("请先激活 Isaac 虚拟环境")

paths = [sysconfig.get_config_var("LIBDIR")]
for requirement in metadata.requires("torch") or []:
    name = re.match(r"[A-Za-z0-9_-]+", requirement).group(0)
    if not name.startswith("nvidia-"):
        continue
    package = metadata.distribution(name)
    for entry in package.files or []:
        if ".so" in Path(entry).name:
            directory = Path(package.locate_file(entry)).parent
            if directory.is_dir():
                paths.append(str(directory))

paths = list(dict.fromkeys(path for path in paths if path))
script = Path(sys.prefix) / "rbench-cuda-libs.sh"
script.write_text(
    "export LD_LIBRARY_PATH=" + shlex.quote(":".join(paths))
    + "${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}\n"
)
print(script)
PY
source "$VIRTUAL_ENV/rbench-cuda-libs.sh"
python -c "import torch; print(torch.__version__, torch.version.cuda); torch.zeros(1, device='cuda:0'); torch.cuda.synchronize()"
```

脚本只记录当前解释器可见的已安装库，不安装依赖，不修改驱动，也不保证 `pip check` 中的版本冲突已经解决。以后重新打开终端，需要再次激活环境并加载这个脚本。标准新安装不要求这一额外步骤。

### C-TR-01 在启动前报 `No module named pxr`

当前编号包裹需要读取 USD 中的标签网格。旧入口在解析配置时就读取，早于 Isaac 应用启动，因此 SDK 自带的 `pxr` 尚未就绪。这一项有代码原因，不应通过给 Isaac 环境安装独立 `usd-core` 来解决。

修复后的 `load_label_annotation()` 在 Isaac 尚未启动时，用独立进程读取**同一套 SDK** 的 USD，并只返回编号、标签面和网格坐标。主进程等 Isaac 正常启动后再加载 USD；应用启动后仍直接使用已加载的 SDK。保留原来的缓存、标注数据和任务判分。

不要把 SDK 的 USD 路径全局加到主进程中强行提前导入：本次对照中，这种方法虽然能通过导入，却随后触发了物理类型注册或材质加载错误。独立的软件检查环境仍可使用它自己的 `usd-core`，与实际仿真环境分开。

修复后先在软件检查环境执行 `--check-config`，再切换 Isaac 环境按[快速上手](quickstart.md)运行完整回合；这两步不能互相替代。

### 无桌面环境缺少渲染系统库

`nvidia-smi` 正常不代表渲染系统库齐全。Ubuntu 22.04 的精简容器若报告 `libGL.so.1`、`libGLU.so.1` 或 `libXt.so.6` 缺失，可安装：

```bash
sudo apt-get update
sudo apt-get install --no-install-recommends \
  libgl1 libegl1 libglu1-mesa libvulkan1 libxt6 \
  libxrender1 libxext6 libsm6 libxrandr2 libxi6 libxinerama1 libxcursor1
```

以 root 登录时省略 `sudo`。这些是系统库，不是 NVIDIA 显卡驱动；容器还需要宿主机正确提供 GPU 及渲染能力。安装后重新启动验证进程，不把缺库前已失败的进程继续运行登记为通过。

### 首次启动的许可确认

首次运行需由用户阅读并接受 [NVIDIA Omniverse 许可](https://docs.omniverse.nvidia.com/platform/latest/common/NVIDIA_Omniverse_License_Agreement.html)。在无交互的 SSH 作业中，如果用户已经阅读并同意，可以在该作业环境显式设置：

```bash
export OMNI_KIT_ACCEPT_EULA=YES
```

尚未同意时，应先完成许可确认，不通过自动重试或吞掉输入错误绕过。
