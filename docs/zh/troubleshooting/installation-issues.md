> [文档首页](../README.md) · [常见问题](README.md) · [在线网页版 ↗](https://ruabench.github.io/docs/zh/installation-issues.html) · [English](../../en/troubleshooting/installation-issues.md)

# 安装问题

从第一条报错的命令开始排查。任务注册表、场景资产和仿真器可以分开验证。

<a id="installation-issues-native"></a>
## C++ 扩展编译失败，需要重装 Isaac Sim 吗？

不用。出现 `Warning: optional C++ extensions were not built` 后，安装脚本会继续执行。查看警告前的第一条编译错误，修复后[单独重新编译并检查扩展](../usage/installation.md#installation-native)。缺少扩展时，相应计算会改用 Python，仿真速度可能变慢。

<a id="installation-issues-registry"></a>
## 无法列出任务

在安装 RUABench 的终端检查 Python 版本和软件包位置。默认环境需要 Python 3.11。若当前环境中找不到包，请回到仓库根目录，重新运行[一键安装脚本](../usage/installation.md#installation-simulator)。

```bash
python --version
python -c "import sys, ruabench; print(sys.executable, ruabench.__file__)"
```

<a id="installation-issues-access"></a>
## Hugging Face 返回 401、403 或 404

在执行下载的终端运行 `uvx --from huggingface_hub hf auth whoami`，然后用同一账号登录 Hugging Face，核对仓库 ID 和版本。无权访问私有仓库时可能会看到 404。

- **场景资产。** [RLinf/RUABench](https://huggingface.co/datasets/RLinf/RUABench/tree/main/asset)（`asset/` 目录）为公开仓库，无需申请权限；若下载报错，请检查网络连接、镜像配置或本地 Hugging Face 令牌是否过期。
- **模型权重。** 按[公开模型安装指南](../usage/policy-integration.md#released-policies)运行一次真实推理，或先用[模拟服务](../usage/policy-integration.md#policy-mock)检查连接。
- 用 `--task` 指定任务，用 `--seed` 设置生成场景的随机种子。如需复用固定布局，请先[下载参考布局](../usage/installation.md#download-reference-layouts)，再传入 `--suite ./layouts`。

运行[套件示例](../usage/evaluation.md#leaderboard-evaluate-a-pinned-suite)时，可用 `--asset-root` 指定本地资产目录。请核对资产版本是否与 `version.json` 一致。

<a id="installation-issues-the-task-registry-works-but-assets-are-missing"></a>
## 任务列表正常，但找不到 YAML 文件

执行 `--check-config` 时缺少 `parameters.yaml`，通常是因为资产不完整或路径错误。在仓库根目录检查资产标记文件。使用共享资产时，`RUABENCH_USD_ASSETS` 需要指向直接包含该文件的目录。

```bash
ls "${RUABENCH_USD_ASSETS:-assets}/ASSET_VERSION.json"
python -m ruabench run --task pick_parcel_single --check-config
```

如果标记文件存在但缺少某个物体，请将[场景资产](../usage/installation.md#installation-download-the-assets)重新下载到相同位置，再运行检查。

<a id="installation-issues-headless-startup-stalls"></a>
## 无头模式（Headless）启动卡住

查看仿真日志中的第一条错误。若 Kit 提示确认 NVIDIA 许可协议，同意后在运行终端设置 `OMNI_KIT_ACCEPT_EULA=YES` 和 `ACCEPT_EULA=Y` 环境变量。如果精简版 Ubuntu 22.04 容器缺少 `libGL.so.1`、`libvulkan.so.1` 等共享库，请安装以下依赖。

```bash
sudo apt-get update
sudo apt-get install --no-install-recommends libgl1 libegl1 libglu1-mesa libvulkan1 \
  libxt6 libxrender1 libxext6 libsm6 libxrandr2 libxi6 libxinerama1 libxcursor1
```

<a id="installation-issues-the-compiler-rejects-its-scratch-path"></a>
## 编译器无法使用临时目录

选用较短且只含 ASCII 字符的临时路径。Kit 缓存和工作进程的输出路径中请避免空格，然后重启进程。

```bash
export RUABENCH_COMPILER_TMP_ROOT=/tmp/rbc
```

<a id="installation-issues-legacy"></a>
## 旧版本环境导入了错误的策略包

仅当环境以前安装过 `rbench-robotics` 时，才需要先卸载旧包并重新安装当前源码。两个包都会安装顶层 `policy` 模块。请重新编译原来使用的 C++ 扩展，再重启策略服务。

```bash
python -m pip uninstall rbench-robotics
python -m pip install -e .
```

---

← 上一篇：[常见问题](README.md) &nbsp;|&nbsp; 下一篇：[评测问题](evaluation-issues.md) →
