> [文档首页](../README.md) · [使用指南](README.md) · [在线网页版 ↗](https://ruabench.github.io/docs/zh/installation.html) · [English](../../en/usage/installation.md)

# 安装与下载

<a id="installation-prepare-the-runtime"></a>
## 获取源码

```bash
git clone https://github.com/RLinf/RUABench.git
cd RUABench
```

<a id="installation-simulator"></a>
## 一键安装仿真环境

```bash
bash scripts/install.sh isaac  # 使用镜像时在命令末尾加上 --use-mirror
source .venv-isaac/bin/activate
```

<a id="installation-native"></a>
## 检查 C++ 加速扩展

安装脚本会尝试编译 5 个 C++ 扩展，用于关节控制、刚体旋转、接触数据汇总、状态复制和盖章任务中的几何计算。缺少某个扩展时，相应计算会改用 Python，仿真速度可能变慢。

`Runtime imports passed` 表示运行时模块已成功导入，接下来才会编译扩展。如果随后看到 5 条以 `.so` 结尾的 `INFO Installed` 日志，就不需要手动编译。

要确认评测环境能加载这些扩展，请在激活 `.venv-isaac` 后运行以下命令。检查时无需启动 Isaac Sim，也无需下载资产。

```bash
python - <<'PY'
from importlib import import_module
from ruabench.core.native.build import STANDALONE_SPECS

for _, _, name, entry in STANDALONE_SPECS:
    module = import_module(f"ruabench_native.{name}")
    if not callable(getattr(module, entry)):
        raise TypeError(f"{name}.{entry}")
    print(module.__file__)
PY
```

检查通过后，终端会列出 5 个 `.so` 文件的路径。这些文件应位于当前环境的 `site-packages/ruabench_native/` 目录下。

单次评测结束后，打开输出目录下的 `result.json`，查看 `rtf` 字段。实时因子（RTF）是仿真时间与实际耗时之比。例如，仿真推进了 8 秒，实际用时 10 秒，RTF 就是 0.8。

<a id="installation-rebuild"></a>
### 重新编译扩展

安装脚本在编译失败后会继续执行。如果看到 `Warning: optional C++ extensions were not built`，请向上查找第一条编译错误。

- 找不到 `c++` 时，请安装支持 C++17 的编译器。如果已安装 `g++`，也可以用 `CXX=g++ python -m ruabench.core.native.build` 指定编译器。
- 找不到 `Python.h` 时，请安装与当前 Python 3.11 解释器匹配的开发头文件。

修复错误后，在仓库根目录运行以下命令，无需重装 Isaac Sim。如果你只运行了 `pip install -e .`，或修改过 C++ 源码，也需要单独编译扩展。

```bash
source .venv-isaac/bin/activate
python -m ruabench.core.native.build
```

编译失败后，Python 仍有可能加载旧版扩展。确认本次编译成功后，再检查扩展并重启评测进程。

<a id="installation-download-the-assets"></a>
## 下载场景资产

在仓库根目录运行以下命令，将文件下载到 `assets/`。

<a id="installation-verify-the-installation"></a>

```bash
bash scripts/download_assets.sh --dir ./assets
```

如果共享磁盘上已有下载好的资产，无需重复下载，导出 `export RUABENCH_USD_ASSETS=/path/to/assets` 即可。

<a id="download-reference-layouts"></a>
## 下载参考布局

要让不同模型从相同的初始状态开始测试，请在仓库根目录运行以下命令，将四种机器人本体的参考布局下载到 `./layouts`。

```bash
bash scripts/download_layouts.sh
```

如需使用镜像，改用 `bash scripts/download_layouts.sh --use-mirror`。

---

← 上一篇：[使用概览](README.md) &nbsp;|&nbsp; 下一篇：[策略接入](policy-integration.md) →
