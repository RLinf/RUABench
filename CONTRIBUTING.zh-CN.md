# 参与 RUABench 开发

[English](CONTRIBUTING.md) · [快速上手](README.zh-CN.md) · [提交 Issue](https://github.com/RLinf/RUABench/issues/new/choose)

你可以提供复现步骤、改进文档示例、修复任务或接入新的机器人和策略。编辑和预览文档无需安装 Isaac Sim。

## 选择反馈和贡献的位置

- 先搜索[已有 Issue](https://github.com/RLinf/RUABench/issues)。如果没有相同的问题，可按安装与资产、程序错误、任务与评测、文档反馈或功能建议选择表单。
- 本仓库维护仿真环境、任务、评测代码和策略适配器。如果问题仅涉及已发布的模型服务、权重或回放工具，请到 [RUABench-Policy](https://github.com/RLinf/RUABench-Policy/issues) 反馈。
- 新增任务、机器人或修改评测协议时，建议先通过 Issue 讨论目标和验证方式。小范围修复可以直接提交拉取请求（Pull Request，简称 PR）。

## 准备本地开发环境

在 GitHub 上将 [RLinf/RUABench](https://github.com/RLinf/RUABench) Fork 到自己的账号。将下面的 YOUR_USERNAME 换成你的用户名，并根据改动内容命名分支。

```bash
git clone https://github.com/YOUR_USERNAME/RUABench.git
cd RUABench
git remote add upstream https://github.com/RLinf/RUABench.git
git fetch upstream
git switch -c docs/clarify-setup upstream/main
```

安装 [uv](https://docs.astral.sh/uv/) 后，用 Python 3.11 创建本地检查环境。

```bash
uv venv --python 3.11 .venv-dev
source .venv-dev/bin/activate
uv pip install pre-commit==4.6.2
pre-commit install
```

如果以前只安装过文件检查，请重新运行 `pre-commit install`，同时安装 `pre-commit` 和 `commit-msg` 两个钩子。首次运行会下载检查工具。文件检查覆盖合并冲突标记、YAML、JSON 和 TOML 语法、行尾空格及文件末尾换行，并按 [pyproject.toml](pyproject.toml) 中的 Ruff 规则检查和格式化 Python 代码。如果工具自动修改了文件，请先查看差异，再将需要的改动重新加入暂存区。

## 保持评测结果可比

- **任务。** 可以参考 [C-TR-01](ruabench/task/config/target_selection/pick_parcel_single)。请一并检查[任务目录](ruabench/task/catalogue.json)、任务实现、`task.yaml` 和 `language.yaml`，确认指令、随机采样出的物体和成功条件指向同一目标。多个机器人共用一份实现时，检查受影响的其他配置。
- **策略与评测。** 保持策略可获取的观测范围。修改动作单位、时序、默认值或输出格式时，说明对已有调用的影响和迁移方式。
- **物理与评分。** 修改接触、抓取、成功条件、评分或实时性限制时，请解释原因。在相同 seed、布局、机器人、硬件和并发数下比较修改前后的表现，说明历史结果是否仍然可比。
- **资产。** 注明新增资产的来源、版本和许可证。下载的场景、模型权重和运行产物请保留在本地。分享日志前移除凭据和隐私信息。

## 验证改动

本地开发时，可以只检查本次改动，也可以用 `pre-commit run --all-files` 检查整个仓库。修改文档时，请预览对应页面，核对链接和中英文内容。

单元测试和端到端测试的运行方法见 [CPU 测试和公开内容检查](.github/scripts/README.md)。推送前请检查个人姓名、本地路径和凭据。

修改命令行、任务或评测逻辑时，在已激活的开发环境中安装本项目。下面的命令可以列出任务、预览评测命令，无需场景资产或 Isaac Sim。请按实际改动替换任务和场景。

```bash
uv pip install -e .
python -m ruabench list
python -m ruabench eval vla pi05 --task C-TR-01 --scene warehouse --seed 42 \
  --mode offline --output runs/pick-parcel-offline --dry-run
```

合并配置时会读取场景资产中的物体参数。请按[快速上手](README.zh-CN.md) 中的资产下载步骤准备文件，或将 `RUABENCH_USD_ASSETS` 设为已有资产中包含 `ASSET_VERSION.json` 的目录。然后运行以下命令，无需启动 Isaac Sim。

```bash
python -m ruabench run --task C-TR-01 --check-config
```

修改仿真行为时，请参考[快速上手](README.zh-CN.md) 准备独立的 Isaac 环境和场景资产。运行 5 步只能检查启动流程。验证任务成功或实时性时，请记录完整回合或实际观测时段，附上评测判定和相关计时数据。缺少所需硬件时，请在 PR 中说明还有哪些检查未完成。

## 编写提交信息并逐条签署

所有提交（包括文档改动）的标题都要遵循 [Conventional Commits](https://www.conventionalcommits.org/zh-hans/v1.0.0/)。先写类型，可在括号中注明改动范围，再写英文冒号、一个空格和简短说明。如果改动破坏兼容性，在冒号前加 `!`。

- 允许的类型有 `feat`、`fix`、`docs`、`style`、`refactor`、`perf`、`test`、`build`、`ci`、`chore` 和 `revert`。
- 示例包括 `docs: clarify setup`、`fix(task): align the instruction with the selected parcel` 和 `feat(cli)!: rename the output option`。

签署前请阅读[开发者来源证书（DCO）1.1](https://developercertificate.org/)。每条提交的末尾都必须包含 `Signed-off-by`，姓名和邮箱须与该提交的 Git 作者信息一致。确认自己的贡献符合 DCO 要求后，用 `git commit -s` 追加签署行。请勿代替其他作者签署。

```text
Signed-off-by: Your Name <you@example.com>
```

`commit-msg` 钩子会在提交时检查本次标题和签署行。`pre-commit run --all-files` 只检查文件。如果提交被拦截，请修正标题或核对 Git 身份，再带上 `-s` 重新提交。

## 提交 PR

每个 PR 聚焦一项改动。以同步修改中英文 README 为例，在仓库根目录执行以下命令。

```bash
git add README.md README.zh-CN.md
pre-commit run
git diff --cached
```

检查通过并确认暂存内容后，提交并推送到自己的 Fork。

```bash
git commit -s -m "docs: clarify the setup instructions"
git push -u origin HEAD
```

向 `RLinf/RUABench:main` 发起 PR。按 [PR 模板](.github/PULL_REQUEST_TEMPLATE.md) 关联 Issue，说明改动、验证命令、实际结果和未验证的部分。收到审查意见后，在同一分支继续提交修改。
