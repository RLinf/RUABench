# 资产下载与本地存储

资产通过私有数据集 [EDuoLong/Rondo](https://huggingface.co/datasets/EDuoLong/Rondo) 分发，代码仓库不包含资产。下载后保留模型、材质、参数、相对引用、索引和许可证的完整目录结构。

## 下载资产

在有该私有数据集读取权限的环境中安装并登录Hugging Face客户端，再从代码仓库根目录运行：

```bash
hf auth login
hf download EDuoLong/Rondo --repo-type dataset --include "assets/**" --local-dir .
```

命令默认下载HF主分支，生成 `./assets/...`，不要再套一层 `assets/`。服务器和本机的登录状态互不共享；遇到401、403或404时，先核对账号和私有库权限。

本次迁移见 [HF PR #10](https://huggingface.co/datasets/EDuoLong/Rondo/discussions/10)。该PR尚未合并；合并前审阅该资产候选时，在下载命令中加 `--revision refs/pr/10`。需要复现历史实验时，可用标准 `--revision` 参数选择对应HF提交，并记录实际代码和资产版本；代码不维护资产锁文件或逐文件下载清单。

已有完整资产库可直接复用，不必重新下载。下载到已有目录前先保留本地修改，避免覆盖。下载只在安装或更新资产时执行，环境启动和reset不会自动下载。

W-U14的历史增量见 [HF资产审核 #9](https://huggingface.co/datasets/EDuoLong/Rondo/discussions/9)，字母V3来源见[资产发布说明](../development/asset-publishing.md)。使用尚未合入HF主分支的资产时，按对应审核记录选择版本并叠加需要的目录，不覆盖无关资产。

房间补充包见[场景背景说明](../development/room-backgrounds.md#下载布局并预览)，背景杂物见[背景杂物安装与验证](../development/background-clutter.md)。房间模型、描述文件和来源记录均已加入HF PR #10；已有基础资产库可只补充房间目录。历史发布包保留用于复现，背景杂物沿用原分发方式。

## 使用已有资产总库

模型、贴图、相对 USD 引用、参数、索引、来源与许可证需要一起保存。已有完整且版本匹配的总库可以复用，无需为每个工作树重复下载或重建资产。

只有目标目录尚无 `assets` 路径时，才可直接使用目录链接：

```bash
ln -s /path/to/local-asset-library/assets assets
```

当前候选不再跟踪资产目录。已有旧工作树可能仍包含跟踪资产，不能直接删除；先保留这些文件，再核对总库中的对应版本。下载资产和本地链接由Git忽略。相同资产身份对应不同内容时必须显式处理，生成索引也需要与所选版本一致。

历史总库可能由 Git 快照 `9985098bef0a61fd65a58c560e31bee228712458`、PR 79 派生资产、PR 82 最小补丁及本地任务增量组装。旧 HF pin `d5e91b08092543172614b445a2017f3abfd922ee` 与 `7d21e8b713049a15167e2a6adea74cc2a72f3752` 用于记录历史输入，不是当前首次下载入口。旧回合保留当时使用的资产来源与版本，安装以本页说明为准。

## 可选的本地包检查

下载后，可以不启动 Isaac，先检查本地内容：

```bash
python -m rbench assets --json
python -m scripts.build_assets.package verify --package assets
```

涉及 USD 的检查在软件检查环境执行。这些工具不负责 HF 下载或同步；包检查只验证身份、清单和依赖，不证明物理任务成功。

按目录索引选择的资产导出新包时：

```bash
python -m scripts.build_assets.package export --library assets --output outputs/asset-package
python -m scripts.build_assets.package verify --package outputs/asset-package
```

导出目标必须不存在。导出不是任意实验目录或原始下载的完整备份，未登记文件不保证包含在包中。制作和接入见[资产工具](import.md)与[场景集成](scenes.md)。

文档 HTML 构建不需要 Isaac 或资产；独立的 `scripts/check_docs.py` 会解析真实配置和场景，需要匹配资产。复现历史回合还需要冻结代码、配置、运行与规划环境及媒体，相同 seed 本身不够。
