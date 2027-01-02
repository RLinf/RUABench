> [文档首页](../README.md) · [使用指南](README.md) · [在线网页版 ↗](https://ruabench.github.io/docs/zh/policy-integration.html) · [English](../../en/usage/policy-integration.md)

# 策略接入

仿真器向策略发送相机图像、机器人状态和任务指令，策略返回动作。先用内置模拟服务验证接口一致，再切换至真实权重服务或自定义策略。

**[公开权重 ↓](#released-policies)** · **[连接检查 ↓](#policy-mock)** · **[启动策略服务 ↓](#policy-integration-start-a-0-5-endpoint)** · **[本体接口规范 ↓](#embodiment-contracts)**

<a id="policy-integration-choose-an-adapter"></a>
## 选择适配器

视觉语言动作模型（VLA）和世界动作模型（WAM）在独立服务进程中推理，仿真客户端通过 HTTP 或 WebSocket 通信；其中 FastWAM 会在连续请求之间维护内部状态。RPent 控制器则由评测启动器直接拉起，并通过工具异步获取观测与执行动作。

<a id="supported-baselines"></a>
## 支持的基线与本体

| 适配器 | 支持本体 | 默认服务与端口 |
| --- | --- | --- |
| [`vla pi05`](https://github.com/RLinf/RUABench/tree/main/policy/vla/pi05) | Panda 单臂夹爪 / ARX5 双臂夹爪 | π₀.₅ · 端口 `8780` |
| [`vla gr00t`](https://github.com/RLinf/RUABench/tree/main/policy/vla/gr00t) | Panda 单臂夹爪 / ARX5 双臂夹爪 | GR00T N1.7 · 端口 `8779` |
| [`vla pi05-wave01`](https://github.com/RLinf/RUABench/tree/main/policy/vla/pi05_wave01) | FR3 机械臂 + Sharpa 灵巧手 | π₀.₅ Wave01 · 端口 `8787` |
| [`vla gr00t-wave01`](https://github.com/RLinf/RUABench/tree/main/policy/vla/gr00t_wave01) | FR3 机械臂 + Sharpa 灵巧手 | GR00T Wave01 · 端口 `8786` |
| [`wam fastwam`](https://github.com/RLinf/RUABench/tree/main/policy/wam/fastwam) | Panda 单臂夹爪 / ARX5 双臂夹爪 | FastWAM · 端口 `8781` |
| [`agent rpent`](https://github.com/RLinf/RUABench/tree/main/policy/agent/rpent) | 全部 4 种本体（含 ARX5 双臂灵巧手） | RPent 控制器（通过 `--rpent-bin` 启动） |

<a id="policy-mock"></a>
## 无权重连接检查

在仓库根目录打开两个终端，用内置模拟服务验证通信接口。模拟服务会让 Panda 保持当前关节位置，无需加载权重或启动 Isaac Sim。

**终端一 — 启动模拟服务：**

```bash
python -m policy.vla.pi05.server \
  --contract policy/vla/pi05/panda_8dof.yaml --backend mock --port 8780
```

**终端二 — 读取服务元数据：**

```bash
curl -fsS http://127.0.0.1:8780/metadata | python -m json.tool
```

确认返回的 `backend` 为 `mock`、`protocol` 为 `ruabench.pi05.v1`、`contract.control_hz` 为 `20`，且仅包含一条 `arm_id` 为 `panda` 的机械臂。保持该服务运行即可直接执行[单集快速验证](evaluation.md#quick-evaluation)；正式评测前按 <kbd>Ctrl</kbd> + <kbd>C</kbd> 停止模拟服务，换用真实权重服务。

<a id="released-policies"></a>
## 测试已发布的 VLA 或 WAM

[八组公开权重](https://huggingface.co/datasets/RLinf/RUABench/tree/main/ckpt)涵盖下列三种本体的 π0.5、GR00T N1.7 以及两种夹爪的 FastWAM。新开终端，按[安装步骤](https://github.com/RLinf/RUABench-Policy#run-a-released-policy)配置启动器和所选模型。夹爪回放还需安装转换器。GR00T 需要 Cosmos 访问权限，FastWAM 需要 Wan VAE、文本编码器和分词器。

- `panda_gripper` / `dual_arx5_gripper` — `pi05`, `gr00t`, `fastwam`
- `fr3_sharpa` — `pi05`, `gr00t`

```bash
python -m infra.replay panda_gripper/pi05
```

在 RUABench-Policy 根目录运行上述命令，查看输出的 `inference.json` 中的 `shape` 和 `execute_steps`。保留当前终端，将 `POLICY_ROOT` 和 `SIM_ROOT` 分别设为模型和仿真仓库根目录，将 `CHECKPOINT_DIR` 设为该文件中的 `checkpoint` 值。

<a id="policy-integration-start-a-0-5-endpoint"></a>
## 启动策略服务

在对应策略环境中进入 RUABench 根目录启动服务。服务默认监听本机地址，评测端可通过 `--port` 或 `--endpoint` 指定地址。**在线实时评测时，建议传入 `--endpoint ws://127.0.0.1:<port>`**，直接通过同端口 WebSocket 传输原始二进制图像帧，省去 PNG/base64 编解码开销。

只运行对应模型的命令。双臂 ARX5 使用自己的回放结果，并将 `panda_gripper` 和 `panda_8dof.yaml` 分别替换为 `dual_arx5_gripper` 和 `arx5_dual_14dof.yaml`。切换本体时先停止占用同一端口的服务。

夹爪服务使用 OpenPI 中注册的配置。下列命令在本地回放目录中为归一化统计文件创建链接。

<details>
<summary><strong>π0.5</strong> — 展开 OpenPI 配置和启动命令</summary>

```bash
cd "$POLICY_ROOT"
BUNDLE=panda_gripper/pi05
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export OPENPI_DATA_HOME="${OPENPI_DATA_HOME:-$PWD/.cache/openpi}"
OPENPI_CONFIG=$("$RUA_OPENPI_PYTHON" - "$BUNDLE" "$CHECKPOINT_DIR" <<'PY'
import json
import sys
from importlib import import_module
from pathlib import Path
from infra.sources import repo
from shared.gripper.openpi import recipe_package

recipe = json.loads((Path(sys.argv[1]) / "recipe.json").read_text())
module = import_module(f"{recipe_package(repo('openpi'))}.{recipe['config']}")
spec = module.recipe()
data = spec["data"]
assets = Path(sys.argv[2]) / "assets"
expected = assets / (data.assets.asset_id or data.repo_id)
if not expected.exists():
    expected.symlink_to(recipe["asset_id"], target_is_directory=True)
print(spec["name"])
PY
)
cd "$SIM_ROOT"
"$RUA_OPENPI_PYTHON" -m policy.vla.pi05.server \
  --contract policy/vla/pi05/panda_8dof.yaml \
  --openpi-config "$OPENPI_CONFIG" --checkpoint "$CHECKPOINT_DIR" --port 8780
```

</details>

**GR00T N1.7** — 保留安装时的 `GR00T_COSMOS_ROOT`，指向 `nvidia/` 的上级目录：

```bash
cd "$SIM_ROOT"
PYTHONPATH="${RUA_GR00T_ROOT:-$POLICY_ROOT/upstream_deps/gr00t}${PYTHONPATH:+:$PYTHONPATH}" \
  "$RUA_GR00T_PYTHON" -m policy.vla.gr00t.server \
  --checkpoint "$CHECKPOINT_DIR" --cosmos-root "$GR00T_COSMOS_ROOT" \
  --contract policy/vla/gr00t/panda_8dof.yaml --port 8779
```

**FastWAM** — 使用 `fastwam.pt` 文件，并保留指向 Wan 缓存根目录的 `DIFFSYNTH_MODEL_BASE_PATH`：

```bash
uv pip install --python "$RUA_FASTWAM_PYTHON" opencv-python-headless==4.11.0.86
cd "$SIM_ROOT"
FASTWAM_SRC="${RUA_FASTWAM_ROOT:-$POLICY_ROOT/upstream_deps/fastwam}/src"
PYTHONPATH="$FASTWAM_SRC${PYTHONPATH:+:$PYTHONPATH}" \
  DIFFSYNTH_SKIP_DOWNLOAD=true "$RUA_FASTWAM_PYTHON" -m policy.wam.fastwam.server \
  --checkpoint "$CHECKPOINT_DIR" --encode-missing-text --port 8781
```

两种 Wave01 服务均使用回放导出的 SDK 目录。请保留指向权重和源码的链接。

**Wave01 · π0.5：**

```bash
cd "$SIM_ROOT"
uv pip install --python "$RUA_DEXHAND_PYTHON" omegaconf==2.3.0
"$RUA_DEXHAND_PYTHON" -m policy.vla.pi05_wave01.server --checkpoint "$CHECKPOINT_DIR" --port 8787
```

**Wave01 · GR00T N1.7：**

```bash
cd "$SIM_ROOT"
"$RUA_WAVE_GR00T_PYTHON" -m policy.vla.gr00t_wave01.server --checkpoint "$CHECKPOINT_DIR" --port 8786
```

在另一终端进入仿真仓库根目录，激活 `.venv-isaac` 并查询对应端口的 `/metadata`。[Panda π0.5 快速验证](evaluation.md#quick-evaluation) 使用端口 8780。

### RPent 智能体

RPent 支持全部 4 种本体（含 `dual_arx5_sharpa`），直接管理环境连接而无需单独启动 HTTP 服务。通过 `--rpent-bin` 传入控制器可执行文件：

```bash
python -m ruabench eval agent rpent \
  --rpent-bin "$RPENT_BIN" \
  --task pick_parcel_single --scene warehouse --seed 42 \
  --output runs/rpent-pick_parcel
```

<a id="policy-integration-register-a-custom-policy"></a>
## 注册自定义策略

在模块顶层定义由 `PolicySpec` 创建的 `SPEC`：VLA 或 WAM 需在 `entries` 中将支持的本体映射到可导入的工作进程工厂，工具型智能体需提供控制器命令构造函数。可参考仓库中的 [π₀.₅ 实现](https://github.com/RLinf/RUABench/tree/main/policy/vla/pi05)与 [RPent 实现](https://github.com/RLinf/RUABench/tree/main/policy/agent/rpent)。

将 `my_pkg.my_policy` 替换为定义 `SPEC` 的模块名，在正式启动前用 `--dry-run` 预览工作进程命令：

```bash
python -m ruabench eval --spec my_pkg.my_policy \
  --task pick_parcel_single --scene warehouse --seed 42 \
  --mode offline --output runs/custom-preview --dry-run
```

<a id="embodiment-contracts"></a>
## 本体接口规范

启动评测进程前，请核对策略动作维数与目标本体是否一致（默认控制频率 20 Hz）：

| 本体与套件标识 | 关节目标维数 |
| --- | :---: |
| **Panda** · `panda_gripper` | **8** |
| **FR3 + Sharpa** · `fr3_sharpa` | **29** |
| **Dual ARX5** · `dual_arx5_gripper` | **14** |
| **Dual ARX5 + Sharpa** · `dual_arx5_sharpa` | **56** |

### 相机视角与安装位姿

策略默认读取外部相机 `external` 与腕部相机图像（单臂 1 路、双臂 2 路）。RGB 图像为 640 × 480、uint8、20 Hz；开启 `--depth` 后，深度表示沿光轴方向的距离（单位：米）。默认外部相机位于世界坐标 `[1.35, 0, 1.55]` m，指向 `[-0.15, 0, 1.05]` m，垂直视场角 42°。

腕部相机位姿相对于父连杆给出，位置单位为米，四元数实部在前：

| 配置 | 父连杆 / 视场角 | 位置 `[x, y, z]` 和旋转 `[w, x, y, z]` |
| --- | --- | --- |
| Panda<br>[`standard.yaml`](https://github.com/RLinf/RUABench/blob/main/ruabench/configs/cameras/standard.yaml) | `panda_hand`<br>110.0° | `[0.055, 0.0, 0.025]`<br>`[0.0, 0.7071067811865476, 0.7071067811865476, 0.0]` |
| FR3 + Sharpa<br>[`fr3_sharpa_wrist.yaml`](https://github.com/RLinf/RUABench/blob/main/ruabench/configs/cameras/fr3_sharpa_wrist.yaml) | `fr3_link7`<br>110.0° | `[-0.04914392010181657, 0.04914392010181658, 0.182]`<br>`[0.7687142369587255, 0.5124761579724839, 0.2122745750250593, 0.31841186253758946]` |
| Dual ARX5<br>[`arx5_wrist.yaml`](https://github.com/RLinf/RUABench/blob/main/ruabench/configs/cameras/arx5_wrist.yaml) | `link6`<br>110.0° | `[0.045, 0.0, 0.055]`<br>`[0.5951165244078704, 0.3818852214693527, -0.3818852214693527, -0.5951165244078703]` |
| Dual ARX5 + Sharpa<br>[`arx5_sharpa_wrist.yaml`](https://github.com/RLinf/RUABench/blob/main/ruabench/configs/cameras/arx5_sharpa_wrist.yaml) | `link6`<br>110.0° | `[0.0835, 0.0, -0.075]`<br>`[0.39223227027636803, -0.588348405414552, -0.588348405414552, 0.39223227027636803]` |

发送动作前，请核对当前 YAML 覆盖项与服务端的 `contract.arms`，相关参数见[命令行参数速查](configuration.md#cli-reference)。

[策略契约 ↗](https://github.com/RLinf/RUABench/blob/main/policy/common/embodiment.py) · [相机安装配置 ↗](https://github.com/RLinf/RUABench/blob/main/ruabench/env/camera/mounts.py)

---

← 上一篇：[安装与下载](installation.md) &nbsp;|&nbsp; 下一篇：[仿真操控台](interactive-console.md) →
