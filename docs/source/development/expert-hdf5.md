# 收集专家演示为HDF5格式

请参见[Hugging Face 上传和格式比较](hdf5-huggingface.md)以了解如何上传已完成的episode。

## 单命令收集

完成[Isaac和cuRobo的安装](../installation.md)，并先下载私有资产。激活Isaac Python环境后，再安装writer。

```bash
uv pip install --python "$VIRTUAL_ENV/bin/python" --no-deps -e '.[dataset]'
uv pip install --python "$VIRTUAL_ENV/bin/python" 'h5py>=3.11,<4'
```

从仓库根目录收集一个完整的任务1episode：

```bash
python -m scripts.run.collect_hdf5
```

该脚本使用活动的Python与Isaac进行交互，并在Windows上检测到`Scripts/python.exe`或`.venv-planner/bin/python`。对于另一个规划器安装，可以设置`RBENCH_PLANNER_PYTHON`或传递`--planner-python /path/to/planner/bin/python`。在不同环境启动时，请使用`--isaac-python /path/to/isaac/bin/python`。SDK许可接受和驱动配置遵循安装指南；收集器继承您的环境，不会修改系统库。

默认值：随机种子（打印并保存）、GPU 0、同步agentview和手腕RGB相机、离线特权专家、HDF5和两段检查视频。图像尺寸、相机频率、物理和关节控制频率、相机安装/视场以及episode预算来自所选任务或共享配置。当前共享默认设置是640×480 RGB，频率为20 Hz。使用`--width`、`--height` 和 `--camera-hz` 选择明确的实验设置。计划暂停会冻结模拟并添加无帧。执行挂起和有意的任务等待仍然被记录。

```bash
# Reproduce a seed on another GPU; outputs must use a new directory.
python -m scripts.run.collect_hdf5 --task "task 1" --seed 57945 --gpu-id 2 \
  --output outputs/task1-seed57945

# Resolve the configuration without starting Isaac.
python -m scripts.run.collect_hdf5 --seed 57945 --check-config
```

没有`--output`，每次运行都会在`outputs/hdf5/`下创建一个唯一的目录。该目录包含`episode.hdf5`、`review.mp4`、`wrist.mp4`、`events.jsonl`、`result.json`、`launch.json`（确切参数）、`run.log`和`index.html`（视频/下载页面）。在执行过程中，实时日志是打印的兄弟文件`<output>.run.log`；退出后，它会移动到episode目录中。包装器在Isaac之外保持存活，因此Kit关闭时不会跳过其报告。返回值为0表示有效成功的任务，返回值为2表示已完成但失败的任务，执行或录制错误则返回非零值。失败的文件和日志会被保留。HDF5 `training_eligible` 属性仍然是权威的数据过滤器。

对于SSH审查，运行打印出的服务器命令并在VS Code中转发其端口（或使用`ssh -L 8766:127.0.0.1:8766 user@server`），然后打开`http://localhost:8766/`：

```bash
python -m http.server 8766 --bind 127.0.0.1 --directory outputs/task1-seed57945
```

如果端口8766已经被另一个审查服务占用，请选择另一个空闲端口并转发该端口。收集器不会停止现有服务。

底层入口仍然可用：

```bash
python -m rbench run --task C-TR-01 --expert --mode offline --camera --hdf5 \
  --width 640 --height 480 --camera-hz 20 --seed 0 \
  --planner-python /path/to/planner/bin/python --output outputs/c-tr-01-seed0
```

共享相机以20 Hz的频率捕获数据。可以通过使用`--camera-hz`来覆盖这一设置，针对特定实验进行调整。两个视角共享相同的捕获时间戳；写入器不会重采样帧或更改帧率元数据以掩盖不同的捕获频率。宽度和高度遵循相机配置（`--width`和`--height`可以指定实验分辨率）。

当前此条目仅支持每个进程一个离线专家环境。对于多块GPU，需运行具有不同`--gpu-id`、`--seed`和`--output`值的独立进程。批量环境和在线VLA收集被`--hdf5`拒绝；正常视频录制仍可用于这些模式。

## 顺序随机随机种子与启动、重置检查

在一个SDK应用程序中收集多个随机种子：

~~~bash
python -m scripts.run.collect_hdf5 --task C-TR-01 --seeds 0 1 2 \
  --output outputs/c-tr-01-seeds012 --cache-dir outputs/sdk-cache
~~~

每个种子都会创建一个新的任务和世界/阶段。SDK及其编译缓存保持活跃状态。在构建下一个世界之前，会关闭先前世界的相机、机器人、接触和场景资源。这种重建支持资产模型和对象数量的变化；它不是单纯的状态重置。

对于多个种子，每个episode都会存储在`<output>/episode-000000-seed0`、`episode-000001-seed1`以及后续编号中。单一种子会保留原始的扁平episode目录。集合根目录包含collection.json、launch.json和run.log。SDK便携式目录属于第一个episode；后续的种子在使用相同应用程序时会保留独立的结果/数据文件。

为了在不运行专家或生成数据集的情况下测量准备情况：

~~~bash
python -m scripts.run.collect_hdf5 --task C-TR-01 --seeds 0 1 2 \
  --startup-only --output outputs/c-tr-01-startup \
  --startup-timeout 300 --shutdown-timeout 30
~~~

这需要实际仿真的和相机的依赖项，但不需要规划器或HDF5写入器。它会保存每个种子的readiness.json和first-external.png / first-wrist.png，还包括解析后的配置。在这种模式下，没有任务动作循环或完整的任务视频。readiness实体快照描述了所选资产配置；它并不独立验证每一个运行中的 USD/PhysX 对象，也不证明先前接触/处理/渲染状态的缺失。

每个 seed 单独计算首个观测的等待上限。第一个 seed 包含缓存准备、配置解析、SDK 启动和图像读回；后续 seed 包含场景重建和首帧。首帧就绪后，完整专家回合可以继续运行，不受启动预算约束。关闭时限只在回合文件写完后开始计算。超时返回 124，并在同级保留 .startup-timeout.json 或 .shutdown-timeout.json，不能登记为准备成功。记录器和当前环境资源关闭后，SDK 才快速退出。

## 规划等待与工作进程缓存

当多个收集器共享一个规划器GPU时，离线规划的墙钟时间可能会长于其运动超时时间。请显式设置一个独立的墙钟超时保护：

```bash
python -m scripts.run.collect_hdf5 --task C-TR-01 --seed 0 \
  --offline-planning-timeout 240 --output outputs/c-tr-01-seed0
```

选项必须为正且有限。仅在离线规划时暂停；物理模拟和录制仍处于暂停状态。运动和任务模拟的超时时间保持不变。选择的墙钟超时时间被保存在`launch.json`和规划暂停事件中。如果没有该选项，则保留现有的超时保护。

采集器通常在 $XDG_CACHE_HOME/rbench/kit（或 ~/.cache/rbench/kit）下独占一个长期保留的缓存位置，可用 --cache-dir 改变缓存池。顺序任务能复用已完成的位置，并发采集器分别持有文件锁和可写缓存数据库。

为了填充新创建的槽位，可以从现有完成的缓存快照中获取数据：

~~~bash
python -m scripts.run.collect_hdf5 --task C-TR-01 --seeds 0 1 2 \
  --startup-only --cache-dir outputs/sdk-cache \
  --cache-template /path/to/completed-worker-cache \
  --output outputs/c-tr-01-cached-startup
~~~

模板包含已停止工作进程的 physics/ 和/或 renderer/ 缓存目录。采集器读取并复制模板，跳过锁文件，不替换已有缓存位置的内容。不要指向正在写入的进程缓存。模板准备和预热属于单独的部署步骤；把模板复制到所选缓存位置的耗时仍计入首帧等待时间。

也可显式设置 RBENCH_KIT_CACHE 手动管理缓存；仅在省略 --cache-dir 和 --cache-template 时直接使用，调用方须确保目录独占。路径不能包含空白字符。物理与渲染应用使用不同子目录，Kit 保留 SDK 版本后缀。新增材质、显卡、SDK 版本或更换驱动后可能重新编译；缓存已准备时的耗时不能代表冷启动的耗时保证。

测试命令是针对每个本地进程运行一个环境。同时运行多个这样的命令属于单独的工作负载，而不是N个环境批量的世界。每次在一个空闲的GPU上运行一个命令来测量单个环境和单个GPU的时间。

## 输出格式

### 保存并回放离线专家回合

```bash
python -m rbench run --task C-TR-01 --seed 0 --expert --mode offline --camera \
  --save-replay --output outputs/ctr01-record
python -m rbench replay outputs/ctr01-record --output outputs/ctr01-replay
```

`--save-replay` 为一个离线 Panda 专家环境开启双路 HDF5 录制。同一目录保存
`eval_layout.json`、`episode.hdf5`、原生结果和视频。也可以用 `--layout` 指定原始布局。
有效的任务失败会生成回放包。录制中断会留下 `episode.hdf5.partial`。

回放只读布局与 HDF5，通过原生物理循环重放每个物理步的控制目标、关节速度目标、夹爪力和工具命令。
在新的输出目录查看原生 `result.json` 中的 `replay` 字段和 `env_0/video/` 的重新渲染视频。
退出码为 0（匹配）、1（运行异常）、2（命令参数或输入校验失败）、3（回放完成但有差异）。
如果初始化在创建环境实例前失败，`result.json` 会记录原始错误，`replay.playback` 为 `null`。
请使用同一套代码和资产复现。已有训练数据可继续通过 `--hdf5` 录制。

VLA 和 RPent 的命令见[离线评测与物理回放](../guides/evaluation.md)。
回放包记录控制器来源和停止时刻。VLA 与 Agent 回合标记为不可用于专家训练。

### HDF5 字段

`episode.hdf5` 直接写入未叠加录像状态文字的 RGB 缓冲，不是从 `review.mp4` 解码提取。检查录像、事件日志和解析后的 YAML 仍保留。图像采用 uint8 RGB 和无损分块 gzip 压缩。在第一次动作前、仿真时间为零时采集初始观测，因此 HDF5 可能比检查视频多一帧。每行包含：

| 数据集 | 含义 |
|---|---|
| `observations/images/agentview` | `timestamp` 时刻的固定相机 RGB，形状 `[T,H,W,3]` |
| `observations/images/wrist` | 同一时刻的腕部 RGB，形状 `[T,H,W,3]` |
| `observations/qpos` | `[T,8]`，实测七个关节角（弧度）及完整双指间距（米） |
| `action` | 在 `next_timestamp` 之前应用的 `[T,8]` 最后一次绝对位置目标 |
| `action_gripper_closing_effort_n` | 区间端点处的额外闭合努力 |
| `timestamp`, `next_timestamp` | 观测时间和下一观测时间的模拟 |
| `transition_duration` | 实际间隔长度；终端间隔可能较短 |
| `done` | 仅在最终记录的过渡中为真；不是成功指示器 |
| `final_observation/` | 最后观察，不含虚构的后续动作 |
| `control/` | 每个物理步骤的应用目标和关闭努力样本 |

图像速率动作是一个轨迹的终点，而不是指令让目标在整个时间段内保持不变。密集的`control/`样本在图像帧之间保持目标。这属于RBench架构定义，而非对所有HDF5使用方的无缝兼容性声明。下游适配器必须读取声明的动作单元、关节名称、时间以及夹爪语义。

文件属性包括实际FPS、物理频率和关节控制频率，关节名称，冻结配置（包括相机校准），任务文本，种子，结果和有效性。仅使用`training_eligible == true`表示成功的行为科学训练演示；失败和超时运行会保留但标记为不符合资格。计划暂停不会推进仿真或增加样本。

中断的写操作会保留`episode.hdf5.partial`文件，并且其中`complete == false`。成功最终化后，只有在记录该次演示结果之后才会重命名文件。写操作从不覆盖之前的记录。一个完整的文件仍然可以描述一项失败的任务；完整性与任务成功是两个独立的属性。

当前的HDF5模式未包括每张图像的末端执行器姿态信息。`events.jsonl`记录了世界坐标系下的`hand_position`、`hand_quaternion`（WXYZ）和`finger_mid_position`，并位于`truth.robot`下；事件的时间戳与图像的时间戳不同，因此这些记录不能通过行号进行合并。

## 已采集任务的复现设置

以下设置来自各自冻结专家版本的采集；迁移到当前分支后，CPU 回归和历史原生成功记录分别报告，不将历史回合当作本分支的新 GPU 验收。

| 稳定 Task ID | 任务配置 / 变体 | 单回合仿真上限 | 单规划目标墙钟超时 | 冻结采集代码 |
| --- | --- | ---: | ---: | --- |
| W-U15 | 默认 | 240 s | 60 s | `9c76adaddf13` |
| TRACK-CLEAR-01 | 默认 | 180 s | 35 s | `27ce88868980` |
| CUP-SEARCH-01 | 默认 | 90 s | 35 s | `7986bd27199f` |
| L-CARBONATE-01 | `randomized_v1` | 90 s | 10 s | `706cf1c1d0e0` |

采集协议为 `offline`、单环境、物理/关节 200 Hz、相机 20 Hz、专家动作 25 Hz，双视角 RGB 为 640×480。请显式选择 offline 和相应变体，并按本页录制入口启用原生 HDF5；任务成功、数据完整和动作质量审核是不同层次的要求。

使用原生入口可直接选择任务变体，例如：

```bash
python -m rbench run --task W-U15 --expert --mode offline --camera --hdf5 \
  --seed 0 --gpu-id 0 --planner-python /path/to/planner/bin/python \
  --output outputs/w-u15-seed0

# TRACK/CUP 将上面 --task 分别替换为 TRACK-CLEAR-01 / CUP-SEARCH-01。
python -m rbench run --task L-CARBONATE-01 --variant randomized_v1 \
  --expert --mode offline --camera --hdf5 --seed 0 --gpu-id 0 \
  --planner-python /path/to/planner/bin/python --output outputs/limewater-randomized-seed0
```

每个 seed 使用新的输出目录；`collect_hdf5` 包装入口当前不透传 `--variant`，因此该随机变体请使用上面的原生入口。

`camera.recording_warmup_renders` 默认 0。TRACK/CUP 默认任务和 limewater 的 `randomized_v1` 设置为 40，渲染 reset 后场景并检查两路图像稳定，不推进物理时间。结果中的 `recording_camera_warmup` 记录实际次数及稳定性指标；这一有限检查不保证所有异步材质已加载完毕。

该同步不改变煎牛排任务的配置、专家或验收规则，也不上传数据集、资产、视频或服务器专用缓存路径。
