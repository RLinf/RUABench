# 收集并上传专家示例episode

集合命令是`python -m scripts.run.collect_hdf5`(不是`collect_hdf`或`collect_hd`)。 上传者会直接使用其输出；收集数据从不会隐式上传。

## 重置时间settling

所有任务使用`environment.simulation.initial_settle_s: 1.0`，定义在`rbench/configs/simulation.yaml`中。在最终布局和干扰物重置之后，物理系统会在前200步中以每秒200次的时间步长推进，然后进行第一次观察。机器人初始目标保持不变；传送带表面速度暂时设为零，随后恢复。对象过程更新（如泵状态）和任务更新在此阶段不会运行。被动体和关节仍然遵循物理规则。稳定姿态和速度得以保留，无需再次重置物体。任务时间从零开始计时；初始化步骤不计入训练样本和检查视频。这不会暂停执行中的动态任务。

单环境收集和并行/VLA初始化使用共享设置。可以在环境配置中覆盖此设置；零表示不进行初始化。该时间必须是非负整数倍的物理时间步长。HDF5属性`initial_settle_steps`和`initial_settle_s`记录了应用的初始化。这并不意味着在1秒后每个资产都稳定；完整的原生任务和种子回归测试仍然需要。特别是，L-TITRATE-01目前在`task.update()`内应用了阀门摩擦补偿，而在初始化过程中会跳过这一部分。因此，在初始化期间该补偿不会运行；阀门漂移仍然是一个未验证的风险。物理抓取力必须在声称物理过程安全之前与任务进程分离。只有W-U01有原生的1秒启动视频检查；这并不是完整任务专家验证。

专家规划和任务执行在稳定状态被设定后开始。初始化阶段模拟的是物理时间，而不是墙钟睡眠。现有的物理驱动和被动关节保持活动状态；`advance_process=False`不会冻结所有机制。

## 命令

在用于上传的环境中安装可选依赖项：

```bash
uv pip install -e '.[dataset,hf-upload]'
python -m scripts.run.collect_hdf5 --task W-U01 --seed 0 --output /path/to/new-collection
python -m scripts.run.upload_hdf5 --repo RLinf/dataset --check-access
python -m scripts.run.upload_hdf5 --source /path/to/new-collection --repo RLinf/dataset --plan /path/to/upload-plan.json
```

审阅本地计划后，再以新计划文件名进行显式上传：

```bash
python -m scripts.run.upload_hdf5 --source /path/to/new-collection --repo RLinf/dataset --upload --plan /path/to/submitted-plan.json
```

使用服务器的HF登录凭证或`HF_TOKEN`环境变量。不要在命令、YAML 文件、源文件或报告中放置令牌。数据集访问批准、账户仓库权限以及令牌范围都必须允许该操作。

上传者检查实际仿真验证、完成/成功标志、有限关节数组、过渡时间，以及两个RGB数据集和两个检查视频的存在。它不验证任务物理或视频解码。缺失或失败的文件会在计划中的`skipped`部分列出。文件名以`*.partial`结尾的文件不会被选中。没有完整的RGB数据集加载到RAM中，也没有将其解码为训练图像。上传是一个带有固定父提交的提交；并发仓库更新需要重新规划。现有的episode路径不会被覆盖。有意重复上传会创建一个新的episode索引；这并不是内容去重。

## 仓库布局与格式比较

Target: https://huggingface.co/datasets/RLinf/dataset

检查版本：`514f2a2c249298e6219302f0c7f459bf2efbc4c3` (2026-11-13)。随后读取权限被启用。`R-ELECTRORECOVERY-01/episode_000001_seed_000000` 的元数据声明了相同的 `rbench.expert.hdf5.v1` 模式、绝对关节动作、测量关节状态、200 Hz 物理/控制频率和 20 Hz 同步的 640 x 480 RGB 相机。这与本地检查一致。此比较使用远程会话的元数据；完整的远程 HDF5 资料包尚未下载或验证。写授权仍返回 HTTP 403（无写入权限的读取权限）。

上传者现在使用现有批次的元数据字段名称：`episode`、`runtime_config`、`frequencies_hz`、`transitions`、`controls`、`image`、`fields`、`code`、`assets`、`simulator`、`videos` 和 `files`，以及任务、种子和结果标志。`videos` 使用原始的 `review.mp4` / `wrist.mp4` 键，并记录上传路径。每个文件条目包含其字节大小、SHA-256 哈希值和原始文件名。哈希操作会逐个读取所有源字节（包括 HDF5），而不加载图像到内存中或重写文件；因此，规划大规模集合时需要进行全序读取。

未知的收集时间出处是JSON `null`；上传时的Git修订版和安装的SDK版本从未被替换。视频大小、帧率和解码帧数保持为`null`，因为此上传者不进行视频解码。保存的相机帧记录仍然可用于对齐。验证明确覆盖了打包过程，而不包括物理成功验证或视频解码。额外字段保留数据集的形状/数据类型、原始结果和初始化稳定状态。现有的HDF5文件不需要转换或重新收集。

| 本地收集 | 上传布局 | 转换 |
|---|---|---|
| `episode.hdf5` | `dataset/<task>/episode_<index>_seed_<seed>/trajectory.hdf5` | 只包含文件名；未更改的HDF5文件内容 |
| 嵌入式结果/配置和帧记录 | `metadata.json` | 明确的原生模式、字段、形状、单位、随机种子、结果/配置和相机时间戳记录 |
| `review.mp4` | `videos/external.mp4` | 未更改的检查视频，可能带有标签 |
| `wrist.mp4` | `videos/wrist.mp4` | 可能带有标签的审核视频 |

采集文件格式 是 `rbench.expert.hdf5.v1`：

| Field | 含义 |
|---|---|
| `observations/qpos` | N x 8 测量的关节位置：7个臂关节的角度（弧度）加上手指缝隙（米） |
| `action` | N x 8 绝对关节设定值，上次应用这些设定值是在下次观测之前；而非笛卡尔增量动作 |
| `observations/images/agentview`、`observations/images/wrist` | 同步相机直接采集的 N x H x W x 3、uint8 RGB |
| `timestamp`, `next_timestamp`, `transition_duration` | 显式的转换边界；最后一个区间可能很短 |
| `control/timestamp`, `control/action` | 在相机帧率观察之间的密集应用命令样本 |
| `final_observation/*` | 终端观察而不执行伪造动作 |
| 属性 | 种子、成功/有效性、采样频率、关节名称、固定版本的配置、结果、初始化稳定化 |

当前共享的默认设置是每秒200赫兹的物理更新和每秒20赫兹的相机采样率，在分辨率为640 x 480的情况下；实际每集的属性和数组形状具有权威性。 在这一原始模式中，末端执行器的位姿并不是专用的数组。 既不是通过重命名目录，也不是通过上传文件来改变动作约定，也不会使其自动兼容VLA训练器。 使用HDF5 RGB进行训练；检查视频可能包含标签。 不要假设视频的第i帧就是HDF5中的第i行：请检查保存的帧记录。
