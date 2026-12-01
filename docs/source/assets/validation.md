# 资产检查与接触诊断

## 3.1 表面偏差检查

在项目 USD 工具环境安装 `trimesh==5.1.1`、`rtree==1.4.1`。从仓库根目录执行，输出目录需要先存在：

```bash
python -m scripts.check_assets.inspect \
  assets/models/tools/retrieval_hook/variants/long/v2/asset.usd \
  --compare-surfaces --root /Model --samples 8000 \
  --output outputs/hook-surface-review.json

python -m scripts.check_assets.inspect \
  assets/models/robots/panda/v1/panda_instanceable.usd \
  --compare-surfaces --root /panda/panda_leftfinger --samples 8000 \
  --output outputs/left-finger-surface-review.json
```

脚本保留原始变换和尺寸，不做自动配准；用点到三角形距离，分别报告碰撞体到外观、外观到碰撞体的距离。碰撞体之间内部覆盖的采样点不参加外表面统计。各碰撞部件分别采样，汇总比例不是严格的整件资产面积比例。

| 输出 | 含义与限制 |
| --- | --- |
| `median_mm`、`p95_mm` | 抽样表面距离中位数和 95% 分位，单位 mm |
| `max_sampled_mm` | 采样中的最大值，不是连续表面的精确最大值 |
| `fraction_over_2mm` | 超过 2 mm 的采样比例；用于提示复核，不是通用验收阈值 |
| `colliders` | 各部件统计，用于定位握把、提手等区域 |
| `scope` | 覆盖的几何类型及未包含的 PhysX 处理和接触间距 |

非闭合外观只报告无符号距离，不能据此判断碰撞体一定在外观内或外。凸包由源点重构，未读取 PhysX 最终 预处理后的凸包；不支持的碰撞近似明确报错。整件指爪的 P95 不能当作当前指垫接触处的间隙。

### 3.2 原生接触检查

固定任务版本、seed、抓取点和专家，记录闭爪、抬升时的物体与双指实测位姿、目标接触力、接触双方 Prim、接触点和 separation。不推进物理即可补拍近景和叠加图；叠加必须使用实测刚体位姿。

接触点附近的几何距离、截面和实际画面共同用于判断间隙。接触力不能单独证明可见表面贴合；没有采集到接触点时标为未检查。修复后还需检查孔洞和物体旁边的空抓反例。原生检查继续使用同一资产的碰撞、质量、材料和约束，不通过绑定或写入物体位姿伪装抬升。



外观与碰撞、功能运动、完整任务和人工结论分别记录，见[三项验收](authoring.md#三项验收)。静态工具不会启动Isaac；原生探针须在独立运行环境中执行。
