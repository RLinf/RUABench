# 场景声明与设备命令

实现位置：`rbench/env/scene/scene_types.py`。这些是声明数据，不启动 Isaac、不读取文件、不创建物理资源。

```python
EntitySpec(entity_id, role, asset_id, position, parameters={}, prim_path=None, kind='usd')
SceneSpec(entities, sampled, label='', rays=())
RaySpec(ray_id, origin, direction=(0, 0, -1), distance_m=2.0,
        origin_entity='', exclude_entities=())
```

| 字段 | 含义与单位 | 使用位置 |
|---|---|---|
| `entity_id` | 场景内唯一名称；任务、技能、判分共用 | SceneBuilder / SceneManager |
| `role` | 机器人 / 传送带 / 移动物体 / 容器 / 可移动容器 / 静态物体 / 机械结构 | 对象工厂与刚体配置 |
| `asset_id` | 配方类型或登记资产 ID；不是 Prim 路径 | AssetResolver / 对象工厂 |
| `position` | 世界系 xyz，m | 场景装配 |
| `parameters` | 已解析资产默认值＋本实例覆盖；朝向、物理和标注依资产类型 | 对象工厂、几何、功能点查询 |
| `prim_path` | 可选 `/World/...`，用于绑定场景中既有对象 | SceneLoader |
| `sampled` | 回合随机采样结果 | 灯光、背景、报告；不重新随机采样 |
| `rays` | 几何射线声明 | 供液、移液及光路检测 |

射线 origin 在指定 `origin_entity` 时是该实体局部米坐标，否则为世界坐标；direction 为世界方向单位向量。distance_m 为最大查询距离。排除实体必须已声明。

## 场景装配接口（`SceneBuilder`）

```python
def add_ray(self, ray: RaySpec) -> None: ...
def add(self, entity: EntitySpec) -> None: ...
```

任务的 `build_scene` 调用 add。`entities` / `rays` 属性返回元组，重复 ID 抛 ValueError；它不检查可达性和碰撞质量。SceneSpec 不保存任务对象。

```python
from rbench.env.scene.scene_types import EntitySpec, SceneBuilder, SceneSpec

builder = SceneBuilder()
builder.add(EntitySpec('sample', 'movable', 'template/cuboid', (0.1, -0.3, 0.86),
                       {'half_size': [0.02, 0.02, 0.02], 'mass_kg': 0.065}))
declaration = SceneSpec(builder.entities, {}, label='example')
```

该例为声明构造，实际运行还需可加载的 USD 或对应预制变体。

## 设备命令

任务 update 返回命令序列，由 World.apply_devices 分发。每个命令只设目标；PhysX 在后续 world.step 中执行。

| 构造签名 | 用途 |
|---|---|
| `DeviceCommand(entity_id, speed_m_s)` | 传送带速度，m/s |
| `JointPositionCommand(entity_id, position_m)` | 滑动机构目标，m |
| `JointAngleCommand(entity_id, angle_rad)` | 旋转机构目标，rad；环境处理 SDK 单位 |
| `JointVelocityCommand(entity_id, velocity_m_s)` | 平移关节速度，m/s |
| `JointTargetsCommand(entity_id, positions)` | 按资产关节声明顺序，平移 m、旋转 rad |
| `VisualCommand(entity_id, part_id='', color=None, scale=None, translation=None, opacity=None)` | 非碰撞部件外观；RGB、局部缩放、局部米位移、透明度 |

```python
from rbench.env.scene.scene_types import DeviceCommand

def update(self, state, dt):
    return (DeviceCommand('conveyor', self.config.belt_speed_m_s),)
```

不要在 update 直接重设操作物位姿来伪造搬运。对象句柄、接触订阅和 USD Stage 由 SceneManager/World 清理。完整资产接入见 [场景与资产](../assets/scenes.md)。
