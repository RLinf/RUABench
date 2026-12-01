"""最小原生抓放任务：复制为 rbench/task/tasks/example_pick.py 后注册。

YAML 决定资产和布局；本文件只处理初始化与判分。专家复用 YAML 中的 grasp/place。
"""

from math import isfinite
from random import Random

from rbench.env.scene.scene_types import SceneBuilder, configured_entities
from rbench.task.base import (
    BaseTask,
    TaskResetContext,
    TaskResult,
    TaskState,
    TaskStatus,
)
from rbench.task.shared.predicates import placed


class PickTask(BaseTask):
    task_id = "EXAMPLE-PICK-01"
    instruction = "Place the red cube in the green bin."
    config_fields = frozenset(
        {
            "item_id",
            "target_id",
            "lost_height_m",
            "required_dwell_s",
            "pickup_jitter_m",
            "entities",
            "timeout_s",
        }
    )

    def validate_config(self):
        super().validate_config()
        if (
            not self.config.item_id
            or not self.config.target_id
            or self.config.item_id == self.config.target_id
        ):
            raise ValueError("pick task requires distinct item and target IDs")
        if not isfinite(self.config.lost_height_m) or self.config.lost_height_m < 0:
            raise ValueError("lost_height_m must be finite and nonnegative")

    def __init__(self, config):
        self.config = config
        self.since = None

    def build_scene(self, builder: SceneBuilder) -> None:
        # 接收已经展开资产的声明，不读取 YAML、不加载 Isaac。
        entities = configured_entities(self.task_id, self.config.entities)
        roles = {entity.entity_id: entity.role for entity in entities}
        if roles.get(self.config.item_id) != "movable":
            raise ValueError("item_id must reference a movable entity")
        if roles.get(self.config.target_id) != "container":
            raise ValueError("target_id must reference a container entity")
        for entity in entities:
            builder.add(entity)

    def reset(self, context: TaskResetContext, rng: Random) -> None:
        self.since = None
        position = context.entity_specs[self.config.item_id].position
        dx, dy = self.config.pickup_jitter_m
        context.set_initial_pose(
            self.config.item_id,
            (position[0] + rng.uniform(-dx, dx), position[1] + rng.uniform(-dy, dy), position[2]),
        )

    def evaluate(self, state: TaskState) -> TaskResult:
        item = state["entities"][self.config.item_id]
        extent = item.get("extents", item["half_size"])
        if item["position"][2] + extent[2] < self.config.lost_height_m:
            return TaskResult(TaskStatus.FAILURE, "object_lost")
        ready = placed(item, state["entities"][self.config.target_id])
        now = state["sim_time_s"]
        self.since = (now if self.since is None else self.since) if ready else None
        if ready and now - self.since >= self.config.required_dwell_s:
            return TaskResult(TaskStatus.SUCCESS, "placed")
        return TaskResult(TaskStatus.RUNNING)

    def video_labels(self, state: TaskState) -> tuple[str, ...]:
        return (f"{self.task_id}  t={state['sim_time_s']:.2f}s",)
