"""Experimental long-horizon tasks using continuous source-task processes."""

from math import dist

from rbench.env.scene.scene_types import DeviceCommand
from rbench.motion.geometry import rotation_distance
from rbench.motion.types import Pose
from rbench.task.base import TaskResult, TaskStatus
from rbench.task.language import instruction_template
from rbench.task.shared.composition import grasped_with_contact
from rbench.task.shared.predicates import supported
from rbench.task.tasks.l_distill_01 import Task as DistillationTask


class ConveyorDistillTask(DistillationTask):
    _language_enabled = True
    task_id = "CONVEYOR-DISTILL-01"
    instruction = instruction_template("CONVEYOR-DISTILL-01")
    config_fields = DistillationTask.config_fields | {
        "supply_speed_m_s",
        "supply_departure_y_m",
    }

    def __init__(self, config):
        super().__init__(config)
        self.instruction = self.instructions[0]
        self.received = set()
        self._last_supply_speed = None

    def sample_episode(self, seed):
        super().sample_episode(seed)
        self.received = set()
        self._last_supply_speed = None

    def reset(self, context, rng):
        super().reset(context, rng)
        self.received = set()
        self._last_supply_speed = None

    def expert_target(self, name, state, context, step):
        if name in {"receiver_translation", "receiver_gripper_turn"}:
            return list(step["position_m"])
        if name == "temporary_waste_cache":
            table = state["entities"]["table_support"]
            return {**table, "position": (-0.24, -0.08, table["floor_z"])}
        return super().expert_target(name, state, context, step)

    def expert_step(self, step, state):
        query = step.get("target_query")
        if query in {"receiver_translation", "receiver_gripper_turn"}:
            item = state["entities"][step["object_id"]]
            prepared = dict(step)
            if query == "receiver_translation":
                prepared["orientation_wxyz"] = item["orientation_wxyz"]
            else:
                hand = Pose((0, 0, 0), tuple(state["robot"]["hand_quaternion"]))
                desired = Pose((0, 0, 0), tuple(step["orientation_wxyz"]))
                body = Pose((0, 0, 0), tuple(item["orientation_wxyz"]))
                prepared["orientation_wxyz"] = (
                    desired.compose(hand.inverse()).compose(body).orientation_wxyz
                )
            return prepared
        return super().expert_step(step, state)

    def expert_condition(self, name, state, context, condition):
        if name in {"receiver_at_waypoint", "receiver_hand_at_waypoint"}:
            item = state["entities"][condition["object_id"]]
            ready = (
                item.get("grasped", False)
                and item["rotation"][2][2] >= 0.97
                and dist(item["position"], condition["position_m"])
                < condition.get("radius_m", 0.025)
            )
            if name == "receiver_hand_at_waypoint":
                ready = (
                    ready
                    and rotation_distance(
                        state["robot"]["hand_quaternion"], condition["orientation_wxyz"]
                    )
                    < 0.10
                )
            if condition.get("require_flow", False):
                label = "work" if condition["object_id"] in self.config.work_ids else "waste"
                ready = ready and state["process"]["geometry"].get("distill_receiver") == label
            return ready
        if name == "receiver_parked":
            item = state["entities"][condition["object_id"]]
            return (
                supported(
                    state,
                    condition["object_id"],
                    condition["target_id"],
                    radius=0.02,
                    height=0.015,
                )
                and item["rotation"][2][2] >= 0.99
            )
        return super().expert_condition(name, state, context, condition)

    def update(self, state, dt):
        for name in (*self.config.work_ids, self.config.heads_id):
            if grasped_with_contact(state["entities"][name]):
                self.received.add(name)
        commands = super().update(state, dt)
        speed = self.config.supply_speed_m_s
        if speed != getattr(self, "_last_supply_speed", None):
            self._last_supply_speed = speed
            return (*commands, DeviceCommand("conveyor", speed))
        return commands

    def evaluate(self, state):
        for name in (*self.config.work_ids, self.config.heads_id):
            if (
                name not in self.received
                and state["entities"][name]["position"][1] > self.config.supply_departure_y_m
            ):
                return TaskResult(TaskStatus.FAILURE, "receiver_missed_supply_window")
        result = super().evaluate(state)
        if result.status == TaskStatus.SUCCESS and len(self.received) != 2:
            return TaskResult(TaskStatus.RUNNING, metrics=result.metrics)
        return result
