from dataclasses import replace
from math import ceil, isfinite, pi
from typing import ClassVar

from rbench.env.scene.scene_types import (
    DeviceCommand,
    JointPositionCommand,
    JointVelocityCommand,
    VisualCommand,
    configured_entities,
)
from rbench.task.base import TaskResult, TaskStatus
from rbench.task.language import instruction_template
from rbench.task.registry import public_task_id
from rbench.task.shared.assembly import AssemblyTask as AssemblyTask
from rbench.task.shared.assembly import assembly_seated as assembly_seated
from rbench.task.shared.assembly import touching as touching
from rbench.task.shared.scoring import reset_scoring, scored_evaluation
from rbench.task.shared.support_geometry import asset_support_bounds

__all__ = ["OrderTask", "Task", "order_revealed"]


def order_countdown(deadline_s, now_s):
    """Visible whole seconds remaining; reaching the deadline displays zero."""
    seconds = max(0, ceil(round(deadline_s - now_s, 9)))
    if seconds > 5999:
        raise ValueError("The order screen supports countdowns up to 99:59")
    return f"{seconds // 60:02d}:{seconds % 60:02d}"


def order_revealed(state):
    order = state["order"]
    return state["entities"][order["cover_id"]]["displacement_m"] > order["reveal_threshold_m"]


class OrderTask(AssemblyTask):
    @property
    def initial_goals(self):
        return [(0, 0), (1, 1)]

    @reset_scoring
    def reset(self, context, rng):
        super().reset(context, rng)
        self.initial_order_since = None
        self.initial_order_completed_at = None

    @scored_evaluation
    def evaluate(self, state):
        if self.outcome:
            return self.outcome
        now = state["sim_time_s"]
        initial_window = now < self.config.order_update_s and not order_revealed(state)
        placement_checks = {}

        def initial_good(pair):
            i, j = pair
            good = self.placement_good(state, i, j)
            placement_checks[i, j] = good
            return good

        if self.initial_order_completed_at is None:
            if not initial_window:
                self.outcome = TaskResult(TaskStatus.FAILURE, "initial_order_incomplete")
                return self.outcome
            if all(initial_good(pair) for pair in self.initial_goals):
                if self.initial_order_since is None:
                    self.initial_order_since = now
                if now - self.initial_order_since >= self.config.required_dwell_s - 1e-8:
                    self.initial_order_completed_at = now
            else:
                self.initial_order_since = None
        return super().evaluate(state, placement_checks=placement_checks)

    def expert_targets(self, selector, state, completed, context):
        if selector != "orders":
            return super().expert_targets(selector, state, completed, context)
        order = state["order"]
        revealed = order_revealed(state)
        goals = list(order["revised_goals"] if revealed else order["initial_goals"])
        old_i, old_j = order["obsolete_pair"]
        if revealed and f"{old_i}:{old_j}" in completed:
            goals.insert(0, order["returns_pair"])
        return [
            dict(
                key=f"{i}:{j}",
                object_id=f"part{i}",
                i=i,
                j=j,
                target_id=state["assembly"]["slots"][j]["entity_id"],
            )
            for i, j in goals
        ], revealed

    config_fields = frozenset(
        (
            "assembly_kind",
            "carrier_speed_m_s",
            "departure_y_m",
            "entities",
            "order_update_s",
            "pickup_jitter_m",
            "required_dwell_s",
            "start_after_s",
            "timeout_s",
        )
    )
    kind_choices: ClassVar[set[str]] = {"revision"}

    def validate_config(self):
        super().validate_config()
        if not isfinite(self.config.order_update_s) or self.config.order_update_s < 0:
            raise ValueError("order_update_s must be finite and nonnegative")

    def update(self, state, dt):
        return (
            *super().update(state, dt),
            JointPositionCommand(
                "order_cover", 0.20 if state["sim_time_s"] >= self.config.order_update_s else 0
            ),
        )

    def active_goals(self, state):
        if not order_revealed(state):
            return list(self.initial_goals)
        goals = list(self.goals)
        if self._old_item_in_plate(state):
            goals.append((1, 2))
        return goals

    def _old_item_in_plate(self, state):
        i, j = self.initial_goals[1]
        slot = state["assembly"]["slots"][j]
        return touching(
            state, self.paths[f"part{i}"], self.paths[slot["entity_id"]] + "/" + slot["floor_part"]
        )

    def critical_items(self):
        return range(len(self.items))

    def completion_ready(self, state):
        return (
            self.initial_order_completed_at is not None
            and order_revealed(state)
            and not self._old_item_in_plate(state)
        )

    def state_fields(self):
        return {
            **super().state_fields(),
            "order": dict(
                cover_id="order_cover",
                reveal_threshold_m=0.12,
                update_s=self.config.order_update_s,
                initial_goals=list(self.initial_goals),
                revised_goals=list(self.goals),
                returns_pair=(1, 2),
                obsolete_pair=self.initial_goals[1],
                initial_completed_at_s=self.initial_order_completed_at,
                initial_stable_since_s=self.initial_order_since,
            ),
        }

    def video_labels(self, state):
        revealed = order_revealed(state)
        cover = state["entities"]["order_cover"]["displacement_m"]
        return (
            f"{self.task_id} | t={state['sim_time_s']:.2f}s | 订单 {'A+C' if revealed else 'A+B'}",
            f"滑盖实际位移 {cover:.3f}m | 揭示门槛 >0.120m | B已移出第二盘 {not self._old_item_in_plate(state)}",
        )


class Task(OrderTask):
    task_id = "W-U14"
    config_fields = OrderTask.config_fields | {"search_boxes", "return_to_source_box"}
    instruction = instruction_template("W-U14")

    def validate_config(self):
        super().validate_config()
        order_countdown(self.config.order_update_s, 0)

    @reset_scoring
    def sample_episode(self, seed):
        self.begin_episode(seed)
        self.initial_order_since = None
        self.initial_order_completed_at = None
        self._set_entities(
            configured_entities(self.task_id, self.config.entities),
            [
                dict(
                    entity_id=f"carrier{j}",
                    floor_part="body_floor",
                    yaw_rad=0,
                    moving=j < 2,
                    source=False,
                )
                for j in range(3)
            ],
            [(0, 0), (2, 1)],
            ["tile"] * 3,
            seed,
        )
        layout = self.config.get("search_boxes")
        if not layout:
            self._sample_order_layout()
            return
        specs = {entity.entity_id: entity for entity in self.definitions}
        boxes = list(layout["container_ids"])
        targets = list(layout["target_ids"])
        extras = list(layout["distractor_ids"])
        slots = list(layout["slots_m"])
        low, high = layout["count_range"]
        if (
            len(boxes) != 2
            or targets != ["part0", "part1", "part2"]
            or len(set(boxes + targets + extras)) != len(boxes + targets + extras)
            or any(name not in specs for name in boxes + targets + extras)
            or not len(targets) <= low <= high <= min(len(targets + extras), 2 * len(slots))
            or not 0 <= layout["jitter_m"] <= 0.004
        ):
            raise ValueError("invalid order search-box layout")
        rng = self.rng
        count = rng.randint(low, high)
        chosen = targets + rng.sample(extras, count - len(targets))
        rng.shuffle(chosen)
        destinations = []
        for i, box in enumerate(boxes):
            number = count // 2 + int(i < count % 2)
            destinations.extend((box, offset) for offset in rng.sample(slots, number))
        rng.shuffle(destinations)
        positions = {}
        for name, (box, offset) in zip(chosen, destinations):
            center = specs[box].position
            jitter = layout["jitter_m"]
            positions[name] = (
                center[0] + offset[0] + rng.uniform(-jitter, jitter),
                center[1] + offset[1] + rng.uniform(-jitter, jitter),
                specs[name].position[2] + center[2] - specs[boxes[0]].position[2],
            )
        self.definitions = tuple(
            replace(entity, position=positions[entity.entity_id])
            if entity.entity_id in positions
            else entity
            for entity in self.definitions
            if entity.entity_id not in extras or entity.entity_id in positions
        )
        if self.config.get("return_to_source_box", False):
            # Reserve B's original slot; no synthetic receiver object is created.
            self.return_box = min(
                boxes, key=lambda name: abs(positions["part1"][1] - specs[name].position[1])
            )
            center = specs[self.return_box].position
            self.return_offset = tuple(positions["part1"][i] - center[i] for i in (0, 1))
            self.return_yaw = (
                0.0 if abs(self.return_offset[0]) > abs(self.return_offset[1]) else pi / 2
            )
            self.slots = [dict(slot) for slot in self.slots]
            self.slots[2] = dict(
                entity_id=self.return_box,
                floor_part="Collisions/panel_0",
                yaw_rad=0,
                moving=False,
                source=False,
            )
        present = {entity.entity_id for entity in self.definitions}
        self.paths = {name: path for name, path in self.paths.items() if name in present}
        # Public episode metadata contains no target-to-box assignment. Oracle
        # experts can still read the ordinary private simulation entity state.
        self.sampled["search_item_count"] = count
        self._sample_order_layout()

    def _sample_order_layout(self):
        self.order_trays = self.rng.sample(range(2), 2)
        apple_tray, pepper_tray = self.order_trays
        self.goals = [(0, apple_tray), (2, pepper_tray)]
        screen = next((e for e in self.definitions if e.entity_id == "order_screen"), None)
        self.order_page_count = 0
        if screen is not None:
            self.order_page_count = screen.parameters["order_page_count"]
            if self.order_page_count != 2 * len(self.order_trays):
                raise ValueError("order screen must contain initial/revised pages for both layouts")

    @property
    def initial_goals(self):
        apple_tray, pepper_tray = self.order_trays
        return [(0, apple_tray), (1, pepper_tray)]

    def expert_observe(self, state, context):
        super().expert_observe(state, context)
        if "initial_wait_joint_positions" not in context:
            positions = tuple(state["robot"]["joint_pos"])
            context["initial_wait_joint_positions"] = positions
            self._initial_wait_joint_positions = positions

    def expert_targets(self, selector, state, completed, context):
        if selector not in {"initial_orders", "revised_orders"}:
            return super().expert_targets(selector, state, completed, context)
        order = state["order"]
        goals = order["initial_goals"]
        if selector == "revised_orders":
            goals = [
                order["returns_pair"],
                *(pair for pair in order["revised_goals"] if pair not in order["initial_goals"]),
            ]
        return [
            dict(
                key=f"{i}:{j}",
                object_id=f"part{i}",
                i=i,
                j=j,
                target_id=state["assembly"]["slots"][j]["entity_id"],
            )
            for i, j in goals
        ], True

    def expert_step(self, step, state):
        if step.get("skill") == "move" and step.get("target_query") == "initial_wait_pose":
            result = dict(step)
            result.pop("target_query")
            goal = step["goal"]
            result["goal"] = {
                **goal,
                "positions_rad": self._initial_wait_joint_positions[: len(goal["joint_names"])],
            }
            return result
        # Privileged geometry adaptation only; not a visual search result.
        layout = self.config.get("search_boxes")
        if self.config.get("return_to_source_box", False) and step.get("object_id") == "part1":
            if step.get("skill") == "place" and step.get("target_id") == self.return_box:
                return {
                    **step,
                    "target_query": "return_slot",
                    "settings": {
                        **step.get("settings", {}),
                        "delivery_bounds_xy_m": [-0.5, 0, -0.6, 0.6],
                        "placement_clearance_m": 0.005,
                    },
                }
            if step.get("skill") == "grasp" and order_revealed(state):
                return {
                    **step,
                    "settings": {**step.get("settings", {}), "gripper_yaw_rad": self.return_yaw},
                }
        if not layout or step.get("skill") != "grasp":
            return step
        item = state["entities"].get(step.get("object_id"))
        if item is None:
            return step
        x, y, z = item["position"]
        for name in layout["container_ids"]:
            bx, by, bz = state["entities"][name]["position"]
            if abs(x - bx) < 0.18 and abs(y - by) < 0.13 and bz < z < bz + 0.20:
                # Keep the wide hand axis away from the closest box wall.
                yaw = 0.0 if abs(x - bx) > abs(y - by) else pi / 2
                return {**step, "settings": {**step.get("settings", {}), "gripper_yaw_rad": yaw}}
        return step

    def update(self, state, dt):
        commands = super().update(state, dt)
        belts = [e for e in self.definitions if e.role == "conveyor"]
        if belts:
            # OrderTask still owns the configured cover clock. Replace only its
            # old carrier joint drives with the physical belt surface command.
            drives = [c for c in commands if isinstance(c, JointVelocityCommand)]
            commands = tuple(c for c in commands if not isinstance(c, JointVelocityCommand))
            if drives:
                commands += tuple(DeviceCommand(e.entity_id, drives[0].velocity_m_s) for e in belts)
        return (*commands, *self._order_screen_commands(state["sim_time_s"] + dt))

    def visual_commands_at_reset(self, state):
        return self._order_screen_commands(state["sim_time_s"])

    def visual_commands_at_capture(self, state):
        return self._order_screen_commands(state["sim_time_s"])

    def _order_screen_commands(self, now_s):
        if not self.order_page_count:
            return ()
        clock = order_countdown(self.config.order_update_s, now_s)
        revised = clock == "00:00"
        # Atlas columns: initial, revised, initial swapped, revised swapped.
        page = 2 * self.order_trays[0] + int(revised)
        u0, u1 = page / self.order_page_count, (page + 1) / self.order_page_count
        digits = clock.replace(":", "")
        return (
            VisualCommand(
                "order_screen",
                "order_page",
                mesh_uvs=(
                    (u0, 0),
                    (u1, 0),
                    (u1, 1),
                    (u0, 1),
                ),
            ),
            *(
                VisualCommand(
                    "order_screen",
                    f"countdown_digit{i}",
                    mesh_uvs=(
                        (int(n) / 10, 0),
                        ((int(n) + 1) / 10, 0),
                        ((int(n) + 1) / 10, 1),
                        (int(n) / 10, 1),
                    ),
                )
                for i, n in enumerate(digits)
            ),
        )

    def expert_target(self, name, state, context, step):
        if name != "return_slot":
            return super().expert_target(name, state, context, step)
        box = state["entities"][self.return_box]
        position = list(box["position"])
        position[:2] = [position[i] + self.return_offset[i] for i in (0, 1)]
        spec = next(e for e in self.definitions if e.entity_id == self.return_box)
        return {
            **box,
            "position": position,
            "floor_z": box["position"][2] + spec.parameters["support_height_m"],
            "placement_offset_m": [0, 0],
        }

    def active_goals(self, state):
        if self.config.get("return_to_source_box", False) and order_revealed(state):
            return [*self.goals, (1, 2)]
        return super().active_goals(state)

    def placement_good(self, state, i, j):
        if j == 2 and self.config.get("return_to_source_box", False):
            item = state["entities"][f"part{i}"]
            target = self.expert_target("return_slot", state, {}, {})
            position = item["position"]
            spec = next(e for e in self.definitions if e.entity_id == self.return_box)
            half = item.get("extents", item.get("half_size"))
            item_spec = next(e for e in self.definitions if e.entity_id == f"part{i}")
            bounds = asset_support_bounds(item_spec.parameters, item["rotation"], axis=2)
            bottom = -half[2] if bounds is None else float(bounds[0])
            box = state["entities"][self.return_box]
            return bool(
                i == 1
                and all(abs(position[k] - target["position"][k]) < 0.025 for k in (0, 1))
                and all(
                    abs(position[k] - box["position"][k]) + half[k]
                    < spec.parameters["half_size"][k] - 0.006
                    for k in (0, 1)
                )
                and abs(position[2] + bottom - target["floor_z"]) < 0.008
                and (
                    not item_spec.parameters.get("placement_requires_upright", True)
                    or item["rotation"][2][2] > 0.96
                )
                and sum(v * v for v in item.get("link_velocity", item["velocity"])) < 0.04**2
                and not item.get("grasped", False)
                and (item.get("contact_force_n") or {}).get("robot_n", 0) < 0.01
                and (item.get("support_contact_n") or {}).get(self.return_box, 0) > 0.05
            )

        # Product samples have different heights. Keep center-origin assets and
        # check their actual bottom against the named tray floor, not a tile's
        # historical fixed center-height interval.
        def height_bounds():
            item = state["entities"][f"part{i}"]
            slot_id = state["assembly"]["slots"][j]["entity_id"]
            slot = state["entities"][slot_id]
            specs = {e.entity_id: e for e in self.definitions}
            half_z = item.get(
                "extents", item.get("half_size", specs[f"part{i}"].parameters["half_size"])
            )[2]
            floor = slot.get(
                "floor_z", slot["position"][2] + specs[slot_id].parameters["support_height_m"]
            )
            bounds = asset_support_bounds(
                specs[f"part{i}"].parameters,
                item.get("rotation", ((1, 0, 0), (0, 1, 0), (0, 0, 1))),
                axis=2,
            )
            lowest = -half_z if bounds is None else float(bounds[0])
            center_height = floor - slot["position"][2] - lowest
            return center_height - 0.008, center_height + 0.008

        return assembly_seated(state, i, j, z_bounds=height_bounds, xy_limits_m=(0.065, 0.038))

    def expert_condition(self, name, state, context, condition):
        if name == "initial_order_complete":
            return state["order"]["initial_completed_at_s"] is not None
        if name == "order_updated":
            return order_revealed(state)
        if name == "assembly_seated":
            return self.placement_good(state, condition["i"], condition["j"])
        return super().expert_condition(name, state, context, condition)

    def video_labels(self, state):
        clock = order_countdown(self.config.order_update_s, state["sim_time_s"])
        revised = clock == "00:00"
        products = ["apple", "green pepper" if revised else "red pepper"]
        left, right = (products[self.order_trays.index(tray)] for tray in range(2))
        return (
            f"{public_task_id(self.task_id)} | t={state['sim_time_s']:.2f}s | Left: {left} | Right: {right}",
            "ORDER UPDATED | keep apple, return red pepper, add green pepper"
            if revised
            else f"Order changes in {clock} | finish the initial order before zero",
            f"Initial order completed before revision: {self.initial_order_completed_at is not None}",
        )
