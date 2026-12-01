from copy import deepcopy
from dataclasses import replace
from math import hypot, isfinite, sqrt
from random import Random
from typing import Mapping

from rbench.env.scene.scene_types import DeviceCommand, configured_entities
from rbench.task.base import BaseTask, SubtaskChecks, TaskStatus
from rbench.task.language import instruction_template
from rbench.task.shared.assembly import AssemblyTask as AssemblyTask
from rbench.task.shared.assembly import touching
from rbench.task.shared.background_clutter import (
    entity_bounds,
    sample_background_clutter,
)
from rbench.task.shared.sampling import support_layout_fits

__all__ = ["Task"]


def _position_in_support(item, support):
    delta = tuple(a - b for a, b in zip(item["position"], support["position"]))
    rotation = support["rotation"]
    return tuple(sum(rotation[k][axis] * delta[k] for k in range(3)) for axis in range(3))


class Task(AssemblyTask):
    task_id = "W-U02"
    feed_prop_categories = {"part3": "plate", "part4": "cup"}
    # The three upright bowl assets have a root at the foot and a rim 60 mm above it.
    # Require the upper foot to enter the lower opening by at least 15 mm.
    max_foot_height_m = 0.045
    min_upper_bowl_up_dot = sqrt(0.5)  # cos(45 degrees)
    # The receiver/v2 flat floor is bounded by the inside of the wall colliders
    # at floor height. Each edge represents nx*x + ny*y <= limit in tray coordinates.
    tray_flat_floor_edges_m = (
        (1, 0, 0.1075),
        (-1, 0, 0.1093),
        (0, 1, 0.0659),
        (0, -1, 0.0681),
        (1, 1, 0.1622),
        (-1, 1, 0.1618),
        (-1, -1, 0.1636),
        (1, -1, 0.1643),
    )
    max_settle_drift_m = 0.005
    placement_scores = (
        ("large_bowl", 20),
        ("middle_bowl", 35),
        ("small_bowl", 35),
    )
    completion_points = 10

    @property
    def subtask_weights(self):
        return {**dict(self.placement_scores), "completion": self.completion_points}

    config_fields = AssemblyTask.config_fields | {
        "staging_positions_xy_m",
        "bowl_feed_y_m",
        "pickup_ready_y_m",
        "pickup_clearance_y_m",
        "receiver_x_m",
        "receiver_y_m",
    }

    def validate_config(self):
        super().validate_config()
        positions = self.config.staging_positions_xy_m
        if set(positions) != {"part0", "part1", "part2"} or any(
            len(xy) != 2 or not all(isfinite(v) for v in xy) for xy in positions.values()
        ):
            raise ValueError("staging_positions_xy_m requires three finite tabletop positions")

        for bounds in (self.config.receiver_x_m, self.config.receiver_y_m):
            if len(bounds) != 2 or not all(isfinite(v) for v in bounds) or bounds[0] > bounds[1]:
                raise ValueError("invalid receiver position range")
        windows = self.config.bowl_feed_y_m
        if (
            len(windows) != 3
            or any(
                len(band) != 2 or not all(isfinite(y) for y in band) or band[0] > band[1]
                for band in windows
            )
            or any(a[0] <= b[1] for a, b in zip(windows, windows[1:]))
            or not isfinite(self.config.pickup_ready_y_m)
            or not isfinite(self.config.pickup_clearance_y_m)
            or self.config.pickup_clearance_y_m < 0
        ):
            raise ValueError("invalid bowl arrival bands or pickup clearance")

    instruction = instruction_template("W-U02")

    def sample_episode(self, seed):
        self.begin_episode(seed)
        configured = configured_entities(self.task_id, self.config.entities)
        order = list(range(3))
        self.rng.shuffle(order)
        ys = [self.rng.uniform(*band) for band in self.config.bowl_feed_y_m]
        source_for = {item: slot for slot, item in enumerate(order)}
        feed_y = {f"part{i}": ys[source_for[i]] for i in order}
        by_id = {entity.entity_id: entity for entity in configured}
        belt = by_id["conveyor"]
        belt_top = belt.position[2] + belt.parameters["half_size"][2]
        receiver = by_id["carrier5"]
        receiver_rng = Random(f"{seed}:{self.task_id}:receiver")
        receiver = replace(
            receiver,
            position=(
                receiver_rng.uniform(*self.config.receiver_x_m),
                receiver_rng.uniform(*self.config.receiver_y_m),
                receiver.position[2],
            ),
        )
        self.required_feed_props = tuple(
            self._feed_prop(entity, category)
            for entity in configured
            if (category := self.feed_prop_categories.get(entity.entity_id))
        )
        entities = []
        for entity in configured:
            name = entity.entity_id
            if name in self.feed_prop_categories:
                continue
            if name in feed_y:
                low, _ = entity_bounds(entity)
                z = float(entity.position[2] + belt_top - low[2]) + 0.001
                entity = replace(
                    entity,
                    position=(belt.position[0], feed_y[name], z),
                )
            entities.append(receiver if name == receiver.entity_id else entity)
        belt_bounds = tuple(bound[:2] for bound in entity_bounds(belt))
        if not support_layout_fits(
            by_id["table_support"], ({receiver.entity_id: receiver},), obstacles=(belt_bounds,)
        ):
            raise ValueError("W-U02 receiving tray must fit on the table clear of the conveyor")
        if not support_layout_fits(
            belt, ({entity.entity_id: entity} for entity in entities if entity.entity_id in feed_y)
        ):
            raise ValueError("W-U02 sampled bowls must fit on the conveyor")
        slots = [
            dict(entity_id=receiver.entity_id, floor_part="body_floor", yaw_rad=0, moving=False)
        ]
        self._set_entities(
            entities,
            slots,
            [(i, 0) for i in range(3)],
            ["bowl_34", "bowl_29", "bowl_24"],
            seed,
        )
        self.sampled["feed_order"] = [f"part{i}" for i in order]
        self.sampled["receiver_xy_m"] = list(receiver.position[:2])
        self._staged_since = {}
        self._settle_anchors = {}

    @staticmethod
    def _feed_prop(entity, category):
        # Reuse the compound plate and cup geometry, including their authored
        # rest pose. The sampler seats the measured bottom directly on the belt.
        orientation = entity.parameters.get("initial_orientation_wxyz", (1, 0, 0, 0))
        parameters = dict(entity.parameters)
        parameters.pop("initial_orientation_wxyz", None)
        local = replace(entity, position=(0, 0, 0), parameters=parameters)
        lo, hi = entity_bounds(local)
        return dict(
            name=category,
            category=category,
            entity_id=entity.entity_id,
            bounds_m=[lo.tolist(), hi.tolist()],
            orientation_wxyz=orientation,
            entity={"asset_id": entity.asset_id, "parameters": parameters},
        )

    def background_clutter_spec(self):
        # Clutter is part of this task's physical feed and must satisfy its
        # queue constraints. The generic scene pass must not sample it twice.
        return None

    def scene_spec(self):
        from omegaconf import OmegaConf

        scene = super().scene_spec()
        by_id = {entity.entity_id: entity for entity in scene.entities}
        bowls = {name: by_id[name].position[1] for name in self.sampled["feed_order"]}
        entities = scene.entities
        props = ()
        clutter = self.config.get("background_clutter")
        if clutter:
            declaration = OmegaConf.to_container(clutter, resolve=True)
            belt_x = by_id["conveyor"].position[0]
            for bowl in bowls:
                lo, hi = entity_bounds(by_id[bowl])
                margin = self.config.pickup_clearance_y_m
                declaration["reserved_xy_m"].append(
                    [[float(lo[0]), float(lo[1]) - margin], [float(hi[0]), float(hi[1]) + margin]]
                )

            first, last = max(bowls.values()), min(bowls.values())

            def acceptable_queue(records):
                ys = [prop["position_m"][1] for prop in records]
                return sum(y > first for y in ys) <= 2 and min(ys) < last

            entities, record = sample_background_clutter(
                entities,
                declaration,
                self.episode_seed,
                self.task_id,
                required_items=self.required_feed_props,
                center_x_m=belt_x,
                accept=acceptable_queue,
            )
            self.sampled["background_clutter"] = record
            props = [(prop["entity_id"], prop["position_m"][1]) for prop in record["objects"]]

        ready = self.config.pickup_ready_y_m
        speed = self.config.carrier_speed_m_s
        self.sampled["feed_queue"] = [
            {
                "entity_id": name,
                "initial_y_m": y,
                "nominal_ready_s": (
                    self.config.start_after_s + (ready - y) / speed if y < ready else 0.0
                ),
            }
            for name, y in sorted([*bowls.items(), *props], key=lambda item: -item[1])
        ]
        return replace(scene, entities=entities, sampled=dict(self.sampled))

    def reset(self, context, rng):
        super().reset(context, rng)
        self._staged_since.clear()
        self._settle_anchors.clear()

    def expert_targets(self, selector, state, completed, context):
        if selector == "stage_bowls":
            return [
                dict(
                    key=name,
                    object_id=name,
                    target_id="table_support",
                    source_id="conveyor",
                )
                for name in self.sampled["feed_order"]
            ], True
        targets, finished = super().expert_targets(selector, state, completed, context)
        if selector == "assembly":
            targets = [
                dict(
                    target,
                    stage_id="table_support",
                    nest_support_id="carrier5" if target["i"] == 0 else f"part{target['i'] - 1}",
                )
                for target in targets
            ]
        return targets, finished

    def expert_target(self, name, state, context, step):
        if name == "tabletop_staging":
            target = deepcopy(state["entities"]["table_support"])
            table = next(e for e in self.definitions if e.entity_id == "table_support")
            floor_z = table.position[2] + table.parameters["half_size"][2]
            target["position"] = [*self.config.staging_positions_xy_m[step["object_id"]], floor_z]
            target["floor_z"] = floor_z
            return target
        target = super().expert_target(name, state, context, step)
        if name == "nesting_support":
            # The base bowl seeks support; upper bowls retain outer-finger clearance.
            # The measured placement check runs once the bowl is released.
            target["floor_z"] += -0.003 if step["object_id"] == "part0" else 0.020
        return target

    def expert_step(self, step, state):
        step = super().expert_step(step, state)
        if step.get("target_query") == "nesting_support" and step["object_id"] != "part0":
            # Outer fingers cannot enter the narrow inter-bowl gap. Release just
            # above the seat after measured alignment.
            step = dict(step, settings=dict(step["settings"]))
            step["settings"].update(
                release_on_support=False, stop_on_support=False, require_precise_placement=True
            )
            step["release_when"] = dict(
                name="nesting_release_clear", object_id=step["object_id"], dwell_s=0.15
            )
        return step

    def expert_condition(self, name, state, context, condition):
        if name == "assembly_seated":
            return self.placement_good(state, condition["i"], condition["j"])
        if name == "nesting_release_clear":
            item_id = condition["object_id"]
            item = state["entities"][item_id]
            support = state["entities"][f"part{int(item_id[4:]) - 1}"]
            clearance = item["position"][2] - support["position"][2] - 0.016
            return bool(
                0.014 <= clearance <= 0.026
                and all(abs(item["position"][k] - support["position"][k]) < 0.006 for k in (0, 1))
                and item["rotation"][2][2] > 0.98
                and sum(v * v for v in item.get("velocity", (0, 0, 0))) < 0.0004
            )
        if name == "bowl_staged":
            item = state["entities"][condition["object_id"]]
            target = condition["target_id"]
            xy = self.config.staging_positions_xy_m[condition["object_id"]]
            good = (
                all(abs(item["position"][i] - xy[i]) < 0.015 for i in (0, 1))
                and item.get("support_contact_n", {}).get(target, 0.0) > 0.05
                and not item.get("grasped", False)
                and (item.get("contact_force_n") or {}).get("robot_n", 0) < 0.01
                and sum(v * v for v in item.get("velocity", (0, 0, 0))) < 0.0025
            )
            key = condition["object_id"]
            if not good:
                self._staged_since.pop(key, None)
                return False
            self._staged_since.setdefault(key, state["sim_time_s"])
            return state["sim_time_s"] - self._staged_since[key] >= 0.3

        if name == "belt_pickup_ready":
            # Wait for the actual moving bowl to enter the calibrated reach window.
            return (
                state["entities"][condition["object_id"]]["position"][1]
                >= self.config.pickup_ready_y_m
            )
        return super().expert_condition(name, state, context, condition)

    def _placement(self, state, i, j):
        name = f"part{i}"
        support_name = f"part{i - 1}" if i else self.slots[j]["entity_id"]
        item = state["entities"][name]
        support = state["entities"][support_name]
        item_path = self.paths[name]
        support_path = self.paths[support_name]
        if (
            item.get("grasped", False)
            or touching(state, item_path, self.robot_path)
            or hypot(*(a - b for a, b in zip(item["link_velocity"], support["velocity"]))) >= 0.05
        ):
            return None

        foot_x, foot_y, foot_z = _position_in_support(item, support)
        up_dot = item["rotation"][2][2]
        if not i:
            if (
                up_dot > 0
                and self._inside_tray_floor(foot_x, foot_y)
                and self._touching_receiver_inside(state, j, item_path, support_path, support)
            ):
                return foot_x, foot_y, foot_z
            return None
        if (
            0 < foot_z <= self.max_foot_height_m
            and up_dot > self.min_upper_bowl_up_dot
            and touching(state, item_path, support_path)
        ):
            return foot_x, foot_y, foot_z
        return None

    def _inside_tray_floor(self, x, y):
        return all(nx * x + ny * y <= limit for nx, ny, limit in self.tray_flat_floor_edges_m)

    def _touching_receiver_inside(self, state, j, item_path, tray_path, tray):
        floor_path = tray_path + "/" + self.slots[j]["floor_part"]
        if "contact_points" not in state:
            # Older recorded states only identify the colliders.
            return touching(state, item_path, floor_path)

        position, rotation = tray["position"], tray["rotation"]
        for target, surface, point, normal in state["contact_points"]:
            if target != item_path and not target.startswith(item_path + "/"):
                continue
            floor = surface == floor_path or surface.startswith(floor_path + "/")
            wall = surface.startswith(tray_path + "/body_wall_")
            if not (floor or wall):
                continue
            delta = tuple(a - b for a, b in zip(point, position))
            normal_z = sum(normal[k] * rotation[k][2] for k in range(3))
            if floor and normal_z > 0:
                x, y = (sum(delta[k] * rotation[k][axis] for k in range(3)) for axis in range(2))
                if self._inside_tray_floor(x, y):
                    return True
            if wall:
                # Discard the vertical component before testing if the wall faces inward.
                outward = sum(a * b for a, b in zip(delta, normal)) - normal_z * sum(
                    delta[k] * rotation[k][2] for k in range(3)
                )
                if outward < 0 or (normal_z > 0 and outward <= 1e-6):
                    return True
        return False

    def placement_good(self, state, i, j):
        return self._placement(state, i, j) is not None

    def evaluate(self, state):
        if self.outcome:
            return self.outcome
        # AssemblyTask.evaluate also advances placement timers. Use the shared task pipeline.
        result = BaseTask.evaluate(self, state)
        if result.status != TaskStatus.RUNNING:
            self.outcome = result
        return result

    def check_subtasks(self, state) -> SubtaskChecks:
        entities = state["entities"]
        checks = {}
        for i, j in self.active_goals(state):
            key = i, j
            position = None
            if not i:
                position = self._placement(state, i, j)
            elif checks[i - 1, j]:
                tray = entities[self.slots[j]["entity_id"]]
                x, y, _ = _position_in_support(entities[f"part{i}"], tray)
                if self._inside_tray_floor(x, y):
                    position = self._placement(state, i, j)
            if position is None:
                self._settle_anchors.pop(key, None)
                checks[key] = False
                continue
            anchor = self._settle_anchors.setdefault(key, position)
            settled = hypot(*(a - b for a, b in zip(position, anchor))) <= self.max_settle_drift_m
            if not settled:
                self._settle_anchors.pop(key)
            checks[key] = settled
        stable, failure = self._check_placement_progress(state, placement_checks=checks)
        # On an early failure, still credit valid placements using their existing timers.
        subtasks = {
            self.placement_scores[i][0]: good
            and (
                stable[i, j]
                if (i, j) in stable
                else self._placement_stable(f"part_{i}_slot_{j}", state["sim_time_s"])
            )
            for (i, j), good in checks.items()
        }
        return subtasks, failure

    def verify(self, state, checked: SubtaskChecks) -> tuple[TaskStatus, str]:
        subtasks, failure = checked
        if failure:
            return TaskStatus.FAILURE, failure
        if all(subtasks.values()) and self.completion_ready(state):
            return TaskStatus.SUCCESS, "assembly_complete"
        return TaskStatus.RUNNING, ""

    def calculate_score(
        self, subtasks: Mapping[str, bool], status: TaskStatus
    ) -> tuple[int, Mapping[str, float]]:
        metrics = {
            f"score_{name}": points if subtasks[name] else 0
            for name, points in self.placement_scores
        }
        metrics["score_completion"] = self.completion_points if status == TaskStatus.SUCCESS else 0
        return sum(metrics.values()), metrics

    def source_departed(self, state, i):
        bowl = f"part{i}"
        return state["entities"][bowl]["position"][1] > self.config.departure_y_m and touching(
            state, self.paths[bowl], self.paths["conveyor"]
        )

    def update(self, state, dt):
        belts = [e for e in self.definitions if e.role == "conveyor"]
        if not belts:
            return super().update(state, dt)
        speed = (
            self.config.carrier_speed_m_s
            if state["sim_time_s"] >= self.config.start_after_s
            else 0.0
        )
        if speed == self.last_speed:
            return ()
        self.last_speed = speed
        return tuple(DeviceCommand(e.entity_id, speed) for e in belts)
