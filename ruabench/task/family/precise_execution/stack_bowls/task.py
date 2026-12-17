from dataclasses import replace
from math import hypot, isfinite, sqrt
from random import Random
from typing import Mapping

import numpy as np

from ruabench.core.language import instruction_template
from ruabench.core.layout import Region2D
from ruabench.env.scene.scene_types import DeviceCommand, configured_entities
from ruabench.task.base import BaseTask, SubtaskChecks, TaskStatus
from ruabench.task.shared.assembly import AssemblyTask as AssemblyTask
from ruabench.task.shared.assembly import touching
from ruabench.task.shared.background_clutter import (
    entity_bounds,
    sample_background_clutter,
)
from ruabench.task.shared.sampling import support_layout_fits
from ruabench.task.shared.scoring.score_window import ScoreWindow

__all__ = ["Task"]


def _position_in_support(item, support):
    delta = tuple(a - b for a, b in zip(item["position"], support["position"]))
    rotation = support["rotation"]
    return tuple(sum(rotation[k][axis] * delta[k] for k in range(3)) for axis in range(3))


class Task(AssemblyTask):
    task_id = "W-U02"
    sampling_namespace = task_id
    clamp_receiver_clearance = False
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
        receiver_rng = Random(f"{seed}:{self.sampling_namespace}:receiver")
        receiver_region = Region2D(*self.config.receiver_x_m, *self.config.receiver_y_m)
        receiver = replace(
            receiver,
            position=(
                *receiver_region.sample_xy(receiver_rng),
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
        if self.clamp_receiver_clearance and not support_layout_fits(
            by_id["table_support"], ({receiver.entity_id: receiver},), obstacles=(belt_bounds,)
        ):
            # When the upper edge of receiver_x_m slightly grazes the conveyor clearance
            # margin, clamp receiver X inward within receiver_x_m while leaving all
            # originally valid seeds (including seed 0) bit-identical.
            _, r_hi = entity_bounds(receiver)
            max_clear_x = (
                float(belt_bounds[0][0]) - 0.02 - float(r_hi[0] - receiver.position[0]) - 1e-4
            )
            min_cfg_x = float(min(self.config.receiver_x_m))
            if min_cfg_x <= max_clear_x < receiver.position[0]:
                clamped = replace(
                    receiver,
                    position=(max_clear_x, receiver.position[1], receiver.position[2]),
                )
                if support_layout_fits(
                    by_id["table_support"],
                    ({clamped.entity_id: clamped},),
                    obstacles=(belt_bounds,),
                ):
                    receiver = clamped
                    entities = [
                        receiver if entity.entity_id == receiver.entity_id else entity
                        for entity in entities
                    ]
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
                self.sampling_namespace,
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
        self._substep_lost = False
        super().reset(context, rng)
        self._critical_parts = tuple(f"part{i}" for i in self.critical_items())
        self._staged_since.clear()
        self._settle_anchors.clear()

    def step_substep_events(self, scene, dt, sim_time_s):
        from ruabench.task.shared.substep_guards import check_substep_min_z

        if self.object_loss_z_m is not None and not self._substep_lost:
            self._substep_lost = (
                check_substep_min_z(scene, self._critical_parts, self.object_loss_z_m, dt)
                is not None
            )

        if self._substep_lost or self.outcome:
            return
        # A support break invalidates that bowl and every bowl above it.
        # Reuse the snapshot predicates, including the dual-arm release check.
        names = (*self._critical_parts, self.slots[0]["entity_id"])
        state = scene.read_substep_state(names, dt, sim_time_s, contacts=True)
        for name in self._critical_parts:
            item = state["entities"][name]
            if "link_velocity" not in item:
                item["link_velocity"] = scene.get(name).substep_link_velocity(item)
        if self._belt_exit(state):
            Task.evaluate(self, state)
            return
        ready = True
        for (i, j), good in self._settled_placements(state).items():
            key = f"part_{i}_slot_{j}"
            if good:
                since = self.since.setdefault(key, sim_time_s)
                ready &= sim_time_s - since >= self.config.required_dwell_s - 1e-8
            else:
                self.since.pop(key, None)
                ready = False
        if ready:
            # Preserve the first complete stack until the next snapshot.
            Task.evaluate(self, state)

    @classmethod
    def _tray_floor_arrays(cls):
        cached = cls.__dict__.get("_cached_tray_floor_arrays")
        edges = cls.tray_flat_floor_edges_m
        if cached is None or cached[0] != edges:
            normals = np.asarray([(nx, ny) for nx, ny, _ in edges], dtype=np.float64)
            limits = np.asarray([limit for _, _, limit in edges], dtype=np.float64)
            cached = (edges, normals, limits)
            cls._cached_tray_floor_arrays = cached
        return cached[1], cached[2]

    @staticmethod
    def _substep_grasped(entity):
        return bool(entity.get("grasped", False))

    def begin_score_window(self, length):
        if self.task_id not in ("W-U02", "W-U02-DUAL"):
            return None
        if getattr(self, "_substep_lost", False) or self.outcome:
            return None
        critical = getattr(self, "_critical_parts", None)
        if critical is None:
            critical = tuple(f"part{i}" for i in self.critical_items())
        tray_id = self.slots[0]["entity_id"]
        names = (*critical, tray_id)

        def observe(scene, dt, now):
            return self._read_bowl_substep(scene, names, critical, dt, now)

        return ScoreWindow(
            self,
            length,
            observe,
            lambda frames, dt: self._bowl_window(frames, critical, tray_id, dt),
        )

    def _outside_tray_sample(self, scene, critical, tray_id, dt):
        """Reject only impossible bottom placements, keeping every critical height."""
        objects = getattr(scene, "objects", None)
        if objects is None or "part0" not in critical:
            return None
        if not self.goals or self.goals[0] != (0, 0) or any(j for _, j in self.goals):
            return None
        bodies = tuple(objects.get(n) for n in (*critical, tray_id))
        if not all(
            getattr(obj, "body", None) is not None and hasattr(obj, "read_substep_kinematics")
            for obj in bodies
        ):
            return None
        offset = getattr(getattr(scene, "loader", None), "offset", (0.0, 0.0, 0.0))
        positions = {}
        for name, obj in zip((*critical, tray_id), bodies, strict=True):
            position, _, rotation, _, _ = obj.read_substep_kinematics(dt)
            positions[name] = {"position": tuple(v - o for v, o in zip(position, offset))}
        tray = positions[tray_id]
        tray["rotation"] = rotation
        x, y, _ = _position_in_support(positions["part0"], tray)
        # A bowl passing the exit still needs its belt contact checked outside the tray.
        if self._inside_tray_floor(x, y) or self._past_exit(positions):
            return None
        return {"outside_tray": True, "entities": positions}

    def _read_bowl_substep(self, scene, names, critical, dt, now):
        if not hasattr(scene, "read_substep_state"):
            from ruabench.task.shared.substep_guards import substep_local_position

            heights = tuple(
                pos[2] if (pos := substep_local_position(scene, name, dt)) is not None else None
                for name in critical
            )
            return (now, heights)
        if self.task_id == "W-U02":
            outside = self._outside_tray_sample(scene, critical, names[-1], dt)
            if outside is not None:
                return outside
        state = scene.read_substep_state(names, dt, now, contacts=True)
        # Some scene readers reuse entity dictionaries across substeps.
        entities = {name: dict(state["entities"][name]) for name in names}
        state = dict(
            state, entities=entities, contact_pairs=tuple(state.get("contact_pairs") or ())
        )
        for name in critical:
            item = entities[name]
            if "link_velocity" not in item:
                obj = scene.get(name)
                link_vel = getattr(obj, "substep_link_velocity", None)
                item["link_velocity"] = link_vel(item) if link_vel is not None else item["velocity"]
        return state

    def _bowl_window(self, frames, critical, tray_id, dt):
        if not frames:
            return
        if isinstance(frames[0], tuple):
            if self.object_loss_z_m is not None:
                for _, heights in frames:
                    if any(h is not None and h < self.object_loss_z_m for h in heights):
                        self._substep_lost = True
                        return
            return

        n_frames = len(frames)
        loss_z = self.object_loss_z_m
        first_drop = n_frames
        if loss_z is not None:
            heights = np.asarray(
                [[s["entities"][n]["position"][2] for n in critical] for s in frames],
                dtype=np.float64,
            )
            dropped = (heights < loss_z).any(axis=1)
            if dropped.any():
                first_drop = int(np.flatnonzero(dropped)[0])

        if first_drop == 0:
            self._substep_lost = True
            return

        valid_frames = frames[:first_drop]
        goals = self.goals
        if (
            goals
            and goals[0] == (0, 0)
            and all(j == 0 for _, j in goals)
            and "part0" in valid_frames[0]["entities"]
            and not any(s.get("outside_tray") for s in valid_frames)
        ):
            t_count = len(valid_frames)
            p0_pos = np.empty((t_count, 3), dtype=np.float64)
            tr_pos = np.empty((t_count, 3), dtype=np.float64)
            tr_rot = np.empty((t_count, 3, 3), dtype=np.float64)
            p0_lv = np.empty((t_count, 3), dtype=np.float64)
            tr_vel = np.empty((t_count, 3), dtype=np.float64)
            p0_up = np.empty(t_count, dtype=np.float64)
            p0_grasped = np.empty(t_count, dtype=bool)
            for t, state in enumerate(valid_frames):
                ents = state["entities"]
                p0 = ents["part0"]
                tr = ents[tray_id]
                p0_pos[t] = p0["position"]
                tr_pos[t] = tr["position"]
                tr_rot[t] = tr["rotation"]
                p0_lv[t] = p0["link_velocity"]
                tr_vel[t] = tr["velocity"]
                p0_up[t] = p0["rotation"][2][2]
                p0_grasped[t] = self._substep_grasped(p0)

            dv = p0_lv - tr_vel
            slow = (dv * dv).sum(axis=1) < (0.05 + 1e-9) ** 2
            delta = p0_pos - tr_pos
            foot_xy = np.einsum("tki,tk->ti", tr_rot[:, :, :2], delta)
            normals, limits = self._tray_floor_arrays()
            in_tray = (foot_xy @ normals.T <= limits + 1e-9).all(axis=1)
            p0_candidates = (~p0_grasped) & slow & (p0_up > 0.0) & in_tray
        else:
            p0_candidates = None

        required_dwell = self.config.required_dwell_s - 1e-8
        for t, state in enumerate(valid_frames):
            if self._belt_exit(state):
                Task.evaluate(self, state)
                if self.outcome:
                    return
                continue
            if state.get("outside_tray") or (p0_candidates is not None and not p0_candidates[t]):
                if self._settle_anchors or self.since:
                    for i, j in goals:
                        self._settle_anchors.pop((i, j), None)
                        self.since.pop(f"part_{i}_slot_{j}", None)
                continue
            now = state["sim_time_s"]
            ready = True
            for (i, j), good in self._settled_placements(state).items():
                key = f"part_{i}_slot_{j}"
                if good:
                    since = self.since.setdefault(key, now)
                    ready &= now - since >= required_dwell
                else:
                    self.since.pop(key, None)
                    ready = False
            if ready:
                # Preserve the first complete stack until the next snapshot.
                Task.evaluate(self, state)
                if self.outcome:
                    if first_drop < n_frames:
                        self._substep_lost = True
                    return

        if first_drop < n_frames:
            self._substep_lost = True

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

    def _settled_placements(self, state):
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
        return checks

    def check_subtasks(self, state) -> SubtaskChecks:
        checks = self._settled_placements(state)
        if getattr(self, "_substep_lost", False):
            stable, failure = {}, "object_lost"
        else:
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

    def _past_exit(self, entities):
        departure = self.config.departure_y_m
        return departure is not None and any(
            entities[f"part{i}"]["position"][1] > departure for i, _ in self.goals
        )

    def _belt_exit(self, state):
        return self._past_exit(state["entities"]) and any(
            self.source_departed(state, i) for i, _ in self.goals
        )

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
