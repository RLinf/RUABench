from dataclasses import replace
from math import cos, dist, pi, sin, sqrt
from typing import NamedTuple

from ruabench.core.config import as_float
from ruabench.core.language import instruction_template
from ruabench.core.types import Pose
from ruabench.env.scene.objects import rotation_matrix
from ruabench.env.scene.physics.contacts import is_contact_grasped
from ruabench.env.scene.scene_types import configured_entities
from ruabench.task.base import BaseTask as BaseTask
from ruabench.task.base import TaskResult as TaskResult
from ruabench.task.base import TaskStatus as TaskStatus
from ruabench.task.shared.clutter import add_clutter as add_clutter
from ruabench.task.shared.scoring import CumulativeSubtaskScore
from ruabench.task.shared.scoring.score_window import ScoreWindow
from ruabench.task.shared.substep_guards import substep_local_position

__all__ = ["LidPropTask", "ScoredLidPropTask"]

# Support a gravity-closing toolbox lid with a removable rigid prop.


class _WrenchStep(NamedTuple):
    """Owned measurements only. Apply them in order, stopping at the first terminal step."""

    now: float
    opened: bool
    lost: bool = False
    bearing: frozenset[str] = frozenset()
    moved: bool = False
    pinched: bool = False
    tool_on_tray: dict | None = None


class LidPropTask(BaseTask):
    task_id = "LID-PROP-01"
    instruction = "Take the wrench out of the toolbox and place it in the delivery tray."
    config_fields = frozenset(
        {
            "entities",
            "layout_randomization",
            "required_dwell_s",
            "timeout_s",
        }
    )

    def __init__(self, config):
        self.config = config
        self.sample_episode(self.configured_seed)

    @staticmethod
    def _yaw_q(q, angle):
        c, s = cos(angle / 2), sin(angle / 2)
        w, x, y, z = q
        return (c * w - s * z, c * x - s * y, c * y + s * x, c * z + s * w)

    def _world_point(self, position):
        x, y = position[0] - self.layout_anchor[0], position[1] - self.layout_anchor[1]
        c, s = cos(self.layout_yaw), sin(self.layout_yaw)
        return [
            self.layout_box[0] + c * x - s * y,
            self.layout_box[1] + s * x + c * y,
            *position[2:],
        ]

    @staticmethod
    def _pose_bounds(entity):
        rotation = rotation_matrix(entity.parameters.get("initial_orientation_wxyz", (1, 0, 0, 0)))
        half = entity.parameters["half_size"]
        return [sum(abs(rotation[i][j]) * half[j] for j in range(3)) for i in range(2)]

    @classmethod
    def _separated(cls, a, b, margin):
        ah, bh = cls._pose_bounds(a), cls._pose_bounds(b)
        return any(abs(a.position[i] - b.position[i]) >= ah[i] + bh[i] + margin for i in range(2))

    @classmethod
    def _inside_table(cls, entity, table, margin=0.005):
        half = cls._pose_bounds(entity)
        return all(
            abs(entity.position[i] - table.position[i]) + half[i] + margin
            <= table.parameters["half_size"][i]
            for i in range(2)
        )

    def sample_episode(self, seed):
        self.begin_episode(seed)
        rng = self.rng
        original = {e.entity_id: e for e in configured_entities(self.task_id, self.config.entities)}
        layout = self.config.layout_randomization
        table = original["table_support"]
        self.layout_anchor = original["box"].position

        def radians(value):
            return value * pi / 180

        for attempt in range(256):
            self.layout_yaw = radians(layout.get("box_nominal_yaw_degrees", 0)) + rng.uniform(
                -1, 1
            ) * radians(layout.box_yaw_degrees)
            self.layout_box = tuple(
                self.layout_anchor[i]
                + rng.uniform(-layout.box_translation_xy_m[i], layout.box_translation_xy_m[i])
                for i in range(2)
            )
            specs = dict(original)
            for name in ("box", "lid", "tool", "insert"):
                e = original[name]
                q = self._yaw_q(
                    e.parameters.get("initial_orientation_wxyz", (1, 0, 0, 0)), self.layout_yaw
                )
                specs[name] = replace(
                    e,
                    position=tuple(self._world_point(e.position)),
                    parameters={**e.parameters, "initial_orientation_wxyz": q},
                )
            if not self._inside_table(specs["box"], table):
                continue
            self.tool_yaw = rng.uniform(-1, 1) * radians(layout.tool_yaw_degrees)
            shift = [rng.uniform(-v, v) for v in layout.tool_translation_xy_m]
            pivot = original["tool"].position
            for name in ("tool", "insert"):
                e = original[name]
                dx, dy = e.position[0] - pivot[0], e.position[1] - pivot[1]
                c, sn = cos(self.tool_yaw), sin(self.tool_yaw)
                local = [
                    pivot[0] + shift[0] + c * dx - sn * dy,
                    pivot[1] + shift[1] + sn * dx + c * dy,
                    e.position[2],
                ]
                q = self._yaw_q(
                    e.parameters.get("initial_orientation_wxyz", (1, 0, 0, 0)),
                    self.layout_yaw + self.tool_yaw,
                )
                specs[name] = replace(
                    e,
                    position=tuple(self._world_point(local)),
                    parameters={**e.parameters, "initial_orientation_wxyz": q},
                )
            box_rotation = rotation_matrix(specs["box"].parameters["initial_orientation_wxyz"])
            inside = True
            for name in ("tool", "insert"):
                e = specs[name]
                er = rotation_matrix(e.parameters["initial_orientation_wxyz"])
                for i in range(2):
                    center = sum(
                        box_rotation[j][i] * (e.position[j] - specs["box"].position[j])
                        for j in range(3)
                    )
                    extent = sum(
                        abs(sum(box_rotation[j][i] * er[j][k] for j in range(3)))
                        * e.parameters["half_size"][k]
                        for k in range(3)
                    )
                    inside &= (
                        abs(center) + extent <= specs["box"].parameters["half_size"][i] - 0.012
                    )
            if not inside:
                continue
            occupied = [specs["box"]]
            yaws = {}
            for name in ("delivery", "long_prop", "short_prop"):
                e = original[name]
                spread = layout.translation_xy_m[name]
                for _ in range(256):
                    yaw = rng.uniform(-1, 1) * radians(layout.yaw_degrees[name])
                    regions = layout.get("prop_sampling_regions_xy_m", ())
                    if name != "delivery" and regions:
                        xmin, xmax, ymin, ymax = rng.choice(regions)
                        position = (rng.uniform(xmin, xmax), rng.uniform(ymin, ymax), e.position[2])
                    else:
                        position = (
                            *[e.position[i] + rng.uniform(-spread[i], spread[i]) for i in range(2)],
                            e.position[2],
                        )
                    q = self._yaw_q(e.parameters.get("initial_orientation_wxyz", (1, 0, 0, 0)), yaw)
                    sampled = replace(
                        e,
                        position=position,
                        parameters={**e.parameters, "initial_orientation_wxyz": q},
                    )
                    reach = sqrt(
                        sum((position[i] - layout.robot_base_xy_m[i]) ** 2 for i in range(2))
                    )
                    if (
                        self._inside_table(sampled, table)
                        and (name == "delivery" or reach <= layout.max_pickup_radius_m)
                        and all(
                            self._separated(sampled, other, layout.clearance_m)
                            for other in occupied
                        )
                    ):
                        specs[name] = sampled
                        occupied.append(sampled)
                        yaws[name] = yaw
                        break
                else:
                    break
            else:
                self.initial_yaws = yaws
                break
        else:
            raise ValueError("lid prop layout cannot fit the requested objects and clearances")
        recovery_xy = specs["long_prop"].position[:2]
        recovered = replace(
            specs["long_prop"],
            parameters={
                **specs["long_prop"].parameters,
                "initial_orientation_wxyz": Pose(
                    (0, 0, 0), tuple(specs["long_prop"].parameters["initial_orientation_wxyz"])
                )
                .compose(Pose((0, 0, 0), (sqrt(0.5), 0, 0, -sqrt(0.5))))
                .orientation_wxyz,
            },
        )
        recovery_half = self._pose_bounds(recovered)
        self.definitions, clutter = add_clutter(
            tuple(specs.values()),
            self.rng,
            self.task_id,
            reserved=[
                (-0.10, -0.07, 0.20, 0.17),
                (*recovery_xy, *(v + layout.clearance_m for v in recovery_half)),
            ],
        )
        self.specs = {e.entity_id: e for e in self.definitions}
        self._delivery_tray = None
        self.origins = {e.entity_id: e.position for e in self.definitions}
        self.sampled = {
            "seed": seed,
            "desk_clutter": clutter,
            "layout_attempts": attempt + 1,
            "box_translation_xy_m": [self.layout_box[i] - self.layout_anchor[i] for i in range(2)],
            "box_yaw_degrees": self.layout_yaw * 180 / pi,
            "tool_yaw_relative_degrees": self.tool_yaw * 180 / pi,
            "initial_positions_m": {e.entity_id: list(e.position) for e in self.definitions},
            "initial_orientations_wxyz": {
                e.entity_id: list(e.parameters.get("initial_orientation_wxyz", (1, 0, 0, 0)))
                for e in self.definitions
            },
            "selected_assets": {
                e.entity_id: e.parameters.get("usd_path")
                for e in self.definitions
                if e.parameters.get("usd_path")
            },
        }
        self.support_seen, self.unsafe_removal, self.pinch_s, self.since = False, False, 0, None
        self.used_props = set()
        self.removal_started = False
        self._substep_object_lost = False
        self._observed_motion = False
        self._pinch_failed = False
        self._latched_success = False

    def build_scene(self, builder):
        for e in self.definitions:
            builder.add(e)

    def reset(self, context, rng):
        self.support_seen, self.unsafe_removal, self.pinch_s, self.since = False, False, 0, None
        self.used_props = set()
        self.removal_started = False
        self._substep_object_lost = False
        self._observed_motion = False
        self._pinch_failed = False
        self._latched_success = False
        for e in self.definitions:
            if e.role in {"movable", "mechanism"}:
                context.set_initial_pose(
                    e.entity_id,
                    e.position,
                    e.parameters.get("initial_orientation_wxyz", (1, 0, 0, 0)),
                )

    def _substep_terminal(self):
        return (
            self._latched_success
            or self._substep_object_lost
            or self._pinch_failed
            or self.unsafe_removal
        )

    def step_substep_events(self, scene, dt, sim_time_s):
        if not self._substep_terminal():
            step = self._read_wrench_step(scene, dt, sim_time_s)
            if step is not None:
                self._apply_wrench_step(step, dt)

    def _substep_lid_open(self, scene, dt):
        return False

    def _read_wrench_step(self, scene, dt, now):
        opened = self._substep_lid_open(scene, dt)
        entities = {}
        for name, supports in (
            ("tool", ("lid", "delivery")),
            ("long_prop", ("lid", "box")),
            ("short_prop", ("lid", "box")),
        ):
            position = substep_local_position(scene, name, dt)
            if position is None:
                return
            if position[2] < 0.6:
                return _WrenchStep(now, opened, lost=True)
            obj = scene.get(name)
            if not hasattr(obj, "read_substep_support_contact"):
                return
            forces = obj.read_substep_contact_force()
            if forces is None:
                return
            entities[name] = {
                "position": position,
                "grasped": is_contact_grasped(forces),
                "contact_force_n": forces,
                "support_contact_n": {s: obj.read_substep_support_contact(s) for s in supports},
            }
        state = {"entities": entities}
        bearing, moved, pinched = self._motion(state)
        return _WrenchStep(
            now,
            opened,
            bearing=frozenset(bearing),
            moved=moved,
            pinched=pinched,
            tool_on_tray=self._tool_on_tray(scene, entities["tool"], dt),
        )

    @staticmethod
    def _tool_on_tray(scene, tool, dt):
        if tool["support_contact_n"]["delivery"] <= 0.04 or tool["grasped"]:
            return None
        _, _, rotation, velocity, _ = scene.get("tool").read_substep_kinematics(dt)
        tool["position"] = tuple(tool["position"])
        tool["rotation"] = tuple(map(tuple, rotation))
        tool["velocity"] = tuple(velocity)
        tool["contact_force_n"] = {"robot_n": tool["contact_force_n"].get("robot_n", 0.0)}
        return tool

    def _substep_delivered(self, tool):
        if tool is None:
            return False
        # The tray is static. Reuse the exact placement predicate including
        # rotated wrench extents, simultaneous release, speed and tray load.
        if getattr(self, "_delivery_tray", None) is None:
            tray = self.specs["delivery"]
            self._delivery_tray = {
                "position": tray.position,
                "rotation": rotation_matrix(
                    tray.parameters.get("initial_orientation_wxyz", (1, 0, 0, 0))
                ),
            }
        return self.tool_delivered({"entities": {"delivery": self._delivery_tray, "tool": tool}})

    def _apply_wrench_step(self, step, dt):
        if step.lost:
            self._substep_object_lost = True
            return "object_lost"
        self._record_motion(step.bearing, step.moved, step.pinched, dt)
        self._observed_motion = True
        if self.unsafe_removal:
            return "tool_removed_without_lid_support"
        if self._pinch_failed:
            return "tool_pinched_by_lid"
        self._latched_success = self._delivery_hold(
            step.now, self._substep_delivered(step.tool_on_tray)
        )
        return ""

    def _delivery_hold(self, now, delivered):
        if not delivered:
            self.since = None
            return False
        if self.since is None:
            self.since = now
        return now - self.since >= self.config.required_dwell_s

    @staticmethod
    def bearing_props(state):
        def _is_bearing(obj):
            if obj.get("grasped", False):
                return False
            forces = obj.get("contact_force_n") or {}
            if forces.get("robot_n", 0) >= 0.05:
                return False
            supports = obj.get("support_contact_n") or {}
            return supports.get("lid", 0) > 0.03 and supports.get("box", 0) > 0.1

        return {
            name for name in ("long_prop", "short_prop") if _is_bearing(state["entities"][name])
        }

    def supported(self, state):
        return bool(self.bearing_props(state))

    def update(self, state, dt):
        if not self._substep_terminal() and not self._observed_motion:
            self._record_motion(*self._motion(state), dt)
        self._observed_motion = False
        return ()

    def _motion(self, state):
        tool = state["entities"]["tool"]
        origins = getattr(self, "origins", None)
        moved = bool(
            origins
            and "tool" in origins
            and "position" in tool
            and dist(tool["position"], origins["tool"]) > 0.04
        )
        pinched = (
            tool.get("grasped", False) and (tool.get("support_contact_n") or {}).get("lid", 0) > 2
        )
        return self.bearing_props(state), moved, pinched

    def _record_motion(self, bearing, moved, pinched, dt):
        self.support_seen |= bool(bearing)
        self.used_props.update(bearing)
        if not self.removal_started and moved:
            self.removal_started = True
            self.unsafe_removal = not bearing
        self.pinch_s = self.pinch_s + dt if pinched else 0
        self._pinch_failed |= self.pinch_s > 0.3

    def _footprint(self, state, name, frame):
        obj, target = state["entities"][name], state["entities"][frame]
        rotation = target["rotation"]
        center = [
            sum(rotation[j][i] * (obj["position"][j] - target["position"][j]) for j in range(3))
            for i in range(2)
        ]
        half = self.specs[name].parameters["half_size"]
        extent = [
            sum(
                abs(sum(rotation[j][i] * obj["rotation"][j][k] for j in range(3))) * half[k]
                for k in range(3)
            )
            for i in range(2)
        ]
        return center, extent

    @staticmethod
    def _released_on(obj, support):
        supports = obj.get("support_contact_n") or {}
        forces = obj.get("contact_force_n") or {}
        return (
            not obj.get("grasped", False)
            and supports.get(support, 0) > 0.04
            and forces.get("robot_n", 0) < 0.05
            and max(abs(v) for v in obj["velocity"]) < 0.03
        )

    def tool_delivered(self, state):
        center, extent = self._footprint(state, "tool", "delivery")
        bounds = self.specs["delivery"].parameters["delivery_interior_half_size_m"]
        return all(abs(center[i]) + extent[i] <= bounds[i] for i in range(2)) and self._released_on(
            state["entities"]["tool"], "delivery"
        )

    def prop_recovered(self, state, name):
        center, extent = self._footprint(state, name, "table_support")
        bounds = self.specs["table_support"].parameters["half_size"]
        if not all(abs(center[i]) + extent[i] <= bounds[i] for i in range(2)):
            return False
        if not self._released_on(state["entities"][name], "table_support"):
            return False
        for obstacle in ("box", "delivery"):
            center, extent = self._footprint(state, name, obstacle)
            bounds = self.specs[obstacle].parameters["half_size"]
            if all(abs(center[i]) < bounds[i] + extent[i] + 0.005 for i in range(2)):
                return False
        return True

    def _failure_reason(self, state):
        if self.unsafe_removal:
            return "tool_removed_without_lid_support"
        if self._pinch_failed or self.pinch_s > 0.3:
            return "tool_pinched_by_lid"
        if getattr(self, "_substep_object_lost", False) or any(
            state["entities"][n]["position"][2] < 0.6 for n in ("tool", "long_prop", "short_prop")
        ):
            return "object_lost"
        return ""

    def _tool_outcome(self, state):
        if self._latched_success:
            return TaskStatus.SUCCESS, "tool_delivered"
        if failure := self._failure_reason(state):
            return TaskStatus.FAILURE, failure
        if self._delivery_hold(state["sim_time_s"], self.tool_delivered(state)):
            return TaskStatus.SUCCESS, "tool_delivered"
        return TaskStatus.RUNNING, ""

    def _tool_metrics(self, state):
        return {
            "prop_support_observed": float(self.support_seen),
            "lid_angle_rad": state["entities"]["lid"]["angle_rad"],
        }

    def evaluate(self, state):
        status, reason = self._tool_outcome(state)
        return TaskResult(
            status, reason, self._tool_metrics(state) if status == TaskStatus.RUNNING else {}
        )


class ScoredLidPropTask(CumulativeSubtaskScore, LidPropTask):
    """Standalone toolbox task with episode subtask credit."""

    instruction = instruction_template("LID-PROP-01")

    config_fields = LidPropTask.config_fields | {"score_open_angle_rad"}
    evaluate = BaseTask.evaluate

    def validate_config(self):
        super().validate_config()
        try:
            as_float(
                self.config.get("score_open_angle_rad", pi / 6),
                "score_open_angle_rad",
                positive=True,
            )
        except ValueError:
            raise ValueError("score_open_angle_rad must be positive and finite") from None

    def sample_episode(self, seed):
        super().sample_episode(seed)
        self.lid_opened = False
        self._latched_checks = None
        self._latched_failure = ""
        self.reset_scores()

    def reset(self, context, rng):
        super().reset(context, rng)
        self.lid_opened = False
        self._latched_checks = None
        self._latched_failure = ""
        self.reset_scores()

    def _lid_is_open(self, angle):
        return abs(angle) >= self.config.get("score_open_angle_rad", pi / 6)

    def _substep_lid_open(self, scene, dt):
        if self.lid_opened:
            return True
        read = getattr(scene.get("lid"), "read_substep_hinge", None)
        return read is not None and self._lid_is_open(read(dt)[0])

    def begin_score_window(self, length):
        if self._substep_terminal():
            return None
        return ScoreWindow(self, length, self._read_wrench_step, self._lid_prop_window)

    def _lid_prop_window(self, frames, dt):
        for step in frames:
            if self._substep_terminal():
                break
            if step is not None:
                self._apply_wrench_step(step, dt)

    def _apply_wrench_step(self, step, dt):
        self.lid_opened |= step.opened
        failure = super()._apply_wrench_step(step, dt)
        if failure or self._latched_success:
            self._latched_failure = failure
            self._latched_checks = self._checks(
                self.support_seen, self._latched_success, self._latched_success
            )
            self.record_achieved_subtasks(self._latched_checks)
        elif self.since is not None:
            self.record_achieved_subtasks({"r4": True})

    def update(self, state, dt):
        if self._latched_checks is None:
            self.lid_opened |= self._lid_is_open(state["entities"]["lid"]["angle_rad"])
        return super().update(state, dt)

    subtask_weights = {"r1": 10, "r2": 20, "r3": 25, "r4": 35, "native": 10}

    def _checks(self, supported, delivered, complete):
        return {
            "r1": self.lid_opened,
            "r2": supported,
            "r3": self.removal_started and not self.unsafe_removal,
            "r4": delivered,
            "native": complete,
        }

    def check_subtasks(self, state):
        self._score_metrics = self._tool_metrics(state)
        if self._latched_checks is not None:
            return dict(self._latched_checks), self._latched_failure
        failure = self._failure_reason(state)
        self.lid_opened |= self._lid_is_open(state["entities"]["lid"]["angle_rad"])
        delivered = self.tool_delivered(state)
        complete = not failure and self._delivery_hold(state["sim_time_s"], delivered)
        return self._checks(
            self.support_seen or self.supported(state), delivered, complete
        ), failure

    def verify(self, state, checked):
        checks, failure = checked
        if failure:
            return TaskStatus.FAILURE, failure
        if checks["native"]:
            return TaskStatus.SUCCESS, "tool_delivered"
        return TaskStatus.RUNNING, ""
