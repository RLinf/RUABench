from copy import deepcopy
from dataclasses import replace
from math import atan2, cos, dist, isfinite, pi, sin, sqrt

from rbench.env.scene.objects import _rotation_matrix
from rbench.env.scene.scene_types import configured_entities
from rbench.motion.types import Pose
from rbench.task.base import BaseTask as BaseTask
from rbench.task.base import TaskResult as TaskResult
from rbench.task.base import TaskStatus as TaskStatus
from rbench.task.shared.clutter import add_clutter as add_clutter
from rbench.task.shared.cumulative_score import CumulativeSubtaskScore

__all__ = ["LidPropTask", "ScoredLidPropTask"]

# Support a gravity-closing toolbox lid with a removable rigid prop.


class LidPropTask(BaseTask):
    task_id = "LID-PROP-01"
    instruction = "Take the wrench out of the toolbox and place it in the delivery tray."
    config_fields = frozenset(
        {
            "entities",
            "layout_randomization",
            "required_dwell_s",
            "timeout_s",
            "expert_prop_offset_box_m",
            "expert_prop_orientation_wxyz",
            "expert_recovery_clearance_height_m",
            "expert_recovery_position_xy_m",
            "expert_tool_lift_free_path",
            "expert_tool_preserve_orientation",
            "expert_recovery_joint_reset",
            "expert_recovery_joint_positions_rad",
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
        rotation = _rotation_matrix(entity.parameters.get("initial_orientation_wxyz", (1, 0, 0, 0)))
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
            box_rotation = _rotation_matrix(specs["box"].parameters["initial_orientation_wxyz"])
            inside = True
            for name in ("tool", "insert"):
                e = specs[name]
                er = _rotation_matrix(e.parameters["initial_orientation_wxyz"])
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
                    recovery = self.config.get("expert_recovery_position_xy_m")
                    recovery_clear = True
                    if name == "short_prop" and recovery is not None:
                        # Reserve the full laid-down long-rod footprint, including
                        # its sampled yaw, for the final recovery operation.
                        recovered = replace(
                            specs["long_prop"],
                            position=tuple(
                                self._world_point([*recovery, specs["long_prop"].position[2]])
                            ),
                            parameters={
                                **specs["long_prop"].parameters,
                                "initial_orientation_wxyz": Pose(
                                    (0, 0, 0),
                                    tuple(
                                        specs["long_prop"].parameters["initial_orientation_wxyz"]
                                    ),
                                )
                                .compose(Pose((0, 0, 0), (sqrt(0.5), 0, 0, -sqrt(0.5))))
                                .orientation_wxyz,
                            },
                        )
                        recovery_clear = self._separated(sampled, recovered, layout.clearance_m)
                    if (
                        recovery_clear
                        and self._inside_table(sampled, table)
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
        recovery = self.config.get("expert_recovery_position_xy_m")
        recovery_xy = (
            specs["long_prop"].position[:2]
            if recovery is None
            else self._world_point([*recovery, 0])[:2]
        )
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
        self._recovery_placement_orientation = None
        self.removal_started = False

    def expert_step(self, step, state):
        result = deepcopy(step)
        if result.get("target_query") in {"tool_exit", "tool_clear_rim", "tool_center_clear"}:
            result["orientation_path_tolerance_rad"] = 0.20
            # Extract the tool without treating the surrounding box as a
            # permitted held-object contact; the insert remains a support.
            result["contacts"] = [pair for pair in result.get("contacts", []) if pair[0] != "box"]
        if result.get("object_id") == "tool":
            if result.get("skill") in {"grasp", "place"}:
                result.setdefault("settings", {})["gripper_closing_effort_n"] = 10.0
            elif result.get("skill") == "move_object":
                result["gripper_closing_effort_n"] = 10.0
        if (
            self.config.get("expert_tool_lift_free_path", False)
            and result.get("skill") == "move_object"
            and result.get("object_id") == "tool"
        ):
            result.pop("linear_axis", None)
            if self.config.get("expert_tool_preserve_orientation", False):
                result.pop("orientation_wxyz", None)
        clearance = self.config.get("expert_recovery_clearance_height_m")
        if (
            clearance is not None
            and self.removal_started
            and result.get("skill") == "move_object"
            and result.get("object_id") == "long_prop"
            and result.get("position_m", [0, 0, clearance])[2] < clearance
        ):
            # Clear the upper end from the lid before lifting. Pulling upward
            # while both end caps bear load wedges the prop and loses the grip.
            result.pop("position_m")
            result["target_query"] = "recovery_unwedge"
            result.pop("linear_axis", None)
            result["time_scale"] = 4
            result.pop("orientation_wxyz", None)
        if (
            self.removal_started
            and result.get("skill") == "move_object"
            and result.get("object_id") == "long_prop"
            and result.get("position_m", [0, 0, 0])[2] >= 1.1
        ):
            # Once upright, lift above the box rim before rotating sideways.
            result["time_scale"] = 3
            result.pop("position_m")
            result["target_query"] = "recovery_lift"
            result["linear_axis"] = "z"
            result.pop("orientation_wxyz", None)
        if "position_m" in result:
            result["position_m"] = self._world_point(result["position_m"])
        if "orientation_wxyz" in result:
            result["orientation_wxyz"] = self._yaw_q(result["orientation_wxyz"], self.layout_yaw)
        settings = result.get("settings", {})
        if "pre_grasp_waypoints_m" in settings:
            settings["pre_grasp_waypoints_m"] = [
                self._world_point(p) for p in settings["pre_grasp_waypoints_m"]
            ]
        if "retreat_xy_m" in settings:
            settings["retreat_xy_m"] = self._world_point(settings["retreat_xy_m"])
        if "grasp_offset_xy_m" in settings:
            x, y = settings["grasp_offset_xy_m"]
            c, sn = cos(self.layout_yaw), sin(self.layout_yaw)
            settings["grasp_offset_xy_m"] = [c * x - sn * y, sn * x + c * y]
        if "grasp_orientation_wxyz" in settings and settings.get("grasp_frame") != "hinge":
            yaw = self.layout_yaw
            if result.get("skill") == "grasp" and result.get("object_id") == "tool":
                yaw += self.tool_yaw
            if (
                result.get("skill") == "grasp"
                and result.get("object_id") == "long_prop"
                and settings.get("lift_after_grasp")
            ):
                yaw = self.initial_yaws["long_prop"]
            settings["grasp_orientation_wxyz"] = self._yaw_q(
                settings["grasp_orientation_wxyz"], yaw
            )
        if (
            result.get("skill") == "grasp"
            and result.get("object_id") == "long_prop"
            and not settings.get("lift_after_grasp", True)
        ):
            rod = state["entities"]["long_prop"]
            q = rod.get(
                "orientation_wxyz", self.specs["long_prop"].parameters["initial_orientation_wxyz"]
            )
            settings["grasp_orientation_wxyz"] = (
                Pose((0, 0, 0), tuple(q))
                .compose(Pose((0, 0, 0), (sqrt(0.5), 0, -sqrt(0.5), 0)))
                .orientation_wxyz
            )
            # Grip nearer the rod COM to reduce gravity torque during lay-down.
            settings["grasp_tool_offset_m"] = (0.04, 0, -0.035)
        if "gripper_yaw_rad" in settings:
            settings["gripper_yaw_rad"] += self.layout_yaw
        if "placement_yaw_rad" in settings:
            settings["placement_yaw_rad"] += (
                self.initial_yaws["delivery"]
                if result.get("target_id") == "delivery"
                else self.layout_yaw
            )
        if result.get("skill") == "place" and result.get("object_id") == "long_prop":
            settings["transport_height_m"] = 1.03
            settings["retreat_height_m"] = 1.08
            # The off-centre rod slipped by 29 degrees during a fast transfer.
            # Slow the held placement too, not only the preceding recovery lift.
            if result.get("target_query") == "recovery_site":
                settings["held_time_scale"] = 4.0
                # Correct orientation in small steps using the measured grip.
                settings["placement_rotation_step_rad"] = 0.2
        if result.get("skill") == "move_object" and "orientation_wxyz" not in result:
            result["orientation_wxyz"] = list(
                state["entities"][result["object_id"]]["orientation_wxyz"]
            )
        if result.get("target_query") == "recovery_flatten":
            # Rotate above the cleared pickup side before translating toward
            # the cluttered recovery site. These are measured world poses.
            target = self.expert_target("recovery_site", state, {}, result)
            result["orientation_wxyz"] = target["placement_orientation_wxyz"]
            # The subsequent placement must keep the flatten waypoint's
            # symmetric choice, rather than selecting another half-turn.
            self._recovery_placement_orientation = tuple(result["orientation_wxyz"])
        if result.get("target_query") == "recovery_unwedge":
            rod = state["entities"]["long_prop"]
            rotation = rod["rotation"]
            yaw = atan2(rotation[1][0], rotation[0][0])
            candidates = [
                (cos((yaw + i * pi / 2) / 2), 0, 0, sin((yaw + i * pi / 2) / 2)) for i in range(4)
            ]
            target = self.expert_target("recovery_unwedge", state, {}, result)
            grip = Pose(
                tuple(state["robot"]["hand_position"]), tuple(state["robot"]["hand_quaternion"])
            ).relative_to(Pose(tuple(rod["position"]), tuple(rod["orientation_wxyz"])))
            robot = self.specs["panda"].position
            box = state["entities"]["box"]
            lateral = [box["rotation"][i][1] for i in range(3)]
            side = (
                1
                if sum((rod["position"][i] - box["position"][i]) * lateral[i] for i in range(3))
                >= 0
                else -1
            )

            # Approach from the nearest box side. Facing the robot directly
            # routed the forearm through the raised lid despite a reachable IK.
            def clearance(q):
                hand = Pose(tuple(target), q).compose(grip).position_m
                outward = side * sum((hand[i] - box["position"][i]) * lateral[i] for i in range(3))
                return (-outward, dist(hand, robot))

            result["orientation_wxyz"] = min(
                candidates,
                key=clearance,
            )
        return result

    def build_scene(self, builder):
        for e in self.definitions:
            builder.add(e)

    def reset(self, context, rng):
        self.support_seen, self.unsafe_removal, self.pinch_s, self.since = False, False, 0, None
        self.used_props = set()
        self._recovery_placement_orientation = None
        self.removal_started = False
        for e in self.definitions:
            if e.role in {"movable", "mechanism"}:
                context.set_initial_pose(
                    e.entity_id,
                    e.position,
                    e.parameters.get("initial_orientation_wxyz", (1, 0, 0, 0)),
                )

    @staticmethod
    def bearing_props(state):
        return {
            name
            for name in ("long_prop", "short_prop")
            if not state["entities"][name].get("grasped", False)
            and (state["entities"][name].get("contact_force_n") or {}).get("robot_n", 0) < 0.05
            and state["entities"][name].get("support_contact_n", {}).get("lid", 0) > 0.03
            and state["entities"][name].get("support_contact_n", {}).get("box", 0) > 0.1
        }

    def supported(self, state):
        return bool(self.bearing_props(state))

    def update(self, state, dt):
        self.support_seen |= self.supported(state)
        self.used_props.update(self.bearing_props(state))
        tool = state["entities"]["tool"]
        if not self.removal_started and dist(tool["position"], self.origins["tool"]) > 0.04:
            self.removal_started = True
            if not self.supported(state):
                self.unsafe_removal = True
        pinched = tool.get("grasped", False) and tool.get("support_contact_n", {}).get("lid", 0) > 2
        self.pinch_s = self.pinch_s + dt if pinched else 0
        return ()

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
        return (
            not obj.get("grasped", False)
            and obj.get("support_contact_n", {}).get(support, 0) > 0.04
            and (obj.get("contact_force_n") or {}).get("robot_n", 0) < 0.05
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

    def expert_target(self, name, state, context, step):
        if name == "tool_center_clear":
            tool = state["entities"]["tool"]["position"]
            return context.setdefault(
                "tool_center_clear_position",
                [
                    tool[0],
                    tool[1],
                    tool[2] + 0.025,
                ],
            )
        if name == "tool_clear_rim":
            p = state["entities"]["tool"]["position"]
            return context.setdefault(
                "tool_clear_rim_position",
                [
                    p[0] + 0.015 * cos(self.layout_yaw),
                    p[1] + 0.015 * sin(self.layout_yaw),
                    p[2] + 0.055,
                ],
            )
        if name == "tool_exit":
            position = state["entities"]["tool"]["position"]
            # Move toward the open front while lifting. A purely vertical
            # lift with the tilted grasp can put Panda at an IK limit.
            return context.setdefault(
                "tool_exit_position",
                [
                    position[0] + 0.10 * cos(self.layout_yaw),
                    position[1] + 0.10 * sin(self.layout_yaw),
                    max(position[2], 0.99),
                ],
            )
        if name == "recovery_unwedge":
            rod = state["entities"]["long_prop"]
            half = self.specs["long_prop"].parameters["half_size"][2]
            bottom = [rod["position"][i] - rod["rotation"][i][2] * half for i in range(3)]
            return context.setdefault(
                "recovery_unwedge_position", [bottom[0], bottom[1], bottom[2] + half]
            )
        if name == "recovery_lift":
            position = state["entities"]["long_prop"]["position"]
            return context.setdefault(
                "recovery_vertical_lift",
                [
                    *position[:2],
                    max(position[2] + 0.10, self.config.expert_recovery_clearance_height_m),
                ],
            )
        if name == "recovery_flatten":
            position = state["entities"]["long_prop"]["position"]
            # Leave room in front of the box to rotate the long held prop;
            # flattening directly above its pickup point can exceed wrist reach.
            return context.setdefault(
                "recovery_flatten_position",
                [
                    position[0] + 0.10 * cos(self.layout_yaw),
                    position[1] + 0.10 * sin(self.layout_yaw),
                    position[2],
                ],
            )
        if name == "recovery_site":
            site = self.config.get("expert_recovery_position_xy_m")
            xy = (
                self.origins["long_prop"][:2] if site is None else self._world_point([*site, 0])[:2]
            )
            orientation = (
                Pose(
                    (0, 0, 0), tuple(self.specs["long_prop"].parameters["initial_orientation_wxyz"])
                )
                .compose(Pose((0, 0, 0), (sqrt(0.5), 0, 0, -sqrt(0.5))))
                .orientation_wxyz
            )
            # The square-section prop can roll by quarter turns without
            # changing its occupied volume. Select a lay-down pose that keeps
            # the gripper pointing down, rather than folding it under the rod.
            current = tuple(state["entities"]["long_prop"]["orientation_wxyz"])
            hand = tuple(state["robot"]["hand_quaternion"])
            relative_hand = Pose(
                (0, 0, 0), (current[0], -current[1], -current[2], -current[3])
            ).compose(Pose((0, 0, 0), hand))
            candidates = []
            for yaw in (0, pi):
                flat = Pose((0, 0, 0), self._yaw_q(orientation, yaw))
                for roll in (0, pi / 2, pi, 3 * pi / 2):
                    candidates.append(
                        flat.compose(
                            Pose((0, 0, 0), (cos(roll / 2), 0, 0, sin(roll / 2)))
                        ).orientation_wxyz
                    )

            def hand_down_score(q):
                hand_q = Pose((0, 0, 0), q).compose(relative_hand).orientation_wxyz
                return (
                    -_rotation_matrix(hand_q)[2][2],
                    abs(sum(a * b for a, b in zip(q, current))),
                )

            # Keep one placement orientation for the entire recovery. Small
            # grip changes must not switch to an equivalent half-turn midway
            # through transfer/lowering and send the wrist across the rod.
            orientation = context.setdefault(
                "recovery_placement_orientation_wxyz",
                getattr(self, "_recovery_placement_orientation", None)
                or max(candidates, key=hand_down_score),
            )
            return dict(
                state["entities"]["table_support"],
                position=[
                    *xy,
                    state["entities"]["table_support"]["floor_z"],
                ],
                placement_orientation_wxyz=orientation,
            )
        if name == "prop_site":
            box = state["entities"]["box"]
            rotation = box["rotation"]
            offset = self.config.get("expert_prop_offset_box_m", (0, 0.065, 0))
            return dict(
                position=[
                    box["position"][i] + sum(rotation[i][j] * offset[j] for j in range(3))
                    for i in range(3)
                ],
                placement_orientation_wxyz=self._yaw_q(
                    self.config.get("expert_prop_orientation_wxyz", (1, 0, 0, 0)), self.layout_yaw
                ),
                floor_z=box["floor_z"],
                velocity=box["velocity"],
            )
        return super().expert_target(name, state, context, step)

    def expert_condition(self, name, state, context, condition):
        if name == "recovery_joint_ready":
            if not self.config.get("expert_recovery_joint_reset", False):
                return True
            expected = self.config.expert_recovery_joint_positions_rad
            actual = state["robot"]["joint_pos"]
            return (
                len(actual) >= len(expected)
                and max(abs(a - b) for a, b in zip(actual, expected)) < 0.01
                and state["robot"]["finger_gap"] > 0.07
            )
        if name == "lid_propped":
            return self.supported(state)
        if name == "tool_delivered":
            return self.tool_delivered(state)
        if name == "prop_recovered":
            return self.prop_recovered(state, "long_prop")
        return super().expert_condition(name, state, context, condition)

    def _failure_reason(self, state):
        if self.unsafe_removal:
            return "tool_removed_without_lid_support"
        if self.pinch_s > 0.3:
            return "tool_pinched_by_lid"
        if any(
            state["entities"][n]["position"][2] < 0.6 for n in ("tool", "long_prop", "short_prop")
        ):
            return "object_lost"
        return ""

    def evaluate(self, state):
        if failure := self._failure_reason(state):
            return TaskResult(TaskStatus.FAILURE, failure)
        lid = state["entities"]["lid"]
        ready = self.tool_delivered(state)
        now = state["sim_time_s"]
        self.since = (now if self.since is None else self.since) if ready else None
        if self.since is not None and now - self.since >= self.config.required_dwell_s:
            return TaskResult(TaskStatus.SUCCESS, "tool_delivered")
        return TaskResult(
            TaskStatus.RUNNING,
            metrics={
                "prop_support_observed": float(self.support_seen),
                "lid_angle_rad": lid["angle_rad"],
            },
        )

    def video_labels(self, state):
        return (
            f"Deliver the wrench to the tray | t={state['sim_time_s']:.1f}s",
            f"Lid: {state['entities']['lid']['angle_rad']:.2f} rad | Prop bearing: {self.supported(state)} | Tool delivered: {self.tool_delivered(state)}",
        )


class ScoredLidPropTask(CumulativeSubtaskScore, LidPropTask):
    """Standalone toolbox task with episode subtask credit."""

    config_fields = LidPropTask.config_fields | {"score_open_angle_rad"}
    evaluate = BaseTask.evaluate

    def validate_config(self):
        super().validate_config()
        angle = self.config.get("score_open_angle_rad", pi / 6)
        if type(angle) not in (int, float) or not isfinite(angle) or angle <= 0:
            raise ValueError("score_open_angle_rad must be positive and finite")

    def sample_episode(self, seed):
        super().sample_episode(seed)
        self.lid_opened = False
        self.reset_scores()

    def reset(self, context, rng):
        super().reset(context, rng)
        self.lid_opened = False
        self.reset_scores()

    def _observe_lid_opening(self, state):
        self.lid_opened |= abs(state["entities"]["lid"]["angle_rad"]) >= self.config.get(
            "score_open_angle_rad", pi / 6
        )

    def update(self, state, dt):
        self._observe_lid_opening(state)
        return super().update(state, dt)

    subtask_weights = {"r1": 10, "r2": 20, "r3": 25, "r4": 35, "native": 10}

    def check_subtasks(self, state):
        failure = self._failure_reason(state)
        lid = state["entities"]["lid"]
        self._observe_lid_opening(state)
        delivered = self.tool_delivered(state)
        if not failure:
            now = state["sim_time_s"]
            self.since = (now if self.since is None else self.since) if delivered else None
        complete = (
            not failure
            and self.since is not None
            and state["sim_time_s"] - self.since >= self.config.required_dwell_s
        )
        self._score_metrics = {
            "prop_support_observed": float(self.support_seen),
            "lid_angle_rad": lid["angle_rad"],
        }
        return {
            "r1": self.lid_opened,
            "r2": self.support_seen or self.supported(state),
            "r3": self.removal_started and not self.unsafe_removal,
            "r4": delivered,
            "native": complete,
        }, failure

    def verify(self, state, checked):
        checks, failure = checked
        if failure:
            return TaskStatus.FAILURE, failure
        if checks["native"]:
            return TaskStatus.SUCCESS, "tool_delivered"
        return TaskStatus.RUNNING, ""
