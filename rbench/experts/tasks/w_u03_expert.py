"""Expert motions and target selection for W-U03."""

from copy import deepcopy
from dataclasses import replace
from math import atan2, cos, pi, sin, sqrt

import numpy as np
from omegaconf import OmegaConf
from scipy.spatial.transform import Rotation

from rbench.env.scene.objects import _rotation_matrix
from rbench.experts.base import Decision
from rbench.experts.geometry import (
    _object_orientation_action,
    _orientation_action,
    cartesian_target,
    multiply,
)
from rbench.experts.manipulation import Manipulation
from rbench.experts.movement import Movement
from rbench.motion.types import Pose
from rbench.task.shared.assembly import touching


class _SupportedPlace(Manipulation):
    """Align the held tool in clearance, then lower it onto the moving insert."""

    def __init__(self, *args, sequence=None, **kwargs):
        super().__init__(*args, **kwargs)
        self._pose_tracker = Movement(
            {"skill": "move_object", "object_id": self.item_id, "measured_pose_feedback": True},
            sequence,
        )

    def reset(self, state):
        super().reset(state)
        self._pose_tracker.reset(state)
        self._prealign = True
        self._release_width = self.settings.release_width_m
        self._carry_width = 0.0
        # The thin screwdriver needs a compliant hold. Keep the original
        # closed grasp for the wrench and keyed part so they cannot slip.
        if self.item_id == "part1" and self._task.selected_tools[1] == "D01":
            self._carry_width = max(
                0.0, state["robot"]["finger_gap"] - state["robot"]["gripper_step_m"]
            )
        self._tracking_horizon = self.settings.prediction_s
        self._tracking_submitted_s = None
        self._tracking_settle_until_s = state["sim_time_s"]
        self._hovering_insert = False
        self._intercept_xy = None
        self._intercept_orientation = None
        self._entry_arrival_s = None
        self._descent_scheduled = False
        self._entry_clearance_m = max(
            2 * self.settings.placement_contact_tolerance_m,
            self.settings.placement_clearance_m + self.settings.placement_contact_tolerance_m,
        )
        finger = state["robot"]["finger_mid_position"]
        self._alignment_position = (*finger[:2], max(finger[2], self.settings.transport_height_m))

    def _centered_placement_fits(self, state):
        item = state["entities"][self.item_id]
        slot = state["entities"][self.target_id]
        centered = dict(item, position=[*slot["position"][:2], item["position"][2]])
        i, j = int(self.item_id[4:]), int(self.target_id[7:])
        return self._task._recess_geometry(i, j).project(centered, slot)[0]

    def _placement_orientation_action(self, state):
        part = state["entities"][self.item_id]
        receiver = (
            self.destination(state) if self.destination else state["entities"][self.target_id]
        )
        orientation = self.settings.placement_orientation_wxyz or receiver.get(
            "placement_orientation_wxyz"
        )
        return (
            _orientation_action(part["orientation_wxyz"], orientation)
            if orientation is not None
            else _object_orientation_action(
                part["rotation"], self._placement_yaw_target(part, receiver)
            )
        )

    def advance(self, state, *, feedback):
        target = self._placement_target(state, feedback=feedback)
        if target is None or isinstance(target, Decision):
            return target
        if self.phase in {"release", "withdraw", "retreat"}:
            return target
        if self.phase == "lower" and not self._descent_scheduled:
            target = replace(target, arrival_time_s=self._entry_arrival_s)
            self._descent_scheduled = True
        tracked = self._pose_tracker.measured_pose_target(target, state, feedback)
        # Object alignment already closes the angular loop from measured poses.
        # Keep the library's positional compensation without a second angular bias.
        return replace(
            tracked,
            pose=Pose(tracked.pose.position_m, target.pose.orientation_wxyz),
            gripper_width_m=self._carry_width,
        )

    def _placement_target(self, state, *, feedback):
        now = state["sim_time_s"]
        if self._tracking_submitted_s is not None and feedback.arrived:
            elapsed = now - self._tracking_submitted_s + self.settings.placement_settle_s
            self._tracking_horizon = max(
                self.settings.prediction_s, min(feedback.planning_horizon_s, elapsed)
            )
            self._tracking_submitted_s = None
            self._tracking_settle_until_s = now + self.settings.placement_settle_s
        feedback = replace(feedback, planning_horizon_s=self._tracking_horizon)
        if self._hovering_insert and self.phase == "transfer":
            item, slot = state["entities"][self.item_id], state["entities"][self.target_id]
            i, j = int(self.item_id[4:]), int(self.target_id[7:])
            geometry = self._task._recess_geometry(i, j)
            fits, bottom = geometry.project(item, slot)
            floor = slot["floor_z"] - slot["position"][2]
            clearance = max(
                self._entry_clearance_m,
                geometry.rim
                - floor
                + max(self.settings.placement_contact_tolerance_m, geometry.contact_skin),
            )
            if now < self._tracking_settle_until_s:
                return Decision()
            rotation, angle = self._placement_orientation_action(state)
            finger = state["robot"]["finger_mid_position"]
            if self._intercept_xy is None:
                motion_budget = max(
                    self.settings.prediction_s,
                    self._tracking_horizon,
                    feedback.planning_horizon_s,
                )
                release_budget = 3 * self.settings.placement_settle_s
                speed = float(np.linalg.norm(slot["velocity"][:2]))
                uncertainty = self.settings.placement_tolerance_m / speed if speed > 1e-9 else 0
                horizon = min(
                    2 * motion_budget + 2 * self.settings.placement_settle_s + uncertainty,
                    max(
                        self.settings.prediction_s,
                        feedback.obstacle_horizon_s - release_budget,
                    ),
                )
                self._entry_arrival_s = now + horizon
                self._intercept_xy = tuple(
                    slot["position"][i] + (horizon + release_budget / 2) * slot["velocity"][i]
                    for i in (0, 1)
                )
                needs_rotation = not self._centered_placement_fits(state)
                self._intercept_orientation = multiply(
                    rotation if needs_rotation else (1, 0, 0, 0),
                    tuple(state["robot"]["hand_quaternion"]),
                )
            # Check the real opening at the start, midpoint and end of
            # settling, opening the jaws and landing, not just a loose XY tolerance.
            release_budget = 3 * self.settings.placement_settle_s
            aligned = abs(bottom - floor - clearance) <= self.settings.placement_contact_tolerance_m
            for offset in (-release_budget / 2, 0, release_budget / 2):
                receiver = {
                    **slot,
                    "position": (
                        self._intercept_xy[0] + offset * slot["velocity"][0],
                        self._intercept_xy[1] + offset * slot["velocity"][1],
                        slot["position"][2],
                    ),
                }
                aligned = aligned and geometry.project(item, receiver)[0]
            if feedback.arrived and aligned:
                if now + feedback.planning_horizon_s >= self._entry_arrival_s:
                    # A completed correction used the entry budget. Pick a
                    # fresh intercept while still above the rim.
                    self._intercept_xy = self._intercept_orientation = None
                    self._entry_arrival_s = None
                    return Decision(reason="reschedule_recess_intercept")
                self._hovering_insert = False
                self._phase("lower", now)
                self.command_phase = self.complete_when = None
                return Decision(reason="recess_descent_scheduled")
            target = (
                self._intercept_xy[0] + finger[0] - item["position"][0],
                self._intercept_xy[1] + finger[1] - item["position"][1],
                finger[2] + floor + clearance - bottom,
            )
            rotation, _ = _orientation_action(
                state["robot"]["hand_quaternion"], self._intercept_orientation
            )
            self._tracking_submitted_s = now
            return cartesian_target(
                state,
                target,
                rotation,
                -1,
                held=self.item_id,
                contacts=self.contacts,
                orientation_path_tolerance_rad=self.settings.held_orientation_path_tolerance_rad,
                time_scale=self.settings.held_time_scale,
                settle_error_rad=self.settings.held_settle_error_rad,
            )
        if self._prealign and self.phase == "transfer":
            rotation, angle = self._placement_orientation_action(state)
            finger = state["robot"]["finger_mid_position"]
            if finger[2] < self._alignment_position[2] - 0.012:
                return cartesian_target(
                    state,
                    self._alignment_position,
                    (1, 0, 0, 0),
                    -1,
                    held=self.item_id,
                    contacts=self.contacts,
                    linear_axis="z",
                    orientation_path_tolerance_rad=self.settings.held_orientation_path_tolerance_rad,
                    settle_error_rad=self.settings.held_settle_error_rad,
                )
            if (
                angle > self.settings.placement_orientation_tolerance_rad
                and not self._centered_placement_fits(state)
            ):
                return cartesian_target(
                    state,
                    self._alignment_position,
                    rotation,
                    -1,
                    held=self.item_id,
                    contacts=self.contacts,
                    time_scale=1.35,
                    settle_error_rad=self.settings.held_settle_error_rad,
                )
            self._prealign = False
        if self.phase == "transfer":
            # Arrival from the alignment move must not skip high transport.
            feedback = replace(feedback, matches_phase=False)
        if self.phase == "lower":
            item, slot = state["entities"][self.item_id], state["entities"][self.target_id]
            i, j = int(self.item_id[4:]), int(self.target_id[7:])
            geometry = self._task._recess_geometry(i, j)
            fits, bottom = geometry.project(item, slot)
            floor = slot["floor_z"] - slot["position"][2]
            if self.release_when(state):
                if not self._placement_pose_arrived(state):
                    return Decision(reason="supported_tool_settling")
            elif (
                feedback.arrived
                and fits
                and -geometry.contact_skin
                <= bottom - floor
                <= self._release_condition["clearance_m"]
            ):
                return Decision(reason="waiting_for_stable_release")
        phase = self.phase
        target = super().advance(state, feedback=feedback)
        if phase == "lower" and self.phase == "release":
            finger = state["robot"]["finger_mid_position"]
            self.settings = replace(
                self.settings,
                follow_moving_target=False,
                release_duration_s=min(
                    self.settings.release_duration_s, self.settings.placement_settle_s
                ),
                release_width_m=min(
                    state["robot"]["gripper_max_width_m"],
                    state["robot"]["finger_gap"] + state["robot"]["gripper_step_m"],
                ),
                release_retract_m=max(0.0, self.settings.transport_height_m - finger[2]),
                release_retract_world_z=True,
                withdraw_on_support=True,
                retreat_keep_orientation=True,
            )
            self.command_phase = self.complete_when = None
            return Decision("cancel", reason="tool_release_in_recess")
        if phase == "withdraw" and self.phase == "retreat":
            # Widen fully only after the fingertips have cleared the insert rim.
            self.settings = replace(self.settings, release_width_m=self._release_width)
        if phase == "transfer" and self.phase == "lower":
            self._phase("transfer", now)
            self._hovering_insert = True
            self.command_phase = self.complete_when = None
            return Decision()
        if (
            phase == self.phase
            and phase in {"lower", "release"}
            and not isinstance(target, Decision)
        ):
            self._tracking_submitted_s = now
        return target

    def recover_motion_failure(self, state, feedback):
        if self.phase != "lower" or not state["entities"][self.item_id].get("grasped", False):
            return super().recover_motion_failure(state, feedback)
        if "collision" not in (feedback.error or ""):
            return super().recover_motion_failure(state, feedback)
        # A close-fitting insert may admit the tool but not the gripper.
        # Reuse the original expert's release height, with the real outline
        # gate and unchanged final seating predicate still required.
        if self._release_condition["clearance_m"] < self._maximum_release_clearance_m:
            self._release_condition["clearance_m"] = self._maximum_release_clearance_m
            self.settings = replace(
                self.settings,
                placement_clearance_m=self._maximum_release_clearance_m,
                release_on_support=False,
            )
            self._placement_ready_since = None
            self.command_phase = self.complete_when = None
            return Decision("cancel", reason="recess_release_from_original_clearance")
        return super().recover_motion_failure(state, feedback)


def _supported_place(step, sequence):
    settings = {
        **step.get("settings", {}),
        **step.get("settings_by_object", {}).get(step["object_id"], {}),
    }
    skill = _SupportedPlace(
        step["object_id"],
        step["target_id"],
        settings,
        operation="place",
        until=lambda state: sequence.condition(step["until"], state),
        sequence=sequence,
    )
    skill._task = sequence.task
    skill._release_condition = deepcopy(step["release_when"])
    skill._maximum_release_clearance_m = max(
        skill.settings.placement_contact_tolerance_m, step["maximum_release_clearance_m"]
    )
    skill.release_when = lambda state: sequence.condition(skill._release_condition, state)
    skill.contacts = tuple((name, tuple(links)) for name, links in step.get("contacts", ()))
    if "target_query" in step:

        def destination(state):
            target = sequence.task.expert_target(
                step["target_query"], state, sequence.context, {**step, "settings": settings}
            )
            if skill._intercept_xy is not None:
                target = {
                    **target,
                    "position": (*skill._intercept_xy, target["position"][2]),
                    "velocity": (0.0, 0.0, 0.0),
                }
            return target

        skill.destination = destination
    return skill


def _tool_grasp(step, sequence):
    from rbench.experts.sequence import manipulation

    skill = manipulation({**step, "skill": "grasp"}, sequence)
    retried = False

    def retry(state, error):
        nonlocal retried
        if retried or "collision or motion constraints rejected" not in (error or ""):
            return False
        retried = True
        # Keep the grasp pose and permissions. Split a rejected long descent
        # by moving its approach waypoint halfway down before the final descent.
        skill.settings = replace(
            skill.settings,
            approach_clearance_m=skill.settings.approach_clearance_m / 2,
        )
        return True

    skill.retry_grasp = retry
    return skill


class PoolToolsExpert:
    """Select matched poses for W-U03 tool-pool variants."""

    def expert_condition(self, name, state, context, condition):
        if self.config.get("tool_pool", False) and name == "assembly_seated":
            return self.placement_good(state, condition["i"], condition["j"])
        return super().expert_condition(name, state, context, condition)

    def expert_manipulation_settings(self, step):
        if (
            not self.config.get("tool_pool", False)
            or step.get("skill") != "grasp"
            or step.get("object_id") != "part1"
        ):
            return {}
        upright = self.selected_tools[1] == "D03"
        settings = dict(grasp_anchor_upright=upright, follow_object_tilt=not upright)
        if upright:
            settings["grasp_clearance_m"] = 0.0
        return settings

    def expert_target(self, name, state, context, step):
        if self.config.get("tool_pool", False) and name == "matched_tool_recess":
            target = deepcopy(state["entities"][step["target_id"]])
            i = int(step["object_id"][4:])
            fixture = self.pool["fixtures"][self.selected_tools[i]]
            tilt = self._resting_orientations.get(i)
            if tilt is not None:
                yaw = atan2(target["rotation"][1][0], target["rotation"][0][0])
                target["placement_orientation_wxyz"] = multiply(
                    (cos(yaw / 2), 0, 0, sin(yaw / 2)), tilt
                )
            target["floor_z"] = (
                target["position"][2]
                + self._resting_root_heights.get(i, fixture["root_height_m"])
                - step["settings"]["placement_root_height_m"]
            )
            return target
        return super().expert_target(name, state, context, step)


class OccludedMatchingExpert:
    """Clear occluders and place tools into their moving matching recesses."""

    expert_skills = {
        "wu03_supported_place": _supported_place,
        "wu03_tool_grasp": _tool_grasp,
    }

    def _clutter_grasp(self, name, state):
        from rbench.task.tasks.w_u03 import inside

        def world_axes(item):
            obj = state["entities"][item["entity"].entity_id]
            return [
                tuple(sum(obj["rotation"][i][j] * a[j] for j in range(3)) for i in range(3))
                for a in item["grasp_axes"]
            ]

        item = self.clutter[int(name[7:])]
        obj = state["entities"][name]
        axes = world_axes(item)
        center = obj["grasp_position"]
        clearance = max(0.035, 0.855 - center[2])
        # Keep the real fingertips above any workpiece supporting the package.
        for support, force in obj.get("support_contact_n", {}).items():
            if support.startswith("part") and force > 0.1:
                surface = state["entities"][support]
                top = surface["position"][2] + surface["extents"][2]
                clearance = max(clearance, top + 0.055 - center[2])

        def tool_blockers(yaw, width, high):
            # Check actual tool outlines against the open fingers, not just the package.
            # A tool's planar projection overstates its height under a raised stack.
            if any(
                name.startswith("clutter") and force[2] > 0.1
                for name, force in obj.get("support_contact_force_w", {}).items()
            ):
                return 0
            forward = np.array([cos(yaw), sin(yaw)])
            side = np.array([-sin(yaw), cos(yaw)])
            rectangles = [
                np.array(
                    [
                        np.array(center[:2]) + forward * x + side * sign * y
                        for x, y in (
                            (-0.012, width / 2 + 0.005),
                            (0.012, width / 2 + 0.005),
                            (0.012, width / 2 + 0.0335),
                            (-0.012, width / 2 + 0.0335),
                        )
                    ]
                )
                for sign in (-1, 1)
            ]

            def intersects(a, b):
                if inside(a, b.tolist()).any() or inside(b, a.tolist()).any():
                    return True

                def cross(x, y):
                    return x[..., 0] * y[..., 1] - x[..., 1] * y[..., 0]

                av = np.roll(a, -1, axis=0) - a
                bv = np.roll(b, -1, axis=0) - b
                delta = b[None, :, :] - a[:, None, :]
                ca = cross(av[:, None, :], delta)
                cb = cross(bv[None, :, :], -delta)
                return bool(
                    (
                        (ca * cross(av[:, None, :], delta + bv[None, :, :]) < 0)
                        & (cb * cross(bv[None, :, :], -delta + av[:, None, :]) < 0)
                    ).any()
                )

            blocked = 0
            for i, key in enumerate(self.selected_tools):
                tool = state.get("entities", {}).get(f"part{i}")
                if not tool or high - 0.0539 > tool["position"][2] + tool["extents"][2]:
                    continue
                outline = np.array([[x, y, 0] for x, y in self.pool["tools"][key]["outline_xy_m"]])
                polygon = (outline @ np.array(tool["rotation"]).T + np.array(tool["position"]))[
                    :, :2
                ]
                blocked += any(intersects(rect, polygon) for rect in rectangles)
            return blocked

        options = []
        for major in sorted(axes, key=lambda v: -(v[0] ** 2 + v[1] ** 2))[:2]:
            yaw = atan2(major[1], major[0]) % (2 * pi)
            forward, sideways = (cos(yaw), sin(yaw)), (-sin(yaw), cos(yaw))
            width = 2 * sum(abs(sideways[0] * v[0] + sideways[1] * v[1]) for v in axes)
            blockers = 0
            for other in self.clutter:
                other_name = other["entity"].entity_id
                if other_name == name or other_name not in state["entities"]:
                    continue
                b = world_axes(other)
                q = state["entities"][other_name]["grasp_position"]
                delta = (q[0] - center[0], q[1] - center[1])
                hx = sum(abs(forward[0] * v[0] + forward[1] * v[1]) for v in b)
                hy = sum(abs(sideways[0] * v[0] + sideways[1] * v[1]) for v in b)
                hz = sum(abs(v[2]) for v in b)
                high = center[2] + clearance
                if (
                    abs(delta[0] * forward[0] + delta[1] * forward[1]) < 0.011 + hx
                    and abs(delta[0] * sideways[0] + delta[1] * sideways[1])
                    < width / 2 + 0.0325 + hy
                    and q[2] + hz > high - 0.0539
                    and q[2] - hz < high
                ):
                    blockers += 1
            options.append(
                (
                    width > 0.076,
                    tool_blockers(yaw, width, center[2] + clearance),
                    blockers,
                    width,
                    yaw,
                )
            )
        oversized, tools_blocked, blockers, width, yaw = min(options)
        settings = dict(
            gripper_yaw_rad=yaw,
            pre_grasp_width_m=min(0.08, width + 0.012),
            grasp_clearance_m=clearance,
        )
        units = [np.array(v) / np.linalg.norm(v) for v in axes]
        forward = np.array([cos(yaw), sin(yaw)])
        ix = max(range(3), key=lambda i: units[i][:2] @ forward)
        iy = min((i for i in range(3) if i != ix), key=lambda i: abs(units[i][2]))
        x, y = units[ix], units[iy]
        if np.cross(x, y)[2] > 0:
            y = -y
        matrix = np.column_stack([x, y, np.cross(x, y)])
        constrained_support = any(
            name.startswith("clutter") and force[2] > 0.1
            for name, force in obj.get("support_contact_force_w", {}).items()
        ) or any(obj.get("support_contact_n", {}).get(name, 0) > 0.1 for name in ("part0", "part2"))
        if matrix[2, 2] > -cos(0.15) and not constrained_support:
            quaternions = [
                Rotation.from_matrix(matrix @ np.diag(signs)).as_quat()
                for signs in ((1, 1, 1), (-1, -1, 1))
            ]
            current = state.get("robot", {}).get("hand_quaternion", [0, 1, 0, 0])
            quat = max(quaternions, key=lambda q: abs(np.dot([q[3], *q[:3]], current)))
            opening = min(0.08, 2 * np.linalg.norm(axes[iy]) + 0.012)
            low = (
                center[2]
                - matrix[2, 2] * 0.043
                - abs(matrix[2, 0]) * 0.011
                - abs(matrix[2, 1]) * (opening / 2 + 0.0264)
                + min(0, matrix[2, 2] * 0.05389988)
            )
            surface = 0.8
            if obj.get("support_contact_n", {}).get("part2", 0) > 0.1:
                support = state["entities"]["part2"]
                surface = max(surface, support["position"][2] + support["extents"][2])
            settings.update(
                grasp_orientation_wxyz=[float(v) for v in (quat[3], *quat[:3])],
                grasp_tool_offset_m=[0, 0, -0.043],
                grasp_clearance_m=float(max(0, surface + 0.0011 - low)),
                pre_grasp_width_m=float(opening),
            )
        return settings, tools_blocked + blockers

    def expert_targets(self, selector, state, completed, context):
        if isinstance(selector, dict) and selector.get("name") == "occluders":
            target = selector["object_id"]

            def covers(c):
                return c["occludes_id"] == target

            def top(c):
                entity = c["entity"]
                obj = state.get("entities", {}).get(entity.entity_id)
                if obj is None:
                    return entity.position[2] + c["half_size_m"][2]
                return obj["grasp_position"][2] + sum(
                    abs(sum(obj["rotation"][2][j] * axis[j] for j in range(3)))
                    for axis in c["grasp_axes"]
                )

            ordered = sorted(
                (c for c in self.clutter if covers(c)),
                key=lambda c: (
                    any(
                        name.startswith("clutter") and force[2] < -0.1
                        for name, force in state.get("entities", {})
                        .get(c["entity"].entity_id, {})
                        .get("support_contact_force_w", {})
                        .items()
                    ),
                    self._clutter_grasp(c["entity"].entity_id, state)[1]
                    if c["entity"].entity_id in state.get("entities", {})
                    else 0,
                    -top(c),
                ),
            )
            return [
                dict(
                    key=c["entity"].entity_id,
                    object_id=c["entity"].entity_id,
                    target_id="fixture:table_slab",
                    support_id=c["support_id"],
                )
                for c in ordered
            ], True
        targets, finished = super().expert_targets(selector, state, completed, context)
        if selector == "assembly":
            targets.sort(
                key=lambda t: state["entities"][t["target_id"]]["position"][1], reverse=True
            )
        return targets, finished

    def expert_target(self, name, state, context, step):
        if name == "clutter_parking":
            i = int(step["object_id"][7:])
            half = self.clutter[i]["half_size_m"]
            xy = self.clutter[i]["parking_xy"]
            return dict(
                position=[*xy, 0.80],
                floor_z=0.80,
                velocity=[0, 0, 0],
                half_size=[*half[:2], half[2]],
                root_height_m=self.clutter[i]["root_height_m"],
            )
        target = super().expert_target(name, state, context, step)
        if (
            name == "matched_tool_recess"
            and step["object_id"] == "part1"
            and not step["settings"]["release_on_support"]
        ):
            settings = step["settings"]
            slot = state["entities"][step["target_id"]]
            j = int(step["target_id"][7:])
            orientation = target.get("placement_orientation_wxyz", slot["orientation_wxyz"])
            up = np.asarray(_rotation_matrix(orientation))[2]
            bottom = float((self._recess_geometry(1, j).support @ up).min())
            # The expert should descend towards the real insert floor. The
            # release predicate still uses its own clearance and speed limits.
            target["floor_z"] = slot["floor_z"] - bottom - settings["placement_root_height_m"]
        return target

    def _static_support(self, state, name):
        def below(path, prefix):
            return path == prefix or path.startswith(prefix + "/")

        path = self.paths[name]
        dynamic = (*self.paths.values(), self.robot_path)
        for a, b in state.get("contact_pairs", ()):
            other = b if below(a, path) else a if below(b, path) else None
            if other and not any(below(other, p) for p in dynamic):
                return True
        return False

    def expert_condition(self, name, state, context, condition):
        if name == "controlled_recess_entry":
            if not self.expert_condition("recess_entry", state, context, condition):
                return False
            item_id, target_id = condition["object_id"], condition["target_id"]
            item, slot = state["entities"][item_id], state["entities"][target_id]
            i, j = int(item_id[4:]), int(target_id[7:])
            _, bottom = self._recess_geometry(i, j).project(item, slot)
            floor = slot["floor_z"] - slot["position"][2]
            supported = touching(state, self.paths[item_id], self.paths[target_id] + "/body_floor")
            return bool(supported or 0 <= bottom - floor <= condition["clearance_m"])
        if name == "recess_entry":
            i, j = int(condition["object_id"][4:]), int(condition["target_id"][7:])
            item, slot = state["entities"][f"part{i}"], state["entities"][f"carrier{j}"]
            geometry = self._recess_geometry(i, j)
            fits, bottom = geometry.project(item, slot)
            following = np.linalg.norm(np.asarray(item["link_velocity"]) - slot["velocity"]) < 0.05
            return fits and following and bottom <= geometry.rim + condition["clearance_m"]
        if name == "clutter_parked":
            item = state["entities"][condition["object_id"]]
            target = self.expert_target("clutter_parking", state, context, condition)
            return (
                not item.get("grasped", False)
                and all(abs(item["position"][i] - target["position"][i]) < 0.05 for i in (0, 1))
                and self._static_support(state, condition["object_id"])
                and sum(v * v for v in item["velocity"]) < 0.05**2
            )
        return super().expert_condition(name, state, context, condition)

    def expert_step(self, step, state):
        name = step.get("object_id", "")
        if name in ("part0", "part1"):
            tool = self.selected_tools[int(name[4:])]
            override = self.config.get("tool_manipulation_overrides", {}).get(tool, {})
            if override and step.get("skill") in ("grasp", "place"):
                step = deepcopy(step)
                step.setdefault("settings_by_object", {}).setdefault(name, {}).update(
                    OmegaConf.to_container(override["settings"], resolve=True)
                )
        if name == "part1" and step.get("skill") == "grasp":
            item = state.get("entities", {}).get(name, {})
            on_table = any(
                touching(state, self.paths[name], path)
                for path in ("/World/Workcell/table_slab", "/World/Workcell/TableSupport")
            )
            clear = not any(
                touching(state, self.paths[name], self.paths[c["entity"].entity_id])
                for c in self.clutter
            )
            if (
                on_table
                and clear
                and item["rotation"][2][2] > 0.97
                and not touching(state, self.paths[name], self.robot_path)
                and sum(v * v for v in item.get("velocity", [0, 0, 0])) < 0.05**2
            ):
                yaw = atan2(item["rotation"][1][0], item["rotation"][0][0])
                tilt = multiply((cos(yaw / 2), 0, 0, -sin(yaw / 2)), item["orientation_wxyz"])
                norm = sqrt(sum(v * v for v in tilt))
                tilt = [v / norm for v in tilt]
                key = self.selected_tools[1]
                vertices = np.asarray(self._support_profiles[key]["support_vertices_m"])
                lowest = float((vertices @ np.asarray(_rotation_matrix(tilt))[2]).min())
                self._resting_orientations[1] = tilt
                self._resting_root_heights[1] = (
                    self.pool["fixtures"][key]["root_height_m"]
                    + self.pool["tools"][key]["min_z_m"]
                    - lowest
                )
        if name.startswith("part") and step.get("skill") == "grasp":
            step = deepcopy(step)
            step.setdefault("contacts", []).extend(
                [c["entity"].entity_id, ["held_object"]] for c in self.clutter
            )
        if name == "part2":
            step = deepcopy(step)
            step["settings"] = OmegaConf.to_container(self.config.keyed_settings, resolve=True)
            if step["skill"] == "grasp":
                step["settings"].pop("delivery_bounds_xy_m", None)
            step.pop("settings_by_object", None)
            step.pop("target_query", None)
        elif name.startswith("clutter"):
            step = deepcopy(step)
            if step["skill"] == "grasp" and name in state.get("entities", {}):
                settings, _ = self._clutter_grasp(name, state)
                step["settings"].update(settings)
                if any(
                    touching(state, self.paths[name], path)
                    for path in ("/World/Workcell/table_slab", "/World/Workcell/TableSupport")
                ):
                    step["support_id"] = "fixture:table_slab"
            step["settings"]["placement_root_height_m"] = float(
                self.clutter[int(name[7:])]["root_height_m"]
            )
            if step["skill"] == "place" and name in state.get("entities", {}):
                obj = state["entities"][name]
                axes = self.clutter[int(name[7:])]["grasp_axes"]
                half_height = sum(
                    abs(sum(obj["rotation"][2][j] * axis[j] for j in range(3))) for axis in axes
                )
                center_height = obj["grasp_position"][2] - obj["position"][2]
                step["settings"]["placement_root_height_m"] = max(
                    0.0, float(half_height - center_height)
                )

            supports = {c["support_id"] for c in self.clutter}
            supports.update(c["entity"].entity_id for c in self.clutter)
            supports.update(f"part{i}" for i, _ in self.goals)
            step["contacts"] = [[support, ["held_object"]] for support in sorted(supports - {name})]
            if step.get("support_id") == "fixture:table_slab":
                step["contacts"].append(["fixture:table_support", ["held_object"]])
            if step["skill"] == "grasp":
                # Permit fingertip support contact in planning; physical table collision stays enabled.
                supports = sorted(
                    (supports | {"fixture:table_slab", "fixture:table_support"}) - {name}
                )
                for support in supports:
                    step["contacts"].append([support, ["panda_leftfinger", "panda_rightfinger"]])
            if step["skill"] == "grasp":
                # Free clutter may brush the gripper housing while being cleared.
                # Keep palm/table, palm/workpiece, and arm contacts checked.
                for other in self.clutter:
                    other_name = other["entity"].entity_id
                    step["contacts"].append([other_name, ["panda_hand"]])
            if step["skill"] == "place":
                step["contacts"].append(["fixture:table_support", ["held_object"]])
        if name in ("part0", "part1", "part2") and step.get("skill") == "place":
            step = deepcopy(step)
            settings = {
                **step.get("settings", {}),
                **step.get("settings_by_object", {}).get(name, {}),
            }
            step["maximum_release_clearance_m"] = settings["placement_clearance_m"]
            if name == "part0":
                # Lower the wrench close to its floor before opening the jaws.
                # Keep the original clearance as the collision-checked fallback.
                settings["placement_clearance_m"] = min(
                    settings["placement_clearance_m"], settings["placement_contact_tolerance_m"]
                )
            settings.update(
                release_on_support=False,
                held_orientation_path_tolerance_rad=0.15,
                placement_prediction_limit_s=None,
            )
            step["settings"] = settings
            step.pop("settings_by_object", None)
            step["release_when"] = dict(
                name="controlled_recess_entry",
                object_id=name,
                target_id=step["target_id"],
                clearance_m=max(
                    settings["placement_contact_tolerance_m"],
                    settings["placement_clearance_m"],
                ),
            )
            step["skill"] = "wu03_supported_place"
        if name in ("part0", "part1", "part2") and step.get("skill") == "grasp":
            step = {**step, "skill": "wu03_tool_grasp"}
        return step
