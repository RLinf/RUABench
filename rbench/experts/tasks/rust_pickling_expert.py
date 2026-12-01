"""Expert motions and target selection for R-PICKLE-01."""

from math import cos, dist, pi, radians, sin

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from rbench.experts.base import Decision
from rbench.experts.movement import Movement
from rbench.motion.geometry import rotation_distance
from rbench.motion.types import Pose


class _WithdrawalMove(Movement):
    def recover_motion_failure(self, state, feedback):
        replacement = self.sequence.task.expert_recover_move_failure(
            self.config, state, feedback, self.sequence.context
        )
        if replacement is None:
            return None
        if (
            replacement.get("skill") != "move"
            or replacement.get("contacts", []) != self.config.get("contacts", [])
            or replacement.get("target_query") != "rust_withdraw"
        ):
            raise ValueError("withdrawal recovery must keep its collision permissions")
        self.__init__(replacement, self.sequence)
        self.reset(state)
        self.sequence.phase += ":vertical_withdraw"
        return Decision("cancel", reason="retry_vertical_collision_checked_withdrawal")


def _withdrawal_move(step, sequence):
    return _WithdrawalMove({**step, "skill": "move"}, sequence)


class RustPicklingExpert:
    """Cross the bath rim upright, then turn and deliver the plate over the tray."""

    expert_skills = {"rust_withdraw_move": _withdrawal_move}

    def _apparatus_delta(self, name, state):
        if not self._layout_reference:
            return Pose((0, 0, 0))
        actual = state["entities"][name]
        pose = Pose(tuple(actual["position"]), tuple(actual["orientation_wxyz"]))
        return pose.compose(self._layout_reference[name].inverse())

    def _delivery_move(
        self, position, orientation, *, time_scale=1.0, contact=False, turn=False, axis=None
    ):
        step = {
            "skill": "move_object",
            "object_id": self._plate_id,
            "position_m": tuple(map(float, position)),
            "orientation_wxyz": tuple(orientation),
            "tolerance_m": 0.008,
            "time_scale": time_scale,
        }
        if not turn:
            step["orientation_path_tolerance_rad"] = 0.10
        if axis is not None:
            step["linear_axis"] = axis
        if contact:
            step["contacts"] = [[self._tray_id, ["held_object"]]]
        return step

    def _plan_delivery_pose(self, state, nominal):
        plate = state["entities"][self._plate_id]
        tray = state["entities"][self._tray_id]
        robot = state["robot"]
        hand = Pose(tuple(robot["hand_position"]), tuple(robot["hand_quaternion"]))
        grasp = hand.relative_to(Pose(tuple(plate["position"]), tuple(plate["orientation_wxyz"])))
        tray_pose = Pose(tuple(tray["position"]), tuple(tray["orientation_wxyz"]))
        reference = self._apparatus_delta(self._tray_id, state)
        half = self._tray_half_size - 0.008
        home = self._expert_targets.get("delivery_home", robot["hand_position"])
        outward = (
            np.asarray(tray["position"][:2]) - state["entities"][self._bath_id]["position"][:2]
        )
        outward /= np.linalg.norm(outward)
        self._expert_targets["delivery_outward"] = tuple(map(float, outward))
        # Place one edge on the tray floor with the handle raised. Keeping
        # the board nearly flat here would put the wrist too low to descend.
        pitch = radians(44) / 2
        candidates = []
        for quarter in range(4):
            half_yaw = quarter * pi / 4
            rotation = reference.compose(Pose((0, 0, 0), (cos(half_yaw), 0, 0, sin(half_yaw))))
            flat = rotation.compose(Pose((0, 0, 0), tuple(nominal)))
            for sign in (-1, 1):
                tilt = Pose((0, 0, 0), (cos(pitch), sign * sin(pitch), 0, 0))
                orientation = flat.compose(tilt).orientation_wxyz
                relative = Pose(tray_pose.position_m, orientation).relative_to(tray_pose)
                corners = np.asarray([relative.apply(tuple(p)) for p in self.delivery_corners])
                lo = corners.min(axis=0)
                # Keep room in the tray for the whole board as it settles
                # around the supported edge after the gripper opens.
                edge_index = int(corners[:, 2].argmin())
                footprint = [corners[:, :2]]
                for fraction in (0.75, 0.5, 0.25, 0.0):
                    angle = sign * pitch * fraction
                    eased = flat.compose(Pose((0, 0, 0), (cos(angle), sin(angle), 0, 0)))
                    local = Pose(tray_pose.position_m, eased.orientation_wxyz).relative_to(
                        tray_pose
                    )
                    points = np.asarray([local.apply(tuple(p)) for p in self.delivery_corners])
                    footprint.append(
                        points[:, :2] + corners[edge_index, :2] - points[edge_index, :2]
                    )
                swept = np.vstack(footprint)
                lower, upper = -half - swept.min(axis=0), half - swept.max(axis=0)
                if np.any(lower > upper):
                    continue
                # Project a wrist-near placement into the region where the
                # entire plate and its settling sweep stay inside the tray.
                offset = Pose((0, 0, 0), orientation).apply(grasp.position_m)
                nearest = tray_pose.inverse().apply(
                    (home[0] - offset[0], home[1] - offset[1], tray["position"][2])
                )
                xy = np.clip(nearest[:2], lower, upper)
                target = tray_pose.apply((*map(float, xy), self._tray_floor - float(lo[2])))
                goal = Pose(target, orientation).compose(grasp)
                # Keep the wrist above the board. The full motion planner
                # checks bath clearance; an inward wrist offset alone is
                # not a collision and can avoid an unnecessary half turn.
                if goal.position_m[2] <= target[2]:
                    continue
                turn = rotation_distance(hand.orientation_wxyz, goal.orientation_wxyz)
                cost = dist(goal.position_m[:2], home[:2])
                candidates.append(
                    (turn, cost, quarter, target, orientation, rotation, goal.position_m)
                )
        if not candidates:
            raise ValueError("No supported plate pose fits inside the receiving tray")
        candidates.sort(key=lambda candidate: (candidate[0], candidate[1], candidate[2]))
        self._expert_targets["delivery_candidates"] = [
            (candidate[3], candidate[4], candidate[5]) for candidate in candidates
        ]
        self._expert_targets["delivery_candidate_index"] = 0
        target, orientation, rotation = self._expert_targets["delivery_candidates"][0]
        self._expert_targets["delivery_pose"] = (target, orientation, rotation)
        bath = state["entities"][self._bath_id]
        rim = bath["position"][2] + 2 * bath["half_size"][2]
        # The crossing keeps the plate upright. Reserve rotation clearance
        # only at the tray, where the following move actually turns it.
        current = Rotation.from_quat((*plate["orientation_wxyz"][1:], plate["orientation_wxyz"][0]))
        height = float(rim + 0.035 - current.apply(self.delivery_corners)[:, 2].min())
        hover = self._bath_crossing_target(state, target, height)
        self._expert_targets["delivery_hover"] = hover
        return self._delivery_move(hover, plate["orientation_wxyz"], time_scale=1.5)

    def _bath_crossing_target(self, state, target, height):
        """Keep the board above the rim until its full footprint clears the bath."""
        plate = state["entities"][self._plate_id]
        bath = state["entities"][self._bath_id]
        rotation = np.asarray(bath["rotation"])
        corners = (
            self.delivery_corners @ np.asarray(plate["rotation"]).T
            + plate["position"]
            - bath["position"]
        ) @ rotation
        movement = np.array(
            [target[0] - plate["position"][0], target[1] - plate["position"][1], 0.0]
        )
        local = movement @ rotation
        half = np.asarray(bath["half_size"][:2]) + 0.035
        exits = []
        for axis in range(2):
            if local[axis] > 1e-9:
                exits.append((half[axis] - corners[:, axis].min()) / local[axis])
            elif local[axis] < -1e-9:
                exits.append((-half[axis] - corners[:, axis].max()) / local[axis])
        fractions = [max(0.0, float(value)) for value in exits if value <= 1.0]
        if not fractions:
            raise ValueError("No board-clear crossing point exists on the tray approach")
        fraction = min(fractions)
        xy = np.asarray(plate["position"][:2]) + fraction * movement[:2]
        return (*map(float, xy), float(height))

    def _delivery_transfer(self, state):
        target, orientation, _ = self._expert_targets["delivery_pose"]
        tray = state["entities"][self._tray_id]
        rim = tray["position"][2] + 2 * tray["half_size"][2]
        height = self._turn_clearance_height(state, orientation, rim)
        return self._delivery_move(
            (*target[:2], height),
            state["entities"][self._plate_id]["orientation_wxyz"],
            time_scale=1.5,
        )

    def _turn_clearance_height(self, state, orientation, surface_z):
        current = tuple(state["entities"][self._plate_id]["orientation_wxyz"])
        rotations = Rotation.from_quat(
            [(*current[1:], current[0]), (*orientation[1:], orientation[0])]
        )
        samples = Slerp((0.0, 1.0), rotations)(np.linspace(0.0, 1.0, 33))
        lowest = min(samples[i].apply(self.delivery_corners)[:, 2].min() for i in range(33))
        radius = float(np.linalg.norm(self.delivery_corners, axis=1).max())
        sampling_margin = radius * rotation_distance(current, orientation) / 64
        return float(surface_z + 0.035 + sampling_margin - lowest)

    def _delivery_turn(self, state):
        target, orientation, _ = self._expert_targets["delivery_pose"]
        tray = state["entities"][self._tray_id]
        rim = tray["position"][2] + 2 * tray["half_size"][2]
        # Over the tray, keep clearance from its rim instead of extending
        # the wrist outside at the higher bath-crossing height.
        height = self._turn_clearance_height(state, orientation, rim)
        return {
            **self._delivery_move((*target[:2], height), orientation, time_scale=1.5, turn=True),
            "delivery_stage": "tray_turn",
        }

    def expert_recover_move_failure(self, step, state, feedback, context):
        if (
            step.get("target_query") == "rust_withdraw"
            and not state["entities"][self._plate_id].get("grasped", False)
            and not context.get("rust_vertical_withdraw")
            and "collision or motion constraints rejected" in (feedback.error or "")
        ):
            # Once released, lift without extending the wrist farther out.
            # Keep the original retreat distance and real finger-clear gate.
            context["rust_vertical_withdraw"] = True
            finger = state["robot"]["finger_mid_position"]
            self._expert_targets["rust_withdraw"] = [
                finger[0],
                finger[1],
                finger[2] + float(np.linalg.norm(step["offset_m"])),
            ]
            return {**step, "linear_axis": "z"}
        if step.get("delivery_stage") != "tray_turn":
            return None
        if not state["entities"][self._plate_id].get("grasped", False):
            return None
        candidates = self._expert_targets["delivery_candidates"]
        index = self._expert_targets["delivery_candidate_index"] + 1
        if index >= len(candidates):
            return None
        context.setdefault("delivery_candidate_rejections", []).append(
            {"index": index - 1, "reason": feedback.error}
        )
        self._expert_targets["delivery_candidate_index"] = index
        self._expert_targets["delivery_pose"] = candidates[index]
        return self._delivery_turn(state)

    def expert_step(self, step, state):
        query = step.get("target_query")
        if query == "rust_retreat" and self.is_delivered:
            return {
                "skill": "wait",
                "condition": {"name": "rust_delivered", "dwell_s": float(self._required_dwell)},
            }
        if step["skill"] == "grasp" and step.get("object_id") == self._plate_id:
            self._expert_targets.setdefault("delivery_home", state["robot"]["hand_position"])
        if query == "rust_delivery_tilt" and self._layout_reference:
            return self._plan_delivery_pose(state, step["orientation_wxyz"])
        delivery = self._expert_targets.get("delivery_pose")
        if delivery is not None:
            target, orientation, _ = delivery
            if query == "rust_level_z":
                return self._delivery_transfer(state)
            if query == "rust_level_y":
                return self._delivery_turn(state)
            if query == "rust_level_x":
                return {"skill": "wait", "condition": {"elapsed_s": 0}}
            if query == "rust_lower_z":
                # Aim for edge contact at the tray floor. A goal below the
                # floor can put the held collision envelope into the table.
                return {
                    **self._delivery_move(
                        target, orientation, time_scale=2.0, contact=True, axis="z"
                    ),
                    "until": {"name": "rust_edge_release"},
                    "measured_pose_feedback": True,
                    "settle_recovery": {"wait_s": 0.3, "max_retries": 3},
                }
            if step.get("condition", {}).get("name") == "rust_release_ready":
                return {**step, "condition": {**step["condition"], "name": "rust_edge_release"}}
        if query in ("rust_bath_pose", "rust_delivery_tilt"):
            frame = self._bath_id if query == "rust_bath_pose" else self._tray_id
            rotation = self._apparatus_delta(frame, state).orientation_wxyz
            orientation = (
                Pose((0, 0, 0), rotation)
                .compose(Pose((0, 0, 0), tuple(step["orientation_wxyz"])))
                .orientation_wxyz
            )
            return {**step, "orientation_wxyz": list(orientation)}
        if query == "rust_withdraw" and self._layout_reference:
            # A rotated tray's release direction is no longer a world axis.
            return {**step, "skill": "rust_withdraw_move", "linear_axis": None}
        return super().expert_step(step, state)

    def expert_target(self, name, state, context, step):
        if name in ("rust_bath_pose", "rust_delivery_tilt"):
            return list(self._apparatus_delta(self._bath_id, state).apply(step["position_m"]))
        if name in ("rust_level_z", "rust_level_y", "rust_level_x", "rust_lower_z"):
            # Reference-only straight transport from the measured carried pose.
            # Keep the current hand orientation and shift only the named axis.
            if name not in self._expert_targets:
                axis = "xyz".index(name[-1])
                finger = list(state["robot"]["finger_mid_position"])
                plate = state["entities"][self._plate_id]["position"]
                destination = self._apparatus_delta(self._tray_id, state).apply(step["position_m"])
                finger[axis] += destination[axis] - plate[axis]
                self._expert_targets[name] = finger
            return list(self._expert_targets[name])
        if name in ("rust_withdraw", "rust_retreat"):
            # Freeze each reference-expert waypoint on first use. Recomputing
            # from the moving finger every tick would create a receding target.
            if name not in self._expert_targets:
                origin = state["robot"]["finger_mid_position"]
                offset = step["offset_m"]
                if name == "rust_withdraw":
                    outward = self._expert_targets.get("delivery_outward")
                    if outward is not None:
                        # Withdraw along the measured open gripper axis instead
                        # of extending farther toward the edge of the workspace.
                        back = np.asarray(state["robot"]["hand_position"]) - origin
                        length = float(np.linalg.norm(back))
                        if length <= 1e-6:
                            raise ValueError("Cannot determine the gripper withdrawal axis")
                        offset = tuple(map(float, back * (float(np.linalg.norm(offset)) / length)))
                    else:
                        rotation = self._apparatus_delta(self._tray_id, state)
                        offset = Pose((0, 0, 0), rotation.orientation_wxyz).apply(offset)
                self._expert_targets[name] = [origin[i] + offset[i] for i in range(3)]
            return list(self._expert_targets[name])
        return super().expert_target(name, state, context, step)

    def expert_condition(self, name, state, context, condition):
        from rbench.task.tasks.rust_pickling import transform

        if name == "rust_fingers_clear":
            force = state["entities"][self._plate_id].get("contact_force_n") or {}
            return max(force.get("left_finger_n", 0), force.get("right_finger_n", 0)) <= 0.1
        if name in ("rust_release_ready", "rust_edge_release"):
            plate = state["entities"][self._plate_id]
            force = plate.get("contact_force_n") or {}
            stable = bool(
                self.is_clear
                and min(force.get("left_finger_n", 0), force.get("right_finger_n", 0)) > 0.1
                and np.linalg.norm(plate["velocity"]) < 0.02
                and np.linalg.norm(plate.get("angular_velocity", (0, 0, 0))) < 0.15
            )
            if not stable or name == "rust_release_ready":
                return stable
            tray = state["entities"][self._tray_id]
            corners = (transform(self.delivery_corners, plate) - tray["position"]) @ tray[
                "rotation"
            ]
            return bool(
                np.all(np.abs(corners[:, :2]) < self._tray_half_size + 0.002)
                and corners[:, 2].min() >= self._tray_floor - 0.012
                and (name == "rust_edge_release" or corners[:, 2].max() <= self._tray_floor + 0.085)
                and plate.get("support_contact_n", {}).get(self._tray_id, 0) > 0.01
            )
        if name == "rust_ready":
            return (
                state["process"]["rust_coverage_fraction"] <= self.model.config["max_rust_coverage"]
            )
        if name == "rust_delivered":
            return self.is_delivered
        return super().expert_condition(name, state, context, condition)
