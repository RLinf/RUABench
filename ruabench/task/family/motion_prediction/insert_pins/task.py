"""Scene prototype for a dual-arm insertion onto a powered turntable."""

from collections.abc import Mapping
from dataclasses import replace
from math import atan2, hypot, isfinite, pi, remainder

import numpy as np

from ruabench.core.config import as_float
from ruabench.core.language import instruction_template
from ruabench.env.scene.scene_types import BodyWrenchCommand
from ruabench.task.base import ContinuousTask, TaskResult, TaskStatus
from ruabench.task.family.motion_prediction.insert_pins.contacts import (
    board_finger_forces as board_finger_forces,
)
from ruabench.task.family.motion_prediction.insert_pins.geometry import measure_insertion
from ruabench.task.shared.dwell import continuous_hold
from ruabench.task.shared.scoring import measured_progress
from ruabench.task.shared.scoring.score_window import ScoreWindow


class RotatingInsertTask(ContinuousTask):
    task_id = "B-ROT-INSERT-01"
    instruction = instruction_template("B-ROT-INSERT-01")
    config_fields = ContinuousTask.config_fields | {
        "angular_speed_rad_s",
        "angular_speed_range_rad_s",
        "board_jitter_x_m",
        "board_jitter_y_m",
        "drive_damping_nm_s",
        "drive_torque_limit_nm",
        "probe_offset_m",
        "turntable_initial_angle_range_rad",
    }

    def validate_config(self):
        super().validate_config()
        for field in ("angular_speed_rad_s", "drive_damping_nm_s", "drive_torque_limit_nm"):
            try:
                as_float(self.config.get(field), field, positive=True)
            except ValueError:
                raise ValueError(f"{field} must be positive and finite") from None
        offset = self.config.get("probe_offset_m")
        if offset is not None and (
            (
                not isinstance(offset, (int, float, np.integer, np.floating))
                or isinstance(offset, (bool, np.bool_))
            )
            or not isfinite(offset)
            or not 0 <= offset <= 0.02
        ):
            raise ValueError("probe_offset_m must be between 0 and 0.02 m")
        for field in (
            "board_jitter_x_m",
            "board_jitter_y_m",
            "turntable_initial_angle_range_rad",
            "angular_speed_range_rad_s",
        ):
            bounds = self.config.get(field)
            if bounds is None:
                continue
            if (
                len(bounds) != 2
                or any(
                    (
                        not isinstance(v, (int, float, np.integer, np.floating))
                        or isinstance(v, (bool, np.bool_))
                    )
                    or not isfinite(v)
                    for v in bounds
                )
                or float(bounds[0]) > float(bounds[1])
            ):
                raise ValueError(f"{field} must be a 2-element ordered finite range")
            if field == "angular_speed_range_rad_s" and float(bounds[0]) <= 0:
                raise ValueError("angular_speed_range_rad_s lower bound must be positive")

    def sample_episode(self, seed):
        super().sample_episode(seed)
        self._angular_speed_rad_s = float(self.config.angular_speed_rad_s)
        offset = self.config.get("probe_offset_m")
        if offset is not None:
            turntable = next(e for e in self.definitions if e.entity_id == "turntable")
            x, y, z = turntable.position
            # The board starts above the pin tips and falls under gravity. Both
            # probes are diagnostic resets, independent of the two robot arms.
            position = (x, y + offset, z + 0.047)
            self.definitions = tuple(
                replace(
                    entity,
                    position=position,
                    parameters={**entity.parameters, "initial_orientation_wxyz": (1, 0, 0, 0)},
                )
                if entity.entity_id == "board"
                else replace(entity, parameters={**entity.parameters, "initial_angle_rad": 0})
                if entity.entity_id == "turntable"
                else entity
                for entity in self.definitions
            )
            self.origins["board"] = position
            self.sampled["probe_offset_m"] = offset
            return

        jx = self.config.get("board_jitter_x_m")
        jy = self.config.get("board_jitter_y_m")
        dx = float(self.rng.uniform(float(jx[0]), float(jx[1]))) if jx is not None else 0.0
        dy = float(self.rng.uniform(float(jy[0]), float(jy[1]))) if jy is not None else 0.0
        angle_range = self.config.get("turntable_initial_angle_range_rad")
        init_angle = (
            float(self.rng.uniform(float(angle_range[0]), float(angle_range[1])))
            if angle_range is not None
            else None
        )
        speed_range = self.config.get("angular_speed_range_rad_s")
        if speed_range is not None:
            self._angular_speed_rad_s = float(
                self.rng.uniform(float(speed_range[0]), float(speed_range[1]))
            )

        updated = []
        for entity in self.definitions:
            if entity.entity_id in {"board", "board_rest"} and (dx != 0.0 or dy != 0.0):
                pos = (
                    float(entity.position[0]) + dx,
                    float(entity.position[1]) + dy,
                    float(entity.position[2]),
                )
                entity = replace(entity, position=pos)
                self.origins[entity.entity_id] = pos
            elif entity.entity_id == "turntable" and init_angle is not None:
                entity = replace(
                    entity,
                    parameters={**entity.parameters, "initial_angle_rad": init_angle},
                )
            updated.append(entity)
        self.definitions = tuple(updated)
        self.sampled["board_offset_xy_m"] = [round(dx, 5), round(dy, 5)]
        if init_angle is not None:
            self.sampled["turntable_initial_angle_rad"] = round(init_angle, 5)
        self.sampled["angular_speed_rad_s"] = round(self._angular_speed_rad_s, 5)

    def reset_state(self):
        self.dual_grasp_since = None
        self.dual_grasped_in_air = False
        self.seated_while_held = False
        self.speed_violation_since = None
        self._motion_failure = None
        self._latched_success = False

    def update(self, state, dt):
        plate = state["entities"]["board"]
        disk = state["entities"]["turntable"]
        target = getattr(self, "_angular_speed_rad_s", self.config.angular_speed_rad_s)
        speed = disk["angular_velocity_rad_s"]
        limit = self.config.drive_torque_limit_nm
        requested = self.config.drive_damping_nm_s * (target - speed)
        torque = max(-limit, min(limit, requested))
        plate_yaw = atan2(plate["rotation"][1][0], plate["rotation"][0][0])
        plate_z_extent = sum(abs(r) * h for r, h in zip(plate["rotation"][2], plate["half_size"]))
        self.process = {
            "target_angular_speed_rad_s": target,
            "actual_angular_speed_rad_s": speed,
            "angle_rad": disk["angle_rad"],
            "commanded_external_torque_nm": torque,
            "board_bottom_above_disk_m": plate["position"][2] - plate_z_extent - disk["floor_z"],
            "board_center_offset_m": hypot(
                plate["position"][0] - disk["position"][0],
                plate["position"][1] - disk["position"][1],
            ),
            "board_angular_speed_rad_s": plate["angular_velocity"][2],
            "board_yaw_relative_to_disk_rad": remainder(plate_yaw - disk["angle_rad"], pi),
            "board_support_from_disk_n": (plate.get("support_contact_n") or {}).get(
                "turntable", 0.0
            ),
        }
        return (BodyWrenchCommand("turntable", torque_nm=(0, 0, torque)),)

    def step_substep_forces(self, scene, dt):
        disk = scene.get("turntable")
        _, speed, _, _ = disk.read_substep_hinge(dt)
        target = getattr(self, "_angular_speed_rad_s", self.config.angular_speed_rad_s)
        limit = self.config.drive_torque_limit_nm
        torque = max(-limit, min(limit, self.config.drive_damping_nm_s * (target - speed)))
        disk.apply_wrench((0.0, 0.0, 0.0), (0.0, 0.0, float(torque)))

    def _observe_motion(self, now, board_z, speed, target):
        # Once a terminal condition occurs, later substeps cannot change its reason.
        if self._motion_failure is not None or self._latched_success:
            return
        if now >= 0.4 - 1e-9 and speed < 0.20 * target:
            if self.speed_violation_since is None:
                self.speed_violation_since = now
            if now - self.speed_violation_since >= 1.8 - 1e-9:
                self._motion_failure = "turntable_speed_lost"
                return
        else:
            self.speed_violation_since = None
        if board_z < 0.77:
            self._motion_failure = "board_dropped"

    @staticmethod
    def _both_holding(forces):
        return max(forces[:2]) >= 0.08 and max(forces[2:]) >= 0.08

    def _observe_lift(self, now, plate_bottom, rest_top, rest_support):
        if plate_bottom - rest_top > 0.010 and rest_support < 0.12:
            if self.dual_grasp_since is None:
                self.dual_grasp_since = now
            self.dual_grasped_in_air |= now - self.dual_grasp_since >= 0.08 - 1e-9
        else:
            self.dual_grasp_since = None

    @staticmethod
    def _substep_finger_mid_positions(scene, offset):
        robots = (
            getattr(scene, "_ruabench_robots", None)
            or getattr(scene, "robots", None)
            or getattr(getattr(scene, "world", None), "robots", None)
        )
        if not isinstance(robots, Mapping):
            return None
        ox, oy, oz = offset
        positions = {}
        for arm in ("left", "right"):
            robot = robots.get(arm)
            if robot is None:
                return False
            if hasattr(robot, "read_substep_finger_mid_position"):
                pos = robot.read_substep_finger_mid_position()
                if pos is None:
                    return False
                positions[arm] = (pos[0] - ox, pos[1] - oy, pos[2] - oz)
            elif isinstance(robot, Mapping) and "finger_mid_position" in robot:
                pos = robot["finger_mid_position"]
                if pos is None:
                    return False
                positions[arm] = tuple(pos)
            elif hasattr(robot, "get_state"):
                pos = (robot.get_state() or {}).get("finger_mid_position")
                if pos is None:
                    return False
                positions[arm] = (pos[0] - ox, pos[1] - oy, pos[2] - oz)
            else:
                return False
        return positions

    @staticmethod
    def _substep_disk_state(disk_obj, disk_kin, dt, disk_speed):
        if disk_kin is None:
            if hasattr(disk_obj, "read_substep_kinematics"):
                disk_kin = disk_obj.read_substep_kinematics(dt)
            else:
                disk_s = disk_obj.get_state()
                disk_kin = (
                    disk_s["position"],
                    None,
                    disk_s["rotation"],
                    disk_s["velocity"],
                    None,
                )
        disk_pos, _, disk_rot, disk_vel, _ = disk_kin
        return {
            "position": disk_pos,
            "rotation": disk_rot,
            "velocity": disk_vel,
            "angular_velocity_rad_s": disk_speed,
        }

    @staticmethod
    def _fingers_clear(finger_mids, board_local):
        return all(
            finger_mids[arm][2] > board_local[2] + 0.040
            or hypot(
                finger_mids[arm][0] - board_local[0],
                finger_mids[arm][1] - board_local[1],
            )
            > 0.16
            for arm in ("left", "right")
        )

    def _substep_ready(
        self,
        scene,
        dt,
        offset,
        board_obj,
        board_pos,
        board_rot,
        board_vel,
        board_ang,
        disk_obj,
        disk_kin,
        disk_speed,
        target,
        forces,
    ):
        if max(forces) >= 0.08 or abs(disk_speed - target) > 0.45 * target:
            return False
        support = (
            board_obj.read_substep_support_contact("turntable")
            if hasattr(board_obj, "read_substep_support_contact")
            else 0.0
        )
        if support <= 0.20:
            return False
        finger_mids = self._substep_finger_mid_positions(scene, offset)
        if finger_mids is False:
            return False
        board_local = (
            board_pos[0] - offset[0],
            board_pos[1] - offset[1],
            board_pos[2] - offset[2],
        )
        if finger_mids is not None and not self._fingers_clear(finger_mids, board_local):
            return False
        half_size = getattr(board_obj, "_cached_half_size", None)
        if half_size is None:
            half_size = board_obj.spec.parameters["half_size"]
        plate_state = {
            "position": board_pos,
            "rotation": board_rot,
            "half_size": half_size,
            "velocity": board_vel,
            "angular_velocity": board_ang,
        }
        disk_state = self._substep_disk_state(disk_obj, disk_kin, dt, disk_speed)
        geometry = measure_insertion(
            plate_state,
            disk_state,
            geometric_tolerance_m=0.002,
            seat_tolerance_m=0.005,
            tilt_tolerance_rad=0.12,
        )
        if not (
            geometry.geometrically_seated
            and geometry.relative_linear_speed_m_s < 0.025
            and geometry.relative_angular_speed_rad_s < 0.45 * target
        ):
            return False
        if finger_mids is None:
            return None
        return True

    def step_substep_events(self, scene, dt, sim_time_s):
        """Observe irrecoverable motion and short lift/seat/dwell events between evaluations."""
        if (
            self.config.get("probe_offset_m") is not None
            or self._motion_failure
            or self._latched_success
        ):
            return
        board_obj = scene.get("board")
        board_pos, _, board_rot, board_vel, board_ang = board_obj.read_substep_kinematics(dt)
        offset = getattr(getattr(scene, "loader", None), "offset", (0.0, 0.0, 0.0))
        board_z = board_pos[2] - offset[2]
        disk_obj = scene.get("turntable")
        disk_kin = None
        if hasattr(disk_obj, "read_substep_hinge"):
            _, disk_speed, _, _ = disk_obj.read_substep_hinge(dt)
        else:
            disk_kin = disk_obj.read_substep_kinematics(dt)
            disk_speed = disk_kin[4][2]
        target = getattr(self, "_angular_speed_rad_s", self.config.angular_speed_rad_s)
        self._observe_motion(sim_time_s, board_z, disk_speed, target)
        if self._motion_failure:
            return
        arm_forces = (
            board_obj.read_substep_arm_contact_forces()
            if hasattr(board_obj, "read_substep_arm_contact_forces")
            else {}
        )
        forces = tuple(
            arm_forces.get(arm, {}).get(finger, 0.0)
            for arm in ("left", "right")
            for finger in ("left_finger_n", "right_finger_n")
        )
        if not self.seated_while_held:
            if not self._both_holding(forces):
                self.dual_grasp_since = None
                if self.dual_grasped_in_air:
                    support = (
                        board_obj.read_substep_support_contact("turntable")
                        if hasattr(board_obj, "read_substep_support_contact")
                        else 0.0
                    )
                    if support > 0.20:
                        half_size = getattr(board_obj, "_cached_half_size", None)
                        if half_size is None:
                            half_size = board_obj.spec.parameters["half_size"]
                        plate_state = {
                            "position": board_pos,
                            "rotation": board_rot,
                            "half_size": half_size,
                            "velocity": board_vel,
                            "angular_velocity": board_ang,
                        }
                        disk_state = self._substep_disk_state(disk_obj, disk_kin, dt, disk_speed)
                        if measure_insertion(
                            plate_state,
                            disk_state,
                            geometric_tolerance_m=0.002,
                            seat_tolerance_m=0.005,
                            tilt_tolerance_rad=0.12,
                        ).geometrically_seated:
                            self.seated_while_held = True
                if not self.seated_while_held:
                    return
            else:
                half_size = getattr(board_obj, "_cached_half_size", None)
                if half_size is None:
                    half_size = board_obj.spec.parameters["half_size"]

                if not self.dual_grasped_in_air:
                    rest_obj = scene.get("board_rest")
                    if hasattr(rest_obj, "spec"):
                        rest_top = rest_obj.spec.position[2] + rest_obj.spec.parameters.get(
                            "support_height_m", 0.0
                        )
                    else:
                        rest_top = rest_obj.get_state()["floor_z"]
                    plate_z_extent = sum(abs(r) * h for r, h in zip(board_rot[2], half_size))
                    rest_support = (
                        board_obj.read_substep_support_contact("board_rest")
                        if hasattr(board_obj, "read_substep_support_contact")
                        else 0.0
                    )
                    self._observe_lift(sim_time_s, board_z - plate_z_extent, rest_top, rest_support)

                # A transient seat between snapshots requires measured contact on all four fingers.
                if not self.dual_grasped_in_air or min(forces) < 0.13:
                    return

                support = (
                    board_obj.read_substep_support_contact("turntable")
                    if hasattr(board_obj, "read_substep_support_contact")
                    else 0.0
                )
                if support <= 0.35:
                    return

                disk_pos, _, disk_rot, disk_vel, disk_ang = disk_obj.read_substep_kinematics(dt)
                plate_state = {
                    "position": board_pos,
                    "rotation": board_rot,
                    "half_size": half_size,
                    "velocity": board_vel,
                    "angular_velocity": board_ang,
                }
                disk_state = {
                    "position": disk_pos,
                    "rotation": disk_rot,
                    "velocity": disk_vel,
                    "angular_velocity": disk_ang,
                }
                if measure_insertion(plate_state, disk_state).geometrically_seated:
                    self.seated_while_held = True
                return

        ready = self._substep_ready(
            scene,
            dt,
            offset,
            board_obj,
            board_pos,
            board_rot,
            board_vel,
            board_ang,
            disk_obj,
            disk_kin,
            disk_speed,
            target,
            forces,
        )
        if ready is None:
            return
        self.since, complete = continuous_hold(
            self.since, sim_time_s, ready, self.config.required_dwell_s
        )
        if complete:
            self._latched_success = True

    def begin_score_window(self, length):
        if (
            self.config.get("probe_offset_m") is not None
            or self._motion_failure
            or self._latched_success
        ):
            return None
        target = float(getattr(self, "_angular_speed_rad_s", self.config.angular_speed_rad_s))
        already_lifted = bool(self.dual_grasped_in_air)
        already_seated = bool(self.seated_while_held)
        could_lift = already_lifted
        could_seat = already_seated
        cached_half = None
        cached_rest_top = None

        def copy_vec3(v):
            return (float(v[0]), float(v[1]), float(v[2]))

        def copy_rot(r):
            return tuple((float(row[0]), float(row[1]), float(row[2])) for row in r)

        def read_disk_sample(disk_obj, disk_kin, dt, *, need_ang=False):
            if disk_kin is None:
                if hasattr(disk_obj, "read_substep_kinematics"):
                    disk_kin = disk_obj.read_substep_kinematics(dt)
                elif hasattr(disk_obj, "get_state"):
                    disk_s = disk_obj.get_state()
                    return (
                        copy_vec3(disk_s["position"]),
                        copy_rot(disk_s["rotation"]),
                        copy_vec3(disk_s["velocity"]),
                        None,
                    )
                else:
                    return None
            return (
                copy_vec3(disk_kin[0]),
                copy_rot(disk_kin[2]),
                copy_vec3(disk_kin[3]),
                copy_vec3(disk_kin[4]) if need_ang and disk_kin[4] is not None else None,
            )

        def observe(scene, dt, now):
            nonlocal could_lift, could_seat, cached_half, cached_rest_top
            board_obj = scene.get("board")
            board_pos, _, board_rot, board_vel, board_ang = board_obj.read_substep_kinematics(dt)
            offset = getattr(getattr(scene, "loader", None), "offset", (0.0, 0.0, 0.0))
            ox, oy, oz = float(offset[0]), float(offset[1]), float(offset[2])
            b_pos = copy_vec3(board_pos)
            board_z = b_pos[2] - oz
            disk_obj = scene.get("turntable")
            disk_kin = None
            if hasattr(disk_obj, "read_substep_hinge"):
                _, disk_speed, _, _ = disk_obj.read_substep_hinge(dt)
            else:
                disk_kin = disk_obj.read_substep_kinematics(dt)
                disk_speed = disk_kin[4][2]
            disk_speed = float(disk_speed)
            arm_forces = (
                board_obj.read_substep_arm_contact_forces()
                if hasattr(board_obj, "read_substep_arm_contact_forces")
                else {}
            )
            forces = (
                float(arm_forces.get("left", {}).get("left_finger_n", 0.0)),
                float(arm_forces.get("left", {}).get("right_finger_n", 0.0)),
                float(arm_forces.get("right", {}).get("left_finger_n", 0.0)),
                float(arm_forces.get("right", {}).get("right_finger_n", 0.0)),
            )
            both_holding = max(forces[0], forces[1]) >= 0.08 and max(forces[2], forces[3]) >= 0.08
            half_size = rest_top = support = None
            rest_support = 0.0
            finger_mids = False
            disk_sample = disk_ang_sample = b_rot = b_vel = b_ang = None

            def get_half():
                nonlocal cached_half
                if cached_half is None:
                    h = getattr(board_obj, "_cached_half_size", None)
                    if h is None:
                        h = board_obj.spec.parameters["half_size"]
                    cached_half = copy_vec3(h)
                return cached_half

            def get_support():
                nonlocal support
                if support is None:
                    support = float(
                        board_obj.read_substep_support_contact("turntable")
                        if hasattr(board_obj, "read_substep_support_contact")
                        else 0.0
                    )
                return support

            if not already_seated:
                if both_holding:
                    could_lift = True
                    if not already_lifted:
                        half_size = get_half()
                        b_rot = copy_rot(board_rot)
                        if cached_rest_top is None:
                            rest_obj = scene.get("board_rest")
                            if hasattr(rest_obj, "spec"):
                                cached_rest_top = float(
                                    rest_obj.spec.position[2]
                                    + rest_obj.spec.parameters.get("support_height_m", 0.0)
                                )
                                rest_top = cached_rest_top
                            else:
                                rest_top = float(rest_obj.get_state()["floor_z"])
                        else:
                            rest_top = cached_rest_top
                        rest_support = float(
                            board_obj.read_substep_support_contact("board_rest")
                            if hasattr(board_obj, "read_substep_support_contact")
                            else 0.0
                        )
                    if min(forces) >= 0.13 and get_support() > 0.35:
                        could_seat = True
                        half_size = get_half()
                        if b_rot is None:
                            b_rot = copy_rot(board_rot)
                        b_vel = copy_vec3(board_vel)
                        b_ang = copy_vec3(board_ang)
                        disk_ang_sample = read_disk_sample(disk_obj, disk_kin, dt, need_ang=True)
                elif could_lift and get_support() > 0.20:
                    could_seat = True
                    half_size = get_half()
                    b_rot = copy_rot(board_rot)
                    b_vel = copy_vec3(board_vel)
                    b_ang = copy_vec3(board_ang)
                    disk_sample = read_disk_sample(disk_obj, disk_kin, dt)

            if (
                (already_seated or could_seat)
                and max(forces) < 0.08
                and abs(disk_speed - target) <= 0.45 * target
                and get_support() > 0.20
            ):
                finger_mids = self._substep_finger_mid_positions(scene, (ox, oy, oz))
                if finger_mids is not False:
                    board_local = (b_pos[0] - ox, b_pos[1] - oy, board_z)
                    if finger_mids is None or self._fingers_clear(finger_mids, board_local):
                        if half_size is None:
                            half_size = get_half()
                        if b_rot is None:
                            b_rot = copy_rot(board_rot)
                        if b_vel is None:
                            b_vel = copy_vec3(board_vel)
                        if b_ang is None:
                            b_ang = copy_vec3(board_ang)
                        if disk_sample is None:
                            disk_sample = read_disk_sample(disk_obj, disk_kin, dt)

            return (
                float(now),
                board_z,
                disk_speed,
                forces,
                b_pos,
                b_rot,
                b_vel,
                b_ang,
                (ox, oy, oz),
                half_size,
                rest_top,
                rest_support,
                support,
                finger_mids,
                disk_sample,
                disk_ang_sample,
            )

        return ScoreWindow(self, length, observe, self._rot_window)

    def _rot_window(self, frames, dt):
        target = float(getattr(self, "_angular_speed_rad_s", self.config.angular_speed_rad_s))
        required_dwell = float(self.config.required_dwell_s)
        n = len(frames)
        times = np.fromiter((f[0] for f in frames), dtype=np.float64, count=n)
        board_zs = np.fromiter((f[1] for f in frames), dtype=np.float64, count=n)
        speeds = np.fromiter((f[2] for f in frames), dtype=np.float64, count=n)
        speed_bad = ((times >= 0.4 - 1e-9) & (speeds < 0.20 * target)).tolist()
        dropped = (board_zs < 0.77).tolist()
        for i, frame in enumerate(frames):
            if self._motion_failure is not None or self._latched_success:
                break
            (
                now,
                board_z,
                disk_speed,
                forces,
                b_pos,
                b_rot,
                b_vel,
                b_ang,
                offset,
                half_size,
                rest_top,
                rest_support,
                support,
                finger_mids,
                disk_sample,
                disk_ang_sample,
            ) = frame
            if speed_bad[i]:
                if self.speed_violation_since is None:
                    self.speed_violation_since = now
                if now - self.speed_violation_since >= 1.8 - 1e-9:
                    self._motion_failure = "turntable_speed_lost"
                    break
            else:
                self.speed_violation_since = None
            if dropped[i]:
                self._motion_failure = "board_dropped"
                break
            loose_geometry = None
            if not self.seated_while_held:
                if not self._both_holding(forces):
                    self.dual_grasp_since = None
                    if self.dual_grasped_in_air and support is not None and support > 0.20:
                        plate_state = {
                            "position": b_pos,
                            "rotation": b_rot,
                            "half_size": half_size,
                            "velocity": b_vel,
                            "angular_velocity": b_ang,
                        }
                        d_pos, d_rot, d_vel, _ = disk_sample
                        disk_state = {
                            "position": d_pos,
                            "rotation": d_rot,
                            "velocity": d_vel,
                            "angular_velocity_rad_s": disk_speed,
                        }
                        loose_geometry = measure_insertion(
                            plate_state,
                            disk_state,
                            geometric_tolerance_m=0.002,
                            seat_tolerance_m=0.005,
                            tilt_tolerance_rad=0.12,
                        )
                        if loose_geometry.geometrically_seated:
                            self.seated_while_held = True
                    if not self.seated_while_held:
                        continue
                else:
                    if not self.dual_grasped_in_air:
                        plate_z_extent = sum(abs(r) * h for r, h in zip(b_rot[2], half_size))
                        self._observe_lift(now, board_z - plate_z_extent, rest_top, rest_support)
                    if not self.dual_grasped_in_air or min(forces) < 0.13:
                        continue
                    if support is None or support <= 0.35:
                        continue
                    plate_state = {
                        "position": b_pos,
                        "rotation": b_rot,
                        "half_size": half_size,
                        "velocity": b_vel,
                        "angular_velocity": b_ang,
                    }
                    d_pos, d_rot, d_vel, d_ang = disk_ang_sample
                    disk_state = (
                        {
                            "position": d_pos,
                            "rotation": d_rot,
                            "velocity": d_vel,
                            "angular_velocity": d_ang,
                        }
                        if d_ang is not None
                        else {
                            "position": d_pos,
                            "rotation": d_rot,
                            "velocity": d_vel,
                            "angular_velocity_rad_s": disk_speed,
                        }
                    )
                    if measure_insertion(plate_state, disk_state).geometrically_seated:
                        self.seated_while_held = True
                    continue

            if (
                max(forces) >= 0.08
                or abs(disk_speed - target) > 0.45 * target
                or support is None
                or support <= 0.20
                or finger_mids is False
            ):
                ready = False
            else:
                board_local = (b_pos[0] - offset[0], b_pos[1] - offset[1], board_z)
                if finger_mids is not None and not self._fingers_clear(finger_mids, board_local):
                    ready = False
                else:
                    if loose_geometry is None:
                        plate_state = {
                            "position": b_pos,
                            "rotation": b_rot,
                            "half_size": half_size,
                            "velocity": b_vel,
                            "angular_velocity": b_ang,
                        }
                        d_pos, d_rot, d_vel, _ = disk_sample
                        disk_state = {
                            "position": d_pos,
                            "rotation": d_rot,
                            "velocity": d_vel,
                            "angular_velocity_rad_s": disk_speed,
                        }
                        loose_geometry = measure_insertion(
                            plate_state,
                            disk_state,
                            geometric_tolerance_m=0.002,
                            seat_tolerance_m=0.005,
                            tilt_tolerance_rad=0.12,
                        )
                    if not (
                        loose_geometry.geometrically_seated
                        and loose_geometry.relative_linear_speed_m_s < 0.025
                        and loose_geometry.relative_angular_speed_rad_s < 0.45 * target
                    ):
                        ready = False
                    elif finger_mids is None:
                        ready = None
                    else:
                        ready = True
            if ready is None:
                continue
            self.since, complete = continuous_hold(self.since, now, ready, required_dwell)
            if complete:
                self._latched_success = True
                break

    subtask_weights = {
        "bimanual_lift": 30,
        "seated_while_held": 40,
        "released_on_turntable": 20,
        "native": 10,
    }

    def subtask_progress(self, state, result):
        return {
            "bimanual_lift": (30, self.dual_grasped_in_air),
            "seated_while_held": (40, self.seated_while_held),
            "released_on_turntable": (
                20,
                (self._latched_success or self.since is not None)
                and result.status != TaskStatus.FAILURE,
            ),
        }

    @measured_progress
    def evaluate(self, state):
        metrics = self.process.copy()
        if self.config.get("probe_offset_m") is not None:
            return TaskResult(TaskStatus.RUNNING, "", metrics)
        plate = state["entities"]["board"]
        disk = state["entities"]["turntable"]
        now = state["sim_time_s"]
        target = getattr(self, "_angular_speed_rad_s", self.config.angular_speed_rad_s)
        if self._latched_success:
            metrics["dual_grasped_in_air"] = float(self.dual_grasped_in_air)
            metrics["seated_while_held"] = float(self.seated_while_held)
            geometry = measure_insertion(
                plate,
                disk,
                geometric_tolerance_m=0.002,
                seat_tolerance_m=0.005,
                tilt_tolerance_rad=0.12,
            )
            metrics.update(geometry.as_metrics())
            return TaskResult(TaskStatus.SUCCESS, "both_pins_seated_released_and_rotating", metrics)
        self._observe_motion(now, plate["position"][2], disk["angular_velocity_rad_s"], target)
        if self._motion_failure:
            return TaskResult(TaskStatus.FAILURE, self._motion_failure, metrics)

        forces = board_finger_forces(plate)
        supports = plate.get("support_contact_n", {})
        if self._both_holding(forces):
            plate_z_extent = sum(
                abs(r) * h for r, h in zip(plate["rotation"][2], plate["half_size"])
            )
            self._observe_lift(
                now,
                plate["position"][2] - plate_z_extent,
                state["entities"]["board_rest"]["floor_z"],
                supports.get("board_rest", 0.0),
            )
        else:
            self.dual_grasp_since = None
        metrics["dual_grasped_in_air"] = float(self.dual_grasped_in_air)
        geometry = measure_insertion(
            plate,
            disk,
            geometric_tolerance_m=0.002,
            seat_tolerance_m=0.005,
            tilt_tolerance_rad=0.12,
        )
        metrics.update(geometry.as_metrics())
        support = supports.get("turntable", 0.0)
        self.seated_while_held |= (
            self.dual_grasped_in_air and geometry.geometrically_seated and support > 0.20
        )
        metrics["seated_while_held"] = float(self.seated_while_held)
        robots = state["robots"]
        clear = max(forces) < 0.08 and all(
            arm in robots
            and (
                robots[arm]["finger_mid_position"][2] > plate["position"][2] + 0.040
                or hypot(
                    robots[arm]["finger_mid_position"][0] - plate["position"][0],
                    robots[arm]["finger_mid_position"][1] - plate["position"][1],
                )
                > 0.16
            )
            for arm in ("left", "right")
        )
        ready = (
            self.seated_while_held
            and geometry.geometrically_seated
            and clear
            and support > 0.20
            and geometry.relative_linear_speed_m_s < 0.025
            and geometry.relative_angular_speed_rad_s < 0.45 * target
            and abs(disk["angular_velocity_rad_s"] - target) <= 0.45 * target
        )
        return self.held_success(state, ready, "both_pins_seated_released_and_rotating", metrics)
