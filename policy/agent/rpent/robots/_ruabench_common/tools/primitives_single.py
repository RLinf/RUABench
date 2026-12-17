"""Full cuRobo paths sampled like RPent's RoboDojo primitives."""

import math

import numpy as np
from rpent.tools import ToolResult, tool
from scipy.spatial.transform import Rotation


def _positive(value, name):
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be positive and finite")


def _budget(value):
    if (
        isinstance(value, (bool, np.bool_))
        or not isinstance(value, (int, np.integer))
        or not 1 <= value <= 256
    ):
        raise ValueError("step budget must be an integer in [1, 256]")


def _wrap(angle):
    return (angle + math.pi) % (2 * math.pi) - math.pi


def _rotation(quaternion):
    q = np.asarray(quaternion, dtype=float)
    if q.shape != (4,) or not np.isfinite(q).all() or np.linalg.norm(q) < 1e-9:
        raise ValueError("expected a finite nonzero wxyz quaternion")
    return Rotation.from_quat(q, scalar_first=True)


def _angles(rotation):
    matrix = rotation.as_matrix()
    if np.hypot(matrix[0, 0], matrix[1, 0]) < 1e-6:
        raise ValueError("hand X axis is vertical; yaw is undefined at this orientation")
    return math.atan2(matrix[1, 0], matrix[0, 0]), math.atan2(matrix[1, 2], -matrix[2, 2])


class SingleArmPrimitives:
    def __init__(self, env, check_cancelled):
        self.env, self.check_cancelled = env, check_cancelled

    def _width(self, gripper):
        if not math.isfinite(gripper) or not -1 <= gripper <= 1:
            raise ValueError("gripper must be in [-1, 1]: -1 open, +1 close")
        return (1 - gripper) * 0.5 * self.env.metadata["gripper_max_width_m"]

    def _period(self):
        hz = self.env.metadata["control_hz"]
        _positive(hz, "control_hz")
        return 1 / hz

    def _state(self):
        self.check_cancelled()
        feedback = self.env.motion_state()
        if feedback["episode_id"] != self.env.last_obs["episode_id"]:
            raise RuntimeError("robot feedback belongs to a different episode")
        return self.env._execution_result(feedback)

    def _move(self, name, xyz, quat, gripper, substeps, tol, ori_tol):
        if (
            isinstance(substeps, (bool, np.bool_))
            or not isinstance(substeps, (int, np.integer))
            or substeps not in {1, 5, 10, 25}
        ):
            raise ValueError("substeps must be 1, 5, 10 or 25")
        _positive(tol, "tol")
        _positive(ori_tol, "ori_tol")
        width = None if gripper is None else self._width(gripper)
        target = np.asarray(xyz, dtype=float)
        if target.shape != (3,) or not np.isfinite(target).all():
            raise ValueError("xyz must contain three finite world-frame metres")
        rotation = None if quat is None else _rotation(quat)
        feedback = self._state()
        if rotation is None:
            rotation = _rotation(feedback["robot_state"]["hand_quaternion"])
        planned = self.env.plan_path(target.tolist(), rotation.as_quat(scalar_first=True).tolist())
        self.check_cancelled()
        if planned["status"] != "Success":
            feedback = self._state()
            return ToolResult(
                data={
                    "name": name,
                    "success": False,
                    "completed": False,
                    "converged": False,
                    "stop_reason": "plan_failed" if feedback["status"]["active"] else "episode_end",
                    "plan_status": planned["status"],
                    "error": planned.get("error", "path planning failed"),
                    "steps_used": 0,
                    "recoverable": feedback["status"]["active"],
                    "sim_time_s": feedback["sim_time_s"],
                    "robot_state": feedback["robot_state"],
                }
            )
        path = np.asarray(planned["position"], dtype=float)
        names = planned["joint_names"]
        if (
            path.ndim != 2
            or not len(path)
            or path.shape[1] != len(names)
            or not np.isfinite(path).all()
        ):
            raise ValueError("planner returned an invalid joint path")
        if substeps == 1:
            path = path[-1:]
        elif len(path) > substeps:
            path = path[np.linspace(0, len(path) - 1, substeps).astype(int)]
        used, max_drift = 0, 0.0
        start = np.asarray(feedback["robot_state"]["hand_position"])
        for q in path:
            self.check_cancelled()
            if not feedback["status"]["active"]:
                break
            action = {
                "robot_id": self.env.metadata["robot_id"],
                "kind": "joint_abs",
                "joint_names": names,
                "values": q.tolist(),
                "duration_s": self._period(),
            }
            if width is not None:
                action["gripper_width_m"] = width
            feedback = self.env.control("execute", {"actions": [action]})
            used += 1
            max_drift = max(
                max_drift,
                float(np.linalg.norm(np.asarray(feedback["robot_state"]["hand_position"]) - start)),
            )
        actual = feedback["robot_state"]
        distance = float(np.linalg.norm(target - np.asarray(actual["hand_position"])))
        angle = float((rotation * _rotation(actual["hand_quaternion"]).inv()).magnitude())
        completed = used == len(path)
        return ToolResult(
            data={
                "name": name,
                "success": completed,
                "completed": completed,
                "stop_reason": "completed" if completed else "episode_end",
                "plan_status": planned["status"],
                "target_xyz": target.tolist(),
                "final_eef_pos": actual["hand_position"],
                "final_dist_m": distance,
                "final_orientation_error_rad": angle,
                "converged": distance < tol and angle < ori_tol,
                "steps_used": used,
                "waypoints": len(path),
                "substeps": substeps,
                "max_pos_drift_m": max_drift,
                "sim_time_s": feedback["sim_time_s"],
                "terminated": feedback["status"]["success"],
                "truncated": not feedback["status"]["active"] and not feedback["status"]["success"],
            }
        )

    @tool
    def move_pose(
        self,
        xyz: list[float],
        *,
        target_quaternion: list[float],
        gripper: float | None = None,
        substeps: int = 25,
        tol: float = 0.012,
        ori_tol: float = 0.05,
    ) -> ToolResult:
        """Plan to world XYZ metres and an explicit world wxyz target_quaternion.
        [0,1,0,0] points fingers down with jaws opening along world Y. Omitted gripper
        command is held (gripper: -1 open, +1 close). substeps defaults to 25 and
        accepts 1, 5, 10, or 25. Each waypoint executes for 1/control_hz seconds;
        sampling changes timing and can skip detours. Planning checks robot self/table
        collisions only, not objects or held cargo. Inspect converged and final_dist_m.
        """
        return self._move("move_pose", xyz, target_quaternion, gripper, substeps, tol, ori_tol)

    @tool
    def move_delta(
        self,
        dxyz: list[float],
        *,
        delta_yaw: float | None = None,
        delta_pitch: float | None = None,
        gripper: float | None = None,
        substeps: int = 5,
        tol: float = 0.012,
        ori_tol: float = 0.05,
    ) -> ToolResult:
        """Plan a short relative world-frame displacement [dx, dy, dz] in metres from
        the arm's current hand_position, with optional world-Z delta_yaw and world-X
        delta_pitch in radians. Defaults to substeps=5 (accepts 1, 5, 10, or 25) for
        responsive micro-adjustments, hinged lid arcs, pouring tilts, or moving targets.
        Omitted orientation and gripper command are held.
        """
        delta = np.asarray(dxyz, dtype=float)
        if delta.shape != (3,) or not np.isfinite(delta).all():
            raise ValueError("dxyz must contain three finite world-frame metres")
        if delta_yaw is not None and not math.isfinite(delta_yaw):
            raise ValueError("delta_yaw must be finite")
        if delta_pitch is not None and not math.isfinite(delta_pitch):
            raise ValueError("delta_pitch must be finite")
        feedback = self._state()
        state = feedback["robot_state"]
        start = np.asarray(state["hand_position"], dtype=float)
        target = (start + delta).tolist()
        quat = None
        if delta_yaw is not None or delta_pitch is not None:
            rot = _rotation(state["hand_quaternion"])
            if delta_yaw is not None:
                rot = Rotation.from_rotvec([0.0, 0.0, delta_yaw]) * rot
            if delta_pitch is not None:
                rot = Rotation.from_rotvec([delta_pitch, 0.0, 0.0]) * rot
            quat = rot.as_quat(scalar_first=True).tolist()
        result = self._move("move_delta", target, quat, gripper, substeps, tol, ori_tol)
        result.data["requested_dxyz"] = delta.tolist()
        if "final_eef_pos" in result.data:
            result.data["delta_xyz_achieved"] = (
                np.asarray(result.data["final_eef_pos"], dtype=float) - start
            ).tolist()
        return result

    def _rotate(self, name, target, delta, pitch, gripper, substeps, tol, pos_tol):
        if (target is None) == (delta is None):
            raise ValueError("provide exactly one absolute target or relative delta")
        if not math.isfinite(target if target is not None else delta):
            raise ValueError("rotation angle must be finite")
        _positive(pos_tol, "pos_tol")
        feedback = self._state()
        rotation = _rotation(feedback["robot_state"]["hand_quaternion"])
        if target is not None:
            delta = _wrap(target - _angles(rotation)[1 if pitch else 0])
        axis = [delta, 0, 0] if pitch else [0, 0, delta]
        result = self._move(
            name,
            feedback["robot_state"]["hand_position"],
            (Rotation.from_rotvec(axis) * rotation).as_quat(scalar_first=True).tolist(),
            gripper,
            substeps,
            0.012,
            tol,
        )
        if "max_pos_drift_m" in result.data:
            result.data["position_hold_ok"] = result.data["max_pos_drift_m"] <= pos_tol
        return result

    @tool
    def rotate_wrist(
        self,
        *,
        target_yaw: float | None = None,
        delta_yaw: float | None = None,
        gripper: float | None = None,
        substeps: int = 25,
        tol: float = 0.02,
        pos_tol: float = 0.03,
    ) -> ToolResult:
        """Plan a world-Z rotation in radians at current hand XYZ.
        Supply target_yaw OR delta_yaw. Full planning may move the hand along the
        path; position_hold_ok checks sampled feedback, not continuous safety.
        Omitted gripper command is held. Same substeps choices as move_pose.
        """
        return self._rotate(
            "rotate_wrist", target_yaw, delta_yaw, False, gripper, substeps, tol, pos_tol
        )

    @tool
    def rotate_pitch(
        self,
        *,
        target_pitch: float | None = None,
        delta_pitch: float | None = None,
        gripper: float | None = None,
        substeps: int = 25,
        tol: float = 0.02,
        pos_tol: float = 0.03,
    ) -> ToolResult:
        """Plan a world-X rotation in radians at current hand XYZ.
        Supply target_pitch (atan2(R12,-R22)) OR delta_pitch. Use move_pose for
        general 3-D orientation. Same sampling as move_pose. Inspect position_hold_ok;
        the path need not keep hand position fixed.
        """
        return self._rotate(
            "rotate_pitch", target_pitch, delta_pitch, True, gripper, substeps, tol, pos_tol
        )

    def _gripper(self, name, gripper, steps):
        _budget(steps)
        width = self._width(gripper)
        self.check_cancelled()
        feedback = self.env.control(
            "gripper", {"width_m": width, "duration_s": steps * self._period()}
        )
        return ToolResult(
            data={
                "name": name,
                "gripper": gripper,
                "steps": steps,
                "target_width_m": width,
                "final_gripper_opening": feedback["robot_state"]["finger_gap"],
                "sim_time_s": feedback["sim_time_s"],
                "terminated": feedback["status"]["success"],
                "truncated": not feedback["status"]["active"] and not feedback["status"]["success"],
                "note": "Finger opening is not proof of grasp or successful placement.",
            }
        )

    @tool
    def set_gripper(self, *, gripper: float = -1.0, steps: int = 5) -> ToolResult:
        """Hold the arm and set opening for steps/control_hz seconds. -1 open, +1 close.
        Environment motion and task verdicts continue throughout.
        """
        return self._gripper("set_gripper", gripper, steps)

    @tool
    def release(self, *, max_steps: int = 20) -> ToolResult:
        """Open the gripper for max_steps/control_hz seconds; does not retreat."""
        return self._gripper("release", -1.0, max_steps)
