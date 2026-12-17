"""cuRobo robot model resolution, validation, and IK backend."""

import re
from contextlib import contextmanager
from math import isfinite, pi
from pathlib import Path

import numpy as np

from ruabench.core.types import Pose

FIXED_POINT_TOOL_FRAME = "ruabench_fixed_tip"


# x, y, z, radius in mm. Fitted to the enabled collision meshes of the two
# compact USDs in each URDF link frame. The long fingers share the same parts.
# Only the metacarpals and proximal phalanges mirror the local Z coordinate.
_COMPACT_URDF = re.compile(r"arx5_sharpa_(left|right)_compact\.urdf")
_FINGER = {
    "MCP_VL": [(0, 0, 0, 14.2)],
    "PP": [(15, 0, -0.2, 13), (26, 0, -0.2, 13), (38, 0, 0.2, 12.8), (48.5, 0, 1.5, 12.5)],
    "MP": [(6, -0.5, 0, 13), (18, -0.5, 0, 12.5), (30, -0.5, 0, 12)],
    "DP": [(5.6, -1.5, 0, 10.5), (14.4, -3.4, 0, 10), (23, -4.5, 0, 9.5)],
    "elastomer": [(0, -21.9, -0.6, 9), (0, -12.8, -2.8, 9)],
}
_THUMB = {
    "MC": [
        (66.3, -9.2, -8.6, 16.8),
        (56.6, -10.2, -6.6, 22.1),
        (45, -9.8, -10.7, 22.1),
        (33.4, -10.4, -10.8, 22),
        (22, -10.9, -10.8, 21.6),
        (11.2, -13.2, -9.6, 18.6),
    ],
    "PP": [(13, 0, 1.1, 13), (22, 0, 0.8, 13.4), (29.8, 0, 1, 13), (40.2, 0, 2, 12.5)],
    "DP": [(6, -1.9, 0, 12.9), (16.2, -2.5, 0, 12.4), (27.1, -6.7, 0, 10.7)],
    "elastomer": [(0, -25.3, 0.7, 9.9), (0, -16.9, -2.7, 10.2)],
}
_PINKY_MC = [
    (0.8, 7.1, 33.9, 17.9),
    (7.5, 16.8, 25.8, 15.6),
    (25.9, 6.6, 46.5, 17.3),
    (23, 7.2, 33.2, 17.7),
    (12.4, 7.3, 45, 16.6),
    (0.5, 6.8, 19.1, 17.9),
    (21.9, 6.8, 19.2, 18),
    (-1.4, 6.9, 47.3, 16.9),
]


def finger_spheres(side):
    """Return cuRobo spheres tied to moving phalanges and fixed pad children."""
    result = {}
    for digit in ("thumb", "index", "middle", "ring", "pinky"):
        parts = _THUMB if digit == "thumb" else _FINGER
        if digit == "pinky":
            parts = {"MC": _PINKY_MC, **parts}
        for part, rows in parts.items():
            sign = -1 if side == "right" and part in {"MC", "PP"} else 1
            result[f"{side}_{digit}_{part}"] = [
                {"center": [x / 1000, y / 1000, sign * z / 1000], "radius": r / 1000}
                for x, y, z, r in rows
            ]
    return result


def add_compact_fingers(kinematics, side):
    """Complete the external palm-only model without replacing authored spheres."""
    links = kinematics["collision_link_names"]
    spheres = kinematics["collision_spheres"]
    ignore = kinematics["self_collision_ignore"]
    hand = [f"{side}_hand_wrist", f"{side}_hand_C_MC"]
    for link, rows in finger_spheres(side).items():
        if link in links and spheres.get(link):
            hand.append(link)
            continue
        if link not in links:
            links.append(link)
        if not spheres.get(link):
            spheres[link] = rows
        kinematics["self_collision_buffer"].setdefault(link, 0.0)
        if link not in kinematics["grasp_contact_link_names"]:
            kinematics["grasp_contact_link_names"].append(link)
        # Within one locked hand, neighboring covers overlap and fingertips may
        # touch the palm or grasped payload. Keep all checks against the arm,
        # the other hand and the world, as for the FR3 Wave01.
        neighbors = ignore.setdefault(link, [])
        neighbors.extend(other for other in (*hand, "attached_object") if other not in neighbors)
        hand.append(link)


def resolve_custom_model_assets(model, model_path, *, check_urdf=True):
    """Resolve only project-owned model paths; SDK model semantics stay intact."""
    from copy import deepcopy

    result = deepcopy(model)
    root = Path(model_path).resolve().parent
    kinematics = result["robot_cfg"]["kinematics"]
    for key in ("urdf_path", "asset_root_path", "collision_spheres"):
        value = kinematics.get(key)
        if isinstance(value, str) and value:
            path = Path(value).expanduser()
            kinematics[key] = str((root / path).resolve())
    urdf = kinematics.get("urdf_path")
    if check_urdf and urdf is not None and not Path(urdf).is_file():
        raise FileNotFoundError(f"custom robot URDF is missing: {urdf}")
    if urdf:
        compact = _COMPACT_URDF.fullmatch(Path(urdf).name)
        if compact:
            add_compact_fingers(kinematics, compact[1])
    return result


def planner_model_config(model):
    """Resolve an external YAML for inspection without initializing the planner."""
    path = Path(model)
    if not path.is_absolute():
        return model
    import yaml

    return resolve_custom_model_assets(yaml.safe_load(path.read_text()), path, check_urdf=False)


def load_robot_model(model_name):
    from curobo._src.util.config_io import join_path, resolve_config
    from curobo.content import get_robot_configs_path

    if not isinstance(model_name, str) or not model_name:
        raise ValueError("robot requires an explicit planner model")
    path = Path(model_name)
    if path.is_absolute():
        return resolve_custom_model_assets(resolve_config(str(path)), path)
    return resolve_config(join_path(get_robot_configs_path(), model_name))


def lock_transform_model(model, values):
    """Build the SDK input used solely to recompute fixed joint transforms."""
    from copy import deepcopy

    result = deepcopy(model)
    kin = result["robot_cfg"]["kinematics"]
    kin["lock_joints"] = dict(values)
    # The SDK derives the link tree from collision_link_names. Keep that tree
    # and its ordering but avoid constructing millions of discarded sphere
    # pairs on every finger adjustment. The live solver retains its full model.
    if _COMPACT_URDF.fullmatch(Path(kin.get("urdf_path") or "").name):
        kin["collision_spheres"] = {
            link: rows[:1] for link, rows in kin["collision_spheres"].items()
        }
        kin.setdefault("extra_collision_spheres", {})["attached_object"] = 0
    return result


def validated_locked_joints(model, robot, supplied):
    defaults = model["robot_cfg"]["kinematics"].get("lock_joints", {})
    values = defaults if supplied is None else supplied
    if (
        not isinstance(values, dict)
        or set(values) != set(defaults)
        or any(
            isinstance(value, (bool, np.bool_))
            or not isinstance(value, (int, float, np.integer, np.floating))
            or not isfinite(value)
            for value in values.values()
        )
    ):
        raise ValueError("invalid measured locked joint state")
    # The legacy Panda path did not reject measured gripper positions here.
    # Only angular hands use the measured-state tolerance, never command limits.
    if robot.get("hand_joint_units") == "rad":
        from ruabench.core.types import clamp_measured_positions

        names = tuple(robot.get("hand_joint_names", ()))
        if len(names) != len(defaults) or set(names) != set(defaults):
            raise ValueError("measured hand joint metadata does not match the model")
        tol = (
            0.35
            if (
                "sharpa" in str(robot.get("profile", ""))
                or str(robot.get("tool_frame", "")).endswith("_C_MC")
            )
            else 1e-4
        )
        positions = clamp_measured_positions(
            (values[name] for name in names), robot.get("hand_joint_limits", ()), tolerance=tol
        )
        return dict(zip(names, positions))
    return dict(values)


def with_fixed_point_tool(model, tool_frame):
    """Add a kinematic cost frame without altering any collision geometry."""
    from copy import deepcopy

    result = deepcopy(model)
    kinematics = result["robot_cfg"]["kinematics"]
    if FIXED_POINT_TOOL_FRAME in kinematics.get("extra_links", {}):
        raise ValueError("reserved fixed-point tool frame already exists")
    kinematics["tool_frames"] = [tool_frame, FIXED_POINT_TOOL_FRAME]
    kinematics.setdefault("extra_links", {})[FIXED_POINT_TOOL_FRAME] = {
        "fixed_transform": [0, 0, 0, 1, 0, 0, 0],
        "joint_name": "ruabench_fixed_tip_joint",
        "joint_type": "FIXED",
        "link_name": FIXED_POINT_TOOL_FRAME,
        "parent_link_name": tool_frame,
    }
    return result


def validate_collision_padding(padding):
    if not isinstance(padding, dict) or any(
        not isinstance(link, str)
        or not link.strip()
        or isinstance(value, (bool, np.bool_))
        or not isinstance(value, (int, float, np.integer, np.floating))
        or not isfinite(value)
        or value < 0
        for link, value in padding.items()
    ):
        raise ValueError(
            "collision_sphere_padding_m must map link names to finite nonnegative metres"
        )


def apply_collision_padding(kinematics, padding):
    """Add conservative planning clearance without changing physical colliders."""
    validate_collision_padding(padding)
    if not padding:
        return
    links = set(kinematics["collision_link_names"])
    if set(padding) - links:
        raise ValueError(f"unknown collision padding links: {sorted(set(padding) - links)}")
    old = kinematics.get("collision_sphere_buffer", 0.0)
    buffers = dict(old) if isinstance(old, dict) else {link: old for link in links}
    for link, value in padding.items():
        buffers[link] = buffers.get(link, 0.0) + value
    kinematics["collision_sphere_buffer"] = buffers


def validate_motion_config(config, *, require_device=True):
    import numpy as np

    integer_types = (int, np.integer)
    integer_settings = ("ik_seeds", "trajectory_seeds", "max_attempts", "attachment_spheres")
    positive_settings = (
        "interpolation_dt_s",
        "startup_timeout_s",
        "goal_timeout_s",
        "max_start_error_rad",
        "settle_error_rad",
        "gripper_settle_s",
        *integer_settings,
    )
    boolean_settings = {
        "nearby_ik",
        "compact_attachment_cover",
        "full_payload_collision_cache",
        "guarded_pose_local_ik",
    }
    required = {"python", "cache_dir", "device", *positive_settings}
    optional = boolean_settings | {
        "trajectory_iterations",
        "trajectory_time_scale",
        "pose_position_tolerance_m",
        "pose_orientation_tolerance_rad",
        "collision_cache_min_cuboids",
        "path_pose_cost_scale",
        "guarded_pose_max_joint_delta_rad",
        "collision_sphere_padding_m",
        "fixed_point_tcp_cost_scale",
    }
    if set(config) - optional != required or not (
        config["device"] is None
        and not require_device
        or isinstance(config["device"], str)
        and re.fullmatch(r"cuda:\d+", config["device"])
    ):
        raise ValueError("invalid cuRobo configuration fields or device")

    def finite_real(value):
        return (
            isinstance(value, (int, float, np.integer, np.floating))
            and not isinstance(value, bool)
            and isfinite(value)
        )

    for key in sorted(boolean_settings):
        if not isinstance(config.get(key, False), (bool, np.bool_)):
            raise ValueError(f"robot.motion.{key} must be boolean")
    validate_collision_padding(config.get("collision_sphere_padding_m", {}))
    cuboids = config.get("collision_cache_min_cuboids", 0)
    if not isinstance(cuboids, integer_types) or isinstance(cuboids, bool) or cuboids < 0:
        raise ValueError("robot.motion.collision_cache_min_cuboids must be a nonnegative integer")
    joint_delta = config.get("guarded_pose_max_joint_delta_rad", 1.0)
    if not finite_real(joint_delta) or not 0 < joint_delta <= pi:
        raise ValueError(
            "robot.motion.guarded_pose_max_joint_delta_rad must be finite and in (0, pi]"
        )
    scale = config.get("trajectory_time_scale", 1.0)
    if not finite_real(scale) or scale < 1:
        raise ValueError("robot.motion.trajectory_time_scale must be finite and >= 1")
    path_scale = config.get("path_pose_cost_scale", 1.0)
    if not finite_real(path_scale) or not 1 <= path_scale <= 1000:
        raise ValueError("robot.motion.path_pose_cost_scale must be finite and in [1, 1000]")
    tcp_scale = config.get("fixed_point_tcp_cost_scale", 0.0)
    if not finite_real(tcp_scale) or not 0 <= tcp_scale <= 1000:
        raise ValueError("robot.motion.fixed_point_tcp_cost_scale must be finite and in [0, 1000]")
    iterations = config.get("trajectory_iterations", 100)
    if (
        not isinstance(iterations, integer_types)
        or isinstance(iterations, bool)
        or iterations < 25
        or iterations % 25
    ):
        raise ValueError("robot.motion.trajectory_iterations must be a positive multiple of 25")
    for key in positive_settings:
        value = config[key]
        if not finite_real(value) or value <= 0:
            raise ValueError(f"invalid robot.motion.{key}")
        if key in integer_settings and not isinstance(value, integer_types):
            raise ValueError(f"robot.motion.{key} must be an integer")
    for key in ("pose_position_tolerance_m", "pose_orientation_tolerance_rad"):
        if key in config and (not finite_real(config[key]) or config[key] <= 0):
            raise ValueError(f"robot.motion.{key} must be positive and finite")
    for key in ("python", "cache_dir"):
        if config[key] is not None and (
            not isinstance(config[key], str) or not config[key].strip()
        ):
            raise ValueError(f"robot.motion.{key} must be a path")


def model_identity(robot):
    return (
        robot["robot_id"],
        robot["planner_model"],
        tuple(robot["joint_names"]),
        robot["tool_frame"],
    )


@contextmanager
def gpu_burst(slot, torch, device, *, refresh=False):
    """Finish enqueued CUDA work before another planner can enter the slot."""
    if slot is None:
        yield
        return
    with slot.burst(refresh=refresh):
        try:
            yield
        finally:
            torch.cuda.synchronize(device.device)


class IKBackend:
    _render_slot = None

    def __init__(self, config, robot):
        import curobo.runtime as runtime
        import torch
        import warp as wp
        from curobo.inverse_kinematics import InverseKinematics, InverseKinematicsCfg
        from curobo.types import DeviceCfg, GoalToolPose, JointState
        from curobo.types import Pose as SDKPose

        selected_device = torch.device(config["device"])
        torch.cuda.set_device(selected_device)
        self.torch, self.robot = torch, robot
        self.GoalToolPose, self.JointState, self.SDKPose = GoalToolPose, JointState, SDKPose
        self.device = DeviceCfg(device=torch.device(config["device"]))
        if config.get("cache_dir"):
            cache = Path(config["cache_dir"])
            runtime.cache_dir = str(cache / "curobo")
            wp.config.kernel_cache_dir = str(cache / "warp")
        self.model = load_robot_model(robot["planner_model"])
        self.locked_positions = validated_locked_joints(
            self.model, robot, robot.get("locked_joints")
        )
        self.model["robot_cfg"]["kinematics"]["lock_joints"] = self.locked_positions
        self.solver = InverseKinematics(
            InverseKinematicsCfg.create(
                robot=self.model,
                device_cfg=self.device,
                num_seeds=config["ik_seeds"],
                self_collision_check=True,
                use_cuda_graph=True,
            )
        )
        if robot["tool_frame"] not in self.solver.tool_frames:
            raise ValueError("IK model does not expose the configured native TCP")
        self.metadata = {
            "backend": "curobo_ik",
            "self_collision_check": True,
            "world_collision_check": False,
            "path_planning": False,
            "use_cuda_graph": True,
            "tool_frame": robot["tool_frame"],
            "device": config["device"],
        }

        if directory := config.get("_sharpa_render_dir"):
            from ruabench.core.resources import RenderSlot

            uuid = torch.cuda.get_device_properties(selected_device).uuid
            self._render_slot = RenderSlot(uuid, directory=directory)

    def _update_locked_joints(self, robot):
        """Update hand geometry before solving, without rebuilding the IK solver."""
        from curobo.kinematics import KinematicsCfg

        values = validated_locked_joints(self.model, robot, robot.get("locked_joints"))
        if values == self.locked_positions:
            return
        model = lock_transform_model(self.model, values)
        with gpu_burst(self._render_slot, self.torch, self.device, refresh=True):
            config = KinematicsCfg.from_data_dict(model, device_cfg=self.device)
            parameters = self.solver.kinematics.kinematics_config.clone()
            parameters.fixed_transforms.copy_(config.kinematics_config.fixed_transforms)
            parameters.lock_jointstate = config.kinematics_config.lock_jointstate
            models = {id(self.solver.kinematics): self.solver.kinematics}
            for rollout in self.solver.core.get_all_rollout_instances():
                kinematics = rollout.transition_model.robot_model
                models[id(kinematics)] = kinematics
            seed_solver = getattr(self.solver, "seed_ik_solver", None)
            for name in ("_robot_model", "_aux_robot_model"):
                kinematics = getattr(seed_solver, name, None)
                if kinematics is not None:
                    models[id(kinematics)] = kinematics
            for kinematics in models.values():
                kinematics.update_kinematics_config(parameters)
        self.locked_positions = values

    def joints(self, positions):
        return self.JointState.from_position(
            self.torch.tensor([positions], device=self.device.device, dtype=self.device.dtype),
            joint_names=self.robot["joint_names"],
        ).reorder(self.solver.kinematics.joint_names)

    def solve(self, packet):
        if packet.get("kind", "ee") != "ee":
            raise ValueError("IK accepts only EE requests")
        robot = packet.get("robot", self.robot)
        if model_identity(robot)[1:] != model_identity(self.robot)[1:]:
            raise ValueError("IK request changed the initialized robot model")
        self._update_locked_joints(robot)
        local = Pose(**packet["goal"]["pose"]).relative_to(Pose(**robot["base_pose"]))
        with gpu_burst(self._render_slot, self.torch, self.device):
            pose = self.SDKPose(
                position=self.torch.tensor(
                    [local.position_m], device=self.device.device, dtype=self.device.dtype
                ),
                quaternion=self.torch.tensor(
                    [local.orientation_wxyz], device=self.device.device, dtype=self.device.dtype
                ),
            )
            result = self.solver.solve_pose(
                self.GoalToolPose.from_poses({self.robot["tool_frame"]: pose}, num_goalset=1),
                current_state=self.joints(packet["current_positions_rad"]),
                return_seeds=1,
            )
        if not bool(result.success.reshape(-1)[0].item()):
            return {
                "success": False,
                "error": "IK target has no accepted solution",
                "error_code": "ik_no_solution",
            }
        solution = result.js_solution.reorder(self.robot["joint_names"])
        return {
            "success": True,
            "joint_names": self.robot["joint_names"],
            "positions_rad": solution.position.reshape(-1, len(self.robot["joint_names"]))[0]
            .cpu()
            .tolist(),
        }

    def warm(self, positions):
        local = self.solver.compute_kinematics(self.joints(positions)).tool_poses.get_link_pose(
            self.robot["tool_frame"]
        )
        world = Pose(**self.robot["base_pose"]).compose(
            Pose(
                local.position.reshape(-1, 3)[0].cpu().tolist(),
                local.quaternion.reshape(-1, 4)[0].cpu().tolist(),
            )
        )
        result = self.solve(
            {
                "goal": {
                    "pose": {
                        "position_m": world.position_m,
                        "orientation_wxyz": world.orientation_wxyz,
                    }
                },
                "current_positions_rad": positions,
            }
        )
        if not result["success"]:
            raise RuntimeError("IK warmup failed at initial joint state")

    def close(self):
        if self._render_slot is not None:
            self._render_slot.close()
            self._render_slot = None
        self.solver = None
