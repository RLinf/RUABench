"""Robot declarations, batched joint control, and state reads; load the SDK during construction."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path


class RobotManager:
    finger_links = ("panda_leftfinger", "panda_rightfinger")
    gripper_max_width_m = 0.08

    def __init__(self, config):
        self.config = config
        from rbench.env.robots import get_robot_profile

        self.profile = get_robot_profile(getattr(config, "profile", "panda"))
        self.supports_gripper_width = self.profile.supports_gripper_width
        self.finger_links = tuple(self.profile.contact_links)
        self.contact_link_groups = dict(self.profile.contact_link_groups)
        self.gripper_max_width_m = self.profile.gripper_max_width_m
        self.hand_joint_names = tuple(self.profile.hand_joint_names)
        self._cache_state_config()
        self.articulation = None
        self.gripper_closing_effort_n = 0.0
        self.env_index = 0
        self.batch_size = 1
        self.robot_id = "panda"
        self.tool_frame = self.profile.tool_frame

    def _cache_state_config(self):
        if hasattr(self.config, "gripper_mode"):
            self.gripper_mode = self.config.gripper_mode
            self.gripper_step_m = self.config.gripper_step_m

    def build(self, entity, sim, *, spawn=True, offset=(0, 0, 0)):
        self._cache_state_config()
        self.sim = sim
        if entity is None:
            return
        self.robot_id = entity.entity_id
        if entity.asset_id != self.profile.asset_id:
            raise ValueError("robot entity asset does not match selected robot profile")
        if not self.asset_path.is_file():
            raise FileNotFoundError(self.asset_path)
        from isaaclab.assets import Articulation

        robot_cfg = self.profile.build_articulation_cfg(str(self.asset_path))
        if self.supports_gripper_width:
            # Preserve the existing Panda drive overrides exactly.
            for name in ("panda_shoulder", "panda_forearm"):
                if name in robot_cfg.actuators:
                    robot_cfg.actuators[name].stiffness = float(
                        getattr(self.config, "arm_stiffness", 400.0)
                    )
                    robot_cfg.actuators[name].damping = float(
                        getattr(self.config, "arm_damping", 80.0)
                    )
        robot_cfg.prim_path = entity.prim_path or "/World/Robot"
        self.prim_path = robot_cfg.prim_path
        robot_cfg.spawn.usd_path = str(self.asset_path)
        robot_cfg.init_state.pos = entity.position
        robot_cfg.spawn.rigid_props.disable_gravity = True
        robot_cfg.actuators = RobotManager.merge_implicit_actuators(robot_cfg.actuators)
        if not spawn:
            from pxr import Gf, UsdGeom

            prim = sim.stage.GetPrimAtPath(self.prim_path)
            if not prim.IsValid():
                raise ValueError(f"cloned robot does not exist: {self.prim_path}")
            position = tuple(a - b for a, b in zip(entity.position, offset))
            translate = next(
                op
                for op in UsdGeom.Xformable(prim).GetOrderedXformOps()
                if op.GetOpType() == UsdGeom.XformOp.TypeTranslate
            )
            vector = (
                Gf.Vec3d
                if translate.GetPrecision() == UsdGeom.XformOp.PrecisionDouble
                else Gf.Vec3f
            )
            translate.Set(vector(*position))
            robot_cfg.spawn = None
        self.articulation = IsaacControlAdapter.articulation_type(Articulation)(robot_cfg)

    def initialize(self, dt):
        self._cache_state_config()
        if self.articulation is None:
            return
        self.articulation.reset(self.env_ids)
        self.articulation.update(dt)
        self._initialize_control()
        if self.articulation.device == "cpu" and len(self.articulation.actuators) == 1:
            # Precompile arithmetic only, without advancing physics or changing initial contact state.
            IsaacControlAdapter.control_kernel()
        if self.supports_gripper_width:
            self.left_finger_id = self.articulation.find_bodies("panda_leftfinger")[0][0]
            self.right_finger_id = self.articulation.find_bodies("panda_rightfinger")[0][0]

    def _initialize_control(self):
        self.hand_id = self.articulation.find_bodies(self.tool_frame)[0][0]
        self.joint_names = tuple(self.profile.arm_joint_names)
        self.arm_ids = tuple(self.articulation.joint_names.index(n) for n in self.joint_names)
        self.finger_ids = tuple(
            self.articulation.joint_names.index(n) for n in self.hand_joint_names
        )
        self.joint_limits = tuple(
            tuple(v)
            for v in self.articulation.data.soft_joint_pos_limits[
                self.env_index, list(self.arm_ids)
            ]
            .cpu()
            .tolist()
        )
        self.hand_ids = self.finger_ids
        self.hand_joint_limits = tuple(
            tuple(v)
            for v in self.articulation.data.soft_joint_pos_limits[
                self.env_index, list(self.hand_ids)
            ]
            .cpu()
            .tolist()
        )
        if self.batch_size > 1:
            if getattr(self.articulation, "_rbench_position_targets", None) is None:
                self.articulation._rbench_position_targets = (
                    self.articulation.data.joint_pos.clone()
                )
            self.position_target = self.articulation._rbench_position_targets[
                self.env_index : self.env_index + 1
            ]
            self.position_target[:] = self.articulation.data.joint_pos[
                self.env_index : self.env_index + 1
            ]
        else:
            self.position_target = self.articulation.data.joint_pos[
                self.env_index : self.env_index + 1
            ].clone()

        self.gripper_closing_effort_n = 0.0
        if self.batch_size > 1:
            if getattr(self.articulation, "_rbench_effort_targets", None) is None:
                self.articulation._rbench_effort_targets = (
                    self.articulation.data.joint_pos.clone().zero_()
                )
            self.effort_target = self.articulation._rbench_effort_targets[
                self.env_index : self.env_index + 1
            ]
            self.effort_target.zero_()
            self.articulation._rbench_effort_dirty = True
        else:
            self.effort_target = self.position_target.clone().zero_()
        self._position_target_array = (
            self.position_target.numpy() if self.position_target.device.type == "cpu" else None
        )
        self._velocity_target_array = (
            self.articulation.data.joint_vel_target[self.env_index : self.env_index + 1].numpy()
            if self.articulation.data.joint_vel_target.device.type == "cpu"
            else None
        )
        self._arm_id_list = list(self.arm_ids)
        self._arm_slice = (
            slice(self._arm_id_list[0], self._arm_id_list[-1] + 1)
            if self._arm_id_list
            and self._arm_id_list == list(range(self._arm_id_list[0], self._arm_id_list[-1] + 1))
            else self._arm_id_list
        )
        if self.batch_size > 1 and self.env_index == self.batch_size - 1:
            IsaacControlAdapter.cache_drive_descriptors(self.articulation)

    def frame_pose(self, name):
        """Read a named rigid link pose in world coordinates for mounted sensors."""
        index = self.articulation.body_names.index(name)
        transforms = (
            getattr(self.articulation, "_rbench_link_transforms", None)
            if getattr(self.articulation, "_rbench_state_cache", None) is not None
            else None
        )
        if transforms is not None:
            row = transforms[self.env_index, index].tolist()
            return [row[0], row[1], row[2], row[6], row[3], row[4], row[5]]
        return self.articulation.data.body_link_pose_w[self.env_index, index].cpu().tolist()

    def reset(self):
        self._cache_state_config()
        if self.articulation is None:
            return
        import torch

        joint_pos = self.articulation.data.default_joint_pos[
            self.env_index : self.env_index + 1
        ].clone()
        joint_vel = torch.zeros_like(joint_pos)
        self.articulation.write_joint_state_to_sim(joint_pos, joint_vel, env_ids=self.env_ids)
        self.articulation.reset(self.env_ids)
        self.articulation.update(self.sim.get_physics_dt())
        self._initialize_control()
        self.articulation._rbench_state_cache = None

    def control(self, *, write=True):
        if self.articulation is not None:
            if self.batch_size == 1:
                self.articulation.set_joint_position_target(
                    self.position_target, env_ids=self.env_ids
                )
                self.articulation.set_joint_effort_target(self.effort_target, env_ids=self.env_ids)
            elif self.env_index == self.batch_size - 1:
                self.articulation.set_joint_position_target(
                    self.articulation._rbench_position_targets
                )
                if getattr(self.articulation, "_rbench_effort_dirty", True):
                    self.articulation.set_joint_effort_target(
                        self.articulation._rbench_effort_targets
                    )
                    self.articulation._rbench_effort_dirty = False
            if write and self.env_index == self.batch_size - 1:
                self.articulation.write_data_to_sim()

    def arm_positions(self):
        cache = getattr(self.articulation, "_rbench_state_cache", None)
        if cache is not None:
            return tuple(cache[2][self.env_index][index] for index in self.arm_ids)
        return tuple(
            self.articulation.data.joint_pos[self.env_index, list(self.arm_ids)].cpu().tolist()
        )

    def set_validated_arm_trajectory(
        self, positions, velocities=None, *, enforce_joint_limits=True
    ):
        arm_idx = getattr(self, "_arm_slice", None)
        vel_arr = getattr(self, "_velocity_target_array", None)
        pos_arr = getattr(self, "_position_target_array", None)
        if arm_idx is not None and pos_arr is not None and vel_arr is not None:
            pos_arr[0, arm_idx] = positions
            vel_arr[0, arm_idx] = 0.0 if velocities is None else velocities
            return
        if velocities is None:
            self.set_arm_positions(positions, enforce_joint_limits=enforce_joint_limits)
        else:
            self.set_arm_trajectory_targets(
                positions, velocities, enforce_joint_limits=enforce_joint_limits
            )

    def set_arm_trajectory_targets(self, positions, velocities, *, enforce_joint_limits=True):
        from math import isfinite

        if len(velocities) != len(self.arm_ids) or not all(isfinite(v) for v in velocities):
            raise ValueError("invalid arm trajectory velocities")
        self.set_arm_positions(positions, enforce_joint_limits=enforce_joint_limits)
        arm_idx = getattr(self, "_arm_slice", None) or list(self.arm_ids)
        vel_arr = getattr(self, "_velocity_target_array", None)
        if vel_arr is not None:
            vel_arr[0, arm_idx] = velocities
        else:
            import torch

            self.articulation.data.joint_vel_target[self.env_index, list(self.arm_ids)] = (
                torch.tensor(velocities, device=self.sim.device)
            )

    def set_arm_positions(self, positions, *, enforce_joint_limits=True):
        from rbench.motion.types import ordered_positions

        values = ordered_positions(
            self.joint_names,
            positions,
            self.joint_names,
            self.joint_limits if enforce_joint_limits else None,
        )
        arm_idx = getattr(self, "_arm_slice", None) or list(self.arm_ids)
        vel_arr = getattr(self, "_velocity_target_array", None)
        if vel_arr is not None:
            vel_arr[0, arm_idx] = 0.0
        else:
            self.articulation.data.joint_vel_target[self.env_index, list(self.arm_ids)] = 0.0
        if self._position_target_array is not None:
            self._position_target_array[0, arm_idx] = values
        else:
            import torch

            self.position_target[0, list(self.arm_ids)] = torch.tensor(
                values, device=self.sim.device
            )

    @property
    def asset_path(self):
        # usd_path is shared by all profiles; retain the legacy Panda entry.
        path = getattr(self.config, "usd_path", None) or getattr(self.config, "panda_usd", None)
        if not path:
            raise ValueError("robot configuration requires usd_path")
        return Path(path).resolve()

    def hand_positions(self):
        """Measured hand joints, ordered as hand_joint_names (meters for Panda)."""
        return tuple(
            self.articulation.data.joint_pos[self.env_index, list(self.hand_ids)].cpu().tolist()
        )

    def validate_hand_positions(self, positions, joint_names=None):
        from rbench.motion.types import ordered_positions

        if self.supports_gripper_width:
            raise ValueError("Panda uses gripper width in meters, not dexterous joint angles")
        return ordered_positions(
            self.hand_joint_names if joint_names is None else joint_names,
            positions,
            self.hand_joint_names,
            self.hand_joint_limits,
        )

    def set_hand_positions(self, positions, joint_names=None):
        """Set real hand joint targets without changing the arm or stepping physics."""
        import torch

        values = self.validate_hand_positions(positions, joint_names)
        self.articulation.data.joint_vel_target[self.env_index, list(self.hand_ids)] = 0.0
        if self._position_target_array is not None:
            self._position_target_array[0, list(self.hand_ids)] = values
        else:
            self.position_target[0, list(self.hand_ids)] = torch.tensor(
                values, device=self.sim.device
            )

    def set_gripper(self, width_m):
        from rbench.motion.types import GripperGoal

        if not self.supports_gripper_width:
            raise ValueError("this robot requires hand joint targets, not gripper width")
        GripperGoal(self.robot_id, width_m)
        if width_m > self.gripper_max_width_m:
            raise ValueError("gripper width exceeds robot limit")
        self.gripper_target_m = width_m
        self.position_target[0, list(self.finger_ids)] = width_m / 2

    def set_gripper_closing_effort(self, effort_n):
        from math import isfinite

        if not self.supports_gripper_width:
            raise ValueError("prismatic gripper effort is unavailable for this hand")
        if type(effort_n) not in (int, float) or not isfinite(effort_n) or not 0 <= effort_n <= 20:
            raise ValueError("additional finger closing effort must be in [0, 20] N")
        # Prismatic joint coordinates increase when opening. Keep arm effort zero.
        new_eff = float(effort_n)
        if new_eff != self.gripper_closing_effort_n:
            self.gripper_closing_effort_n = new_eff
            self.effort_target[0, list(self.finger_ids)] = -new_eff
            if self.articulation is not None:
                self.articulation._rbench_effort_dirty = True

    def planning_locked_positions(self, state):
        from math import isfinite

        if not self.supports_gripper_width:
            from rbench.motion.types import clamp_measured_positions

            values = tuple(state["robot"]["joint_pos"][i] for i in self.hand_ids)
            values = clamp_measured_positions(values, self.hand_joint_limits)
            return dict(zip(self.hand_joint_names, values))
        target = getattr(self, "gripper_target_m", 0.0) / 2
        result = {}
        for index in self.finger_ids:
            value = state["robot"]["joint_pos"][index]
            if not isfinite(value) or not -0.0001 <= value <= 0.0401:
                raise ValueError("measured gripper joint outside native limits")
            result[self.articulation.joint_names[index]] = max(target, min(0.04, max(0.0, value)))
        return result

    def description(self):
        return {
            "robot_id": self.robot_id,
            "joint_names": list(self.joint_names),
            "tool_frame": self.tool_frame,
            "planner_model": getattr(self.config, "planner_model", self.profile.planner_model),
            "profile": self.profile.name,
            "asset_id": self.profile.asset_id,
            "asset_path": str(self.asset_path),
            "hand_joint_names": list(self.hand_joint_names),
            "hand_joint_units": self.profile.hand_joint_units,
            "hand_joint_limits": list(self.hand_joint_limits),
            "supports_gripper_width": self.supports_gripper_width,
            "base_pose": {
                "position_m": self.articulation.data.root_pos_w[self.env_index].cpu().tolist(),
                "orientation_wxyz": self.articulation.data.root_quat_w[self.env_index]
                .cpu()
                .tolist(),
            },
        }

    def update(self, dt):
        if self.articulation is not None and self.env_index == 0:
            self.articulation.update(dt)
            self.articulation._rbench_state_cache = None
            self.articulation._rbench_link_transforms = None

    def get_state(self):
        if self.articulation is None:
            return {}
        if not self.supports_gripper_width:
            return self._dexterous_state()
        data = self.articulation.data
        cache = getattr(self.articulation, "_rbench_state_cache", None)
        if cache is None:
            f0, f1 = self.finger_ids
            if self.articulation.device == "cpu":
                cache = RobotManager._shared_robot_rows(
                    self.articulation, self.hand_id, self.left_finger_id, self.right_finger_id
                )
                ft_np = data.applied_torque.numpy()
                efforts = (ft_np[:, f0].tolist(), ft_np[:, f1].tolist())
            else:
                cache = (
                    (
                        data.body_pos_w[:, self.hand_id].cpu().tolist(),
                        data.body_pos_w[:, self.left_finger_id].cpu().tolist(),
                        data.body_pos_w[:, self.right_finger_id].cpu().tolist(),
                    ),
                    data.body_quat_w[:, self.hand_id].cpu().tolist(),
                    data.joint_pos.cpu().tolist(),
                )
                efforts = (
                    data.applied_torque[:, f0].cpu().tolist(),
                    data.applied_torque[:, f1].cpu().tolist(),
                )
            cache = (*cache, efforts)
            self.articulation._rbench_state_cache = cache
        env = self.env_index
        hand, left, right = cache[0][0][env], cache[0][1][env], cache[0][2][env]
        joints = cache[2][env]
        f0, f1 = self.finger_ids
        return {
            "robot_id": self.robot_id,
            "tool_frame": self.tool_frame,
            "finger_links": self.finger_links,
            "gripper_max_width_m": self.gripper_max_width_m,
            "gripper_mode": self.gripper_mode,
            "gripper_step_m": self.gripper_step_m,
            "hand_position": tuple(hand),
            "hand_quaternion": list(cache[1][env]),
            "finger_mid_position": (
                (left[0] + right[0]) * 0.5,
                (left[1] + right[1]) * 0.5,
                (left[2] + right[2]) * 0.5,
            ),
            "left_finger_position": list(left),
            "right_finger_position": list(right),
            "joint_pos": list(joints),
            "finger_gap": joints[f0] + joints[f1],
            "gripper_closing_effort_n": self.gripper_closing_effort_n,
            "finger_applied_effort_n": [cache[3][0][env], cache[3][1][env]],
        }

    def _dexterous_state(self):
        data = self.articulation.data
        cache = getattr(self.articulation, "_rbench_state_cache", None)
        if cache is None:
            if self.articulation.device == "cpu":
                cache = RobotManager._shared_robot_rows(self.articulation, self.hand_id)
            else:
                cache = (
                    data.body_pos_w.cpu().tolist(),
                    data.body_quat_w[:, self.hand_id].cpu().tolist(),
                    data.joint_pos.cpu().tolist(),
                )
            cache = (*cache, data.applied_torque.cpu().tolist())
            self.articulation._rbench_state_cache = cache
        positions = cache[0][self.env_index]
        state = {
            "robot_id": self.robot_id,
            "profile": self.profile.name,
            "tool_frame": self.tool_frame,
            "joint_names": list(self.articulation.joint_names),
            "arm_joint_names": list(self.joint_names),
            "hand_joint_names": list(self.hand_joint_names),
            "hand_joint_units": self.profile.hand_joint_units,
            "hand_joint_pos": [cache[2][self.env_index][i] for i in self.hand_ids],
            "hand_applied_effort": [cache[3][self.env_index][i] for i in self.hand_ids],
            "contact_link_names": self.finger_links,
            "contact_link_groups": self.contact_link_groups,
            "finger_links": self.finger_links,
            "hand_position": tuple(positions[self.hand_id]),
            "hand_quaternion": list(cache[1][self.env_index]),
            "joint_pos": list(cache[2][self.env_index]),
        }
        # Opening the hand is only one part of the task's release check.
        state["release_ready"] = all(
            abs(q - reference) <= 0.15
            for q, reference in zip(state["hand_joint_pos"], self.profile.open_hand_positions)
        )
        return state

    @property
    def env_ids(self):
        return getattr(self, "_env_ids", None)

    @staticmethod
    def share_articulation(robots):
        """Bind existing homogeneous prims to one articulation before the first reset."""
        import torch
        from isaaclab.assets import Articulation

        cfg = robots[0].articulation.cfg.copy()
        cfg.prim_path = robots[0].prim_path.replace("/env_0/", "/env_.*/")
        cfg.spawn = None
        cfg.actuators = RobotManager.merge_implicit_actuators(cfg.actuators)
        shared = IsaacControlAdapter.articulation_type(Articulation)(cfg)
        for index, robot in enumerate(robots):
            robot.articulation = shared
            robot.env_index = index
            robot._env_ids = torch.tensor([index], device=robot.sim.device)
            robot.batch_size = len(robots)
        return shared

    def close(self):
        self._cache_state_config()
        self.articulation = None

    @property
    def contact_paths(self):
        if self.articulation is None:
            return ()
        from pxr import UsdPhysics

        paths = tuple(
            f"{self.prim_path}/{self.profile.body_paths[name]}" for name in self.finger_links
        )
        missing = [
            path
            for path in paths
            if not self.sim.stage.GetPrimAtPath(path).HasAPI(UsdPhysics.RigidBodyAPI)
        ]
        if missing:
            raise ValueError(f"robot contact links are missing: {sorted(missing)}")
        return paths

    @property
    def body_contact_paths(self):
        if self.articulation is None:
            return ()
        from pxr import Usd, UsdPhysics

        hand_paths = set(self.contact_paths)
        return tuple(
            str(p.GetPath())
            for p in Usd.PrimRange(
                self.sim.stage.GetPrimAtPath(self.prim_path), Usd.TraverseInstanceProxies()
            )
            if p.HasAPI(UsdPhysics.RigidBodyAPI) and str(p.GetPath()) not in hand_paths
        )

    @staticmethod
    def entity_config(data):
        from rbench.env.robots import get_robot_profile

        profile = get_robot_profile(getattr(data, "profile", "panda"))
        return {
            "entity_id": "panda",
            "role": "robot",
            "asset_id": profile.asset_id,
            "position": list(data.position_m),
            "parameters": {},
        }

    @staticmethod
    def _shared_robot_rows(body, hand_id, left_finger_id=None, right_finger_id=None):
        """Read actor poses without converting unused link quaternions; keep owned snapshots."""
        data = body.data
        data._physics_sim_view.update_articulations_kinematic()
        poses = body.root_physx_view.get_link_transforms()
        body._rbench_link_transforms = poses
        if left_finger_id is not None and right_finger_id is not None:
            p_np = poses.numpy()
            hand_np = p_np[:, hand_id]
            link_positions = (
                hand_np[:, :3].tolist(),
                p_np[:, left_finger_id, :3].tolist(),
                p_np[:, right_finger_id, :3].tolist(),
            )
            quats = hand_np[:, (6, 3, 4, 5)].tolist()
        else:
            p_np = poses.numpy()
            link_positions = p_np[:, :, :3].tolist()
            quats = p_np[:, hand_id, (6, 3, 4, 5)].tolist()
        return (
            link_positions,
            quats,
            data.joint_pos.numpy().tolist(),
        )

    @staticmethod
    def merge_implicit_actuators(actuators):
        """Combine homogeneous implicit groups without changing per-joint drive parameters."""
        from isaaclab.actuators import ImplicitActuatorCfg

        groups = list(actuators.values())
        fields = ("stiffness", "damping", "effort_limit_sim")
        if len(groups) < 2 or any(type(group) is not ImplicitActuatorCfg for group in groups):
            return actuators
        defaults = []
        for group in groups:
            if any(not isinstance(getattr(group, field), (int, float)) for field in fields):
                return actuators
            defaults.append(
                {
                    key: value
                    for key, value in group.to_dict().items()
                    if key not in (*fields, "joint_names_expr")
                }
            )
        if any(value != defaults[0] for value in defaults[1:]):
            return actuators
        merged = groups[0].copy()
        merged.joint_names_expr = [
            pattern for group in groups for pattern in group.joint_names_expr
        ]
        for field in fields:
            setattr(
                merged,
                field,
                {
                    pattern: getattr(group, field)
                    for group in groups
                    for pattern in group.joint_names_expr
                },
            )
        return {"panda": merged}


def entity_config(data):
    return RobotManager.entity_config(data)


class IsaacControlAdapter:
    """Own CPU implicit-control optimizations and guarded SDK descriptor bindings.

    Other devices, actuator layouts and tensor representations retain the SDK path.
    SDK-private field access for these optimizations stays in this adapter.
    """

    KERNEL_WARMUP_STEPS = 20

    @staticmethod
    @lru_cache(maxsize=1)
    def control_kernel():
        import torch

        @torch.jit.script
        def calculate(
            stiffness,
            target,
            position,
            damping,
            velocity_target,
            velocity,
            effort,
            limit,
            position_sim,
            velocity_sim,
            effort_sim,
            computed_out,
            applied_out,
            velocity_limits_out,
            velocity_limit,
        ):
            computed = (
                stiffness * (target - position) + damping * (velocity_target - velocity) + effort
            )
            applied = torch.clip(computed, min=-limit, max=limit)
            # Preserve target and diagnostic buffer identity while completing per-step writes in one scripted call.
            position_sim.copy_(target)
            velocity_sim.copy_(velocity_target)
            effort_sim.copy_(effort)
            computed_out.copy_(computed)
            applied_out.copy_(applied)
            velocity_limits_out.copy_(velocity_limit)
            return computed, applied

        # The first shared control write occurs during initialization, before timed physics.
        zero = torch.zeros((1, 1))
        one = torch.ones_like(zero)
        outputs = [torch.zeros_like(zero) for _ in range(6)]
        for _ in range(IsaacControlAdapter.KERNEL_WARMUP_STEPS):
            calculate(one, zero, zero, one, zero, zero, zero, one, *outputs, one)
        return calculate

    @staticmethod
    def apply_implicit_targets(body, actuator):
        """Retain implicit drive targets and torque diagnostics with fewer temporary wrappers."""
        data = body.data
        computed, applied = IsaacControlAdapter.control_kernel()(
            actuator.stiffness,
            data.joint_pos_target,
            data.joint_pos,
            actuator.damping,
            data.joint_vel_target,
            data.joint_vel,
            data.joint_effort_target,
            actuator.effort_limit,
            body._joint_pos_target_sim,
            body._joint_vel_target_sim,
            body._joint_effort_target_sim,
            data.computed_torque,
            data.applied_torque,
            data.soft_joint_vel_limits,
            actuator.velocity_limit,
        )
        actuator.computed_effort, actuator.applied_effort = computed, applied

    @staticmethod
    @lru_cache(maxsize=1)
    def articulation_type(base):
        """Share one CPU implicit-actuator implementation between individual and batched
        environments."""
        from isaaclab.actuators import ImplicitActuator

        class ImplicitArticulation(base):
            def _apply_actuator_model(self):
                if self.device != "cpu" or len(self.actuators) != 1:
                    return super()._apply_actuator_model()
                actuator = next(iter(self.actuators.values()))
                if (
                    type(actuator) is not ImplicitActuator
                    or actuator.joint_indices != slice(None)
                    or hasattr(actuator, "gear_ratio")
                ):
                    return super()._apply_actuator_model()
                IsaacControlAdapter.apply_implicit_targets(self, actuator)

        return ImplicitArticulation

    @staticmethod
    def cache_drive_descriptors(body):
        """Reuse fixed CPU drive descriptors; retain SDK setters for other inputs."""
        if body.device != "cpu":
            return False
        view = body.root_physx_view
        frontend = getattr(view, "_frontend", None)
        backend = getattr(view, "_backend", None)
        if type(frontend).__name__ != "FrontendTorch" or backend is None:
            return False

        import torch

        all_indices = body._ALL_INDICES
        buffers = (
            body._joint_effort_target_sim,
            body._joint_pos_target_sim,
            body._joint_vel_target_sim,
        )
        if all_indices.device.type != "cpu" or any(
            data.device.type != "cpu" or data.dtype != torch.float32 or not data.is_contiguous()
            for data in buffers
        ):
            return False
        signature = (view, frontend, backend, all_indices, *buffers)
        prior = getattr(body, "_rbench_drive_descriptor_binding", ())
        if len(prior) == len(signature) and all(a is b for a, b in zip(prior, signature)):
            return True

        # Keep converted indices alive with the descriptors. Copy their current values
        # at each write so in-place index changes cannot route targets to stale rows.
        converted_indices = frontend.as_contiguous_uint32(all_indices)
        indices_desc = frontend.get_tensor_desc(converted_indices)
        indices_shape = tuple(all_indices.shape)
        names = ("set_dof_actuation_forces", "set_dof_position_targets", "set_dof_velocity_targets")
        labels = ("actuation forces", "position targets", "velocity targets")
        for name, label, buffer in zip(names, labels, buffers):
            public = getattr(view, name)
            public = getattr(public, "_rbench_public_setter", public)
            native = getattr(backend, name)
            descriptor = frontend.get_tensor_desc(buffer)
            metadata = (
                buffer.data_ptr(),
                tuple(buffer.shape),
                buffer.stride(),
                buffer.dtype,
                buffer.device,
            )

            def setter(
                data,
                indices,
                *,
                fixed=buffer,
                desc=descriptor,
                expected=metadata,
                original=public,
                write=native,
                description=label,
            ):
                if (
                    data is fixed
                    and indices is all_indices
                    and view._frontend is frontend
                    and view._backend is backend
                    and indices.device.type == "cpu"
                    and tuple(indices.shape) == indices_shape
                    and (data.data_ptr(), tuple(data.shape), data.stride(), data.dtype, data.device)
                    == expected
                ):
                    converted_indices.copy_(indices)
                    if not write(desc, indices_desc):
                        raise Exception(f"Failed to set DOF {description} in backend")
                    return
                return original(data, indices)

            setter._rbench_public_setter = public
            setattr(view, name, setter)
        body._rbench_drive_descriptor_binding = signature
        return True
