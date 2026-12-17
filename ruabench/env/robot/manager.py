"""Robot declarations, batched joint control, and state reads; load the SDK during construction."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from ruabench.core.config import as_float
from ruabench.env.robot.isaac_control import IsaacControlAdapter as IsaacControlAdapter
from ruabench.env.robot.state import (
    TACTILE_CONTACT_THRESHOLD_N as TACTILE_CONTACT_THRESHOLD_N,
)
from ruabench.env.robot.state import RobotStateReads


class RobotManager(RobotStateReads):
    finger_links = ("panda_leftfinger", "panda_rightfinger")
    gripper_max_width_m = 0.08

    def __init__(self, config):
        from omegaconf import OmegaConf

        from ruabench.env.robot.profile import load_model_spec, profile_from_spec

        self.config = config
        data = (
            OmegaConf.to_container(config, resolve=True)
            if OmegaConf.is_config(config)
            else dict(config if hasattr(config, "items") else vars(config))
        )
        if "model" in data and "arm_joint_names" not in data:
            overrides = {
                k: v
                for k, v in data.items()
                if k not in {"model", "position_m", "orientation_wxyz", "prim_path", "robot_id"}
            }
            data = {**data, **load_model_spec(data["model"], overrides=overrides)}
        self.model = data
        self.profile = profile_from_spec(data)
        self.supports_gripper_width = self.profile.supports_gripper_width
        self.finger_links = self.profile.contact_links
        self.contact_link_groups = self.profile.contact_link_groups
        self.gripper_max_width_m = self.profile.gripper_max_width_m
        self.hand_joint_names = self.profile.hand_joint_names
        self._cache_state_config()
        self.articulation = None
        self.gripper_closing_effort_n = 0.0
        self._tactile_sensor = None
        self._tactile_env_index = 0
        self._tactile_link_map = None
        self._tactile_latest_w = {}
        self._tactile_link_peaks = {}
        self._tactile_group_peaks = {}
        self._tactile_peak_total = 0.0
        self._tactile_stopped_fingers = []
        self._tactile_self_sign = -1.0
        self.env_index = 0
        self.batch_size = 1
        self.robot_id = data.get("robot_id", "panda")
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
        robot_cfg.prim_path = entity.prim_path or "/World/Robot"
        self.prim_path = robot_cfg.prim_path
        robot_cfg.spawn.usd_path = str(self.asset_path)
        robot_cfg.init_state.pos = entity.position
        rotation = entity.parameters.get("initial_orientation_wxyz")
        if rotation is not None:
            from ruabench.core.types import Pose

            orientation = tuple(rotation)
            Pose(tuple(entity.position), orientation)
            robot_cfg.init_state.rot = orientation
        if entity.parameters.get("initial_joint_pos"):
            robot_cfg.init_state.joint_pos = {
                **robot_cfg.init_state.joint_pos,
                **dict(entity.parameters["initial_joint_pos"]),
            }
        if entity.parameters.get("initial_joint_positions_rad") is not None:
            from math import isfinite

            initial = tuple(entity.parameters["initial_joint_positions_rad"])
            if len(initial) != len(self.profile.arm_joint_names) or not all(
                isfinite(value) for value in initial
            ):
                raise ValueError(
                    "initial_joint_positions_rad must match the arm joint count and contain finite values"
                )
            robot_cfg.init_state.joint_pos = {
                **robot_cfg.init_state.joint_pos,
                **dict(zip(self.profile.arm_joint_names, initial)),
            }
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
            if rotation is not None:
                xform = UsdGeom.Xformable(prim)
                orient = next(
                    (
                        op
                        for op in xform.GetOrderedXformOps()
                        if op.GetOpType() == UsdGeom.XformOp.TypeOrient
                    ),
                    None,
                )
                if orient is None:
                    orient = xform.AddOrientOp()
                precision = orient.GetPrecision()
                is_double = precision == UsdGeom.XformOp.PrecisionDouble
                quat = Gf.Quatd if is_double else Gf.Quatf
                vec = Gf.Vec3d if is_double else Gf.Vec3f
                orient.Set(quat(orientation[0], vec(*orientation[1:])))
            robot_cfg.spawn = None
        self.articulation = IsaacControlAdapter.articulation_type(Articulation)(robot_cfg)
        if getattr(sim, "stage", None) is not None and (
            "enabled_self_collisions" in self.model
            or self.model.get("solver_position_iteration_count") is not None
            or self.model.get("solver_velocity_iteration_count") is not None
        ):
            from pxr import PhysxSchema, Usd, UsdPhysics

            root_prim = sim.stage.GetPrimAtPath(self.prim_path)
            if root_prim.IsValid():
                for aprim in Usd.PrimRange(root_prim, Usd.TraverseInstanceProxies()):
                    if (
                        aprim.HasAPI(UsdPhysics.ArticulationRootAPI)
                        and not getattr(aprim, "IsInstanceProxy", lambda: False)()
                    ):
                        pa = PhysxSchema.PhysxArticulationAPI.Apply(aprim)
                        if "enabled_self_collisions" in self.model:
                            pa.CreateEnabledSelfCollisionsAttr().Set(
                                bool(self.model["enabled_self_collisions"])
                            )
                        if self.model.get("solver_position_iteration_count") is not None:
                            pa.CreateSolverPositionIterationCountAttr().Set(
                                int(self.model["solver_position_iteration_count"])
                            )
                        if self.model.get("solver_velocity_iteration_count") is not None:
                            pa.CreateSolverVelocityIterationCountAttr().Set(
                                int(self.model["solver_velocity_iteration_count"])
                            )
        exclusions = tuple(self.model.get("collision_exclusions") or ()) + tuple(
            getattr(self.profile, "collision_exclusions", ())
        )
        if exclusions and getattr(sim, "stage", None) is not None:
            from pxr import UsdPhysics

            for left_name, right_name in exclusions:
                left = sim.stage.GetPrimAtPath(f"{self.prim_path}/{left_name}")
                right = sim.stage.GetPrimAtPath(f"{self.prim_path}/{right_name}")
                if (
                    getattr(left, "IsValid", lambda: bool(left))()
                    and getattr(right, "IsValid", lambda: bool(right))()
                ):
                    rel = UsdPhysics.FilteredPairsAPI.Apply(left).CreateFilteredPairsRel()
                    target = right.GetPath().MakeRelativePath(left.GetPath())
                    get_targets = getattr(rel, "GetTargets", None)
                    if get_targets is None or target not in get_targets():
                        rel.AddTarget(target)

    def initialize(self, dt):
        self._cache_state_config()
        if self.articulation is None:
            return
        self.articulation.reset(self.env_ids)
        self.articulation.update(dt)
        self._initialize_control()
        if self.articulation.device == "cpu" and self.articulation.actuators:
            # Precompile arithmetic only, without advancing physics or changing initial contact state.
            IsaacControlAdapter.warmup_control(self.articulation.actuators)
        if self.supports_gripper_width:
            self.left_finger_id = self.articulation.find_bodies(self.finger_links[0])[0][0]
            self.right_finger_id = self.articulation.find_bodies(self.finger_links[1])[0][0]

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
            if getattr(self.articulation, "_ruabench_position_targets", None) is None:
                self.articulation._ruabench_position_targets = (
                    self.articulation.data.joint_pos.clone()
                )
            self.position_target = self.articulation._ruabench_position_targets[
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
        if self.supports_gripper_width:
            self.gripper_target_m = sum(
                self.position_target[0, list(self.finger_ids)].cpu().tolist()
            )
        if self.batch_size > 1:
            if getattr(self.articulation, "_ruabench_effort_targets", None) is None:
                self.articulation._ruabench_effort_targets = (
                    self.articulation.data.joint_pos.clone().zero_()
                )
            self.effort_target = self.articulation._ruabench_effort_targets[
                self.env_index : self.env_index + 1
            ]
            self.effort_target.zero_()
            self.articulation._ruabench_effort_dirty = True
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
        self._hand_id_list = list(self.hand_ids)
        self._contiguous_hand_slice = (
            slice(self._hand_id_list[0], self._hand_id_list[-1] + 1)
            if self._hand_id_list
            and self._hand_id_list == list(range(self._hand_id_list[0], self._hand_id_list[-1] + 1))
            else None
        )
        self._hand_slice = (
            self._contiguous_hand_slice
            if self._contiguous_hand_slice is not None
            else self._hand_id_list
        )
        self._finger_id_list = list(self.finger_ids)
        self._finger_slice = (
            slice(self._finger_id_list[0], self._finger_id_list[-1] + 1)
            if self._finger_id_list
            and self._finger_id_list
            == list(range(self._finger_id_list[0], self._finger_id_list[-1] + 1))
            else self._finger_id_list
        )
        self._effort_dirty = True
        if self.env_index == self.batch_size - 1:
            IsaacControlAdapter.cache_drive_descriptors(self.articulation)

    def frame_pose(self, name):
        """Read a named rigid link pose in world coordinates for mounted sensors."""
        index = self.articulation.body_names.index(name)
        transforms = (
            getattr(self.articulation, "_ruabench_link_transforms", None)
            if getattr(self.articulation, "_ruabench_state_cache", None) is not None
            else None
        )
        if transforms is not None:
            row = transforms[self.env_index, index].tolist()
            return [row[0], row[1], row[2], row[6], row[3], row[4], row[5]]
        return self.articulation.data.body_link_pose_w[self.env_index, index].cpu().tolist()

    def fingertip_positions_world(self):
        """Read fingertip link origins in the configured finger order."""
        return {link: self.frame_pose(link)[:3] for link in self.model.get("fingertip_links", ())}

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
        self.articulation._ruabench_state_cache = None
        self.articulation._ruabench_link_transforms = None
        self.articulation._ruabench_link_transforms_np = None
        self.articulation._ruabench_link_transforms_l0 = None
        sim_view = getattr(self.articulation.data, "_physics_sim_view", None)
        if sim_view is not None:
            sim_view._ruabench_kinematics_token = None
        if self._tactile_sensor is not None:
            self.reset_tactile_peaks(preserve_latest=False)
            self.set_tactile_stopped_fingers(())

    def control(self, *, write=True):
        if self.articulation is not None:
            if self.batch_size == 1:
                pos_arr = getattr(self, "_position_target_array", None)
                jpt_t = self.articulation.data.joint_pos_target
                jpt_arr = getattr(self, "_art_jpt_array", None)
                if pos_arr is not None and jpt_t.device.type == "cpu":
                    if jpt_arr is None or getattr(self, "_art_jpt_ptr", 0) != jpt_t.data_ptr():
                        jpt_arr = self._art_jpt_array = jpt_t.numpy()
                        self._art_jpt_ptr = jpt_t.data_ptr()
                else:
                    jpt_arr = None
                if pos_arr is None or jpt_arr is None:
                    self.articulation.set_joint_position_target(
                        self.position_target, env_ids=self.env_ids
                    )
                elif not (pos_arr == jpt_arr).all():
                    if pos_arr.shape == jpt_arr.shape:
                        jpt_arr[:] = pos_arr
                    else:
                        self.articulation.set_joint_position_target(
                            self.position_target, env_ids=self.env_ids
                        )
                if getattr(self, "_effort_dirty", True):
                    self.articulation.set_joint_effort_target(
                        self.effort_target, env_ids=self.env_ids
                    )
                    self._effort_dirty = False
            elif self.env_index == self.batch_size - 1:
                self.articulation.set_joint_position_target(
                    self.articulation._ruabench_position_targets
                )
                if getattr(self.articulation, "_ruabench_effort_dirty", True):
                    self.articulation.set_joint_effort_target(
                        self.articulation._ruabench_effort_targets
                    )
                    self.articulation._ruabench_effort_dirty = False
            if write and self.env_index == self.batch_size - 1:
                self.articulation.write_data_to_sim()

    def arm_positions(self):
        cache = getattr(self.articulation, "_ruabench_state_cache", None)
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

    def set_arm_efforts(self, efforts):
        """Set feed-forward effort targets in arm-joint order for the next physics step."""
        from ruabench.core.types import finite_tuple

        values = finite_tuple((float(value) for value in efforts), size=len(self.arm_ids))
        self.effort_target[0, self._arm_slice] = self.effort_target.new_tensor(values)
        self._effort_dirty = True
        self.articulation._ruabench_effort_dirty = True

    def set_arm_positions(self, positions, *, enforce_joint_limits=True):
        from ruabench.core.types import ordered_positions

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
        path = self.model.get("usd_path")
        if not path:
            raise ValueError("robot configuration requires usd_path")
        return Path(path).resolve()

    def hand_positions(self):
        """Measured hand joints, ordered as hand_joint_names (meters for Panda)."""
        cache = getattr(self.articulation, "_ruabench_state_cache", None)
        if cache is not None:
            row = cache[2][self.env_index]
            return tuple(row[index] for index in self.hand_ids)
        return tuple(
            self.articulation.data.joint_pos[self.env_index, list(self.hand_ids)].cpu().tolist()
        )

    def validate_hand_positions(self, positions, joint_names=None):
        from ruabench.core.types import ordered_positions

        if self.supports_gripper_width:
            raise ValueError("Panda uses gripper width in meters, not dexterous joint angles")
        return ordered_positions(
            self.hand_joint_names if joint_names is None else joint_names,
            positions,
            self.hand_joint_names,
            self.hand_joint_limits,
        )

    def set_validated_hand_positions(self, values):
        hand_idx = getattr(self, "_hand_slice", None)
        vel_arr = getattr(self, "_velocity_target_array", None)
        pos_arr = getattr(self, "_position_target_array", None)
        if hand_idx is not None and pos_arr is not None and vel_arr is not None:
            vel_arr[0, hand_idx] = 0.0
            pos_arr[0, hand_idx] = values
            return
        import torch

        idx = list(self.hand_ids)
        self.articulation.data.joint_vel_target[self.env_index, idx] = 0.0
        if pos_arr is not None:
            pos_arr[0, idx] = values
        else:
            self.position_target[0, idx] = torch.tensor(values, device=self.sim.device)

    def set_hand_positions(self, positions, joint_names=None):
        """Set real hand joint targets without changing the arm or stepping physics."""
        values = self.validate_hand_positions(positions, joint_names)
        self.set_validated_hand_positions(values)

    def set_hand_efforts(self, efforts):
        """Set physical effort targets in hand-joint order."""
        from math import isfinite

        if self.supports_gripper_width:
            raise ValueError("use gripper closing effort for a parallel-jaw gripper")
        values = tuple(float(value) for value in efforts)
        if len(values) != len(self.hand_ids) or not all(isfinite(value) for value in values):
            raise ValueError("invalid hand joint effort targets")
        self.effort_target[0, self._hand_slice] = self.effort_target.new_tensor(values)
        self._effort_dirty = True
        self.articulation._ruabench_effort_dirty = True

    def restore_position_target(self, target):
        """Restore joint drive targets and their cached gripper command."""
        self.position_target[:] = target
        if self.supports_gripper_width:
            self.gripper_target_m = sum(self.position_target[0, list(self.finger_ids)].tolist())

    def set_validated_gripper(self, width_m):
        self.gripper_target_m = width_m
        half = width_m * 0.5
        finger_idx = getattr(self, "_finger_slice", None)
        pos_arr = getattr(self, "_position_target_array", None)
        if finger_idx is not None and pos_arr is not None:
            pos_arr[0, finger_idx] = half
        else:
            self.position_target[0, list(self.finger_ids)] = half

    def set_gripper(self, width_m):
        from ruabench.core.types import GripperGoal

        if not self.supports_gripper_width:
            raise ValueError("this robot requires hand joint targets, not gripper width")
        if (
            not isinstance(width_m, bool)
            and isinstance(width_m, (int, float, np.integer, np.floating))
            and 0.0 <= width_m <= self.gripper_max_width_m
            and getattr(self, "gripper_target_m", None) == width_m
        ):
            return
        if isinstance(width_m, (np.integer, np.floating)):
            width_m = as_float(width_m, "gripper width")
        GripperGoal(self.robot_id, width_m)
        if width_m > self.gripper_max_width_m:
            raise ValueError("gripper width exceeds robot limit")
        self.set_validated_gripper(width_m)

    def set_gripper_closing_effort(self, effort_n):
        from math import isfinite

        if not self.supports_gripper_width:
            raise ValueError("prismatic gripper effort is unavailable for this hand")
        if (
            isinstance(effort_n, bool)
            or not isinstance(effort_n, (int, float, np.integer, np.floating))
            or not isfinite(effort_n)
            or not 0 <= effort_n <= self.model.get("gripper_effort_limit", 20)
        ):
            raise ValueError("additional finger closing effort must be in [0, 20] N")
        # Prismatic joint coordinates increase when opening. Keep arm effort zero.
        new_eff = float(effort_n)
        if new_eff != self.gripper_closing_effort_n:
            self.gripper_closing_effort_n = new_eff
            self.effort_target[0, list(self.finger_ids)] = -new_eff
            self._effort_dirty = True
            if self.articulation is not None:
                self.articulation._ruabench_effort_dirty = True

    def planning_locked_positions(self, state):
        from math import isfinite

        if not self.supports_gripper_width:
            from ruabench.core.types import clamp_measured_positions

            values = tuple(state["robot"]["joint_pos"][i] for i in self.hand_ids)
            tol = (
                0.35
                if (
                    "sharpa" in str(getattr(getattr(self, "profile", None), "name", ""))
                    or str(getattr(self, "tool_frame", "")).endswith("_C_MC")
                )
                else 1e-4
            )
            values = clamp_measured_positions(values, self.hand_joint_limits, tolerance=tol)
            return dict(zip(self.hand_joint_names, values))
        target = getattr(self, "gripper_target_m", 0.0) / 2
        result = {}
        for index in self.finger_ids:
            value = state["robot"]["joint_pos"][index]
            if not isfinite(value) or not -0.0001 <= value <= self.gripper_max_width_m / 2 + 0.0001:
                raise ValueError("measured gripper joint outside native limits")
            result[self.articulation.joint_names[index]] = max(
                target, min(self.gripper_max_width_m / 2, max(0.0, value))
            )
        return result

    def description(self):
        return {
            "robot_id": self.robot_id,
            "joint_names": list(self.joint_names),
            "tool_frame": self.tool_frame,
            "planner_model": self.profile.planner_model,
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
            self.articulation._ruabench_state_cache = None
            self.articulation._ruabench_link_transforms = None
            self.articulation._ruabench_link_transforms_np = None
            self.articulation._ruabench_link_transforms_l0 = None
            sim_view = getattr(self.articulation.data, "_physics_sim_view", None)
            if sim_view is not None:
                sim_view._ruabench_kinematics_token = None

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

    @staticmethod
    def _rigid_body_has_enabled_collider(prim, Usd, UsdPhysics):
        """Return True if a RigidBodyAPI prim owns at least one enabled CollisionAPI collider."""
        root_path = str(prim.GetPath())
        pruned_prefixes = ()
        it = iter(Usd.PrimRange(prim, Usd.TraverseInstanceProxies()))
        for cur in it:
            cur_path = str(cur.GetPath())
            if pruned_prefixes and any(cur_path.startswith(pre) for pre in pruned_prefixes):
                continue
            if cur_path != root_path and cur.HasAPI(UsdPhysics.RigidBodyAPI):
                if hasattr(it, "PruneChildren"):
                    it.PruneChildren()
                else:
                    pruned_prefixes = (*pruned_prefixes, cur_path + "/")
                continue
            if cur.HasAPI(UsdPhysics.CollisionAPI):
                attr = UsdPhysics.CollisionAPI(cur).GetCollisionEnabledAttr()
                if not attr or attr.Get() is not False:
                    return True
        return False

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
            if p.HasAPI(UsdPhysics.RigidBodyAPI)
            and str(p.GetPath()) not in hand_paths
            and self._rigid_body_has_enabled_collider(p, Usd, UsdPhysics)
        )

    @staticmethod
    def entity_config(data):
        from math import isfinite

        from ruabench.env.robot.profile import load_robot_profile

        profile = load_robot_profile(data)
        arm_joints = profile.arm_joint_names
        parameters = {}
        if data.get("orientation_wxyz") is not None:
            parameters["initial_orientation_wxyz"] = list(data.orientation_wxyz)
        initial = getattr(data, "initial_joint_positions_rad", None)
        if initial is not None:
            if (
                isinstance(initial, (str, bytes))
                or len(initial) != len(arm_joints)
                or not all(
                    not isinstance(value, bool)
                    and isinstance(value, (int, float, np.integer, np.floating))
                    and isfinite(value)
                    for value in initial
                )
            ):
                raise ValueError(
                    "initial_joint_positions_rad must match the arm joint count and contain finite values"
                )
            parameters["initial_joint_positions_rad"] = [
                value.item() if isinstance(value, np.generic) else value for value in initial
            ]
        entity = {
            "entity_id": data.get("robot_id", "panda"),
            "role": "robot",
            "asset_id": profile.asset_id,
            "position": list(data.position_m),
            "parameters": parameters,
        }
        if data.get("prim_path") is not None:
            entity["prim_path"] = data.prim_path
        return entity

    @staticmethod
    def entity_configs(data):
        return [RobotManager.entity_config(cfg) for cfg in data.arms.values()]

    @staticmethod
    def merge_implicit_actuators(actuators):
        """Combine homogeneous implicit groups without changing per-joint drive parameters."""
        from isaaclab.actuators import ImplicitActuatorCfg

        groups = list(actuators.values())
        fields = ("stiffness", "damping", "effort_limit_sim")
        if len(groups) < 2 or any(group.__class__ is not ImplicitActuatorCfg for group in groups):
            return actuators
        field_modes = {}
        for field in fields:
            vals = [getattr(group, field) for group in groups]
            if all(val is None for val in vals):
                field_modes[field] = None
            elif all(isinstance(val, (int, float)) and not isinstance(val, bool) for val in vals):
                field_modes[field] = "numeric"
            else:
                return actuators
        defaults = [
            {
                key: value
                for key, value in group.to_dict().items()
                if key not in (*fields, "joint_names_expr")
            }
            for group in groups
        ]
        if any(value != defaults[0] for value in defaults[1:]):
            return actuators
        merged = groups[0].copy()
        merged.joint_names_expr = [
            pattern for group in groups for pattern in group.joint_names_expr
        ]
        for field, mode in field_modes.items():
            if mode is None:
                setattr(merged, field, None)
            else:
                setattr(
                    merged,
                    field,
                    {
                        pattern: getattr(group, field)
                        for group in groups
                        for pattern in group.joint_names_expr
                    },
                )
        return {"merged": merged}


def create_robot(arm_id: str, arm_cfg, *, robot_cfg=None):
    """Instantiate a RobotManager (or specialized hardware subclass) directly from an arm spec."""
    from importlib import import_module

    from omegaconf import OmegaConf

    from ruabench.env.robot.profile import MANAGERS, resolve_arm_spec

    spec = resolve_arm_spec(arm_id, arm_cfg, robot_cfg=robot_cfg)
    manager_cls = RobotManager
    if "manager" in spec:
        module_name, cls_name = MANAGERS[spec["manager"]]
        manager_cls = getattr(import_module(module_name), cls_name)
    return manager_cls(OmegaConf.create(spec))


def entity_config(data):
    return RobotManager.entity_config(data)
