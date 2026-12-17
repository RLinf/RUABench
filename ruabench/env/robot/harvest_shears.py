"""RUABench right-arm adapter for a wrist-mounted, single-actuator RM65 scissor head."""

import numpy as np

from ruabench.env.robot.manager import RobotManager

MAX_ANGLE_RAD = 0.52
DRIVER = "shear_joint_l_1"
LEFT_BLADE = "shear_left_blade"
RIGHT_BLADE = "shear_right_blade"
# ScissorBot realworld_compute_ee_pose: measured blade aperture versus the drive
# crank (0.005 rad increments) and its follower at the ear. Angles are radians.
APERTURES = (
    0.0,
    0.0132,
    0.0265,
    0.0398,
    0.0531,
    0.0664,
    0.0798,
    0.0932,
    0.1067,
    0.1202,
    0.1337,
    0.1473,
    0.1610,
    0.1747,
    0.1885,
    0.2023,
    0.2163,
    0.2303,
    0.2444,
    0.2586,
    0.2729,
    0.2874,
    0.3019,
    0.3166,
    0.3314,
    0.3463,
    0.3614,
    0.3767,
    0.3921,
    0.4078,
    0.4236,
    0.4396,
    0.4559,
    0.4724,
    0.4892,
    0.5062,
    0.5236,
    0.5413,
    0.5594,
    0.5778,
    0.5967,
)
CRANK = -0.005 * np.arange(len(APERTURES))
EAR = (
    0.0,
    0.0065,
    0.0131,
    0.0199,
    0.0268,
    0.0339,
    0.0411,
    0.0484,
    0.0559,
    0.0635,
    0.0713,
    0.0792,
    0.0872,
    0.0954,
    0.1038,
    0.1123,
    0.1210,
    0.1299,
    0.1389,
    0.1481,
    0.1574,
    0.1669,
    0.1767,
    0.1866,
    0.1967,
    0.2069,
    0.2174,
    0.2282,
    0.2391,
    0.2503,
    0.2617,
    0.2733,
    0.2853,
    0.2975,
    0.3100,
    0.3227,
    0.3359,
    0.3493,
    0.3632,
    0.3774,
    0.3921,
)


_APERTURES_ARR = np.asarray(APERTURES, dtype=float)
_EAR_ARR = np.asarray(EAR, dtype=float)
_NEG_CRANK = -CRANK


def mechanism_reference(aperture):
    crank = float(np.interp(aperture, _APERTURES_ARR, CRANK))
    ear = float(np.interp(aperture, _APERTURES_ARR, _EAR_ARR))
    result = {
        f"shear_joint_{side}_{i}": q
        for side in ("l", "r")
        for i, q in ((1, crank), (2, crank), (3, -crank), (4, ear))
    }
    result["shear_left_blade_joint"] = aperture / 2
    result["shear_right_blade_joint"] = -aperture / 2
    return result


class HarvestShearRobot(RobotManager):
    def _initialize_control(self):
        super()._initialize_control()
        art = self.articulation
        self.shear_bodies = {
            name: i
            for i, name in enumerate(art.body_names)
            if name == self.tool_frame or name.startswith("shear_")
        }
        self.shear_dofs = {
            name: i for i, name in enumerate(art.joint_names) if name.startswith("shear_")
        }
        missing = mechanism_reference(0.0).keys() - self.shear_dofs.keys()
        if missing or not {LEFT_BLADE, RIGHT_BLADE, "shear_base_link"}.issubset(self.shear_bodies):
            raise ValueError(
                f"Incomplete harvest shears articulation: missing joints {missing}, bodies {list(self.shear_bodies)}"
            )
        self.driver = self.shear_dofs[DRIVER]
        self.shear_limits = art.data.soft_joint_pos_limits[self.env_index].cpu().tolist()
        self._shear_dof_specs = tuple(
            (name, i, self.shear_limits[i][0], self.shear_limits[i][1], name == DRIVER)
            for name, i in self.shear_dofs.items()
        )
        self._left_blade_dof = self.shear_dofs["shear_left_blade_joint"]
        self._right_blade_dof = self.shear_dofs["shear_right_blade_joint"]
        self._shear_body_indices = list(self.shear_bodies.values())
        self._shear_body_items = tuple(self.shear_bodies.items())
        self._sync_aperture_target()

    def restore_position_target(self, target):
        self.position_target[:] = target
        self._sync_aperture_target()

    def _sync_aperture_target(self):
        self._driver_target_rad = float(self.position_target[0, self.driver].item())
        self.commanded_aperture = float(
            np.interp(-self._driver_target_rad, _NEG_CRANK, _APERTURES_ARR)
        )
        self.reference = mechanism_reference(self.commanded_aperture)
        self._shear_joint_tmpl_cache = None
        self.gripper_target_m = self.commanded_aperture / MAX_ANGLE_RAD * self.gripper_max_width_m

    def set_validated_gripper(self, width_m):
        """Drive the shear crank from a validated named-arm aperture command."""
        self.set_gripper(float(width_m))

    def recorded_gripper_target_m(self):
        aperture = float(
            np.interp(-self.position_target[0, self.driver].item(), _NEG_CRANK, _APERTURES_ARR)
        )
        frac = aperture / MAX_ANGLE_RAD
        return self.gripper_max_width_m * (
            0.0 if frac < 0.0 else (1.0 if frac > 1.0 else float(frac))
        )

    def set_gripper(self, width_m):
        from ruabench.core.types import GripperGoal

        GripperGoal(self.robot_id, width_m)
        if not 0.0 <= width_m <= self.gripper_max_width_m:
            raise ValueError("Shear aperture command is outside the gripper command range")
        self.gripper_target_m = float(width_m)
        self.commanded_aperture = MAX_ANGLE_RAD * width_m / self.gripper_max_width_m
        self.reference = mechanism_reference(self.commanded_aperture)
        # All mirror joints are constrained in PhysX; ear and blade pivots follow
        # the closed linkage. Only the motor crank receives a position drive.
        self._driver_target_rad = float(self.reference[DRIVER])
        self.position_target[0, self.driver] = self._driver_target_rad

    def read_substep_shears(self, offset):
        """Read both measured blades at this physics step, in scene coordinates."""
        body = self.articulation
        sim_view = getattr(body.data, "_physics_sim_view", None)
        if sim_view is not None:
            sim_view.update_articulations_kinematic()
        poses = body.root_physx_view.get_link_transforms()
        if getattr(getattr(poses, "device", None), "type", None) == "cpu":
            poses = poses.numpy()
        parts = {}
        for name in (LEFT_BLADE, RIGHT_BLADE):
            row = poses[self.env_index, self.shear_bodies[name]].tolist()
            parts[name] = {
                "position": tuple(row[i] - offset[i] for i in range(3)),
                "orientation_wxyz": (row[6], row[3], row[4], row[5]),
            }
        return {"parts": parts, "left_blade": LEFT_BLADE, "right_blade": RIGHT_BLADE}

    def get_state(self):
        state = super().get_state()
        if not state:
            return state
        art = self.articulation
        state_cache = getattr(art, "_ruabench_state_cache", None)
        shear_cache = getattr(art, "_ruabench_shear_poses_cache", None)
        if state_cache is not None:
            if shear_cache is None or shear_cache[0] is not state_cache:
                indices = getattr(self, "_shear_body_indices", None)
                if indices is None:
                    indices = self._shear_body_indices = list(self.shear_bodies.values())
                raw_l0 = art.__dict__.get("_ruabench_link_transforms_l0")
                raw_np = art.__dict__.get("_ruabench_link_transforms_np")
                raw_tf = art.__dict__.get("_ruabench_link_transforms")
                if raw_l0 is not None and raw_np is not None and raw_np.shape[0] == 1:
                    sb_items = self.__dict__.get("_shear_body_items")
                    if sb_items is None:
                        sb_items = self._shear_body_items = tuple(self.shear_bodies.items())
                    rows_by_env = [
                        {
                            name: {
                                "position": raw_l0[b_i][:3],
                                "orientation_wxyz": [
                                    raw_l0[b_i][6],
                                    raw_l0[b_i][3],
                                    raw_l0[b_i][4],
                                    raw_l0[b_i][5],
                                ],
                            }
                            for name, b_i in sb_items
                        }
                    ]
                elif raw_np is not None and raw_np.shape[0] == 1:
                    r0_s = raw_np[0].tolist()
                    sb_items = self.__dict__.get("_shear_body_items")
                    if sb_items is None:
                        sb_items = self._shear_body_items = tuple(self.shear_bodies.items())
                    rows_by_env = [
                        {
                            name: {
                                "position": r0_s[b_i][:3],
                                "orientation_wxyz": [
                                    r0_s[b_i][6],
                                    r0_s[b_i][3],
                                    r0_s[b_i][4],
                                    r0_s[b_i][5],
                                ],
                            }
                            for name, b_i in sb_items
                        }
                    ]
                elif raw_tf is not None:
                    sel = raw_tf[:, indices].tolist()
                    rows_by_env = [
                        {
                            name: {
                                "position": [row[0], row[1], row[2]],
                                "orientation_wxyz": [row[6], row[3], row[4], row[5]],
                            }
                            for name, row in zip(self.shear_bodies, env_rows)
                        }
                        for env_rows in sel
                    ]
                else:
                    sel = art.data.body_link_pose_w[:, indices].cpu().tolist()
                    rows_by_env = [
                        {
                            name: {"position": row[:3], "orientation_wxyz": row[3:]}
                            for name, row in zip(self.shear_bodies, env_rows)
                        }
                        for env_rows in sel
                    ]
                shear_cache = (state_cache, rows_by_env)
                art._ruabench_shear_poses_cache = shear_cache
            parts = shear_cache[1][self.env_index]
        else:
            poses = art.data.body_link_pose_w[self.env_index].cpu().tolist()
            parts = {
                name: {"position": poses[i][:3], "orientation_wxyz": poses[i][3:]}
                for name, i in self.shear_bodies.items()
            }
        jpos = state["joint_pos"]
        dtgt = self._driver_target_rad
        ref = self.reference
        tmpl_cache = getattr(self, "_shear_joint_tmpl_cache", None)
        if tmpl_cache is None or tmpl_cache[0] is not ref:
            tmpl = tuple(
                (name, i, is_drv, ref.get(name), lo, hi)
                for name, i, lo, hi, is_drv in self._shear_dof_specs
            )
            self._shear_joint_tmpl_cache = (ref, tmpl)
        else:
            tmpl = tmpl_cache[1]
        joints = {
            name: {
                "position_rad": jpos[i],
                "target_rad": dtgt if is_drv else None,
                "reference_rad": ref_v,
                "lower_rad": lo,
                "upper_rad": hi,
                "actuated": is_drv,
            }
            for name, i, is_drv, ref_v, lo, hi in tmpl
        }
        angle = jpos[self._left_blade_dof] - jpos[self._right_blade_dof]
        state["shears"] = {
            "parts": parts,
            "joints": joints,
            "blade_angle_rad": angle,
            "commanded_aperture_rad": self.commanded_aperture,
            "left_blade": LEFT_BLADE,
            "right_blade": RIGHT_BLADE,
        }
        # Preserve the existing gripper observation scale for general RUABench
        # callers. Task scoring uses the measured individual rigid blade poses.
        frac = angle / MAX_ANGLE_RAD
        state["finger_gap"] = self.gripper_max_width_m * (
            0.0 if frac < 0.0 else (1.0 if frac > 1.0 else float(frac))
        )
        return state

    def localize_tool_state(self, state, offset):
        shears = state["shears"]
        parts = {
            name: {
                **part,
                "position": [value - delta for value, delta in zip(part["position"], offset)],
            }
            for name, part in shears["parts"].items()
        }
        state["shears"] = {**shears, "parts": parts}

    def planning_locked_positions(self, state):
        # The arm-only ARX planning URDF retains its two original finger joints.
        return {"joint7": 0.0, "joint8": 0.0}
