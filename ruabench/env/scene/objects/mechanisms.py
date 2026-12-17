from collections.abc import Sequence
from dataclasses import dataclass
from math import atan2, cos, degrees, isfinite, sin, sqrt
from numbers import Real

import numpy as np

from ruabench.env.scene.objects import state_extractors as object_state_extractors
from ruabench.env.scene.objects.geometry import rotation_matrix
from ruabench.env.scene.objects.model import SceneObject
from ruabench.env.scene.physics.contacts import (
    PANDA_CONTACT_LINKS,
    measure_dexterous_hand_contacts_np,
    measure_hand_contacts,
    zero_dexterous_hand_contacts,
)


@dataclass(frozen=True)
class BistableHinge:
    """A passive detent potential with stable rest angles at zero and pi/2."""

    strength_nm: float
    damping_nm_s: float
    axis_local: tuple[float, float, float] = (0, 1, 0)

    def torque(self, angle_rad, angular_velocity_rad_s):
        return -self.strength_nm * sin(4 * angle_rad) - self.damping_nm_s * angular_velocity_rad_s

    def measure(self, base, link):
        """Return relative angle, angular speed and world-frame hinge axis."""
        a, b = base["rotation"], link["rotation"]
        a0, a1, a2 = a[0], a[1], a[2]
        b0, b1, b2 = b[0], b[1], b[2]
        a00, a01, a02 = a0[0], a0[1], a0[2]
        a10, a11, a12 = a1[0], a1[1], a1[2]
        a20, a21, a22 = a2[0], a2[1], a2[2]
        b00, b01, b02 = b0[0], b0[1], b0[2]
        b10, b11, b12 = b1[0], b1[1], b1[2]
        b20, b21, b22 = b2[0], b2[1], b2[2]
        r00 = a00 * b00 + a10 * b10 + a20 * b20
        r01 = a00 * b01 + a10 * b11 + a20 * b21
        r02 = a00 * b02 + a10 * b12 + a20 * b22
        r10 = a01 * b00 + a11 * b10 + a21 * b20
        r11 = a01 * b01 + a11 * b11 + a21 * b21
        r12 = a01 * b02 + a11 * b12 + a21 * b22
        r20 = a02 * b00 + a12 * b10 + a22 * b20
        r21 = a02 * b01 + a12 * b11 + a22 * b21
        r22 = a02 * b02 + a12 * b12 + a22 * b22
        axl0, axl1, axl2 = self.axis_local
        angle = atan2(
            ((r21 - r12) * axl0 + (r02 - r20) * axl1 + (r10 - r01) * axl2) * 0.5,
            (r00 + r11 + r22 - 1.0) * 0.5,
        )
        ax0 = a00 * axl0 + a01 * axl1 + a02 * axl2
        ax1 = a10 * axl0 + a11 * axl1 + a12 * axl2
        ax2 = a20 * axl0 + a21 * axl1 + a22 * axl2
        lw, bw = link["angular_velocity"], base["angular_velocity"]
        rate = (lw[0] - bw[0]) * ax0 + (lw[1] - bw[1]) * ax1 + (lw[2] - bw[2]) * ax2
        return angle, rate, (ax0, ax1, ax2)


class AxisJointDefinition:
    rotational = False
    effort_key = "effort_limit_n"

    def __init__(self, parameters):
        self.parameters = parameters
        self.drive_mode = parameters.get("drive_mode", "position")
        if self.drive_mode not in {"position", "velocity"}:
            raise ValueError("slider drive mode must be position or velocity")
        if not isinstance(parameters.get("disable_sleep", False), (bool, np.bool_)):
            raise ValueError("slider disable_sleep must be a boolean")
        self.axis = self.vector(parameters.get("axis"), 3, "axis")
        length = sqrt(sum(v * v for v in self.axis))
        if length < 1e-9:
            raise ValueError("slider axis must be nonzero")
        self.axis = tuple(v / length for v in self.axis)
        self.world_axis = None
        if "world_axis" in parameters:
            if self.rotational:
                raise ValueError("world_axis is only supported by translational sliders")
            axis = self.vector(parameters["world_axis"], 3, "world_axis")
            length = sqrt(sum(v * v for v in axis))
            if length < 1e-9:
                raise ValueError("world_axis must be nonzero")
            self.world_axis = tuple(v / length for v in axis)
        if self.rotational:
            self.lower, self.upper = self.vector(
                parameters.get("angle_limits_rad"), 2, "angle_limits_rad"
            )
            if self.lower >= self.upper:
                raise ValueError("hinge requires increasing angle limits")
            self.initial = parameters.get("initial_angle_rad", 0)
            if (
                isinstance(self.initial, (bool, np.bool_))
                or not isinstance(self.initial, (int, float, np.integer, np.floating))
                or not isfinite(self.initial)
                or not self.lower <= self.initial <= self.upper
            ):
                raise ValueError("initial angle exceeds hinge limits")
            if self.drive_mode != "position":
                raise ValueError("hinge currently supports position drive")
            self.travel = self.upper - self.lower
        else:
            self.lower, self.upper = 0, self.number("travel_m", positive=True)
            self.travel = self.upper
            self.initial = self.number("initial_position_m", default=0)
            if self.initial > self.travel:
                raise ValueError("initial slider position exceeds travel")
        self.number("mass_kg", positive=True)
        if "inertia_diagonal_kg_m2" in parameters:
            self.vector(parameters["inertia_diagonal_kg_m2"], 3, "inertia", positive=True)
        self.vector(parameters.get("center_of_mass_m", (0, 0, 0)), 3, "center_of_mass_m")
        axes = self.vector(
            parameters.get("principal_axes_wxyz", (1, 0, 0, 0)), 4, "principal_axes_wxyz"
        )
        if abs(sum(v * v for v in axes) - 1) > 1e-5:
            raise ValueError("inertia principal axes require a unit quaternion")
        self.vector(parameters.get("half_size"), 2, "half_size", positive=True)
        stiffness = self.number("joint_stiffness", default=0)
        damping = self.number("joint_damping", default=2)
        self.number(self.effort_key, default=25)
        if self.drive_mode == "velocity":
            self.number("velocity_limit_m_s", positive=True)
            if stiffness != 0 or damping == 0:
                raise ValueError("velocity drive requires zero stiffness and positive damping")
        self.vector(parameters.get("handle_offset_m", (0, 0, 0)), 3, "handle_offset_m")
        self.vector(parameters.get("placement_offset_m", (0, 0)), 2, "placement_offset_m")

    def number(self, key, default=None, *, positive=False):
        value = self.parameters.get(key, default)
        if (
            isinstance(value, (bool, np.bool_))
            or not isinstance(value, (int, float, np.integer, np.floating))
            or not isfinite(value)
            or value < 0
            or (positive and value == 0)
        ):
            raise ValueError(f"invalid slider {key}")
        return value

    @staticmethod
    def vector(value, length, key, *, positive=False):
        if (
            not isinstance(value, Sequence)
            or len(value) != length
            or any(
                isinstance(v, (bool, np.bool_))
                or not isinstance(v, (int, float, np.integer, np.floating))
                or not isfinite(v)
                or (positive and v <= 0)
                for v in value
            )
        ):
            raise ValueError(f"invalid slider {key}")
        return tuple(value)


class SliderDefinition(AxisJointDefinition):
    pass


class HingeDefinition(AxisJointDefinition):
    rotational = True
    effort_key = "effort_limit_nm"


class JointChainDefinition:
    def __init__(self, parameters):
        self.parameters = parameters
        self.virtual_mass = parameters.get("virtual_link_mass_kg", 1e-6)
        if (
            isinstance(self.virtual_mass, (bool, np.bool_))
            or not isinstance(self.virtual_mass, (int, float, np.integer, np.floating))
            or not isfinite(self.virtual_mass)
            or self.virtual_mass <= 0
        ):
            raise ValueError("virtual links require positive finite mass")
        self.joints = parameters.get("joints")
        if not isinstance(self.joints, Sequence) or not 1 <= len(self.joints) <= 6:
            raise ValueError("joint chain requires one to six joints")
        names = set()
        for joint in self.joints:
            if not isinstance(joint, dict) or joint.get("kind") not in {"prismatic", "revolute"}:
                raise ValueError("joint kind must be prismatic or revolute")
            rotational = joint["kind"] == "revolute"
            limits_key = "limits_rad" if rotational else "limits_m"
            effort_key = "effort_limit_nm" if rotational else "effort_limit_n"
            if set(joint) - {
                "name",
                "kind",
                "axis",
                limits_key,
                effort_key,
                "stiffness",
                "damping",
                "initial",
                "passive",
            }:
                raise ValueError("unknown joint chain coordinate parameters")
            name = joint.get("name", "")
            if not isinstance(name, str) or not name.isidentifier() or name in names:
                raise ValueError("joint names must be unique identifiers")
            names.add(name)
            if joint.get("axis") not in {"X", "Y", "Z"}:
                raise ValueError("joint chain axis must be X, Y or Z")
            low, high = AxisJointDefinition.vector(joint.get(limits_key), 2, limits_key)
            initial = joint.get("initial", 0)
            if (
                low >= high
                or isinstance(initial, (bool, np.bool_))
                or not isinstance(initial, (int, float, np.integer, np.floating))
                or not isfinite(initial)
                or not low <= initial <= high
            ):
                raise ValueError("joint initial coordinate must be within increasing limits")
            passive = joint.get("passive", False)
            if not isinstance(passive, (bool, np.bool_)):
                raise ValueError("joint passive flag must be boolean")
            for key in ("stiffness", "damping", effort_key):
                v = joint.get(key)
                if (
                    isinstance(v, (bool, np.bool_))
                    or not isinstance(v, (int, float, np.integer, np.floating))
                    or not isfinite(v)
                    or v < 0
                    or (not passive and key != "damping" and v == 0)
                    or (passive and v != 0)
                ):
                    raise ValueError("joint drive requires finite stiffness, damping and effort")

    def validate_targets(self, positions):
        if not isinstance(positions, Sequence) or len(positions) != len(self.joints):
            raise ValueError("joint targets must match declared coordinates")
        for value, joint in zip(positions, self.joints, strict=True):
            low, high = joint["limits_rad" if joint["kind"] == "revolute" else "limits_m"]
            if (
                not isinstance(value, Real)
                or isinstance(value, bool)
                or not isfinite(value)
                or not low <= value <= high
            ):
                raise ValueError("joint target exceeds declared limits")


class MountedToolDefinition:
    def __init__(self, parameters):
        for key in ("parent_entity", "parent_link", "reference_joint", "joint_name"):
            if not isinstance(parameters.get(key), str) or not parameters[key].isidentifier():
                raise ValueError("mounted tool names must be identifiers")
        for key in ("mount_position_m", "joint_origin_m", "half_size"):
            AxisJointDefinition.vector(parameters.get(key), 3, key, positive=key == "half_size")
        if parameters.get("axis") not in ("X", "Y", "Z"):
            raise ValueError("mounted tool requires a local principal axis")
        self.lower, self.upper = AxisJointDefinition.vector(
            parameters.get("limits_m"), 2, "limits_m"
        )
        if self.lower >= self.upper or not self.lower <= 0 <= self.upper:
            raise ValueError("mounted tool limits must include initial zero")
        for key in ("gearing", "offset_m", "mass_kg", "moving_mass_kg", "joint_damping"):
            value = parameters.get(key)
            if (
                isinstance(value, (bool, np.bool_))
                or not isinstance(value, (int, float, np.integer, np.floating))
                or not isfinite(value)
            ):
                raise ValueError(f"invalid mounted tool {key}")
            if key in ("mass_kg", "moving_mass_kg") and value <= 0:
                raise ValueError("mounted tool masses must be positive")
        if parameters["gearing"] == 0 or parameters["joint_damping"] < 0:
            raise ValueError("invalid passive coupling")
        if any(
            not isinstance(n, str) or not n.isidentifier()
            for n in parameters.get("excluded_parent_links", ())
        ):
            raise ValueError("collision exclusions require parent link names")
        AxisJointDefinition.vector(
            parameters.get("moving_inertia_diagonal_kg_m2"), 3, "inertia", positive=True
        )


def align_slider_world_axis(joint, orientation, world_axis):
    """Orient both prismatic frames without rotating the body's conveyor trajectory."""
    from pxr import Gf, UsdPhysics

    axis_name = UsdPhysics.PrismaticJoint(joint.GetPrim()).GetAxisAttr().Get()
    basis = {"X": (1, 0, 0), "Y": (0, 1, 0), "Z": (0, 0, 1)}[axis_name]
    frame = Gf.Rotation(Gf.Vec3d(*basis), Gf.Vec3d(*world_axis)).GetQuat()
    body = Gf.Quatd(orientation[0], Gf.Vec3d(*orientation[1:]))
    joint.GetLocalRot0Attr().Set(Gf.Quatf(frame))
    joint.GetLocalRot1Attr().Set(Gf.Quatf(body.GetInverse() * frame))


class Slider(SceneObject):
    definition_type = SliderDefinition
    rotational = False

    @classmethod
    def load(cls, spec, sim, path, contact_paths=()):
        import isaaclab.sim as sim_utils
        from isaaclab.assets import RigidObjectCfg
        from pxr import PhysxSchema, UsdPhysics

        definition = cls.definition_type(spec.parameters)
        p = spec.parameters
        moving = path + "/moving"
        if p.get("disable_sleep", False):
            # Apply only to the opted-in runtime instance; referenced assets and
            # other mechanisms retain their authored/default sleeping behavior.
            sim_utils.modify_rigid_body_properties(
                moving, sim_utils.RigidBodyPropertiesCfg(sleep_threshold=0.0)
            )
        sensor_enabled = bool(
            contact_paths
            and not p.get("passive_contacts", False)
            and p.get("collider_contacts", True)
        )
        if sensor_enabled:
            sim_utils.activate_contact_sensors(moving)
        if definition.drive_mode == "velocity":
            body_prim = sim.stage.GetPrimAtPath(moving)
            threshold = body_prim.GetAttribute("physxRigidBody:sleepThreshold")
            if (
                threshold
                and threshold.HasAuthoredValueOpinion()
                and threshold.Get() == 0.0
                and not body_prim.HasAPI(PhysxSchema.PhysxRigidBodyAPI)
            ):
                # Let PhysX honor the authored threshold on a slow velocity drive.
                PhysxSchema.PhysxRigidBodyAPI.Apply(body_prim)
        joint = UsdPhysics.Joint(
            sim.stage.GetPrimAtPath(path + ("/hinge" if cls.rotational else "/slide"))
        )
        if not joint:
            raise ValueError(f"Baked mechanism joint missing: {path}")
        drive = UsdPhysics.DriveAPI(joint.GetPrim(), "angular" if cls.rotational else "linear")
        rotation = rotation_matrix(p.get("initial_orientation_wxyz", (1, 0, 0, 0)))
        axis = tuple(sum(rotation[i][j] * definition.axis[j] for j in range(3)) for i in range(3))
        if definition.world_axis is not None:
            axis = definition.world_axis
            align_slider_world_axis(joint, p.get("initial_orientation_wxyz", (1, 0, 0, 0)), axis)
        for kind in ("position", "velocity"):
            field = f"solver_{kind}_iteration_count"
            count = p.get(field)
            if count is not None:
                if (
                    isinstance(count, (bool, np.bool_))
                    or not isinstance(count, (int, np.integer))
                    or not 1 <= count <= 255
                ):
                    raise ValueError(f"{field} requires an integer in [1,255]")
                from pxr import Sdf

                mp = sim.stage.GetPrimAtPath(moving)
                mp.AddAppliedSchema("PhysxRigidBodyAPI")
                mp.CreateAttribute(
                    f"physxRigidBody:solver{kind.title()}IterationCount", Sdf.ValueTypeNames.Int
                ).Set(count)
        body = object_state_extractors.scene_rigid_object_type()(
            RigidObjectCfg(prim_path=moving, spawn=None)
        )
        contact = None
        if sensor_enabled and p.get("robot_contact", True):
            from isaaclab.sensors import ContactSensor, ContactSensorCfg

            contact = ContactSensor(
                ContactSensorCfg(
                    prim_path=moving, update_period=0, filter_prim_paths_expr=list(contact_paths)
                )
            )
            contact._ruabench_contact_meta = (len(contact_paths), 0, ())
        obj = cls(spec, sim, path, body=body, contact=contact)
        obj.axis, obj.travel, obj.drive = axis, definition.travel, drive
        obj.definition = definition
        obj.drive_mode = definition.drive_mode
        obj.motorized = p.get("joint_stiffness", 0) > 0
        obj._last_target_position = None
        obj._last_target_velocity = None
        obj._init_quat = tuple(float(v) for v in p.get("initial_orientation_wxyz", (1, 0, 0, 0)))
        obj._half_size_val = tuple(float(v) for v in p["half_size"])
        obj._support_height_m_val = float(p.get("support_height_m", 0))
        obj._placement_offset_m_val = tuple(float(v) for v in p.get("placement_offset_m", (0, 0)))
        local = tuple(float(v) for v in p.get("handle_offset_m", (0, 0, 0)))
        obj._handle_local_offset = local
        obj._grasp_arm_id = p.get("grasp_arm_id")
        obj._handle_world_offset = tuple(
            sum(rotation[i][j] * local[j] for j in range(3)) for i in range(3)
        )
        return obj

    def reset_anchor(self, position):
        """Translate a world-anchored slider between episodes, retaining its local joint."""
        from dataclasses import replace

        from pxr import Gf, UsdGeom, UsdPhysics

        if self.rotational or len(position) != 3 or any(not isfinite(v) for v in position):
            raise ValueError("reset_anchor requires a finite translational slider anchor")
        delta = tuple(position[i] - self.spec.position[i] for i in range(3))
        if not any(delta):
            return
        joint = UsdPhysics.Joint(self.sim.stage.GetPrimAtPath(self.prim_path + "/slide"))
        if joint.GetBody0Rel().GetTargets():
            raise ValueError("only world-anchored sliders can be translated at reset")
        anchor = joint.GetLocalPos0Attr().Get()
        joint.GetLocalPos0Attr().Set(Gf.Vec3f(*(anchor[i] + delta[i] for i in range(3))))
        xform = UsdGeom.Xformable(self.sim.stage.GetPrimAtPath(self.prim_path))
        translate = next(
            op
            for op in xform.GetOrderedXformOps()
            if op.GetOpType() == UsdGeom.XformOp.TypeTranslate
        )
        translate.Set(
            Gf.Vec3d(*position)
            if translate.GetPrecision() == UsdGeom.XformOp.PrecisionDouble
            else Gf.Vec3f(*position)
        )
        self.spec = replace(self.spec, position=tuple(position))
        self.set_pose(position, self.spec.parameters.get("initial_orientation_wxyz", (1, 0, 0, 0)))

    def reset(self):
        self._last_target_position = None
        self._last_target_velocity = None
        super().reset()

    def set_pose(self, position, orientation=(1, 0, 0, 0)):
        base = tuple(self.spec.parameters.get("initial_orientation_wxyz", (1, 0, 0, 0)))
        if tuple(position) != tuple(self.spec.position) or tuple(orientation) != base:
            raise ValueError("slider world anchor is fixed; reset it at its declared pose")
        q = self.definition.initial
        if self.rotational:
            from pxr import Gf

            rotation = Gf.Quatd(base[0], Gf.Vec3d(*base[1:])) * Gf.Quatd(
                cos(q / 2), Gf.Vec3d(*(v * sin(q / 2) for v in self.definition.axis))
            )
            orientation = (rotation.GetReal(), *rotation.GetImaginary())
            super().set_pose(position, orientation)
        else:
            super().set_pose(tuple(position[i] + q * self.axis[i] for i in range(3)), orientation)
        target_pos = degrees(q) if self.rotational else q
        self.drive.GetTargetPositionAttr().Set(target_pos)
        self.drive.GetTargetVelocityAttr().Set(0)
        self._last_target_position = float(target_pos)
        self._last_target_velocity = 0.0

    def set_target(self, position_m):
        self.validate_target(position_m)
        target_pos = float(degrees(position_m) if self.rotational else position_m)
        if getattr(self, "_last_target_position", None) == target_pos:
            return
        self.drive.GetTargetPositionAttr().Set(target_pos)
        self._last_target_position = target_pos

    def validate_target(self, position_m):
        if not self.motorized or self.drive_mode != "position":
            raise ValueError("passive slider cannot receive motor targets")
        if (
            not isfinite(position_m)
            or not self.definition.lower <= position_m <= self.definition.upper
        ):
            raise ValueError("slider target must be within joint limits")

    def validate_velocity(self, velocity_m_s):
        if (
            self.drive_mode != "velocity"
            or not isfinite(velocity_m_s)
            or abs(velocity_m_s) > self.spec.parameters["velocity_limit_m_s"]
        ):
            raise ValueError("velocity command requires velocity drive and declared speed limit")

    def set_velocity(self, velocity_m_s):
        self.validate_velocity(velocity_m_s)
        target_vel = float(velocity_m_s)
        if getattr(self, "_last_target_velocity", None) == target_vel:
            return
        self.drive.GetTargetVelocityAttr().Set(target_vel)
        self._last_target_velocity = target_vel

    def _get_joint_state(self, robot_state=None):
        fast = getattr(self.body, "_ruabench_fast_cache", None)
        if fast is not None:
            row_i = fast[1][0]
            p_rows = fast[0][0]
            if p_rows is None:
                p_rows = fast[0][0] = fast[2]._latest_tf_np[:, :3].tolist()
            position = list(p_rows[row_i])
            velocity = fast[0][1][row_i]
            quaternion = list(fast[0][3][row_i])
        else:
            body_rows = getattr(self.body, "_ruabench_state_cache", None)
            if body_rows is None:
                data = self.body.data
                position = data.root_pos_w[0].cpu().tolist()
                velocity = data.root_vel_w[0, :3].cpu().tolist()
                quaternion = data.root_quat_w[0].cpu().tolist()
            else:
                positions, velocities, quaternions, _ = body_rows
                position = list(positions[0])
                velocity = velocities[0][:3]
                quaternion = list(quaternions[0])
        p = self.spec.parameters
        contact = None
        if self.contact is not None:
            panda_hand = (
                tuple((robot_state or {}).get("contact_link_names", PANDA_CONTACT_LINKS))
                == PANDA_CONTACT_LINKS
            )
            np_cache = getattr(self.contact, "_ruabench_contact_np", None)
            if np_cache is not None:
                row_idx = np_cache[3][0]
                if panda_hand:
                    if len(np_cache) > 4 and not np_cache[4][row_idx]:
                        contact = {
                            "left_finger_n": 0.0,
                            "right_finger_n": 0.0,
                            "net_contact_n": float(np_cache[2][row_idx]),
                        }
                    else:
                        norms = np_cache[1][row_idx]
                        contact = {
                            "left_finger_n": float(norms[0]),
                            "right_finger_n": float(norms[1]),
                            "net_contact_n": float(np_cache[2][row_idx]),
                        }
                elif len(np_cache) > 4 and not np_cache[4][row_idx]:
                    contact = zero_dexterous_hand_contacts(
                        robot_state,
                        float(np_cache[2][row_idx]),
                        num_filters=int(np_cache[0].shape[1]),
                    )
                else:
                    contact = measure_dexterous_hand_contacts_np(
                        np_cache[0][row_idx],
                        np_cache[1][row_idx],
                        float(np_cache[2][row_idx]),
                        robot_state,
                    )
            else:
                norm_cache = getattr(self.contact, "_ruabench_contact_norms", None)
                if norm_cache is not None and panda_hand:
                    norms = norm_cache[0][0]
                    contact = {
                        "left_finger_n": norms[0],
                        "right_finger_n": norms[1],
                        "net_contact_n": norm_cache[1][0],
                    }
                else:
                    contact_rows = getattr(self.contact, "_ruabench_state_cache", None)
                    if contact_rows is None:
                        data = self.contact.data
                        forces = data.force_matrix_w[0, 0].cpu().tolist()
                        net = data.net_forces_w[0, 0].cpu().tolist()
                    else:
                        matrix, net_forces = contact_rows
                        forces, net = matrix[0][0], net_forces[0][0]
                    if panda_hand:
                        contact = {
                            "left_finger_n": sqrt(sum(v * v for v in forces[0])),
                            "right_finger_n": sqrt(sum(v * v for v in forces[1])),
                            "net_contact_n": sqrt(sum(v * v for v in net)),
                        }
                    else:
                        contact = measure_hand_contacts(forces, net, robot_state)
        cached_rot = getattr(self, "_cached_slider_rot", None)
        if cached_rot is not None and cached_rot[0] == quaternion:
            rot_mat = cached_rot[1]
        else:
            rot_mat = rotation_matrix(quaternion)
            self._cached_slider_rot = (quaternion, rot_mat)
        state = {
            "position": position,
            "velocity": velocity,
            "orientation_wxyz": quaternion,
            "rotation": rot_mat,
            "half_size": p["half_size"],
            "floor_z": position[2] + p.get("support_height_m", 0),
            "axis": self.axis,
            "placement_offset_m": p.get("placement_offset_m", (0, 0)),
            "contact_force_n": contact,
        }
        if self.contact is not None:
            self._add_contact_window_peaks(state, robot_state)
        return state

    def get_state(self, robot_state=None):
        state = self._get_joint_state(robot_state)
        position, velocity = state["position"], state["velocity"]
        offset = getattr(self, "_handle_world_offset", None)
        if offset is None:
            local = self.spec.parameters.get("handle_offset_m", (0, 0, 0))
            rotation = rotation_matrix(
                self.spec.parameters.get("initial_orientation_wxyz", (1, 0, 0, 0))
            )
            offset = tuple(sum(rotation[i][j] * local[j] for j in range(3)) for i in range(3))
            self._handle_world_offset = offset
        state.update(
            displacement_m=sum(
                (position[i] - self.spec.position[i]) * self.axis[i] for i in range(3)
            ),
            joint_velocity_m_s=sum(velocity[i] * self.axis[i] for i in range(3)),
            handle_position=[position[i] + offset[i] for i in range(3)],
            travel_m=self.travel,
        )
        return state

    def bounds(self):
        return tuple(
            (p - h, p + h) for p, h in zip(self.position, self.spec.parameters["half_size"])
        )

    def read_substep_displacement(self, dt, *, pos=None, lin=None):
        """Read live (displacement_m, joint_velocity_m_s) for inner physics substeps."""
        if pos is None or lin is None:
            pos, _, _, lin, _ = self.read_substep_kinematics(dt)
        displacement = sum((pos[i] - self.spec.position[i]) * self.axis[i] for i in range(3))
        joint_vel = sum(lin[i] * self.axis[i] for i in range(3))
        return displacement, joint_vel


class Hinge(Slider):
    definition_type = HingeDefinition
    rotational = True

    def bind_parent(self, parent):
        """Bind a passive hinge to a dynamic parent, retaining its world pivot."""
        from pxr import Gf, UsdGeom, UsdPhysics

        from ruabench.core.types import Pose

        if parent.body is None:
            raise ValueError("a moving hinge parent requires a dynamic rigid body")
        stage = self.sim.stage
        joint = UsdPhysics.Joint(stage.GetPrimAtPath(self.prim_path + "/hinge"))
        cache = UsdGeom.XformCache()
        parent_matrix = cache.GetLocalToWorldTransform(stage.GetPrimAtPath(parent.prim_path))
        moving_matrix = cache.GetLocalToWorldTransform(
            stage.GetPrimAtPath(self.prim_path + "/moving")
        )
        pivot = moving_matrix.Transform(Gf.Vec3d(joint.GetLocalPos1Attr().Get()))
        frame = Gf.Transform(moving_matrix).GetRotation().GetQuat() * Gf.Quatd(
            joint.GetLocalRot1Attr().Get()
        )
        rotation = Gf.Transform(parent_matrix).GetRotation().GetQuat().GetInverse() * frame
        joint.GetBody0Rel().SetTargets([parent.prim_path])
        joint.GetLocalPos0Attr().Set(Gf.Vec3f(parent_matrix.GetInverse().Transform(pivot)))
        joint.GetLocalRot0Attr().Set(Gf.Quatf(rotation))
        self.parent_body = parent
        self.parent_relative_pose = Pose(
            tuple(self.spec.position),
            tuple(self.spec.parameters.get("initial_orientation_wxyz", (1, 0, 0, 0))),
        ).relative_to(
            Pose(
                tuple(parent.spec.position),
                tuple(parent.spec.parameters.get("initial_orientation_wxyz", (1, 0, 0, 0))),
            )
        )

    def get_state(self, robot_state=None):
        base = getattr(self, "_init_quat", None)
        if base is None:
            base = tuple(
                float(v) for v in self.spec.parameters.get("initial_orientation_wxyz", (1, 0, 0, 0))
            )
            self._init_quat = base
        parent_state = None
        if getattr(self, "parent_body", None) is not None:
            from ruabench.core.types import Pose

            parent_state = self.parent_body.get_state()
            base = (
                Pose(tuple(parent_state["position"]), tuple(parent_state["orientation_wxyz"]))
                .compose(self.parent_relative_pose)
                .orientation_wxyz
            )
            rotation = rotation_matrix(base)
            self.axis = tuple(
                sum(rotation[i][j] * self.definition.axis[j] for j in range(3)) for i in range(3)
            )
        state = self._get_joint_state(robot_state)
        q = state["orientation_wxyz"]
        cached_angle = getattr(self, "_cached_hinge_angle", None)
        if parent_state is None and cached_angle is not None and cached_angle[0] == q:
            state["angle_rad"] = cached_angle[1]
        else:
            bw, bx, by, bz = base
            inv_norm2 = 1.0 / (bw * bw + bx * bx + by * by + bz * bz)
            iw, ix, iy, iz = bw * inv_norm2, -bx * inv_norm2, -by * inv_norm2, -bz * inv_norm2
            qw, qx, qy, qz = q
            rw = qw * iw - qx * ix - qy * iy - qz * iz
            rx = qw * ix + qx * iw + qy * iz - qz * iy
            ry = qw * iy - qx * iz + qy * iw + qz * ix
            rz = qw * iz + qx * iy - qy * ix + qz * iw
            if rw < 0:
                rw, rx, ry, rz = -rw, -rx, -ry, -rz
            angle_val = 2 * atan2(rx * self.axis[0] + ry * self.axis[1] + rz * self.axis[2], rw)
            state["angle_rad"] = angle_val
            if parent_state is None:
                self._cached_hinge_angle = (q, angle_val)
        fast = getattr(self.body, "_ruabench_fast_cache", None)
        if fast is not None:
            omega = fast[0][2][fast[1][0]]
        else:
            body_rows = getattr(self.body, "_ruabench_state_cache", None)
            omega = (
                body_rows[1][0][3:6]
                if body_rows is not None
                else self.body.data.root_vel_w[0, 3:].cpu().tolist()
            )
        if parent_state is not None:
            omega = [omega[i] - parent_state["angular_velocity"][i] for i in range(3)]
        state["angular_velocity_rad_s"] = (
            omega[0] * self.axis[0] + omega[1] * self.axis[1] + omega[2] * self.axis[2]
        )
        rotation = state["rotation"]
        offset = getattr(self, "_handle_local_offset", None)
        if offset is None:
            offset = tuple(float(v) for v in self.spec.parameters.get("handle_offset_m", (0, 0, 0)))
            self._handle_local_offset = offset
        ox, oy, oz = offset
        pos = state["position"]
        r0, r1, r2 = rotation[0], rotation[1], rotation[2]
        state["handle_position"] = [
            pos[0] + r0[0] * ox + r0[1] * oy + r0[2] * oz,
            pos[1] + r1[0] * ox + r1[1] * oy + r1[2] * oz,
            pos[2] + r2[0] * ox + r2[1] * oy + r2[2] * oz,
        ]
        arm = getattr(self, "_grasp_arm_id", False)
        if arm is False:
            arm = self.spec.parameters.get("grasp_arm_id")
            self._grasp_arm_id = arm
        contact = state.get("contact_force_n")
        if arm and contact is not None:
            state["grasped"] = min(contact["left_finger_n"], contact["right_finger_n"]) > 0.1
            state["grasped_by"] = arm if state["grasped"] else None
        return state

    def read_substep_hinge(self, dt, *, kinematics=None):
        """Read live (angle_rad, angular_velocity_rad_s, axis, rotation) for inner physics substeps."""
        _, q, rot, _, omega = self.read_substep_kinematics(dt) if kinematics is None else kinematics
        bw, bx, by, bz = self.spec.parameters.get("initial_orientation_wxyz", (1, 0, 0, 0))
        inv_norm2 = 1.0 / (bw * bw + bx * bx + by * by + bz * bz)
        iw, ix, iy, iz = bw * inv_norm2, -bx * inv_norm2, -by * inv_norm2, -bz * inv_norm2
        qw, qx, qy, qz = q
        rw = qw * iw - qx * ix - qy * iy - qz * iz
        rx = qw * ix + qx * iw + qy * iz - qz * iy
        ry = qw * iy - qx * iz + qy * iw + qz * ix
        rz = qw * iz + qx * iy - qy * ix + qz * iw
        if rw < 0:
            rw, rx, ry, rz = -rw, -rx, -ry, -rz
        angle = 2 * atan2(rx * self.axis[0] + ry * self.axis[1] + rz * self.axis[2], rw)
        ang_vel = omega[0] * self.axis[0] + omega[1] * self.axis[1] + omega[2] * self.axis[2]
        return angle, ang_vel, self.axis, rot


class JointChain(SceneObject):
    @classmethod
    def load(cls, spec, sim, path, contact_paths=(), *, support_paths=None):
        from isaaclab.assets import Articulation, ArticulationCfg, RigidObject, RigidObjectCfg
        from pxr import UsdPhysics

        definition = JointChainDefinition(spec.parameters)
        drives = [
            UsdPhysics.DriveAPI(
                sim.stage.GetPrimAtPath(path + "/joint_" + c["name"]),
                "angular" if c["kind"] == "revolute" else "linear",
            )
            for c in definition.joints
        ]
        if not all(drives):
            raise ValueError(f"Baked joint chain is incomplete: {path}")
        if contact_paths:
            import isaaclab.sim as sim_utils

            sim_utils.activate_contact_sensors(path + "/moving")
        body = RigidObject(RigidObjectCfg(prim_path=path + "/moving", spawn=None))
        chain = Articulation(ArticulationCfg(prim_path=path, spawn=None, actuators={}))
        support_names = tuple(spec.parameters.get("support_contacts", ()))
        contact = None
        if support_names:
            if not contact_paths or support_paths is None:
                raise ValueError("joint-chain support measurements require contact sensors")
            from isaaclab.sensors import ContactSensor, ContactSensorCfg

            contact = ContactSensor(
                ContactSensorCfg(
                    prim_path=path + "/moving",
                    update_period=0,
                    filter_prim_paths_expr=[
                        *contact_paths,
                        *(support_paths[n] for n in support_names),
                    ],
                )
            )
            contact._ruabench_contact_meta = (len(contact_paths), 0, ())
        obj = cls(spec, sim, path, body=body, contact=contact)
        obj.support_names = support_names
        obj.definition, obj.chain, obj.drives = definition, chain, drives
        return obj

    def set_pose(self, position, orientation=(1, 0, 0, 0)):
        import torch

        if tuple(position) != tuple(self.spec.position) or tuple(orientation) != (1, 0, 0, 0):
            raise ValueError("joint chain reset requires its declared world anchor")
        values = [j.get("initial", 0) for j in self.definition.joints]
        ids = self.chain.find_joints(
            ["joint_" + j["name"] for j in self.definition.joints], preserve_order=True
        )[0]
        self.chain.write_joint_state_to_sim(
            torch.tensor([values], dtype=torch.float32, device=self.sim.device),
            torch.zeros((1, len(values)), device=self.sim.device),
            joint_ids=ids,
        )
        self.chain.reset()
        self.set_targets(values)
        self.body.reset()

    def validate_targets(self, positions):
        self.definition.validate_targets(positions)

    def set_targets(self, positions):
        self.validate_targets(positions)
        for value, joint, drive in zip(positions, self.definition.joints, self.drives, strict=True):
            if joint.get("passive", False):
                continue
            drive.GetTargetPositionAttr().Set(
                degrees(value) if joint["kind"] == "revolute" else float(value)
            )

    def reset(self):
        super().reset()
        self.chain.reset()

    def update(self, dt, *, advance_process=True):
        super().update(dt, advance_process=advance_process)
        self.chain.update(dt)

    def get_state(self, robot_state=None):
        state = super().get_state(robot_state)
        ids = self.chain.find_joints(
            ["joint_" + j["name"] for j in self.definition.joints], preserve_order=True
        )[0]
        state["joint_positions"] = self.chain.data.joint_pos[0, ids].cpu().tolist()
        state["joint_velocities"] = self.chain.data.joint_vel[0, ids].cpu().tolist()
        state["floor_z"] = state["position"][2] + self.spec.parameters.get("support_height_m", 0)
        return state

    def close(self):
        super().close()
        self.chain = None


class MountedTool(SceneObject):
    @classmethod
    def load(cls, spec, sim, path, parent_path):
        from isaaclab.assets import RigidObject, RigidObjectCfg
        from pxr import Gf, PhysxSchema, Usd, UsdGeom, UsdPhysics

        p = spec.parameters
        definition = MountedToolDefinition(p)
        hand = parent_path + "/" + p["parent_link"]
        if not path.startswith(parent_path + "/") or not sim.stage.GetPrimAtPath(hand).IsValid():
            raise ValueError("mounted tool must be below its declared robot and link")
        refs = [
            prim
            for prim in Usd.PrimRange(sim.stage.GetPrimAtPath(parent_path))
            if prim.GetName() == p["reference_joint"] and prim.IsA(UsdPhysics.PrismaticJoint)
        ]
        if len(refs) != 1:
            raise ValueError("mounted tool requires one actual prismatic reference joint")
        cache = UsdGeom.XformCache()
        local = Gf.Matrix4d(1)
        local.SetTranslate(Gf.Vec3d(*p["mount_position_m"]))
        world = local * cache.GetLocalToWorldTransform(sim.stage.GetPrimAtPath(hand))
        root = UsdGeom.Xformable(sim.stage.GetPrimAtPath(path))
        root.ClearXformOpOrder()
        root.AddTransformOp().Set(
            world * cache.GetLocalToWorldTransform(root.GetPrim().GetParent()).GetInverse()
        )
        mount = UsdPhysics.FixedJoint(sim.stage.GetPrimAtPath(path + "/mount"))
        mount.CreateBody0Rel().SetTargets([hand])
        mount.CreateBody1Rel().SetTargets([path + "/fixed"])
        mount.CreateLocalPos0Attr(Gf.Vec3f(*p["mount_position_m"]))
        mount.CreateLocalPos1Attr(Gf.Vec3f(0, 0, 0))
        joint = UsdPhysics.PrismaticJoint(sim.stage.GetPrimAtPath(path + "/" + p["joint_name"]))
        joint.CreateBody0Rel().SetTargets([path + "/fixed"])
        joint.CreateBody1Rel().SetTargets([path + "/moving"])
        joint.CreateLocalPos0Attr(Gf.Vec3f(*p["joint_origin_m"]))
        joint.CreateLocalPos1Attr(Gf.Vec3f(0, 0, 0))
        joint.CreateAxisAttr(p["axis"])
        joint.CreateLowerLimitAttr(definition.lower)
        joint.CreateUpperLimitAttr(definition.upper)
        drive = UsdPhysics.DriveAPI.Apply(joint.GetPrim(), "linear")
        drive.CreateTypeAttr("force")
        drive.CreateStiffnessAttr(0)
        drive.CreateDampingAttr(p["joint_damping"])
        drive.CreateTargetVelocityAttr(0)
        mimic = PhysxSchema.PhysxMimicJointAPI.Apply(joint.GetPrim(), "rotX")
        mimic.CreateReferenceJointRel().SetTargets([refs[0].GetPath()])
        mimic.CreateGearingAttr(p["gearing"])
        mimic.CreateOffsetAttr(p["offset_m"])
        excluded = [parent_path + "/" + name for name in p.get("excluded_parent_links", ())]
        if any(not sim.stage.GetPrimAtPath(link).IsValid() for link in excluded):
            raise ValueError("mounted tool collision exclusion link does not exist")
        if excluded:
            UsdPhysics.FilteredPairsAPI.Apply(
                sim.stage.GetPrimAtPath(path + "/fixed")
            ).CreateFilteredPairsRel().SetTargets(excluded)
        obj = cls(
            spec, sim, path, body=RigidObject(RigidObjectCfg(prim_path=path + "/fixed", spawn=None))
        )
        obj.moving = RigidObject(RigidObjectCfg(prim_path=path + "/moving", spawn=None))
        return obj

    def set_pose(self, position, orientation=(1, 0, 0, 0)):
        if tuple(position) != tuple(self.spec.position) or tuple(orientation) != (1, 0, 0, 0):
            raise ValueError("mounted tool reset must retain its declared anchor")
        self.reset()

    def reset(self):
        super().reset()
        self.moving.reset()
        self.body.update(self.sim.get_physics_dt())
        self.moving.update(self.sim.get_physics_dt())

    def update(self, dt, *, advance_process=True):
        super().update(dt, advance_process=advance_process)
        self.moving.update(dt)

    def get_state(self, robot_state=None):
        state = super().get_state(robot_state)
        fast = getattr(self.moving, "_ruabench_fast_cache", None)
        if fast is not None:
            p_rows = fast[0][0]
            if p_rows is None:
                p_rows = fast[0][0] = fast[2]._latest_tf_np[:, :3].tolist()
            position = list(p_rows[fast[1][0]])
        else:
            moving_rows = getattr(self.moving, "_ruabench_state_cache", None)
            position = (
                list(moving_rows[0][0])
                if moving_rows is not None
                else self.moving.data.root_pos_w[0].cpu().tolist()
            )
        axis = "XYZ".index(self.spec.parameters["axis"])
        delta = (
            position[0] - state["position"][0],
            position[1] - state["position"][1],
            position[2] - state["position"][2],
        )
        state["displacement_m"] = (
            sum(delta[i] * state["rotation"][i][axis] for i in range(3))
            - self.spec.parameters["joint_origin_m"][axis]
        )
        state["moving_position"] = position
        return state

    def close(self):
        super().close()
        self.moving = None


class ReleasableConnections:
    def __init__(self, stage, objects, *, bind_existing=False):
        from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics

        self.stage = stage
        self.joints = {}
        self._enabled_by_owner = {}
        used_pairs = set()
        cache = UsdGeom.XformCache()

        def body(name):
            if name not in objects:
                raise ValueError(f"connection references unknown entity: {name}")
            obj = objects[name]
            bodies = [
                p
                for p in Usd.PrimRange(stage.GetPrimAtPath(obj.prim_path))
                if p.HasAPI(UsdPhysics.RigidBodyAPI)
            ]
            if obj.spec.role not in {"movable", "movable_container"} or len(bodies) != 1:
                raise ValueError("releasable connection requires two single movable rigid bodies")
            return bodies[0]

        try:
            for owner, obj in objects.items():
                for row in obj.spec.parameters.get("releasable_connections", ()):
                    if set(row) - {"id", "other_entity", "anchor_local_m"}:
                        raise ValueError("unknown releasable connection fields")
                    name = row["id"]
                    other = row["other_entity"]
                    anchor = tuple(row.get("anchor_local_m", (0, 0, 0)))
                    key = (owner, name)
                    pair = frozenset((owner, other))
                    if (
                        not Sdf.Path.IsValidIdentifier(name)
                        or key in self.joints
                        or owner == other
                        or pair in used_pairs
                        or len(anchor) != 3
                        or not all(isfinite(v) for v in anchor)
                    ):
                        raise ValueError("invalid or duplicate releasable connection")
                    first, second = body(owner), body(other)
                    transforms = [cache.GetLocalToWorldTransform(p) for p in (first, second)]
                    world_anchor = transforms[0].Transform(Gf.Vec3d(*anchor))
                    path = obj.prim_path + "/ReleasableConnections/" + name
                    existing = stage.GetPrimAtPath(path)
                    if existing:
                        if not bind_existing or not existing.IsA(UsdPhysics.FixedJoint):
                            raise ValueError("connection path already exists")
                        joint = UsdPhysics.FixedJoint(existing)
                        if list(joint.GetBody0Rel().GetTargets()) != [first.GetPath()] or list(
                            joint.GetBody1Rel().GetTargets()
                        ) != [second.GetPath()]:
                            raise ValueError("cloned connection must reference its own environment")
                    else:
                        joint = UsdPhysics.FixedJoint.Define(stage, path)
                    self.joints[key] = joint
                    self._enabled_by_owner.setdefault(owner, {})[name] = True
                    joint.CreateBody0Rel().SetTargets([first.GetPath()])
                    joint.CreateBody1Rel().SetTargets([second.GetPath()])
                    for index, transform in enumerate(transforms):
                        local = transform.GetInverse().Transform(world_anchor)
                        rotation = transform.ExtractRotationQuat().GetInverse().GetNormalized()
                        getattr(joint, f"CreateLocalPos{index}Attr")(Gf.Vec3f(*local))
                        getattr(joint, f"CreateLocalRot{index}Attr")(Gf.Quatf(rotation))
                    joint.CreateJointEnabledAttr(True)
                    joint.CreateCollisionEnabledAttr(False)
                    joint.CreateExcludeFromArticulationAttr(True)
                    used_pairs.add(pair)
        except Exception:
            self.close()
            raise

    def validate(self, owner, name):
        if (owner, name) not in self.joints:
            raise KeyError(f"unknown releasable connection: {owner}/{name}")

    def release(self, owner, name):
        self.validate(owner, name)
        joint = self.joints[owner, name]
        # Restore pair collision as well as disabling the constraint. Do not add
        # permanent FilteredPairs entries that would survive the release/reset.
        joint.GetCollisionEnabledAttr().Set(True)
        joint.GetJointEnabledAttr().Set(False)
        self._enabled_by_owner[owner][name] = False

    def reset(self):
        for (owner, name), joint in self.joints.items():
            joint.GetCollisionEnabledAttr().Set(False)
            joint.GetJointEnabledAttr().Set(True)
            self._enabled_by_owner[owner][name] = True

    def state(self, owner):
        enabled = self._enabled_by_owner.get(owner)
        return dict(enabled) if enabled else {}

    def close(self):
        for joint in self.joints.values():
            self.stage.RemovePrim(joint.GetPath())
        self.joints.clear()
        self._enabled_by_owner.clear()


class HingeConnections:
    """Revolute hinge constraints linking pairs of independent movable rigid bodies (e.g. tongs/pliers)."""

    def __init__(self, stage, objects, *, bind_existing=False):
        from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics

        self.stage = stage
        self.joints = {}
        used_pairs = set()
        cache = UsdGeom.XformCache()

        def body(name):
            if name not in objects:
                raise ValueError(f"hinge connection references unknown entity: {name}")
            obj = objects[name]
            bodies = [
                p
                for p in Usd.PrimRange(stage.GetPrimAtPath(obj.prim_path))
                if p.HasAPI(UsdPhysics.RigidBodyAPI)
            ]
            if obj.spec.role not in {"movable", "movable_container"} or len(bodies) != 1:
                raise ValueError("hinge connection requires two single movable rigid bodies")
            return bodies[0]

        allowed_fields = {
            "id",
            "other_entity",
            "anchor_local_m",
            "axis",
            "lower_limit_deg",
            "upper_limit_deg",
            "drive_target_deg",
            "drive_stiffness",
            "drive_damping",
            "drive_max_force",
        }

        try:
            for owner, obj in objects.items():
                for row in obj.spec.parameters.get("hinge_connections", ()):
                    if set(row) - allowed_fields:
                        raise ValueError("unknown hinge connection fields")
                    name = row["id"]
                    other = row["other_entity"]
                    anchor = tuple(row.get("anchor_local_m", (0.0, 0.0, 0.0)))
                    axis = str(row.get("axis", "X")).upper()
                    key = (owner, name)
                    pair = frozenset((owner, other))
                    if (
                        not Sdf.Path.IsValidIdentifier(name)
                        or key in self.joints
                        or owner == other
                        or pair in used_pairs
                        or axis not in {"X", "Y", "Z"}
                        or len(anchor) != 3
                        or not all(isfinite(v) for v in anchor)
                    ):
                        raise ValueError("invalid or duplicate hinge connection")
                    first, second = body(owner), body(other)
                    transforms = [cache.GetLocalToWorldTransform(p) for p in (first, second)]
                    world_anchor = transforms[0].Transform(Gf.Vec3d(*anchor))
                    path = obj.prim_path + "/HingeConnections/" + name
                    existing = stage.GetPrimAtPath(path)
                    if existing:
                        if not bind_existing or not existing.IsA(UsdPhysics.RevoluteJoint):
                            raise ValueError("hinge connection path already exists")
                        joint = UsdPhysics.RevoluteJoint(existing)
                        if list(joint.GetBody0Rel().GetTargets()) != [first.GetPath()] or list(
                            joint.GetBody1Rel().GetTargets()
                        ) != [second.GetPath()]:
                            raise ValueError("cloned hinge must reference its own environment")
                    else:
                        joint = UsdPhysics.RevoluteJoint.Define(stage, path)
                    self.joints[key] = joint
                    joint.CreateBody0Rel().SetTargets([first.GetPath()])
                    joint.CreateBody1Rel().SetTargets([second.GetPath()])
                    joint.CreateAxisAttr(axis)
                    for index, transform in enumerate(transforms):
                        local = transform.GetInverse().Transform(world_anchor)
                        rotation = transform.ExtractRotationQuat().GetInverse().GetNormalized()
                        getattr(joint, f"CreateLocalPos{index}Attr")(Gf.Vec3f(*local))
                        getattr(joint, f"CreateLocalRot{index}Attr")(Gf.Quatf(rotation))
                    if "lower_limit_deg" in row:
                        joint.CreateLowerLimitAttr(float(row["lower_limit_deg"]))
                    if "upper_limit_deg" in row:
                        joint.CreateUpperLimitAttr(float(row["upper_limit_deg"]))
                    joint.CreateJointEnabledAttr(True)
                    joint.CreateCollisionEnabledAttr(False)
                    joint.CreateExcludeFromArticulationAttr(True)
                    if "drive_stiffness" in row or "drive_damping" in row:
                        drive = UsdPhysics.DriveAPI.Apply(joint.GetPrim(), "angular")
                        drive.CreateTypeAttr("force")
                        drive.CreateTargetPositionAttr(float(row.get("drive_target_deg", 0.0)))
                        drive.CreateTargetVelocityAttr(0.0)
                        drive.CreateStiffnessAttr(float(row.get("drive_stiffness", 0.0)))
                        drive.CreateDampingAttr(float(row.get("drive_damping", 0.0)))
                        if "drive_max_force" in row:
                            drive.CreateMaxForceAttr(float(row["drive_max_force"]))
                    used_pairs.add(pair)
        except Exception:
            self.close()
            raise

    def reset(self):
        for joint in self.joints.values():
            joint.GetCollisionEnabledAttr().Set(False)
            joint.GetJointEnabledAttr().Set(True)

    def close(self):
        for joint in self.joints.values():
            self.stage.RemovePrim(joint.GetPath())
        self.joints.clear()


def triangulate_conveyor_contact(stage, prim_path):
    """Use an exact box mesh for contact while preserving the authored belt visual.

    Convex rolling bodies can gain spurious tangential motion against a PhysX
    box primitive. A closed triangle mesh uses a different contact algorithm;
    its dimensions, material and rigid body are identical to the source box.
    The surface-velocity API remains on the original kinematic rigid body.
    """
    from pxr import UsdGeom, UsdPhysics, UsdShade

    prim = stage.GetPrimAtPath(prim_path)
    if not prim.IsA(UsdGeom.Cube):
        raise ValueError("triangle_mesh conveyor contact requires an authored Cube")
    body = UsdPhysics.RigidBodyAPI(prim)
    if not body or not body.GetKinematicEnabledAttr().Get():
        raise ValueError("triangle_mesh conveyor contact requires a kinematic belt body")
    half = float(UsdGeom.Cube(prim).GetSizeAttr().Get()) / 2
    if not isfinite(half) or half <= 0:
        raise ValueError("conveyor Cube size must be positive and finite")
    material, _ = UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial("physics")
    mesh = UsdGeom.Mesh.Define(stage, prim_path + "/contact_mesh")
    mesh.CreatePointsAttr(
        [
            (half * x, half * y, half * z)
            for x, y, z in (
                (-1, -1, -1),
                (1, -1, -1),
                (1, 1, -1),
                (-1, 1, -1),
                (-1, -1, 1),
                (1, -1, 1),
                (1, 1, 1),
                (-1, 1, 1),
            )
        ]
    )
    faces = (
        (0, 2, 1),
        (0, 3, 2),
        (4, 5, 6),
        (4, 6, 7),
        (0, 1, 5),
        (0, 5, 4),
        (1, 2, 6),
        (1, 6, 5),
        (2, 3, 7),
        (2, 7, 6),
        (3, 0, 4),
        (3, 4, 7),
    )
    mesh.CreateFaceVertexCountsAttr([3] * len(faces))
    mesh.CreateFaceVertexIndicesAttr([index for face in faces for index in face])
    mesh.CreateSubdivisionSchemeAttr("none")
    mesh.CreateVisibilityAttr("invisible")
    UsdPhysics.CollisionAPI.Apply(mesh.GetPrim()).CreateCollisionEnabledAttr(True)
    UsdPhysics.MeshCollisionAPI.Apply(mesh.GetPrim()).CreateApproximationAttr("none")
    if material:
        UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(material, materialPurpose="physics")
    UsdPhysics.CollisionAPI(prim).CreateCollisionEnabledAttr(False)
    return mesh.GetPrim()


class Conveyor:
    def __init__(
        self, stage, prim_path, *, speed_m_s, direction=(0, 1, 0), contact_geometry="authored"
    ):
        self.stage = stage
        self.prim_path = prim_path
        length = sqrt(sum(v * v for v in direction))
        if len(direction) != 3 or not isfinite(length) or length == 0:
            raise ValueError("conveyor direction must be a finite nonzero vector")
        self.direction = tuple(v / length for v in direction)
        if contact_geometry not in ("authored", "triangle_mesh"):
            raise ValueError("conveyor contact_geometry must be authored or triangle_mesh")
        if contact_geometry == "triangle_mesh":
            triangulate_conveyor_contact(stage, prim_path)
        self.set_speed(speed_m_s)

    def set_speed(self, speed_m_s):
        from pxr import Gf, PhysxSchema

        if not isfinite(speed_m_s):
            raise ValueError("conveyor speed must be finite")
        if getattr(self, "_applied_speed_m_s", None) == speed_m_s:
            self.speed_m_s = speed_m_s
            return
        prim = self.stage.GetPrimAtPath(self.prim_path)
        if not prim.IsValid():
            raise ValueError(f"conveyor prim does not exist: {self.prim_path}")
        self.speed_m_s = speed_m_s
        surface = PhysxSchema.PhysxSurfaceVelocityAPI.Apply(prim)
        surface.CreateSurfaceVelocityLocalSpaceAttr(False)
        surface.CreateSurfaceVelocityAttr(Gf.Vec3f(*(speed_m_s * v for v in self.direction)))
        self._applied_speed_m_s = speed_m_s

    def apply(self, command):
        self.set_speed(command.speed_m_s)


class PumpStroke:
    def __init__(self, parameters):
        self.stroke = parameters["stroke_m"]
        self.max_speed = parameters["max_speed_m_s"]
        if any(
            not isfinite(v) or v <= 0
            for v in (self.stroke, self.max_speed, parameters["capacity_ml"])
        ):
            raise ValueError("pump stroke, capacity and speed must be positive")
        self.reset()

    def reset(self):
        self.position = self.stroke
        self.speed = self.remaining = 0.0

    def command(self, speed, duration, *, grasped):
        if (
            not isfinite(speed)
            or abs(speed) > self.max_speed
            or not isfinite(duration)
            or not 0 < duration <= 0.1
        ):
            raise ValueError("invalid pump speed or command duration")
        if not grasped:
            raise ValueError("pump actuation requires measured bilateral grasp contact")
        self.speed, self.remaining = speed, duration

    def update(self, dt, *, grasped):
        if not grasped:
            self.remaining = 0.0
        self.position = min(
            self.stroke, max(0.0, self.position + self.speed * min(dt, self.remaining))
        )
        self.remaining = max(0.0, self.remaining - dt)


class ElectricPipette(SceneObject):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.pump = PumpStroke(self.spec.parameters["electric_pump"])
        self.grasped = False

    def reset(self):
        super().reset()
        self.pump.reset()
        self.grasped = False

    def set_pose(self, *args, **kwargs):
        super().set_pose(*args, **kwargs)
        self.pump.reset()
        self.grasped = False

    def update_process(self, dt):
        contact = (
            self.contact.data.force_matrix_w[self.contact_index, 0]
            if self.contact is not None
            else None
        )
        held = contact is not None and all(float(contact[i].norm()) > 0.1 for i in (0, 1))
        self.pump.update(dt, grasped=held)

    def get_state(self, robot_state=None):
        state = super().get_state(robot_state)
        self.grasped = state["grasped"] and state["grasped_source"] == "bilateral_contact"
        state["displacement_m"] = self.pump.position
        state["pump_capacity_ml"] = self.spec.parameters["electric_pump"]["capacity_ml"]
        state["pump_max_speed_m_s"] = self.pump.max_speed
        return state

    def command_pump(self, speed, duration):
        self.pump.command(speed, duration, grasped=self.grasped)
