"""Core scene object lifecycle, shared by rigid objects and mechanisms."""

from dataclasses import replace
from math import hypot, isfinite

from ruabench.core.native import load_optional
from ruabench.env.scene.objects import cpu_contacts
from ruabench.env.scene.objects import state_extractors as object_state_extractors
from ruabench.env.scene.objects.contacts import ObjectContacts, uses_gripper_contacts
from ruabench.env.scene.objects.geometry import rotation_matrix
from ruabench.env.scene.objects.state_extractors import ObjectStateReader
from ruabench.env.scene.objects.visuals import ObjectVisuals
from ruabench.env.scene.objects.wrenches import apply_cpu_wrench
from ruabench.env.scene.physics.contacts import is_contact_grasped

_FAST_CONTACTS = load_optional("_fast_contacts")


class SceneObject(ObjectVisuals, ObjectStateReader, ObjectContacts):
    """A scene entity with optional rigid body and contact sensor."""

    _cached_half_size = None
    _cached_quat = None
    _cached_rotation = None
    _cached_extent = None
    _static_state_base = None

    def __init__(self, spec, sim, path, *, body=None, contact=None):
        self.spec, self.sim, self.prim_path = spec, sim, path
        self.body, self.contact = body, contact
        if body is not None and spec.parameters.get("refresh_batched_wrench_pose", False):
            body._ruabench_refresh_batched_wrench_pose = True
        self.body_index = self.contact_index = 0
        self.body_batch_size = self.contact_batch_size = 1
        self.orientation = tuple(spec.parameters.get("initial_orientation_wxyz", (1, 0, 0, 0)))
        self.support_names = ()
        self.support_filter_indices = {}
        self.robot_filter_count = 0
        self.finger_filter_count = 2
        self.arm_contact_indices = {}
        self.visual_inputs = {}
        self.visual_state = {}
        self.part_collision_state = {}
        self._index_parts()
        self._visual_stage = None
        self._visual_prims = {}
        self._visual_xform_ops = {}
        self.defer_visual_usd = False
        self._part_visual_meta = {}
        self._prepared_visuals = {}
        self._substep_rot = None
        self._visual_revision = 0
        self._part_visual_revisions = {}
        self._part_field_revisions = {}
        self._cached_half_size = self._half_size()
        self._static_state_base = None
        self._cached_quat = None
        self._cached_rotation = None
        self._cached_extent = None
        self._grasp_local_offset = self.spec.parameters.get("grasp_local_offset_m")
        self._grasp_offset_m = self.spec.parameters.get("grasp_offset_m", 0.035)
        self._place_offset_m = self.spec.parameters.get("place_offset_m", 0.06)
        self._support_height_m = self.spec.parameters.get("support_height_m")
        self._floor_half_height = self.spec.parameters.get("floor_half_height", 0.008)
        self._is_movable_container = self.spec.role == "movable_container"
        self._role = self.spec.role
        self._cached_state_pair = None
        self._cached_dyn_pair = None
        self._support_items = None
        self._zero_sup_n = None
        self._zero_sup_w = None
        self._batch_reg = None
        self._batch_reg_offset = None
        self._batch_reg_gen = -1
        self._cpu_wrench_command = None
        self._cpu_wrench_fast = None
        self._fast_row_i = -1
        self._fast_contact_row_i = -1

    def set_pose(self, position, orientation=(1, 0, 0, 0)):
        if (
            len(position) != 3
            or len(orientation) != 4
            or not all(isfinite(v) for v in (*position, *orientation))
            or sum(v * v for v in orientation) < 1e-12
        ):
            raise ValueError("pose requires finite xyz and a nonzero wxyz quaternion")
        if self.body is None:
            from pxr import Gf, UsdGeom

            prim = self.sim.stage.GetPrimAtPath(self.prim_path)
            if not prim.IsValid():
                raise ValueError("source fixture cannot be moved through an independent root")
            xform = UsdGeom.Xformable(prim)
            ops = xform.GetOrderedXformOps()
            scales = [op for op in ops if op.GetOpType() == UsdGeom.XformOp.TypeScale]
            translate = next(
                (op for op in ops if op.GetOpType() == UsdGeom.XformOp.TypeTranslate), None
            )
            orient = next((op for op in ops if op.GetOpType() == UsdGeom.XformOp.TypeOrient), None)
            if translate is None:
                translate = xform.AddTranslateOp()
            if orient is None:
                orient = xform.AddOrientOp()
            vector = (
                Gf.Vec3d
                if translate.GetPrecision() == UsdGeom.XformOp.PrecisionDouble
                else Gf.Vec3f
            )
            quaternion = (
                Gf.Quatd if orient.GetPrecision() == UsdGeom.XformOp.PrecisionDouble else Gf.Quatf
            )
            imaginary = (
                Gf.Vec3d if orient.GetPrecision() == UsdGeom.XformOp.PrecisionDouble else Gf.Vec3f
            )
            parent_inverse = (
                UsdGeom.XformCache().GetLocalToWorldTransform(prim.GetParent()).GetInverse()
            )
            local_position = parent_inverse.Transform(Gf.Vec3d(*position))
            translate.Set(vector(*local_position))
            orient.Set(quaternion(orientation[0], imaginary(*orientation[1:])))
            xform.SetXformOpOrder([translate, orient, *scales])
            self.orientation = tuple(orientation)
            self.spec = replace(self.spec, position=tuple(position))
            self._static_state_base = None
            self._cached_state_pair = None
            return
        import torch

        pose = torch.tensor([(*position, *orientation)], device=self.sim.device)
        self.body.write_root_pose_to_sim(pose, env_ids=self.body_env_ids)
        self.body.write_root_velocity_to_sim(
            torch.zeros((1, 6), device=self.sim.device), env_ids=self.body_env_ids
        )
        self.body.reset(self.body_env_ids)
        if self.contact is not None:
            self.contact.reset(getattr(self, "_contact_env_ids", None))
            self.contact._ruabench_state_cache = None
            self.contact._ruabench_peak_contact_norms = None
            self.contact._ruabench_contact_np = None
            self.contact._ruabench_peak_contact_norms = None
        if getattr(self.body, "_ruabench_batched", False) and hasattr(
            self.body, "refresh_unbatched"
        ):
            self.body.refresh_unbatched(self.sim.get_physics_dt())
        else:
            self.body.update(self.sim.get_physics_dt())
        self.body._ruabench_state_cache = None
        self.body._ruabench_fast_cache = None
        self._cached_dyn_pair = None
        self._substep_rot = None
        self._cached_rc_pair = None

    def set_velocity(self, linear, angular=(0, 0, 0)):
        """Set an initial rigid-body twist, in world meters/second and radians/second."""
        import torch

        if self.body is None:
            raise ValueError("initial velocity requires a dynamic rigid body")
        self.body.write_root_velocity_to_sim(
            torch.tensor([(*linear, *angular)], device=self.sim.device), env_ids=self.body_env_ids
        )
        if getattr(self.body, "_ruabench_batched", False) and hasattr(
            self.body, "refresh_unbatched"
        ):
            self.body.refresh_unbatched(self.sim.get_physics_dt())
        else:
            self.body.update(self.sim.get_physics_dt())
        self.body._ruabench_state_cache = None
        self.body._ruabench_fast_cache = None
        self._cached_dyn_pair = None
        self._substep_rot = None

    def apply_wrench(self, force_n, torque_nm):
        if apply_cpu_wrench(self, force_n, torque_nm):
            return
        import torch

        forces = torch.tensor([[force_n]], dtype=torch.float32, device=self.sim.device)
        torques = torch.tensor([[torque_nm]], dtype=torch.float32, device=self.sim.device)
        composer = getattr(self.body, "instantaneous_wrench_composer", None)
        if composer is not None:
            composer.set_forces_and_torques(
                forces=forces, torques=torques, is_global=True, env_ids=self.body_env_ids
            )
        else:
            # Isaac Lab 2.3 uses a persistent buffer. Assemble all environments once
            # so a zero wrench in one environment cannot disable another's force.
            pending = getattr(self.body, "_ruabench_step_wrenches", None)
            if pending is None:
                pending = self.body._ruabench_step_wrenches = []
            pending.append((self.body_env_ids, forces, torques))

    def substep_link_velocity(self, state):
        """Translate the live center-of-mass velocity to the link origin."""
        velocity = state["velocity"]
        com = getattr(self.body.data, "body_com_pos_b", None)
        if com is None:
            return velocity
        # Match RigidStateBatch.refresh without reading stale end-of-frame poses.
        offset = com[self.body_index, 0].tolist()
        x, y, z = (
            sum(a * b for a, b in zip(row, offset, strict=True)) for row in state["rotation"]
        )
        wx, wy, wz = state["angular_velocity"]
        return (
            velocity[0] + wz * y - wy * z,
            velocity[1] + wx * z - wz * x,
            velocity[2] + wy * x - wx * y,
        )

    def read_substep_state(self, dt, robot_state, *, kinematics=None, _fast_substep=False):
        if self.body is None:
            return self.get_state()
        if kinematics is None:
            kinematics = self.read_substep_kinematics(dt)
        position, orientation, rotation, velocity, angular_velocity = kinematics
        half = self._cached_half_size
        if half is None:
            half = self._cached_half_size = self._half_size()
        if (
            _fast_substep
            and not getattr(self, "dexterous_contact_arms", None)
            and getattr(self.read_substep_contacts, "__func__", None)
            is ObjectContacts.read_substep_contacts
        ):
            if (
                _FAST_CONTACTS is not None
                and hasattr(_FAST_CONTACTS, "build_substep_state_fast")
                and isinstance(kinematics, tuple)
                and isinstance(position, (tuple, list))
                and isinstance(rotation, (tuple, list))
                and all(isinstance(row, (tuple, list)) for row in rotation)
                and isinstance(half, tuple)
                and uses_gripper_contacts(robot_state)
            ):
                sensor = self.contact
                floor_mode = (
                    1
                    if self._support_height_m is not None
                    else (2 if self._is_movable_container else 0)
                )
                floor_param = (
                    float(self._support_height_m)
                    if floor_mode == 1
                    else (float(self._floor_half_height) if floor_mode == 2 else 0.0)
                )
                if sensor is None:
                    return _FAST_CONTACTS.build_substep_state_fast(
                        kinematics,
                        half,
                        floor_mode,
                        floor_param,
                        None,
                        None,
                        None,
                        0,
                        (),
                        (),
                        0,
                    )
                ref = getattr(sensor, "_ruabench_live_view", None)
                if ref is not None and 0 <= self.contact_index < len(ref[1]):
                    live, indices = ref
                    row = indices[self.contact_index]
                    metadata = cpu_contacts.row_metadata(self, live, row)
                    if metadata is not None:
                        return _FAST_CONTACTS.build_substep_state_fast(
                            kinematics,
                            half,
                            floor_mode,
                            floor_param,
                            live[4][row],
                            None if live[6] is None else live[6][row],
                            live[5][row],
                            self.robot_filter_count,
                            metadata[0],
                            metadata[1],
                            int(live[6] is None),
                            *metadata[2:],
                        )
        state = {}
        if (
            getattr(self.read_substep_contacts, "__func__", None)
            is ObjectContacts.read_substep_contacts
        ):
            contact, support = self.read_substep_contacts(robot_state, _state=state)
        else:
            contact, support = self.read_substep_contacts(robot_state)
        state.update(
            {
                "position": position,
                "orientation_wxyz": orientation,
                "rotation": rotation,
                "velocity": velocity,
                "angular_velocity": angular_velocity,
                "half_size": half,
                "grasped": bool(state["grasped_by_arms"])
                if "grasped_by_arms" in state
                else is_contact_grasped(contact),
                "contact_force_n": contact,
                "support_contact_n": {name: hypot(*force) for name, force in support.items()},
                "support_contact_force_w": support,
            }
        )
        if len(half) == 3:
            state["extents"] = tuple(
                sum(abs(a) * h for a, h in zip(row, half, strict=True)) for row in rotation
            )
        if self._support_height_m is not None:
            state["floor_z"] = position[2] + rotation[2][2] * self._support_height_m
        elif self._is_movable_container:
            state["floor_z"] = position[2] + self._floor_half_height
        return state

    def reset(self):
        self._cpu_wrench_command = None
        self._cpu_wrench_fast = None
        self._substep_rot = None
        self._fast_row_i = -1
        self._fast_contact_row_i = -1
        self._cached_state_pair = None
        self._cached_dyn_pair = None
        self._cached_rc_pair = None
        self._clear_visual_cache()
        self._index_parts()
        self.projectile_released = False
        if self.body is not None:
            self.body.reset(self.body_env_ids)
        if self.contact is not None:
            self.contact.reset(getattr(self, "_contact_env_ids", None))
            self.contact._ruabench_state_cache = None
            self.contact._ruabench_contact_np = None
            self.contact._ruabench_peak_contact_norms = None

    def write_data(self):
        if self.body is not None and self.body_index == self.body_batch_size - 1:
            pending = getattr(self.body, "_ruabench_step_wrenches", None)
            if pending is not None:
                import torch

                shape = (self.body.num_instances, self.body.num_bodies, 3)
                forces = torch.zeros(shape, device=self.sim.device)
                torques = torch.zeros_like(forces)
                for ids, force, torque in pending:
                    index = slice(None) if ids is None else ids
                    forces[index] = force
                    torques[index] = torque
                self.body.set_external_force_and_torque(forces, torques, is_global=True)
                pending.clear()
            self.body.write_data_to_sim()

    def update(self, dt, *, advance_process=True):
        if self.body is not None and self.body_index == 0:
            self.body.update(dt)
            self.body._ruabench_state_cache = None
            self.body._ruabench_fast_cache = None
        if self.contact is not None and self.contact_index == 0:
            self.contact.update(dt)
            self.contact._ruabench_state_cache = None
            self.contact._ruabench_contact_norms = None
            self.contact._ruabench_peak_contact_norms = None
            self.contact._ruabench_contact_np = None
        if advance_process:
            self.update_process(dt)

    def update_process(self, dt):
        """Advance object-specific state after its SDK assets have been updated."""

    @property
    def body_env_ids(self):
        return getattr(self, "_env_ids", None)

    @staticmethod
    def share_bodies(scenes):
        """Group matching rigid prims; contact filters remain environment-local."""
        import torch

        groups = []
        for name, first in scenes[0].objects.items():
            if first.__class__ is not SceneObject or first.body is None:
                continue
            if not all(name in scene.objects for scene in scenes):
                continue
            objects = [scene.objects[name] for scene in scenes]
            if any(obj.__class__ is not SceneObject or obj.body is None for obj in objects):
                continue
            refresh = first.spec.parameters.get("refresh_batched_wrench_pose", False)
            if any(
                obj.body.cfg.prim_path
                != first.body.cfg.prim_path.replace("/env_0/", f"/env_{index}/")
                or obj.spec.parameters.get("refresh_batched_wrench_pose", False) != refresh
                for index, obj in enumerate(objects)
            ):
                continue
            cfg = first.body.cfg.copy()
            cfg.prim_path = cfg.prim_path.replace("/env_0/", "/env_.*/")
            cfg.spawn = None
            shared = object_state_extractors.scene_rigid_object_type()(cfg)
            if refresh:
                shared._ruabench_refresh_batched_wrench_pose = True
            for index, obj in enumerate(objects):
                obj._cpu_wrench_command = None
                obj.body = shared
                obj.body_index = index
                obj._env_ids = torch.tensor([index], device=obj.sim.device)
                obj.body_batch_size = len(objects)
            groups.append((shared, objects))
            SceneObject.share_contacts(objects)
        return groups

    @property
    def position(self):
        if self.body is None:
            return tuple(self.spec.position)
        return tuple(self.body.data.root_pos_w[self.body_index].cpu().tolist())

    def _half_size(self):
        if self.body is None:
            half = self.spec.parameters.get(
                "half_size", (self.spec.parameters.get("half_width", 0.067),) * 2
            )
            return (half,) * 3 if isinstance(half, (int, float)) else half
        half = self.spec.parameters["half_size"]
        half = (half,) * 3 if isinstance(half, (int, float)) else tuple(half)
        if self.spec.role == "movable_container":
            half = (*half, self.spec.parameters.get("floor_half_height", 0.008))
        return half

    def bounds(self):
        half = self._half_size()
        if len(half) == 3:
            orientation = (
                self.orientation
                if self.body is None
                else self.body.data.root_quat_w[self.body_index].cpu().tolist()
            )
            rotation = rotation_matrix(orientation)
            half = tuple(sum(abs(row[j]) * half[j] for j in range(3)) for row in rotation)
        return tuple((p - h, p + h) for p, h in zip(self.position, half))

    def close(self):
        self._clear_visual_cache()
        self.body = None
        self.contact = None
