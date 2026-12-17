"""Asset resolution and construction of scene objects and their mechanisms."""

from dataclasses import replace

import numpy as np

from ruabench.env.scene.assets import (
    AssetResolver,
    apply_initial_subtree_poses,
    apply_instance_physics,
    bind_reference,
    describe,
    tighten_default_contact_offsets,
)
from ruabench.env.scene.objects import state_extractors as object_state_extractors
from ruabench.env.scene.objects.model import SceneObject


class ObjectFactory:
    def __init__(
        self,
        sim,
        *,
        contact_paths=(),
        support_paths=None,
        support_aliases=None,
        resolver=None,
        robot_contact_paths=(),
    ):
        self.sim = sim
        self.contact_paths = tuple(contact_paths)
        self.resolver = resolver or AssetResolver()
        self.support_paths = support_paths or {}
        self.support_aliases = support_aliases or {}
        self.robot_contact_paths = tuple(robot_contact_paths)

    def finalize_support_contacts(self, objects):
        """Resolve static shapes after all entities exist, before sensor initialization."""
        from pxr import Usd, UsdPhysics

        for obj in objects:
            if not obj.support_names:
                continue
            if obj.contact is None:
                raise ValueError("named support contacts require an initialized contact sensor")
            paths = list(getattr(obj, "grasp_contact_paths", self.contact_paths))
            indices = {}
            for index, path in enumerate(paths):
                indices.setdefault(path, index)

            def resolve_targets(roots):
                targets = []
                for root_path in dict.fromkeys(roots):
                    root = self.sim.stage.GetPrimAtPath(root_path)
                    if not root.IsValid():
                        raise ValueError(f"support contact target does not exist: {root_path}")
                    if root.HasAPI(UsdPhysics.RigidBodyAPI) and (
                        UsdPhysics.RigidBodyAPI(root).GetRigidBodyEnabledAttr().Get() is not False
                    ):
                        targets.append(root_path)
                    else:
                        bodies = set()
                        found = []
                        for prim in Usd.PrimRange(root, Usd.TraverseInstanceProxies()):
                            if prim.HasAPI(UsdPhysics.RigidBodyAPI) and (
                                UsdPhysics.RigidBodyAPI(prim).GetRigidBodyEnabledAttr().Get()
                                is not False
                            ):
                                bodies.add(prim.GetPath())
                                found.append(str(prim.GetPath()))
                            elif prim.HasAPI(UsdPhysics.CollisionAPI) and (
                                UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Get()
                                is not False
                            ):
                                if not any(prim.GetPath().HasPrefix(body) for body in bodies):
                                    found.append(str(prim.GetPath()))
                        if not found:
                            raise ValueError(
                                f"support contact target has no colliders: {root_path}"
                            )
                        targets.extend(found)
                return tuple(dict.fromkeys(targets))

            original = {
                name: resolve_targets((self.support_paths[name],)) for name in obj.support_names
            }
            excluded = getattr(getattr(obj, "spec", None), "parameters", {}).get(
                "excluded_entity_collisions", ()
            )
            excluded_paths = [
                self.support_paths[name] for name in excluded if name in self.support_paths
            ]
            aliases = {
                name: tuple(
                    path
                    for path in resolve_targets(
                        self.support_aliases.get(name, ()) if name not in excluded else ()
                    )
                    if path not in original[name]
                    and not any(
                        path == root or path.startswith(root + "/") for root in excluded_paths
                    )
                )
                for name in obj.support_names
            }
            conflicted = {
                name
                for name, extra in aliases.items()
                if any(
                    set(extra).intersection((*original[other], *aliases[other]))
                    for other in original
                    if other != name
                )
            }
            groups = {}
            for name in obj.support_names:
                # Keep the original named partition for ambiguous joint queries.
                targets = (*original[name], *(() if name in conflicted else aliases[name]))
                selected = []
                for path in targets:
                    if path not in indices:
                        indices[path] = len(paths)
                        paths.append(path)
                    selected.append(indices[path])
                groups[name] = tuple(selected)
            if obj.robot_filter_count:
                paths.extend(self.robot_contact_paths)
            obj.contact.cfg.filter_prim_paths_expr = paths
            obj.support_filter_indices = groups
            multi_groups = tuple((name, tuple(idx)) for name, idx in groups.items() if len(idx) > 1)
            obj.contact._ruabench_contact_meta = (
                getattr(obj, "finger_filter_count", len(self.contact_paths)),
                obj.robot_filter_count,
                multi_groups,
            )

    def load(self, spec, *, bind_existing=False, offset=(0, 0, 0)):
        asset = self.resolver.resolve(spec)
        resolved_spec = replace(spec, parameters=asset.parameters)
        source = asset.usd_path
        obj = self._create_object(
            resolved_spec, asset, source, bind_existing=bind_existing, offset=offset
        )
        obj.grasp_contact_paths = tuple(self.contact_paths)
        if not spec.parameters.get("reuse_prim"):
            obj.usd_asset = describe(spec, source)
        return obj

    def _create_object(self, spec, asset, source, *, bind_existing=False, offset=(0, 0, 0)):
        import isaaclab.sim as sim_utils
        from isaaclab.assets import RigidObjectCfg

        path = spec.prim_path or "/World/Objects/" + spec.entity_id
        dynamic = spec.role in {"movable", "movable_container"}
        contact_enabled = dynamic and bool(self.contact_paths)
        if spec.parameters.get("reuse_prim"):
            prim = self.sim.stage.GetPrimAtPath(path)
            if not prim.IsValid():
                raise ValueError(f"Declared scene fixture does not exist: {path}")
            if not dynamic:
                if spec.parameters.get("contact_target", False):
                    sim_utils.define_rigid_body_properties(
                        path, sim_utils.RigidBodyPropertiesCfg(kinematic_enabled=True)
                    )
                tighten_default_contact_offsets(
                    prim, target_offset=float(spec.parameters.get("contact_offset_m", 0.002))
                )
                return SceneObject(spec, self.sim, path)
        position = tuple(a - b for a, b in zip(spec.position, offset))
        if not spec.parameters.get("reuse_prim"):
            orientation = (1, 0, 0, 0)
            if (
                (dynamic and asset.kind not in {"mounted_tool", "joint_chain"})
                or asset.kind in {"slider", "hinge"}
                or spec.role == "static"
            ):
                orientation = spec.parameters.get("initial_orientation_wxyz", orientation)
            if bind_existing and self.sim.stage.GetPrimAtPath(path).IsValid():
                from ruabench.env.scene.assets import transform

                transform(self.sim.stage.GetPrimAtPath(path), position, quaternion=orientation)
            else:
                bind_reference(
                    self.sim.stage, path, source, position=position, orientation=orientation
                )
        if spec.role == "static" and spec.parameters.get("contact_target", False):
            # Named contact filters resolve rigid actors, not an Xform grouping
            # several independent static shapes. Preserve every child collider.
            sim_utils.define_rigid_body_properties(
                path, sim_utils.RigidBodyPropertiesCfg(kinematic_enabled=True)
            )
        if spec.role == "static" and spec.parameters.get("visual_only", False):
            from pxr import Usd, UsdPhysics

            root_prim = self.sim.stage.GetPrimAtPath(path)
            if root_prim.IsValid():
                for prim in Usd.PrimRange(root_prim, Usd.TraverseInstanceProxies()):
                    if prim.HasAPI(UsdPhysics.CollisionAPI):
                        UsdPhysics.CollisionAPI(prim).CreateCollisionEnabledAttr().Set(False)
                    if prim.IsA(UsdPhysics.Joint):
                        UsdPhysics.Joint(prim).CreateJointEnabledAttr().Set(False)
                    if prim.HasAPI(UsdPhysics.RigidBodyAPI):
                        UsdPhysics.RigidBodyAPI(prim).CreateRigidBodyEnabledAttr().Set(False)
        apply_initial_subtree_poses(self.sim.stage, path, spec.parameters)
        apply_instance_physics(self.sim.stage, path, spec.parameters, dynamic=dynamic)
        if asset.kind == "mounted_tool":
            from ruabench.env.scene.objects.mechanisms import MountedTool

            return MountedTool.load(
                spec, self.sim, path, self.support_paths[spec.parameters["parent_entity"]]
            )
        if asset.kind == "joint_chain":
            from ruabench.env.scene.objects.mechanisms import JointChain

            return JointChain.load(
                spec, self.sim, path, self.contact_paths, support_paths=self.support_paths
            )
        if asset.kind in {"slider", "hinge"}:
            from ruabench.env.scene.objects.mechanisms import Hinge, Slider

            return (Hinge if asset.kind == "hinge" else Slider).load(
                spec, self.sim, path, self.contact_paths
            )
        passive_contacts = bool(spec.parameters.get("passive_contacts", False))
        sensor_enabled = contact_enabled and not passive_contacts
        if dynamic and sensor_enabled:
            # Sleeping bodies stop reporting contact forces needed for release/support checks.
            # IsaacLab's activate_contact_sensors sets sleep_threshold=0.0, so restore 0.05 on opt-in.
            sim_utils.activate_contact_sensors(path)
        allow_sleep = spec.parameters.get("allow_sleep")
        if dynamic and (
            allow_sleep is False or ((contact_enabled or passive_contacts) and not allow_sleep)
        ):
            sim_utils.modify_rigid_body_properties(
                path, sim_utils.RigidBodyPropertiesCfg(sleep_threshold=0.0)
            )
        elif dynamic and sensor_enabled and allow_sleep:
            sleep_threshold = float(
                spec.parameters.get("rigid_properties", {}).get("sleep_threshold", 0.05)
            )
            sim_utils.modify_rigid_body_properties(
                path, sim_utils.RigidBodyPropertiesCfg(sleep_threshold=sleep_threshold)
            )
        body = (
            object_state_extractors.scene_rigid_object_type()(
                RigidObjectCfg(
                    prim_path=path,
                    spawn=None,
                    init_state=RigidObjectCfg.InitialStateCfg(
                        pos=tuple(spec.position),
                        rot=tuple(spec.parameters.get("initial_orientation_wxyz", (1, 0, 0, 0))),
                    ),
                )
            )
            if dynamic
            else None
        )
        contact = None
        support_names = (
            () if passive_contacts else tuple(spec.parameters.get("support_contacts", []))
        )
        robot_paths = (
            self.robot_contact_paths
            if spec.parameters.get("robot_contact", False) and not passive_contacts
            else ()
        )
        if support_names and not sensor_enabled:
            raise ValueError("named support contacts require contact sensors and a dynamic object")
        if sensor_enabled:
            from isaaclab.sensors import ContactSensor, ContactSensorCfg

            capacity = spec.parameters.get("max_contact_data_count_per_prim")
            if capacity is not None and (
                isinstance(capacity, (bool, np.bool_))
                or not isinstance(capacity, (int, np.integer))
                or capacity < 0
            ):
                raise ValueError("max_contact_data_count_per_prim must be a nonnegative integer")
            contact_options = (
                {"max_contact_data_count_per_prim": capacity} if capacity is not None else {}
            )
            contact = ContactSensor(
                ContactSensorCfg(
                    prim_path=path,
                    update_period=0,
                    **contact_options,
                    filter_prim_paths_expr=[
                        *self.contact_paths,
                        *(self.support_paths[n] for n in support_names),
                        *robot_paths,
                    ],
                )
            )
        object_type = SceneObject
        if "electric_pump" in spec.parameters:
            from ruabench.env.scene.objects.mechanisms import ElectricPipette

            if not dynamic or contact is None:
                raise ValueError("electric pipette requires a movable body and contact sensors")
            object_type = ElectricPipette
        obj = object_type(spec, self.sim, path, body=body, contact=contact)
        obj.support_names = support_names
        obj.robot_filter_count = len(robot_paths)
        obj.finger_filter_count = len(self.contact_paths)
        if contact is not None:
            contact._ruabench_contact_meta = (len(self.contact_paths), len(robot_paths), ())
        if not spec.parameters.get("visible", True):
            from pxr import UsdGeom

            UsdGeom.Imageable(self.sim.stage.GetPrimAtPath(path)).MakeInvisible()
        return obj
