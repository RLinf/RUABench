import copy
import json
import math
import os
import sys
from dataclasses import replace
from functools import lru_cache
from math import isfinite
from pathlib import Path
from random import Random
from types import MappingProxyType

from omegaconf import OmegaConf

from rbench.env.scene.assets import UsdAssetLoader, expand_entity
from rbench.env.scene.contacts import (
    ContactPairs,
    contact_engagement_n,
    contact_source,
    merge_hand_contacts,
)
from rbench.env.scene.mechanisms import Conveyor
from rbench.env.scene.objects import (
    ObjectFactory,
    SceneObject,
    _apply_cpu_wrench_fast,
    _translate_entity_state,
)
from rbench.env.scene.scene_types import (
    BodyReleaseCommand,
    BodyWrenchCommand,
    DeviceCommand,
    JointAngleCommand,
    JointPositionCommand,
    JointTargetsCommand,
    JointVelocityCommand,
    PartCollisionCommand,
    ReleaseConnectionCommand,
    VisualCommand,
)


def scene_prim_path(path, namespace):
    """Keep workcell fixtures under the same static root as the scene loader."""
    if namespace is None:
        return path
    root = namespace
    if path == "/World/Workcell" or path.startswith("/World/Workcell/"):
        root += "/Static"
    return root + path[len("/World") :]


class SceneLoader:
    def __init__(self, config):
        self.config = config
        self.data = {"camera": {}}

    def load(self, spec, sim):
        """Load the shared workcell and this task's selected scene assets."""
        namespace = getattr(self, "namespace", None)
        root = namespace + "/Static" if namespace else "/World"
        if namespace:
            from pxr import Gf, UsdGeom

            UsdGeom.Xform.Define(sim.stage, root).AddTranslateOp().Set(Gf.Vec3d(*self.offset))
        workcell_path = root + "/Workcell"
        conveyors = [entity for entity in spec.entities if entity.role == "conveyor"]
        report = load_workcell(
            sim.stage,
            OmegaConf.to_container(self.config.workcell, resolve=True),
            conveyor=bool(conveyors),
            conveyor_width_m=self.config.get("conveyor_width_m"),
            prim_path=workcell_path,
        )
        self.data.update(report)
        self.data["entity_bindings"] = {
            entity.entity_id: report["roles"]["conveyor"]["transport_surface"]
            for entity in conveyors
        }
        available = {"table_support": workcell_path + "/TableSupport"}
        entities = {entity.entity_id: entity for entity in spec.entities}
        for name, role in self.config.bindings.items():
            if (
                role not in available
                or name not in entities
                or not entities[name].parameters.get("reuse_prim")
            ):
                raise ValueError(f"Invalid workcell fixture binding: {name} -> {role}")
            self.data["entity_bindings"][name] = available[role]
        self.load_imports(spec, sim)
        room = self.config.get("room")
        if room:
            from rbench.env.scene.room_backgrounds import load_room

            self.data["room"] = load_room(
                sim.stage,
                OmegaConf.to_container(room, resolve=True),
                workcell_path=workcell_path,
                room_path=root + "/RoomBackground",
                imports=self.data.get("imports", ()),
            )
        elif self.config.get("kind") == "warehouse":
            from rbench.env.scene.room_backgrounds import set_warehouse_back_wall

            rearmost_robot_x = min(
                (entity.position[0] for entity in spec.entities if entity.role == "robot"),
                default=None,
            )
            if rearmost_robot_x is not None:
                set_warehouse_back_wall(sim.stage, report["roles"], rearmost_robot_x)
        self.data["support_contact_aliases"] = self._support_contact_aliases(sim.stage)
        return self

    def _support_contact_aliases(self, stage):
        """Map declared slab colliders only when they cover the legacy support box."""
        from itertools import product

        from pxr import Gf, Usd, UsdGeom, UsdPhysics

        role = self.data.get("roles", {}).get("table_slab", {})
        site_path = role.get("sites", {}).get("support", {}).get("path")
        if not site_path:
            return {}
        site = stage.GetPrimAtPath(site_path)
        if not site.IsValid() or not site.IsActive():
            return {}
        transforms = UsdGeom.XformCache(Usd.TimeCode.Default())
        support_point = transforms.GetLocalToWorldTransform(site).Transform(Gf.Vec3d(0))
        tolerance = 1e-6

        def box_points(path):
            prim = stage.GetPrimAtPath(path)
            if not prim.IsValid() or not prim.IsActive() or not prim.IsA(UsdGeom.Cube):
                return None
            if not prim.HasAPI(UsdPhysics.CollisionAPI):
                return None
            if UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Get() is False:
                return None
            parent = prim
            while parent and not parent.IsPseudoRoot():
                if parent.HasAPI(UsdPhysics.RigidBodyAPI):
                    body = UsdPhysics.RigidBodyAPI(parent)
                    if (
                        body.GetRigidBodyEnabledAttr().Get() is not False
                        and not body.GetKinematicEnabledAttr().Get()
                    ):
                        return None
                if parent.HasAPI(UsdPhysics.FilteredPairsAPI):
                    if UsdPhysics.FilteredPairsAPI(parent).GetFilteredPairsRel().GetTargets():
                        return None
                parent = parent.GetParent()
            half = UsdGeom.Cube(prim).GetSizeAttr().Get() / 2
            matrix = transforms.GetLocalToWorldTransform(prim)
            points = [
                tuple(matrix.Transform(Gf.Vec3d(*(v * half for v in signs))))
                for signs in product((-1, 1), repeat=3)
            ]
            if not all(isfinite(v) for point in points for v in point):
                return None
            top = max(point[2] for point in points)
            if not math.isclose(support_point[2], top, rel_tol=0, abs_tol=tolerance):
                return None
            return points

        aliases = {}
        for name, binding in self.config.bindings.items():
            if binding != "table_support":
                continue
            original = self.data.get("entity_bindings", {}).get(name)
            points = box_points(original) if original else None
            if points is None:
                continue
            matches = []
            for path in role.get("colliders", ()):
                candidate = box_points(path)
                if candidate is not None and all(
                    any(
                        max(abs(a - b) for a, b in zip(point, other)) <= tolerance
                        for other in candidate
                    )
                    for point in points
                ):
                    matches.append(path)
            if matches:
                aliases[name] = list(dict.fromkeys(matches))
        return aliases

    def load_imports(self, spec, sim):
        """Reference this environment's selected assets using local instance positions."""
        namespace = getattr(self, "namespace", None)
        for declaration in self.config.imports:
            declaration = OmegaConf.to_container(declaration, resolve=True)
            # Deactivate replaced components together with their authored collisions.
            for old_path in declaration.pop("deactivate_prims", ()):
                if namespace:
                    old_path = scene_prim_path(old_path, namespace)
                prim = sim.stage.GetPrimAtPath(old_path)
                if prim.IsValid():
                    prim.SetActive(False)
            path = declaration.pop("asset_path")
            target = declaration.pop("prim_path")
            if namespace:
                target = scene_prim_path(target, namespace)
            if "position_entity" in declaration:
                positions = {entity.entity_id: entity.position for entity in spec.entities}
                declaration["position"] = positions[declaration.pop("position_entity")]
            imported = UsdAssetLoader(sim.stage).load(path, target, **declaration)
            self.data.setdefault("imports", []).append(imported)
        return self


class ResetContext:
    def __init__(self, scene):
        self.entity_specs = MappingProxyType(scene.entity_specs)
        self.set_initial_pose = scene.set_initial_pose
        self.get = scene.get
        self.select = scene.select
        self.reset_connections = scene.reset_connections
        self.set_state_reader = scene.set_state_reader


class SceneManager:
    def __init__(self, config, *, contact_enabled=False):
        self.config = config
        self.contact_enabled = contact_enabled
        self.loader = SceneLoader(config)
        self.objects = {}
        self.devices = {}
        self.entity_specs = {}
        self.rays = ()
        self.connections = None
        self.contact_pairs = None
        self.grasp_entities = {}
        self.defer_visual_usd = False
        self.state_reader = None

    def set_defer_visual_usd(self, enabled: bool):
        self.defer_visual_usd = bool(enabled)
        for obj in self.objects.values():
            obj.defer_visual_usd = self.defer_visual_usd
            if self.defer_visual_usd and getattr(obj, "_visual_parts", None):
                # Pre-warm per-part shader/mesh metadata before timed stepping starts.
                for part_id in obj._visual_parts:
                    if part_id not in obj._part_visual_meta:
                        obj._validate_deferred_visual_meta(
                            VisualCommand(obj.spec.entity_id, part_id)
                        )

    def set_state_reader(self, reader):
        """Let the task extend the scene snapshot with its own measurements."""
        self.state_reader = reader

    def load_scene(self, spec, sim):
        self.sim = sim
        self.entity_specs = {entity.entity_id: entity for entity in spec.entities}
        self.rays = spec.rays
        self.loader.load(spec, sim)
        for name, path in self.loader.data.get("entity_bindings", {}).items():
            self.entity_specs[name] = replace(self.entity_specs[name], prim_path=path)

    def bind_cloned_scene(self, spec, sim, template_data, source_namespace, namespace, offset):
        """Bind cloned scene metadata and entity paths to this environment's namespace."""
        self.sim = sim
        self.loader.namespace, self.loader.offset = namespace, offset

        def relocate(value):
            if isinstance(value, dict):
                return {key: relocate(item) for key, item in value.items()}
            if isinstance(value, list):
                return [relocate(item) for item in value]
            if isinstance(value, str) and (
                value == source_namespace or value.startswith(source_namespace + "/")
            ):
                return namespace + value[len(source_namespace) :]
            return value

        self.loader.data = relocate(template_data)
        self.entity_specs = {entity.entity_id: entity for entity in spec.entities}
        self.rays = spec.rays
        for name, path in self.loader.data.get("entity_bindings", {}).items():
            self.entity_specs[name] = replace(self.entity_specs[name], prim_path=path)

    @staticmethod
    def place_spec(spec, namespace, offset):
        """Use world coordinates in metadata and apply environment translation exactly once to USD
        children."""
        entities = tuple(
            replace(
                entity,
                position=tuple(a + b for a, b in zip(entity.position, offset)),
                prim_path=scene_prim_path(
                    entity.prim_path
                    or (
                        "/World/Robot"
                        if entity.role == "robot"
                        else "/World/Objects/" + entity.entity_id
                    ),
                    namespace,
                ),
            )
            for entity in spec.entities
        )
        rays = tuple(
            replace(
                ray,
                origin=ray.origin
                if ray.origin_entity
                else tuple(a + b for a, b in zip(ray.origin, offset)),
            )
            for ray in spec.rays
        )
        return replace(spec, entities=entities, rays=rays)

    @staticmethod
    def world_joint_anchors(stage, namespace):
        """Keep world-side anchor positions in each joint parent's frame for cloning."""
        from pxr import Gf, Usd, UsdGeom, UsdPhysics

        cache = UsdGeom.XformCache()
        anchors = []
        for prim in Usd.PrimRange(stage.GetPrimAtPath(namespace)):
            if prim.IsA(UsdPhysics.Joint):
                inverse = cache.GetLocalToWorldTransform(prim.GetParent()).GetInverse()
                for end in (0, 1):
                    if not prim.GetRelationship(f"physics:body{end}").GetTargets():
                        point = prim.GetAttribute(f"physics:localPos{end}").Get() or Gf.Vec3f(0)
                        anchors.append(
                            (
                                str(prim.GetPath())[len(namespace) :],
                                end,
                                inverse.Transform(Gf.Vec3d(point)),
                            )
                        )
        return anchors

    @staticmethod
    def place_world_joint_anchors(stage, namespace, anchors):
        """Place cloned world anchors after applying each environment's sampled positions."""
        from pxr import Gf, UsdGeom

        cache = UsdGeom.XformCache()
        for path, end, point in anchors:
            prim = stage.GetPrimAtPath(namespace + path)
            world = cache.GetLocalToWorldTransform(prim.GetParent())
            prim.GetAttribute(f"physics:localPos{end}").Set(Gf.Vec3f(world.Transform(point)))

    @staticmethod
    def batch_template(specs):
        """Clone entities with identical declarations, allowing independent positions."""
        first = specs[0]
        others = [{entity.entity_id: entity for entity in spec.entities} for spec in specs[1:]]
        common = tuple(
            entity
            for entity in first.entities
            if all(
                entity.entity_id in values
                and replace(values[entity.entity_id], position=entity.position) == entity
                for values in others
            )
        )
        return replace(first, entities=common, sampled={}, rays=())

    def build_entities(
        self, contact_paths=(), robot_contact_paths=(), *, bind_existing=False, offset=(0, 0, 0)
    ):
        factory = ObjectFactory(
            self.sim,
            contact_paths=contact_paths if self.contact_enabled else (),
            robot_contact_paths=robot_contact_paths,
            support_aliases=self.loader.data.get("support_contact_aliases", {}),
            support_paths={
                name: (
                    e.prim_path
                    or ("/World/Robot" if e.role == "robot" else "/World/Objects/" + name)
                )
                + ("/moving" if e.role == "mechanism" else "")
                for name, e in self.entity_specs.items()
            },
        )
        for name, entity in self.entity_specs.items():
            if entity.role == "robot":
                continue
            self.objects[name] = (
                factory.load(entity, bind_existing=bind_existing, offset=offset)
                if bind_existing
                else factory.load(entity)
            )
            self.objects[name].defer_visual_usd = self.defer_visual_usd
            if entity.role == "conveyor":
                self.devices[name] = Conveyor(
                    self.sim.stage,
                    self.objects[name].prim_path,
                    speed_m_s=entity.parameters.get("speed_m_s", 0.0),
                    direction=entity.parameters.get("direction", (0, 1, 0)),
                    contact_geometry=entity.parameters.get("contact_geometry", "authored"),
                )
        from pxr import UsdPhysics

        for name, obj in self.objects.items():
            excluded = obj.spec.parameters.get("excluded_entity_collisions", [])
            if excluded:
                body_path = obj.prim_path + ("/moving" if obj.spec.role == "mechanism" else "")
                pairs = UsdPhysics.FilteredPairsAPI.Apply(self.sim.stage.GetPrimAtPath(body_path))
                for other in excluded:
                    target = self.objects[other]
                    target_path = target.prim_path + (
                        "/moving" if target.spec.role == "mechanism" else ""
                    )
                    pairs.CreateFilteredPairsRel().AddTarget(target_path)
        from rbench.env.scene.mechanisms import ReleasableConnections

        self.connections = ReleasableConnections(
            self.sim.stage, self.objects, bind_existing=bind_existing
        )
        self.grasp_entities = {}
        for name, obj in self.objects.items():
            source = obj.spec.parameters.get("grasp_entity")
            if source is None:
                continue
            if source == name or source not in self.objects:
                raise ValueError(f"Invalid grasp entity for {name}: {source}")
            target = self.objects[source]
            paths = {obj.prim_path, target.prim_path}
            connected = any(
                prim.IsA(UsdPhysics.Joint)
                and UsdPhysics.Joint(prim).GetJointEnabledAttr().Get() is not False
                and set(
                    str(p)
                    for p in (
                        list(UsdPhysics.Joint(prim).GetBody0Rel().GetTargets())
                        + list(UsdPhysics.Joint(prim).GetBody1Rel().GetTargets())
                    )
                )
                == paths
                for prim in self.sim.stage.Traverse()
            )
            if obj.body is None or target.body is None or not connected:
                raise ValueError(f"Grasp entity {source} must be a jointed rigid part of {name}")
            self.grasp_entities[name] = source
        self.contact_pairs = None
        self.tracked_contact_names = ()
        if any(e.parameters.get("collider_contacts", False) for e in self.entity_specs.values()):
            if not self.contact_enabled:
                raise ValueError("collider contact reports require contact sensors")
            self.tracked_contact_names = tuple(
                name
                for name in self.objects
                if self.entity_specs[name].parameters.get("collider_contacts", False)
            )
            track_indirect = any(
                e.parameters.get("indirect_robot_contact", False)
                for e in self.entity_specs.values()
            )
            entity_paths = {
                name: obj.prim_path
                for name, obj in self.objects.items()
                if obj.spec.role == "movable"
                or (track_indirect and obj.spec.role == "movable_container")
            }
            self.contact_pairs = ContactPairs(
                self.sim.stage,
                entity_paths=entity_paths,
                movable_paths=entity_paths if track_indirect else None,
                motion_reader=lambda name: self.objects[name].get_state(),
                static_paths=(
                    tuple(
                        obj.prim_path
                        for obj in self.objects.values()
                        if obj.spec.role in {"static", "container", "conveyor"}
                    )
                    if track_indirect
                    else ()
                ),
                robot_paths=tuple(
                    e.prim_path or "/World/Robot"
                    for e in self.entity_specs.values()
                    if e.role == "robot"
                )
                or ("/World/Robot",),
                namespace=self.loader.namespace,
                tracked_paths=(
                    None
                    if track_indirect
                    else tuple(self.objects[name].prim_path for name in self.tracked_contact_names)
                ),
                point_pairs=tuple(
                    (obj.prim_path, self.objects[target].prim_path)
                    for obj in self.objects.values()
                    for target in obj.spec.parameters.get("contact_point_targets", ())
                ),
                loaded_point_paths=tuple(
                    obj.prim_path
                    for obj in self.objects.values()
                    if obj.spec.parameters.get("report_loaded_contacts")
                ),
            )
            self.contact_pairs.bind()
        # Parameters and exclusion filters must be final before choosing aliases.
        aliases = self.loader._support_contact_aliases(self.sim.stage)
        self.loader.data["support_contact_aliases"] = aliases
        factory.support_aliases = aliases
        factory.finalize_support_contacts(self.objects.values())

    def get(self, entity_id):
        return self.objects[entity_id]

    def select(self, *, role=None):
        return tuple(obj for obj in self.objects.values() if role is None or obj.spec.role == role)

    def initialize(self, dt):
        for obj in self.objects.values():
            obj.reset()
            if obj.body is not None:
                obj.body.update(dt)

        if self.connections is not None:
            self.connections.reset()

    def reset_connections(self):
        """Call after all connected entities have restored their initial poses."""
        if self.connections is not None:
            self.connections.reset()

    def write_data(self):
        for obj in self.objects.values():
            obj.write_data()

    def update(self, dt, *, advance_process=True):
        for obj in self.objects.values():
            obj.update(dt, advance_process=advance_process)

    def set_initial_pose(self, entity_id, position, orientation=(1, 0, 0, 0)):
        self.get(entity_id).set_pose(position, orientation)

    def apply_devices(self, commands):
        commands = tuple(commands)
        if not commands:
            return
        objects = self.objects
        if type(commands[0]) is BodyWrenchCommand and all(
            type(c) is BodyWrenchCommand for c in commands
        ):
            targets = []
            for command in commands:
                obj = objects[command.entity_id]
                if obj.body is None:
                    raise ValueError("body wrench requires a dynamic body")
                fn, tn = command.force_n, command.torque_nm
                if (
                    len(fn) != 3
                    or len(tn) != 3
                    or not (
                        isfinite(fn[0])
                        and isfinite(fn[1])
                        and isfinite(fn[2])
                        and isfinite(tn[0])
                        and isfinite(tn[1])
                        and isfinite(tn[2])
                    )
                ):
                    raise ValueError("body wrench requires finite world-frame xyz vectors")
                targets.append((obj, fn, tn))
            for obj, fn, tn in targets:
                if not _apply_cpu_wrench_fast(obj, fn[0], fn[1], fn[2], tn[0], tn[1], tn[2]):
                    obj.apply_wrench(fn, tn)
            return
        for command in commands:
            ctype = type(command)
            if ctype is BodyWrenchCommand:
                obj = objects[command.entity_id]
                if obj.body is None:
                    raise ValueError("body wrench requires a dynamic body")
                fn, tn = command.force_n, command.torque_nm
                if (
                    len(fn) != 3
                    or len(tn) != 3
                    or not (
                        isfinite(fn[0])
                        and isfinite(fn[1])
                        and isfinite(fn[2])
                        and isfinite(tn[0])
                        and isfinite(tn[1])
                        and isfinite(tn[2])
                    )
                ):
                    raise ValueError("body wrench requires finite world-frame xyz vectors")
            elif isinstance(command, VisualCommand):
                self.get(command.entity_id).validate_visual(command)
            elif isinstance(command, JointTargetsCommand):
                obj = self.get(command.entity_id)
                if obj.spec.role != "mechanism" or not callable(
                    getattr(obj, "validate_targets", None)
                ):
                    raise ValueError("joint coordinate targets require a joint chain")
                obj.validate_targets(command.positions)
            elif isinstance(command, JointAngleCommand):
                obj = self.get(command.entity_id)
                if not getattr(obj, "rotational", False):
                    raise ValueError("angle target requires hinge entity")
                obj.validate_target(command.angle_rad)
            elif isinstance(command, JointPositionCommand):
                obj = self.get(command.entity_id)
                if (
                    obj.spec.role != "mechanism"
                    or getattr(obj, "rotational", False)
                    or not callable(getattr(obj, "validate_target", None))
                ):
                    raise ValueError("joint target requires mechanism entity")
                obj.validate_target(command.position_m)
            elif isinstance(command, JointVelocityCommand):
                obj = self.get(command.entity_id)
                if obj.spec.role != "mechanism" or not callable(
                    getattr(obj, "validate_velocity", None)
                ):
                    raise ValueError("joint velocity requires mechanism entity")
                obj.validate_velocity(command.velocity_m_s)
            elif isinstance(command, DeviceCommand):
                if command.entity_id not in self.devices:
                    raise KeyError(command.entity_id)
                if not isfinite(command.speed_m_s):
                    raise ValueError("device speed must be finite")
            elif isinstance(command, BodyReleaseCommand):
                obj = self.get(command.entity_id)
                if obj.body is None or not obj.spec.parameters.get("projectile_reserve", False):
                    raise ValueError("release requires a reserved dynamic projectile")
                if getattr(obj, "projectile_released", False):
                    raise ValueError("a projectile can only be released once per episode")
                for v in (command.position_m, command.linear_m_s, command.angular_rad_s):
                    if len(v) != 3 or not all(isfinite(n) for n in v):
                        raise ValueError("release requires finite xyz vectors")
            elif isinstance(command, BodyWrenchCommand):
                if self.get(command.entity_id).body is None:
                    raise ValueError("body wrench requires a dynamic body")
                if any(
                    len(v) != 3 or not all(isfinite(n) for n in v)
                    for v in (command.force_n, command.torque_nm)
                ):
                    raise ValueError("body wrench requires finite world-frame xyz vectors")
            elif isinstance(command, ReleaseConnectionCommand):
                self.connections.validate(command.entity_id, command.connection_id)
            elif isinstance(command, PartCollisionCommand):
                self.get(command.entity_id).validate_part_collision(command)
            else:
                raise TypeError("unsupported device command")
        if self.defer_visual_usd:
            for command in commands:
                if type(command) is BodyWrenchCommand:
                    objects[command.entity_id].apply_wrench(command.force_n, command.torque_nm)
                elif isinstance(command, VisualCommand):
                    self.get(command.entity_id)._apply_validated_visual(command)
                elif isinstance(command, JointTargetsCommand):
                    self.get(command.entity_id).set_targets(command.positions)
                elif isinstance(command, JointAngleCommand):
                    self.get(command.entity_id).set_target(command.angle_rad)
                elif isinstance(command, JointPositionCommand):
                    self.get(command.entity_id).set_target(command.position_m)
                elif isinstance(command, JointVelocityCommand):
                    self.get(command.entity_id).set_velocity(command.velocity_m_s)
                elif isinstance(command, BodyReleaseCommand):
                    obj = self.get(command.entity_id)
                    obj.set_pose(command.position_m)
                    obj.set_velocity(command.linear_m_s, command.angular_rad_s)
                    obj.projectile_released = True
                elif isinstance(command, BodyWrenchCommand):
                    self.get(command.entity_id).apply_wrench(command.force_n, command.torque_nm)
                elif isinstance(command, ReleaseConnectionCommand):
                    self.connections.release(command.entity_id, command.connection_id)
                elif isinstance(command, PartCollisionCommand):
                    self.get(command.entity_id).apply_part_collision(command)
                    self._ray_scene_snap = None
                else:
                    self.devices[command.entity_id].apply(command)
            return
        from pxr import Sdf

        scalar_visual_fields = (
            "color",
            "scale",
            "translation",
            "opacity",
            "orientation_wxyz",
            "emissive_color",
            "roughness",
        )
        structural_visual_fields = ("material_mode", "mesh_points", "mesh_uvs", "mesh_colors")
        block = None
        try:
            for command in commands:
                if isinstance(command, VisualCommand):
                    obj = self.get(command.entity_id)
                    previous = (
                        obj.visual_state.get(command.part_id, {})
                        if obj._visual_stage is self.sim.stage
                        else {}
                    )
                    prepared = (
                        bool(previous)
                        and all(getattr(command, name) is None for name in structural_visual_fields)
                        and all(
                            getattr(command, name) is None or name in previous
                            for name in scalar_visual_fields
                        )
                    )
                    if not prepared and block is not None:
                        block.__exit__(None, None, None)
                        block = None
                    if prepared and block is None:
                        block = Sdf.ChangeBlock()
                        block.__enter__()
                    obj._apply_validated_visual(command)
                    continue
                if block is not None:
                    block.__exit__(None, None, None)
                    block = None
                if isinstance(command, JointTargetsCommand):
                    self.get(command.entity_id).set_targets(command.positions)
                elif isinstance(command, JointAngleCommand):
                    self.get(command.entity_id).set_target(command.angle_rad)
                elif isinstance(command, JointPositionCommand):
                    self.get(command.entity_id).set_target(command.position_m)
                elif isinstance(command, JointVelocityCommand):
                    self.get(command.entity_id).set_velocity(command.velocity_m_s)
                elif isinstance(command, BodyReleaseCommand):
                    obj = self.get(command.entity_id)
                    obj.set_pose(command.position_m)
                    obj.set_velocity(command.linear_m_s, command.angular_rad_s)
                    obj.projectile_released = True
                elif isinstance(command, BodyWrenchCommand):
                    self.get(command.entity_id).apply_wrench(command.force_n, command.torque_nm)
                elif isinstance(command, ReleaseConnectionCommand):
                    self.connections.release(command.entity_id, command.connection_id)
                elif isinstance(command, PartCollisionCommand):
                    self.get(command.entity_id).apply_part_collision(command)
                    self._ray_scene_snap = None
                else:
                    self.devices[command.entity_id].apply(command)
        finally:
            if block is not None:
                block.__exit__(None, None, None)

    @staticmethod
    def _apply_grasp_entity_contact(own, part, source):
        own_contact = own.get("contact_force_n")
        part_contact = part.get("contact_force_n")
        own["grasp_entity"] = source
        own["grasp_position"] = part.get("grasp_position", part["position"])
        own["own_contact_force_n"] = own_contact
        if own_contact is not None and part_contact is not None:
            own["jointed_part_contact_force_n"] = part_contact
            own["contact_force_n"] = merge_hand_contacts(own_contact, part_contact)
            own["grasped"] = own.get("grasped", False) or contact_engagement_n(part_contact) > 0.1
            own["grasped_source"] = "jointed_part_" + contact_source(part_contact)

    def get_state(self, robot_state):
        states = {}
        has_joints = self.connections is not None and bool(self.connections.joints)
        for name, obj in self.objects.items():
            if obj.spec.role != "conveyor":
                # Object snapshots are already owned; do not copy every dict again.
                state = obj.get_state(robot_state)
                state["role"] = obj.spec.role
                if has_joints:
                    connections = self.connections.state(name)
                    if connections:
                        state["connections"] = connections
                states[name] = state
        for name, source in self.grasp_entities.items():
            self._apply_grasp_entity_contact(states[name], states[source], source)
        if self.state_reader is not None:
            self.state_reader(self, states, robot_state)
        return states

    def get_state_pair(self, robot_state, offset):
        from rbench.env.scene.objects import SceneObject, _translate_entity_state

        has_joints = self.connections is not None and bool(self.connections.joints)
        if self.state_reader is not None:
            world_entities = self.get_state(robot_state)
            local_entities = {
                name: _translate_entity_state(entity, offset)
                for name, entity in world_entities.items()
            }
            return world_entities, local_entities
        world_entities = {}
        local_entities = {}
        entries = getattr(self, "_state_pair_entries", None)
        if entries is None or len(entries) > len(self.objects):
            entries = self._state_pair_entries = tuple(
                (name, obj, type(obj) is SceneObject)
                for name, obj in self.objects.items()
                if obj.spec.role != "conveyor"
            )
        for name, obj, is_scene_obj in entries:
            conn = self.connections.state(name) if has_joints else None
            if is_scene_obj and not conn:
                w, loc = obj.get_state_pair(robot_state, offset)
            else:
                w = obj.get_state(robot_state)
                w["role"] = obj.spec.role
                if conn:
                    w["connections"] = conn
                loc = _translate_entity_state(w, offset)
            world_entities[name] = w
            local_entities[name] = loc
        if self.grasp_entities:
            for name, source in self.grasp_entities.items():
                w_own = dict(world_entities[name])
                w_part = world_entities[source]
                l_own = dict(local_entities[name])
                l_part = local_entities[source]
                self._apply_grasp_entity_contact(w_own, w_part, source)
                self._apply_grasp_entity_contact(l_own, l_part, source)
                world_entities[name] = w_own
                local_entities[name] = l_own
        return world_entities, local_entities

    def get_state_local(self, robot_state, offset):
        has_joints = self.connections is not None and bool(self.connections.joints)
        if self.state_reader is not None:
            world_entities = self.get_state(robot_state)
            return {
                name: _translate_entity_state(entity, offset)
                for name, entity in world_entities.items()
            }
        local_entities = {}
        entries = getattr(self, "_state_pair_entries", None)
        if entries is None or len(entries) > len(self.objects):
            entries = self._state_pair_entries = tuple(
                (name, obj, type(obj) is SceneObject)
                for name, obj in self.objects.items()
                if obj.spec.role != "conveyor"
            )
        if not has_joints:
            for name, obj, is_scene_obj in entries:
                if is_scene_obj:
                    local_entities[name] = obj._get_local_state(robot_state, offset)
                else:
                    w = obj.get_state(robot_state)
                    w["role"] = obj.spec.role
                    local_entities[name] = _translate_entity_state(w, offset)
        else:
            for name, obj, is_scene_obj in entries:
                conn = self.connections.state(name)
                if is_scene_obj and not conn:
                    local_entities[name] = obj._get_local_state(robot_state, offset)
                else:
                    w = obj.get_state(robot_state)
                    w["role"] = obj.spec.role
                    if conn:
                        w["connections"] = conn
                    local_entities[name] = _translate_entity_state(w, offset)
        if self.grasp_entities:
            for name, source in self.grasp_entities.items():
                l_own = dict(local_entities[name])
                self._apply_grasp_entity_contact(l_own, local_entities[source], source)
                local_entities[name] = l_own
        return local_entities

    def get_ray_results(self, entities=None, robot_state=None):
        if not self.rays:
            return {}
        physx_mod = sys.modules.get("omni.physx")
        if physx_mod is None:
            from omni import physx as physx_mod
        if physx_mod is not getattr(self, "_physx_mod", None):
            self._physx_mod = physx_mod
            self._physx_query = physx_mod.get_physx_scene_query_interface()
            self._ray_scene_snap = None
        query = self._physx_query
        namespace = getattr(self.loader, "namespace", None)
        ns_prefix = namespace + "/" if namespace else None
        path_index = getattr(self, "_ray_path_index", None)
        if path_index is None or path_index[0] != (len(self.objects), self.rays):
            entries = tuple(
                (obj.prim_path, obj.prim_path + "/", name, len(obj.prim_path))
                for name, obj in self.objects.items()
            )
            ray_meta = tuple(
                (
                    ray,
                    tuple(ray.direction),
                    tuple(
                        (self.objects[name].prim_path, self.objects[name].prim_path + "/")
                        for name in ray.exclude_entities
                    )
                    if ray.exclude_entities
                    else (),
                    bool(ray.origin_entity and ray.origin_entity in ray.exclude_entities),
                )
                for ray in self.rays
            )
            dyn_names = tuple(
                name
                for name, obj in self.objects.items()
                if getattr(obj, "body", None) is not None
                or getattr(obj, "moving", None) is not None
            )
            path_index = self._ray_path_index = (
                (len(self.objects), self.rays),
                entries,
                ray_meta,
                dyn_names,
            )
        _, entries, ray_meta, dyn_names = path_index
        # Exact stationary-scene reuse: if every dynamic body and robot joint is
        # unchanged within 1e-5 m / 1e-5 rad, deterministic PhysX raycasts return
        # the exact same hit results.
        if entities is not None and robot_state is not None:
            joints = robot_state.get("joint_pos")
            if joints is None:
                joints = robot_state.get("joint_positions")
            if joints is not None:
                prev_snap = getattr(self, "_ray_scene_snap", None)
                cur_dyn = tuple(
                    (
                        entities[n]["position"][0],
                        entities[n]["position"][1],
                        entities[n]["position"][2],
                        entities[n]["orientation_wxyz"][0],
                        entities[n]["orientation_wxyz"][1],
                        entities[n]["orientation_wxyz"][2],
                        entities[n]["orientation_wxyz"][3],
                    )
                    for n in dyn_names
                    if n in entities and "orientation_wxyz" in entities[n]
                )
                cur_j = tuple(float(v) for v in joints)
                if (
                    prev_snap is not None
                    and len(prev_snap[0]) == len(cur_j)
                    and len(prev_snap[1]) == len(cur_dyn)
                    and all(abs(a - b) <= 5e-5 for a, b in zip(prev_snap[0], cur_j))
                    and all(
                        all(abs(a - b) <= 5e-5 for a, b in zip(r0, r1))
                        for r0, r1 in zip(prev_snap[1], cur_dyn)
                    )
                ):
                    return {
                        k: {
                            **v,
                            "position": list(v["position"]),
                            "origin": list(v["origin"]),
                            **(
                                {"footprint_entities": list(v["footprint_entities"])}
                                if "footprint_entities" in v
                                else {}
                            ),
                        }
                        for k, v in prev_snap[2].items()
                    }
            else:
                cur_dyn = cur_j = None
        else:
            cur_dyn = cur_j = None
        result = {}
        for ray, dir_t, paths, origin_in_excluded in ray_meta:
            origin = ray.origin
            if ray.origin_entity:
                ent = entities[ray.origin_entity]
                ep = ent["position"]
                er = ent["rotation"]
                lx, ly, lz = origin[0], origin[1], origin[2]
                origin_t = (
                    ep[0] + er[0][0] * lx + er[0][1] * ly + er[0][2] * lz,
                    ep[1] + er[1][0] * lx + er[1][1] * ly + er[1][2] * lz,
                    ep[2] + er[2][0] * lx + er[2][1] * ly + er[2][2] * lz,
                )
            else:
                origin_t = tuple(origin)

            def cast(start_t, force_all=False, _dir_t=dir_t, _ray=ray, _paths=paths, _ns=ns_prefix):
                if force_all:
                    need_all = True
                    hit_val = {"hit": False}
                else:
                    # Fast path: try C++ raycast_closest first; only fall back to raycast_all
                    # when the closest hit is outside this env namespace or inside exclude_entities.
                    hit_val = query.raycast_closest(start_t, _dir_t, _ray.distance_m)
                    need_all = False
                    if hit_val.get("hit") and (_paths or _ns is not None):
                        c0 = str(hit_val.get("collision", ""))
                        owned0 = _ns is None or c0.startswith(_ns)
                        excluded0 = bool(
                            _paths and any(c0 == p or c0.startswith(pp) for p, pp in _paths)
                        )
                        need_all = not owned0 or excluded0
                if need_all:
                    hits = []

                    def report(item, _ns=_ns, _paths=_paths, _hits=hits):
                        collision_path = str(item.collision)
                        if (_ns is None or collision_path.startswith(_ns)) and (
                            not _paths
                            or not any(
                                collision_path == p or collision_path.startswith(pp)
                                for p, pp in _paths
                            )
                        ):
                            _hits.append(
                                {
                                    "collision": collision_path,
                                    "distance": float(item.distance),
                                    "position": (
                                        item.position.x,
                                        item.position.y,
                                        item.position.z,
                                    ),
                                }
                            )
                        return True

                    query.raycast_all(start_t, _dir_t, _ray.distance_m, report)
                    hit_val = min(hits, key=lambda h: h["distance"]) if hits else {"hit": False}
                    if hits:
                        hit_val["hit"] = True
                return hit_val

            hit = cast(origin_t, force_all=origin_in_excluded)
            has_hit = bool(hit.get("hit"))
            collision = str(hit.get("collision", "")) if has_hit else ""
            entity_id, part_id = "", ""
            if collision:
                for p, pp, name, plen in entries:
                    if collision == p or collision.startswith(pp):
                        entity_id = name
                        tail = collision[plen:].strip("/")
                        part_id = tail.split("/", 1)[0] if tail else ""
                        break
            result[ray.ray_id] = {
                "hit": has_hit,
                "collision_path": collision,
                "entity_id": entity_id,
                "part_id": part_id,
                "position": list(hit["position"])
                if has_hit
                else [origin_t[i] + dir_t[i] * ray.distance_m for i in range(3)],
                "origin": list(origin_t),
                "distance_m": float(hit["distance"]) if has_hit else ray.distance_m,
            }
            if ray.footprint_targets:
                from rbench.env.scene.ray_footprint import witness_origins

                # Only identity evidence crosses the state/localization boundary.
                # Each witness casts independently: a partially covered center
                # ray must not truncate the whole finite-width stream.
                wetted = []
                for name in ray.footprint_targets:
                    if entities is None or name not in entities:
                        raise ValueError("ray footprint requires current target geometry")
                    target_path = self.objects[name].prim_path
                    target_prefix = target_path + "/"
                    for start in witness_origins(
                        origin_t, ray.footprint_half_size_m, ray.distance_m, entities[name]
                    ):
                        witness = cast(tuple(start))
                        path = str(witness.get("collision", "")) if witness.get("hit") else ""
                        if path == target_path or path.startswith(target_prefix):
                            wetted.append(name)
                            break
                result[ray.ray_id]["footprint_entities"] = wetted
        if cur_j is not None and cur_dyn is not None:
            self._ray_scene_snap = (
                cur_j,
                cur_dyn,
                {
                    k: {
                        **v,
                        "position": tuple(v["position"]),
                        "origin": tuple(v["origin"]),
                        **(
                            {"footprint_entities": tuple(v["footprint_entities"])}
                            if "footprint_entities" in v
                            else {}
                        ),
                    }
                    for k, v in result.items()
                },
            )
        return result

    def close(self):
        self._ray_scene_snap = None
        self._physx_mod = None
        self._physx_query = None
        if self.connections is not None:
            self.connections.close()
            self.connections = None
        if self.contact_pairs is not None:
            self.contact_pairs.close()
            self.contact_pairs = None
        for obj in self.objects.values():
            obj.close()
        self.objects.clear()
        self.devices.clear()
        self.grasp_entities.clear()


def resolve_scene_assets(config, *, sources=None):
    from omegaconf import OmegaConf

    from rbench.utils.config import read_document

    result = copy.deepcopy(config)
    result.entities = [
        expand_entity(
            OmegaConf.to_container(entity, resolve=True),
            Path.cwd() / "scene.yaml",
            read_document,
            sources,
        )
        for entity in result.entities
    ]
    result.workcell = resolve_workcell_profile(Path(result.workcell_path), read_document, sources)
    from rbench.env.scene.room_backgrounds import resolve_room

    result.room = resolve_room(result, read_document, sources)
    return result


def load_workcell(
    stage, profile, *, conveyor=False, conveyor_width_m=None, prim_path="/World/Workcell"
):
    """Reference one of the two pre-authored workcell scenes."""
    from rbench.env.scene.assets import bind_reference, tighten_default_contact_offsets

    folder = (
        Path(profile["asset_library"]) / "scenes/warehouse" / ("conveyor" if conveyor else "closed")
    )
    if profile.get("usd_scene"):
        folder = Path(profile["asset_library"]) / profile["usd_scene"]
    meta = json.loads((folder / "asset.json").read_text(encoding="utf-8"))
    bind_reference(stage, prim_path, folder / meta["usd"], meta["source_prim"])
    tighten_default_contact_offsets(stage.GetPrimAtPath(prim_path), target_offset=0.002)

    def remap(value):
        if isinstance(value, str):
            return value.replace("/World/Workcell", prim_path, 1)
        if isinstance(value, dict):
            return {key: remap(item) for key, item in value.items()}
        if isinstance(value, list):
            return [remap(item) for item in value]
        return value

    bindings = remap(meta["bindings"])
    if conveyor_width_m is not None:
        from pxr import Gf, Usd, UsdGeom

        if not conveyor or not isfinite(conveyor_width_m) or conveyor_width_m <= 0:
            raise ValueError("conveyor width requires a conveyor and a positive finite width")
        role = bindings["roles"]["conveyor"]
        surface = stage.GetPrimAtPath(role["transport_surface"])
        cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_])
        width = cache.ComputeWorldBound(surface).ComputeAlignedRange().GetSize()[0]
        if not isfinite(width) or width <= 0:
            raise ValueError("conveyor transport surface must have a positive X extent")
        if not math.isclose(width, conveyor_width_m, abs_tol=1e-7):
            root = UsdGeom.Xformable(stage.GetPrimAtPath(role["bodies"]["root"]))
            root.AddScaleOp(opSuffix="rbench_width").Set(Gf.Vec3f(conveyor_width_m / width, 1, 1))
    return {**bindings, "kind": "usd", "profile": profile}


def resolve_workcell_profile(path, read, sources):
    path = Path(path)
    profile = copy.deepcopy(read(path, sources))
    root = os.environ.get("RBENCH_WORKCELL_LIBRARY", path.parent / profile["asset_library"])
    profile["asset_library"] = str(Path(root).resolve())
    return profile


def sample_background(rendering, *, rng=None):
    """Choose an HDR from the background directory, with a fixed configured intensity."""
    settings = rendering.get("background") or {}
    texture = Path(rendering["hdr"])
    if settings.get("texture"):
        texture = Path(settings["texture"])
    elif settings.get("random", False):
        directory = Path(settings["directory"])
        choices = sorted(
            path
            for path in directory.rglob("*")
            if path.is_file() and path.suffix.lower() == ".hdr"
        )
        if choices:
            texture = rng.choice(choices)
    intensity = float(settings.get("intensity", 1000))
    if not math.isfinite(intensity) or intensity < 0:
        raise ValueError("background intensity must be finite and nonnegative")
    return {"texture": str(texture.resolve()), "intensity": intensity}


def background_report(stage):
    from pxr import UsdLux

    light = UsdLux.DomeLight.Get(stage, "/World/EnvironmentLight")
    return {
        "mode": "hdr",
        "type": "UsdLux.DomeLight",
        "scope": "shared",
        "prim_path": "/World/EnvironmentLight",
        "texture": light.GetTextureFileAttr().Get().path,
        "intensity": light.GetIntensityAttr().Get(),
    }


def configure_background(stage, rendering):
    """Apply one shared DomeLight; surface randomization never changes this light."""
    from pxr import Gf, Sdf, UsdGeom, UsdLux

    settings = sample_background(rendering)
    light = UsdLux.DomeLight.Define(stage, "/World/EnvironmentLight")
    light.GetPrim().SetActive(True)
    light.CreateTextureFileAttr(Sdf.AssetPath(settings["texture"]))
    light.CreateIntensityAttr(settings["intensity"])
    UsdGeom.Xformable(light).MakeMatrixXform().Set(Gf.Matrix4d(1))
    links = UsdLux.LightAPI(light.GetPrim()).GetLightLinkCollectionAPI()
    links.CreateIncludeRootAttr(True)
    links.CreateIncludesRel().ClearTargets(True)
    links.CreateExcludesRel().ClearTargets(True)
    return background_report(stage)


def configure_lighting(
    stage,
    *,
    hdr_path,
    intensity_scale=1.0,
    fill_lights=(),
    light_scales=None,
    namespace=None,
    background=None,
):
    """Set the shared HDR and each environment's own fill lights."""
    from pxr import Gf, Sdf, UsdGeom, UsdLux

    if not math.isfinite(intensity_scale) or intensity_scale <= 0:
        raise ValueError("intensity_scale must be positive and finite")
    fill_scales = [1.0] * len(fill_lights)
    if light_scales is not None:
        fill_scales = list(light_scales["fill"])
        if len(fill_scales) != len(fill_lights) or any(
            not math.isfinite(v) or v <= 0 for v in fill_scales
        ):
            raise ValueError("per-light scales require positive finite values for all lights")
    for prim in list(stage.Traverse()):
        if (
            str(prim.GetPath()) != "/World/EnvironmentLight"
            and UsdLux.LightAPI(prim)
            and (namespace is None or prim.GetPath().HasPrefix(namespace))
        ):
            prim.SetActive(False)
    if namespace is None or not UsdLux.DomeLight.Get(stage, "/World/EnvironmentLight"):
        configure_background(stage, {"hdr": hdr_path, "background": background or {}})
    report = background_report(stage)
    root = namespace or "/World"
    lights = []
    if fill_lights:
        report["fill_lights"] = []
    for index, fill_light in enumerate(fill_lights):
        rect = UsdLux.RectLight.Define(stage, f"{root}/FillLight{index}")
        rect.GetPrim().SetActive(True)
        lights.append(rect.GetPrim())
        rect.GetIntensityAttr().Set(fill_light["intensity"] * intensity_scale * fill_scales[index])
        rect.GetExposureAttr().Set(fill_light["exposure"])
        rect.GetWidthAttr().Set(fill_light["width_m"])
        rect.GetHeightAttr().Set(fill_light["height_m"])
        q = fill_light["orientation_wxyz"]
        pose = Gf.Matrix4d().SetRotate(Gf.Quatd(q[0], Gf.Vec3d(*q[1:])))
        position = list(fill_light["position_m"])
        pose.SetTranslateOnly(Gf.Vec3d(*position))
        UsdGeom.Xformable(rect).MakeMatrixXform().Set(pose)
        report["fill_lights"].append(
            {
                "type": "UsdLux.RectLight",
                "intensity": rect.GetIntensityAttr().Get(),
                "exposure": rect.GetExposureAttr().Get(),
                "width_m": rect.GetWidthAttr().Get(),
                "height_m": rect.GetHeightAttr().Get(),
                "position_m": position,
                "orientation_wxyz": list(q),
            }
        )
    if namespace is not None:
        for prim in lights:
            links = UsdLux.LightAPI(prim).GetLightLinkCollectionAPI()
            links.CreateIncludeRootAttr(False)
            links.CreateIncludesRel().SetTargets([Sdf.Path(namespace)])
    return report


@lru_cache(maxsize=8)
def _read_material_candidates(path, modified_ns, size):
    """Reuse material candidates until their file timestamp or size changes."""
    catalog = json.loads(path.read_text(encoding="utf-8"))
    return (path.parent / catalog["resource_root"]).resolve(), catalog


def load_material_candidates(settings):
    """Read candidate pools and MDL bindings without scanning their resource files."""
    path = Path(settings["candidates"]).absolute()
    stat = path.stat()
    return _read_material_candidates(path, stat.st_mtime_ns, stat.st_size)


def sample_appearance(settings, seed, *, rng):
    """Sample surfaces in order, optionally using an independent seeded generator."""
    if not settings or not settings["enabled"]:
        return {"enabled": False}
    if settings.get("independent_rng", False):
        rng = Random(f"{seed}:appearance")
    root, catalog = load_material_candidates(settings)
    selected = {
        role: rng.choice(catalog["pools"][role])
        for role in settings.get("surfaces", ("table", "wall", "floor"))
    }
    # Separate seeded draws keep unrelated surface choices stable when a pool is restricted.
    for role, candidates in (settings.get("pools") or {}).items():
        if role not in selected:
            continue
        if not candidates or any(item not in catalog["pools"][role] for item in candidates):
            raise ValueError(f"Invalid appearance pool for surface: {role}")
        selected[role] = Random(f"{seed}:{role}").choice(list(candidates))
    result = {"enabled": True, "seed": seed, "surfaces": selected}
    return result


class _AppearanceEdits:
    """Restore the edit target's opinions without authoring over inherited values."""

    def __init__(self, stage):
        from pxr import Sdf

        self._sdf = Sdf
        self.stage = stage
        self.edit_target = stage.GetEditTarget()
        self.layer = self.edit_target.GetLayer()
        self.saved = self._sdf.Layer.CreateAnonymous("original-appearance.usda")
        self.properties = {}
        self.prim_fields = {}
        self.prims = {}
        self.new_ancestors = set()

    def _path(self, path):
        return self.edit_target.MapToSpecPath(self._sdf.Path(path))

    def _remember_parents(self, path):
        for parent in path.GetPrimPath().GetPrefixes():
            if parent != self._sdf.Path.absoluteRootPath and not self.layer.GetPrimAtPath(parent):
                self.new_ancestors.add(parent)

    def capture_properties(self, prim, names):
        for name in names:
            path = self._path(prim.GetPath().AppendProperty(name))
            if path in self.properties:
                continue
            self._remember_parents(path)
            present = self.layer.GetPropertyAtPath(path) is not None
            self.properties[path] = present
            if present:
                self._sdf.CreatePrimInLayer(self.saved, path.GetPrimPath())
                if not self._sdf.CopySpec(self.layer, path, self.saved, path):
                    raise RuntimeError(f"Could not copy appearance opinion: {path}")

    def capture_fields(self, prim, names=("apiSchemas",)):
        path = self._path(prim.GetPath())
        self._remember_parents(path)
        spec = self.layer.GetPrimAtPath(path)
        for name in names:
            key = (path, name)
            if key not in self.prim_fields:
                present = bool(spec and spec.HasInfo(name))
                self.prim_fields[key] = (present, spec.GetInfo(name) if present else None)

    def capture_prim(self, path):
        path = self._path(path)
        if path in self.prims:
            return
        self._remember_parents(path)
        present = self.layer.GetPrimAtPath(path) is not None
        self.prims[path] = present
        if present:
            self._sdf.CreatePrimInLayer(self.saved, path.GetParentPath())
            if not self._sdf.CopySpec(self.layer, path, self.saved, path):
                raise RuntimeError(f"Could not copy appearance opinion: {path}")

    def _remove(self, path):
        if self.layer.GetObjectAtPath(path):
            edit = self._sdf.BatchNamespaceEdit()
            edit.Add(path, self._sdf.Path.emptyPath)
            if not self.layer.Apply(edit):
                raise RuntimeError(f"Could not remove appearance opinion: {path}")

    def restore(self):
        with self._sdf.ChangeBlock():
            for path, present in self.properties.items():
                self._remove(path)
                if present:
                    self._sdf.CreatePrimInLayer(self.layer, path.GetPrimPath())
                    if not self._sdf.CopySpec(self.saved, path, self.layer, path):
                        raise RuntimeError(f"Could not copy appearance opinion: {path}")
            for (path, name), (present, value) in self.prim_fields.items():
                spec = self.layer.GetPrimAtPath(path)
                if present:
                    if spec is None:
                        spec = self._sdf.CreatePrimInLayer(self.layer, path)
                    spec.SetInfo(name, value)
                elif spec and spec.HasInfo(name):
                    spec.ClearInfo(name)
            for path, present in sorted(
                self.prims.items(), key=lambda item: -item[0].pathElementCount
            ):
                self._remove(path)
                if present:
                    self._sdf.CreatePrimInLayer(self.layer, path.GetParentPath())
                    if not self._sdf.CopySpec(self.saved, path, self.layer, path):
                        raise RuntimeError(f"Could not copy appearance opinion: {path}")
            for path in sorted(self.new_ancestors, key=lambda p: -p.pathElementCount):
                spec = self.layer.GetPrimAtPath(path)
                if spec:
                    self.layer.ScheduleRemoveIfInert(spec)


def _metric_box_uv(prim, *, repeat_m=1.0):
    """Return face-varying UVs with one repeat per repeat_m for a box-like mesh.

    Projection follows the mesh's local axes and honours inherited axis scale.
    It does not modify geometry or stage state. Adjacent principal faces use
    separate box-projection charts; curved bevels can retain chart seams.
    """
    import numpy as np
    from pxr import Gf, UsdGeom, Vt

    if not np.isfinite(repeat_m) or repeat_m <= 0:
        raise ValueError("Texture repeat must be a finite positive length")
    mesh = UsdGeom.Mesh(prim)
    points = np.asarray(mesh.GetPointsAttr().Get(), dtype=np.float64)
    counts = np.asarray(mesh.GetFaceVertexCountsAttr().Get(), dtype=np.int64)
    indices = np.asarray(mesh.GetFaceVertexIndicesAttr().Get(), dtype=np.int64)
    if np.any(counts < 3):
        raise ValueError("Box UV projection requires polygon faces")
    transform = UsdGeom.XformCache().GetLocalToWorldTransform(prim)
    scale = np.abs(np.asarray(Gf.Transform(transform).GetScale()))
    metric = points * scale
    corners = metric[indices]
    starts = np.r_[0, np.cumsum(counts)[:-1]]
    normals = np.cross(corners[starts + 1] - corners[starts], corners[starts + 2] - corners[starts])
    axes = np.argmax(np.abs(normals), axis=1)
    uv = np.empty((len(indices), 2), dtype=np.float64)
    # Project X-normal faces to Y/Z, Y-normal faces to X/Z, Z-normal to X/Y.
    for normal_axis, texture_axes in enumerate(((1, 2), (0, 2), (0, 1))):
        selected = np.repeat(axes == normal_axis, counts)
        uv[selected] = corners[selected][:, texture_axes]
    uv /= repeat_m
    return Vt.Vec2fArray.FromNumpy(uv.astype(np.float32))


def _use_surface_uv(shader):
    """Use prepared surface UVs for MDL materials exposing OmniUber's UV mode."""
    from pxr import Sdf

    node = shader.GetShaderNodeForSourceType("mdl")
    if not node:
        return ()
    changed = []
    # Isaac Sim's OmniSdr retains the legacy input-name API.
    names = getattr(node, "GetInputNames", None) or node.GetShaderInputNames
    for name in names():
        if name.startswith("uvs_mode_") and name[len("uvs_mode_") :].isdigit():
            parameter = node.GetShaderInput(name)
            if parameter.GetTypeAsSdfType()[0] != Sdf.ValueTypeNames.Int:
                raise TypeError(f"Unsupported MDL UV selector: {name}")
            # OmniUber_Automotive.uvs_mode.texture_coord_0.
            shader.CreateInput(name, Sdf.ValueTypeNames.Int).Set(0)
            changed.append(name)
    return tuple(changed)


class SceneAppearance:
    def __init__(self, stage, settings, *, namespace=None, output_dir):
        self.stage, self.settings = stage, settings
        self.namespace = namespace or "/World"
        self.output_dir = Path(output_dir)
        self.targets = None
        self.originals = {}
        self.edits = None
        self.projected_roles = set()
        self.prepared_roles = set()
        self.materials = {}
        self.report = None
        self.selection = None

    def _find_targets(self, catalog):
        from pxr import Sdf, UsdGeom

        bindings = {**catalog["targets"], **self.settings.get("targets", {})}
        targets = {role: [] for role in bindings}
        self.edits = _AppearanceEdits(self.stage)
        self.projected_roles = set()
        for prim in self.stage.Traverse():
            path = str(prim.GetPath())
            if not prim.GetPath().HasPrefix(Sdf.Path(self.namespace)) or not prim.IsA(
                UsdGeom.Gprim
            ):
                continue
            for role, suffixes in bindings.items():
                if any(path.endswith(suffix) for suffix in suffixes):
                    targets[role].append(prim)

        return targets

    def _prepare_targets(self, role):
        from pxr import Sdf, UsdGeom, UsdShade

        from rbench.env.scene.room_backgrounds import _prepare_wall_surfaces

        if role in self.prepared_roles:
            return
        uv_properties = ("primvars:st", "primvars:st:indices")
        projection = self.settings.get(role + "_projection")
        if role == "table" and projection:
            for prim in self.targets[role]:
                self.edits.capture_properties(prim, uv_properties)
                coordinates = _metric_box_uv(prim, repeat_m=float(projection["texture_repeat_m"]))
                uv = UsdGeom.PrimvarsAPI(prim).CreatePrimvar(
                    "st", Sdf.ValueTypeNames.TexCoord2fArray, "faceVarying"
                )
                uv.Set(coordinates)
                uv.BlockIndices()
            self.projected_roles.add(role)
        elif role == "wall" and projection:
            for prim in self.targets[role]:
                self.edits.capture_properties(
                    prim, (*uv_properties, "subsetFamily:materialBind:familyType")
                )
                self.edits.capture_fields(prim)
                self.edits.capture_prim(prim.GetPath().AppendChild("WallFinish"))
            rows = _prepare_wall_surfaces(self.stage, self.targets[role], projection)
            self.targets[role] = [self.stage.GetPrimAtPath(row["subset"]) for row in rows]
            self.projected_roles.add(role)
        for target in self.targets[role]:
            self.edits.capture_properties(target, ("material:binding", "material:binding:physics"))
            self.edits.capture_fields(target)
            api = UsdShade.MaterialBindingAPI(target)
            self.originals[str(target.GetPath())] = api.ComputeBoundMaterial("physics")[0]
        self.prepared_roles.add(role)

    def _material(self, name, root, catalog, *, projected=False):
        from pxr import Sdf, UsdShade

        key = (name, projected)
        if key not in self.materials:
            row = catalog["materials"][name]
            suffix = "_projected" if projected else ""
            path = f"{self.namespace}/Appearance/Materials/{name}{suffix}"
            material = UsdShade.Material.Define(self.stage, path)
            shader = UsdShade.Shader.Define(self.stage, path + "/Shader")
            shader.CreateImplementationSourceAttr().Set("sourceAsset")
            shader.SetSourceAsset(Sdf.AssetPath(str((root / row["mdl"]).resolve())), "mdl")
            shader.SetSourceAssetSubIdentifier(row["name"], "mdl")
            if projected:
                _use_surface_uv(shader)
            shader.CreateOutput("out", Sdf.ValueTypeNames.Token)
            material.CreateSurfaceOutput("mdl").ConnectToSource(shader.ConnectableAPI(), "out")
            self.materials[key] = material
        return self.materials[key]

    def _render_roots(self):
        """Authored appearance opinions needed by the independent visual stage."""
        paths = {f"{self.namespace}/Appearance"} if self.materials else set()
        for targets in (self.targets or {}).values():
            paths.update(str(prim.GetPath()) for prim in targets)
        if self.edits is not None:
            paths.update(str(path.GetPrimPath()) for path in self.edits.properties)
            paths.update(str(path) for path, _ in self.edits.prim_fields)
            paths.update(str(path) for path in self.edits.prims)
        return paths

    def _restore_surfaces(self):
        if self.edits is not None:
            self.edits.restore()
        self.edits = None
        self.targets = None
        self.originals = {}
        self.projected_roles = set()
        self.prepared_roles = set()

    def apply(self, selection):
        from pxr import UsdShade

        report = (
            OmegaConf.to_container(selection, resolve=True)
            if OmegaConf.is_config(selection)
            else selection
        )
        if report == self.selection:
            return self.report
        selection = report
        if report["enabled"]:
            root, catalog = load_material_candidates(self.settings)
            if self.targets is None:
                self.targets = self._find_targets(catalog)
            surfaces = {}
            for role, name in report["surfaces"].items():
                self._prepare_targets(role)
                material = self._material(
                    name, root, catalog, projected=role in self.projected_roles
                )
                for prim in self.targets[role]:
                    api = UsdShade.MaterialBindingAPI.Apply(prim)
                    physics = self.originals[str(prim.GetPath())]
                    # RTX uses allPurpose. Pin its original physics fallback before replacing it.
                    if physics:
                        api.Bind(physics, UsdShade.Tokens.weakerThanDescendants, "physics")
                    api.Bind(material, UsdShade.Tokens.strongerThanDescendants)
                row = catalog["materials"][name]
                surfaces[role] = {
                    "id": name,
                    "name": row["name"],
                    "mdl": str((root / row["mdl"]).resolve()),
                    "prims": [str(prim.GetPath()) for prim in self.targets[role]],
                }
            report = {**report, "surfaces": surfaces, "source": catalog["source"]}
        else:
            self._restore_surfaces()
        self.report = report
        self.selection = selection
        self.output_dir.mkdir(parents=True, exist_ok=True)
        (self.output_dir / "appearance.json").write_text(
            json.dumps(report, indent=2), encoding="utf-8"
        )
        return report
