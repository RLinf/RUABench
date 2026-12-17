import math
from contextlib import contextmanager
from dataclasses import replace
from math import isfinite
from types import MappingProxyType

from omegaconf import OmegaConf

from ruabench.core import fast_flags
from ruabench.env.scene.appearance import SceneAppearance as SceneAppearance
from ruabench.env.scene.appearance import background_report as background_report
from ruabench.env.scene.appearance import configure_background as configure_background
from ruabench.env.scene.appearance import configure_lighting as configure_lighting
from ruabench.env.scene.appearance import (
    load_material_candidates as load_material_candidates,
)
from ruabench.env.scene.appearance import sample_appearance as sample_appearance
from ruabench.env.scene.appearance import sample_background as sample_background
from ruabench.env.scene.assets import UsdAssetLoader
from ruabench.env.scene.assets import expand_entity as expand_entity
from ruabench.env.scene.objects import (
    ObjectFactory,
    apply_cpu_wrench_fast,
    cpu_substeps,
    translate_entity_state,
)
from ruabench.env.scene.objects import (
    SceneObject as SceneObject,
)
from ruabench.env.scene.objects.mechanisms import Conveyor
from ruabench.env.scene.physics.contacts import (
    ContactPairs,
    is_contact_grasped,
)
from ruabench.env.scene.physics.contacts import (
    contact_source as contact_source,
)
from ruabench.env.scene.physics.contacts import (
    merge_hand_contacts as merge_hand_contacts,
)
from ruabench.env.scene.scene_types import (
    BodyReleaseCommand,
    BodyWrenchCommand,
    ConveyorStockCommand,
    DeviceCommand,
    JointAngleCommand,
    JointPositionCommand,
    JointTargetsCommand,
    JointVelocityCommand,
    PartCollisionCommand,
    ReleaseConnectionCommand,
    VisualCommand,
)
from ruabench.env.scene.state import SceneStateReads
from ruabench.env.scene.state import contact_forces_by_robot as contact_forces_by_robot
from ruabench.env.scene.workcell import load_workcell as load_workcell
from ruabench.env.scene.workcell import resolve_scene_assets as resolve_scene_assets
from ruabench.env.scene.workcell import (
    resolve_workcell_profile as resolve_workcell_profile,
)


@contextmanager
def paused_conveyors(scenes):
    """Pause authored belts during initialization and restore their reset speeds."""
    from ruabench.env.scene.objects.mechanisms import Conveyor

    saved = []
    try:
        for scene in scenes:
            for device in getattr(scene, "devices", {}).values():
                if isinstance(device, Conveyor):
                    saved.append((device, device.speed_m_s))
                    device.set_speed(0.0)
        yield
    finally:
        for device, speed in saved:
            device.set_speed(speed)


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
        conveyors = [
            entity
            for entity in spec.entities
            if entity.role == "conveyor" and entity.parameters.get("reuse_prim", True)
        ]
        report = load_workcell(
            sim.stage,
            OmegaConf.to_container(self.config.workcell, resolve=True),
            conveyor=bool(conveyors),
            conveyor_width_m=self.config.get("conveyor_width_m"),
            prim_path=workcell_path,
        )
        self.data.update(report)
        if self.config.get("disable_workcell_decor_colliders", False):
            from pxr import Usd, UsdPhysics

            wc_prim = sim.stage.GetPrimAtPath(workcell_path)
            keep_tokens = (
                "table_slab",
                "tablesupport",
                "table_support",
                "conveyor",
                "robot_pedestal",
            )
            if wc_prim and wc_prim.IsValid():
                for p in Usd.PrimRange(wc_prim):
                    if p.HasAPI(UsdPhysics.CollisionAPI):
                        low = str(p.GetPath()).lower()
                        if not any(tok in low for tok in keep_tokens):
                            UsdPhysics.CollisionAPI(p).CreateCollisionEnabledAttr().Set(False)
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
            from ruabench.env.scene.backgrounds import load_room

            self.data["room"] = load_room(
                sim.stage,
                OmegaConf.to_container(room, resolve=True),
                workcell_path=workcell_path,
                room_path=root + "/RoomBackground",
                imports=self.data.get("imports", ()),
                conveyor=bool(conveyors) or "conveyor" in report.get("roles", {}),
            )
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

    def load_imports(self, spec, sim, *, declarations=None):
        """Reference this environment's selected assets using local instance positions."""
        namespace = getattr(self, "namespace", None)
        loaded = []
        items = self.config.imports if declarations is None else declarations
        for declaration in items:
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
            room_shell = declaration.pop("room_shell", False)
            imported = UsdAssetLoader(sim.stage).load(path, target, **declaration)
            if room_shell:
                imported["room_shell"] = True
            loaded.append(imported)
        if declarations is not None:
            loaded = [*self.data.get("imports", ()), *loaded]
        if loaded or "imports" in self.data:
            self.data["imports"] = loaded
        if any(item.get("room_shell") for item in loaded):
            from ruabench.env.scene.backgrounds import normalize_room_imports

            normalize_room_imports(
                sim.stage,
                scene_prim_path("/World/Workcell", namespace),
                loaded,
                replacing_room=bool(self.config.get("room")),
            )
        return self


class ResetContext:
    def __init__(self, scene):
        self.entity_specs = MappingProxyType(scene.entity_specs)
        self.set_initial_pose = scene.set_initial_pose
        self.get = scene.get
        self.select = scene.select
        self.reset_connections = scene.reset_connections
        self.set_state_reader = scene.set_state_reader


class SceneManager(SceneStateReads):
    def __init__(self, config, *, contact_enabled=False):
        self.config = config
        self.contact_enabled = contact_enabled
        self.loader = SceneLoader(config)
        self.objects = {}
        self.devices = {}
        self.entity_specs = {}
        self.rays = ()
        self.connections = None
        self.hinge_connections = None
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
            if not prim.IsValid():
                continue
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

    @staticmethod
    def _finger_contact_filters(grasp_paths, arm_paths):
        """Keep the selected grasp fingers first, then index the other measured fingers."""
        filters = list(grasp_paths)
        for fingers in arm_paths.values():
            for path in fingers:
                if path not in filters:
                    filters.append(path)
        indices = {
            arm: tuple(filters.index(path) for path in fingers)
            for arm, fingers in arm_paths.items()
        }
        return tuple(filters), indices

    def build_entities(
        self,
        contact_paths=(),
        robot_contact_paths=(),
        *,
        arm_contact_paths=None,
        arm_body_paths=None,
        bind_existing=False,
        offset=(0, 0, 0),
    ):
        self.robot_contact_paths_by_id = {
            name: {"finger": paths, "body": (arm_body_paths or {}).get(name, ())}
            for name, paths in (arm_contact_paths or {}).items()
            if arm_body_paths is not None
        }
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
            arm_id = entity.parameters.get("grasp_arm_id")
            if arm_id is not None:
                if arm_id not in (arm_contact_paths or {}):
                    raise ValueError(f"unknown grasp_arm_id: {arm_id}")
                factory.contact_paths = (
                    tuple(arm_contact_paths[arm_id]) if self.contact_enabled else ()
                )
            elif (
                self.robot_contact_paths_by_id and entity.role == "movable" and self.contact_enabled
            ):
                factory.contact_paths = tuple(
                    path for paths in arm_contact_paths.values() for path in paths
                )
            else:
                factory.contact_paths = tuple(contact_paths) if self.contact_enabled else ()
            handoff_arms = entity.parameters.get("grasp_arm_ids", ())
            handoff_indices = {}
            if self.contact_enabled and handoff_arms:
                paths = list(factory.contact_paths)
                for handoff_arm in handoff_arms:
                    fingers = tuple((arm_contact_paths or {})[handoff_arm])
                    for path in fingers:
                        if path not in paths:
                            paths.append(path)
                    handoff_indices[handoff_arm] = tuple(paths.index(path) for path in fingers)
                factory.contact_paths = tuple(paths)
            arm_indices = {}
            if self.contact_enabled and entity.parameters.get("measure_all_arm_contacts"):
                factory.contact_paths, arm_indices = self._finger_contact_filters(
                    factory.contact_paths, arm_contact_paths or {}
                )
            self.objects[name] = (
                factory.load(entity, bind_existing=bind_existing, offset=offset)
                if bind_existing
                else factory.load(entity)
            )
            self.objects[name].defer_visual_usd = self.defer_visual_usd
            if handoff_indices:
                self.objects[name].grasp_arm_filter_indices = handoff_indices
            if arm_indices:
                self.objects[name].arm_contact_indices = arm_indices
            if entity.role == "conveyor":
                self.devices[name] = Conveyor(
                    self.sim.stage,
                    self.objects[name].prim_path,
                    speed_m_s=entity.parameters.get("speed_m_s", 0.0),
                    direction=entity.parameters.get("direction", (0, 1, 0)),
                    contact_geometry=entity.parameters.get("contact_geometry", "authored"),
                )
        from pxr import UsdPhysics

        from ruabench.env.scene.objects.mechanisms import Hinge

        for obj in self.objects.values():
            parent = obj.spec.parameters.get("hinge_parent")
            if parent is not None:
                if not isinstance(obj, Hinge) or parent not in self.objects:
                    raise ValueError("hinge_parent requires a hinge and a declared parent")
                obj.bind_parent(self.objects[parent])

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
        from ruabench.env.scene.objects.mechanisms import HingeConnections, ReleasableConnections

        self.connections = ReleasableConnections(
            self.sim.stage, self.objects, bind_existing=bind_existing
        )
        if any(obj.spec.parameters.get("hinge_connections") for obj in self.objects.values()):
            self.hinge_connections = HingeConnections(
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

            def _read_substep_motion(name, dt):
                obj = self.objects[name]
                _, _, _, lin, ang = obj.read_substep_kinematics(dt)
                force = obj.read_substep_contact_force()
                grasped = is_contact_grasped(force)
                if not grasped and name in self.grasp_entities:
                    part_force = self.objects[
                        self.grasp_entities[name]
                    ].read_substep_contact_force()
                    grasped = is_contact_grasped(part_force)
                return {"velocity": lin, "angular_velocity": ang, "grasped": grasped}

            self.contact_pairs = ContactPairs(
                self.sim.stage,
                entity_paths=entity_paths,
                movable_paths=entity_paths if track_indirect else None,
                motion_reader=lambda name: self.objects[name].get_state(),
                substep_motion_reader=_read_substep_motion,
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

    def read_substep_state(self, names, dt, sim_time_s, *, joints=(), contacts=False):
        """Read current task predicates without refreshing the full scene snapshot."""
        offset = self.loader.offset
        has_offset = bool(offset[0] or offset[1] or offset[2])
        robot = getattr(self, "_substep_robot_contacts", None)
        entities = None
        if (
            fast_flags.fast_substep_200hz_v2()
            and isinstance(names, (list, tuple))
            and isinstance(joints, (list, tuple))
        ):
            entities = cpu_substeps.batch_substep_entities(
                self, names, joints, dt, robot, offset, has_offset
            )
        if entities is None:
            from ruabench.env.scene.objects.mechanisms import Hinge, Slider
            from ruabench.env.scene.objects.substep import read_live_scene_rows

            fast = fast_flags.fast_substep_200hz()
            rows = (
                read_live_scene_rows(self.objects, names)
                if isinstance(names, (tuple, list))
                else {}
            )
            raw_entities = {}
            for name in names:
                obj = self.objects[name]
                use_fast = (
                    fast
                    and getattr(obj.read_substep_state, "__func__", None)
                    is SceneObject.read_substep_state
                )
                if name in rows:
                    raw_entities[name] = (
                        obj.read_substep_state(dt, robot, kinematics=rows[name], _fast_substep=True)
                        if use_fast
                        else obj.read_substep_state(dt, robot, kinematics=rows[name])
                    )
                else:
                    raw_entities[name] = (
                        obj.read_substep_state(dt, robot, _fast_substep=True)
                        if use_fast
                        else obj.read_substep_state(dt, robot)
                    )
            for name, field in joints:
                obj = self.objects[name]
                if (
                    field == "angle_rad"
                    and name in rows
                    and getattr(obj.read_substep_hinge, "__func__", None)
                    is Hinge.read_substep_hinge
                ):
                    raw_entities[name][field] = obj.read_substep_hinge(dt, kinematics=rows[name])[0]
                elif (
                    field != "angle_rad"
                    and name in raw_entities
                    and isinstance(obj, Slider)
                    and obj.__class__.read_substep_displacement is Slider.read_substep_displacement
                    and "read_substep_displacement" not in obj.__dict__
                ):
                    raw = raw_entities[name]
                    raw[field] = obj.read_substep_displacement(
                        dt, pos=raw["position"], lin=raw["velocity"]
                    )[0]
                else:
                    query = (
                        obj.read_substep_hinge
                        if field == "angle_rad"
                        else obj.read_substep_displacement
                    )
                    raw_entities[name][field] = query(dt)[0]
            if has_offset:
                entities = {
                    name: translate_entity_state(state, offset)
                    for name, state in raw_entities.items()
                }
            else:
                entities = raw_entities
        state = dict(sim_time_s=sim_time_s, entities=entities)
        if contacts and self.contact_pairs is not None:
            from ruabench.core.state import local_prim_path

            ns = self.loader.namespace
            # Still query this step's contacts, including loss, recontact and ordering changes.
            pairs = tuple(tuple(pair) for pair in self.contact_pairs.get_pairs())
            previous = getattr(self, "_substep_pairs", None)
            if previous is None or previous[0] != ns or previous[1] != pairs:
                local = tuple((local_prim_path(a, ns), local_prim_path(b, ns)) for a, b in pairs)
                previous = self._substep_pairs = (ns, pairs, local)
            state["contact_pairs"] = list(previous[2])
            # Match World snapshots: an unconfigured point sensor is distinct
            # from an enabled sensor reporting no contact.
            points = getattr(self.contact_pairs, "points", None)
            if (
                points
                or getattr(self.contact_pairs, "point_pairs", None)
                or getattr(self.contact_pairs, "loaded_point_paths", None)
            ):
                state["contact_points"] = [
                    (
                        local_prim_path(a, ns),
                        local_prim_path(b, ns),
                        tuple(p - d for p, d in zip(point, offset, strict=True))
                        if has_offset
                        else tuple(point),
                        normal,
                    )
                    for a, b, point, normal in (points or ())
                ]
        return state

    def select(self, *, role=None):
        return tuple(obj for obj in self.objects.values() if role is None or obj.spec.role == role)

    def initialize(self, dt):
        self._static_state_pair_tmpl = None
        for obj in self.objects.values():
            obj.reset()
            if obj.body is not None:
                obj.body.update(dt)

        if self.connections is not None:
            self.connections.reset()
        if self.hinge_connections is not None:
            self.hinge_connections.reset()

    def reset_connections(self):
        """Call after all connected entities have restored their initial poses."""
        if self.connections is not None:
            self.connections.reset()
        if self.hinge_connections is not None:
            self.hinge_connections.reset()

    def write_data(self):
        for obj in self.objects.values():
            obj.write_data()

    def update(self, dt, *, advance_process=True):
        for obj in self.objects.values():
            obj.update(dt, advance_process=advance_process)

    def set_initial_pose(self, entity_id, position, orientation=(1, 0, 0, 0)):
        self._static_state_pair_tmpl = None
        self.get(entity_id).set_pose(position, orientation)

    def _validate_body_wrench(self, command):
        obj = self.objects[command.entity_id]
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
        return obj, fn, tn

    def _apply_non_visual_command(self, command):
        if isinstance(command, BodyWrenchCommand):
            self.objects[command.entity_id].apply_wrench(command.force_n, command.torque_nm)
        elif isinstance(command, JointTargetsCommand):
            self.get(command.entity_id).set_targets(command.positions)
        elif isinstance(command, JointAngleCommand):
            self.get(command.entity_id).set_target(command.angle_rad)
        elif isinstance(command, JointPositionCommand):
            self.get(command.entity_id).set_target(command.position_m)
        elif isinstance(command, JointVelocityCommand):
            self.get(command.entity_id).set_velocity(command.velocity_m_s)
        elif isinstance(command, ConveyorStockCommand):
            obj = self.get(command.entity_id)
            position = tuple(x + dx for x, dx in zip(command.position_m, self.loader.offset))
            obj.set_pose(position, command.orientation_wxyz)
            if command.speed_m_s:
                obj.set_velocity((0.0, command.speed_m_s, 0.0))
        elif isinstance(command, BodyReleaseCommand):
            obj = self.get(command.entity_id)
            obj.set_pose(command.position_m)
            obj.set_velocity(command.linear_m_s, command.angular_rad_s)
            obj.projectile_released = True
        elif isinstance(command, ReleaseConnectionCommand):
            self.connections.release(command.entity_id, command.connection_id)
        elif isinstance(command, PartCollisionCommand):
            self.get(command.entity_id).apply_part_collision(command)
            self._ray_scene_snap = None
        else:
            self.devices[command.entity_id].apply(command)

    def apply_devices(self, commands):
        # Materialize tuple subclasses too, so validation and execution see the same commands.
        if not isinstance(commands, tuple) or commands.__class__ is not tuple:
            commands = tuple(commands)
        if not commands:
            return
        if commands[0].__class__ is BodyWrenchCommand and all(
            c.__class__ is BodyWrenchCommand for c in commands
        ):
            targets = [self._validate_body_wrench(command) for command in commands]
            for obj, fn, tn in targets:
                if not apply_cpu_wrench_fast(obj, fn[0], fn[1], fn[2], tn[0], tn[1], tn[2]):
                    obj.apply_wrench(fn, tn)
            return
        for command in commands:
            if isinstance(command, BodyWrenchCommand):
                self._validate_body_wrench(command)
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
            elif isinstance(command, ConveyorStockCommand):
                obj = self.get(command.entity_id)
                if obj.body is None or not obj.spec.parameters.get("conveyor_stock", False):
                    raise ValueError("conveyor transfer requires an enrolled rigid part")
                if not (
                    len(command.position_m) == 3
                    and len(command.orientation_wxyz) == 4
                    and all(isfinite(v) for v in (*command.position_m, *command.orientation_wxyz))
                    and abs(command.position_m[1]) > 1.0
                    and abs(sum(v * v for v in command.orientation_wxyz) - 1.0) < 1e-5
                    and isfinite(command.speed_m_s)
                    and 0 <= command.speed_m_s <= 0.25
                ):
                    raise ValueError(
                        "conveyor transfer requires an off-camera pose and valid speed"
                    )
            elif isinstance(command, BodyReleaseCommand):
                obj = self.get(command.entity_id)
                if obj.body is None or not obj.spec.parameters.get("projectile_reserve", False):
                    raise ValueError("release requires a reserved dynamic projectile")
                if getattr(obj, "projectile_released", False):
                    raise ValueError("a projectile can only be released once per episode")
                for v in (command.position_m, command.linear_m_s, command.angular_rad_s):
                    if len(v) != 3 or not all(isfinite(n) for n in v):
                        raise ValueError("release requires finite xyz vectors")
            elif isinstance(command, ReleaseConnectionCommand):
                self.connections.validate(command.entity_id, command.connection_id)
            elif isinstance(command, PartCollisionCommand):
                self.get(command.entity_id).validate_part_collision(command)
            else:
                raise TypeError("unsupported device command")
        if self.defer_visual_usd:
            for command in commands:
                if isinstance(command, VisualCommand):
                    self.get(command.entity_id)._apply_validated_visual(command)
                else:
                    self._apply_non_visual_command(command)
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
                    if prepared and not obj.defer_visual_usd and block is None:
                        block = Sdf.ChangeBlock()
                        block.__enter__()
                    obj._apply_validated_visual(command)
                    continue
                if block is not None:
                    block.__exit__(None, None, None)
                    block = None
                self._apply_non_visual_command(command)
        finally:
            if block is not None:
                block.__exit__(None, None, None)

    def close(self):
        self._ray_scene_snap = None
        self._physx_mod = None
        self._physx_query = None
        if self.connections is not None:
            self.connections.close()
            self.connections = None
        if self.hinge_connections is not None:
            self.hinge_connections.close()
            self.hinge_connections = None
        if self.contact_pairs is not None:
            self.contact_pairs.close()
            self.contact_pairs = None
        for obj in self.objects.values():
            obj.close()
        self.objects.clear()
        self.devices.clear()
        self.grasp_entities.clear()
