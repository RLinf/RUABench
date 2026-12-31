"""Translate simulation geometry and measured contacts into a planning scene."""

from hashlib import sha256
from itertools import product
from math import isfinite
from pathlib import Path
from time import perf_counter

import numpy as np

from ruabench.core.state import contact_forces_by_arm, grasping_arm_ids
from ruabench.core.types import Pose
from ruabench.env.planner.curobo.geometry import (
    PlanningGeometryCache,
    box_spheres,
    convex_mesh_spheres,
    cube_spheres,
    simplified_convex_spheres,
    swept_mesh,
)


def measured_carried_entities(state, held, contacts, *, recursive=False):
    """Return declared loose cargo with a measured support path to the container.

    The default retains direct-support semantics. Recursion is explicitly opted
    into by containers with nested cargo; it changes planning geometry only.
    """
    candidates = {
        name
        for name, links in contacts
        if "held_object" in links
        and state["entities"].get(name, {}).get("role") == "movable"
        and name != held
    }
    carried, supports = set(), {held}
    while True:
        added = {
            name
            for name in candidates - carried
            if any(
                state["entities"][name].get("support_contact_n", {}).get(root, 0) > 0.01
                for root in supports
            )
        }
        carried.update(added)
        if not recursive or not added:
            return carried
        supports.update(added)


def _baked_convex_cover(prim, owner_path) -> bool | None:
    # Imported assets carry the overlay on the Asset child, while a direct
    # reference can mark the entity above its moving or fixed body.
    while prim:
        if prim.GetCustomDataByKey("ruabench:realtime_collider") is True:
            return prim.GetCustomDataByKey("ruabench:simplified_convex_cover") is True
        if str(prim.GetPath()) == owner_path:
            break
        prim = prim.GetParent()
    return None


class PlanningScene:
    """Export authored colliders, retaining dynamic root transforms and entity identities."""

    def __init__(
        self,
        world,
        output_dir,
        *,
        compact_attachment_cover=False,
        geometry_cache=None,
        robot_id=None,
    ):
        from pxr import Gf, Usd, UsdGeom, UsdPhysics

        self.world, self.Gf = world, Gf
        self.robot = world.robots[robot_id] if robot_id is not None else world.robot
        self.robots = world.robots if robot_id is not None else {self.robot.robot_id: self.robot}
        self.compact_attachment_cover = compact_attachment_cover
        self.parts = []
        self.covers = {}
        self.bounds = {}
        self.collider_meshes = {}
        self.joint_edges = []
        self.support_contacts = {}
        self._contact_top_cache = {}
        self.mounted = {
            name
            for name, obj in world.scene.objects.items()
            if obj.spec.parameters.get("parent_entity") == self.robot.robot_id
        }
        directory = Path(output_dir) / "planning_geometry"
        directory.mkdir(parents=True, exist_ok=True)
        self.geometry_dir = directory
        started = perf_counter()
        geometry_cache = geometry_cache or PlanningGeometryCache(directory)
        self.geometry_cache = geometry_cache
        self._geometry_refs = []
        previous = (geometry_cache.hits, geometry_cache.misses, geometry_cache.exports)
        geometry_s = 0.0
        cache = UsdGeom.XformCache()
        roots = {
            name: obj.prim_path
            + (
                "/fixed"
                if name in self.mounted
                else "/moving"
                if obj.spec.role == "mechanism"
                else ""
            )
            for name, obj in world.scene.objects.items()
        }
        self.other_arm_links = {}
        self._other_arm_link_meta = {}
        self._peer_arms = {}
        for arm_id, arm in getattr(world, "robots", {}).items():
            if arm_id == world.robot.robot_id:
                continue
            self._peer_arms[arm_id] = arm
            gripper_links = set(getattr(arm, "finger_links", ()))
            ee_link = getattr(arm, "ee_link", None)
            if ee_link:
                gripper_links.add(ee_link)
            for index, link in enumerate(arm.articulation.body_names):
                identity = f"robot:{arm_id}/{link}"
                roots[identity] = arm.prim_path + "/" + link
                self.other_arm_links[identity] = (arm, index)
                self._other_arm_link_meta[identity] = (arm_id, link in gripper_links)
        # Contact permissions can apply to a support without also permitting its guards.
        self.part_owners = {}
        collision_groups = {}
        for name, obj in world.scene.objects.items():
            for group, children in obj.spec.parameters.get("planning_collision_groups", {}).items():
                identity = f"{name}/{group}"
                roots[identity] = roots[name]
                self.part_owners[identity] = name
                collision_groups.update(((name, child), identity) for child in children)
        loader = getattr(world.scene, "loader", None)
        policy = getattr(loader, "collider_policy", None)
        realtime = getattr(policy, "uses_realtime_colliders", False)
        namespace = getattr(loader, "namespace", None)
        layout = getattr(loader, "data", {})
        for role, description in layout.get("roles", {}).items():
            body = description.get("bodies", {}).get("root")
            if body and body not in roots.values():
                roots[f"fixture:{role}"] = body
        support_path = (namespace + "/Static" if namespace else "/World") + "/Workcell/TableSupport"
        if (
            world.sim.stage.GetPrimAtPath(support_path).IsValid()
            and support_path not in roots.values()
        ):
            roots["fixture:table_support"] = support_path
        if namespace:
            root = world.sim.stage.GetPrimAtPath(namespace)
            if not root.IsValid():
                raise ValueError(f"planning scene namespace does not exist: {namespace}")
            prims = Usd.PrimRange(root, Usd.TraverseInstanceProxies())
        else:
            prims = Usd.PrimRange.Stage(world.sim.stage, Usd.TraverseInstanceProxies())
        groups = {}
        for prim in prims:
            if prim.IsA(UsdPhysics.Joint):
                joint = UsdPhysics.Joint(prim)
                names = []
                for relation in (joint.GetBody0Rel(), joint.GetBody1Rel()):
                    targets = relation.GetTargets()
                    names.append(
                        next(
                            (
                                name
                                for name, root in roots.items()
                                if targets and str(targets[0]) == root
                            ),
                            None,
                        )
                    )
                if all(names) and names[0] != names[1]:
                    self.joint_edges.append((*names, joint))
                continue
            path = str(prim.GetPath())
            robot_part = any(
                path.startswith(r.prim_path + "/") for r in self.robots.values()
            ) and not any(path.startswith(roots[name] + "/") for name in self.mounted)
            if robot_part:
                continue
            collision_source = prim
            if not collision_source.HasAPI(UsdPhysics.CollisionAPI) and prim.IsA(UsdGeom.Gprim):
                parent = prim.GetParent()
                while parent and parent.IsA(UsdGeom.Xform):
                    if parent.HasAPI(UsdPhysics.CollisionAPI):
                        collision_source = parent
                        break
                    parent = parent.GetParent()
            if not collision_source.HasAPI(UsdPhysics.CollisionAPI):
                continue
            if UsdPhysics.CollisionAPI(collision_source).GetCollisionEnabledAttr().Get() is False:
                continue
            if prim.IsA(UsdGeom.Xform) and any(
                child.IsA(UsdGeom.Gprim)
                for child in Usd.PrimRange(prim, Usd.TraverseInstanceProxies())
            ):
                # Imported robot meshes may inherit collision from a grouping Xform.
                # Export the geometric descendants, never the empty transform node.
                continue
            name = next(
                (n for n, p in roots.items() if path == p or path.startswith(p + "/")),
                "environment",
            )
            # Authored part names can own a subtree of collision meshes.
            owner = name
            child = prim
            while child and str(child.GetPath()) != roots.get(owner):
                group = collision_groups.get((owner, child.GetName()))
                if group:
                    name = group
                    break
                child = child.GetParent()
            root_path = roots.get(name, path)
            root = world.sim.stage.GetPrimAtPath(root_path)
            transform = cache.GetLocalToWorldTransform(prim)
            root_transform = cache.GetLocalToWorldTransform(root)
            root_pose = self._pose(root_transform)
            rigid = Gf.Transform()
            rigid.SetTranslation(Gf.Vec3d(*root_pose.position_m))
            rigid.SetRotation(
                Gf.Rotation(
                    Gf.Quatd(
                        root_pose.orientation_wxyz[0], Gf.Vec3d(*root_pose.orientation_wxyz[1:])
                    )
                )
            )
            # Preserve authored root scale in mesh vertices, not in a rigid pose.
            relative = transform * rigid.GetMatrix().GetInverse()
            geometry_started = perf_counter()
            owner = self.part_owners.get(name, name)
            obj = world.scene.objects.get(owner)
            parameters = obj.spec.parameters if obj is not None else {}
            thin_radius = parameters.get("thin_attachment_radius_m", 0.006)
            collider = str(prim.GetPath().MakeRelativePath(root.GetPath()))
            thin_radius = parameters.get("thin_attachment_radius_by_collider_m", {}).get(
                collider, thin_radius
            )
            is_simplified = bool(
                parameters.get("simplify_concave_collider")
                or parameters.get("simplify_convex_collider")
            )
            if realtime:
                baked = _baked_convex_cover(prim, obj.prim_path if obj is not None else root_path)
                # Manifest entries marked unchanged have no layer. Keep their fitted
                # cover rule, but never apply it to an opted-out or reused prim.
                if baked is not None:
                    is_simplified = baked
                elif not policy.selection(parameters):
                    is_simplified = False
            cover_enabled = name in roots and name not in self.other_arm_links
            cover = {
                "enabled": cover_enabled,
                "compact": self.compact_attachment_cover,
                "thin_radius": thin_radius,
                **({"simplified_convex_cover": True} if is_simplified else {}),
                **{
                    key: parameters.get(key)
                    for key in (
                        "mesh_attachment_radius_m",
                        "mesh_attachment_min_cells",
                        "mesh_attachment_bottom_margin_m",
                        "mesh_attachment_bottom_z_m",
                        "mesh_attachment_convex_cells",
                        "mesh_attachment_clip_cells",
                    )
                },
            }
            key = geometry_cache.signature(prim, relative, cover)
            geometry = geometry_cache.get(key)
            if geometry is None:
                spheres = ()
                lower = upper = None
                points, faces = [], []
                if prim.IsA(UsdGeom.Mesh):
                    mesh = UsdGeom.Mesh(prim)
                    points = list(mesh.GetPointsAttr().Get())
                    counts, indices = (
                        mesh.GetFaceVertexCountsAttr().Get(),
                        mesh.GetFaceVertexIndicesAttr().Get(),
                    )
                    cursor = 0
                    for count in counts:
                        for i in range(1, count - 1):
                            faces.append(
                                (indices[cursor], indices[cursor + i], indices[cursor + i + 1])
                            )
                        cursor += count
                    if mesh.GetOrientationAttr().Get() == "leftHanded":
                        faces = [(a, c, b) for a, b, c in faces]
                    if (
                        UsdPhysics.MeshCollisionAPI(collision_source).GetApproximationAttr().Get()
                        == "convexHull"
                    ):
                        # PhysX cooks a hull, not the raw (possibly concave) authored surface.
                        # Preserve that declared approximation in planning and motion sweeps.
                        from scipy.spatial import ConvexHull

                        vertices = np.asarray(points, dtype=float)
                        hull = ConvexHull(vertices)
                        triangles = vertices[hull.simplices]
                        normals = np.cross(
                            triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0]
                        )
                        faces = []
                        for face, equation, normal in zip(
                            hull.simplices, hull.equations, normals, strict=True
                        ):
                            a, b, c = (int(index) for index in face)
                            faces.append((a, c, b) if normal @ equation[:3] < 0 else (a, b, c))
                elif prim.IsA(UsdGeom.Cube):
                    half = UsdGeom.Cube(prim).GetSizeAttr().Get() / 2
                    points = [
                        Gf.Vec3d(x * half, y * half, z * half)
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
                    faces = [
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
                    ]
                elif (
                    prim.IsA(UsdGeom.Capsule)
                    or prim.IsA(UsdGeom.Cylinder)
                    or prim.IsA(UsdGeom.Sphere)
                ):
                    from math import cos, pi, sin

                    shape = (
                        UsdGeom.Capsule(prim)
                        if prim.IsA(UsdGeom.Capsule)
                        else UsdGeom.Cylinder(prim)
                        if prim.IsA(UsdGeom.Cylinder)
                        else UsdGeom.Sphere(prim)
                    )
                    radius = shape.GetRadiusAttr().Get()
                    height = 0 if prim.IsA(UsdGeom.Sphere) else shape.GetHeightAttr().Get() / 2
                    axis = "Z" if prim.IsA(UsdGeom.Sphere) else shape.GetAxisAttr().Get()
                    scale = 1 / (cos(pi / 16) * cos(pi / 16))
                    if prim.IsA(UsdGeom.Cylinder):
                        rings = [(radius * scale, -height), (radius * scale, height)]
                    else:
                        rings = [
                            (
                                radius * scale * sin(i * pi / 8),
                                radius * scale * cos(i * pi / 8) + (height if i <= 4 else -height),
                            )
                            for i in range(9)
                        ]
                        if height:
                            rings.insert(5, (radius * scale, -height))
                    for r, z in rings:
                        for i in range(16):
                            p = [r * cos(i * pi / 8), r * sin(i * pi / 8), z]
                            if axis == "X":
                                p = [p[2], p[0], p[1]]
                            elif axis == "Y":
                                p = [p[0], p[2], p[1]]
                            points.append(Gf.Vec3d(*p))
                    for j in range(len(rings) - 1):
                        for i in range(16):
                            a, b = j * 16 + i, j * 16 + (i + 1) % 16
                            faces.extend(((a, b, b + 16), (a, b + 16, a + 16)))
                    if prim.IsA(UsdGeom.Cylinder):
                        faces.extend((0, i + 1, i) for i in range(1, 15))
                        faces.extend((16, 16 + i, 17 + i) for i in range(1, 15))
                    if (not prim.IsA(UsdGeom.Cylinder)) != (axis == "Y"):
                        faces = [(a, c, b) for a, b, c in faces]
                else:
                    raise ValueError(
                        f"unsupported planning collider: {path} ({prim.GetTypeName()})"
                    )
                if not points or not faces:
                    raise ValueError(f"empty planning collider: {path}")
                vertices = [relative.Transform(Gf.Vec3d(*p)) for p in points]
                if cover_enabled:
                    lower = [min(p[i] for p in vertices) for i in range(3)]
                    upper = [max(p[i] for p in vertices) for i in range(3)]
                    if prim.IsA(UsdGeom.Sphere):
                        # A rolling sphere must not inherit an inflated, rotating box cover.
                        linear = np.asarray(relative, dtype=float)[:3, :3]
                        radius = UsdGeom.Sphere(prim).GetRadiusAttr().Get() * np.linalg.norm(
                            linear, 2
                        )
                        spheres = [[*relative.Transform(Gf.Vec3d(0)), float(radius)]]
                    elif prim.IsA(UsdGeom.Cube):
                        spheres = cube_spheres(
                            relative,
                            UsdGeom.Cube(prim).GetSizeAttr().Get() / 2,
                            thin_radius,
                            compact=self.compact_attachment_cover,
                        )
                    else:
                        radius = (
                            obj.spec.parameters.get("mesh_attachment_radius_m") if obj else None
                        )
                        spheres = box_spheres(
                            lower,
                            upper,
                            max_radius=radius,
                            min_cells=obj.spec.parameters.get("mesh_attachment_min_cells")
                            if obj
                            else None,
                            compact=self.compact_attachment_cover,
                        )
                        convex_cells = (
                            obj.spec.parameters.get("mesh_attachment_convex_cells", False)
                            if obj
                            else False
                        )
                        if not isinstance(convex_cells, (bool, np.bool_)):
                            raise ValueError("mesh_attachment_convex_cells must be boolean")
                        if convex_cells:
                            spheres = convex_mesh_spheres(
                                vertices,
                                radius,
                                min_cells=obj.spec.parameters.get("mesh_attachment_min_cells"),
                                compact=self.compact_attachment_cover,
                            )
                        clip_cells = (
                            obj.spec.parameters.get("mesh_attachment_clip_cells", False)
                            if obj
                            else False
                        )
                        if not isinstance(clip_cells, (bool, np.bool_)):
                            raise ValueError("mesh_attachment_clip_cells must be boolean")
                        if clip_cells:
                            if not convex_cells:
                                raise ValueError("clipped cells require a convex mesh cover")
                            from ruabench.env.planner.curobo.attachment_cover import clipped_cover

                            spheres, _ = clipped_cover(vertices, spheres)
                            spheres = spheres.tolist()
                        padding = (
                            obj.spec.parameters.get("mesh_attachment_bottom_margin_m")
                            if obj
                            else None
                        )
                        bottom = None
                        if padding is not None:
                            bottom = obj.spec.parameters.get("mesh_attachment_bottom_z_m")
                            if (
                                isinstance(padding, (bool, np.bool_))
                                or not isinstance(padding, (int, float, np.integer, np.floating))
                                or not isfinite(padding)
                                or not 0 < padding <= 0.02
                                or isinstance(bottom, (bool, np.bool_))
                                or not isinstance(bottom, (int, float, np.integer, np.floating))
                                or not isfinite(bottom)
                                or bottom > lower[2] + 1e-6
                            ):
                                raise ValueError(
                                    "invalid declared mesh attachment bottom or margin"
                                )
                            if (
                                not is_simplified
                                and min(s[2] - s[3] for s in spheres) < bottom - padding
                            ):
                                limit = padding + lower[2] - bottom
                                spheres = box_spheres(
                                    lower,
                                    upper,
                                    max_radius=min(radius, limit) if radius else limit,
                                    min_cells=obj.spec.parameters.get("mesh_attachment_min_cells")
                                    if obj
                                    else None,
                                    compact=self.compact_attachment_cover,
                                )
                        if is_simplified and not convex_cells and not clip_cells:
                            spheres = simplified_convex_spheres(
                                vertices,
                                max_radius=radius,
                                bottom=bottom,
                                padding=padding,
                                min_cells=obj.spec.parameters.get("mesh_attachment_min_cells")
                                if obj
                                else None,
                                compact=self.compact_attachment_cover,
                            )
                if relative.GetDeterminant() < 0:
                    faces = [(a, c, b) for a, b, c in faces]
                geometry = geometry_cache.store(
                    key, vertices, faces, (lower, upper) if cover_enabled else None, spheres
                )
            self._geometry_refs.append(geometry)
            if cover_enabled:
                lower, upper = (list(v) for v in geometry.bounds)
                for identity in {name, owner}:
                    self.covers.setdefault(identity, []).extend(list(p) for p in geometry.spheres)
                    group_lower, group_upper = lower, upper
                    if identity in self.bounds:
                        old_lower, old_upper = self.bounds[identity]
                        group_lower = [min(a, b) for a, b in zip(lower, old_lower)]
                        group_upper = [max(a, b) for a, b in zip(upper, old_upper)]
                    self.bounds[identity] = (group_lower, group_upper)
                self.collider_meshes.setdefault(name, []).append(
                    (list(geometry.vertices), list(geometry.faces))
                )
            vertices, triangles, origin = groups.setdefault(
                name, ([], [], root_pose if name in roots else Pose((0, 0, 0)))
            )
            offset = len(vertices)
            vertices.extend(
                geometry.vertices
                if name in roots
                else (root_pose.apply(p) for p in geometry.vertices)
            )
            triangles.extend(tuple(v + 1 + offset for v in face) for face in geometry.faces)
            geometry_s += perf_counter() - geometry_started
        merge_started = perf_counter()
        # Geometry stays root-local for each entity, preserving measured instance poses.
        self.parts = []
        self.supports = {}
        self.surface_ids = set()
        for name, (vertices, triangles, origin) in groups.items():
            file = geometry_cache.export(vertices, triangles)
            self.parts.append((name, file, origin))
            obj = world.scene.objects.get(name)
            if obj is not None and obj.spec.role == "static":
                self.surface_ids.add(name)
            if (obj is not None and obj.spec.role == "conveyor") or name in {
                "fixture:table_slab",
                "fixture:table_support",
                "table_support",
            }:
                points = [origin.apply(point) for point in vertices]
                self.supports[name] = (
                    [min(p[i] for p in points) for i in range(3)],
                    [max(p[i] for p in points) for i in range(3)],
                )

        self._support_tracked_names = tuple(
            name for name, obj in world.scene.objects.items() if getattr(obj, "support_names", ())
        )
        for name, obj in world.scene.objects.items():
            envelope = obj.spec.parameters.get("planning_attachment_envelope")
            if envelope is None:
                continue
            if envelope != "bounds" or name not in self.bounds:
                raise ValueError(f"invalid planning attachment envelope for {name}")
            # Keep detailed collision geometry in the world. A carried object may
            # use one conservative volume instead of covering every internal wall.
            self.covers[name] = box_spheres(
                *self.bounds[name],
                max_radius=obj.spec.parameters.get("mesh_attachment_radius_m"),
                min_cells=obj.spec.parameters.get("mesh_attachment_min_cells"),
                compact=self.compact_attachment_cover,
            )

        self.timings = {
            "collider_prepare_s": geometry_s,
            "merge_export_s": perf_counter() - merge_started,
            "total_s": perf_counter() - started,
            "collider_hits": geometry_cache.hits - previous[0],
            "collider_misses": geometry_cache.misses - previous[1],
            "new_mesh_exports": geometry_cache.exports - previous[2],
            "live_cache_entries": len(geometry_cache.colliders),
        }

    def support_permissions(self, held, state):
        item = state["entities"][held]
        p = item["position"]
        if held in self.bounds:
            pose = self._object_pose(item)
            lower, upper = self.bounds[held]
            bottom = min(pose.apply(point)[2] for point in product(*zip(lower, upper)))
        else:
            half = item.get("extents", item["half_size"])
            bottom = p[2] - half[2]
        supports = dict(self.supports)
        measured_supports = {
            name
            for name, force in item.get("support_contact_n", {}).items()
            if force > 0.01 and name in self.bounds
        }
        remembered = getattr(self, "support_contacts", {}).get(held, set())
        measured_supports |= remembered
        for name in self.surface_ids | measured_supports:
            surface = state["entities"].get(name, {})
            if "floor_z" not in surface:
                continue
            center, size = surface["position"], surface.get("extents", surface["half_size"])
            supports[name] = (
                [center[i] - size[i] for i in (0, 1)] + [surface["floor_z"]],
                [center[i] + size[i] for i in (0, 1)] + [surface["floor_z"]],
            )
        permissions = tuple(
            (name, ("held_object",))
            for name, (lower, upper) in supports.items()
            if abs(bottom - upper[2]) < 0.025 and all(lower[i] <= p[i] <= upper[i] for i in (0, 1))
        )
        remembered.intersection_update(name for name, _ in permissions)
        return permissions

    def _pose(self, transform):
        value = self.Gf.Transform(transform)
        q = value.GetRotation().GetQuat()
        return Pose(tuple(value.GetTranslation()), (q.GetReal(), *q.GetImaginary()))

    def _object_pose(self, item):
        rotation = item.get("rotation")
        if rotation is None:
            return Pose(tuple(item["position"]))
        # USD matrices use row vectors; snapshot rotation uses column vectors.
        matrix = self.Gf.Matrix3d(*[rotation[j][i] for i in range(3) for j in range(3)])
        q = matrix.ExtractRotation().GetQuat()
        return Pose(tuple(item["position"]), (q.GetReal(), *q.GetImaginary()))

    def contact_tops(self, state):
        """Measured body pose plus authored colliders supplies missing vertical dimensions."""
        entities = state["entities"]
        names = getattr(self, "_contact_top_names", None)
        if names is None:
            names = self._contact_top_names = tuple(
                name
                for name, item in entities.items()
                if name in self.bounds and len(item.get("half_size", ())) == 2
            )
        if not names:
            return {}
        tops = {}
        for name in names:
            item = entities.get(name)
            if item is not None:
                lower, upper = self.bounds[name]
                rotation = item.get("rotation")
                row = rotation[2] if rotation is not None else (0.0, 0.0, 1.0)
                # The maximum affine height over a box occurs at its signed corner.
                tops[name] = item["position"][2] + sum(
                    coefficient * (hi if coefficient >= 0 else lo)
                    for coefficient, lo, hi in zip(row, lower, upper)
                )
        return tops

    def __call__(self, state, contacts=(), held=None):
        index = getattr(self.robot, "env_index", 0)
        self_art = self.robot.articulation
        self_tf = (
            getattr(self_art, "_ruabench_link_transforms", None)
            if getattr(self_art, "_ruabench_state_cache", None) is not None
            else None
        )
        if self_tf is not None:
            r0 = self_tf[index, 0].tolist()
            base = Pose((r0[0], r0[1], r0[2]), (r0[6], r0[3], r0[4], r0[5]))
        else:
            self_data = self_art.data
            root_pose_w = getattr(self_data, "root_link_pose_w", None)
            if root_pose_w is not None:
                r0 = root_pose_w[index].cpu().tolist()
                base = Pose((r0[0], r0[1], r0[2]), (r0[3], r0[4], r0[5], r0[6]))
            else:
                base = Pose(
                    tuple(self_data.root_pos_w[index].cpu().tolist()),
                    tuple(self_data.root_quat_w[index].cpu().tolist()),
                )
        carried = set()
        obj = self.world.scene.objects.get(held) if held else None
        if obj and obj.spec.parameters.get("carry_jointed_links", False):
            connected = {held}
            while True:
                before = len(connected)
                for first, second, joint in self.joint_edges:
                    if joint.GetJointEnabledAttr().Get() is not False and (
                        first in connected or second in connected
                    ):
                        connected.update((first, second))
                if len(connected) == before:
                    break
            carried.update(connected - {held})
        if obj and obj.spec.parameters.get("carry_supported_objects", False):
            carried |= measured_carried_entities(
                state,
                held,
                contacts,
                recursive=bool(obj.spec.parameters.get("carry_support_chains", False)),
            )
        meshes, identities, dynamic = {}, {}, {}
        prediction = state.get("free_loop", {}).get("motion_prediction")
        co_holding = (state["entities"].get(held, {}).get("grasped_by_arms") or ()) if held else ()
        peer_link_poses = {}
        peer_arms = getattr(self, "_peer_arms", None)
        if peer_arms:
            for peer_id, peer_arm in peer_arms.items():
                peer_env = getattr(peer_arm, "env_index", 0)
                peer_art = peer_arm.articulation
                raw_tf = (
                    getattr(peer_art, "_ruabench_link_transforms", None)
                    if getattr(peer_art, "_ruabench_state_cache", None) is not None
                    else None
                )
                if raw_tf is not None:
                    rows = raw_tf[peer_env].tolist()
                    peer_link_poses[id(peer_arm)] = [
                        Pose((r[0], r[1], r[2]), (r[6], r[3], r[4], r[5])) for r in rows
                    ]
                else:
                    peer_data = peer_art.data
                    body_pose_w = getattr(peer_data, "body_link_pose_w", None)
                    if body_pose_w is not None:
                        rows = body_pose_w[peer_env].cpu().tolist()
                        peer_link_poses[id(peer_arm)] = [
                            Pose((r[0], r[1], r[2]), (r[3], r[4], r[5], r[6])) for r in rows
                        ]
                    else:
                        pos_rows = peer_data.body_pos_w[peer_env].cpu().tolist()
                        quat_rows = peer_data.body_quat_w[peer_env].cpu().tolist()
                        peer_link_poses[id(peer_arm)] = [
                            Pose(tuple(p), tuple(q)) for p, q in zip(pos_rows, quat_rows)
                        ]
        other_meta = getattr(self, "_other_arm_link_meta", None)
        for index, (name, file, initial) in enumerate(self.parts):
            owner = self.part_owners.get(name, name)
            if owner == held or owner in self.mounted or owner in carried:
                continue
            # A second arm pinching the same carton is not an obstacle. Its
            # finger meshes sit inside the shared rim; the rest of that arm
            # still blocks this planner.
            if owner in self.other_arm_links:
                if co_holding:
                    if other_meta is not None and owner in other_meta:
                        other_arm, is_gripper_link = other_meta[owner]
                        if is_gripper_link and other_arm in co_holding:
                            continue
                    elif owner.startswith("robot:"):
                        other_arm, link_name = owner.split(":", 1)[1].split("/", 1)
                        other_robot, _link_index = self.other_arm_links[owner]
                        gripper_links = set(getattr(other_robot, "finger_links", ()))
                        ee_link = getattr(other_robot, "ee_link", None)
                        if ee_link:
                            gripper_links.add(ee_link)
                        if link_name in gripper_links and other_arm in co_holding:
                            continue
                arm, link_index = self.other_arm_links[owner]
                cached_poses = peer_link_poses.get(id(arm))
                if cached_poses is not None:
                    pose = cached_poses[link_index]
                else:
                    env_index = getattr(arm, "env_index", 0)
                    data = arm.articulation.data
                    pose = Pose(
                        tuple(data.body_pos_w[env_index, link_index].cpu().tolist()),
                        tuple(data.body_quat_w[env_index, link_index].cpu().tolist()),
                    )
                item = None
            else:
                item = state["entities"].get(owner)
                pose = self._object_pose(item) if item and "position" in item else initial
            pose = pose.relative_to(base)
            key = f"part_{index}"
            meshes[key] = {
                "file_path": str(file),
                "pose": [*pose.position_m, *pose.orientation_wxyz],
            }
            identities[key] = name
            if prediction and owner in prediction["centers_local"] and item:
                from dataclasses import asdict

                dynamic[key] = {
                    "geometry": prediction["geometry"],
                    "pose_world": asdict(self._object_pose(item)),
                    "center_local": prediction["centers_local"][owner],
                    "velocity_world_m_s": item.get("velocity", (0, 0, 0)),
                    "angular_velocity_world_rad_s": item.get("angular_velocity", (0, 0, 0)),
                    "base_pose": asdict(base),
                }
                # Optional task model for bodies constrained by a measured
                # support. Other entities retain their raw measured motion.
                override = prediction.get("motion_overrides", {}).get(owner, {})
                for field in ("velocity_world_m_s", "angular_velocity_world_rad_s"):
                    if field in override:
                        dynamic[key][field] = override[field]
            horizon = state.get("_obstacle_horizon_s", 0)
            velocity = item.get("velocity", (0, 0, 0)) if item else (0, 0, 0)
            if horizon and sum(v * v for v in velocity) > 1e-6 and item:
                body_pose = self._object_pose(item)
                movement = [v * horizon for v in velocity]
                if all(
                    key in item
                    for key in (
                        "axis",
                        "travel_m",
                        "displacement_m",
                        "joint_velocity_m_s",
                    )
                ):
                    # A slider's transient velocity cannot take its body beyond the rail.
                    current = item["displacement_m"]
                    endpoint = max(
                        0,
                        min(
                            item["travel_m"],
                            current + item["joint_velocity_m_s"] * horizon,
                        ),
                    )
                    movement = [v * (endpoint - current) for v in item["axis"]]
                delta = body_pose.inverse().apply(
                    tuple(body_pose.position_m[i] + movement[i] for i in range(3))
                )
                for collider_index, (vertices, faces) in enumerate(self.collider_meshes[name]):
                    contents = swept_mesh(vertices, faces, delta)
                    digest = sha256(contents.encode("ascii")).hexdigest()[:16]
                    sweep_key = f"sweep_{index}_{collider_index}_{digest}"
                    sweep_file = self.geometry_dir / f"{sweep_key}.obj"
                    if not sweep_file.exists():
                        sweep_file.write_text(contents, encoding="ascii")
                    meshes[sweep_key] = {
                        "file_path": str(sweep_file),
                        "pose": [*pose.position_m, *pose.orientation_wxyz],
                    }
                    identities[sweep_key] = name
        attachment = None
        if held or self.mounted:
            if held and self.mounted:
                raise ValueError(
                    "simultaneous mounted tool and grasped object needs a combined model"
                )
            held = held or next(iter(self.mounted))
            item = state["entities"][held]
            forces = item.get("contact_force_n") or {}
            if (
                held not in self.mounted
                and min(forces.get("left_finger_n", 0), forces.get("right_finger_n", 0)) <= 0.1
            ):
                raise ValueError("attachment requires measured two-finger contact")
            pose = self._object_pose(item).relative_to(base)
            half = item["half_size"]
            attachment = {
                "entity_id": held,
                "pose": [*pose.position_m, *pose.orientation_wxyz],
                "spheres": self.covers[held]
                if held in self.covers
                else box_spheres([-v for v in half], half),
            }
            if carried:
                attachment["spheres"] = list(attachment["spheres"])
                attachment["carried_entities"] = sorted(carried)
                strict_cargo = bool(
                    obj and obj.spec.parameters.get("forbid_carried_robot_contact", False)
                )
                if strict_cargo:
                    attachment["strict_carried_robot_contact"] = True
                    attachment["carried_sphere_ranges"] = []
                root_pose = self._object_pose(item)
                for name in sorted(carried):
                    cargo = state["entities"][name]
                    relative = self._object_pose(cargo).relative_to(root_pose)
                    half = cargo["half_size"]
                    spheres = (
                        self.covers[name]
                        if name in self.covers
                        else box_spheres([-v for v in half], half)
                    )
                    if strict_cargo:
                        attachment["carried_sphere_ranges"].append(
                            dict(
                                entity_id=name, start=len(attachment["spheres"]), count=len(spheres)
                            )
                        )
                    attachment["spheres"].extend(
                        [*relative.apply(sphere[:3]), sphere[3]] for sphere in spheres
                    )
        permissions = []
        model = getattr(self.robot, "model", {})
        for mount in model.get("mount_contact_entities", ()):
            if mount not in set(identities.values()):
                raise ValueError(f"robot mount collision entity is absent: {mount}")
            permissions.append({"entity_id": mount, "robot_links": [model["fixed_base_link"]]})
        for name, links in contacts:
            obj = self.world.scene.objects.get(name)
            group = obj.spec.parameters.get("planning_contact_group") if obj else None
            identity = f"{name}/{group}" if group else name
            if group and self.part_owners.get(identity) != name:
                raise ValueError(f"unknown contact collision group: {identity}")
            permissions.append({"entity_id": identity, "robot_links": list(links)})
        description = {
            "world": {"mesh": meshes},
            "obstacle_entities": identities,
            "permissions": permissions,
            "attachment": attachment,
            "sim_time_s": state["sim_time_s"],
        }
        if len(self.robots) > 1:
            robot_states = state.get("robots")
            if robot_states is None or set(robot_states) != set(self.robots):
                raise ValueError("dual planning requires every measured robot state")
            parallel = set(state.get("_parallel_robots", ()))
            reservations = state.get("_peer_reservations", {})
            if parallel and parallel != set(self.robots):
                raise ValueError("parallel planning requires both registered robots")
            if parallel and set(reservations) != set(self.robots) - {self.robot.robot_id}:
                raise ValueError("parallel planning requires every peer trajectory reservation")
            peer_covers = {}
            for name, entity in state["entities"].items():
                owners = set(grasping_arm_ids(entity))
                owner_count = len(owners)
                owners.discard(self.robot.robot_id)
                if not owners:
                    continue
                obj = self.world.scene.objects.get(name)
                mechanism = (
                    entity.get("role") == "mechanism"
                    and obj is not None
                    and obj.spec.role == "mechanism"
                )
                if not parallel:
                    if not mechanism:
                        raise ValueError(
                            "the inactive arm must release movable objects before staged planning"
                        )
                    continue
                if len(owners) != 1 or owner_count != 1:
                    raise ValueError("parallel carried entity requires one measured owner")
                owner = next(iter(owners))
                if owner not in reservations:
                    raise ValueError("parallel peer has no trajectory reservation")
                if (
                    obj is None
                    or entity.get("role") != obj.spec.role
                    or obj.spec.role not in {"movable", "mechanism"}
                ):
                    raise ValueError("invalid peer carried entity role")
                force = contact_forces_by_arm(entity).get(owner, {})
                if min(force.get("left_finger_n", 0), force.get("right_finger_n", 0)) <= 0.1:
                    raise ValueError("peer carried geometry requires measured bilateral contact")
                measured = robot_states[owner]
                tool = Pose(tuple(measured["hand_position"]), tuple(measured["hand_quaternion"]))
                relative = self._object_pose(entity).relative_to(tool)
                spheres = self.covers.get(name)
                if not spheres:
                    lower, upper = self.bounds[name]
                    spheres = box_spheres(lower, upper)
                peer_covers.setdefault(owner, {})[name] = [
                    [*relative.apply(sphere[:3]), sphere[3]] for sphere in spheres
                ]
            description["other_robots"] = {
                name: {
                    "joint_names": list(robot.joint_names),
                    "joint_pos": list(robot_states[name]["joint_pos"]),
                    "locked_joints": robot.planning_locked_positions({"robot": robot_states[name]}),
                }
                for name, robot in self.robots.items()
                if name != self.robot.robot_id
            }
            for name, reservation in reservations.items():
                if name not in description["other_robots"] or not parallel:
                    raise ValueError("unexpected peer trajectory reservation")
                description["other_robots"][name].update(reservation)
                description["other_robots"][name]["carried_covers"] = peer_covers.get(name, {})
        if dynamic:
            description["dynamic_meshes"] = dynamic
        locked_positions = getattr(self.robot, "planning_locked_positions", None)
        if locked_positions is not None and "robot" in state:
            description["locked_joints"] = locked_positions(state)
        return description
