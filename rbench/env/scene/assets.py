import copy
import json
import os
import re
from dataclasses import dataclass
from math import isfinite
from pathlib import Path

from rbench.utils.config import keys, resource_root_path


def asset_root():
    return Path(os.environ.get("RBENCH_USD_ASSETS", resource_root_path() / "assets"))


def apply_asset_overrides(entities, selections):
    """Explicit recipe selection for generated entities; never change placement/role.

    Complete recipes replace old geometry/inertia rather than retaining stale
    parts. Explicit instance support filters take precedence over recipe defaults;
    other contact wiring survives unless the recipe explicitly sets it.
    Placement, role and explicit loader type remain with the original entity.
    """
    from dataclasses import replace

    from omegaconf import OmegaConf

    if OmegaConf.is_config(selections):
        selections = OmegaConf.to_container(selections, resolve=True)
    if not selections:
        return tuple(entities)
    originals = {e.entity_id: e for e in entities}
    changed = {}
    contact_keys = {
        "support_contacts",
        "robot_contact",
        "collider_contacts",
        "contact_target",
        "excluded_entity_collisions",
        "reuse_prim",
        "allow_sleep",
        "passive_contacts",
        "conveyor_contact_lod",
        "contact_offset_m",
        "simplify_convex_collider",
        "simplify_concave_collider",
        "replace_sdf_approximation",
        "solver_position_iteration_count",
        "solver_velocity_iteration_count",
        "rigid_properties",
    }
    for selection in selections:
        keys(selection, {"entity_id", "asset_id", "parameters"}, context="asset override")
        name = selection["entity_id"]
        if name not in originals or name in changed:
            raise ValueError(f"unknown or duplicate asset override entity: {name}")
        old = originals[name]
        if old.role in {"robot", "conveyor"}:
            raise ValueError(f"asset override does not support {old.role}")
        parameters = {k: v for k, v in old.parameters.items() if k in contact_keys}
        parameters.update(selection["parameters"])
        # Support IDs are scene-instance wiring, not reusable asset geometry.
        # A coupon recipe's dest0 default must not hide work1's dest1 sensor.
        if "support_contacts" in old.parameters:
            parameters["support_contacts"] = copy.deepcopy(old.parameters["support_contacts"])
        candidate = replace(old, asset_id=selection["asset_id"], parameters=parameters)
        changed[name] = candidate
    return tuple(changed.get(e.entity_id, e) for e in entities)


def describe(spec, source):
    """Record the selected model identity/path for run inspection, without a content digest."""
    source = Path(source).resolve()
    manifest = source.with_name("asset.json")
    meta = json.loads(manifest.read_text(encoding="utf-8")) if manifest.is_file() else {}
    root = asset_root().resolve()
    return {
        "name": meta.get("asset_id", spec.asset_id),
        "version": meta.get("version"),
        "path": source.relative_to(root).as_posix()
        if source.is_relative_to(root)
        else source.as_posix(),
    }


IDENTIFIER = re.compile(r"^[a-z][a-z0-9_]*$")


def inside(root, relative):
    if Path(relative).is_absolute():
        raise ValueError(f"Asset path must be relative: {relative}")
    path = (Path(root) / relative).resolve()
    if not path.is_relative_to(Path(root).resolve()):
        raise ValueError(f"Asset path escapes bundle: {relative}")
    return path


class AssetLibrary:
    """Read and verify asset packages for offline preparation tools."""

    def __init__(self, root):
        self.root = Path(root).resolve()
        self.index_path = self.root / "catalog/warehouse/registry.json"

    def index(self):
        if not self.index_path.exists():
            return {"assets": {}}
        return json.loads(self.index_path.read_text(encoding="utf-8"))

    def load(self, key):
        record = self.index()["assets"][key]
        bundle = inside(self.root, record["bundle"])
        meta = self.verify_bundle(bundle)
        if key != f"{meta['asset_id']}@{meta['version']}":
            raise ValueError(f"Asset identity mismatch: {key}")
        return bundle, meta

    @staticmethod
    def verify_bundle(bundle):
        bundle = Path(bundle)
        meta = json.loads((bundle / "asset.json").read_text(encoding="utf-8"))
        for relative in meta["files"]:
            if not inside(bundle, relative).is_file():
                raise FileNotFoundError(inside(bundle, relative))
        for relative in meta.get("dependencies", []):
            if Path(relative).is_absolute():
                raise ValueError("Asset dependencies must be relative paths")
            dependency = (bundle / relative).resolve()
            if not dependency.is_file():
                raise FileNotFoundError(f"Missing asset dependency: {dependency}")
        return meta


def expand_entity(entity, owner, read, sources=None):
    """Keep placement/role in the task; load asset parameters from their declaring file."""
    result = copy.deepcopy(entity)
    choices = result.pop("asset_choices", None)
    if "asset" not in result:
        return result  # Resolved episodes and native programmatic declarations.
    if "asset_id" in result:
        raise ValueError("Specify an asset recipe or asset_id, not both")
    reference = result.pop("asset")
    if not isinstance(reference, str) or not reference:
        raise ValueError("entity.asset must name a recipe YAML file")
    path = (Path(owner).parent / reference).resolve()
    recipe = read(path, sources)
    keys(recipe, {"asset_id", "parameters"}, context="entity asset recipe")
    if not isinstance(recipe["asset_id"], str) or not recipe["asset_id"]:
        raise ValueError("Recipe requires a nonempty asset_id")
    parameters = recipe["parameters"]
    overrides = result.get("parameters", {})
    if not isinstance(parameters, dict) or not isinstance(overrides, dict):
        raise ValueError("Asset parameters and instance overrides must be mappings")
    parameters = copy.deepcopy(parameters)
    # A local override replaces a complete parameter (including a parts list).
    # Resolve paths before merging so each path retains its declaring owner.
    for values, parent in ((parameters, path.parent), (overrides, Path(owner).parent)):
        for field in ("usd_path", "visual_usd_path"):
            if field in values:
                values[field] = str((parent / values[field]).resolve())
    result.update(asset_id=recipe["asset_id"], parameters={**parameters, **overrides})
    if "kind" not in result and result.get("role") == "mechanism":
        joint_kind = {"template/hinge": "hinge", "template/slider": "slider"}.get(
            recipe["asset_id"]
        )
        if joint_kind is not None:
            result["kind"] = joint_kind
    if choices is not None:
        base = {key: value for key, value in entity.items() if key != "asset_choices"}
        result["parameters"]["asset_choices"] = [
            expand_entity(
                {
                    **base,
                    **({"asset": choice} if isinstance(choice, str) else choice),
                    "parameters": {
                        **overrides,
                        **({} if isinstance(choice, str) else choice.get("parameters", {})),
                    },
                },
                owner,
                read,
                sources,
            )
            for choice in choices
        ]
    return result


def prepare_entities(entities, base_dir):
    from rbench.utils.config import resolve_path

    result = copy.deepcopy(entities)
    for entity in result:
        for key in ("usd_path", "visual_usd_path"):
            if key in entity.get("parameters", {}):
                entity["parameters"][key] = resolve_path(
                    entity["parameters"][key], base_dir, "entity." + key
                )
    return result


def resolve_references(entities, base_dir):
    from rbench.utils.config import resolve_path

    result = prepare_entities(entities, base_dir)
    for entity in result:
        if "asset" in entity:
            entity["asset"] = resolve_path(entity["asset"], base_dir, "entity.asset")
        if "asset_choices" in entity:
            entity["asset_choices"] = [
                resolve_path(choice, base_dir, "entity.asset_choices")
                if isinstance(choice, str)
                else resolve_references([choice], base_dir)[0]
                for choice in entity["asset_choices"]
            ]
    return result


@dataclass(frozen=True)
class AssetDefinition:
    kind: str
    parameters: dict
    usd_path: Path | None = None


class AssetResolver:
    def resolve(self, entity, *, files=False):
        """Resolve explicit USD paths; files=True is reserved for offline resource checks."""
        parameters = dict(entity.parameters)
        packaged = Path(__file__).resolve().parents[2] / "resources/assets"
        if parameters.get("visual_usd_path"):
            visual = Path(parameters["visual_usd_path"])
            if not visual.is_absolute():
                visual = (
                    Path(
                        os.environ.get(
                            "RBENCH_ASSET_DIR",
                            asset_root() / "models/containers",
                        )
                    )
                    / visual
                )
            if visual.is_relative_to(packaged):
                visual = asset_root() / visual.relative_to(packaged)
            parameters["visual_usd_path"] = str(visual.resolve())
        path = parameters.get("usd_path")
        if path is not None:
            path = Path(path)
            if path.is_relative_to(packaged):
                path = asset_root() / path.relative_to(packaged)
        asset = AssetDefinition(entity.kind, parameters, path)
        if files and entity.role != "robot" and not parameters.get("reuse_prim"):
            if path is None:
                raise ValueError(f"{entity.entity_id}: declare an existing USD asset")
            if not path.is_file():
                raise FileNotFoundError(path)
        return asset

    def validate(self, entities, *, files=False):
        entities = tuple(entities)
        ids = {e.entity_id for e in entities}
        for entity in entities:
            asset = self.resolve(entity, files=files)
            p = asset.parameters
            for field in ("support_contacts", "excluded_entity_collisions"):
                if any(name not in ids or name == entity.entity_id for name in p.get(field, ())):
                    label = (
                        "support contacts"
                        if field == "support_contacts"
                        else "collision exclusions"
                    )
                    raise ValueError(f"{label} must reference other declared entities")
            if asset.kind == "mounted_tool":
                parent = next((e for e in entities if e.entity_id == p["parent_entity"]), None)
                if parent is None or parent.role != "robot":
                    raise ValueError("mounted tool requires a declared robot parent")
            for field in ("mass_kg",):
                if field in p and (not isfinite(p[field]) or p[field] <= 0):
                    raise ValueError(f"{entity.entity_id}: {field} must be positive and finite")
            q = p.get("initial_orientation_wxyz")
            if q is not None and (
                len(q) != 4
                or not all(isfinite(v) for v in q)
                or abs(sum(v * v for v in q) - 1) > 1e-6
            ):
                raise ValueError("initial orientation requires unit quaternion")


def _fibonacci_sphere_directions(count=160):
    from math import pi, sqrt

    import numpy as np

    golden = pi * (3.0 - sqrt(5.0))
    idx = np.arange(count, dtype=np.float64)
    y = 1.0 - (idx / max(count - 1, 1)) * 2.0
    radius = np.sqrt(np.maximum(0.0, 1.0 - y * y))
    theta = golden * idx
    return np.column_stack((np.cos(theta) * radius, y, np.sin(theta) * radius))


_HULL_DIRECTIONS = None


def _define_guide_hull_mesh(stage, mesh_path, points_np, *, physics_material=None):
    import numpy as np
    from pxr import UsdGeom, UsdPhysics, UsdShade, Vt

    global _HULL_DIRECTIONS
    pts = np.asarray(points_np, dtype=np.float64)
    if len(pts) > 256:
        if _HULL_DIRECTIONS is None:
            _HULL_DIRECTIONS = _fibonacci_sphere_directions(160)
        proj_idx = np.argmax(pts @ _HULL_DIRECTIONS.T, axis=0)
        ext_idx = np.concatenate((proj_idx, np.argmin(pts, axis=0), np.argmax(pts, axis=0)))
        pts = pts[np.unique(ext_idx)]
    faces = None
    if len(pts) >= 4:
        try:
            from scipy.spatial import ConvexHull

            hull = ConvexHull(pts, qhull_options="QJ")
            used = hull.vertices
            remap = np.empty(len(pts), dtype=np.int32)
            remap[used] = np.arange(len(used), dtype=np.int32)
            pts = pts[used]
            faces = remap[hull.simplices]
        except Exception:
            faces = None
    if faces is None:
        if len(pts) < 3:
            return None
        faces = np.column_stack(
            (
                np.zeros(len(pts) - 2, dtype=np.int32),
                np.arange(1, len(pts) - 1, dtype=np.int32),
                np.arange(2, len(pts), dtype=np.int32),
            )
        )
    pts_f32 = np.ascontiguousarray(pts, dtype=np.float32)
    mesh = UsdGeom.Mesh.Define(stage, mesh_path)
    UsdGeom.Imageable(mesh).CreatePurposeAttr(UsdGeom.Tokens.guide)
    vt_pts = Vt.Vec3fArray.FromNumpy(pts_f32)
    mesh.CreatePointsAttr(vt_pts)
    mesh.CreateFaceVertexCountsAttr(Vt.IntArray([3] * len(faces)))
    mesh.CreateFaceVertexIndicesAttr(Vt.IntArray(faces.ravel().tolist()))
    mesh.CreateExtentAttr(UsdGeom.PointBased.ComputeExtent(vt_pts))
    prim = mesh.GetPrim()
    UsdPhysics.CollisionAPI.Apply(prim).CreateCollisionEnabledAttr(True)
    UsdPhysics.MeshCollisionAPI.Apply(prim).CreateApproximationAttr("convexHull")
    if physics_material:
        UsdShade.MaterialBindingAPI.Apply(prim).Bind(physics_material, materialPurpose="physics")
    return prim


def _simplify_instance_colliders(stage, root, bodies, parameters):
    from math import atan2, pi

    import numpy as np
    from pxr import Usd, UsdGeom, UsdPhysics, UsdShade

    convex_mode = bool(parameters.get("simplify_convex_collider", False))
    concave_param = parameters.get("simplify_concave_collider", False)
    concave_mode = bool(concave_param)
    single_band_concave = concave_param == "single_band"
    flat_foot_concave = concave_param == "flat_foot"
    mug_body_mode = bool(parameters.get("simplify_mug_body_collider", False))
    if not (convex_mode or concave_mode or mug_body_mode):
        return
    target_parent = bodies[0] if len(bodies) == 1 else root
    if stage.GetPrimAtPath(f"{target_parent.GetPath()}/SimplifiedColliders").IsValid():
        return
    colliders = [
        p
        for p in Usd.PrimRange(root)
        if p.HasAPI(UsdPhysics.CollisionAPI)
        and UsdPhysics.CollisionAPI(p).GetCollisionEnabledAttr().Get() is not False
    ]
    if not colliders:
        return
    xc = UsdGeom.XformCache()
    parent_inv = xc.GetLocalToWorldTransform(target_parent).GetInverse()

    if convex_mode:
        needs_simplify = len(colliders) > 4
        if not needs_simplify:
            for c in colliders:
                m = UsdGeom.Mesh(c)
                if not m:
                    continue
                approx = (
                    UsdPhysics.MeshCollisionAPI(c).GetApproximationAttr().Get()
                    if c.HasAPI(UsdPhysics.MeshCollisionAPI)
                    else None
                )
                raw_pts = m.GetPointsAttr().Get()
                n_pts = len(raw_pts) if raw_pts is not None else 0
                if (
                    approx in (None, "none", "convexDecomposition", "meshSimplification")
                    or n_pts > 512
                ):
                    needs_simplify = True
                    break
        if not needs_simplify:
            return
        chunks = []
        first_mat = None
        for c in colliders:
            if first_mat is None:
                mat, _ = UsdShade.MaterialBindingAPI(c).ComputeBoundMaterial("physics")
                if mat:
                    first_mat = mat
            m = UsdGeom.Mesh(c)
            if m:
                raw_pts = m.GetPointsAttr().Get()
                if raw_pts is not None and len(raw_pts) > 0:
                    arr = np.asarray(raw_pts, dtype=np.float64)
                    xform = np.asarray(
                        xc.GetLocalToWorldTransform(c) * parent_inv, dtype=np.float64
                    )
                    local_pts = arr @ xform[:3, :3] + xform[3, :3]
                    chunks.append(local_pts)
                    continue
            local_pts = None
            if UsdGeom.Cube(c):
                half = 0.5 * float(UsdGeom.Cube(c).GetSizeAttr().Get() or 2.0)
                local_pts = np.array(
                    [
                        [x, y, z]
                        for x in (-half, half)
                        for y in (-half, half)
                        for z in (-half, half)
                    ],
                    dtype=np.float64,
                )
            elif UsdGeom.Sphere(c):
                rad = float(UsdGeom.Sphere(c).GetRadiusAttr().Get() or 1.0)
                local_pts = _fibonacci_sphere_directions(32) * rad
            elif UsdGeom.Cylinder(c) or UsdGeom.Capsule(c):
                geom = UsdGeom.Cylinder(c) if UsdGeom.Cylinder(c) else UsdGeom.Capsule(c)
                rad = float(geom.GetRadiusAttr().Get() or 1.0)
                half_h = 0.5 * float(geom.GetHeightAttr().Get() or 2.0) + (
                    rad if UsdGeom.Capsule(c) else 0.0
                )
                axis = str(geom.GetAxisAttr().Get() or "Z").upper()
                angles = np.linspace(0.0, 2.0 * pi, 16, endpoint=False)
                ring_a, ring_b = rad * np.cos(angles), rad * np.sin(angles)
                pts_ring = []
                for sgn in (-half_h, half_h):
                    hs = np.full_like(angles, sgn)
                    if axis == "X":
                        pts_ring.append(np.column_stack((hs, ring_a, ring_b)))
                    elif axis == "Y":
                        pts_ring.append(np.column_stack((ring_a, hs, ring_b)))
                    else:
                        pts_ring.append(np.column_stack((ring_a, ring_b, hs)))
                local_pts = np.vstack(pts_ring)
            else:
                boundable = UsdGeom.Boundable(c)
                ext = (
                    UsdGeom.Boundable.ComputeExtentFromPlugins(boundable, Usd.TimeCode.Default())
                    if boundable
                    else None
                )
                if ext is None and boundable and boundable.GetExtentAttr().HasAuthoredValue():
                    ext = boundable.GetExtentAttr().Get()
                if ext is not None and len(ext) == 2:
                    lo, hi = ext[0], ext[1]
                    local_pts = np.array(
                        [
                            [x, y, z]
                            for x in (lo[0], hi[0])
                            for y in (lo[1], hi[1])
                            for z in (lo[2], hi[2])
                        ],
                        dtype=np.float64,
                    )
            if local_pts is not None:
                xform = np.asarray(xc.GetLocalToWorldTransform(c) * parent_inv, dtype=np.float64)
                chunks.append(local_pts @ xform[:3, :3] + xform[3, :3])
        if not chunks:
            return
        all_pts = np.vstack(chunks)
        UsdGeom.Scope.Define(stage, f"{target_parent.GetPath()}/SimplifiedColliders")
        created = _define_guide_hull_mesh(
            stage,
            f"{target_parent.GetPath()}/SimplifiedColliders/hull_0",
            all_pts,
            physics_material=first_mat,
        )
        if created is not None:
            for c in colliders:
                UsdPhysics.CollisionAPI(c).CreateCollisionEnabledAttr().Set(False)
        return

    if concave_mode and len(colliders) > 32:
        part_arrays = []
        first_mat = None
        for c in colliders:
            if first_mat is None:
                mat, _ = UsdShade.MaterialBindingAPI(c).ComputeBoundMaterial("physics")
                if mat:
                    first_mat = mat
            m = UsdGeom.Mesh(c)
            if not m:
                return
            raw_pts = m.GetPointsAttr().Get()
            if raw_pts is None or len(raw_pts) == 0:
                continue
            arr = np.asarray(raw_pts, dtype=np.float64)
            xform = np.asarray(xc.GetLocalToWorldTransform(c) * parent_inv, dtype=np.float64)
            part_arrays.append(arr @ xform[:3, :3] + xform[3, :3])
        if not part_arrays:
            return
        z_min = min(float(a[:, 2].min()) for a in part_arrays)
        z_max = max(float(a[:, 2].max()) for a in part_arrays)
        height = max(z_max - z_min, 1e-6)
        floor_z = z_min + max(0.0035, 0.14 * height)
        groups = {}
        num_sectors = 12
        if flat_foot_concave:
            # Keep one unified flat bottom foot hull below the inner cavity while
            # lifting rim sectors above the default contact offset so upright vessels
            # emit a single support manifold instead of 12+ coplanar rim contacts.
            foot_top = z_min + min(0.0062, 0.12 * height)
            rim_min_z = z_min + min(0.0045, 0.09 * height)
            rim_sectors = 8
            for arr in part_arrays:
                if float(arr[:, 2].max()) <= floor_z:
                    groups.setdefault(("floor", 0), []).append(arr)
                else:
                    if float(arr[:, 2].min()) <= rim_min_z:
                        foot_slice = arr.copy()
                        foot_slice[:, 2] = np.minimum(foot_slice[:, 2], foot_top)
                        groups.setdefault(("floor", 0), []).append(foot_slice)
                    rim_arr = arr.copy()
                    rim_arr[:, 2] = np.maximum(rim_arr[:, 2], rim_min_z)
                    cx, cy, cz = rim_arr.mean(axis=0)
                    sector = (
                        int(((atan2(float(cy), float(cx)) + pi) / (2.0 * pi)) * rim_sectors)
                        % rim_sectors
                    )
                    band = 0 if (height <= 0.025 or float(cz) <= z_min + 0.52 * height) else 1
                    groups.setdefault((f"rim_{band}", sector), []).append(rim_arr)
        else:
            for arr in part_arrays:
                if float(arr[:, 2].max()) <= floor_z:
                    groups.setdefault(("floor", 0), []).append(arr)
                else:
                    cx, cy, cz = arr.mean(axis=0)
                    sector = (
                        int(((atan2(float(cy), float(cx)) + pi) / (2.0 * pi)) * num_sectors)
                        % num_sectors
                    )
                    band = (
                        0
                        if (
                            single_band_concave
                            or height <= 0.025
                            or float(cz) <= z_min + 0.52 * height
                        )
                        else 1
                    )
                    groups.setdefault((f"rim_{band}", sector), []).append(arr)
        UsdGeom.Scope.Define(stage, f"{target_parent.GetPath()}/SimplifiedColliders")
        built = 0
        for idx, key in enumerate(sorted(groups)):
            merged = np.vstack(groups[key])
            prim = _define_guide_hull_mesh(
                stage,
                f"{target_parent.GetPath()}/SimplifiedColliders/part_{idx:02d}",
                merged,
                physics_material=first_mat,
            )
            if prim is not None:
                built += 1
        if built > 0:
            for c in colliders:
                UsdPhysics.CollisionAPI(c).CreateCollisionEnabledAttr().Set(False)
        return

    if mug_body_mode:
        # Merge only body_* voxel cubes into 1 flat bottom hull + 12 rim sector hulls,
        # leaving all handle_* colliders untouched so peg threading & contacts are preserved.
        body_cols = [
            c for c in colliders if "/body_" in str(c.GetPath()) or c.GetName().startswith("body_")
        ]
        if len(body_cols) <= 24:
            return
        part_arrays = []
        first_mat = None
        for c in body_cols:
            if first_mat is None:
                mat, _ = UsdShade.MaterialBindingAPI(c).ComputeBoundMaterial("physics")
                if mat:
                    first_mat = mat
            local_pts = None
            if UsdGeom.Cube(c):
                half = 0.5 * float(UsdGeom.Cube(c).GetSizeAttr().Get() or 2.0)
                local_pts = np.array(
                    [
                        [x, y, z]
                        for x in (-half, half)
                        for y in (-half, half)
                        for z in (-half, half)
                    ],
                    dtype=np.float64,
                )
            elif UsdGeom.Mesh(c):
                raw_pts = UsdGeom.Mesh(c).GetPointsAttr().Get()
                if raw_pts is not None and len(raw_pts) > 0:
                    local_pts = np.asarray(raw_pts, dtype=np.float64)
            if local_pts is None:
                return
            xform = np.asarray(xc.GetLocalToWorldTransform(c) * parent_inv, dtype=np.float64)
            part_arrays.append(local_pts @ xform[:3, :3] + xform[3, :3])
        if not part_arrays:
            return
        all_pts = np.vstack(part_arrays)
        center_x = float(0.5 * (all_pts[:, 0].min() + all_pts[:, 0].max()))
        center_y = float(0.5 * (all_pts[:, 1].min() + all_pts[:, 1].max()))
        z_min = float(all_pts[:, 2].min())
        z_max = float(all_pts[:, 2].max())
        floor_z = z_min + max(0.0135, 0.18 * (z_max - z_min))
        groups = {}
        num_sectors = 12
        for arr in part_arrays:
            if float(arr[:, 2].max()) <= floor_z:
                groups.setdefault(("floor", 0), []).append(arr)
            else:
                cx, cy = float(arr[:, 0].mean()) - center_x, float(arr[:, 1].mean()) - center_y
                sector = int(((atan2(cy, cx) + pi) / (2.0 * pi)) * num_sectors) % num_sectors
                groups.setdefault(("rim", sector), []).append(arr)
        UsdGeom.Scope.Define(stage, f"{target_parent.GetPath()}/SimplifiedColliders")
        built = 0
        for idx, key in enumerate(sorted(groups)):
            merged = np.vstack(groups[key])
            prim = _define_guide_hull_mesh(
                stage,
                f"{target_parent.GetPath()}/SimplifiedColliders/body_part_{idx:02d}",
                merged,
                physics_material=first_mat,
            )
            if prim is not None:
                built += 1
        if built > 0:
            for c in body_cols:
                UsdPhysics.CollisionAPI(c).CreateCollisionEnabledAttr().Set(False)


def tighten_default_contact_offsets(root, target_offset=0.002):
    """Set a smaller contact shell where the asset has no authored offset."""
    from pxr import Sdf, Usd, UsdPhysics

    if not root or not root.IsValid():
        return
    for prim in Usd.PrimRange(root):
        if not prim.HasAPI(UsdPhysics.CollisionAPI):
            continue
        contact_attr = prim.GetAttribute("physxCollision:contactOffset")
        if contact_attr and contact_attr.HasAuthoredValueOpinion():
            continue
        rest_attr = prim.GetAttribute("physxCollision:restOffset")
        rest_val = rest_attr.Get() if rest_attr else None
        desired = max(target_offset, (float(rest_val) if rest_val is not None else 0.0) + 0.0015)
        prim.AddAppliedSchema("PhysxCollisionAPI")
        if rest_val is None:
            prim.CreateAttribute("physxCollision:restOffset", Sdf.ValueTypeNames.Float).Set(0.0)
        prim.CreateAttribute("physxCollision:contactOffset", Sdf.ValueTypeNames.Float).Set(desired)


def apply_instance_physics(stage, path, parameters, *, dynamic):
    """Author overrides on this scene instance; never edit a referenced layer."""
    from pxr import Sdf, Usd, UsdGeom, UsdPhysics, UsdShade

    root = stage.GetPrimAtPath(path)
    bodies = [p for p in Usd.PrimRange(root) if p.HasAPI(UsdPhysics.RigidBodyAPI)]
    properties = parameters.get("rigid_properties", {})
    if properties.get("create_body", False):
        if not dynamic or properties["create_body"] is not True:
            raise ValueError("rigid_properties.create_body requires a dynamic entity")
        preserve_colliders = properties.get("preserve_authored_colliders", False)
        if type(preserve_colliders) is not bool:
            raise ValueError("rigid_properties.preserve_authored_colliders requires a boolean")
        if any(body != root for body in bodies) or any(
            p.IsA(UsdPhysics.Joint)
            and (not preserve_colliders or UsdPhysics.Joint(p).GetJointEnabledAttr().Get())
            for p in Usd.PrimRange(root)
        ):
            raise ValueError("create_body only supports unarticulated assets with no child bodies")
        # Imported static recipes may retain disabled source joints. Remove
        # these from this instance: after welding under one body, PhysX can
        # otherwise try to parse them as joints from the body to itself.
        if preserve_colliders:
            for prim in list(Usd.PrimRange(root)):
                if prim.IsA(UsdPhysics.Joint):
                    prim.SetActive(False)
        # Promote a static source asset on this scene instance, leaving its
        # shared USD unchanged. Explicit opt-in avoids changing other assets.
        api = UsdPhysics.RigidBodyAPI.Apply(root)
        api.CreateRigidBodyEnabledAttr(True)
        api.CreateKinematicEnabledAttr(False)
        bodies = [root]
        for prim in Usd.PrimRange(root):
            if prim.GetTypeName() == "Mesh" and prim.HasAPI(UsdPhysics.CollisionAPI):
                if (
                    preserve_colliders
                    and not UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Get()
                ):
                    # A rotating visual mesh must not retain a PhysX shape:
                    # editing its SDF transform can invalidate tensor views,
                    # even when the imported collision was marked disabled.
                    prim.RemoveAPI(UsdPhysics.CollisionAPI)
                    prim.RemoveAPI(UsdPhysics.MeshCollisionAPI)
                    continue
                collision = UsdPhysics.MeshCollisionAPI.Apply(prim)
                if not preserve_colliders or collision.GetApproximationAttr().Get() in (
                    None,
                    "none",
                ):
                    collision.CreateApproximationAttr("convexDecomposition")
    if parameters.get("disable_visual_mesh_colliders", False):
        all_cols = [prim for prim in Usd.PrimRange(root) if prim.HasAPI(UsdPhysics.CollisionAPI)]
        enabled_cols = [
            prim
            for prim in all_cols
            if UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Get() is not False
        ]
        visual_mesh_cols = [
            prim
            for prim in enabled_cols
            if prim.IsA(UsdGeom.Mesh)
            and "/Visual/" in str(prim.GetPath())
            and (
                not prim.HasAPI(UsdPhysics.MeshCollisionAPI)
                or UsdPhysics.MeshCollisionAPI(prim).GetApproximationAttr().Get()
                in (None, "none", "sdf", "meshSimplification")
            )
        ]
        if visual_mesh_cols:
            has_other_enabled = len(enabled_cols) > len(visual_mesh_cols)
            fallback_prims = []
            if not has_other_enabled:
                fallback_prims = [
                    prim
                    for prim in all_cols
                    if prim not in visual_mesh_cols
                    and "/Visual/" not in str(prim.GetPath())
                    and prim.GetTypeName() in {"Cube", "Cylinder", "Sphere", "Capsule"}
                ]
            if has_other_enabled or fallback_prims:
                for prim in fallback_prims:
                    UsdPhysics.CollisionAPI(prim).CreateCollisionEnabledAttr().Set(True)
                for prim in visual_mesh_cols:
                    UsdPhysics.CollisionAPI(prim).CreateCollisionEnabledAttr().Set(False)
                    prim.RemoveAPI(UsdPhysics.CollisionAPI)
                    prim.RemoveAPI(UsdPhysics.MeshCollisionAPI)
    replace_sdf = parameters.get("replace_sdf_approximation")
    if replace_sdf is not None:
        if replace_sdf not in {"convexHull", "convexDecomposition"}:
            raise ValueError(
                "replace_sdf_approximation must be 'convexHull' or 'convexDecomposition'"
            )
        for prim in Usd.PrimRange(root):
            if not prim.HasAPI(UsdPhysics.CollisionAPI):
                continue
            approx_attr = prim.GetAttribute("physics:approximation")
            if approx_attr and approx_attr.Get() == "sdf":
                prim.RemoveAppliedSchema("PhysxSDFMeshCollisionAPI")
                UsdPhysics.MeshCollisionAPI.Apply(prim).CreateApproximationAttr().Set(replace_sdf)
    _simplify_instance_colliders(stage, root, bodies, parameters)
    if dynamic and "mass_kg" in parameters:
        if len(bodies) != 1:
            raise ValueError(
                "mass_kg override requires one rigid body; articulated masses belong to their links"
            )
        UsdPhysics.MassAPI.Apply(bodies[0]).CreateMassAttr(float(parameters["mass_kg"]))
    if dynamic and parameters.get("allow_sleep", False):
        props = parameters.get("rigid_properties", {})
        for body in bodies:
            body.AddAppliedSchema("PhysxRigidBodyAPI")
            body.CreateAttribute("physxRigidBody:sleepThreshold", Sdf.ValueTypeNames.Float).Set(
                0.05
            )
            body.CreateAttribute(
                "physxRigidBody:stabilizationThreshold", Sdf.ValueTypeNames.Float
            ).Set(0.02)
            body.CreateAttribute("physxRigidBody:wakeCounter", Sdf.ValueTypeNames.Float).Set(0.0)
            if "linear_damping" not in props:
                body.CreateAttribute("physxRigidBody:linearDamping", Sdf.ValueTypeNames.Float).Set(
                    0.8
                )
            if "angular_damping" not in props:
                body.CreateAttribute("physxRigidBody:angularDamping", Sdf.ValueTypeNames.Float).Set(
                    0.8
                )
    if dynamic and "rigid_properties" in parameters:
        properties = parameters["rigid_properties"]
        if "kinematic_enabled" in properties and type(properties["kinematic_enabled"]) is not bool:
            raise ValueError("rigid_properties.kinematic_enabled requires a boolean")
        if "enable_ccd" in properties and type(properties["enable_ccd"]) is not bool:
            raise ValueError("rigid_properties.enable_ccd requires a boolean")
        for body in bodies:
            if "kinematic_enabled" in properties:
                UsdPhysics.RigidBodyAPI(body).CreateKinematicEnabledAttr().Set(
                    properties["kinematic_enabled"]
                )
            body.AddAppliedSchema("PhysxRigidBodyAPI")
            if "enable_ccd" in properties:
                body.CreateAttribute("physxRigidBody:enableCCD", Sdf.ValueTypeNames.Bool).Set(
                    properties["enable_ccd"]
                )
            for key, attribute in (
                ("sleep_threshold", "sleepThreshold"),
                ("linear_damping", "linearDamping"),
                ("angular_damping", "angularDamping"),
            ):
                if key in parameters["rigid_properties"]:
                    body.CreateAttribute(
                        "physxRigidBody:" + attribute, Sdf.ValueTypeNames.Float
                    ).Set(float(parameters["rigid_properties"][key]))
    for kind in ("position", "velocity"):
        field = f"solver_{kind}_iteration_count"
        if field not in parameters:
            continue
        if not dynamic:
            target_bodies = [
                body
                for body in bodies
                if not UsdPhysics.RigidBodyAPI(body).GetKinematicEnabledAttr().Get()
            ]
            if not target_bodies:
                continue
        else:
            target_bodies = bodies
        count = parameters[field]
        if type(count) is not int or not 1 <= count <= 255:
            raise ValueError(f"{field} requires an integer in [1,255]")
        for body in target_bodies:
            body.AddAppliedSchema("PhysxRigidBodyAPI")
            body.CreateAttribute(
                f"physxRigidBody:solver{kind.title()}IterationCount", Sdf.ValueTypeNames.Int
            ).Set(count)
    tighten_default_contact_offsets(
        root, target_offset=float(parameters.get("contact_offset_m", 0.002))
    )
    if "physics_material" in parameters:
        colliders = [prim for prim in Usd.PrimRange(root) if prim.HasAPI(UsdPhysics.CollisionAPI)]
        materials_by_props = {}
        for prim in colliders:
            original, _ = UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial("physics")
            resolved_props = []
            for key, attribute in (
                ("static_friction", "physics:staticFriction"),
                ("dynamic_friction", "physics:dynamicFriction"),
                ("restitution", "physics:restitution"),
            ):
                value = parameters["physics_material"].get(key)
                if value is None and original:
                    value = original.GetPrim().GetAttribute(attribute).Get()
                resolved_props.append((key, None if value is None else float(value)))
            prop_key = tuple(resolved_props)
            material = materials_by_props.get(prop_key)
            if material is None:
                mat_index = len(materials_by_props)
                material = UsdShade.Material.Define(
                    stage, f"{path}/InstancePhysicsMaterial{mat_index}"
                )
                physics = UsdPhysics.MaterialAPI.Apply(material.GetPrim())
                for key, val in prop_key:
                    if val is not None:
                        getattr(
                            physics,
                            {
                                "static_friction": "CreateStaticFrictionAttr",
                                "dynamic_friction": "CreateDynamicFrictionAttr",
                                "restitution": "CreateRestitutionAttr",
                            }[key],
                        )(val)
                materials_by_props[prop_key] = material
            UsdShade.MaterialBindingAPI.Apply(prim).Bind(material, materialPurpose="physics")


class UsdAssetLoader:
    def __init__(self, stage):
        self.stage = stage

    def load(
        self,
        asset_path,
        prim_path,
        *,
        source_prim=None,
        position=(0, 0, 0),
        scale=(1, 1, 1),
        rotate_z_degrees=0,
        visual_only=False,
        disabled_graphs=(),
    ):
        from math import isfinite

        from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics

        if not Sdf.Path(prim_path).IsPrimPath() or not prim_path.startswith("/World/"):
            raise ValueError("USD target must be a prim below /World")
        if (
            any(
                len(value) != 3 or not all(isfinite(v) for v in value)
                for value in (position, scale)
            )
            or any(v <= 0 for v in scale)
            or not isfinite(rotate_z_degrees)
        ):
            raise ValueError("USD transform requires finite xyz and positive scale")
        for relative_path in disabled_graphs:
            if (
                not relative_path
                or relative_path.startswith("/")
                or ".." in relative_path.split("/")
            ):
                raise ValueError("disabled_graphs must contain relative USD paths")

        asset_path = Path(asset_path)
        # Legacy package-resource paths still refer to external USD binaries;
        # keep upstream's direct import instead of restoring a runtime preflight.
        packaged = Path(__file__).resolve().parents[2] / "resources/assets"
        if asset_path.is_relative_to(packaged):
            asset_path = asset_root() / asset_path.relative_to(packaged)
        source = Usd.Stage.Open(str(asset_path))
        source_root = source.GetPrimAtPath(source_prim) if source_prim else source.GetDefaultPrim()
        if not source_root.IsValid():
            raise ValueError("USD reference requires a valid source prim or defaultPrim")
        if self.stage.GetPrimAtPath(prim_path).IsValid():
            raise ValueError(f"USD target already exists: {prim_path}")
        root = UsdGeom.Xform.Define(self.stage, prim_path)
        asset = UsdGeom.Xform.Define(self.stage, prim_path + "/Asset")
        reference = asset.GetPrim().GetReferences()
        ok = (
            reference.AddReference(asset_path.resolve().as_posix(), source_prim)
            if source_prim
            else reference.AddReference(asset_path.resolve().as_posix())
        )
        if not ok:
            raise RuntimeError(f"failed to reference USD: {asset_path}")
        transform = UsdGeom.Xformable(root)
        transform.AddTranslateOp().Set(Gf.Vec3d(*position))
        transform.AddRotateZOp().Set(rotate_z_degrees)
        transform.AddScaleOp().Set(Gf.Vec3f(*scale))
        disabled_colliders, disabled_bodies = [], []
        if visual_only:
            # De-instance instanceable visual subtrees that contain physics schemas so
            # downstream disabling reaches their colliders, rigid bodies, and joints.
            for _ in range(4):
                to_deinstance = []
                for proxy in Usd.PrimRange(root.GetPrim(), Usd.TraverseInstanceProxies()):
                    if not proxy.IsInstanceProxy():
                        continue
                    if (
                        proxy.HasAPI(UsdPhysics.CollisionAPI)
                        or proxy.HasAPI(UsdPhysics.RigidBodyAPI)
                        or proxy.HasAPI(UsdPhysics.ArticulationRootAPI)
                        or proxy.IsA(UsdPhysics.Joint)
                    ):
                        p = proxy
                        while p.IsValid() and p.IsInstanceProxy():
                            p = p.GetParent()
                        if p.IsValid() and p.IsInstance():
                            to_deinstance.append(p)
                if not to_deinstance:
                    break
                for inst_prim in dict.fromkeys(to_deinstance):
                    inst_prim.SetInstanceable(False)
            joint_leaves = []
            for child in self._descendants(root.GetPrim()):
                if child.IsA(UsdPhysics.Joint):
                    UsdPhysics.Joint(child).CreateJointEnabledAttr().Set(False)
                    if not any(
                        grand.IsA(UsdGeom.Gprim)
                        for grand in self._descendants(child)
                        if grand != child
                    ):
                        joint_leaves.append(child)
                if child.HasAPI(UsdPhysics.ArticulationRootAPI):
                    child.RemoveAPI(UsdPhysics.ArticulationRootAPI)
                if child.HasAPI(UsdPhysics.CollisionAPI):
                    child.RemoveAppliedSchema("PhysxSDFMeshCollisionAPI")
                    if child.HasAPI(UsdPhysics.MeshCollisionAPI):
                        child.RemoveAPI(UsdPhysics.MeshCollisionAPI)
                    UsdPhysics.CollisionAPI(child).CreateCollisionEnabledAttr().Set(False)
                    disabled_colliders.append(str(child.GetPath()))
                if child.HasAPI(UsdPhysics.RigidBodyAPI):
                    UsdPhysics.RigidBodyAPI(child).CreateRigidBodyEnabledAttr().Set(False)
                    disabled_bodies.append(str(child.GetPath()))
            for joint_prim in joint_leaves:
                joint_prim.SetActive(False)
        for relative_path in disabled_graphs:
            if relative_path.startswith("/") or ".." in relative_path.split("/"):
                raise ValueError("disabled_graphs must contain relative USD paths")
            graph = self.stage.GetPrimAtPath(prim_path + "/Asset/" + relative_path)
            if graph.IsValid():
                graph.SetActive(False)
        return {
            "local_path": str(asset_path.resolve()),
            "prim_path": prim_path,
            "source_prim": source_prim,
            "translation_xyz_m": list(position),
            "scale_xyz": list(scale),
            "rotate_z_degrees": rotate_z_degrees,
            "visual_only": visual_only,
            "disabled_colliders": disabled_colliders,
            "disabled_rigid_bodies": disabled_bodies,
        }

    @staticmethod
    def _descendants(prim):
        yield prim
        for child in prim.GetAllChildren():
            yield from UsdAssetLoader._descendants(child)


def name(value):
    return re.sub(r"[^A-Za-z0-9_]", "_", value)


def transform(prim, position=(0, 0, 0), quaternion=(1, 0, 0, 0), scale=None):
    from pxr import Gf, UsdGeom

    x = UsdGeom.Xformable(prim)
    scales = [op for op in x.GetOrderedXformOps() if op.GetOpType() == UsdGeom.XformOp.TypeScale]
    x.ClearXformOpOrder()
    x.AddTranslateOp().Set(Gf.Vec3d(*position))
    x.AddOrientOp().Set(Gf.Quatf(quaternion[0], Gf.Vec3f(*quaternion[1:])))
    if scale is not None:
        x.AddScaleOp().Set(Gf.Vec3f(*scale))
    elif scales:
        x.SetXformOpOrder([*x.GetOrderedXformOps(), *scales])


def bind_reference(
    stage, path, source, source_prim=None, position=(0, 0, 0), orientation=(1, 0, 0, 0)
):
    from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics

    source = Path(source).resolve()
    root = stage.DefinePrim(path)
    layer_path = stage.GetRootLayer().realPath
    reference = (
        os.path.relpath(source, Path(layer_path).parent).replace("\\", "/")
        if layer_path
        else str(source)
    )
    root.GetReferences().AddReference(reference, source_prim or Sdf.Path.emptyPath)
    if not root.GetTypeName():
        raise ValueError(f"Invalid USD reference: {source} {source_prim}")
    transform(root, position, quaternion=orientation)
    # World-anchored joints need placement in world coordinates.
    cache = UsdGeom.XformCache()
    world = cache.GetLocalToWorldTransform(root)
    for prim in Usd.PrimRange(root):
        if prim.IsA(UsdPhysics.Joint):
            joint = UsdPhysics.Joint(prim)
            if not joint.GetBody0Rel().GetTargets():
                old = joint.GetLocalPos0Attr().Get() or Gf.Vec3f(0)
                joint.GetLocalPos0Attr().Set(Gf.Vec3f(world.Transform(Gf.Vec3d(old))))
                old_rotation = joint.GetLocalRot0Attr().Get() or Gf.Quatf(1)
                rotation = world.ExtractRotationQuat() * Gf.Quatd(old_rotation)
                joint.GetLocalRot0Attr().Set(Gf.Quatf(rotation))
    return root


def validate_initial_subtree_poses(poses):
    """Only finite, non-overlapping relative subtrees can receive an initial rigid pose."""
    from math import isfinite

    if not isinstance(poses, (list, tuple)):
        raise ValueError("initial_subtree_poses requires a list")
    paths = []
    for pose in poses:
        if set(pose) != {"paths", "translation_m", "yaw_rad"}:
            raise ValueError("initial subtree pose requires paths, translation_m and yaw_rad")
        translation = pose["translation_m"]
        if not isinstance(translation, (list, tuple)) or len(translation) != 3:
            raise ValueError("initial subtree translation must have three coordinates")
        if any(
            type(v) not in (int, float) or not isfinite(v) for v in [*translation, pose["yaw_rad"]]
        ):
            raise ValueError("initial subtree poses must be finite")
        if not isinstance(pose["paths"], (list, tuple)) or not pose["paths"]:
            raise ValueError("initial subtree pose requires nonempty paths")
        for relative in pose["paths"]:
            if not isinstance(relative, str) or not all(
                re.fullmatch(r"[A-Za-z_][A-Za-z_0-9]*", p) for p in relative.split("/")
            ):
                raise ValueError("initial subtree paths must be relative prim paths")
            if any(
                relative == other
                or relative.startswith(other + "/")
                or other.startswith(relative + "/")
                for other in paths
            ):
                raise ValueError("initial subtree pose paths must not overlap")
            paths.append(relative)


def apply_initial_subtree_poses(stage, path, parameters):
    """Apply instance-only assembly poses before native physics and planning inspect geometry."""
    from math import pi

    from pxr import Gf, Usd, UsdGeom, UsdPhysics

    poses = parameters.get("initial_subtree_poses", [])
    validate_initial_subtree_poses(poses)
    for pose in poses:
        transform = Gf.Matrix4d().SetRotate(
            Gf.Rotation(Gf.Vec3d(0, 0, 1), pose["yaw_rad"] * 180 / pi)
        )
        transform.SetTranslateOnly(Gf.Vec3d(*pose["translation_m"]))
        for relative in pose["paths"]:
            prim = stage.GetPrimAtPath(path + "/" + relative)
            if not prim or not prim.IsA(UsdGeom.Xformable):
                raise ValueError(
                    f"Initial subtree does not exist or is not transformable: {relative}"
                )
            if any(
                p.HasAPI(UsdPhysics.RigidBodyAPI) or p.IsA(UsdPhysics.Joint)
                for p in Usd.PrimRange(prim)
            ):
                raise ValueError("Initial subtree poses cannot move rigid-body or joint frames")
            xform = UsdGeom.Xformable(prim)
            existing = xform.GetOrderedXformOps()
            op = next(
                (op for op in existing if op.GetOpName() == "xformOp:transform:episode"), None
            )
            if op is None:
                op = xform.AddTransformOp(opSuffix="episode")
            op.Set(transform)
            xform.SetXformOpOrder([op, *[p for p in existing if p.GetOpName() != op.GetOpName()]])


class ModelCatalog:
    """Read model authoring metadata for offline tools."""

    def __init__(self, root=None, *, index=None):
        from rbench.env.scene.assets import asset_root

        self.root = Path(root or asset_root()).resolve()
        self.index_path = Path(index or self.root / "catalog/models.json")
        self.index = json.loads(self.index_path.read_text(encoding="utf-8"))
        if self.index.get("schema") != "rbench.model_catalog.v1":
            raise ValueError(f"Unsupported model catalogue: {self.index_path}")
        self._documents = {}

    def document(self, relative):
        if not isinstance(relative, str) or Path(relative).is_absolute():
            raise ValueError("Model description must use a relative asset path")
        path = (self.root / relative).resolve()
        if not path.is_relative_to(self.root):
            raise ValueError(f"Model description escapes the asset library: {relative}")
        if relative not in self._documents:
            data = json.loads(path.read_text(encoding="utf-8"))
            if data.get("schema") != "rbench.model.v1":
                raise ValueError(f"Unsupported model description: {path}")
            self._documents[relative] = data
        return self._documents[relative]

    def definitions(self):
        result = {}
        for identity, relative in self.index["definitions"].items():
            data = self.document(relative)
            if data.get("asset_id") != identity:
                raise ValueError(f"Model identity mismatch: {identity} at {relative}")
            result[identity] = data["definition"]
        return result

    def components(self, namespace):
        return {
            name: self.document(relative)["component_templates"][namespace]["parts"]
            for name, relative in self.index["components"][namespace].items()
        }

    def symbols(self):
        return self.document(self.index["symbols"])["symbols"]
