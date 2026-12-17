import copy
import json
import os
import re
from dataclasses import dataclass
from math import isfinite
from pathlib import Path

import numpy as np

from ruabench.core.config import keys, resource_root_path
from ruabench.env.scene.assets import geometry as assets_geometry
from ruabench.env.scene.assets.colliders import simplify_instance_colliders

_fibonacci_sphere_directions = assets_geometry.fibonacci_sphere_directions
_hull_directions = assets_geometry.hull_directions
_define_guide_hull_mesh = assets_geometry.define_guide_hull_mesh
_extract_collider_points = assets_geometry.extract_collider_points
_plane_split_points = assets_geometry.plane_split_points
_clip_chunks_z_band = assets_geometry.clip_chunks_z_band
_detect_plate_top_z = assets_geometry.detect_plate_top_z
_compute_z_profile_bands = assets_geometry.compute_z_profile_bands
_group_recessed_tray_hulls = assets_geometry.group_recessed_tray_hulls
_HULL_DIRECTIONS = assets_geometry.HULL_DIRECTIONS


def asset_root():
    return Path(os.environ.get("RUABENCH_USD_ASSETS", resource_root_path() / "assets"))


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
        "measure_all_arm_contacts",
        "contact_target",
        "excluded_entity_collisions",
        "reuse_prim",
        "allow_sleep",
        "passive_contacts",
        "conveyor_contact_lod",
        "contact_offset_m",
        "simplify_convex_collider",
        "simplify_convex_max_directions",
        "simplify_convex_parts",
        "simplify_concave_collider",
        "simplify_mug_body_collider",
        "preserve_collider_names",
        "simplify_z_splits_m",
        "replace_sdf_approximation",
        "solver_position_iteration_count",
        "solver_velocity_iteration_count",
        "articulation_solver_position_iteration_count",
        "articulation_solver_velocity_iteration_count",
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


def expand_entity(entity, owner, read, sources=None):
    """Keep placement/role in the task; load asset parameters from their declaring file."""
    from ruabench.core.config import resolve_path

    result = copy.deepcopy(entity)
    choices = result.pop("asset_choices", None)
    if "asset" not in result:
        return result  # Resolved episodes and native programmatic declarations.
    if "asset_id" in result:
        raise ValueError("Specify an asset recipe or asset_id, not both")
    reference = result.pop("asset")
    if not isinstance(reference, str) or not reference:
        raise ValueError("entity.asset must name a recipe YAML file")
    path = Path(resolve_path(reference, Path(owner).parent, "entity.asset"))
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
                values[field] = resolve_path(values[field], parent, f"entity.{field}")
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
    from ruabench.core.config import resolve_path

    result = copy.deepcopy(entities)
    for entity in result:
        for key in ("usd_path", "visual_usd_path"):
            if key in entity.get("parameters", {}):
                entity["parameters"][key] = resolve_path(
                    entity["parameters"][key], base_dir, "entity." + key
                )
    return result


def resolve_references(entities, base_dir):
    from ruabench.core.config import resolve_path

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
        packaged = Path(__file__).resolve().parents[3] / "resources/assets"
        if parameters.get("visual_usd_path"):
            visual = Path(parameters["visual_usd_path"])
            if not visual.is_absolute():
                visual = (
                    Path(
                        os.environ.get(
                            "RUABENCH_ASSET_DIR",
                            asset_root() / "objects/containers",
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
            if p.get("grasp_arm_id") is not None:
                arms = {item.entity_id for item in entities if item.role == "robot"}
                if (
                    entity.role not in {"movable", "movable_container", "mechanism"}
                    or p["grasp_arm_id"] not in arms
                ):
                    raise ValueError(
                        "grasp_arm_id requires a movable object or mechanism and a declared robot"
                    )
            if p.get("grasp_arm_ids"):
                arm_ids = p["grasp_arm_ids"]
                arms = {item.entity_id for item in entities if item.role == "robot"}
                if (
                    entity.role not in {"movable", "movable_container", "mechanism"}
                    or len(set(arm_ids)) != len(arm_ids)
                    or not set(arm_ids) <= arms
                    or (p.get("grasp_arm_id") is not None and p["grasp_arm_id"] not in arm_ids)
                ):
                    raise ValueError(
                        "grasp_arm_ids requires distinct declared arms and any preferred grasp_arm_id must be measured"
                    )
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


def _simplify_instance_colliders(stage, root, bodies, parameters):
    return simplify_instance_colliders(
        stage,
        root,
        bodies,
        parameters,
        compute_z_profile_bands=_compute_z_profile_bands,
        define_guide_hull_mesh=_define_guide_hull_mesh,
        detect_plate_top_z=_detect_plate_top_z,
        extract_collider_points=_extract_collider_points,
        group_recessed_tray_hulls=_group_recessed_tray_hulls,
        plane_split_points=_plane_split_points,
    )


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
        if not isinstance(preserve_colliders, (bool, np.bool_)):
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
    recessed_z = parameters.get("prune_recessed_colliders_z_window_m")
    if recessed_z is not None and parameters.get("parts"):
        z_lo, z_hi = float(recessed_z[0]), float(recessed_z[1])
        recessed_names = {
            pt["name"]
            for pt in parameters["parts"]
            if str(pt.get("name", "")).startswith("body_")
            and not pt.get("visible", True)
            and (pt["position"][2] - pt["half_size"][2]) >= z_lo
            and (pt["position"][2] + pt["half_size"][2]) <= z_hi
        }
        if recessed_names:
            for prim in Usd.PrimRange(root):
                if prim.HasAPI(UsdPhysics.CollisionAPI):
                    rel = str(prim.GetPath())[len(str(root.GetPath())) + 1 :]
                    top_part = rel.split("/", 1)[0]
                    if top_part in recessed_names:
                        UsdPhysics.CollisionAPI(prim).CreateCollisionEnabledAttr().Set(False)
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
        if "kinematic_enabled" in properties and not isinstance(
            properties["kinematic_enabled"], (bool, np.bool_)
        ):
            raise ValueError("rigid_properties.kinematic_enabled requires a boolean")
        if "enable_ccd" in properties and not isinstance(
            properties["enable_ccd"], (bool, np.bool_)
        ):
            raise ValueError("rigid_properties.enable_ccd requires a boolean")
        for body in bodies:
            if "kinematic_enabled" in properties:
                UsdPhysics.RigidBodyAPI(body).CreateKinematicEnabledAttr().Set(
                    bool(properties["kinematic_enabled"])
                )
            body.AddAppliedSchema("PhysxRigidBodyAPI")
            if "enable_ccd" in properties:
                body.CreateAttribute("physxRigidBody:enableCCD", Sdf.ValueTypeNames.Bool).Set(
                    bool(properties["enable_ccd"])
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
    elif "rigid_properties" in parameters and "enable_ccd" in parameters["rigid_properties"]:
        enable_ccd = parameters["rigid_properties"]["enable_ccd"]
        if not isinstance(enable_ccd, (bool, np.bool_)):
            raise ValueError("rigid_properties.enable_ccd requires a boolean")
        for body in bodies:
            if not UsdPhysics.RigidBodyAPI(body).GetKinematicEnabledAttr().Get():
                body.AddAppliedSchema("PhysxRigidBodyAPI")
                body.CreateAttribute("physxRigidBody:enableCCD", Sdf.ValueTypeNames.Bool).Set(
                    bool(enable_ccd)
                )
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
        if (
            isinstance(count, bool)
            or not isinstance(count, (int, np.integer))
            or not 1 <= count <= 255
        ):
            raise ValueError(f"{field} requires an integer in [1,255]")
        for body in target_bodies:
            body.AddAppliedSchema("PhysxRigidBodyAPI")
            body.CreateAttribute(
                f"physxRigidBody:solver{kind.title()}IterationCount", Sdf.ValueTypeNames.Int
            ).Set(int(count))
    for kind in ("position", "velocity"):
        field = f"articulation_solver_{kind}_iteration_count"
        if field not in parameters:
            continue
        count = parameters[field]
        if (
            isinstance(count, bool)
            or not isinstance(count, (int, np.integer))
            or not 1 <= count <= 255
        ):
            raise ValueError(f"{field} requires an integer in [1,255]")
        candidates = [*bodies, root]
        parent = root.GetParent()
        if (
            parent
            and parent.IsValid()
            and not parent.IsPseudoRoot()
            and parent.GetName() not in {"World", "Objects", "Static"}
        ):
            candidates.append(parent)
        seen = set()
        for prim in candidates:
            p_str = str(prim.GetPath())
            if p_str in seen:
                continue
            seen.add(p_str)
            if prim.HasAPI(UsdPhysics.ArticulationRootAPI):
                prim.AddAppliedSchema("PhysxArticulationAPI")
                prim.CreateAttribute(
                    f"physxArticulation:solver{kind.title()}IterationCount",
                    Sdf.ValueTypeNames.Int,
                ).Set(int(count))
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

        from pxr import Gf, Sdf, Usd, UsdGeom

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
        packaged = Path(__file__).resolve().parents[3] / "resources/assets"
        if asset_path.is_relative_to(packaged):
            asset_path = asset_root() / asset_path.relative_to(packaged)
        cached_info = (
            self._visual_only_cached_usd(asset_path, source_prim, build=False)
            if visual_only
            else None
        )
        if cached_info is None:
            source = Usd.Stage.Open(str(asset_path))
            source_root = (
                source.GetPrimAtPath(source_prim) if source_prim else source.GetDefaultPrim()
            )
            if not source_root.IsValid():
                raise ValueError("USD reference requires a valid source prim or defaultPrim")
        if self.stage.GetPrimAtPath(prim_path).IsValid():
            raise ValueError(f"USD target already exists: {prim_path}")
        root = UsdGeom.Xform.Define(self.stage, prim_path)
        asset = UsdGeom.Xform.Define(self.stage, prim_path + "/Asset")
        transform = UsdGeom.Xformable(root)
        transform.AddTranslateOp().Set(Gf.Vec3d(*position))
        transform.AddRotateZOp().Set(rotate_z_degrees)
        transform.AddScaleOp().Set(Gf.Vec3f(*scale))
        disabled_colliders, disabled_bodies = [], []
        used_cached_visual = False
        if visual_only:
            if cached_info is None:
                cached_info = self._visual_only_cached_usd(asset_path, source_prim, build=True)
            if cached_info is not None:
                cache_usdc, rel_colliders, rel_bodies = cached_info
                if asset.GetPrim().GetReferences().AddReference(cache_usdc.as_posix()):
                    used_cached_visual = True
                    prefix = prim_path + "/Asset"
                    disabled_colliders = [prefix + p for p in rel_colliders]
                    disabled_bodies = [prefix + p for p in rel_bodies]
        if not used_cached_visual:
            reference = asset.GetPrim().GetReferences()
            ok = (
                reference.AddReference(asset_path.resolve().as_posix(), source_prim)
                if source_prim
                else reference.AddReference(asset_path.resolve().as_posix())
            )
            if not ok:
                raise RuntimeError(f"failed to reference USD: {asset_path}")
            if visual_only:
                rel_cols, rel_bods = self._strip_visual_only_subtree(asset.GetPrim())
                prefix = prim_path + "/Asset"
                disabled_colliders = [prefix + p for p in rel_cols]
                disabled_bodies = [prefix + p for p in rel_bods]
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

    @classmethod
    def _strip_visual_only_subtree(cls, asset_prim):
        import numpy as np
        from pxr import PhysxSchema, Usd, UsdGeom, UsdPhysics, Vt

        stage = asset_prim.GetStage()
        base_str = str(asset_prim.GetPath())

        def _has_broken_primvars(gprim):
            for pv in UsdGeom.PrimvarsAPI(gprim).GetPrimvars():
                if not pv.IsIndexed():
                    continue
                idxs = pv.GetIndicesAttr().Get()
                if idxs is None or len(idxs) == 0:
                    continue
                vals = pv.Get()
                n_vals = len(vals) if vals is not None else 0
                if n_vals == 0:
                    return True
                idx_arr = np.asarray(idxs, dtype=np.int64)
                if idx_arr.min() < 0 or idx_arr.max() >= n_vals:
                    return True
            return False

        for _ in range(4):
            inst_roots = []
            for proxy in Usd.PrimRange(asset_prim, Usd.TraverseInstanceProxies()):
                if proxy.IsInstanceProxy() and (
                    proxy.HasAPI(UsdPhysics.CollisionAPI)
                    or proxy.HasAPI(UsdPhysics.RigidBodyAPI)
                    or proxy.IsA(UsdPhysics.Joint)
                    or proxy.HasAPI(UsdPhysics.ArticulationRootAPI)
                    or (proxy.IsA(UsdGeom.Gprim) and _has_broken_primvars(proxy))
                ):
                    anc = proxy
                    while anc.IsInstanceProxy():
                        anc = anc.GetParent()
                    if anc.IsValid() and anc.IsInstanceable():
                        inst_roots.append(anc.GetPath())
            if not inst_roots:
                break
            for inst_path in dict.fromkeys(inst_roots):
                inst_prim = stage.GetPrimAtPath(inst_path)
                if inst_prim.IsValid() and inst_prim.IsInstanceable():
                    inst_prim.SetInstanceable(False)
        rel_colliders, rel_bodies = [], []
        joint_leaves = []
        for child in cls._descendants(asset_prim):
            if child.IsA(UsdGeom.Gprim):
                for pv in UsdGeom.PrimvarsAPI(child).GetPrimvars():
                    if not pv.IsIndexed():
                        continue
                    idxs = pv.GetIndicesAttr().Get()
                    if idxs is None or len(idxs) == 0:
                        continue
                    vals = pv.Get()
                    n_vals = len(vals) if vals is not None else 0
                    if n_vals == 0:
                        pv.BlockIndices()
                    else:
                        idx_arr = np.asarray(idxs, dtype=np.int64)
                        if idx_arr.min() < 0 or idx_arr.max() >= n_vals:
                            pv.SetIndices(
                                Vt.IntArray.FromNumpy(
                                    np.clip(idx_arr, 0, n_vals - 1).astype(np.int32)
                                )
                            )
            if child.IsA(UsdPhysics.Joint):
                UsdPhysics.Joint(child).CreateJointEnabledAttr().Set(False)
                if not any(
                    grand.IsA(UsdGeom.Gprim) for grand in cls._descendants(child) if grand != child
                ):
                    joint_leaves.append(child)
            if child.HasAPI(UsdPhysics.ArticulationRootAPI):
                child.RemoveAPI(UsdPhysics.ArticulationRootAPI)
            if child.HasAPI(UsdPhysics.CollisionAPI):
                child.RemoveAppliedSchema("PhysxSDFMeshCollisionAPI")
                if child.HasAPI(PhysxSchema.PhysxSDFMeshCollisionAPI):
                    child.RemoveAPI(PhysxSchema.PhysxSDFMeshCollisionAPI)
                if child.HasAPI(UsdPhysics.MeshCollisionAPI):
                    child.RemoveAPI(UsdPhysics.MeshCollisionAPI)
                UsdPhysics.CollisionAPI(child).CreateCollisionEnabledAttr().Set(False)
                rel_colliders.append(str(child.GetPath())[len(base_str) :])
            if child.HasAPI(UsdPhysics.RigidBodyAPI):
                UsdPhysics.RigidBodyAPI(child).CreateRigidBodyEnabledAttr().Set(False)
                rel_bodies.append(str(child.GetPath())[len(base_str) :])
        for joint_prim in joint_leaves:
            joint_prim.SetActive(False)
        return rel_colliders, rel_bodies

    @classmethod
    def _visual_only_cached_usd(cls, asset_path, source_prim, *, build=True):
        import hashlib
        import json
        import os
        import tempfile

        from pxr import Usd, UsdGeom

        try:
            resolved = asset_path.resolve()
            st = resolved.stat()
            key_raw = f"v2|{resolved.as_posix()}|{st.st_mtime_ns}|{st.st_size}|{source_prim or ''}"
            digest = hashlib.sha256(key_raw.encode("utf-8")).hexdigest()[:24]
            shm_root = Path("/dev/shm")
            cache_dir = (
                shm_root / f"ruabench-visual-only-{os.getuid()}"
                if shm_root.is_dir() and os.access(shm_root, os.W_OK)
                else Path(tempfile.gettempdir()) / f"ruabench-visual-only-{os.getuid()}"
            )
            usdc_path = cache_dir / f"{digest}.usdc"
            meta_path = cache_dir / f"{digest}.json"
            if usdc_path.is_file() and meta_path.is_file():
                meta = json.loads(meta_path.read_text(encoding="utf-8"))
                return usdc_path, meta["colliders"], meta["bodies"]
            if not build:
                return None
            cache_dir.mkdir(parents=True, exist_ok=True)
            tmp_stage = Usd.Stage.CreateInMemory()
            wrap = UsdGeom.Xform.Define(tmp_stage, "/VisualOnlyAsset")
            tmp_stage.SetDefaultPrim(wrap.GetPrim())
            ref = wrap.GetPrim().GetReferences()
            ok = (
                ref.AddReference(resolved.as_posix(), source_prim)
                if source_prim
                else ref.AddReference(resolved.as_posix())
            )
            if not ok:
                return None
            rel_cols, rel_bods = cls._strip_visual_only_subtree(wrap.GetPrim())
            pid = os.getpid()
            tmp_usdc = cache_dir / f"{digest}.{pid}.tmp.usdc"
            tmp_meta = cache_dir / f"{digest}.{pid}.tmp.json"
            tmp_stage.GetRootLayer().Export(str(tmp_usdc))
            tmp_meta.write_text(
                json.dumps({"colliders": rel_cols, "bodies": rel_bods}), encoding="utf-8"
            )
            os.replace(tmp_usdc, usdc_path)
            os.replace(tmp_meta, meta_path)
            return usdc_path, rel_cols, rel_bods
        except OSError:
            return None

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
            isinstance(v, bool)
            or not isinstance(v, (int, float, np.integer, np.floating))
            or not isfinite(v)
            for v in [*translation, pose["yaw_rad"]]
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
