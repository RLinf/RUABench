# Copyright 2026 The RPent Authors.
# Licensed under the Apache License, Version 2.0 (see repository LICENSE).

"""Author the baseline rust-pickling apparatus without modifying asset catalogues.

Run from this checkout with its root on PYTHONPATH. Geometry uses the canonical
compound author and shared thin-transmission material. This command is CPU only.
The metal grid is the contact approximation used by the task: each cell keeps
its original box collider until fully consumed, then that collider is disabled.
"""

import argparse
import copy
import hashlib
import json
import math
import random
from functools import lru_cache
from pathlib import Path

import yaml
from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade

from rbench.env.scene.scene_types import EntitySpec
from scripts.build_assets.geometry import author, physx
from scripts.build_assets.mixing_assets import optical, part
from scripts.build_assets.package import refresh_dependencies
from scripts.check_assets.inspect import check_usd

ROOT = Path(__file__).resolve().parents[2]
NX, NZ = 12, 8
DX, DZ, THICKNESS = 0.02, 0.02, 0.002
RUST_THICKNESS = 0.0012
INITIAL_COVERAGE = 0.75
BUBBLE_CELLS = (14, 17, 20, 23, 38, 41, 44, 47, 62, 65, 68, 71)
STEEL = (0.46, 0.49, 0.51)
RUST = (0.32, 0.105, 0.025)
STEEL_DENSITY = 7850.0
HANDLE_DENSITY = 1000.0


GAP_M = 0.0005

FLOOR = "/Model/floor/geometry"

FLOOR_VISUAL = "/Model/floor/visual_geometry"

LIQUID = "/Model/liquid/geometry"


def bath_digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def physics_name(name):
    return name.lower().startswith(("physics", "physx"))


def bounds_in_parent(prim):
    cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["default", "render", "proxy"])
    return cache.ComputeRelativeBound(prim, prim.GetParent()).ComputeAlignedBox()


def inset_visual_bottom(prim, gap_m):
    """Affine transform of original shape, keeping local-parent XY and top Z."""
    bounds = bounds_in_parent(prim)
    low, high = bounds.GetMin()[2], bounds.GetMax()[2]
    if high - low <= gap_m:
        raise ValueError("Optical gap must be smaller than the visual thickness")
    ratio = (high - low - gap_m) / (high - low)
    affine = Gf.Matrix4d().SetScale(Gf.Vec3d(1, 1, ratio))
    affine.SetTranslateOnly(Gf.Vec3d(0, 0, high * (1 - ratio)))
    xform = UsdGeom.Xformable(prim)
    original = xform.GetLocalTransformation()
    xform.MakeMatrixXform().Set(original * affine)
    return {
        "local_parent_bounds_before_min_m": list(bounds.GetMin()),
        "local_parent_bounds_before_max_m": list(bounds.GetMax()),
        "z_scale": ratio,
        "z_offset_m": high * (1 - ratio),
    }


def apply_clearance(stage, gap_m=GAP_M):
    """Apply to a new in-memory/destination layer, not the source asset layer."""
    floor = stage.GetPrimAtPath(FLOOR)
    liquid = stage.GetPrimAtPath(LIQUID)
    if not floor or not liquid or stage.GetPrimAtPath(FLOOR_VISUAL):
        raise ValueError("Expected an unmodified bath with floor and liquid geometry")
    if not floor.HasAPI(UsdPhysics.CollisionAPI) or liquid.HasAPI(UsdPhysics.CollisionAPI):
        raise ValueError("Expected colliding floor and noncolliding liquid")
    if not (floor.IsA(UsdGeom.Cube) or floor.IsA(UsdGeom.Mesh)):
        raise ValueError("Bath floor must retain an authored Cube or Mesh shape")
    material, _ = UsdShade.MaterialBindingAPI(floor).ComputeBoundMaterial()
    if not material:
        raise ValueError("Bath floor lacks a resolved material")
    # Flatten only for copying the original composed subtree. All source layers
    # remain read-only; UV/interpolation/normal/subset metadata are copied too.
    flattened = stage.Flatten()
    Sdf.CreatePrimInLayer(stage.GetRootLayer(), floor.GetParent().GetPath())
    Sdf.CopySpec(flattened, FLOOR, stage.GetRootLayer(), FLOOR_VISUAL)
    visual = stage.GetPrimAtPath(FLOOR_VISUAL)
    for prim in Usd.PrimRange(visual):
        for prop in list(prim.GetProperties()):
            if physics_name(prop.GetName()):
                prim.RemoveProperty(prop.GetName())
        prim.SetMetadata(
            "apiSchemas",
            Sdf.TokenListOp.CreateExplicit(
                [name for name in prim.GetAppliedSchemas() if not physics_name(name)]
            ),
        )
    UsdShade.MaterialBindingAPI.Apply(visual).Bind(material)
    floor_transform = inset_visual_bottom(visual, gap_m)
    liquid_transform = inset_visual_bottom(liquid, gap_m)
    UsdGeom.Imageable(floor).CreateVisibilityAttr().Set(UsdGeom.Tokens.invisible)
    for prim in Usd.PrimRange(visual):
        assert not any(physics_name(name) for name in prim.GetAppliedSchemas())
        assert not any(physics_name(p.GetName()) for p in prim.GetProperties())
    return {
        "gap_m": gap_m,
        "floor_source_prim": FLOOR,
        "floor_visual_prim": FLOOR_VISUAL,
        "liquid_visual_prim": LIQUID,
        "floor_visual_transform": floor_transform,
        "liquid_visual_transform": liquid_transform,
        "physical_liquid_bottom_m": 0.006,
        "visual_liquid_bottom_m": 0.006 + gap_m,
        "liquid_surface_m": 0.225,
        "floor_collision_bottom_m": 0,
        "floor_visual_bottom_m": gap_m,
        "floor_top_m": 0.006,
        "physical_parts_and_task_bounds_unchanged": True,
    }


def bath_signature(stage):
    return {
        str(p.GetPath()): {
            "type": p.GetTypeName(),
            "attrs": {a.GetName(): str(a.Get()) for a in p.GetAttributes()},
            "rels": {r.GetName(): list(map(str, r.GetTargets())) for r in p.GetRelationships()},
            "apis": list(p.GetAppliedSchemas()),
        }
        for p in stage.Traverse()
    }


def bath_physics_signature(stage):
    cache = UsdGeom.XformCache()
    return {
        str(p.GetPath()): {
            "type": p.GetTypeName(),
            "apis": list(p.GetAppliedSchemas()),
            "attrs": {
                a.GetName(): str(a.Get())
                for a in p.GetAttributes()
                if physics_name(a.GetName())
                or a.GetName().startswith("xform")
                or a.GetName()
                in (
                    "size",
                    "points",
                    "extent",
                    "faceVertexCounts",
                    "faceVertexIndices",
                    "subdivisionScheme",
                )
            },
            "world_transform": str(cache.GetLocalToWorldTransform(p)),
        }
        for p in stage.Traverse()
        if p.HasAPI(UsdPhysics.CollisionAPI)
        or p.HasAPI(UsdPhysics.RigidBodyAPI)
        or p.HasAPI(UsdPhysics.MassAPI)
    }


def verify_bath_clearance(source_stage, candidate_stage):
    old, new = bath_signature(source_stage), bath_signature(candidate_stage)
    differences = []
    rejected = []
    for path, before in old.items():
        after = new.get(path)
        if after is None:
            rejected.append(path + ": removed")
            continue
        for group in ("type", "rels", "apis"):
            if before[group] != after[group]:
                rejected.append(path + ":" + group)
        for attr in set(before["attrs"]) | set(after["attrs"]):
            if before["attrs"].get(attr) == after["attrs"].get(attr):
                continue
            entry = path + "." + attr
            differences.append(entry)
            if not (
                (path == FLOOR and attr == "visibility")
                or (path == LIQUID and attr.startswith("xformOp"))
            ):
                rejected.append(entry)
    added = sorted(set(new) - set(old))
    assert all(p == FLOOR_VISUAL or p.startswith(FLOOR_VISUAL + "/") for p in added)
    physical_equal = bath_physics_signature(source_stage) == bath_physics_signature(candidate_stage)
    source_floor = source_stage.GetPrimAtPath(FLOOR)
    visual = candidate_stage.GetPrimAtPath(FLOOR_VISUAL)
    retained = {}
    for attr in source_floor.GetAttributes():
        name = attr.GetName()
        if name.startswith("primvars:") or name in (
            "points",
            "normals",
            "faceVertexIndices",
            "faceVertexCounts",
            "orientation",
            "subdivisionScheme",
        ):
            other = visual.GetAttribute(name)
            retained[name] = bool(
                other
                and str(attr.Get()) == str(other.Get())
                and str(attr.GetAllMetadata()) == str(other.GetAllMetadata())
            )
    material_old, _ = UsdShade.MaterialBindingAPI(source_floor).ComputeBoundMaterial()
    material_new, _ = UsdShade.MaterialBindingAPI(visual).ComputeBoundMaterial()
    source_geometry_type_retained = source_floor.GetTypeName() == visual.GetTypeName()
    same_material = material_old.GetPath() == material_new.GetPath()
    cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["default", "render", "proxy"])
    vb = cache.ComputeWorldBound(visual).ComputeAlignedBox()
    lb = cache.ComputeWorldBound(candidate_stage.GetPrimAtPath(LIQUID)).ComputeAlignedBox()
    visual_bounds_correct = (
        abs(vb.GetMin()[2] - GAP_M) < 1e-7
        and abs(vb.GetMax()[2] - 0.006) < 1e-7
        and abs(lb.GetMin()[2] - (0.006 + GAP_M)) < 1e-7
        and abs(lb.GetMax()[2] - 0.225) < 1e-7
    )
    passed = (
        not rejected
        and physical_equal
        and all(retained.values())
        and same_material
        and source_geometry_type_retained
        and visual_bounds_correct
    )
    return {
        "passed": passed,
        "scope": "CPU composed USD whitelist and physics equivalence only; native appearance/contacts and human review not asserted.",
        "allowed_existing_changes": differences,
        "rejected_changes": rejected,
        "added_prims": added,
        "physics_equal": physical_equal,
        "physics_prim_count": len(bath_physics_signature(source_stage)),
        "source_geometry_type": source_floor.GetTypeName(),
        "source_geometry_type_retained": source_geometry_type_retained,
        "uv_normals_topology_retained": retained,
        "same_floor_material": same_material,
        "floor_visual_bounds_m": [list(vb.GetMin()), list(vb.GetMax())],
        "liquid_visual_bounds_m": [list(lb.GetMin()), list(lb.GetMax())],
        "visual_bounds_correct": visual_bounds_correct,
        "human_review": "not_checked",
    }


def build_bath_clearance(source):
    source = Path(source).resolve()
    destination = source.parent / "v2"
    if source.name != "v1" or destination.exists():
        raise ValueError("Expected an existing v1 and a new v2 destination: " + str(source))
    meta = json.loads((source / "asset.json").read_text())
    if meta["family"] != "rust_pickling_bath" or meta["version"] != 1:
        raise ValueError("Only rust-pickling bath v1 is eligible")
    before = {str(p): bath_digest(p) for p in source.iterdir() if p.is_file()}
    source_stage = Usd.Stage.Open(str(source / "asset.usd"))
    destination.mkdir()
    stage = Usd.Stage.CreateNew(str(destination / "asset.usd"))
    UsdGeom.SetStageMetersPerUnit(stage, 1)
    UsdGeom.SetStageUpAxis(stage, "Z")
    root = UsdGeom.Xform.Define(stage, "/Model")
    root.GetPrim().GetReferences().AddReference("../v1/asset.usd", "/Model")
    stage.SetDefaultPrim(root.GetPrim())
    optical = apply_clearance(stage)
    stage.GetRootLayer().Save()
    result = verify_bath_clearance(source_stage, stage)
    if not result["passed"]:
        raise AssertionError(result)
    parameters = yaml.safe_load((source / "parameters.yaml").read_text())
    # Physical recipe remains identical, including the original floor part.
    # USD is authoritative for visual meshes; expose the constant override too.
    parameters["parameters"]["usd_path"] = "asset.usd"
    parameters["parameters"]["optical_visual_overrides"] = optical
    (destination / "parameters.yaml").write_text(yaml.safe_dump(parameters, sort_keys=False))
    metadata = json.loads((source / "metadata.json").read_text())
    metadata["geometry"]["optical_approximation"]["surface_clearance"] = optical
    metadata["visual"]["optical_clearance_m"] = GAP_M
    metadata["limitations"].append(
        "Constant 0.5 mm visual surface clearance prevents coincident transparent surfaces; physical floor and process liquid bounds are unchanged. V2 visual/native acceptance remains pending."
    )
    (destination / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    manifest = copy.deepcopy(meta)
    manifest.update(
        version=2,
        author_script="scripts/build_assets/rust_pickling_bath_optics.py",
        provenance={
            "source": f"{meta['asset_id']}@1 plus constant optical-only surface clearance",
            "license": meta["license"],
            "source_usd_sha256": before[str(source / "asset.usd")],
        },
        acceptance=dict.fromkeys(("collision_overlay", "functions", "robot_video"), "not_checked"),
    )
    (destination / "validation.json").write_text(json.dumps(result, indent=2) + "\n")
    (destination / "asset.json").write_text(json.dumps(manifest, indent=2) + "\n")
    refresh_dependencies(destination / "asset.json")
    after = {p: bath_digest(Path(p)) for p in before}
    assert before == after
    return {
        "asset": f"{meta['asset_id']}@2",
        "bundle": str(destination.relative_to(source.parents[5])),
        "folder": str(destination),
        "family": meta["family"],
        "source_asset": f"{meta['asset_id']}@1",
        "candidate_asset": f"{meta['asset_id']}@2",
        "source": str(source),
        "candidate": str(destination),
        "validation": result,
        "source_files_unchanged": before == after,
        "source_sha256": before,
        "candidate_usd_sha256": bath_digest(destination / "asset.usd"),
        "registered": False,
    }


def finish_baths(library):
    folder = Path(library).resolve() / "models/containers/rust_pickling_bath/variants"
    sources = sorted(folder.glob("*/v1"))
    if len(sources) != 26:
        raise ValueError(f"Expected exactly baseline plus 25 bath variants, got {len(sources)}")
    if any((p.parent / "v2").exists() for p in sources):
        raise FileExistsError("Refusing to overwrite any existing bath v2 candidate")
    rows = [build_bath_clearance(p) for p in sources]
    return {
        "passed": all(r["validation"]["passed"] and r["source_files_unchanged"] for r in rows),
        "scope": "26 unregistered bath-only v2 candidates; no other asset family, catalogue, registry or task selection changed.",
        "count": len(rows),
        "gap_m": GAP_M,
        "rows": rows,
        "human_review": "not_checked",
    }


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")


def p(name, half, pos, color=STEEL, **kwargs):
    return part(name, half, pos, color, contact_offset_m=0.0005, **kwargs)


def polygon_area(points):
    return (
        abs(
            sum(
                x * points[(i + 1) % len(points)][1] - points[(i + 1) % len(points)][0] * z
                for i, (x, z) in enumerate(points)
            )
        )
        / 2
    )


def clip_halfplane(points, normal, bound):
    result = []
    for a, b in zip(points, points[1:] + points[:1]):
        da = sum(v * n for v, n in zip(a, normal)) - bound
        db = sum(v * n for v, n in zip(b, normal)) - bound
        if da <= 1e-12:
            result.append(a)
        if (da < 0 < db) or (db < 0 < da):
            t = da / (da - db)
            result.append(tuple(a[j] + t * (b[j] - a[j]) for j in range(2)))
    return result


@lru_cache(maxsize=192)
def rust_pattern(index):
    """Disjoint irregular islands inside one cell, at exactly 75% initial area."""
    rng = random.Random(81031 + index * 104729)
    seeds = []
    count = rng.randint(5, 9)
    while len(seeds) < count:
        point = (rng.uniform(-0.92, 0.92), rng.uniform(-0.92, 0.92))
        if all(math.dist(point, other) > 0.24 for other in seeds):
            seeds.append(point)
    islands = []
    for seed in seeds:
        partition = [(-1.0, -1.0), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)]
        for other in seeds:
            if other == seed:
                continue
            normal = tuple(other[j] - seed[j] for j in range(2))
            bound = (sum(v * v for v in other) - sum(v * v for v in seed)) / 2
            partition = clip_halfplane(partition, normal, bound)
        # A convex partition's vertex mean is an interior point. The notches
        # remain star-shaped around it, so triangle fans exactly cover them.
        center = tuple(sum(p[j] for p in partition) / len(partition) for j in range(2))
        ring = []
        for a, b in zip(partition, partition[1:] + partition[:1]):
            ring.append(a)
            f = rng.uniform(0.80, 0.97)
            ring.append(tuple(center[j] + f * ((a[j] + b[j]) / 2 - center[j]) for j in range(2)))
        islands.append(dict(partition=partition, center=center, ring=ring))
    # Scale each island about its own interior point; this retains its disjoint
    # partition. The final common factor gives exact TOTAL initial area.
    total = sum(polygon_area(island["ring"]) for island in islands)
    factor = math.sqrt(4 * INITIAL_COVERAGE / total)
    assert factor <= 1
    for island in islands:
        center = island["center"]
        island["ring"] = [
            tuple((center[j] + factor * (v[j] - center[j])) * 0.01 for j in range(2))
            for v in island["ring"]
        ]
        island["center"] = tuple(v * 0.01 for v in center)
        island["partition"] = [tuple(v * 0.01 for v in point) for point in island["partition"]]
    anchor = (rng.uniform(-0.006, 0.006), rng.uniform(-0.006, 0.006))
    return anchor, islands


def box_mass_properties(items):
    """Integrate each disjoint physical box once, then use the parallel-axis theorem."""
    boxes = []
    for item in items:
        if not item.get("collision", True):
            continue
        name = item["name"]
        if name == "handle":
            density = HANDLE_DENSITY
        elif name.startswith(("collider_", "frame_")) or name == "handle_neck":
            density = STEEL_DENSITY
        else:
            raise ValueError(f"Unclassified physical material: {name}")
        if item.get("shape", "box") != "box":
            raise ValueError("Baseline mass integration requires box geometry")
        half = item["half_size"]
        mass = 8 * math.prod(half) * density
        boxes.append((name, mass, item["position"], half))
    mass = math.fsum(box[1] for box in boxes)
    center = [math.fsum(m * pos[j] for _, m, pos, _ in boxes) / mass for j in range(3)]
    center = [0.0 if abs(value) < 1e-15 else value for value in center]
    tensor = [[0.0] * 3 for _ in range(3)]
    for _, m, pos, half in boxes:
        d = [pos[j] - center[j] for j in range(3)]
        for j in range(3):
            tensor[j][j] += m * math.fsum(half[k] ** 2 / 3 + d[k] ** 2 for k in range(3) if k != j)
            for k in range(3):
                if j != k:
                    tensor[j][k] -= m * d[j] * d[k]
    assert max(abs(tensor[j][k]) for j in range(3) for k in range(3) if j != k) < 1e-12
    return dict(
        mass_kg=mass,
        center_of_mass_m=center,
        inertia_diagonal_kg_m2=[tensor[j][j] for j in range(3)],
        principal_axes_wxyz=[1.0, 0.0, 0.0, 0.0],
    ), dict(
        method="Exact uniform-density box integrals plus parallel-axis theorem about assembly COM",
        steel_density_kg_m3=STEEL_DENSITY,
        handle_density_kg_m3=HANDLE_DENSITY,
        steel_mass_kg=math.fsum(m for name, m, _, _ in boxes if name != "handle"),
        handle_mass_kg=math.fsum(m for name, m, _, _ in boxes if name == "handle"),
        counted_collision_boxes=len(boxes),
        excluded="Visual metal duplicates, 1.2 mm enhanced rust meshes, and gas bubbles carry no additional mass",
    )


def plate():
    items = []
    for iz in range(NZ):
        for ix in range(NX):
            i = iz * NX + ix
            center = (-0.12 + (ix + 0.5) * DX, 0, -0.08 + (iz + 0.5) * DZ)
            half = (DX / 2, THICKNESS / 2, DZ / 2)
            items.append(p(f"metal_{i}", half, center, collision=False))
            items.append(p(f"collider_{i}", half, center, visible=False))
            for face, sign in (("front", -1), ("back", 1)):
                anchor, _ = rust_pattern(i + (NX * NZ if sign == 1 else 0))
                items.append(
                    p(
                        f"rust_{face}_{i}",
                        (DX / 2, RUST_THICKNESS / 2, DZ / 2),
                        (
                            center[0] + anchor[0],
                            sign * (THICKNESS + RUST_THICKNESS) / 2,
                            center[2] + anchor[1],
                        ),
                        RUST,
                        collision=False,
                    )
                )
    items += [
        p("frame_left", (0.002, THICKNESS / 2, 0.084), (-0.122, 0, 0)),
        p("frame_right", (0.002, THICKNESS / 2, 0.084), (0.122, 0, 0)),
        p("frame_bottom", (0.12, THICKNESS / 2, 0.002), (0, 0, -0.082)),
        p("frame_top", (0.12, THICKNESS / 2, 0.002), (0, 0, 0.082)),
        p("handle_neck", (0.0175, THICKNESS / 2, 0.013), (0, 0, 0.097)),
        p(
            "handle",
            (0.0175, 0.012, 0.06),
            (0, 0, 0.17),
            (0.085, 0.095, 0.10),
            physics_material={"static_friction": 1.0, "dynamic_friction": 0.8},
            torsional_patch_radius_m=0.005,
            min_torsional_patch_radius_m=0.005,
        ),
    ]
    for j, i in enumerate(BUBBLE_CELLS):
        iz, ix = divmod(i, NX)
        items.append(
            p(
                f"bubble_{j}",
                (0.0025, 0.0025, 0.0025),
                (-0.12 + (ix + 0.5) * DX, -0.006, -0.08 + (iz + 0.5) * DZ),
                (0.82, 0.91, 0.96),
                shape="sphere",
                collision=False,
                visible=False,
                opacity=0.0,
            )
        )
    physical, mass_basis = box_mass_properties(items)
    params = dict(
        parts=items,
        **physical,
        half_size=[0.124, 0.012, 0.23],
        grasp_local_offset_m=[0, 0, 0.25],
        mutable_collision_parts=[f"collider_{i}" for i in range(NX * NZ)],
        bubble_cell_indices=list(BUBBLE_CELLS),
        rust_reference_coverage=INITIAL_COVERAGE,
        rust_anchor_offsets_xz_m=[list(rust_pattern(i)[0]) for i in range(2 * NX * NZ)],
        rigid_properties=dict(linear_damping=0.02, angular_damping=0.02),
    )
    geometry = dict(
        target_width_m=0.24,
        target_height_m=0.16,
        thickness_m=THICKNESS,
        mass_integration=mass_basis,
        outer_width_m=0.248,
        outer_height_m=0.168,
        perimeter_width_m=0.004,
        rust_morphology=dict(
            islands_per_patch=[5, 9],
            reference_coverage=INITIAL_COVERAGE,
            scaling="canonical=(initial_vertex-anchor)/sqrt(.75); runtime scale=sqrt(coverage)",
            anchor_offsets_parameter="rust_anchor_offsets_xz_m",
            max_supported_coverage=INITIAL_COVERAGE,
            containment="Each island is inside its own clipped Voronoi partition; all vertices stay in the cell.",
        ),
        handle_width_m=0.035,
        handle_depth_m=0.024,
        handle_top_z_m=0.23,
        bounds_min_m=[-0.124, -0.012, -0.084],
        bounds_max_m=[0.124, 0.012, 0.23],
        bounds_center_m=[0, 0, 0.073],
        bounds_half_size_m=[0.124, 0.012, 0.157],
        parameter_half_size_convention="Conservative root-centered envelope; tight bounds have center z=.073.",
        bubbles=dict(
            part_names=[f"bubble_{j}" for j in range(len(BUBBLE_CELLS))],
            source_cell_indices=list(BUBBLE_CELLS),
            source_face="front (-y)",
            radius_m=0.0025,
            initial_opacity=0.0,
            behavior="Task moves spheres upwards only while the referenced bare metal cell is wet.",
        ),
        grasp_center_m=[0, 0, 0.25],
        grasp_reference="Midpoint of finger link origins; pad contact approximately z=.207; handle top z=.23",
        grid=dict(
            nx=NX,
            nz=NZ,
            dx_m=DX,
            dz_m=DZ,
            index="iz * 12 + ix; ix increases +x, iz increases +z",
            first_center_m=[-0.11, 0, -0.07],
            front_normal=[0, -1, 0],
            back_normal=[0, 1, 0],
        ),
    )
    return (
        "movable",
        params,
        geometry,
        ["grasp broad handle", "immerse blade", "per-cell through holes"],
    )


def bath():
    # Bottom local z=0; cavity floor .006, rim .256, liquid surface .225.
    glass = (0.87, 0.95, 0.98)
    items = [
        p("floor", (0.198, 0.118, 0.003), (0, 0, 0.003), glass, opacity=0.01),
        p("wall_left", (0.004, 0.118, 0.125), (-0.194, 0, 0.131), glass, opacity=0.01),
        p("wall_right", (0.004, 0.118, 0.125), (0.194, 0, 0.131), glass, opacity=0.01),
        p("wall_front", (0.19, 0.004, 0.125), (0, -0.114, 0.131), glass, opacity=0.01),
        p("wall_back", (0.19, 0.004, 0.125), (0, 0.114, 0.131), glass, opacity=0.01),
        p(
            "liquid",
            (0.1895, 0.1095, 0.1095),
            (0, 0, 0.1155),
            (0.96, 0.93, 0.68),
            opacity=0.025,
            collision=False,
        ),
    ]
    # Tinted glass edges sit strictly inside the original five-wall union.
    # These visual boxes neither add contact surfaces nor bridge the opening.
    edge_half = 0.0015 / 2
    edge_color = (0.48, 0.60, 0.55)
    for level, z in (("bottom", 0.003), ("top", 0.254)):
        for side, sign in (("negative", -1), ("positive", 1)):
            items.append(
                p(
                    f"glass_edge_{level}_x_{side}",
                    (0.194, edge_half, edge_half),
                    (0, sign * 0.114, z),
                    edge_color,
                    opacity=0.65,
                    collision=False,
                )
            )
            items.append(
                p(
                    f"glass_edge_{level}_y_{side}",
                    (edge_half, 0.114, edge_half),
                    (sign * 0.194, 0, z),
                    edge_color,
                    opacity=0.65,
                    collision=False,
                )
            )
    for ix, x in enumerate((-0.194, 0.194)):
        for iy, y in enumerate((-0.114, 0.114)):
            items.append(
                p(
                    f"glass_edge_vertical_{ix}_{iy}",
                    (edge_half, edge_half, 0.1255),
                    (x, y, 0.1285),
                    edge_color,
                    opacity=0.65,
                    collision=False,
                )
            )
    return (
        "container",
        dict(parts=items, half_size=[0.198, 0.118, 0.128], support_height_m=0.006),
        dict(
            bounds_min_m=[-0.198, -0.118, 0],
            bounds_max_m=[0.198, 0.118, 0.256],
            bounds_center_m=[0, 0, 0.128],
            bounds_half_size_m=[0.198, 0.118, 0.128],
            inner_width_m=0.38,
            inner_depth_m=0.22,
            inner_height_m=0.25,
            floor_surface_z_m=0.006,
            rim_z_m=0.256,
            liquid_surface_z_m=0.225,
            liquid_bottom_z_m=0.006,
            liquid_collision=False,
            glass_edges=dict(
                count=12,
                arrangement="4 top, 4 vertical, 4 bottom",
                width_m=0.0015,
                color_rgb=list(edge_color),
                opacity=0.65,
                collision=False,
                emissive=False,
                containment="Strictly inside the original five-wall collider union; top remains open",
            ),
            suggested_immersed_plate_center_m=[0, 0, 0.125],
            blade_top_immersion_margin_m=0.016,
            finger_origin_above_rim_m=0.119,
            approx_pad_center_above_rim_m=0.076,
            grasp_clearance_reference="At plate center z=.125, finger-origin local .25 is above rim .256 by .119; pad center uses local .207.",
            optical_approximation=dict(
                glass_opacity=0.01,
                liquid_opacity=0.025,
                transparent_shadow_casting=False,
                shadow_primvar="primvars:doNotCastShadows=true on transparent geometry only",
            ),
        ),
        [
            "contain visual acid",
            "five solid cavity walls",
            "open top for plate immersion",
            "12 noncolliding tinted glass edges make the vessel boundary visible",
        ],
    )


def verify_bath_edges(params, tolerance_m=1e-12):
    """Prove box-union containment by splitting edges at every wall boundary."""

    def bounds(item):
        return [
            (center - half, center + half)
            for center, half in zip(item["position"], item["half_size"])
        ]

    walls = [bounds(item) for item in params["parts"] if item.get("collision", True)]
    edges = [item for item in params["parts"] if item["name"].startswith("glass_edge_")]
    assert len(walls) == 5 and len(edges) == 12
    checked = 0
    for item in edges:
        assert item["collision"] is False
        edge = bounds(item)
        cuts = [
            sorted({lo, hi, *(v for wall in walls for v in wall[axis] if lo < v < hi)})
            for axis, (lo, hi) in enumerate(edge)
        ]
        for xs in zip(cuts[0], cuts[0][1:]):
            for ys in zip(cuts[1], cuts[1][1:]):
                for zs in zip(cuts[2], cuts[2][1:]):
                    subbox = (xs, ys, zs)
                    assert any(
                        all(
                            a >= lo - tolerance_m and b <= hi + tolerance_m
                            for (a, b), (lo, hi) in zip(subbox, wall)
                        )
                        for wall in walls
                    ), item["name"]
                    checked += 1
    return dict(
        count=12,
        union_contained=True,
        checked_subboxes=checked,
        tolerance_m=tolerance_m,
        collision=False,
    )


def tray():
    items = [
        p("floor", (0.208, 0.208, 0.004), (0, 0, 0.004), (0.58, 0.61, 0.63)),
        p("wall_left", (0.004, 0.208, 0.0175), (-0.204, 0, 0.0255)),
        p("wall_right", (0.004, 0.208, 0.0175), (0.204, 0, 0.0255)),
        p("wall_front", (0.20, 0.004, 0.0175), (0, -0.204, 0.0255)),
        p("wall_back", (0.20, 0.004, 0.0175), (0, 0.204, 0.0255)),
    ]
    return (
        "container",
        dict(parts=items, half_size=[0.208, 0.208, 0.0215], support_height_m=0.008),
        dict(
            bounds_min_m=[-0.208, -0.208, 0],
            bounds_max_m=[0.208, 0.208, 0.043],
            bounds_center_m=[0, 0, 0.0215],
            bounds_half_size_m=[0.208, 0.208, 0.0215],
            inner_width_m=0.40,
            inner_depth_m=0.40,
            floor_surface_z_m=0.008,
            rim_z_m=0.043,
            inner_height_m=0.035,
            plate_flat_footprint_m=[0.248, 0.314],
        ),
        ["receive whole blade and handle laid flat", "five solid cavity walls"],
    )


def stand():
    # A loose open-ended bottom channel, not a joint, attachment, or socket lock.
    items = [
        p("base", (0.145, 0.065, 0.006), (0, 0, 0.006), (0.24, 0.27, 0.29)),
        p("front_rail", (0.132, 0.008, 0.02), (0, -0.016, 0.032), (0.35, 0.38, 0.40)),
        p("back_rail", (0.132, 0.008, 0.02), (0, 0.016, 0.032), (0.35, 0.38, 0.40)),
    ]
    return (
        "static",
        dict(parts=items, half_size=[0.145, 0.065, 0.026], support_height_m=0.012),
        dict(
            bounds_min_m=[-0.145, -0.065, 0],
            bounds_max_m=[0.145, 0.065, 0.052],
            bounds_center_m=[0, 0, 0.026],
            bounds_half_size_m=[0.145, 0.065, 0.026],
            slot_clear_width_m=0.016,
            slot_depth_m=0.04,
            support_surface_z_m=0.012,
            initial_plate_center_m=[0, 0, 0.096],
            upward_withdrawal_m=0.045,
        ),
        ["support initially upright plate by contact", "allow unlatched upward withdrawal"],
    )


def rust_mesh(stage, base, index, sign):
    """One mesh contains multiple disconnected islands, without extra prims."""
    anchor, islands = rust_pattern(index)
    h = RUST_THICKNESS / 2
    points, faces, ring_ranges = [], [], []
    for island_id, island in enumerate(islands):
        ring = [
            tuple((v[j] - anchor[j]) / math.sqrt(INITIAL_COVERAGE) for j in range(2))
            for v in island["ring"]
        ]
        center = tuple(
            (island["center"][j] - anchor[j]) / math.sqrt(INITIAL_COVERAGE) for j in range(2)
        )
        n, offset = len(ring), len(points)
        ring_ranges.append((offset, n))
        points.extend((x, -sign * h, z) for x, z in ring)
        points.extend(
            (x, sign * h * (0.4 + 0.5 * math.sin(k * 2.3 + index + island_id) ** 2), z)
            for k, (x, z) in enumerate(ring)
        )
        points.extend(((center[0], -sign * h, center[1]), (center[0], sign * h, center[1])))
        local = []
        for k in range(n):
            following = (k + 1) % n
            local += [
                [2 * n, following, k],
                [k, following, following + n, k + n],
                [2 * n + 1, n + k, n + following],
            ]
        if sign > 0:
            local = [list(reversed(face)) for face in local]
        faces.extend([[offset + v for v in face] for face in local])
    path = base + "/geometry"
    stage.RemovePrim(path)
    mesh = UsdGeom.Mesh.Define(stage, path)
    mesh.CreatePointsAttr([Gf.Vec3f(*pt) for pt in points])
    mesh.CreateFaceVertexCountsAttr([len(face) for face in faces])
    mesh.CreateFaceVertexIndicesAttr([v for face in faces for v in face])
    mesh.CreateSubdivisionSchemeAttr("none")
    mesh.CreateDoubleSidedAttr(True)
    mesh.GetPrim().CreateAttribute("rbench:rustRingRanges", Sdf.ValueTypeNames.Int2Array).Set(
        ring_ranges
    )
    UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(
        UsdShade.Material(stage.GetPrimAtPath(base + "/Material"))
    )
    UsdGeom.Xformable(stage.GetPrimAtPath(base)).AddScaleOp().Set(
        Gf.Vec3f(math.sqrt(INITIAL_COVERAGE), 1, math.sqrt(INITIAL_COVERAGE))
    )


def verify_rust_geometry(stage):
    """Measure authored float32 rings, not only generator-side intended areas."""
    rows = []
    max_error = 0.0
    max_extent = 0.0
    for coverage in (0.0, 0.05, INITIAL_COVERAGE):
        worst = 0.0
        for index in range(2 * NX * NZ):
            face, i = divmod(index, NX * NZ)
            label = "front" if face == 0 else "back"
            mesh = UsdGeom.Mesh(stage.GetPrimAtPath(f"/Model/rust_{label}_{i}/geometry"))
            points = mesh.GetPointsAttr().Get()
            ranges = mesh.GetPrim().GetAttribute("rbench:rustRingRanges").Get()
            anchor, islands = rust_pattern(index)
            assert len(ranges) == len(islands)
            measured = 0.0
            for (offset, count), island in zip(ranges, islands):
                ring = [
                    (
                        anchor[0] + math.sqrt(coverage) * float(points[k][0]),
                        anchor[1] + math.sqrt(coverage) * float(points[k][2]),
                    )
                    for k in range(offset, offset + count)
                ]
                measured += polygon_area(ring)
                extent = max(abs(v) for point in ring for v in point)
                assert extent <= 0.01 + 1e-9, (index, coverage, extent)
                max_extent = max(max_extent, extent)
                # The same affine map of the original disjoint Voronoi cells
                # contains each authored ring. It preserves non-overlap.
                ratio = math.sqrt(coverage / INITIAL_COVERAGE)
                partition = [
                    tuple(anchor[j] + ratio * (v[j] - anchor[j]) for j in range(2))
                    for v in island["partition"]
                ]
                for a, b in zip(partition, partition[1:] + partition[:1]):
                    for v in ring:
                        cross = (b[0] - a[0]) * (v[1] - a[1]) - (b[1] - a[1]) * (v[0] - a[0])
                        assert cross >= -1e-11, (index, coverage, cross)
            relative = abs(measured / (DX * DZ) - coverage)
            assert relative < 1e-7, (index, coverage, measured)
            worst = max(worst, relative)
        max_error = max(max_error, worst)
        rows.append(
            dict(
                coverage=coverage,
                patches=192,
                max_coverage_error=worst,
                cell_containment=True,
                disjoint_partition_containment=True,
            )
        )
    return dict(
        cases=rows,
        max_coverage_error=max_error,
        max_cell_coordinate_m=max_extent,
        nonoverlap_basis="Authored polygons remain within distinct affine-transformed Voronoi partitions.",
        mesh_parts=192,
        islands=sum(len(rust_pattern(i)[1]) for i in range(192)),
    )


def decorate(stage, family, folder, params):
    for item in params["parts"]:
        name = item["name"]
        base = "/Model/" + name
        shader = UsdShade.Shader(stage.GetPrimAtPath(base + "/Material/Shader"))
        # Finite pad contact, rather than zero-area point torsion. A 5 mm
        # radius fits inside the measured Panda inner pad (about 17 x 17 mm).
        # This leaves translational friction, geometry, mass and joints intact.
        if "torsional_patch_radius_m" in item:
            physx(
                stage.GetPrimAtPath(base + "/geometry"),
                "PhysxCollisionAPI",
                {
                    "physxCollision:torsionalPatchRadius": (
                        Sdf.ValueTypeNames.Float,
                        item["torsional_patch_radius_m"],
                    ),
                    "physxCollision:minTorsionalPatchRadius": (
                        Sdf.ValueTypeNames.Float,
                        item["min_torsional_patch_radius_m"],
                    ),
                },
            )

        if family == "rust_pickling_bath":
            optical(stage, base, folder, "science_process", item["color"], item["opacity"])
            UsdGeom.PrimvarsAPI(stage.GetPrimAtPath(base + "/geometry")).CreatePrimvar(
                "doNotCastShadows", Sdf.ValueTypeNames.Bool, UsdGeom.Tokens.constant
            ).Set(True)
        elif name.startswith("rust_"):
            sign = -1 if name.startswith("rust_front_") else 1
            index = int(name.rsplit("_", 1)[1]) + (96 if sign == 1 else 0)
            rust_mesh(stage, base, index, sign)
            shade = 0.82 + 0.24 * (0.5 + 0.5 * math.sin(index * 2.399))
            shader.GetInput("diffuseColor").Set(Gf.Vec3f(*(v * shade for v in RUST)))
            shader.GetInput("roughness").Set(0.92)
        elif name.startswith("bubble_"):
            shader.GetInput("roughness").Set(0.12)
            shader.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(0.05)
        elif name != "handle" and not name.startswith("collider_"):
            shader.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(0.72)
            shader.GetInput("roughness").Set(0.34)
    stage.GetRootLayer().Save()


def verify(folder, family, params):
    stage = check_usd(folder / "asset.usd")
    collisions = [p for p in stage.Traverse() if p.HasAPI(UsdPhysics.CollisionAPI)]
    if family == "rust_pickling_plate":
        from rbench.task.tasks.rust_pickling import build_patch_layout as build_patch_layout

        layout = build_patch_layout()
        handle = stage.GetPrimAtPath("/Model/handle/geometry")
        for attribute in ("torsionalPatchRadius", "minTorsionalPatchRadius"):
            assert abs(handle.GetAttribute("physxCollision:" + attribute).Get() - 0.005) < 1e-8

        by_name = {p["name"]: p for p in params["parts"]}
        assert len(collisions) == 102, len(collisions)
        assert stage.GetDefaultPrim().HasAPI(UsdPhysics.RigidBodyAPI)
        physical, _ = box_mass_properties(params["parts"])
        mass_api = UsdPhysics.MassAPI(stage.GetDefaultPrim())
        assert math.isclose(mass_api.GetMassAttr().Get(), physical["mass_kg"], rel_tol=1e-6)
        for actual, expected in zip(
            mass_api.GetCenterOfMassAttr().Get(), physical["center_of_mass_m"]
        ):
            assert math.isclose(actual, expected, rel_tol=1e-6, abs_tol=1e-8)
        for actual, expected in zip(
            mass_api.GetDiagonalInertiaAttr().Get(), physical["inertia_diagonal_kg_m2"]
        ):
            assert math.isclose(actual, expected, rel_tol=1e-6)
        for item in params["parts"]:
            if (
                item["name"].startswith(("metal_", "collider_", "frame_"))
                or item["name"] == "handle_neck"
            ):
                assert item["half_size"][1] == THICKNESS / 2
        for i in range(96):
            assert tuple(by_name[f"metal_{i}"]["position"]) == layout["cell_centers_m"][i]
            assert tuple(by_name[f"metal_{i}"]["half_size"]) == layout["cell_half_size_m"]
            x, _, z = layout["cell_centers_m"][i]
            hits = [
                p["name"]
                for p in params["parts"]
                if p.get("collision", True)
                and abs(x - p["position"][0]) < p["half_size"][0]
                and abs(z - p["position"][2]) < p["half_size"][2]
            ]
            assert hits == [f"collider_{i}"], hits
            visual = stage.GetPrimAtPath(f"/Model/metal_{i}/geometry")
            collider = stage.GetPrimAtPath(f"/Model/collider_{i}/geometry")
            assert not visual.HasAPI(UsdPhysics.CollisionAPI)
            assert collider.HasAPI(UsdPhysics.CollisionAPI)
            assert UsdGeom.Imageable(collider.GetParent()).GetVisibilityAttr().Get() == "invisible"
            for face in ("front", "back"):
                rust = stage.GetPrimAtPath(f"/Model/rust_{face}_{i}/geometry")
                assert rust.IsA(UsdGeom.Mesh) and not rust.HasAPI(UsdPhysics.CollisionAPI)
        assert params["mutable_collision_parts"] == [f"collider_{i}" for i in range(96)]
        # No collider crosses a complete blade row/column except the peripheral bars.
        assert {str(p.GetParent().GetName()) for p in collisions} == {
            *(f"collider_{i}" for i in range(96)),
            "frame_left",
            "frame_right",
            "frame_top",
            "frame_bottom",
            "handle_neck",
            "handle",
        }
    elif family == "rust_pickling_bath":
        assert len(collisions) == 5
        assert not stage.GetPrimAtPath("/Model/liquid/geometry").HasAPI(UsdPhysics.CollisionAPI)
        verify_bath_edges(params)
        for item in params["parts"]:
            base = "/Model/" + item["name"]
            geometry = stage.GetPrimAtPath(base + "/geometry")
            assert geometry.GetAttribute("primvars:doNotCastShadows").Get() is True
            opacity = (
                stage.GetPrimAtPath(base + "/Material/Transmission")
                .GetAttribute("inputs:opacity")
                .Get()
            )
            assert math.isclose(opacity, item["opacity"], rel_tol=1e-6)
            if item["name"].startswith("glass_edge_"):
                assert not geometry.HasAPI(UsdPhysics.CollisionAPI)
    elif family == "rust_pickling_tray":
        assert len(collisions) == 5
    else:
        assert len(collisions) == 3
    return dict(
        parts=len(params["parts"]),
        collision_shapes=len(collisions),
        usd_open=True,
        dependencies_resolved=True,
        gpu_contact_test="not_run",
        **(
            {"mass_properties": box_mass_properties(params["parts"])[0]}
            if family.endswith("plate")
            else {}
        ),
        **(
            {
                "transparent_shadow_disabled_parts": [item["name"] for item in params["parts"]],
                "glass_opacity": 0.01,
                "liquid_opacity": 0.025,
                "glass_edges": verify_bath_edges(params),
            }
            if family.endswith("bath")
            else {}
        ),
        **({"rust_geometry": verify_rust_geometry(stage)} if family.endswith("plate") else {}),
    )


def build(family, definition, *, version=1):
    if version == 2:
        if family != "rust_pickling_bath":
            raise ValueError("Optical-clearance v2 applies only to the bath")
        return build_bath_clearance(
            ROOT / "assets/models/containers/rust_pickling_bath/variants/baseline/v1"
        )
    if version != 1:
        raise ValueError("Supported asset versions are 1 and bath-only 2")
    role, params, geometry, functions = definition()
    category = "objects" if family.endswith("plate") else "containers"
    folder = ROOT / "assets/models" / category / family / "variants/baseline/v1"
    folder.mkdir(parents=True, exist_ok=True)
    stage = author(
        folder / "asset.usd",
        EntitySpec(family, role, "template/compound", (0, 0, 0), params),
        "compound",
    )
    decorate(stage, family, folder, params)
    params["usd_path"] = "asset.usd"
    (folder / "parameters.yaml").write_text(
        yaml.safe_dump(dict(asset_id="template/compound", parameters=params), sort_keys=False),
        encoding="utf-8",
    )
    limitations = [
        "Baseline package only; no robot contact, GPU rendering, or full-task acceptance claimed."
    ]
    if family.endswith("plate"):
        limitations += [
            "Fixed 20 mm cell colliders retain 2 mm thickness until consumed, then require explicit PartCollisionCommand disable.",
            "Cell visual thinning and two-sided corrosion are process-driven; there is no monolithic backing collider.",
            "Mass and rigid-body inertia do not change as material is removed; disconnected visual islands remain part of one rigid body.",
            "The 4 mm peripheral handling frame and handle are invariant; the task target is the interior 0.24 x 0.16 m grid.",
            "Rust geometry supports coverage up to .75. Islands shrink together toward a fixed random anchor per cell; this is a visual surface approximation, not microstructure kinetics.",
            "The 1.2 mm rust relief is deliberately enhanced for visibility; it is noncolliding and excluded from the steel/plastic mass calculation.",
        ]
    if family.endswith("bath"):
        limitations += [
            "Thin-surface shared transmission approximates glass and liquid; no liquid hydrodynamics or refractive volume.",
            "Glass and liquid do not cast renderer shadows to reduce opaque-shadow artifacts; collision remains enabled on all five glass walls. This optical approximation requires image review.",
            "Twelve 1.5 mm tinted glass edge boxes enhance vessel visibility inside existing wall volumes; they add no collision or emission and leave the top open.",
        ]
    meta = dict(
        physics=dict(role=role),
        geometry=dict(units="m", **geometry),
        visual=dict(attributes=dict(design="baseline")),
        active={},
        passive=dict(functions=functions),
        limitations=limitations,
        annotation_convention=dict(units="m", frame="Model local; Z up", quaternion="WXYZ"),
    )
    if family.endswith("plate"):
        meta["physics"].update(box_mass_properties(params["parts"])[0])
        meta["physics"]["mass_model"] = geometry["mass_integration"]
        meta["passive"]["functional"] = dict(
            grasp=dict(
                base_link="/Model",
                point_m=[0, 0, 0.25],
                reference=geometry["grasp_reference"],
                consumer="parameters.grasp_local_offset_m",
            ),
            reaction_faces=dict(
                base_link="/Model",
                points_m=[[0, -THICKNESS / 2, 0], [0, THICKNESS / 2, 0]],
                reference="Centers of the two interior metal faces before corrosion",
            ),
            source_support=dict(
                base_link="/Model",
                point_m=[0, 0, -0.084],
                reference="Lower edge of the invariant 4 mm frame",
            ),
        )
    elif family.endswith("bath"):
        meta["passive"]["functional"] = dict(
            liquid_surface=dict(base_link="/Model", point_m=[0, 0, 0.225]),
            opening=dict(base_link="/Model", point_m=[0, 0, 0.256], size_xy_m=[0.38, 0.22]),
        )
    write_json(folder / "metadata.json", meta)
    manifest = dict(
        schema="rbench.asset.v2",
        asset_id=family + "_baseline",
        version=1,
        category="object" if family.endswith("plate") else "container",
        family=family,
        variant="baseline",
        usd="asset.usd",
        parameters="parameters.yaml",
        metadata="metadata.json",
        files=["asset.usd", "parameters.yaml", "metadata.json", "validation.json"],
        source_asset_id="template/compound",
        license="Apache-2.0",
        units="m_kg_s",
        author_script="scripts/build_assets/rust_pickling_assets.py",
        provenance=dict(
            source="RBench canonical compound geometry and shared science_process material",
            license="Apache-2.0",
        ),
        acceptance=dict.fromkeys(("collision_overlay", "functions", "robot_video"), "not_checked"),
    )
    write_json(folder / "asset.json", manifest)
    refresh_dependencies(folder / "asset.json")
    result = verify(folder, family, params)
    write_json(folder / "validation.json", result)
    return dict(family=family, folder=str(folder.relative_to(ROOT)), **result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--asset", choices=("all", "plate", "bath", "tray", "stand"), default="all")
    parser.add_argument("--version", type=int, choices=(1, 2), default=1)
    args = parser.parse_args()
    if args.version == 2 and args.asset != "bath":
        parser.error("--version 2 requires --asset bath; other families are unchanged")
    definitions = dict(plate=plate, bath=bath, tray=tray, stand=stand)
    results = [
        build("rust_pickling_" + name, definition, version=args.version)
        for name, definition in definitions.items()
        if args.asset in ("all", name)
    ]
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
