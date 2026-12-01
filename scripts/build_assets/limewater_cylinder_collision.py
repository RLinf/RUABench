"""Repair the fixed CO2 cylinder collision asset without changing its visual USD.

Run with ``python -m scripts.build_assets.limewater_cylinder_collision`` in a CPU
USD authoring environment; SimulationApp and CUDA are not used.
The baked USD is authoritative. ``collision_meshes`` records the additional
profile collider alongside the compound recipe's ordinary primitive parts.
"""

import argparse
import hashlib
import json
import math
from collections import Counter
from copy import deepcopy
from pathlib import Path

import yaml
from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade

from scripts.build_assets.geometry import parts as author_parts
from scripts.build_assets.geometry import physx

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "assets/models/laboratory/limewater_hardware"
PROFILE = [
    (0, 0.013),
    (0.030, 0.013),
    (0.040, 0.018),
    (0.043, 0.027),
    (0.043, 0.253),
    (0.042, 0.266),
    (0.038, 0.283),
    (0.031, 0.297),
    (0.020, 0.311),
    (0.013, 0.314),
    (0.013, 0.325),
    (0, 0.325),
]
SEGMENTS = 48
FRONT = tuple(v / math.hypot(0.68, 0.733) for v in (0.68, -0.733, 0))


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def profile_mesh(profile, count):
    points, rings, faces = [], [], []
    for radius, height in profile:
        ring = []
        for i in range(1 if radius == 0 else count):
            theta = i * 2 * math.pi / count
            ring.append(len(points))
            points.append((radius * math.cos(theta), radius * math.sin(theta), height))
        rings.append(ring)
    for lower, upper in zip(rings, rings[1:]):
        for i in range(count):
            j = (i + 1) % count
            if len(lower) == 1:
                faces.append((lower[0], upper[j], upper[i]))
            elif len(upper) == 1:
                faces.append((lower[i], lower[j], upper[0]))
            else:
                faces.append((lower[i], lower[j], upper[j], upper[i]))
    return points, faces


def topology(points, faces):
    edges, directed = Counter(), Counter()
    volume = 0.0
    for face in faces:
        for a, b in zip(face, face[1:] + face[:1]):
            edges[tuple(sorted((a, b)))] += 1
            directed[(a, b)] += 1
        a = points[face[0]]
        for i in range(1, len(face) - 1):
            b, c = points[face[i]], points[face[i + 1]]
            volume += (
                sum(
                    a[k] * (b[(k + 1) % 3] * c[(k + 2) % 3] - b[(k + 2) % 3] * c[(k + 1) % 3])
                    for k in range(3)
                )
                / 6
            )
    result = {
        "vertices": len(points),
        "faces": len(faces),
        "edges": len(edges),
        "all_edges_have_two_faces": all(n == 2 for n in edges.values()),
        "consistent_winding": all(directed[(a, b)] == directed[(b, a)] for a, b in edges),
        "euler_characteristic": len(points) - len(edges) + len(faces),
        "signed_volume_m3": volume,
    }
    assert result["all_edges_have_two_faces"] and result["consistent_winding"]
    assert result["euler_characteristic"] == 2 and volume > 0
    return result


def primitive_distance(point, part):
    q = part.get("orientation_wxyz", (1, 0, 0, 0))
    rotation = Gf.Rotation(Gf.Quatd(q[0], Gf.Vec3d(*q[1:]))).GetInverse()
    local = rotation.TransformDir(Gf.Vec3d(*(point[i] - part["position"][i] for i in range(3))))
    half = part["half_size"]
    delta = (
        [math.hypot(local[0], local[1]) - half[0], abs(local[2]) - half[2]]
        if part.get("shape", "box") == "cylinder"
        else [abs(local[i]) - half[i] for i in range(3)]
    )
    return math.sqrt(sum(max(d, 0) ** 2 for d in delta)) + min(max(delta), 0)


def profile_distance(point):
    """Section-envelope bound; polygon chord error is reported separately."""
    radius, height = math.hypot(point[0], point[1]), point[2]
    crossings = []
    for (r0, z0), (r1, z1) in zip(PROFILE, PROFILE[1:]):
        if z0 <= height <= z1:
            crossings.append(
                max(r0, r1) if z0 == z1 else r0 + (r1 - r0) * (height - z0) / (z1 - z0)
            )
    if crossings:
        return radius - max(crossings)
    cap_height = PROFILE[0][1] if height < PROFILE[0][1] else PROFILE[-1][1]
    cap_radius = 0.030 if height < PROFILE[0][1] else 0.013
    return math.hypot(max(0, radius - cap_radius), height - cap_height)


def visual_samples(stage):
    cache = UsdGeom.XformCache()
    result = {}
    for prim in stage.Traverse():
        if not str(prim.GetPath()).startswith("/Model/visual/") or not prim.IsA(UsdGeom.Mesh):
            continue
        group = str(prim.GetPath()).split("/")[3].removeprefix("cylinder_")
        matrix = cache.GetLocalToWorldTransform(prim)
        result[group] = [
            tuple(matrix.Transform(Gf.Vec3d(p))) for p in UsdGeom.Mesh(prim).GetPointsAttr().Get()
        ]
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--audit", type=Path)
    parser.add_argument("--config-fragment", type=Path)
    parser.add_argument("--frozen", type=Path, action="append", default=[])
    args = parser.parse_args()
    source, output = BASE / "variants/cylinder/v2", BASE / "variants/cylinder/v3"
    frozen_paths = {p: digest(p) for p in source.iterdir() if p.is_file()}
    manifests = {}
    for manifest in args.frozen:
        record = json.loads(manifest.read_text())
        paths = {ROOT / name: expected for name, expected in record["files"].items()}
        manifests[str(manifest)] = paths
        frozen_paths.update({p: digest(p) for p in paths})
    recipe = yaml.safe_load((source / "parameters.yaml").read_text())
    parameters = deepcopy(recipe["parameters"])
    parameters["parts"] = [p for p in parameters["parts"] if p["name"] != "bottle_body"]
    prototype = deepcopy(next(p for p in parameters["parts"] if p["name"] == "neck"))
    added = []
    for name, radius, half_height, position, orientation in [
        (
            "adjustment_knob",
            0.015,
            0.014,
            (0.048, -0.022, 0.347),
            (math.sqrt(0.5), math.sqrt(0.5), 0, 0),
        ),
        ("outlet_barb", 0.0045, 0.008, (0.045, 0, 0.324), (1, 0, 0, 0)),
        ("retaining_band", 0.045, 0.013, (0, 0, 0.120), (1, 0, 0, 0)),
    ]:
        part = {
            **deepcopy(prototype),
            "name": name,
            "half_size": [radius, radius, half_height],
            "position": list(position),
            "orientation_wxyz": list(orientation),
        }
        parameters["parts"].append(part)
        added.append(part)
    gauge = next(p for p in parameters["parts"] if p["name"] == "gauge_rim")
    gauge["position"] = [gauge["position"][i] + 0.0016 * FRONT[i] for i in range(3)]
    gauge["half_size"][2] = 0.0096  # Keep rear face at -8mm; front envelope reaches +11.2mm.
    mesh_record = {
        "name": "bottle_profile",
        "prim_path": "/Model/bottle_profile/geometry",
        "profile_rz_m": [list(p) for p in PROFILE],
        "radial_segments": SEGMENTS,
        "approximation": "none",
        "collision": True,
        "visible": False,
        "contact_offset_m": 0.0004,
        "physics_material": deepcopy(prototype["physics_material"]),
    }
    parameters["collision_meshes"] = [mesh_record]
    parameters["usd_path"] = "asset.usd"
    output.mkdir(parents=True, exist_ok=True)
    destination = output / "asset.usd"
    old = Usd.Stage.Open(str(source / "asset.usd"))
    assert old.GetRootLayer().Export(str(destination), args={"format": "usdc"})
    stage = Usd.Stage.Open(str(destination))
    stage.RemovePrim("/Model/bottle_body")
    stage.RemovePrim("/Model/gauge_rim")
    author_parts(stage, "/Model", [*added, gauge])
    points, faces = profile_mesh(PROFILE, SEGMENTS)
    topology_result = topology(points, faces)
    root = UsdGeom.Xform.Define(stage, "/Model/bottle_profile").GetPrim()
    UsdGeom.Imageable(root).MakeInvisible()
    mesh = UsdGeom.Mesh.Define(stage, mesh_record["prim_path"])
    mesh.CreatePointsAttr([Gf.Vec3f(*p) for p in points])
    mesh.CreateFaceVertexCountsAttr([len(f) for f in faces])
    mesh.CreateFaceVertexIndicesAttr([i for f in faces for i in f])
    mesh.CreateSubdivisionSchemeAttr("none")
    mesh.CreateOrientationAttr("rightHanded")
    UsdPhysics.CollisionAPI.Apply(mesh.GetPrim())
    UsdPhysics.MeshCollisionAPI.Apply(mesh.GetPrim()).CreateApproximationAttr("none")
    physx(
        mesh.GetPrim(),
        "PhysxCollisionAPI",
        {
            "physxCollision:contactOffset": (Sdf.ValueTypeNames.Float, 0.0004),
            "physxCollision:restOffset": (Sdf.ValueTypeNames.Float, 0),
        },
    )
    material = UsdShade.Material.Define(stage, "/Model/bottle_profile/Material")
    physics = UsdPhysics.MaterialAPI.Apply(material.GetPrim())
    physics.CreateStaticFrictionAttr(1.1)
    physics.CreateDynamicFrictionAttr(0.9)
    physics.CreateRestitutionAttr(0)
    UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(material, materialPurpose="physics")
    stage.GetRootLayer().Save()
    recipe["parameters"] = parameters
    (output / "parameters.yaml").write_text(yaml.safe_dump(recipe, sort_keys=False))
    metadata = json.loads((source / "metadata.json").read_text())
    metadata["physics"].update(
        collision_revision="profile_and_protrusions_v3", collision_meshes=[mesh_record]
    )
    metadata["geometry"].update(
        actual_size_m=[0.123, 0.120, 0.444],
        cylinder_body_diameter_m=0.086,
        pressure_gauge_diameter_m=0.100,
    )
    metadata["source"]["collision_generator"] = (
        "scripts/build_assets/limewater_cylinder_collision.py"
    )
    metadata["source"]["visual_reference_preserved"] = "designs/baseline/v2/cylinder.usdc"
    (output / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    before, after = visual_samples(old), visual_samples(stage)
    assert before == after, "Collision repair changed visible mesh geometry"
    chord_error = 0.043 * (1 - math.cos(math.pi / SEGMENTS))
    components = {}
    for name in (
        "gas_bottle",
        "retaining_band",
        "neck",
        "regulator_body",
        "adjustment_knob",
        "gauge_stalk",
        "gauge_rim",
        "gauge_face",
        "gauge_hub",
        "gauge_needle",
        "outlet_barb",
    ):
        distances = [
            min(
                [profile_distance(p) + chord_error]
                + [primitive_distance(p, part) for part in parameters["parts"]]
            )
            for p in after[name]
        ]
        components[name] = {
            "vertex_samples": len(distances),
            "max_uncovered_distance_bound_m": max(distances),
            "vertices_outside_0_5mm": sum(d > 0.0005 for d in distances),
        }
        assert not components[name]["vertices_outside_0_5mm"], name
    assert all(digest(p) == expected for p, expected in frozen_paths.items())
    report = {
        "success": True,
        "asset": str(destination),
        "topology": topology_result,
        "visual_geometry_identical": True,
        "radial_polygon_chord_error_bound_m": chord_error,
        "old_30mm_shoulder_overcoverage_removed": True,
        "physical_components": components,
        "frozen_files_unchanged": len(frozen_paths),
        "frozen_manifest_matches": {
            name: all(digest(p) == expected for p, expected in paths.items())
            for name, paths in manifests.items()
        },
        "collision_meshes_declared_in_parameters": parameters["collision_meshes"],
        "scope": "CPU USD/topology/surface coverage. Native physics, collision overlays and full-world planner verification remain integration checks.",
    }
    if args.audit:
        args.audit.write_text(json.dumps(report, indent=2) + "\n")
    if args.config_fragment:
        integration = deepcopy(parameters)
        integration["usd_path"] = str(destination)
        args.config_fragment.write_text(
            json.dumps(
                {
                    "entity_id": "cylinder",
                    "asset_id": recipe["asset_id"],
                    "parameters": integration,
                },
                indent=2,
            )
            + "\n"
        )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
