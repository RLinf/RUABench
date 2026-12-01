"""Package an actual EmbodiedGen cover mesh with measured grip and convex collisions."""

import argparse
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import trimesh
import yaml
from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade, Vt
from shapely.geometry import LineString
from shapely.ops import polygonize, unary_union

from scripts.build_assets.functional_metadata import complete_metadata


def section_shape(mesh, axis=0, coordinate=0):
    normal = np.eye(3)[axis]
    origin = normal * coordinate
    segments = trimesh.intersections.mesh_plane(mesh, normal, origin)
    keep = [i for i in range(3) if i != axis]
    lines = [
        LineString(np.round(segment[:, keep], 7))
        for segment in segments
        if np.linalg.norm(segment[1] - segment[0]) > 1e-8
    ]
    polygons = list(polygonize(lines))
    if not polygons:
        return unary_union([])
    probes = np.zeros((len(polygons), 3))
    probes[:, axis] = coordinate
    for i, polygon in enumerate(polygons):
        point = polygon.representative_point()
        probes[i, keep] = [point.x, point.y]
    # Polygonization also returns the interiors of hollow walls; preserve 3D solid parity.
    occupied = mesh.contains(probes)
    return unary_union([p for p, inside in zip(polygons, occupied) if inside])


def surface_mesh(stage, path, vertices, faces):
    mesh = UsdGeom.Mesh.Define(stage, path)
    mesh.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(np.asarray(vertices, dtype=np.float32)))
    mesh.CreateFaceVertexCountsAttr([3] * len(faces))
    mesh.CreateFaceVertexIndicesAttr(np.asarray(faces).reshape(-1).tolist())
    mesh.CreateSubdivisionSchemeAttr("none")
    mesh.CreateExtentAttr([Gf.Vec3f(*map(float, v)) for v in [vertices.min(0), vertices.max(0)]])
    return mesh


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--source", type=Path, required=True)
    ap.add_argument("--reference", type=Path, required=True)
    ap.add_argument("--variant", choices=["oval_handle", "fin_handle"], required=True)
    ap.add_argument("--threshold", type=float, default=0.003)
    ap.add_argument("--finger-origin-offset-m", type=float, default=0.035)
    ap.add_argument("--version", type=int, default=1)
    args = ap.parse_args()
    folder = (
        args.root.resolve()
        / f"assets/models/objects/box_lid/variants/{args.variant}/v{args.version}"
    )
    if folder.exists():
        raise FileExistsError(folder)
    raw = np.load(args.source / "generated_raw.npz")
    vertices, faces = raw["vertices"].astype(np.float64), raw["faces"].astype(np.int32)
    raw_bounds = np.array([vertices.min(0), vertices.max(0)])
    scale = np.array([0.224, 0.172, 0.055]) / np.ptp(vertices, axis=0)
    vertices = (vertices - raw_bounds.mean(0)) * scale
    vertices[:, 2] += 0.0275
    mesh = trimesh.Trimesh(vertices, faces, process=False)
    assert mesh.is_watertight and mesh.volume > 0 and np.isfinite(vertices).all()
    section = section_shape(mesh)
    grip_z = 0.04 if args.variant == "fin_handle" else 0.048
    cut = section.intersection(LineString([(-0.04, grip_z), (0.04, grip_z)]))
    assert not cut.is_empty and cut.geom_type in {"LineString", "MultiLineString"}
    low, high = cut.bounds[0], cut.bounds[2]
    width, center_y = high - low, (low + high) / 2
    assert 0.006 <= width <= 0.025
    gap_region = section.intersection(LineString([(center_y, 0.008), (center_y, grip_z)]))
    if args.variant != "fin_handle":
        assert not section.intersects(LineString([(-0.03, 0.027), (0.03, 0.027)])), (
            "Handle hole is closed"
        )
    print(
        json.dumps({"stage": "decompose", "variant": args.variant, "grip_width_m": width}),
        flush=True,
    )
    start = time.monotonic()
    adapted = args.source / "adapted_mesh.npz"
    collision_file = args.source / "collision_hulls.npz"
    np.savez_compressed(adapted, vertices=vertices, faces=faces)
    # CoACD and USD load conflicting native libraries in the deployed tool environment.
    # Keep collision computation in a separate process, with no runtime-loader changes.
    subprocess.run(
        [
            sys.executable,
            "-m",
            "scripts.build_assets.generated_cover_collision",
            str(adapted),
            str(collision_file),
            "--threshold",
            str(args.threshold),
        ],
        check=True,
    )
    collision_data = np.load(collision_file)
    hulls = [
        (collision_data[f"vertices_{i}"], collision_data[f"faces_{i}"])
        for i in range(int(collision_data["count"]))
    ]
    collision_sections = [section_shape(trimesh.Trimesh(v, f, process=False)) for v, f in hulls]
    collision_section = unary_union(collision_sections)
    if args.variant != "fin_handle":
        assert not collision_section.intersects(LineString([(-0.025, 0.027), (0.025, 0.027)])), (
            "Collision hull closes the handle opening"
        )
    collision_cut = collision_section.intersection(LineString([(-0.04, grip_z), (0.04, grip_z)]))
    assert not collision_cut.is_empty
    collision_low, collision_high = collision_cut.bounds[0], collision_cut.bounds[2]
    # The first and last intersections are the accessible contact surfaces.
    # Internal cavity walls are reported separately; the open carry-loop hole is checked above.
    surface_error = max(abs(collision_low - low), abs(collision_high - high))
    internal_section_error = cut.hausdorff_distance(collision_cut)
    assert surface_error <= 0.001, f"Grip collision surface error {surface_error} m"
    folder.mkdir(parents=True)
    (folder / "designs").mkdir()
    shutil.copy2(args.reference, folder / "designs/reference.png")
    generation = json.loads((args.source / "generation.json").read_text())
    generation = {k: v for k, v in generation.items() if k not in {"source", "input", "gpu"}}
    generation["input_image"] = "reference.png"
    (folder / "designs/generation.json").write_text(json.dumps(generation, indent=2) + "\n")
    stage = Usd.Stage.CreateNew(str(folder / "asset.usd"))
    root = UsdGeom.Xform.Define(stage, "/Object").GetPrim()
    stage.SetDefaultPrim(root)
    UsdGeom.SetStageMetersPerUnit(stage, 1)
    UsdGeom.SetStageUpAxis(stage, "Z")
    UsdPhysics.RigidBodyAPI.Apply(root).CreateRigidBodyEnabledAttr(True)
    UsdPhysics.MassAPI.Apply(root).CreateMassAttr(0.08)
    visual = surface_mesh(stage, "/Object/Visual/GeneratedCover", vertices, faces)
    color = (0.64, 0.71, 0.78) if args.variant == "oval_handle" else (0.79, 0.77, 0.70)
    material = UsdShade.Material.Define(stage, "/Object/Material")
    shader = UsdShade.Shader.Define(stage, "/Object/Material/Surface")
    shader.CreateIdAttr("UsdPreviewSurface")
    shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*color))
    shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.55)
    material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
    UsdShade.MaterialBindingAPI.Apply(visual.GetPrim()).Bind(material)
    for i, (v, f) in enumerate(hulls):
        collision = surface_mesh(
            stage, f"/Object/Collision/Hull_{i:03d}", np.asarray(v), np.asarray(f)
        )
        UsdPhysics.CollisionAPI.Apply(collision.GetPrim()).CreateCollisionEnabledAttr(True)
        UsdPhysics.MeshCollisionAPI.Apply(collision.GetPrim()).CreateApproximationAttr("convexHull")
        collision.MakeInvisible()
    stage.GetRootLayer().Save()
    parameters = {
        "asset_id": "template/compound",
        "parameters": {
            "usd_path": "asset.usd",
            "half_size": [0.112, 0.086, 0.0275],
            "mass_kg": 0.08,
            "grasp_local_offset_m": [0, center_y, grip_z + args.finger_origin_offset_m],
            "grasp_offset_m": grip_z + args.finger_origin_offset_m,
            "place_offset_m": 0.03,
            "robot_contact": True,
            "collider_contacts": True,
            "contact_target": True,
            "parts": [
                {
                    "name": "cover_bounds",
                    "position": [0, 0, 0.0275],
                    "half_size": [0.112, 0.086, 0.0275],
                    "visible": False,
                    "collision": False,
                    "color": list(color),
                }
            ],
        },
    }
    (folder / "parameters.yaml").write_text(yaml.safe_dump(parameters, sort_keys=False))
    metadata = {
        "bounds_local_m": [[-0.112, -0.086, 0], [0.112, 0.086, 0.055]],
        "raw_bounds": raw_bounds.tolist(),
        "affine_scale": scale.tolist(),
        "raw_center": raw_bounds.mean(0).tolist(),
        "z_translation_after_center_m": 0.0275,
        "grasp": {
            "surface_center_m": [0, center_y, grip_z],
            "width_m": width,
            "finger_origin_above_surface_m": args.finger_origin_offset_m,
            "closing_axis": "local_y",
            "pre_grasp_opening_m": 0.05,
            "hole_present": args.variant != "fin_handle",
        },
        "collision": {
            "method": "CoACD",
            "requested_concavity_threshold": args.threshold,
            "hulls": len(hulls),
            "hull_budget_reached": len(hulls) == 128,
            "max_hull_vertices": max(len(v) for v, _ in hulls),
            "grip_surface_error_m": surface_error,
            "internal_cavity_section_error_m": internal_section_error,
            "center_handle_opening_preserved": args.variant != "fin_handle",
            "seconds": time.monotonic() - start,
        },
        "source_geometry_replaced": False,
        "physical_assumption": "80 g rigid cover retained from the previous functional lid; inertia computed from collision geometry, not generated placeholder inertia",
        "center_vertical_occupied_length_m": gap_region.length,
        "generated_handle_interior": "hollow walls retained; sections use 3D inside/outside parity",
    }
    metadata = complete_metadata(stage, metadata, parameters["parameters"])
    (folder / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    (folder / "SOURCE_NOTICES.txt").write_text(
        "Generator: Horizon Robotics EmbodiedGen (Apache-2.0 code).\n"
        "https://github.com/HorizonRobotics/EmbodiedGen\n"
        "Backend: Microsoft TRELLIS-image-large (MIT code).\n"
        "https://github.com/microsoft/TRELLIS\n"
        "Geometry was generated from the approved image, then calibrated by the recorded affine transform.\n"
        "The reference image and portable inference record are retained in designs/.\nThe original GLB and raw generation outputs remain in the external --source workspace.\nCode licenses describe generator code; generated-output rights are not relicensed.\n"
    )
    generation = json.loads((args.source / "generation.json").read_text())
    manifest = {
        "asset_id": "storage_lid_" + args.variant,
        "version": args.version,
        "category": "objects",
        "family": "box_lid",
        "variant": args.variant,
        "units": "m_kg_s",
        "usd": "asset.usd",
        "parameters": "parameters.yaml",
        "metadata": "metadata.json",
        "dependencies": [],
        "provenance": {
            "generator": "EmbodiedGen",
            "backend": generation["backend"],
            "revision": generation["embodiedgen_commit"],
            "seed": generation["seed"],
            "reference_sha256": generation["input_sha256"],
            "adaptation": "Affine size calibration of actual generated mesh; uniform matte finish; convex decomposition from that same mesh. No procedural handle or substitute plate.",
            "code_source": "https://github.com/HorizonRobotics/EmbodiedGen",
            "runtime_physics": "CPU PhysX",
        },
        "acceptance": {"status": "candidate", "robot_video": "not_checked"},
    }
    manifest["files"] = sorted(
        ["asset.json", *(str(p.relative_to(folder)) for p in folder.rglob("*") if p.is_file())]
    )
    (folder / "asset.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps({"package": str(folder), "metadata": metadata}), flush=True)


if __name__ == "__main__":
    main()
