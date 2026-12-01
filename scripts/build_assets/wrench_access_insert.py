"""Cut finger access into an independent copy of the existing textured foam insert."""

import json
import shutil
from pathlib import Path

import numpy as np
import trimesh
import yaml
from pxr import Gf, Usd, UsdGeom, UsdPhysics, Vt


def main():
    root = Path(__file__).resolve().parents[2]
    family = root / "assets/models/furniture/toolbox_insert"
    source = family / "variants/black_foam/v2"
    target = family / "variants/wrench_access/v1"
    if target.exists():
        raise FileExistsError(target)
    target.mkdir(parents=True)
    if (source / "parts").exists():
        shutil.copytree(source / "parts", target / "parts")
    angle = np.deg2rad(55)
    axis = np.array([np.cos(angle), np.sin(angle)])
    rectangle = [
        np.array(p) for p in [(-0.045, -0.025), (0.045, -0.025), (0.045, 0.025), (-0.045, 0.025)]
    ]

    def clip(poly, limit, sign):
        result = []
        for a, b in zip(poly, poly[1:] + poly[:1]):
            av, bv = sign * (a @ axis - limit), sign * (b @ axis - limit)
            if av <= 1e-12:
                result.append(a)
            if (av < 0 < bv) or (bv < 0 < av):
                result.append(a + (b - a) * av / (av - bv))
        return result

    pieces = [
        (clip(rectangle, -0.020, 1), 0.08),
        (clip(clip(rectangle, -0.020, -1), 0.020, 1), 0.055),
        (clip(rectangle, 0.020, -1), 0.08),
    ]
    points, faces, indices = [], [], {}

    def vertex(p, z):
        key = tuple(round(float(x), 12) for x in (*p, z))
        if key not in indices:
            indices[key] = len(points)
            points.append(key)
        return indices[key]

    def wall(a, b, low, high):
        i, j, k, last = vertex(a, low), vertex(b, low), vertex(b, high), vertex(a, high)
        faces.extend([(i, j, k), (i, k, last)])

    for poly, height in pieces:
        for z, reverse in [(0, True), (height, False)]:
            ids = [vertex(p, z) for p in poly]
            for i in range(1, len(ids) - 1):
                face = (ids[0], ids[i], ids[i + 1])
                faces.append(tuple(reversed(face)) if reverse else face)
        for a, b in zip(poly, poly[1:] + poly[:1]):
            outer = any(
                abs(abs(a[i]) - h) < 1e-10 and abs(a[i] - b[i]) < 1e-10
                for i, h in [(0, 0.045), (1, 0.025)]
            )
            if outer:
                wall(a, b, 0, 0.055)
                if height > 0.055:
                    wall(a, b, 0.055, height)
            elif height > 0.055:
                wall(a, b, 0.055, height)
    shape = trimesh.Trimesh(points, faces, process=False)
    assert shape.is_watertight and shape.is_winding_consistent and shape.volume > 0
    stage = Usd.Stage.Open(str(source / "asset.usd"))
    stage.GetRootLayer().Export(str(target / "asset.usd"))
    stage = Usd.Stage.Open(str(target / "asset.usd"))
    stage.RemovePrim("/Model/tray")
    prim = stage.GetPrimAtPath("/Model/visual/textured/textured")
    inverse = UsdGeom.XformCache().GetLocalToWorldTransform(prim).GetInverse()
    mesh = UsdGeom.Mesh(prim)
    mesh.CreatePointsAttr([inverse.Transform(Gf.Vec3d(*p)) for p in points])
    mesh.CreateFaceVertexCountsAttr([3] * len(faces))
    mesh.CreateFaceVertexIndicesAttr([i for face in faces for i in face])
    mesh.GetNormalsAttr().Block()
    mesh.CreateSubdivisionSchemeAttr("none")
    mesh.CreateExtentAttr(UsdGeom.PointBased.ComputeExtent(mesh.GetPointsAttr().Get()))
    for pv in UsdGeom.PrimvarsAPI(prim).GetPrimvars():
        if pv.GetPrimvarName() == "st":
            pv.SetInterpolation("faceVarying")
            pv.Set(
                Vt.Vec2fArray(
                    [
                        Gf.Vec2f(points[i][0] * 15, points[i][2] * 15 + points[i][1] * 15)
                        for face in faces
                        for i in face
                    ]
                )
            )
            pv.BlockIndices()
    UsdPhysics.CollisionAPI.Apply(prim)
    UsdPhysics.MeshCollisionAPI.Apply(prim).CreateApproximationAttr("none")
    stage.GetRootLayer().Save()
    parameters = yaml.safe_load((source / "parameters.yaml").read_text())
    parameters["asset_id"] = "toolbox_insert_wrench_access"
    (target / "parameters.yaml").write_text(yaml.safe_dump(parameters, sort_keys=False))
    metadata = {
        "units": "m_kg_s",
        "functions": ["support", "finger_access"],
        "support_height_m": 0.08,
        "access_projection_interval_m": [-0.020, 0.020],
        "access_projection_axis_degrees": 55,
        "access_floor_z_m": 0.055,
        "source_variant": "black_foam/v2",
        "collision": "Exact static triangle mesh; no collider across the access channel",
        "acceptance": {"robot_execution": "not_checked"},
    }
    metadata.update(
        coordinate_convention={"frame": "asset_root", "units": "m", "quaternion_order": "WXYZ"},
        functional_regions={
            "support_surface": {
                "z_m": 0.08,
                "selection": "Inside footprint and outside channel projection interval",
            },
            "finger_access_channel": {
                "projection_axis_degrees": 55,
                "projection_interval_m": [-0.02, 0.02],
                "floor_z_m": 0.055,
                "support_top_z_m": 0.08,
            },
        },
        physics={
            "kind": "static_triangle_mesh",
            "collider_prim": "/Model/visual/textured/textured",
            "approximation": "none",
        },
    )
    (target / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    manifest = json.loads((source / "asset.json").read_text())
    manifest.update(
        asset_id="toolbox_insert_wrench_access",
        version=1,
        variant="wrench_access",
        metadata="metadata.json",
        author_script="scripts/build_assets/wrench_access_insert.py",
        acceptance={
            "collision_overlay": "not_checked",
            "functions": "not_checked",
            "robot_video": "not_checked",
        },
    )
    from scripts.build_assets.package import refresh_dependencies, write_json

    manifest["provenance"]["source_records"] = [
        "../../../designs/black_foam/" + Path(item).name
        for item in manifest["provenance"]["source_records"]
    ]
    design = family / "designs/wrench_access/adaptation.json"
    write_json(
        design,
        {
            "source_variant": "black_foam/v2",
            "support_height_m": 0.08,
            "finger_access_floor_z_m": 0.055,
            "channel_projection_axis_degrees": 55,
            "channel_projection_interval_m": [-0.02, 0.02],
            "construction": "Watertight static triangle mesh with retained source foam PBR",
        },
    )
    manifest["provenance"]["source_records"].append(
        "../../../designs/wrench_access/adaptation.json"
    )
    shutil.copy2(source / "designs/candidate_HUNYUAN3D_LICENSE.txt", target / "LICENSE.txt")
    manifest["provenance"]["license_notices"] = ["LICENSE.txt"]
    manifest["files"] = sorted(
        {str(p.relative_to(target)) for p in target.rglob("*") if p.is_file()} | {"asset.json"}
    )
    write_json(target / "asset.json", manifest)
    refresh_dependencies(target / "asset.json")
    print(target)


if __name__ == "__main__":
    main()
