"""Offline W-U03 screwdriver refinement with unchanged legacy physics interfaces."""

import argparse
import copy
import json
from pathlib import Path

import yaml
from pxr import Gf, Sdf, Usd, UsdGeom, UsdShade

from scripts.build_assets.package import refresh_dependencies, write_json

ROOT = Path(__file__).resolve().parents[2]
SOURCE = "assets/models/objects/compound/variants/part1_0143/v1"
TARGET = "assets/models/objects/compound/variants/flat_grip_legacy/v1"


def material(stage, name, color, metallic, roughness):
    mat = UsdShade.Material.Define(stage, "/Model/Looks/" + name)
    shader = UsdShade.Shader.Define(stage, str(mat.GetPath()) + "/Surface")
    shader.CreateIdAttr("UsdPreviewSurface")
    shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*color))
    shader.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(metallic)
    shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(roughness)
    mat.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
    return mat


def section_mesh(stage, name, stations, mat):
    """Closed eight-sided axial sections; actual geometry, not surface decals."""
    points = []
    for x, y, z, bevel in stations:
        points += [
            Gf.Vec3f(x, a, b)
            for a, b in (
                (-y, -z + bevel),
                (-y + bevel, -z),
                (y - bevel, -z),
                (y, -z + bevel),
                (y, z - bevel),
                (y - bevel, z),
                (-y + bevel, z),
                (-y, z - bevel),
            )
        ]
    faces = [list(reversed(range(8))), list(range(len(points) - 8, len(points)))]
    for base in range(0, len(points) - 8, 8):
        faces += [
            [base + j, base + (j + 1) % 8, base + (j + 1) % 8 + 8, base + j + 8] for j in range(8)
        ]
    mesh = UsdGeom.Mesh.Define(stage, "/Model/refined_visual/" + name)
    mesh.CreatePointsAttr(points)
    mesh.CreateFaceVertexCountsAttr([len(f) for f in faces])
    mesh.CreateFaceVertexIndicesAttr([i for f in faces for i in f])
    mesh.CreateSubdivisionSchemeAttr("none")
    mesh.CreateExtentAttr(UsdGeom.PointBased(mesh).ComputeExtent(points))
    UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(mat)


def build(root=ROOT):
    source, target = root / SOURCE, root / TARGET
    if target.exists():
        raise FileExistsError(target)
    old = json.loads((source / "asset.json").read_text())
    target.mkdir(parents=True)
    stage = Usd.Stage.Open(str(source / "asset.usd"))
    stage.Export(str(target / "asset.usd"))
    stage = Usd.Stage.Open(str(target / "asset.usd"))
    for name in ("body", "body_shaft"):
        UsdGeom.Imageable(stage.GetPrimAtPath(f"/Model/{name}/geometry")).MakeInvisible()
    grip = material(stage, "RefinedPolymer", (0.19, 0.27, 0.33), 0.0, 0.48)
    metal = material(stage, "RefinedSteel", (0.65, 0.70, 0.74), 0.88, 0.28)
    section_mesh(
        stage,
        "flat_grip",
        [
            (-0.060, 0.010, 0.014, 0.002),
            (-0.054, 0.012, 0.016, 0.002),
            (-0.030, 0.012, 0.016, 0.0002),
            (0.030, 0.012, 0.016, 0.0002),
            (0.050, 0.012, 0.016, 0.002),
            (0.055, 0.010, 0.014, 0.002),
        ],
        grip,
    )
    section_mesh(
        stage,
        "shoulder_ferrule",
        [(0.050, 0.010, 0.014, 0.001), (0.060, 0.010, 0.014, 0.001)],
        metal,
    )
    section_mesh(
        stage,
        "steel_shank",
        [
            (0.057, 0.004, 0.005, 0.0004),
            (0.090, 0.004, 0.005, 0.0004),
            (0.097, 0.0035, 0.0045, 0.0004),
        ],
        metal,
    )
    stage.GetRootLayer().Save()
    p = copy.deepcopy(old["recipe"]["parameters"])
    p["usd_path"] = "asset.usd"
    (target / "parameters.yaml").write_text(
        yaml.safe_dump({"asset_id": "template/compound", "parameters": p}, sort_keys=False)
    )
    manifest = copy.deepcopy(old)
    manifest.update(
        asset_id="flat_grip_legacy",
        category="tools",
        parameters="parameters.yaml",
        files=["asset.usd", "parameters.yaml", "metadata.json"],
    )
    manifest["recipe"]["parameters"] = p
    manifest["provenance"] = {
        "source": SOURCE,
        "license": "Apache-2.0",
        "authoring": "python -m scripts.build_assets.screwdriver_assets",
        "change": "faceted flat-grip overmould, shoulder ferrule and steel shank; original collider geometry/material/body ownership and physics parameters retained",
    }
    write_json(target / "asset.json", manifest)
    write_json(
        target / "metadata.json",
        {
            "geometry": {
                "dimensions_m": [0.157, 0.024, 0.032],
                "frame": "asset local; metres; +Z up; WXYZ",
                "grasp_land": "central |x| <= 30mm; y=+/-12mm planar lands; original grip target unchanged",
                "collision_approximation": "original two boxes retained; up to 2mm end/corner relief; 0.2mm central corner bevel; no cavity or new tool engagement claimed",
            },
            "physics": {
                "mass_kg": p["mass_kg"],
                "inertia_diagonal_kg_m2": p["inertia_diagonal_kg_m2"],
                "status": "legacy values preserved, not recalibrated",
            },
            "visual": {
                "attributes": {
                    "design": "flat_grip_faceted",
                    "texture": "solid_PBR_no_image",
                    "color": "inherited graphite and steel",
                }
            },
            "active": {
                "contact_records": [
                    {
                        "owner": "/Model",
                        "parts": ["/Model/body/geometry"],
                        "frame": "asset local; metres; WXYZ",
                        "action": "existing parallel-jaw grasp and recess placement",
                        "position_m": None,
                        "orientation_wxyz": None,
                        "tolerance": {"position_m": None, "angle_rad": None},
                        "consumer": None,
                    }
                ]
            },
            "acceptance": {
                "collision_overlay": "not_checked_in_Isaac",
                "functions": "pending",
                "robot_video": "pending",
            },
            "scope": "current implemented W-U03 sorting, NOT captive-fastener specification; existing independent proposal retained",
        },
    )
    refresh_dependencies(target / "asset.json")
    return target


if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__).parse_args()
    print(build())
