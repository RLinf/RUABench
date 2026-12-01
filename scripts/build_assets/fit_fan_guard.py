"""Fit the original wire guard inside the wooden fan outline in an isolated variant."""

import json
import os
from pathlib import Path

import numpy as np
import yaml
from pxr import Gf, Usd, UsdGeom

from rbench.env.scene.assets import AssetLibrary
from scripts.build_assets.package import refresh_dependencies, register

GUARD = "/Model/Source/E_body_3/fun_guard/P_a4707107b7cb245b"
AXIS = np.array([0.5240974256643347, 0.851658316704544, 0.0])
CENTER = np.array([0.0018533200145888634, 0.003011645023706905, 0.1623])
START_RADIUS_M = 0.151
RADIAL_BAND_M = 0.009


def fit(points, normals):
    delta = points - CENTER
    axial = delta @ AXIS
    plane = delta - axial[:, None] * AXIS
    radius = np.linalg.norm(plane, axis=1)
    direction = plane / np.maximum(radius[:, None], 1e-12)
    excess = np.maximum(radius - START_RADIUS_M, 0)
    fitted = START_RADIUS_M + RADIAL_BAND_M * excess / (RADIAL_BAND_M + excess)
    moved = radius > START_RADIUS_M
    fitted = np.where(moved, fitted, radius)
    result = CENTER + axial[:, None] * AXIS + fitted[:, None] * direction
    derivative = np.where(moved, (RADIAL_BAND_M / (RADIAL_BAND_M + excess)) ** 2, 1)
    scale = np.where(moved, fitted / np.maximum(radius, 1e-12), 1)
    radial_n = np.sum(normals * direction, axis=1)[:, None] * direction
    axial_n = (normals @ AXIS)[:, None] * AXIS
    tangent_n = normals - radial_n - axial_n
    normal = radial_n / derivative[:, None] + tangent_n / scale[:, None] + axial_n
    normal /= np.maximum(np.linalg.norm(normal, axis=1)[:, None], 1e-12)
    return result, normal, moved


def build(root):
    source = root / "assets/models/mechanisms/desk_fan/variants/artvip_wood_cylinder/v2"
    folder = source.parent.parent / "artvip_wood_cylinder_flush_guard/v1"
    folder.mkdir(parents=True, exist_ok=False)
    original = Usd.Stage.Open(str(source / "asset.usd"))
    old_mesh = UsdGeom.Mesh(original.GetPrimAtPath(GUARD))
    matrix = np.asarray(UsdGeom.XformCache().GetLocalToWorldTransform(old_mesh.GetPrim()))
    points = np.asarray(old_mesh.GetPointsAttr().Get(), dtype=float)
    normals = np.asarray(old_mesh.GetNormalsAttr().Get(), dtype=float)
    world = (np.c_[points, np.ones(len(points))] @ matrix)[:, :3]
    world_n = normals @ np.linalg.inv(matrix[:3, :3]).T
    world_n /= np.linalg.norm(world_n, axis=1)[:, None]
    fitted, fitted_n, moved = fit(world, world_n)
    local = (np.c_[fitted, np.ones(len(fitted))] @ np.linalg.inv(matrix))[:, :3]
    local_n = fitted_n @ matrix[:3, :3].T
    local_n /= np.linalg.norm(local_n, axis=1)[:, None]
    stage = Usd.Stage.CreateNew(str(folder / "asset.usd"))
    model = UsdGeom.Xform.Define(stage, "/Model").GetPrim()
    model.GetReferences().AddReference(os.path.relpath(source / "asset.usd", folder), "/Model")
    stage.SetDefaultPrim(model)
    UsdGeom.SetStageUpAxis(stage, "Z")
    UsdGeom.SetStageMetersPerUnit(stage, 1)
    body = UsdGeom.Mesh(original.GetPrimAtPath("/Model/Source/E_body_3/P_4bdd5d32f92e6c5b"))
    body_points = np.asarray(body.GetPointsAttr().Get())
    body_matrix = np.asarray(UsdGeom.XformCache().GetLocalToWorldTransform(body.GetPrim()))
    ground = float((np.c_[body_points, np.ones(len(body_points))] @ body_matrix)[:, 2].min())
    UsdGeom.Xformable(model).AddTranslateOp(opSuffix="supportAlignment").Set(
        Gf.Vec3d(0, 0, -ground)
    )
    mesh = UsdGeom.Mesh(stage.OverridePrim(GUARD))
    mesh.GetPointsAttr().Set([Gf.Vec3f(*p) for p in local])
    mesh.GetNormalsAttr().Set([Gf.Vec3f(*n) for n in local_n])
    mesh.GetExtentAttr().Set([Gf.Vec3f(*local.min(0)), Gf.Vec3f(*local.max(0))])
    stage.GetRootLayer().Save()
    parameters = yaml.safe_load((source / "parameters.yaml").read_text())
    parameters["parameters"]["wind_outlet"]["position_m"][2] -= ground
    for part in parameters["parameters"]["parts"]:
        part["position"][2] -= ground
    (folder / "parameters.yaml").write_text(yaml.safe_dump(parameters, sort_keys=False))
    metadata = json.loads((source / "metadata.json").read_text())
    metadata["visual"]["attributes"]["variant"] = "artvip_wood_cylinder_flush_guard"
    metadata.pop("native_probe", None)
    bound = (
        UsdGeom.BBoxCache(0, ["default", "render"]).ComputeWorldBound(model).ComputeAlignedRange()
    )
    metadata["geometry"]["bbox_m"] = [list(bound.GetMin()), list(bound.GetMax())]
    metadata["adaptation"] = {
        "scope": "Original guard vertices and normals only; wood, rotor, UV and material bindings inherited",
        "radial_start_m": START_RADIUS_M,
        "radial_limit_m": START_RADIUS_M + RADIAL_BAND_M,
        "changed_vertices": int(moved.sum()),
        "support_alignment_z_m": -ground,
    }
    (folder / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    manifest = json.loads((source / "asset.json").read_text())
    manifest.update(
        asset_id="desk_fan_artvip_wood_cylinder_flush_guard",
        version=1,
        variant="artvip_wood_cylinder_flush_guard",
        files=["asset.usd", "parameters.yaml", "metadata.json", "asset.json"],
    )
    manifest["provenance"]["adaptation"] = metadata["adaptation"]["scope"]
    manifest["provenance"]["generator"] = "scripts/build_assets/fit_fan_guard.py"
    (folder / "asset.json").write_text(json.dumps(manifest, indent=2) + "\n")
    refresh_dependencies(folder / "asset.json")
    register(AssetLibrary(root / "assets"), folder.relative_to(root / "assets"), manifest)
    print(folder)
    print(
        "changed vertices",
        int(moved.sum()),
        "maximum displacement m",
        np.linalg.norm(fitted - world, axis=1).max(),
    )
    return folder


if __name__ == "__main__":
    build(Path(__file__).resolve().parents[2])
