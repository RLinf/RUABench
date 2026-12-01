"""Derive a 200 mm graspable bowl from the existing RoboDojo bowl, no new handle."""

import copy
import json
from pathlib import Path

import numpy as np
import yaml
from pxr import Gf, Usd, UsdGeom, UsdPhysics

repo = Path(__file__).resolve().parents[2]
source = repo / "assets/models/containers/bowl/variants/diameter_140/v6"
out = repo / "assets/models/containers/bowl/variants/diameter_200/v1"
out.mkdir(parents=True, exist_ok=True)
scale = 200 / 140
scale_xyz = [scale, scale, scale]
stage = Usd.Stage.CreateNew(str(out / "asset.usda"))
root = UsdGeom.Xform.Define(stage, "/Model")
root.GetPrim().GetReferences().AddReference("../../diameter_140/v6/asset.usd")
root.AddScaleOp().Set(Gf.Vec3f(*scale_xyz))
stage.SetDefaultPrim(root.GetPrim())
UsdGeom.SetStageMetersPerUnit(stage, 1)
UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
UsdPhysics.RigidBodyAPI.Apply(root.GetPrim()).CreateKinematicEnabledAttr(False)
UsdPhysics.MassAPI.Apply(root.GetPrim()).CreateMassAttr(0.5)
stage.GetRootLayer().Save()

data = yaml.safe_load((source / "parameters.yaml").read_text())
p = data["parameters"]
for part in p["parts"]:
    for key in ("half_size", "position"):
        part[key] = [v * scale_xyz[i] for i, v in enumerate(part[key])]
for key in ("half_size", "grasp_local_offset_m", "center_of_mass_m"):
    p[key] = [v * scale_xyz[i] for i, v in enumerate(p[key])]
p["loaded_grasp_finger_mid_local_m"] = [
    -0.1061128917425517,
    -0.0008944064739966617,
    0.09963491933434873,
]
p["loaded_grasp_hand_orientation_wxyz"] = [
    -0.12397854967082497,
    0.6983620696082712,
    -0.6984797087447623,
    0.09511178031814908,
]
for key in ("grasp_offset_m", "place_offset_m"):
    p[key] *= scale_xyz[2]
inertia = p["inertia_diagonal_kg_m2"]
second_moments = [(sum(inertia) / 2 - v) * scale_xyz[i] ** 2 for i, v in enumerate(inertia)]
p["inertia_diagonal_kg_m2"] = [
    (sum(second_moments) - v) * (0.5 / p["mass_kg"]) for v in second_moments
]
p["mass_kg"] = 0.5
p["usd_path"] = "asset.usda"
# Each native convex piece stays fully covered; avoid eight cells for tiny pieces.
p["mesh_attachment_min_cells"] = 1
# Refine only pieces whose enclosing spheres overhang the measured native bottom.
p["mesh_attachment_bottom_z_m"] = -7.934385084305206e-10
p["mesh_attachment_bottom_margin_m"] = 0.005
# Measure the actual native collision top at the centre: no guessed bowl floor.
cache = UsdGeom.XformCache()
heights = []
for prim in stage.Traverse():
    if not prim.IsA(UsdGeom.Mesh) or not prim.HasAPI(UsdPhysics.CollisionAPI):
        continue
    if not UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Get():
        continue
    mesh = UsdGeom.Mesh(prim)
    xf = cache.GetLocalToWorldTransform(prim)
    vertices = np.asarray([xf.Transform(Gf.Vec3d(*x)) for x in mesh.GetPointsAttr().Get()])
    indices = list(mesh.GetFaceVertexIndicesAttr().Get())
    cursor = 0
    for count in mesh.GetFaceVertexCountsAttr().Get():
        polygon = indices[cursor : cursor + count]
        cursor += count
        for i in range(1, count - 1):
            tri = vertices[[polygon[0], polygon[i], polygon[i + 1]]]
            a = np.column_stack((tri[1, :2] - tri[0, :2], tri[2, :2] - tri[0, :2]))
            if abs(np.linalg.det(a)) < 1e-12:
                continue
            u, v = np.linalg.solve(a, -tri[0, :2])
            if u >= -1e-8 and v >= -1e-8 and u + v <= 1 + 1e-8:
                heights.append(
                    float(tri[0, 2] + u * (tri[1, 2] - tri[0, 2]) + v * (tri[2, 2] - tri[0, 2]))
                )
if not heights:
    raise RuntimeError("Bowl centre has no collision support")
p["support_height_m"] = max(heights)
(out / "parameters.yaml").write_text(yaml.safe_dump(data, sort_keys=False))
metadata = json.loads((source / "metadata.json").read_text())
metadata["upstream_provenance"] = copy.deepcopy(metadata.get("provenance", {}))
metadata["provenance"] = {
    "source": "../../diameter_140/v6",
    "scale_xyz": scale_xyz,
    "mass_kg": 0.5,
    "author_script": "scripts/build_assets/serving_bowl.py",
    "changes": "Uniform 200 mm diameter, 85.7 mm tall bowl; original visual, texture and decomposed collision retained. No added handle.",
}
metadata["expert"] = {
    "rim_grasp": {
        "frame": "/Model",
        "position_m": p["grasp_local_offset_m"],
        "consumer": "BaseObject grasp_position / Manipulation grasp",
    },
    "loaded_grasp_pose": {
        "frame": "/Model",
        "reference_point": "finger_mid (not a surface contact point)",
        "finger_mid_position_m": p["loaded_grasp_finger_mid_local_m"],
        "hand_orientation_wxyz": p["loaded_grasp_hand_orientation_wxyz"],
        "tool_frame": "panda_hand",
        "clearance_convention": "Complete finger-mid target; consumer subtracts the skill's world-Z clearance before converting to tool offset, avoiding double addition.",
        "consumer": "CuttingTask.expert_step / loaded bowl grasp from table_support",
        "calibration": "W-U01 seed 0, full06 stable initial grasp at 6 seconds, remapped to loaded bowl pose; arbitrary layouts not validated.",
    },
    "interior_floor": {
        "frame": "/Model",
        "height_m": p["support_height_m"],
        "consumer": "BaseObject floor_z / half_to_plate",
    },
}
metadata["acceptance"] = {
    "collision_overlay": "pending",
    "functions": "pending",
    "robot_video": "Native W-U01 seed-0 success (large-banana-full09, 64.606 s); human review pending. See docs/source/development/asset-search-reports/task-45-expert-continuation.md.",
}
(out / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
(out / "asset.json").write_text(
    json.dumps(
        {
            "asset_id": "bowl_diameter_200",
            "family": "bowl",
            "variant": "diameter_200",
            "version": 1,
            "parameters": "parameters.yaml",
            "usd": "asset.usda",
            "dependencies": ["../../diameter_140/v6/asset.usd"],
            "author_script": "scripts/build_assets/serving_bowl.py",
        },
        indent=2,
    )
    + "\n"
)
print(
    json.dumps(
        {
            "size_m": [v * 2 for v in p["half_size"]],
            "grasp_local_m": p["grasp_local_offset_m"],
            "floor_m": p["support_height_m"],
        }
    )
)
