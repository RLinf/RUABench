"""Preserve the source blade; give the thin source handle a physical overmold."""

import json
from pathlib import Path

import yaml
from pxr import Gf, Usd, UsdGeom, UsdPhysics, UsdShade

repo = Path(__file__).resolve().parents[2]
base = repo / "assets/models/tools/knife/variants"
out = base / "robocasa_22_grip/v3"
out.mkdir(parents=True, exist_ok=True)
s = Usd.Stage.CreateNew(str(out / "asset.usda"))
root = UsdGeom.Xform.Define(s, "/Model").GetPrim()
root.GetReferences().AddReference("../../robocasa_22_upright/v1/asset.usda")
s.SetDefaultPrim(root)
UsdGeom.SetStageMetersPerUnit(s, 1)
UsdGeom.SetStageUpAxis(s, UsdGeom.Tokens.z)
c = UsdGeom.Cube.Define(s, "/Model/HandleOvermold")
c.CreateSizeAttr(1)
c.AddTranslateOp().Set(Gf.Vec3d(-0.065, 0, 0))
c.AddScaleOp().Set(Gf.Vec3f(0.070, 0.020, 0.024))
c.CreateDisplayColorAttr([(0.055, 0.045, 0.035)])
UsdPhysics.CollisionAPI.Apply(c.GetPrim())
s.GetRootLayer().Save()
p = yaml.safe_load((base / "robocasa_22_upright/v1/parameters.yaml").read_text())
p["parameters"]["half_size"][1] = 0.010
p["parameters"]["grasp_local_offset_m"] = [-0.065, 0, 0.008]
# Steel blade and rubber grip must not share the same friction material.
p["parameters"].pop("physics_material", None)
for name, static, dynamic in [("BladePhysics", 0.25, 0.2), ("GripPhysics", 1.2, 1.0)]:
    mat = UsdShade.Material.Define(s, "/Model/" + name)
    api = UsdPhysics.MaterialAPI.Apply(mat.GetPrim())
    api.CreateStaticFrictionAttr(static)
    api.CreateDynamicFrictionAttr(dynamic)
    api.CreateRestitutionAttr(0)
blade_paths = {"/Model/" + v for v in p["parameters"]["blade_colliders"]}
for prim in s.Traverse():
    if prim.HasAPI(UsdPhysics.CollisionAPI):
        name = "BladePhysics" if str(prim.GetPath()) in blade_paths else "GripPhysics"
        UsdShade.MaterialBindingAPI.Apply(prim).Bind(
            UsdShade.Material.Get(s, "/Model/" + name), materialPurpose="physics"
        )
s.GetRootLayer().Save()
(out / "parameters.yaml").write_text(yaml.safe_dump(p, sort_keys=False))
meta = json.loads((base / "robocasa_22_upright/v1/metadata.json").read_text())
meta["geometry"]["half_size"] = p["parameters"]["half_size"]
meta["active"]["functional"]["handle_grasp"]["frame"] = [[-0.065, 0, 0.008, 1, 0, 0, 0]]
meta["active"]["functional"]["handle_grasp"]["reference_frame"] = "/Model"
meta["active"]["functional"]["handle_grasp"]["consumer"] = (
    "parameters.grasp_local_offset_m -> BaseObject.grasp_position -> Manipulation"
)
meta["physics"]["materials"] = {
    "blade": {"static_friction": 0.25, "dynamic_friction": 0.2},
    "grip": {"static_friction": 1.2, "dynamic_friction": 1.0},
}
meta["upstream_provenance"] = meta["provenance"].copy()
meta["provenance"] = {
    "source": "../../robocasa_22_upright/v1",
    "author_script": "scripts/build_assets/knife_grip.py",
    "changes": "Original open-source blade/handle preserved; 70x20x24mm flat anti-roll physical handle overmold added to improve real grasp torque stability.",
}
meta["visual"]["usd"] = "asset.usda"
meta["physics"]["colliders"] = meta["physics"].get("colliders", []) + ["/Model/HandleOvermold"]
(out / "metadata.json").write_text(json.dumps(meta, indent=2) + "\n")
