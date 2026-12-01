import argparse
import json
import shutil
from pathlib import Path

from pxr import Gf, Usd, UsdGeom, UsdPhysics

parser = argparse.ArgumentParser()
parser.add_argument("--source", type=Path, required=True)
source = parser.parse_args().source
ROOT = Path(__file__).resolve().parents[2]
out = ROOT / "assets/models/furniture/three_drawer_cabinet/variants/artvip_original_bay/v1"
out.mkdir(parents=True, exist_ok=True)
shutil.copytree(source, out / "source", dirs_exist_ok=True)
s = Usd.Stage.Open(str(out / "source/model_table.usd"))
s.Flatten().Export(str(out / "asset.usda"))
s = Usd.Stage.Open(str(out / "asset.usda"))
# Flatten preserves resolved source paths; rewrite those to packaged relative paths.
layer = s.GetRootLayer()
text = layer.ExportToString()
text = text.replace(str(out / "source") + "/", "source/")
layer.ImportFromString(text)
keep = {
    "E_Component376_11",
    "E_Component377_12",
    "E_Component378_13",
    "E_Component379_14",
    "E_Component380_16",
    "FixedJoint",
}
body = s.GetPrimAtPath("/root/E_body_8")
for p in list(body.GetChildren()):
    if p.GetName() not in keep:
        s.RemovePrim(p.GetPath())
# Compress base/top across original unused storage bay; side walls and drawers unchanged.
cache = UsdGeom.XformCache()
old_lo = -0.444735
old_hi = 0.526269
new_lo = -0.108273
for name in ["E_Component377_12", "E_Component379_14", "E_Component380_16"]:
    for p in Usd.PrimRange(s.GetPrimAtPath("/root/E_body_8/" + name)):
        if not p.IsA(UsdGeom.Mesh):
            continue
        m = UsdGeom.Mesh(p)
        world = cache.GetLocalToWorldTransform(p)
        inv = world.GetInverse()
        pts = []
        for v in m.GetPointsAttr().Get():
            w = world.Transform(Gf.Vec3d(v))
            w[1] = new_lo + (w[1] - old_lo) * (old_hi - new_lo) / (old_hi - old_lo)
            pts.append(Gf.Vec3f(inv.Transform(w)))
        m.GetPointsAttr().Set(pts)
        m.CreateExtentAttr(UsdGeom.PointBased.ComputeExtent(pts))
# Keep native metres and source joint frame; don't silently rescale the dynamic mechanism.
# Positioning/robot integration must transform fixed anchor consistently before runtime use.
s.GetRootLayer().Save()
j = [str(p.GetPath()) for p in s.Traverse() if p.IsA(UsdPhysics.PrismaticJoint)]
assert len(j) == 3
meta = {
    "source": "X-Humanoid/ArtVIP Articulated_objects/small_furniture/table/table",
    "revision": "d22f2095bc9db29fdd4b60f4a3c4f8177e1f5e9e",
    "license": "Apache-2.0",
    "adaptation": "Removed desk worktop/leg/unused side bay; narrowed original top/base across bay. Native metric scale retained to preserve joint frames.",
    "joints": j,
    "functional_status": "Authored original three-slider mechanism preserved; physical full travel and runtime registration not yet validated.",
    "author_script": "scripts/build_assets/three_drawer_cabinet.py",
    "limitations": [
        "Native source coordinates retained, not yet a positioned runtime asset.",
        "SDF contact cooking/full payload clearance remains to validate.",
        "No fixed-camera observation claim or robot success.",
    ],
}
(out / "metadata.json").write_text(json.dumps(meta, indent=2))
(out / "SOURCE.md").write_text(
    "# ArtVIP three-drawer bay\n\nSource: https://huggingface.co/datasets/X-Humanoid/ArtVIP/tree/d22f2095bc9db29fdd4b60f4a3c4f8177e1f5e9e/Articulated_objects/small_furniture/table/table\n\nDataset Apache-2.0 declaration. Original source and texture retained in source/. Cabinet bay adaptation only, not accepted robot-ready asset.\n"
)
print(out / "asset.usda")
