"""Separate sample liquid display from vessel walls without changing its physics."""

import json
import shutil

from pxr import Gf, Usd, UsdGeom, UsdPhysics

from scripts.build_assets.mixing_assets import ROOT
from scripts.build_assets.package import refresh_dependencies
from scripts.build_assets.pipetting_assets import register


def build(source):
    target = source.parent / "v2"
    if target.exists():
        raise FileExistsError(target)
    shutil.copytree(source, target)
    stage = Usd.Stage.Open(str(target / "asset.usd"))
    liquid = stage.GetPrimAtPath("/Model/liquid")
    assert not any(p.HasAPI(UsdPhysics.CollisionAPI) for p in Usd.PrimRange(liquid))
    # The old cube's +/-24 mm sides coincide with the glass inner faces.
    # Inset only its visual sides by 0.4 mm. Keep the top at the original
    # volume-derived height, and omit the hidden bottom coplanar with the floor.
    geometry = stage.GetPrimAtPath("/Model/liquid/geometry")
    geometry.SetTypeName("Mesh")
    mesh = UsdGeom.Mesh(geometry)
    mesh.ClearXformOpOrder()
    x = 0.0236
    z = 0.001
    mesh.CreatePointsAttr(
        [
            Gf.Vec3f(-x, -x, -z),
            Gf.Vec3f(x, -x, -z),
            Gf.Vec3f(x, x, -z),
            Gf.Vec3f(-x, x, -z),
            Gf.Vec3f(-x, -x, z),
            Gf.Vec3f(x, -x, z),
            Gf.Vec3f(x, x, z),
            Gf.Vec3f(-x, x, z),
        ]
    )
    mesh.CreateFaceVertexCountsAttr([4] * 5)
    mesh.CreateFaceVertexIndicesAttr(
        [
            4,
            5,
            6,
            7,
            0,
            1,
            5,
            4,
            1,
            2,
            6,
            5,
            2,
            3,
            7,
            6,
            3,
            0,
            4,
            7,
        ]
    )
    mesh.CreateSubdivisionSchemeAttr("none")
    mesh.CreateDoubleSidedAttr(False)
    stage.GetRootLayer().Save()
    metadata = json.loads((target / "metadata.json").read_text())
    metadata["visual"]["liquid_display"] = {
        "side_clearance_m": 0.0004,
        "hidden_bottom_face": "omitted to avoid floor coplanarity",
        "scope": "visual only; physical area, volume and surface height unchanged",
    }
    (target / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    manifest = json.loads((target / "asset.json").read_text())
    manifest.update(version=2, author_script="scripts/build_assets/capped_liquid_display.py")
    manifest["acceptance"] = dict(
        collision_overlay="unchanged_from_v1", functions="not_checked", robot_video="not_checked"
    )
    (target / "asset.json").write_text(json.dumps(manifest, indent=2) + "\n")
    refresh_dependencies(target / "asset.json")
    return target


def main():
    family = ROOT / "assets/models/containers/capped_sample_vessel/variants"
    bundles = [build(source) for source in sorted(family.glob("*/v1"))]
    register(bundles)
    print(f"Built {len(bundles)} optical corrections; no collision or parameters changed")


if __name__ == "__main__":
    main()
