"""Remove hidden coplanar liquid faces while preserving vessel physics."""

import argparse
import json
import shutil

import yaml
from pxr import Gf, Usd, UsdGeom, UsdPhysics

from scripts.build_assets.mixing_assets import ROOT
from scripts.build_assets.package import refresh_dependencies
from scripts.build_assets.pipetting_assets import register


def remove_bottom(stage, part):
    prim = stage.GetPrimAtPath(f"/Model/{part}")
    assert not any(p.HasAPI(UsdPhysics.CollisionAPI) for p in Usd.PrimRange(prim))
    geometry = stage.GetPrimAtPath(f"/Model/{part}/geometry")
    if geometry.GetTypeName() == "Cube":
        x, y, z = geometry.GetAttribute("xformOp:scale").Get()
        geometry.SetTypeName("Mesh")
        mesh = UsdGeom.Mesh(geometry)
        mesh.ClearXformOpOrder()
        mesh.CreatePointsAttr(
            [
                Gf.Vec3f(-x, -y, -z),
                Gf.Vec3f(x, -y, -z),
                Gf.Vec3f(x, y, -z),
                Gf.Vec3f(-x, y, -z),
                Gf.Vec3f(-x, -y, z),
                Gf.Vec3f(x, -y, z),
                Gf.Vec3f(x, y, z),
                Gf.Vec3f(-x, y, z),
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
    else:
        mesh = UsdGeom.Mesh(geometry)
        points = mesh.GetPointsAttr().Get()
        bottom = min(p[2] for p in points)
        counts = mesh.GetFaceVertexCountsAttr().Get()
        indices = mesh.GetFaceVertexIndicesAttr().Get()
        normals = mesh.GetNormalsAttr().Get()
        kept_counts, kept_indices, kept_normals = [], [], []
        start = 0
        removed = 0
        for count in counts:
            face = indices[start : start + count]
            if all(abs(points[i][2] - bottom) < 1e-8 for i in face):
                removed += 1
            else:
                kept_counts.append(count)
                kept_indices.extend(face)
                if normals:
                    assert mesh.GetNormalsInterpolation() == "faceVarying"
                    kept_normals.extend(normals[start : start + count])
            start += count
        assert removed == 1
        mesh.CreateFaceVertexCountsAttr(kept_counts)
        mesh.CreateFaceVertexIndicesAttr(kept_indices)
        if normals:
            mesh.CreateNormalsAttr(kept_normals)
    mesh.CreateSubdivisionSchemeAttr("none")
    mesh.CreateDoubleSidedAttr(False)


def build(source, version, part):
    folder = source.parent / f"v{version}"
    if folder.exists():
        raise FileExistsError(folder)
    shutil.copytree(source, folder)
    stage = Usd.Stage.Open(str(folder / "asset.usd"))
    remove_bottom(stage, part)
    stage.GetRootLayer().Save()
    metadata = json.loads((folder / "metadata.json").read_text())
    metadata["visual"]["liquid_display"] = {
        "hidden_bottom_face": "omitted to avoid coplanarity with the vessel floor",
        "scope": "visual only; top height, parameters and physics unchanged",
    }
    (folder / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    manifest = json.loads((folder / "asset.json").read_text())
    manifest.update(version=version, author_script="scripts/build_assets/liquid_surface_display.py")
    manifest["acceptance"] = dict(
        collision_overlay="unchanged_from_source",
        functions="not_checked",
        robot_video="not_checked",
    )
    (folder / "asset.json").write_text(json.dumps(manifest, indent=2) + "\n")
    refresh_dependencies(folder / "asset.json")
    return folder


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--contact-base", action="store_true")
    args = parser.parse_args()
    if args.contact_base:
        bundles = []
        family = ROOT / "assets/models/containers/transfer_beaker/variants"
        for source in sorted(family.glob("*/v3")):
            folder = source.parent / "v4"
            if folder.exists():
                raise FileExistsError(folder)
            shutil.copytree(source, folder)
            stage = Usd.Stage.Open(str(folder / "asset.usd"))
            mesh = UsdGeom.Mesh(stage.GetPrimAtPath("/Model/glass/geometry"))
            points = mesh.GetPointsAttr().Get()
            bottom = min(p[2] for p in points)
            # The visible underside rests on the same plane as the table.
            # Keep physical contact and the inner floor unchanged; separate
            # only the underside rendering by a submillimetre clearance.
            mesh.GetPointsAttr().Set(
                [
                    Gf.Vec3f(p[0], p[1], p[2] + 0.0003) if abs(p[2] - bottom) < 1e-8 else p
                    for p in points
                ]
            )
            stage.GetRootLayer().Save()
            metadata = json.loads((folder / "metadata.json").read_text())
            metadata["visual"]["contact_base_clearance_m"] = 0.0003
            (folder / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
            manifest = json.loads((folder / "asset.json").read_text())
            manifest["version"] = 4
            (folder / "asset.json").write_text(json.dumps(manifest, indent=2) + "\n")
            refresh_dependencies(folder / "asset.json")
            bundles.append(folder)
        register(bundles)
        print("Built", len(bundles), "visual contact-base corrections")
        return
    bundles = []
    for source in sorted((ROOT / "assets/models/containers/transfer_beaker/variants").glob("*/v1")):
        # Only the 100 mL family used by leak tasks; retain 25 mL variants.
        if source.parent.name.startswith("25ml_"):
            continue
        if (source.parent / "v2").exists():
            source = source.parent / "v2"
        bundles.append(build(source, 3, "liquid"))
    for source in sorted((ROOT / "assets/models/containers/drain_tray/variants").glob("*/v1")):
        bundles.append(build(source, 2, "water"))
    source = ROOT / "assets/shared/effects/liquid_flow/leak/v1"
    target = source.parent / "v2"
    if target.exists():
        raise FileExistsError(target)
    shutil.copytree(source, target)
    params = yaml.safe_load((target / "parameters.yaml").read_text())
    params["parameters"]["liquid_patch"] = {
        "volume_linked_thickness": True,
        "surface_z_m": 0.8,
        "base_half_height_m": 0.0008,
        "optical_depth_m": 0.004,
    }
    (target / "parameters.yaml").write_text(yaml.safe_dump(params, sort_keys=False))
    # This existing shared effect is selected directly, outside the manufactured catalog.
    if (target / "asset.json").exists():
        manifest = json.loads((target / "asset.json").read_text())
        manifest.update(version=2, author_script="scripts/build_assets/liquid_surface_display.py")
        (target / "asset.json").write_text(json.dumps(manifest, indent=2) + "\n")
        refresh_dependencies(target / "asset.json")
    register(bundles)
    print("Built", len(bundles), "vessel display corrections and a volume-linked puddle candidate")


if __name__ == "__main__":
    main()
