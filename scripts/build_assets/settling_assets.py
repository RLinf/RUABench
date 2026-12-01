"""Reuse pipetting glass and native liquid operations for visible sedimentation."""

import argparse
import json
import shutil

import yaml
from pxr import Gf, Sdf, Usd, UsdGeom

from scripts.build_assets.mixing_assets import COLORS, DESIGNS, ROOT, optical, part
from scripts.build_assets.package import refresh_dependencies
from scripts.build_assets.pipetting_assets import register


def build(design, color, collection=False):
    family = "sample_beaker" if collection else "sedimentation_beaker"
    size = "50ml" if collection else "200ml"
    source = (
        ROOT
        / f"assets/models/containers/pipetting_beaker/variants/{size}_{design}_clear_{color}/v1"
    )
    folder = ROOT / f"assets/models/containers/{family}/variants/{design}_clear_{color}/v1"
    folder.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source / "asset.usd", folder / "asset.usd")
    params = yaml.safe_load((source / "parameters.yaml").read_text())["parameters"]
    meta = json.loads((source / "metadata.json").read_text())
    meta["visual"]["attributes"].pop("size")
    params["liquid_vessel"].pop("indicator")
    stage = Usd.Stage.Open(str(folder / "asset.usd"))
    if collection:
        # A 25 mL receiver makes a 4--6 mL sample legible without a narrow tube.
        scale = 0.75
        for prim in stage.Traverse():
            if prim.IsA(UsdGeom.Mesh):
                mesh = UsdGeom.Mesh(prim)
                liquid = prim.GetPath().pathString == "/Model/liquid/geometry"
                mesh.GetPointsAttr().Set(
                    [
                        Gf.Vec3f(p[0] * scale, p[1] * scale, p[2] * (1 if liquid else scale))
                        for p in mesh.GetPointsAttr().Get()
                    ]
                )
                uv = UsdGeom.PrimvarsAPI(mesh).GetPrimvar("st")
                if uv and not liquid:
                    uv.Set([Gf.Vec2f(u, v * scale) for u, v in uv.Get()])
            attr = prim.GetAttribute("xformOp:translate")
            if attr and attr.Get() is not None:
                attr.Set(Gf.Vec3d(*(v * scale for v in attr.Get())))
        for p in params["parts"]:
            p["half_size"] = [v * scale for v in p["half_size"]]
            p["position"] = [v * scale for v in p["position"]]
            if p["name"] == "liquid":
                p["half_size"][2] = 0.001
        params["half_size"] = [v * scale for v in params["half_size"]]
        for field in ("floor_m", "access_radius_m"):
            params["liquid_vessel"][field] *= scale
        params["liquid_vessel"]["section_area_m2"] *= scale**2
        for field in ("radius_m", "inner_radius_m", "height_m", "floor_m"):
            meta["geometry"][field] *= scale
        meta["geometry"]["nominal_capacity_ml"] = 25
        optical(stage, "/Model/liquid", folder, "science_process", (0.88, 0.88, 0.86), 0.14)
    else:
        params["liquid_vessel"]["visual_model"] = "settling_front"
        # Copy the continuous liquid mesh for a small, opaque sediment bed.
        Sdf.CopySpec(stage.GetRootLayer(), "/Model/liquid", stage.GetRootLayer(), "/Model/sediment")
        mesh = UsdGeom.Mesh(stage.GetPrimAtPath("/Model/sediment/geometry"))
        mesh.GetPointsAttr().Set(
            [Gf.Vec3f(p[0] * 0.78, p[1] * 0.78, p[2] * 0.5) for p in mesh.GetPointsAttr().Get()]
        )
        floor = params["liquid_vessel"]["floor_m"]
        stage.GetPrimAtPath("/Model/sediment").GetAttribute("xformOp:translate").Set(
            Gf.Vec3d(0, 0, floor + 0.0005)
        )
        optical(stage, "/Model/sediment", folder, "science_process", (0.36, 0.22, 0.08), 1.0)
        radius = meta["geometry"]["inner_radius_m"] * 0.78
        params["parts"].append(
            part(
                "sediment",
                (radius, radius, 0.0005),
                (0, 0, floor + 0.0005),
                (0.36, 0.22, 0.08),
                shape="cylinder",
                collision=False,
            )
        )
        optical(stage, "/Model/liquid", folder, "settling_solution", (1, 0, 0), 0.9)
        meta["passive"]["functions"].append("settling front and sediment display")
        meta["limitations"].append(
            "Spatial clearing is a qualitative cue; contamination remains the original well-mixed reduced model."
        )
    meta["geometry"]["liquid_vessel"] = params["liquid_vessel"]
    meta["passive"]["functional"]["opening"]["frame"][0][2] = meta["geometry"]["height_m"]
    stage.GetRootLayer().Save()
    (folder / "parameters.yaml").write_text(
        yaml.safe_dump(dict(asset_id="template/compound", parameters=params), sort_keys=False)
    )
    (folder / "metadata.json").write_text(json.dumps(meta, indent=2) + "\n")
    manifest = json.loads((source / "asset.json").read_text())
    variant = f"{design}_clear_{color}"
    manifest.update(
        asset_id=family + "_" + variant,
        family=family,
        variant=variant,
        author_script="scripts/build_assets/settling_assets.py",
    )
    (folder / "asset.json").write_text(json.dumps(manifest, indent=2) + "\n")
    refresh_dependencies(folder / "asset.json")
    manifest = json.loads((folder / "asset.json").read_text())
    manifest["dependencies"] += [
        manifest["source"],
        manifest["license_file"],
        "../../../../laboratory_beaker/designs/ATTRIBUTION.txt",
    ]
    (folder / "asset.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return folder


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--all", action="store_true")
    args = parser.parse_args()
    bundles = [
        build(d, c, collection)
        for d in (DESIGNS if args.all else DESIGNS[:1])
        for c in (COLORS if args.all else ("white",))
        for collection in (False, True)
    ]
    register(bundles)
    print(f"Built {len(bundles)} settling bundles")


if __name__ == "__main__":
    main()
