"""Create v5 toolbox paint variants without changing geometry or physics."""

import argparse
import json
import os
from pathlib import Path

import numpy as np
import yaml
from PIL import Image
from pxr import Gf, Sdf, Usd, UsdPhysics, UsdShade

from scripts.build_assets.asset_candidate import create
from scripts.build_assets.package import refresh_dependencies, write_json

PAINTS = {"deep_red": (0.36, 0.028, 0.022), "graphite": (0.065, 0.075, 0.085)}


def prepare(root):
    root = Path(root).resolve()
    rows = []
    for finish, color in PAINTS.items():
        for category, family in [("containers", "toolbox"), ("mechanisms", "toolbox_lid")]:
            base = root / "assets/models" / category / family
            source = base / "variants/blue_steel_rolled_hinges/v5"
            variant = finish + "_rolled_hinges"
            output = base / "variants" / variant / "v1"
            create(source, output)
            stage = Usd.Stage.Open(str(output / "asset.usd"))
            changed = []
            for prim in stage.Traverse():
                if not prim.IsA(UsdShade.Shader):
                    continue
                shader = UsdShade.Shader(prim)
                path = str(prim.GetPath())
                if path.endswith("/Image_Texture"):
                    attr = shader.GetInput("file")
                    asset = attr.Get()
                    texture = Path(asset.resolvedPath or str((output / asset.path).resolve()))
                    im = Image.open(texture).convert("RGB")
                    hsv = np.array(im.convert("HSV"))
                    mask = (hsv[:, :, 0] > 80) & (hsv[:, :, 0] < 190) & (hsv[:, :, 1] > 45)
                    out_hsv = hsv.copy()
                    if finish == "deep_red":
                        out_hsv[mask, 0] = 0
                    else:
                        out_hsv[mask, 1] = np.minimum(out_hsv[mask, 1], 25)
                    surface = base / "surfaces" / variant
                    surface.mkdir(parents=True, exist_ok=True)
                    target = surface / "paint_albedo.png"
                    Image.fromarray(out_hsv, "HSV").convert("RGB").save(target)
                    attr.Set(Sdf.AssetPath(os.path.relpath(target, output)))
                    changed.append(
                        {
                            "shader": path,
                            "paint_pixels": int(mask.sum()),
                            "source_texture": os.path.relpath(texture, base),
                            "derived_texture": os.path.relpath(target, base),
                        }
                    )
                if "RepairedRearBlue/Shader" in path or "PowderCoatedBlue/Shader" in path:
                    shader.GetInput("diffuseColor").Set(Gf.Vec3f(*color))
                    shader.GetInput("roughness").Set(0.38 if finish == "graphite" else 0.30)
            assert changed, family
            stage.GetRootLayer().Save()
            d = yaml.safe_load((output / "parameters.yaml").read_text())
            d["parameters"]["usd_path"] = "asset.usd"
            (output / "parameters.yaml").write_text(yaml.safe_dump(d, sort_keys=False))
            m = json.loads((output / "metadata.json").read_text())
            m["visual"]["attributes"]["variant"] = variant
            m["visual"]["attributes"]["finish"] = finish
            m["visual"]["adaptation"] = (
                "Derived paint appearance on existing UVs; original roughness/metalness detail and stainless hardware preserved."
            )
            write_json(output / "metadata.json", m)
            design = base / "designs" / variant
            design.mkdir(parents=True, exist_ok=True)
            record = {
                "source_variant": "blue_steel_rolled_hinges/v5",
                "finish": finish,
                "color_linear": color,
                "changes": changed,
                "geometry_physics_joint_changes": False,
                "source_provenance": json.loads((source / "asset.json").read_text()).get(
                    "provenance", {}
                ),
            }
            write_json(design / "appearance.json", record)
            m = json.loads((output / "asset.json").read_text())
            m.update(
                asset_id=family + "_" + variant,
                variant=variant,
                family=family,
                category=category,
                version=1,
            )
            m["provenance"].pop("author", None)
            m["provenance"]["source_records"].append(
                os.path.relpath(design / "appearance.json", output)
            )
            m["provenance"]["adaptation"] = (
                "Paint-only derivative of accepted v5 shell; unchanged geometry, collisions and joint settings."
            )
            m["acceptance"] = {
                k: "not_checked" for k in ["collision_overlay", "functions", "robot_video"]
            }
            write_json(output / "asset.json", m)
            refresh_dependencies(output / "asset.json")
            rows.append(
                {
                    "family": family,
                    "variant": variant,
                    "asset": str(output / "asset.usd"),
                    "parameters": str(output / "parameters.yaml"),
                }
            )
    return rows


def prepare_static_delivery_tray(root):
    """Retain the complete ArtVIP tray while removing its unused source joint."""
    base = Path(root).resolve() / "assets/models/containers/source_tray"
    output = base / "variants/artvip_green_letter_delivery/v1"
    create(base / "variants/t02/v2", output)
    stage = Usd.Stage.Open(str(output / "asset.usd"))
    joints = [str(p.GetPath()) for p in stage.Traverse() if p.IsA(UsdPhysics.Joint)]
    for path in joints:
        stage.RemovePrim(path)
    stage.GetRootLayer().Save()
    metadata = json.loads((output / "metadata.json").read_text())
    metadata.update(
        functions=["support", "receive"],
        coordinate_convention={"frame": "asset_root", "units": "m", "quaternion_order": "WXYZ"},
        functional_regions={
            "placement_footprint": {
                "center_xy_m": [0, 0],
                "half_size_xy_m": [0.105, 0.14],
                "floor_z_m": metadata["floor_height_m"],
                "purpose": "Static wrench delivery; front edge is open",
            }
        },
    )
    metadata["static_delivery_adaptation"] = {
        "removed_unused_joints": joints,
        "source": "t02/v2",
        "geometry_collision_material_changes": False,
    }
    write_json(output / "metadata.json", metadata)
    design = base / "designs/artvip_green_letter_delivery"
    write_json(
        design / "adaptation.json",
        {
            "source_variant": "t02/v2",
            "provider": "ArtVIP",
            "source_model": "Letter disk",
            "removed_unused_joints": joints,
            "geometry_collision_material_changes": False,
        },
    )
    manifest = json.loads((output / "asset.json").read_text())
    manifest.update(
        asset_id="source_tray_artvip_green_letter_delivery",
        category="containers",
        family="source_tray",
        variant="artvip_green_letter_delivery",
        version=1,
    )
    manifest.setdefault("provenance", {}).pop("author", None)
    manifest["provenance"].setdefault("source_records", []).append(
        "../../../designs/artvip_green_letter_delivery/adaptation.json"
    )
    manifest["provenance"]["adaptation"] = (
        "ArtVIP Letter disk: unchanged native geometry, materials and collision. Removed unused joint referencing absent bodies for static delivery use."
    )
    write_json(output / "asset.json", manifest)
    refresh_dependencies(output / "asset.json")
    return {"asset": str(output / "asset.usd"), "removed_unused_joints": joints}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--report", type=Path, required=True)
    a = p.parse_args()
    a.report.write_text(
        json.dumps(
            {
                "paint_variants": prepare(a.root),
                "static_tray": prepare_static_delivery_tray(a.root),
            },
            indent=2,
        )
    )
