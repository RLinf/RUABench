"""Adapt screened hollow glass for physical grasping and liquid transfer."""

import argparse
import json
import math
import shutil

import yaml
from pxr import Gf, Usd, UsdGeom, UsdPhysics

from scripts.build_assets.geometry import parts, rigid
from scripts.build_assets.mixing_assets import COLORS, DESIGNS, ROOT, optical, part
from scripts.build_assets.package import refresh_dependencies
from scripts.build_assets.pipetting_assets import register


def build(design, color, size="100ml"):
    variant = f"{design}_clear_{color}" if size == "100ml" else f"{size}_{design}_clear_{color}"
    source = (
        ROOT / f"assets/models/containers/pipetting_beaker/variants/50ml_{design}_clear_{color}/v1"
    )
    folder = ROOT / f"assets/models/containers/transfer_beaker/variants/{variant}/v1"
    folder.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source / "asset.usd", folder / "asset.usd")
    params = yaml.safe_load((source / "parameters.yaml").read_text())["parameters"]
    metadata = json.loads((source / "metadata.json").read_text())
    stage = Usd.Stage.Open(str(folder / "asset.usd"))
    # Two justified sizes share the screened source geometry and spout design.
    body_radius = 0.017 if size == "25ml" else 0.029
    scale = body_radius / 0.022
    z_scale = 0.050 / 0.065 if size == "25ml" else 1.0
    height = metadata["geometry"]["height_m"] * z_scale
    origin = height / 2
    for prim in stage.Traverse():
        if prim.IsA(UsdGeom.Mesh):
            mesh = UsdGeom.Mesh(prim)
            mesh.GetPointsAttr().Set(
                [
                    Gf.Vec3f(p[0] * scale, p[1] * scale, p[2] * z_scale)
                    for p in mesh.GetPointsAttr().Get()
                ]
            )
        if prim == stage.GetDefaultPrim():
            # Runtime owns the root pose. Center child geometry only.
            continue
        attr = prim.GetAttribute("xformOp:translate")
        if attr and attr.Get() is not None:
            p = attr.Get()
            attr.Set(Gf.Vec3d(p[0] * scale, p[1] * scale, p[2] * z_scale - origin))
    # A movable hollow object uses a floor plus convex wall segments. The
    # detailed visible mesh must not become one sealed convex hull at runtime.
    stage.GetPrimAtPath("/Model/glass/geometry").RemoveAPI(UsdPhysics.CollisionAPI)
    stage.GetPrimAtPath("/Model/glass/geometry").RemoveAPI(UsdPhysics.MeshCollisionAPI)
    floor = params["liquid_vessel"]["floor_m"] * z_scale - origin
    inner = metadata["geometry"]["inner_radius_m"] * scale
    radius = inner + 0.0015
    colliders = [
        part(
            "collision_floor",
            [radius, radius, (floor + origin) / 2],
            [0, 0, (-origin + floor) / 2],
            shape="cylinder",
            visible=False,
        )
    ]
    for index in range(24):
        angle = 2 * math.pi * index / 24
        colliders.append(
            part(
                f"collision_wall_{index}",
                [
                    0.0015,
                    radius * math.tan(math.pi / 24) + 0.00015,
                    (height - (floor + origin)) / 2,
                ],
                [radius * math.cos(angle), radius * math.sin(angle), (height - origin + floor) / 2],
                orientation_wxyz=[math.cos(angle / 2), 0, 0, math.sin(angle / 2)],
                visible=False,
                contact_offset_m=0.0005,
            )
        )
    parts(stage, "/Model", colliders, bottle_colliders=True)
    for p in params["parts"]:
        p["half_size"][:2] = [v * scale for v in p["half_size"][:2]]
        p["position"] = [
            p["position"][0] * scale,
            p["position"][1] * scale,
            p["position"][2] * z_scale - origin,
        ]
        p["half_size"][2] *= z_scale
        p["collision"] = False
    params["parts"] += colliders
    area = params["liquid_vessel"]["section_area_m2"] * scale**2
    params["liquid_vessel"] = dict(
        section_area_m2=area,
        floor_m=floor,
        access_radius_m=inner - 0.003,
        inner_radius_m=inner,
        rim_m=height - origin,
        shape="cylinder",
        pour_lips_m=[
            [inner, 0, height - origin],
            [-inner, 0, height - origin],
            [0, inner, height - origin],
            [0, -inner, height - origin],
        ],
    )
    params.update(
        half_size=[body_radius + 0.004, body_radius + 0.003, height / 2],
        mass_kg=0.07,
        grasp_offset_m=height - origin + 0.015,
        place_offset_m=height + 0.015,
        support_contacts=["home"],
        center_of_mass_m=[0, 0, 0],
        inertia_diagonal_kg_m2=[0.07 * (3 * radius**2 + height**2) / 12] * 2
        + [0.07 * radius**2 / 2],
    )
    rigid(stage.GetDefaultPrim(), params)
    optical(stage, "/Model/liquid", folder, "science_process", (0.15, 0.65, 0.7), 0.65)
    stage.GetRootLayer().Save()
    (folder / "parameters.yaml").write_text(
        yaml.safe_dump(dict(asset_id="template/compound", parameters=params), sort_keys=False)
    )
    metadata["physics"] = {"role": "movable"}
    metadata["visual"]["attributes"]["size"] = size
    metadata["geometry"].update(
        radius_m=body_radius,
        height_m=height,
        inner_radius_m=inner,
        floor_m=floor,
        liquid_vessel=params["liquid_vessel"],
    )
    metadata["geometry"]["nominal_capacity_ml"] = int(size[:-2])
    metadata["passive"]["functions"] = [
        "direct glass-body grasp",
        "upright liquid transport",
        "pour through open mouth" if size == "100ml" else "open-mouth receiving access",
        "supported placement",
    ]
    metadata["passive"]["functional"] = {
        "grasp": dict(
            base_link="/Model",
            frame=[[0, 0, height - origin + 0.015, 1, 0, 0, 0]],
            consumer="grasp_offset_m with native robot fingers",
        ),
        "opening": dict(
            base_link="/Model",
            frame=[[0, 0, height - origin, 1, 0, 0, 0]],
            consumer="liquid_vessel pour_lips_m and incoming-liquid ray",
        ),
    }
    metadata["limitations"] = [
        "Liquid uses a reduced volume model, not fluid dynamics.",
        "24 convex wall segments approximate the glass cavity for dynamic contact.",
        "Nominal capacity describes intended use; actual geometry and volume conversion are recorded separately.",
    ]
    (folder / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    manifest = json.loads((source / "asset.json").read_text())
    manifest.update(
        asset_id=f"transfer_beaker_{variant}",
        family="transfer_beaker",
        variant=variant,
        author_script="scripts/build_assets/transfer_assets.py",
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
    p = argparse.ArgumentParser()
    p.add_argument("--all", action="store_true")
    p.add_argument("--size", choices=("25ml", "100ml"), default="100ml")
    a = p.parse_args()
    bundles = [
        build(d, c, a.size)
        for d in (DESIGNS if a.all else DESIGNS[:1])
        for c in (COLORS if a.all else ("white",))
    ]
    register(bundles)
    print(f"Built {len(bundles)} transfer beakers")


if __name__ == "__main__":
    main()
