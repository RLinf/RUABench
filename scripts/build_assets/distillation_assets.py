"""Reuse laboratory flask geometry and native support parts for distillation."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import yaml
from pxr import Gf, Usd, UsdGeom

from rbench.env.scene.scene_types import EntitySpec
from scripts.build_assets.dispensing_assets import tube
from scripts.build_assets.geometry import author
from scripts.build_assets.mixing_assets import (
    COLORS,
    ROOT,
    TEXTURES,
    finish,
    mesh_copy,
    optical,
    part,
)
from scripts.build_assets.package import refresh_dependencies
from scripts.build_assets.pipetting_assets import register

DESIGNS = ("single_rod", "twin_rod", "rear_frame", "round_base", "wide_base")


def extract(source):
    folder = ROOT / "assets/models/furniture/distillation_assembly/designs"
    folder.mkdir(parents=True, exist_ok=True)
    s = Usd.Stage.Open(str(source))
    prim = s.GetPrimAtPath("/World/conical_bottle01/mesh")
    m = UsdGeom.Mesh(prim)
    world = UsdGeom.XformCache().GetLocalToWorldTransform(prim)
    points = np.array([world.Transform(Gf.Vec3d(*p)) for p in m.GetPointsAttr().Get()])
    lo, hi = points.min(0), points.max(0)
    points = (points - (lo + hi) / 2) / (hi - lo)
    points[:, 2] += 0.5
    path = folder / "conical_flask.usd"
    path.unlink(missing_ok=True)
    out = Usd.Stage.CreateNew(str(path))
    mesh = UsdGeom.Mesh.Define(out, "/Flask")
    out.SetDefaultPrim(mesh.GetPrim())
    mesh.CreatePointsAttr([Gf.Vec3f(*p) for p in points])
    mesh.CreateFaceVertexCountsAttr(m.GetFaceVertexCountsAttr().Get())
    mesh.CreateFaceVertexIndicesAttr(m.GetFaceVertexIndicesAttr().Get())
    mesh.CreateSubdivisionSchemeAttr("none")
    mesh.CreateDoubleSidedAttr(True)
    out.GetRootLayer().Save()
    (folder / "source.json").write_text(
        json.dumps(
            dict(
                repository="https://github.com/Rui-li023/LabUtopia",
                commit="8df72784265c375a327ffa3f0a0cf8c676f229a7",
                file="assets/chemistry_lab/lab_001/lab_001.usd",
                sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
                prim=str(prim.GetPath()),
                license="CC-BY-NC-4.0",
                modification="Mesh extracted, world transforms baked, dimensions normalized. New materials and collision proxies.",
            ),
            indent=2,
        )
        + "\n"
    )


def build(design, texture, color):
    variant = f"{design}_{texture}_{color}"
    folder = ROOT / f"assets/models/furniture/distillation_assembly/variants/{variant}/v2"
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "asset.usd"
    path.unlink(missing_ok=True)
    # Coordinates retain the original apparatus origin and clear the robot's cup corridor.
    items = [
        part("heater", [0.075, 0.068, 0.02], [0.27, 0.24, 0.821], COLORS[color]),
        part(
            "boiler",
            [0.044, 0.044, 0.065],
            [0.27, 0.24, 0.906],
            (0.9, 0.94, 0.95),
            shape="cylinder",
        ),
        part(
            "liquid",
            [0.030, 0.030, 0.025],
            [0.27, 0.24, 0.866],
            (0.65, 0.85, 0.88),
            shape="cylinder",
            collision=False,
        ),
        part("base", [0.04, 0.06, 0.008], [0.36, 0.24, 0.809], COLORS[color]),
    ]
    if design == "twin_rod":
        items += [
            tube("post" + str(i), [0.36, y, 0.817], [0.36, y, 1.43], 0.006)
            for i, y in enumerate([0.215, 0.265])
        ]
    elif design == "rear_frame":
        items += [
            tube("post" + str(i), [x, 0.29, 0.817], [x, 0.29, 1.43], 0.006)
            for i, x in enumerate([0.32, 0.39])
        ] + [tube("brace", [0.32, 0.29, 1.43], [0.39, 0.29, 1.43], 0.006)]
    else:
        items += [tube("post", [0.36, 0.24, 0.817], [0.36, 0.24, 1.43], 0.008)]
        if design == "round_base":
            items[3].update(
                shape="cylinder", half_size=[0.06, 0.06, 0.008], position=[0.34, 0.24, 0.809]
            )
        if design == "wide_base":
            items[3]["half_size"] = [0.07, 0.065, 0.008]
            items[3]["position"] = [0.33, 0.24, 0.809]
    items += [
        tube("boiling_head", [0.27, 0.24, 0.96], [0.27, 0.24, 1.42], 0.009),
        tube("condenser", [0.27, 0.24, 1.42], [0.08, -0.22, 1.34], 0.020),
        tube("inner_tube", [0.27, 0.24, 1.42], [0.08, -0.22, 1.34], 0.006),
        tube("outlet", [0.08, -0.22, 1.34], [0.08, -0.22, 1.304], 0.005),
        tube("water_in", [0.1085, -0.151, 1.352], [0.1085, -0.151, 1.39], 0.005),
        tube("water_out", [0.23675, 0.1595, 1.406], [0.23675, 0.1595, 1.444], 0.005),
        tube("clamp_arm", [0.36, 0.24, 1.40], [0.27, 0.24, 1.40], 0.006),
        part("clamp", [0.018, 0.018, 0.016], [0.36, 0.24, 1.4], COLORS[color]),
    ]
    items += [
        part(
            "neck_collar",
            [0.013, 0.013, 0.004],
            [0.27, 0.24, 0.965],
            (0.85, 0.87, 0.88),
            shape="cylinder",
        )
    ]
    params = dict(
        half_size=[0.45, 0.31, 1.45],
        parts=items,
        boiler_display=dict(
            area_m2=float(np.pi * 0.030**2), floor_m=[0.27, 0.24, 0.841], liquid_full_height_m=0.05
        ),
        discharge_local_m=[0.08, -0.22, 1.302],
    )
    author(
        path, EntitySpec("apparatus", "static", "template/compound", (0, 0, 0), params), "compound"
    )
    s = Usd.Stage.Open(str(path))
    finish(
        s,
        [p for p in items if p["name"] in ("heater", "base", "clamp")],
        folder,
        texture,
        color,
        "distillation_assembly",
        design,
    )
    # Existing flask mesh replaces the visual proxy; the fixed proxy remains separately enabled.
    s.GetPrimAtPath("/Model/boiler/geometry").GetAttribute("visibility").Set("invisible")
    mesh_copy(
        s,
        "/Model/flask/geometry",
        ROOT / "assets/models/furniture/distillation_assembly/designs/conical_flask.usd",
        lambda p: p * [0.088, 0.088, 0.130] + [0.27, 0.24, 0.841],
    )
    optical(s, "/Model/flask", folder, "marked_glass", (0.9, 0.94, 0.95), 0.18)
    for name in ["boiling_head", "condenser", "outlet", "water_in", "water_out"]:
        optical(s, "/Model/" + name, folder, "marked_glass", (0.9, 0.95, 0.98), 0.13)
    optical(s, "/Model/inner_tube", folder, "science_process", (0.65, 0.75, 0.79), 0.7)
    optical(s, "/Model/liquid", folder, "science_process", (0.65, 0.85, 0.88), 0.4)
    s.GetRootLayer().Save()
    params["usd_path"] = "asset.usd"
    (folder / "parameters.yaml").write_text(
        yaml.safe_dump(dict(asset_id="template/compound", parameters=params), sort_keys=False)
    )
    (folder / "metadata.json").write_text(
        json.dumps(
            dict(
                physics=dict(role="static"),
                visual=dict(attributes=dict(design=design, texture=texture, color=color)),
                geometry=dict(
                    source="LabUtopia conical_bottle01 and RBench compound apparatus/support primitives",
                    units="m",
                ),
                active={},
                passive=dict(
                    functions=[
                        "fixed vessel and condenser arrangement",
                        "receiving-cup access",
                        "visible model-driven liquid level and discharge",
                    ]
                ),
                limitations=[
                    "Conical flask is a simplified boiling-vessel prototype; no vapor-temperature or condenser heat-transfer simulation.",
                    "Long-neck geometry and raised condenser preserve robot access; not a commercial apparatus replica.",
                    "Fixed flask collision proxy encloses the vessel; no insertion into boiler is declared.",
                ],
            ),
            indent=2,
        )
        + "\n"
    )
    (folder / "asset.json").write_text(
        json.dumps(
            dict(
                asset_id="distillation_assembly_" + variant,
                version=2,
                family="distillation_assembly",
                variant=variant,
                category="furniture",
                units="m_kg_s",
                usd="asset.usd",
                parameters="parameters.yaml",
                metadata="metadata.json",
                files=["asset.usd", "parameters.yaml", "metadata.json"],
                license="CC-BY-NC-4.0",
                author_script="scripts/build_assets/distillation_assets.py",
                acceptance=dict(
                    collision_overlay="not_checked",
                    functions="not_checked",
                    robot_video="not_checked",
                ),
            ),
            indent=2,
        )
        + "\n"
    )
    refresh_dependencies(folder / "asset.json")
    manifest = json.loads((folder / "asset.json").read_text())
    manifest["source"] = "../../../designs/source.json"
    manifest["license_file"] = "../../../designs/DATA_LICENSE.txt"
    manifest["dependencies"] = sorted(
        set(manifest["dependencies"])
        | {
            "../../../designs/source.json",
            "../../../designs/DATA_LICENSE.txt",
            "../../../designs/ATTRIBUTION.txt",
        }
    )
    (folder / "asset.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return folder


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--all", action="store_true")
    p.add_argument("--source", type=Path)
    a = p.parse_args()
    if a.source:
        extract(a.source)
    bundles = [
        build(d, t, c)
        for d in (DESIGNS if a.all else DESIGNS[:1])
        for t in (TEXTURES if a.all else TEXTURES[:1])
        for c in (COLORS if a.all else ("white",))
    ]
    register(bundles)
    print("Built", len(bundles))


if __name__ == "__main__":
    main()
