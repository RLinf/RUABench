"""Adapt existing open beakers and native electric pipettes for timed liquid work."""

import argparse
import json
import math
import shutil

import numpy as np
import yaml
from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade

from rbench.env.scene.scene_types import EntitySpec
from scripts.build_assets.geometry import author
from scripts.build_assets.mixing_assets import (
    COLORS,
    DESIGNS,
    ROOT,
    TEXTURES,
    finish,
    optical,
    part,
)
from scripts.build_assets.package import refresh_dependencies

PIPETTES = ("chamfered", "oval", "faceted", "slim", "stepped")
STANDS = ("two_post", "rear_frame", "round_base", "wide_feet", "four_post")


def outline_mesh(stage, path, half, design):
    """Actual convex housing and matching collider, with surface UVs."""
    old = stage.GetPrimAtPath(path)
    bindings = [(r.GetName(), r.GetTargets()) for r in old.GetRelationships()]
    if design == "oval":
        outline = [
            (math.cos(a), math.sin(a)) for a in np.linspace(0, 2 * math.pi, 48, endpoint=False)
        ]
    else:
        bevel = 0.65 if design == "faceted" else 0.83
        outline = [
            (-bevel, -1),
            (bevel, -1),
            (1, -bevel),
            (1, bevel),
            (bevel, 1),
            (-bevel, 1),
            (-1, bevel),
            (-1, -bevel),
        ]
    stage.RemovePrim(path)
    mesh = UsdGeom.Mesh.Define(stage, path)
    n = len(outline)
    mesh.CreatePointsAttr(
        [(x * half[0], y * half[1], z * half[2]) for z in (-1, 1) for x, y in outline]
    )
    faces = [list(reversed(range(n))), list(range(n, 2 * n))]
    faces += [[i, (i + 1) % n, (i + 1) % n + n, i + n] for i in range(n)]
    mesh.CreateFaceVertexCountsAttr([len(f) for f in faces])
    mesh.CreateFaceVertexIndicesAttr([i for f in faces for i in f])
    mesh.CreateSubdivisionSchemeAttr("none")
    UsdGeom.PrimvarsAPI(mesh).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, "vertex").Set(
        [(i / n, z) for z in (0, 1) for i in range(n)]
    )
    UsdPhysics.CollisionAPI.Apply(mesh.GetPrim())
    UsdPhysics.MeshCollisionAPI.Apply(mesh.GetPrim()).CreateApproximationAttr("convexHull")
    for name, targets in bindings:
        mesh.GetPrim().CreateRelationship(name).SetTargets(targets)


def vessel(folder, design, color, size):
    """Reuse the screened LabUtopia-derived hollow mesh at two useful capacities."""
    source = ROOT / f"assets/models/containers/laboratory_beaker/variants/{design}_clear_{color}/v1"
    params = yaml.safe_load((source / "parameters.yaml").read_text())["parameters"]
    old = json.loads((source / "metadata.json").read_text())["geometry"]
    radius = 0.037 if size == "200ml" else 0.022
    height = (0.100 if size == "200ml" else 0.065) + (0.015 if design.startswith("tall") else 0)
    factor = np.array(
        [radius / old["radius_m"], radius / old["radius_m"], height / old["height_m"]]
    )
    shutil.copyfile(source / "asset.usd", folder / "asset.usd")
    stage = Usd.Stage.Open(str(folder / "asset.usd"))
    for prim in list(stage.GetDefaultPrim().GetChildren()):
        if prim.GetName().startswith("crystal"):
            stage.RemovePrim(prim.GetPath())
    for prim in stage.Traverse():
        if prim.IsA(UsdGeom.Mesh):
            mesh = UsdGeom.Mesh(prim)
            mesh.GetPointsAttr().Set(
                [Gf.Vec3f(*p) for p in np.asarray(mesh.GetPointsAttr().Get()) * factor]
            )
            uv = UsdGeom.PrimvarsAPI(mesh).GetPrimvar("st")
            if uv and prim.GetPath().pathString == "/Model/glass/geometry":
                uv.Set([Gf.Vec2f(u, v * factor[2]) for u, v in uv.Get()])
        translate = prim.GetAttribute("xformOp:translate")
        if translate and translate.Get() is not None:
            translate.Set(Gf.Vec3d(*(np.asarray(translate.Get()) * factor)))
    floor = float(old["floor_m"] * factor[2])
    inner = float(old["inner_radius_m"] * factor[0])
    # RTX's opaque glass shadow approximation otherwise produces several hard
    # bright/dark islands on one liquid surface. Keep visible glass and physics.
    stage.GetPrimAtPath("/Model/glass/geometry").CreateAttribute(
        "primvars:doNotCastShadows", Sdf.ValueTypeNames.Bool
    ).Set(True)
    params["parts"] = [p for p in params["parts"] if not p["name"].startswith("crystal")]
    for p in params["parts"]:
        p["half_size"] = (np.asarray(p["half_size"]) * factor).tolist()
        p["position"] = (np.asarray(p["position"]) * factor).tolist()
    params["half_size"] = [radius, radius, height / 2]
    # The model consumes this section for both aspiration and rendered levels.
    radius_liquid = inner - 0.0008
    taper = 0.8 + 0.2 * (1 + 0.77 + 0.77**2) / 3
    params["liquid_vessel"] = dict(
        section_area_m2=math.pi * radius_liquid**2 * taper,
        floor_m=float(floor),
        access_radius_m=float(inner - 0.004),
        indicator="bromothymol_blue",
    )
    liquid = next(p for p in params["parts"] if p["name"] == "liquid")
    liquid.update(half_size=[inner - 0.0008, inner - 0.0008, 0.001], position=[0, 0, floor + 0.001])
    stage.GetPrimAtPath("/Model/liquid").GetAttribute("xformOp:translate").Set(
        Gf.Vec3d(*liquid["position"])
    )
    path = "/Model/liquid/geometry"
    stage.RemovePrim(path)
    mesh = UsdGeom.Mesh.Define(stage, path)
    n, r = 64, radius_liquid
    rings = ((-0.001, 0.77), (-0.0006, 1), (0.001, 1))
    mesh.CreatePointsAttr(
        [
            (
                r * factor * math.cos(2 * math.pi * i / n),
                r * factor * math.sin(2 * math.pi * i / n),
                z,
            )
            for z, factor in rings
            for i in range(n)
        ]
    )
    faces = [list(reversed(range(n))), list(range(2 * n, 3 * n))]
    faces += [
        [j * n + i, j * n + (i + 1) % n, (j + 1) * n + (i + 1) % n, (j + 1) * n + i]
        for j in range(2)
        for i in range(n)
    ]
    mesh.CreateFaceVertexCountsAttr([len(f) for f in faces])
    mesh.CreateFaceVertexIndicesAttr([i for f in faces for i in f])
    mesh.CreateSubdivisionSchemeAttr("none")
    normals = [(0, 0, -1)] * n + [(0, 0, 1)] * n
    for ring in range(2):
        for i in range(n):
            normals += [
                (math.cos(2 * math.pi * j / n), math.sin(2 * math.pi * j / n), 0)
                for j in (i, (i + 1) % n, (i + 1) % n, i)
            ]
    mesh.CreateNormalsAttr(normals)
    mesh.SetNormalsInterpolation("faceVarying")
    UsdGeom.PrimvarsAPI(mesh).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, "vertex").Set(
        [(i / n, z) for z in (0, 0.2, 1) for i in range(n)]
    )
    optical(
        stage,
        "/Model/liquid",
        folder,
        "titration_solution" if size == "50ml" else "science_process",
        (0, 0, 0) if size == "50ml" else (0.90, 0.94, 0.96),
        0.65 if size == "50ml" else 0.18,
    )
    UsdShade.Shader(stage.GetPrimAtPath("/Model/glass/Material/Transmission")).GetInput(
        "tick_spacing_m"
    ).Set((10e-6 if size == "50ml" else 50e-6) / (math.pi * inner**2))
    stage.GetRootLayer().Save()
    geometry = dict(
        radius_m=radius,
        inner_radius_m=inner,
        height_m=height,
        floor_m=floor,
        nominal_capacity_ml=50 if size == "50ml" else 200,
        liquid_vessel=params["liquid_vessel"],
    )
    return (
        params,
        geometry,
        ["fixed support", "open pipette access", "volume-linked liquid display"],
    )


def pipette(design, color):
    params = yaml.safe_load(
        (
            ROOT / "assets/models/tools/electronic_pipette/variants/standard/v1/parameters.yaml"
        ).read_text()
    )["parameters"]
    params["parts"] = [p for p in params["parts"] if p["name"] not in ("grip_left", "grip_right")]
    housing = next(p for p in params["parts"] if p["name"] == "housing")
    if design == "slim":
        housing["half_size"][:2] = [0.015, 0.019]
    if design == "stepped":
        housing["half_size"][:2] = [0.016, 0.020]
        params["parts"].append(
            part("shoulder", [0.018, 0.023, 0.006], [0, 0, -0.043], COLORS[color])
        )
    for p in params["parts"]:
        if p["name"] == "display":
            p["position"][1] = -housing["half_size"][1] - 0.001
            p["position"][2] = -0.034
        elif p["name"] == "button":
            p["position"] = [0, -housing["half_size"][1] - 0.002, 0.015]
        elif p["name"] == "liquid":
            p["color"] = [0.90, 0.94, 0.96]
    params["grasp_local_offset_m"] = [0, 0, 0.045]
    return (
        params,
        dict(
            tip_local_m=params["electric_pump"]["tip_local_m"],
            grip_width_m=2 * housing["half_size"][1],
            support_local_z_m=-0.06,
        ),
        ["direct housing grasp", "aspirate", "metered dispense", "supported return"],
    )


def stand(design, color):
    params = yaml.safe_load(
        (
            ROOT / "assets/models/tools/pipette_stand/variants/standard/v1/parameters.yaml"
        ).read_text()
    )["parameters"]
    p = [part("base", [0.065, 0.06, 0.008], [0, 0, 0.008], COLORS[color])]
    positions = [(-0.053, 0), (0.053, 0)]
    if design == "rear_frame":
        positions = [(-0.053, 0.033), (0.053, 0.033)]
    elif design == "four_post":
        positions = [(x, y) for x in (-0.053, 0.053) for y in (-0.033, 0.033)]
    for i, (x, y) in enumerate(positions):
        p.append(part(f"post{i}", [0.007, 0.007, 0.096], [x, y, 0.112], COLORS[color]))
    for i, x in enumerate((-0.037, 0.037)):
        p.append(part(f"fork{i}", [0.018, 0.04, 0.004], [x, 0, 0.210], COLORS[color]))
    if design == "round_base":
        p[0].update(shape="cylinder", half_size=[0.085, 0.085, 0.008])
    elif design == "wide_feet":
        p = p[1:] + [
            part(f"foot{i}", [0.014, 0.075, 0.008], [x, 0, 0.008], COLORS[color])
            for i, x in enumerate((-0.053, 0.053))
        ]
        p.append(part("crossbar", [0.06, 0.008, 0.007], [0, 0.035, 0.023], COLORS[color]))
    params["parts"] = p
    return (
        params,
        dict(support_local_z_m=0.214, fork_clearance_m=0.038),
        ["tool support", "pickup and return clearance"],
    )


def build(family, design, texture, color, size=None):
    variant = "_".join(x for x in (size, design, texture, color) if x)
    category = "containers" if family == "pipetting_beaker" else "tools"
    folder = ROOT / f"assets/models/{category}/{family}/variants/{variant}/v1"
    folder.mkdir(parents=True, exist_ok=True)
    role = "movable" if family == "precision_pipette" else "static"
    if family == "pipetting_beaker":
        params, geometry, functions = vessel(folder, design, color, size)
    else:
        params, geometry, functions = (pipette if role == "movable" else stand)(design, color)
        params.pop("usd_path", None)
        path = folder / "asset.usd"
        path.unlink(missing_ok=True)
        author(path, EntitySpec(family, role, "template/compound", (0, 0, 0), params), "compound")
        stage = Usd.Stage.Open(str(path))
        opaque = (
            params["parts"]
            if role == "static"
            else [
                p
                for p in params["parts"]
                if p["name"]
                in ("housing", "top_cap", "button", "parking_flange", "tip_collar", "shoulder")
            ]
        )
        finish(stage, opaque, folder, texture, color, family, design)
        if role == "movable":
            for p in opaque:
                if p["name"] in ("housing", "top_cap", "shoulder"):
                    outline_mesh(stage, f"/Model/{p['name']}/geometry", p["half_size"], design)
            for name in ("barrel", "tip_upper", "tip_lower", "liquid"):
                optical(
                    stage,
                    f"/Model/{name}",
                    folder,
                    "science_process",
                    (0.90, 0.94, 0.96),
                    0.16 if name == "barrel" else 0.35,
                )
        stage.GetRootLayer().Save()
    params["usd_path"] = "asset.usd"
    (folder / "parameters.yaml").write_text(
        yaml.safe_dump(dict(asset_id="template/compound", parameters=params), sort_keys=False)
    )
    meta = dict(
        physics=dict(role=role),
        visual=dict(attributes=dict(design=design, texture=texture, color=color)),
        geometry=dict(units="m", **geometry),
        active={},
        passive=dict(functions=functions),
        limitations=["Reduced volume and indicator model; no CFD or calibrated chemistry."],
    )
    meta["annotation_convention"] = dict(units="m", frame="owner-link local", quaternion="WXYZ")
    if role == "movable":
        meta["passive"]["functional"] = dict(
            grasp=dict(
                base_link="/Model",
                frame=[[*params["grasp_local_offset_m"], 0, 1, 0, 0]],
                reference="Panda finger midpoint; pads contact the upper housing",
                consumer="parameters.grasp_local_offset_m",
            ),
            tip=dict(
                base_link="/Model",
                frame=[[*params["electric_pump"]["tip_local_m"], 1, 0, 0, 0]],
                consumer="electric_pump.tip_local_m; physical tip ray and immersion sample",
            ),
            parking=dict(
                base_link="/Model",
                frame=[[0, 0, -0.06, 1, 0, 0, 0]],
                consumer="task placement_root_height_m; flange underside",
            ),
        )
        meta["active"] = dict(
            electric_pump=dict(
                parameters=params["electric_pump"],
                consumer="ElectricPipetteObject and PipetteModel",
            )
        )
        meta["limitations"].append(
            "Pump is rate-limited actuation; the visible button is not separately pressable."
        )
    elif not size:
        meta["passive"]["functional"] = dict(
            support=dict(
                base_link="/Model",
                frame=[[0, 0, 0.214, 1, 0, 0, 0]],
                consumer="support_height_m, support contact sensor and place target",
            )
        )
    if size:
        meta["visual"]["attributes"]["size"] = size
        meta["limitations"].append(
            "Fixed open vessel; pouring and handheld transport are not declared."
        )
        meta["limitations"].append(
            "Glass uses thin transmission and omits its opaque shadow approximation for liquid readability."
        )
        meta["passive"]["functional"] = dict(
            opening=dict(
                base_link="/Model",
                frame=[[0, 0, geometry["height_m"], 1, 0, 0, 0]],
                consumer="PipetteTask liquid_vessel geometry and tip ray; annotations are descriptive",
            )
        )
    (folder / "metadata.json").write_text(json.dumps(meta, indent=2) + "\n")
    manifest = dict(
        asset_id=family + "_" + variant,
        version=1,
        category="container" if size else "tool",
        family=family,
        variant=variant,
        parameters="parameters.yaml",
        metadata="metadata.json",
        usd="asset.usd",
        files=["asset.usd", "parameters.yaml", "metadata.json"],
        units="m_kg_s",
        license="CC-BY-NC-4.0 AND Apache-2.0" if size else "Apache-2.0",
        author_script="scripts/build_assets/pipetting_assets.py",
        acceptance=dict.fromkeys(("collision_overlay", "functions", "robot_video"), "not_checked"),
    )
    if size:
        manifest["source"] = "../../../../laboratory_beaker/designs/source.json"
        manifest["license_file"] = "../../../../laboratory_beaker/designs/DATA_LICENSE.txt"
    (folder / "asset.json").write_text(json.dumps(manifest, indent=2) + "\n")
    refresh_dependencies(folder / "asset.json")
    if size:
        manifest = json.loads((folder / "asset.json").read_text())
        manifest["dependencies"] += [
            manifest["source"],
            manifest["license_file"],
            "../../../../laboratory_beaker/designs/ATTRIBUTION.txt",
        ]
        (folder / "asset.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return folder


def register(bundles):
    from rbench.env.scene.assets import AssetLibrary
    from scripts.build_assets.build_asset_index import build as build_index
    from scripts.build_assets.package import register as register_one

    library = AssetLibrary(ROOT / "assets")
    path = ROOT / "assets/catalog/warehouse/manufactured_designs.yaml"
    catalog = yaml.safe_load(path.read_text())
    combined_path = path.with_name("manufactured_assets.yaml")
    combined = yaml.safe_load(combined_path.read_text())
    for family, designs, textures in (
        ("pipetting_beaker", DESIGNS, ("clear",)),
        ("precision_pipette", PIPETTES, TEXTURES),
        ("pipette_holder", STANDS, TEXTURES),
        ("sedimentation_beaker", DESIGNS, ("clear",)),
        ("sample_beaker", DESIGNS, ("clear",)),
        ("transfer_beaker", DESIGNS, ("clear",)),
        (
            "water_dispenser",
            ("d1_box", "d2_arch", "d3_tower", "d4_side", "d5_bridge"),
            TEXTURES,
        ),
        (
            "liquid_dispenser",
            ("round_column", "square_column", "twin_rod", "gantry", "cantilever"),
            TEXTURES,
        ),
        ("drain_tray", ("legged", "rimmed", "ribbed", "round_feet", "braced"), TEXTURES),
        (
            "drain_debris",
            ("folded", "double_fold", "tented", "corner_flap", "split_flap"),
            ("kraft_fiber", "corrugated_paper", "coated_paper", "fine_kraft", "fine_corrugated"),
        ),
        ("drain_plumbing", ("straight", "elbow", "offset", "double_rail", "low_arch"), TEXTURES),
        ("capped_sample_vessel", ("rounded", "oval", "faceted", "flat", "stepped"), TEXTURES),
        ("sample_lid", ("rounded", "oval", "faceted", "flat", "stepped"), TEXTURES),
        (
            "wet_parcel",
            ("sealed_carton", "tuck_carton", "strapped_carton", "padded_mailer", "wrapped_parcel"),
            ("kraft_fiber", "corrugated_paper", "coated_paper", "fine_kraft", "fine_corrugated"),
        ),
        ("incubation_vial", ("round", "shouldered", "faceted", "square", "wide"), TEXTURES),
        ("thermal_station", ("low_box", "rounded", "ribbed", "footed", "flanged"), TEXTURES),
        (
            "distillation_assembly",
            ("single_rod", "twin_rod", "rear_frame", "round_base", "wide_base"),
            TEXTURES,
        ),
        ("curing_sample", ("square", "rounded", "faceted", "oval", "wide_frame"), TEXTURES),
        ("exposure_shutter", ("bar", "oval", "faceted", "flat", "stepped"), TEXTURES),
        (
            "process_reactor",
            ("low_base", "twin_rod", "rear_frame", "round_base", "wide_base"),
            TEXTURES,
        ),
        ("process_console", ("low_box", "flanged", "ribbed", "rounded", "footed"), TEXTURES),
        ("temperature_display", ("low_box", "flanged", "ribbed", "rounded", "footed"), TEXTURES),
        ("composition_display", ("low_box", "flanged", "ribbed", "rounded", "footed"), TEXTURES),
        ("culture_panel", ("low_box", "flanged", "ribbed", "rounded", "footed"), TEXTURES),
        (
            "inspection_container",
            ("plain", "ribbed", "reinforced", "rimmed", "footed"),
            TEXTURES,
        ),
        ("inspection_cover", ("round", "oval", "faceted", "flat", "stepped"), TEXTURES),
        (
            "inspection_station",
            ("single_post", "twin_post", "braced", "round_base", "wide_base"),
            TEXTURES,
        ),
        ("status_beacon", ("round", "oval", "faceted", "square", "stepped"), TEXTURES),
        ("collection_beaker", DESIGNS, ("clear",)),
        (
            "pushbutton",
            ("round_flat", "round_raised", "mushroom", "square", "rectangular"),
            TEXTURES,
        ),
        ("control_box", ("low_box", "flanged", "ribbed", "rounded", "footed"), TEXTURES),
        (
            "separatory_funnel",
            ("pear", "long_pear", "conical", "cylindrical", "wide_pear"),
            ("clear",),
        ),
        ("separation_stopcock", ("bar", "oval", "wing", "round", "faceted"), TEXTURES),
        ("separation_stand", STANDS, TEXTURES),
    ):
        if family not in {folder.parents[2].name for folder in bundles}:
            continue
        category = next(
            folder.parents[3].name for folder in bundles if folder.parents[2].name == family
        )
        if family not in catalog["families"]:
            catalog["families"][family] = dict(
                root=f"models/{category}/{family}",
                designs=list(designs),
                textures=list(textures),
                colors=list(COLORS),
                assets={},
            )
        if family == "drain_debris":
            catalog["families"][family]["colors"] = ["kraft", "ivory", "red", "blue", "olive"]
            catalog["families"][family]["textures"] = list(textures)
        if family == "wet_parcel":
            catalog["families"][family]["colors"] = ["kraft", "ivory", "red", "blue", "olive"]
        if family == "pushbutton":
            catalog["families"][family]["colors"] = ["green", "red", "blue", "white", "yellow"]
            catalog["colors"].setdefault("yellow", [0.9, 0.7, 0.06])
        if family == "transfer_beaker":
            catalog["families"][family]["sizes"] = ["25ml", "100ml"]
        if family == "pipetting_beaker":
            catalog["families"][family].update(
                sizes=["50ml", "200ml"],
                texture_exception="Clear glass; color changes printed markings only.",
            )
    for folder in bundles:
        meta = json.loads((folder / "asset.json").read_text())
        rel = folder.relative_to(ROOT / "assets").as_posix()
        key = register_one(library, rel, meta)
        combined["assets"][key] = dict(asset=key, bundle=rel)
        catalog["families"][meta["family"]]["assets"][meta["variant"]] = dict(asset=key)
    path.write_text(yaml.safe_dump(catalog, sort_keys=False))
    combined_path.write_text(yaml.safe_dump(combined, sort_keys=False))
    documents, manifest = build_index(ROOT)
    for name, document in {**documents, "index": manifest}.items():
        (ROOT / f"assets/catalog/{name}.yaml").write_text(yaml.safe_dump(document, sort_keys=False))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--all", action="store_true")
    args = parser.parse_args()
    bundles = []
    for family, designs, textures, sizes in (
        ("pipetting_beaker", DESIGNS, ("clear",), ("50ml", "200ml")),
        ("precision_pipette", PIPETTES, TEXTURES, (None,)),
        ("pipette_holder", STANDS, TEXTURES, (None,)),
    ):
        for design in designs if args.all else designs[:1]:
            for texture in textures if args.all else textures[:1]:
                for color in COLORS if args.all else ("white",):
                    for size in sizes:
                        bundles.append(build(family, design, texture, color, size))
    register(bundles)
    print(f"Built {len(bundles)} pipetting bundles")


if __name__ == "__main__":
    main()
