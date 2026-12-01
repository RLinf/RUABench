"""Selectable reactor supports and dedicated DO-meter housings over frozen R6 geometry.

Reuses the accepted fine-foam asset and ChemLab-derived instrument/probe meshes.
Only exterior structures and localized finishes vary. No process or task changes.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import os
from pathlib import Path

import numpy as np
import yaml
from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade
from scipy.spatial import ConvexHull

from scripts.build_assets.geometry import parts
from scripts.build_assets.mixing_assets import COLORS, TEXTURES, part
from scripts.build_assets.package import refresh_dependencies

ANGLE = math.radians(15)
MR = np.array(
    [[0, -math.sin(ANGLE), math.cos(ANGLE)], [1, 0, 0], [0, math.cos(ANGLE), math.sin(ANGLE)]]
)

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs/foam-assets"
MODELS = ROOT / "assets/models/furniture"
REACTOR_DESIGNS = (
    "rectangular_plate",
    "round_plate",
    "chamfered_plate",
    "four_feet",
    "runner_base",
)
DISPLAY_DESIGNS = (
    "rounded_shell",
    "chamfered_shell",
    "flanged_shell",
    "ribbed_back",
    "wide_kickstand",
)
SOURCES = {
    "foam_manual_reactor": MODELS / "foam_manual_reactor/variants/vertical_laboratory_white/v11",
    "foam_manual_display": MODELS / "foam_manual_display/variants/vertical_laboratory_white/v1",
}
REFERENCE_URLS = {
    "foam_manual_reactor": [
        "https://www.eppendorf.com/de-en/Products/Bioprocess/Glass-Bioreactors/BioFlo120-Bioreactors-p-PF-181258",
        "https://shop.sartorius.com/medias/Univessel-Glass-Reliability-and-Continuity.pdf",
    ],
    "foam_manual_display": [
        "https://www.metrohm.com/en/products/2/9130/29130220.html",
        "https://www.metrohm.com/en/products/6/2001/62001130.html",
    ],
}


def digest(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def dump(p, v):
    Path(p).write_text(json.dumps(v, indent=2) + "\n")


def loadp(p):
    return yaml.safe_load(Path(p).read_text())["parameters"]


def new_reference(path, source):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise FileExistsError("Immutable candidate already exists: " + str(path))
    s = Usd.Stage.CreateNew(str(path))
    root = UsdGeom.Xform.Define(s, "/Model").GetPrim()
    s.SetDefaultPrim(root)
    root.GetReferences().AddReference(os.path.relpath(source, path.parent), "/Model")
    UsdGeom.SetStageUpAxis(s, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(s, 1)
    return s


def disable(s, p, names):
    for name in names:
        s.OverridePrim("/Model/" + name).SetActive(False)
    p["parts"] = [i for i in p["parts"] if i["name"] not in names]


def add(s, p, item):
    parts(s, "/Model", [item])
    p["parts"].append(item)
    return "/Model/" + item["name"]


def setmesh(s, path, vertices, faces, collision=False, physical_material=None):
    s.RemovePrim(path)
    m = UsdGeom.Mesh.Define(s, path)
    m.CreatePointsAttr(np.asarray(vertices, np.float32).tolist())
    m.CreateFaceVertexCountsAttr([len(f) for f in faces])
    m.CreateFaceVertexIndicesAttr([int(i) for f in faces for i in f])
    m.CreateSubdivisionSchemeAttr("none")
    m.CreateDoubleSidedAttr(True)
    if collision:
        UsdPhysics.CollisionAPI.Apply(m.GetPrim())
        UsdPhysics.MeshCollisionAPI.Apply(m.GetPrim()).CreateApproximationAttr("convexHull")
    if physical_material:
        mat = UsdShade.Material(s.GetPrimAtPath(physical_material))
        UsdShade.MaterialBindingAPI.Apply(m.GetPrim()).Bind(mat)
        if collision:
            UsdShade.MaterialBindingAPI.Apply(m.GetPrim()).Bind(mat, materialPurpose="physics")
    # Stable planar UVs per face; preserves geometry and separates material from physics.
    v = np.asarray(vertices, float)
    uv = []
    for f in faces:
        a = v[list(f)]
        normal = np.cross(a[1] - a[0], a[2] - a[0])
        axes = [i for i in range(3) if i != int(np.argmax(np.abs(normal)))]
        size = np.maximum(np.ptp(v[:, axes], axis=0), 1e-6)
        uv.extend(((a[:, axes] - v[:, axes].min(axis=0)) / size).tolist())
    UsdGeom.PrimvarsAPI(m).CreatePrimvar(
        "st", Sdf.ValueTypeNames.TexCoord2fArray, "faceVarying"
    ).Set(uv)
    return m


def extrusion(outline, z0, z1):
    n = len(outline)
    vertices = [(x, y, z) for z in [z0, z1] for x, y in outline]
    faces = [list(reversed(range(n))), list(range(n, 2 * n))] + [
        [i, (i + 1) % n, (i + 1) % n + n, i + n] for i in range(n)
    ]
    return np.array(vertices), faces


def chamfer_outline(hx, hy, cut=0.18):
    return [
        (x * hx, y * hy)
        for x, y in [
            (-1 + cut, -1),
            (1 - cut, -1),
            (1, -1 + cut),
            (1, 1 - cut),
            (1 - cut, 1),
            (-1 + cut, 1),
            (-1, 1 - cut),
            (-1, -1 + cut),
        ]
    ]


def reactor_design(design):
    family = "foam_manual_reactor"
    source = SOURCES[family]
    folder = MODELS / family / "designs" / design / "v1"
    s = new_reference(folder / "geometry.usd", source / "asset.usd")
    p = copy.deepcopy(loadp(source / "parameters.yaml"))
    disable(s, p, ["base"])
    base = part("series_base", [0.125, 0.105, 0.009], [0.075, 0.13, 0.809], color=COLORS["white"])
    if design == "round_plate":
        base.update(shape="cylinder", half_size=[0.145, 0.145, 0.009])
    elif design == "chamfered_plate":
        base["half_size"] = [0.135, 0.110, 0.009]
    elif design in ("four_feet", "runner_base"):
        base.update(half_size=[0.125, 0.105, 0.006], position=[0.075, 0.13, 0.812])
    path = add(s, p, base)
    if design == "chamfered_plate":
        v, f = extrusion(chamfer_outline(0.135, 0.110, 0.23), -0.009, 0.009)
        setmesh(s, path + "/geometry", v, f, True, path + "/Material")
    if design == "four_feet":
        for i, (x, y) in enumerate([(x, y) for x in [-0.03, 0.18] for y in [0.045, 0.215]]):
            add(
                s,
                p,
                part(
                    "series_foot" + str(i),
                    [0.008, 0.008, 0.003],
                    [x, y, 0.803],
                    shape="cylinder",
                    color=[0.055, 0.065, 0.07],
                    contact_offset_m=0.00005,
                ),
            )
    elif design == "runner_base":
        for i, y in enumerate([0.065, 0.195]):
            add(
                s,
                p,
                part(
                    "series_runner" + str(i),
                    [0.115, 0.008, 0.003],
                    [0.075, y, 0.803],
                    color=[0.055, 0.065, 0.07],
                    contact_offset_m=0.00005,
                ),
            )
    # Frozen metal/glass/head plate/probe/foam remain the referenced R6 parts.
    names = ["series_base", "motor"]
    s.GetRootLayer().Save()
    dump(folder / "parameters.json", p)
    return folder, p, names


def mesh_world(s, pr):
    mesh = UsdGeom.Mesh(pr)
    v = np.asarray(mesh.GetPointsAttr().Get(), float)
    mat = UsdGeom.XformCache().GetLocalToWorldTransform(pr)
    return np.array([tuple(mat.Transform(Gf.Vec3d(*x))) for x in v])


def display_design(design):
    family = "foam_manual_display"
    source = SOURCES[family]
    folder = MODELS / family / "designs" / design / "v1"
    s = new_reference(folder / "geometry.usd", source / "asset.usd")
    p = copy.deepcopy(loadp(source / "parameters.yaml"))
    disable(s, p, ["housing_contact"])
    colors = ["housing_upper", "housing_lower", "base"]
    house = ["housing_upper", "housing_lower", "housing_seam"]
    q = next(i for i in p["parts"] if i["name"] == "screen")["orientation_wxyz"]
    if design == "chamfered_shell":
        disable(s, p, house)
        house = []
        colors = ["series_housing", "base"]
        it = part(
            "series_housing",
            [0.073, 0.089, 0.017],
            list(MR @ np.array([0, 0, 0.017])),
            orientation_wxyz=q,
            collision=False,
        )
        path = add(s, p, it)
        v, f = extrusion(chamfer_outline(0.073, 0.089, 0.30), -0.017, 0.017)
        setmesh(s, path + "/geometry", v, f, False, path + "/Material")
        house.append("series_housing")
    elif design == "flanged_shell":
        it = part(
            "series_case_flange",
            [0.079, 0.094, 0.0015],
            list(MR @ np.array([0, 0, -0.0005])),
            orientation_wxyz=q,
        )
        path = add(s, p, it)
        v, f = extrusion(chamfer_outline(0.079, 0.094, 0.18), -0.0015, 0.0015)
        setmesh(s, path + "/geometry", v, f, True, path + "/Material")
        house.append(it["name"])
        colors.append(it["name"])
    elif design == "ribbed_back":
        for i, y in enumerate([-0.045, 0, 0.045]):
            it = part(
                "series_back_rib" + str(i),
                [0.065, 0.002, 0.002],
                list(MR @ np.array([0, y, -0.002])),
                orientation_wxyz=q,
            )
            add(s, p, it)
            house.append(it["name"])
            colors.append(it["name"])
    elif design == "wide_kickstand":
        disable(s, p, ["base", "stem", "arm"])
        colors.remove("base")
        b = part("series_wide_base", [0.077, 0.090, 0.006], [-0.025, 0, -0.108])
        path = add(s, p, b)
        v, f = extrusion(chamfer_outline(0.077, 0.09, 0.18), -0.006, 0.006)
        setmesh(s, path + "/geometry", v, f, True, path + "/Material")
        colors.append(b["name"])
        from scripts.build_assets.dispensing_assets import tube

        for i, sign in enumerate([-1, 1]):
            add(
                s,
                p,
                tube(
                    "series_kick_brace" + str(i),
                    [-0.065, sign * 0.052, -0.102],
                    [0.0067, sign * 0.045, -0.025],
                    0.0055,
                ),
            )
    # Actual rounded/chamfered outer case hull replaces the old simple invisible box.
    # Addition colliders (ribs/flange) remain explicit; housing hull covers its shell only.
    vertices = []
    for name in house:
        for pr in Usd.PrimRange(s.GetPrimAtPath("/Model/" + name)):
            if pr.IsA(UsdGeom.Mesh):
                vertices.extend(mesh_world(s, pr))
            elif pr.IsA(UsdGeom.Cube):
                size = float(UsdGeom.Cube(pr).GetSizeAttr().Get()) / 2
                matrix = UsdGeom.XformCache().GetLocalToWorldTransform(pr)
                vertices.extend(
                    tuple(matrix.Transform(Gf.Vec3d(x, y, z)))
                    for x in [-size, size]
                    for y in [-size, size]
                    for z in [-size, size]
                )
    points = np.asarray(vertices, float)
    hull = ConvexHull(points)
    center = (points.min(axis=0) + points.max(axis=0)) / 2
    half = (points.max(axis=0) - points.min(axis=0)) / 2
    it = part("series_housing_contact", half.tolist(), center.tolist(), visible=False)
    path = add(s, p, it)
    setmesh(
        s, path + "/geometry", points - center, hull.simplices.tolist(), True, path + "/Material"
    )
    # At fixed entity z=.915 the pad bottom z=-.115 meets the table z=.800.
    base = next(i for i in p["parts"] if i["name"] in ("base", "series_wide_base"))
    for i, (sx, sy) in enumerate([(-1, -1), (-1, 1), (1, -1), (1, 1)]):
        add(
            s,
            p,
            part(
                "series_rubber_pad" + str(i),
                [0.004, 0.004, 0.0005],
                [
                    base["position"][0] + sx * (base["half_size"][0] - 0.009),
                    sy * (base["half_size"][1] - 0.009),
                    -0.1145,
                ],
                shape="cylinder",
                color=[0.04, 0.05, 0.05],
                contact_offset_m=0.00005,
            ),
        )
    s.GetRootLayer().Save()
    dump(folder / "parameters.json", p)
    return folder, p, colors


def existing_uv(s, prim):
    if not prim.IsA(UsdGeom.Mesh):
        return
    m = UsdGeom.Mesh(prim)
    api = UsdGeom.PrimvarsAPI(m)
    if api.GetPrimvar("st"):
        return
    # Source meshes normally carry UVs; use a proper face-varying projection otherwise.
    v = np.asarray(m.GetPointsAttr().Get(), float)
    idx = list(m.GetFaceVertexIndicesAttr().Get())
    offset = 0
    uv = []
    for count in m.GetFaceVertexCountsAttr().Get():
        a = v[idx[offset : offset + count]]
        offset += count
        norm = np.cross(a[1] - a[0], a[2] - a[0])
        axes = [i for i in range(3) if i != int(np.argmax(np.abs(norm)))]
        size = np.maximum(np.ptp(v[:, axes], axis=0), 1e-6)
        uv.extend(((a[:, axes] - v[:, axes].min(axis=0)) / size).tolist())
    api.CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, "faceVarying").Set(uv)


def finish(s, folder, names, texture, color):
    path = "/Model/SeriesFinish"
    m = UsdShade.Material.Define(s, path)
    sh = UsdShade.Shader.Define(s, path + "/Shader")
    sh.CreateIdAttr("UsdPreviewSurface")
    sh.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*COLORS[color]))
    sh.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.42)
    sh.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(
        0.55 if texture == "brushed_metal" else 0
    )
    sh.CreateOutput("surface", Sdf.ValueTypeNames.Token)
    m.CreateSurfaceOutput().ConnectToSource(sh.ConnectableAPI(), "surface")
    if texture != "clear_factory":
        uv = UsdShade.Shader.Define(s, path + "/UV")
        uv.CreateIdAttr("UsdPrimvarReader_float2")
        uv.CreateInput("varname", Sdf.ValueTypeNames.Token).Set("st")
        uv.CreateOutput("result", Sdf.ValueTypeNames.Float2)
        for channel, kind, out in [
            ("normal", Sdf.ValueTypeNames.Normal3f, "rgb"),
            ("roughness", Sdf.ValueTypeNames.Float, "r"),
        ]:
            file = ROOT / f"assets/models/containers/receptacle/surfaces/{texture}_{channel}.png"
            if not file.is_file():
                raise FileNotFoundError(file)
            tex = UsdShade.Shader.Define(s, path + "/" + channel)
            tex.CreateIdAttr("UsdUVTexture")
            tex.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(
                Sdf.AssetPath(os.path.relpath(file, folder))
            )
            tex.CreateInput("sourceColorSpace", Sdf.ValueTypeNames.Token).Set("raw")
            tex.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(
                uv.ConnectableAPI(), "result"
            )
            if channel == "normal":
                tex.CreateInput("scale", Sdf.ValueTypeNames.Float4).Set(Gf.Vec4f(2, 2, 2, 1))
                tex.CreateInput("bias", Sdf.ValueTypeNames.Float4).Set(Gf.Vec4f(-1, -1, -1, 0))
            tex.CreateOutput(
                out, Sdf.ValueTypeNames.Float3 if out == "rgb" else Sdf.ValueTypeNames.Float
            )
            sh.CreateInput(channel, kind).ConnectToSource(tex.ConnectableAPI(), out)
    for name in names:
        for prim in Usd.PrimRange(s.GetPrimAtPath("/Model/" + name)):
            if prim.IsA(UsdGeom.Gprim):
                existing_uv(s, prim)
                UsdShade.MaterialBindingAPI.Apply(prim).Bind(m)


def package(family, design, texture, color, designfolder, p, names):
    attrs = dict(design=design, texture=texture, color=color)
    variant = "_".join(attrs.values())
    folder = MODELS / family / "variants" / variant / "v1"
    s = new_reference(folder / "asset.usd", designfolder / "geometry.usd")
    finish(s, folder, names, texture, color)
    s.GetRootLayer().Save()
    params = json.loads(json.dumps(p, default=float))
    params["usd_path"] = "asset.usd"
    for item in params["parts"]:
        if item["name"] in names:
            item["color"] = list(COLORS[color])
    (folder / "parameters.yaml").write_text(
        yaml.safe_dump(dict(asset_id="template/compound", parameters=params), sort_keys=False)
    )
    meta = json.loads((SOURCES[family] / "metadata.json").read_text())
    meta["visual"]["attributes"] = attrs
    meta["geometry"].update(
        design=design,
        shared_design_layer=os.path.relpath(designfolder / "geometry.usd", folder),
        exterior_parts=names,
    )
    meta["visual"]["attribute_scope"] = dict(
        color=names,
        texture=names if texture != "clear_factory" else [],
        fixed=[
            "glass",
            "liquid",
            "foam",
            "DO_digits",
            "functional_labels",
            "exposed_structure_metal",
        ],
        texture_exception="One fixed transparent optical material; structural metal and process visuals are unchanged."
        if family == "foam_manual_reactor"
        else None,
    )
    if texture == "brushed_metal":
        meta["visual"]["finish_interpretation"] = (
            "Colored anodized aluminium instrument skin, not painted bare steel."
        )
    for source in meta.get("sources", []):
        source["adaptations"] = (
            "Only the immersed DO-probe meshes from the ChemLab Metrohm source are retained in this reactor; vessel, support and foam are RBench adaptations. No source housing, keys or LCD are part of this reactor."
            if family == "foam_manual_reactor"
            else "Original ChemLab Metrohm housing meshes reused where stated; display surface and readable DO digits are RBench adaptations. No source control keys retained."
        )
    meta["sources"] += [
        dict(url=url, role="physical-form reference only, not a downloaded model")
        for url in REFERENCE_URLS[family]
    ]
    dump(folder / "metadata.json", meta)
    provenance = dict(
        base_asset=str(SOURCES[family].relative_to(ROOT / "assets")),
        base_asset_sha256=digest(SOURCES[family] / "asset.usd"),
        design_source=str((designfolder / "geometry.usd").relative_to(ROOT / "assets")),
        reference_urls=REFERENCE_URLS[family],
        revision="r7-attribute-series-v1",
        localization=meta["visual"]["attribute_scope"],
    )
    dump(folder / "source.json", provenance)
    manifest = dict(
        asset_id=family + "_" + variant,
        family=family,
        version=1,
        variant=variant,
        category="furniture",
        units="m_kg_s",
        usd="asset.usd",
        parameters="parameters.yaml",
        metadata="metadata.json",
        files=["asset.usd", "parameters.yaml", "metadata.json", "source.json"],
        license="CC-BY-NC-4.0",
        author_script="scripts/build_assets/foam_reactor_display_series.py",
        acceptance=dict(
            collision_overlay="not_checked", functions="not_checked", robot_video="not_checked"
        ),
    )
    dump(folder / "asset.json", manifest)
    refresh_dependencies(folder / "asset.json")
    return dict(path=str(folder), attributes=attrs, asset_id=manifest["asset_id"], version=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--first-only", action="store_true")
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    families = {}
    for family, designs, textures, builder in [
        ("foam_manual_reactor", REACTOR_DESIGNS, ("clear_factory",), reactor_design),
        ("foam_manual_display", DISPLAY_DESIGNS, TEXTURES, display_design),
    ]:
        bundles = []
        representatives = []
        for design in designs:
            designfolder = MODELS / family / "designs" / design / "v1"
            if args.resume and (designfolder / "geometry.usd").is_file():
                p = json.loads((designfolder / "parameters.json").read_text())
                names = json.loads((designfolder / "finish-parts.json").read_text())
            else:
                designfolder, p, names = builder(design)
                dump(designfolder / "finish-parts.json", names)
            for texture in textures:
                for color in COLORS:
                    folder = MODELS / family / "variants" / f"{design}_{texture}_{color}" / "v1"
                    if args.resume and (folder / "asset.json").is_file():
                        m = json.loads((folder / "asset.json").read_text())
                        row = dict(
                            path=str(folder),
                            attributes=dict(design=design, texture=texture, color=color),
                            asset_id=m["asset_id"],
                            version=1,
                        )
                    else:
                        row = package(family, design, texture, color, designfolder, p, names)
                    bundles.append(row)
                    if color == "white" and texture == textures[0]:
                        representatives.append(str(folder))
                    if args.first_only:
                        dump(OUT / "reactor-meter-first.json", row)
                        print(json.dumps(row), flush=True)
                        return
            print(
                json.dumps(dict(family=family, design=design, completed_combinations=len(bundles))),
                flush=True,
            )
        families[family] = dict(
            family=family,
            root_relative_to_assets="models/furniture/" + family,
            designs=list(designs),
            textures=list(textures),
            colors=list(COLORS),
            bundles=bundles,
            representatives=representatives,
        )
    dump(
        OUT / "reactor-meter-series.json",
        dict(
            families=families,
            scope="150 family combinations, not 150 scenes; current source baseline preserved.",
        ),
    )
    print("SERIES_COMPLETE", flush=True)


if __name__ == "__main__":
    main()
