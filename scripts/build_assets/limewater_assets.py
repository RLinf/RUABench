"""Build limewater hardware and its process displays from prepared source meshes."""

import argparse
import json
import math
import os
import shutil
from pathlib import Path

import numpy as np
import yaml
from pxr import Gf, Sdf, Tf, Usd, UsdGeom, UsdPhysics, UsdShade

from rbench.env.scene.scene_types import EntitySpec
from scripts.build_assets.geometry import author
from scripts.build_assets.mixing_assets import mesh_copy, optical, part

ROOT = Path(__file__).resolve().parents[2]

SOURCE = ROOT / "assets/models/laboratory/limewater_hardware/designs/baseline/v1"

BASE = ROOT / "assets/models/laboratory/limewater_hardware/variants"


def relative(path, folder):
    return os.path.relpath(path, folder).replace("\\", "/")


def optical_material(stage, path, folder, opacity=0.04, color=(0.96, 0.98, 1)):
    mat = UsdShade.Material.Define(stage, path)
    sh = UsdShade.Shader.Define(stage, path + "/Transmission")
    sh.CreateImplementationSourceAttr(UsdShade.Tokens.sourceAsset)
    sh.SetSourceAsset(
        Sdf.AssetPath(relative(ROOT / "assets/shared/materials/science_process.mdl", folder)), "mdl"
    )
    sh.SetSourceAssetSubIdentifier("science_process", "mdl")
    sh.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*color))
    sh.CreateInput("opacity", Sdf.ValueTypeNames.Float).Set(opacity)
    sh.CreateOutput("out", Sdf.ValueTypeNames.Token)
    mat.CreateSurfaceOutput("mdl").ConnectToSource(sh.ConnectableAPI(), "out")
    return mat


def visual(stage, path, source, folder):
    prim = UsdGeom.Xform.Define(stage, path).GetPrim()
    prim.GetReferences().AddReference(relative(source, folder), "/Model")
    mat = optical_material(stage, path + "/ClearTube", folder, 0.025)
    for p in list(Usd.PrimRange(prim)):
        if p.IsA(UsdGeom.Gprim):
            material = UsdShade.MaterialBindingAPI(p).ComputeBoundMaterial()[0]
            if material and "Clear_glass_placeholder" in str(material.GetPath()):
                UsdShade.MaterialBindingAPI.Apply(p).Bind(mat)


def save(folder, parameters, entity_id, position, kind="compound", source=None, *, entities):
    parameters = {**parameters, "usd_path": "asset.usd"}
    (folder / "parameters.yaml").write_text(
        yaml.safe_dump({"asset_id": "template/" + kind, "parameters": parameters}, sort_keys=False)
    )
    meta = {
        "physics": {"role": "mechanism" if kind == "hinge" else "static"},
        "visual": {
            "attributes": {
                "design": "laboratory_baseline",
                "texture": "physical_materials",
                "color": "graphite",
            }
        },
        "geometry": {"units": "m"},
        "active": {},
        "passive": {
            "functions": ["physical quarter-turn operation"]
            if kind == "hinge"
            else ["fixed laboratory support"]
        },
        "source": source
        or {
            "type": "parameterized authoring",
            "generator": "scripts/build_assets/limewater_geometry.py",
        },
    }
    (folder / "metadata.json").write_text(json.dumps(meta, indent=2) + "\n")
    actual = {**parameters, "usd_path": str(folder / "asset.usd")}
    entities.append(
        {
            "entity_id": entity_id,
            "role": "mechanism" if kind == "hinge" else "static",
            "asset_id": "template/" + kind,
            "position": position,
            "prim_path": "/World/Limewater_" + entity_id,
            "parameters": actual,
        }
    )


def build_baseline():
    manifest = json.loads((SOURCE / "manifest.json").read_text())

    for entry in manifest.values():
        for item in entry["collision_parts"]:
            item["name"] = Tf.MakeValidIdentifier(item["name"])
            item["color"] = [0.5, 0.55, 0.58]

    entities = []

    for name in ["cylinder", "flowmeter", "stand", "tubing"]:
        entry = manifest[name]
        folder = BASE / name / "v1"
        folder.mkdir(parents=True, exist_ok=True)
        p = {"parts": entry["collision_parts"], "half_size": [0.18, 0.18, 0.42]}
        if name == "flowmeter":
            p["parts"].append(
                part(
                    "float",
                    [0.0032, 0.0032, 0.0032],
                    [0, 0, 0.080],
                    color=(0.02, 0.02, 0.02),
                    collision=False,
                    shape="sphere",
                )
            )
        if not p["parts"]:
            p["parts"] = [part("anchor", [0.001] * 3, [0, 0, 0], collision=False, visible=False)]
        asset = folder / "asset.usd"
        asset.unlink(missing_ok=True)
        stage = author(
            asset, EntitySpec(name, "static", "template/compound", (0, 0, 0), p), "compound"
        )
        visual(stage, "/Model/visual", ROOT / entry["visual"], folder)
        if name == "flowmeter":
            stage.OverridePrim("/Model/visual/flowmeter_float").SetActive(False)
        stage.GetRootLayer().Save()
        save(
            folder,
            p,
            name,
            [entry["origin_m"][0], entry["origin_m"][1], 0.8 + entry["origin_m"][2]],
            entities=entities,
        )

    folder = BASE / "quarter_turn_valve/v1"

    folder.mkdir(parents=True, exist_ok=True)

    p = {
        "axis": [0, 0, 1],
        "angle_limits_rad": [-math.pi / 2, 0],
        "initial_angle_rad": 0,
        "mass_kg": 0.055,
        "inertia_diagonal_kg_m2": [0.000003, 0.00013, 0.00013],
        "center_of_mass_m": [0.050, 0, 0.005],
        "half_size": [0.10, 0.05],
        "joint_stiffness": 0,
        "joint_damping": 0.08,
        "effort_limit_nm": 0.5,
        "handle_offset_m": [0.068, 0, 0.006],
        "fixed_parts": manifest["valve_fixed"]["collision_parts"],
        "moving_parts": manifest["valve_moving"]["collision_parts"],
    }

    asset = folder / "asset.usd"

    asset.unlink(missing_ok=True)

    stage = author(asset, EntitySpec("valve", "mechanism", "template/hinge", (0, 0, 0), p), "hinge")

    visual(stage, "/Model/fixed/visual", ROOT / manifest["valve_fixed"]["visual"], folder)

    visual(stage, "/Model/moving/visual", ROOT / manifest["valve_moving"]["visual"], folder)

    stage.GetRootLayer().Save()

    save(folder, p, "valve", [-0.10, -0.10, 0.90], kind="hinge", entities=entities)

    folder = BASE / "beaker/v1"

    folder.mkdir(parents=True, exist_ok=True)

    src = ROOT / "assets/models/containers/laboratory_beaker/designs/labutopia.usda"

    radial_scale = 0.043 / 0.954128623008728

    height = 0.124

    inner_profile = [
        (0, 0.016592882573604584),
        (0.7539553046226501, 0.016592882573604584),
        (0.8318917751312256, 0.022680671885609627),
        (0.895517110824585, 0.03928528353571892),
        (0.9384046792984009, 0.06391886621713638),
        (0.954128623008728, 0.0940934419631958),
    ]

    profile = [(max(0, r * radial_scale - 0.0003), z * height + 0.00025) for r, z in inner_profile]

    lower_volume = sum(
        math.pi * (b[1] - a[1]) * (a[0] ** 2 + a[0] * b[0] + b[0] ** 2) / 3
        for a, b in zip(profile, profile[1:])
    )

    radius = profile[-1][0]

    volume = 400e-6

    top = profile[-1][1] + (volume - lower_volume) / (math.pi * radius**2)

    p = {
        "parts": [
            part("glass", [0.049, 0.049, 0.062], [0, 0, 0], collision=True),
            part("liquid", [radius, radius, top / 2], [0, 0, 0], collision=False),
        ],
        "half_size": [0.057, 0.049, 0.062],
    }

    for i in range(18):
        p["parts"].append(
            part(
                "bubble_" + str(i),
                [0.0015] * 3,
                [0, 0, 0.012 + (top - 0.014) * (i + 0.5) / 18],
                collision=False,
                shape="sphere",
            )
        )

    asset = folder / "asset.usd"

    asset.unlink(missing_ok=True)

    stage = author(
        asset, EntitySpec("beaker", "static", "template/compound", (0, 0, 0), p), "compound"
    )

    stage.RemovePrim("/Model/glass/geometry")

    glass = mesh_copy(
        stage,
        "/Model/glass/geometry",
        src,
        lambda a: a * np.array([radial_scale, radial_scale, height]),
    )

    UsdPhysics.CollisionAPI.Apply(glass.GetPrim())

    UsdPhysics.MeshCollisionAPI.Apply(glass.GetPrim()).CreateApproximationAttr("none")

    optical(stage, "/Model/glass", folder, "science_process", (0.97, 0.985, 1), 0.035)

    stage.RemovePrim("/Model/liquid/geometry")

    profile += [(radius, top), (0, top)]

    vertices = []

    rings = []

    faces = []

    n = 96

    for r, z in profile:
        ring = []
        for i in range(n if r else 1):
            ring.append(len(vertices))
            vertices.append(
                (r * math.cos(i * 2 * math.pi / n), r * math.sin(i * 2 * math.pi / n), z)
            )
        rings.append(ring)

    for a, b in zip(rings, rings[1:]):
        for i in range(n):
            j = (i + 1) % n
            faces.append(
                [a[0], b[j], b[i]]
                if len(a) == 1
                else [a[i], a[j], b[0]]
                if len(b) == 1
                else [a[i], a[j], b[j], b[i]]
            )

    mesh = UsdGeom.Mesh.Define(stage, "/Model/liquid/geometry")

    mesh.CreatePointsAttr(vertices)

    mesh.CreateFaceVertexCountsAttr([len(f) for f in faces])

    mesh.CreateFaceVertexIndicesAttr([i for f in faces for i in f])

    mesh.CreateSubdivisionSchemeAttr("none")

    mesh.CreateDoubleSidedAttr(True)

    normals = []

    v = np.array(vertices)

    for f in faces:
        a = v[f]
        norm = np.cross(a[1] - a[0], a[2] - a[0])
        norm /= max(np.linalg.norm(norm), 1e-10)
        normals.extend([tuple(norm)] * len(f))

    mesh.CreateNormalsAttr(normals)

    mesh.SetNormalsInterpolation("faceVarying")

    optical(stage, "/Model/liquid", folder, "science_process", (0.93, 0.95, 0.96), 0.015)

    for i in range(18):
        optical(stage, "/Model/bubble_" + str(i), folder, "science_process", (1, 1, 1), 0.15)

    mark = UsdGeom.Xform.Define(stage, "/Model/markings").GetPrim()

    mark.GetReferences().AddReference(
        relative(ROOT / manifest["markings"]["visual"], folder), "/Model"
    )

    stage.GetRootLayer().Save()

    save(
        folder,
        p,
        "beaker",
        [0.14, 0.12, 0.8],
        source={
            "reuse": "LabUtopia open beaker mesh already in RBench",
            "path": str(src.relative_to(ROOT)),
            "adaptations": [
                "physical scale",
                "kept open cavity and spout",
                "conforming liquid mesh with integrated volume",
                "localized volume markings",
            ],
        },
        entities=entities,
    )

    geometry = {
        "initial_volume_ml": 400,
        "inner_radius_m": radius,
        "liquid_top_m": top,
        "floor_profile_m": inner_profile,
        "dip_outlet_world_m": [0.14, 0.12, 0.812],
        "bubble_rise_m_s": 0.055,
        "gas_tail_s": 1.2,
        "beaker_origin_m": [0.14, 0.12, 0.8],
    }

    snapshot = {
        "entities": entities,
        "geometry": geometry,
        "source_geometry": str(SOURCE.relative_to(ROOT)),
        "scope": "one baseline geometry; state preview and valve calibration, not completed task/attributes",
    }

    (ROOT / "assets/models/laboratory/limewater_hardware/baseline.json").write_text(
        json.dumps(snapshot, indent=2) + "\n"
    )

    print(
        json.dumps(
            {
                "entities": len(entities),
                "liquid_top_m": top,
                "liquid_volume_ml": 400,
                "inner_radius_m": radius,
            }
        ),
        flush=True,
    )


def recess_beaker_base():
    base = BASE.parent
    source = base / "variants/beaker/v1"
    destination = base / "variants/beaker/v2"
    destination.mkdir(exist_ok=False)
    for name in ["asset.usd", "parameters.yaml", "metadata.json"]:
        shutil.copy2(source / name, destination / name)
    stage = Usd.Stage.Open(str(destination / "asset.usd"))
    mesh = UsdGeom.Mesh(stage.GetPrimAtPath("/Model/glass/geometry"))
    points = np.array(mesh.GetPointsAttr().Get(), dtype=float)
    radius = np.linalg.norm(points[:, :2], axis=1)
    mask = (points[:, 2] < 1e-6) & (radius < 0.001)
    assert int(mask.sum()) == 9
    points[mask, 2] = 0.0006
    mesh.GetPointsAttr().Set([Gf.Vec3f(*p) for p in points])
    mesh.GetPrim().AddAppliedSchema("PhysxCollisionAPI")
    mesh.GetPrim().CreateAttribute(
        "physxCollision:contactOffset", Sdf.ValueTypeNames.Float, custom=False
    ).Set(0.0005)
    mesh.GetPrim().CreateAttribute(
        "physxCollision:restOffset", Sdf.ValueTypeNames.Float, custom=False
    ).Set(0.0)
    stage.GetRootLayer().Save()
    metadata = json.loads((destination / "metadata.json").read_text())
    metadata["geometry"].update(
        external_base_recess_m=0.0006,
        support_ring_radius_m=float(radius[(points[:, 2] < 1e-6) & (radius > 0.02)].mean()),
        inner_floor_unchanged=True,
        liquid_volume_unchanged=True,
    )
    metadata["source"]["adaptations"].append(
        "0.6 mm external central base recess; original annular glass support kept at desk height; same mesh used for rendering and triangle collision"
    )
    (destination / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    path = base / "baseline.json"
    baseline = json.loads(path.read_text())
    entity = next(e for e in baseline["entities"] if e["entity_id"] == "beaker")
    entity["parameters"]["usd_path"] = str(destination / "asset.usd")
    baseline["geometry"]["external_base_recess_m"] = 0.0006
    path.write_text(json.dumps(baseline, indent=2) + "\n")
    print("BEAKER_V2_READY", int(mask.sum()), "external floor vertices")


def build_process_assets():
    base = BASE.parent
    if not (base / "variants/beaker/v2").exists():
        recess_beaker_base()
    manifest = json.loads((base / "designs/baseline/v2/manifest.json").read_text())
    data = json.loads((base / "baseline.json").read_text())
    for name in ["cylinder", "flowmeter"]:
        folder = base / "variants" / name / "v2"
        folder.mkdir(exist_ok=True)
        entry = manifest[name]
        parts = entry["collision_parts"]
        for p in parts:
            p["name"] = Tf.MakeValidIdentifier(p["name"])
            p["color"] = [0.5, 0.55, 0.58]
        if name == "flowmeter":
            parts.append(
                part(
                    "float",
                    [0.0045] * 3,
                    [0, 0, 0.080],
                    color=(0.02, 0.02, 0.02),
                    collision=False,
                    shape="sphere",
                )
            )
        parameters = {"parts": parts, "half_size": [0.18, 0.18, 0.45]}
        (folder / "asset.usd").unlink(missing_ok=True)
        stage = author(
            folder / "asset.usd",
            EntitySpec(name, "static", "template/compound", (0, 0, 0), parameters),
            "compound",
        )
        visual = UsdGeom.Xform.Define(stage, "/Model/visual").GetPrim()
        visual.GetReferences().AddReference(
            os.path.relpath(ROOT / entry["visual"], folder), "/Model"
        )
        clear = UsdShade.Material.Define(stage, "/Model/visual/ClearTube")
        shader = UsdShade.Shader.Define(stage, "/Model/visual/ClearTube/Transmission")
        shader.CreateImplementationSourceAttr(UsdShade.Tokens.sourceAsset)
        shader.SetSourceAsset(
            Sdf.AssetPath(
                os.path.relpath(ROOT / "assets/shared/materials/science_process.mdl", folder)
            ),
            "mdl",
        )
        shader.SetSourceAssetSubIdentifier("science_process", "mdl")
        shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(0.97, 0.985, 1))
        shader.CreateInput("opacity", Sdf.ValueTypeNames.Float).Set(0.025)
        shader.CreateOutput("out", Sdf.ValueTypeNames.Token)
        clear.CreateSurfaceOutput("mdl").ConnectToSource(shader.ConnectableAPI(), "out")
        for prim in list(Usd.PrimRange(visual)):
            if prim.IsA(UsdGeom.Gprim):
                mat = UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial()[0]
                if mat and "Clear_glass_placeholder" in str(mat.GetPath()):
                    UsdShade.MaterialBindingAPI.Apply(prim).Bind(clear)
        if name == "flowmeter":
            stage.OverridePrim("/Model/visual/flowmeter_float").SetActive(False)
        stage.GetRootLayer().Save()
        (folder / "parameters.yaml").write_text(
            yaml.safe_dump(
                {
                    "asset_id": "template/compound",
                    "parameters": {**parameters, "usd_path": "asset.usd"},
                },
                sort_keys=False,
            )
        )
        metadata = json.loads((base / "variants" / name / "v1/metadata.json").read_text())
        metadata["source"]["reference"] = (
            "WIKA 232.50 nominal 100mm geometry"
            if name == "cylinder"
            else "Dwyer VF / King7520 rectangular rotameter form; illustrative CO2 scale"
        )
        metadata["visual"]["revision"] = "readable_process_meters"
        (folder / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
        e = next(e for e in data["entities"] if e["entity_id"] == name)
        e["parameters"] = {**parameters, "usd_path": str(folder / "asset.usd")}

    folder = base / "variants/beaker/v3"
    shutil.copytree(base / "variants/beaker/v2", folder, dirs_exist_ok=True)
    stage = Usd.Stage.Open(str(folder / "asset.usd"))
    for i in range(18):
        UsdGeom.Sphere(stage.GetPrimAtPath(f"/Model/bubble_{i}/geometry")).GetRadiusAttr().Set(
            0.0023
        )
    for i in range(4):
        path = f"/Model/ripple_{i}"
        xf = UsdGeom.Xform.Define(stage, path)
        xf.AddTranslateOp().Set(Gf.Vec3d(0, 0, data["geometry"]["liquid_top_m"] + 0.00035))
        xf.AddScaleOp().Set(Gf.Vec3f(1, 1, 1))
        pts = []
        for radius in [0.0025, 0.0030]:
            pts.extend(
                (radius * math.cos(a * math.pi / 24), radius * math.sin(a * math.pi / 24), 0)
                for a in range(48)
            )
        faces = [[a, (a + 1) % 48, (a + 1) % 48 + 48, a + 48] for a in range(48)]
        mesh = UsdGeom.Mesh.Define(stage, path + "/geometry")
        mesh.CreatePointsAttr(pts)
        mesh.CreateFaceVertexCountsAttr([4] * 48)
        mesh.CreateFaceVertexIndicesAttr([j for f in faces for j in f])
        mesh.CreateSubdivisionSchemeAttr("none")
        mesh.CreateDoubleSidedAttr(True)
        mesh.CreateNormalsAttr([(0, 0, 1)] * 192)
        mesh.SetNormalsInterpolation("faceVarying")
        optical(stage, path, folder, "science_process", (0.35, 0.40, 0.43), 0.3)
    stage.GetRootLayer().Save()
    meta = json.loads((folder / "metadata.json").read_text())
    meta["visual"]["process_revision"] = (
        "4.6mm representative rising gas bubbles, surface bursting and four noncolliding local ripple instances"
    )
    (folder / "metadata.json").write_text(json.dumps(meta, indent=2) + "\n")
    parameters = yaml.safe_load((folder / "parameters.yaml").read_text())["parameters"]
    for p in parameters["parts"]:
        if p["name"].startswith("bubble_"):
            p["half_size"] = [0.0023] * 3
    for i in range(4):
        parameters["parts"].append(
            part(
                f"ripple_{i}",
                [0.003, 0.003, 0.0001],
                [0, 0, data["geometry"]["liquid_top_m"] + 0.00035],
                collision=False,
            )
        )
    (folder / "parameters.yaml").write_text(
        yaml.safe_dump({"asset_id": "template/compound", "parameters": parameters}, sort_keys=False)
    )
    entity = next(e for e in data["entities"] if e["entity_id"] == "beaker")
    entity["parameters"] = {**parameters, "usd_path": str(folder / "asset.usd")}
    (base / "process-baseline.json").write_text(json.dumps(data, indent=2) + "\n")
    print("PROCESS_ASSETS_READY")


def main():
    argparse.ArgumentParser(description=__doc__).parse_args()
    build_baseline()
    build_process_assets()


if __name__ == "__main__":
    main()
