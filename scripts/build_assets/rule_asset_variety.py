"""Prepare two source-faithful carrier shapes and five visual-only sorting finishes."""

import argparse
import copy
import hashlib
import json
import shutil
from pathlib import Path

import numpy as np
import yaml
from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics

from scripts.build_assets.asset_bulk import copy_graph
from scripts.build_assets.functional_metadata import complete_metadata
from scripts.build_assets.package import refresh_dependencies

PALETTE = {
    "original": None,
    "slate_blue": (0.16, 0.29, 0.42),
    "sage": (0.29, 0.41, 0.29),
    "warm_gray": (0.46, 0.4, 0.33),
    "terracotta": (0.62, 0.28, 0.16),
}
COLOR_ATTRIBUTES = {
    "inputs:diffuseColor",
    "inputs:diffuse_color_constant",
    "inputs:base_color",
    "primvars:displayColor",
}


def dump(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n")


def structural_snapshot(stage):
    result = {}
    for prim in stage.Traverse():
        if prim.GetTypeName() in {"Shader", "Material"} and not prim.HasAPI(UsdPhysics.MaterialAPI):
            continue
        values = {}
        for attr in prim.GetAttributes():
            if attr.GetName() in COLOR_ATTRIBUTES:
                continue
            value = attr.Get()
            if isinstance(value, Sdf.AssetPath):
                continue
            if type(value).__module__ == "pxr.Vt":
                array = np.asarray(value)
                values[attr.GetName()] = (
                    str(array.dtype),
                    array.shape,
                    hashlib.sha256(array.tobytes()).hexdigest(),
                )
            else:
                values[attr.GetName()] = str(value)
        result[str(prim.GetPath())] = {
            "type": prim.GetTypeName(),
            "apis": list(prim.GetAppliedSchemas()),
            "attributes": values,
            "relationships": {
                r.GetName(): [str(p) for p in r.GetTargets()] for r in prim.GetRelationships()
            },
        }
    return result


def finish(folder, params, metadata, manifest, runtime):
    (folder / "parameters.yaml").write_text(yaml.safe_dump(params, sort_keys=False))
    metadata = complete_metadata(
        Usd.Stage.Open(str(folder / "asset.usd")), metadata, params["parameters"]
    )
    dump(folder / "metadata.json", metadata)
    manifest.update(usd="asset.usd", parameters="parameters.yaml", metadata="metadata.json")
    manifest["runtime_dependencies"] = sorted(runtime)
    manifest["acceptance"] = {
        "status": "candidate",
        "scope": "New derivative; checks recorded separately",
    }
    manifest["files"] = sorted(
        {
            "asset.json",
            *(
                str(p.relative_to(folder))
                for p in folder.rglob("*")
                if p.is_file() and not any(s.startswith("._") for s in p.parts)
            ),
        }
    )
    dump(folder / "asset.json", manifest)
    refresh_dependencies(folder / "asset.json")


def color_bundle(root, base, color, resume=False):
    source = root / base
    target = source.parent.parent / f"{source.parent.name}_{color}" / "v1"
    old = json.loads((source / "asset.json").read_text())
    if target.exists():
        if not resume or not (target / "asset.json").is_file():
            raise FileExistsError(target)
        manifest = json.loads((target / "asset.json").read_text())
        assert manifest["asset_id"] == old["asset_id"] + "_" + color
        assert structural_snapshot(
            Usd.Stage.Open(str(target / "asset.usd"))
        ) == structural_snapshot(Usd.Stage.Open(str(source / "asset.usd")))
        manifest["runtime_dependencies"] = sorted(
            set(manifest.get("runtime_dependencies", [])) | set(old.get("runtime_dependencies", []))
        )
        dump(target / "asset.json", manifest)
        refresh_dependencies(target / "asset.json")
        return {
            "kind": "color",
            "base": str(source.relative_to(root)),
            "target": str(target.relative_to(root)),
            "color": color,
            "geometry_physics_equal": True,
            "resumed": True,
        }
    _, _, runtime = copy_graph(source, target / "parts/base", "asset.usd")
    runtime = set(runtime) | set(old.get("runtime_dependencies", []))
    source_stage = Usd.Stage.Open(str(source / "asset.usd"))
    before = structural_snapshot(source_stage)
    stage = Usd.Stage.CreateNew(str(target / "asset.usd"))
    name = source_stage.GetDefaultPrim().GetName()
    default = UsdGeom.Xform.Define(stage, "/" + name)
    default.GetPrim().GetReferences().AddReference("parts/base/asset.usd")
    stage.SetDefaultPrim(default.GetPrim())
    UsdGeom.SetStageUpAxis(stage, UsdGeom.GetStageUpAxis(source_stage))
    UsdGeom.SetStageMetersPerUnit(stage, UsdGeom.GetStageMetersPerUnit(source_stage))
    changed = []
    for prim in stage.Traverse():
        if prim.GetTypeName() != "Shader":
            continue
        for key in COLOR_ATTRIBUTES - {"primvars:displayColor"}:
            attr = prim.GetAttribute(key)
            if attr and attr.GetTypeName() == Sdf.ValueTypeNames.Color3f:
                attr.Set(Gf.Vec3f(*PALETTE[color]))
                changed.append(str(attr.GetPath()))
    if not changed:
        raise ValueError(f"No supported existing diffuse-color input in {source}")
    stage.GetRootLayer().Save()
    assert structural_snapshot(stage) == before, f"Color changed geometry or physics: {target}"
    for filename in ["SOURCE_NOTICES.txt", "LICENSE", "LICENSE.txt"]:
        if (source / filename).is_file():
            shutil.copy2(source / filename, target / filename)
    old = json.loads((source / "asset.json").read_text())
    dump(target / "designs/base_asset.json", old)
    params = yaml.safe_load((source / "parameters.yaml").read_text())
    metadata = json.loads((source / "metadata.json").read_text())
    if "acceptance" in metadata:
        metadata["source_acceptance"] = metadata.pop("acceptance")
        metadata["acceptance"] = {
            "collision_overlay": "not_checked_current_variant",
            "functions": "source_evidence_retained",
            "robot_video": "not_checked_current_colored_variant",
            "scope": "Appearance-only variant; identical geometry and physics. Task acceptance is recorded separately.",
        }
    metadata.setdefault("visual", {})["appearance"] = {
        "name": color,
        "color_rgb": PALETTE[color],
        "scope": "Diffuse-color values only; inherited UVs, normal maps, geometry and physics unchanged",
    }
    manifest = {
        "asset_id": old["asset_id"] + "_" + color,
        "version": 1,
        "category": old["category"],
        "family": old["family"],
        "variant": target.parent.name,
        "units": "m_kg_s",
        "provenance": {
            "base_asset": "designs/base_asset.json",
            "adaptation": "Local diffuse-color override of copied complete source dependency graph",
        },
    }
    finish(target, params, metadata, manifest, runtime)
    return {
        "kind": "color",
        "base": str(source.relative_to(root)),
        "target": str(target.relative_to(root)),
        "color": color,
        "geometry_physics_equal": True,
        "changed_attributes": changed,
    }


def carrier_bundle(root, source_name, variant, resume=False):
    source = root / "assets/models/containers/source_tray/variants" / source_name / "v2"
    baseline = root / "assets/models/mechanisms/number_carrier/variants/three_places/v2"
    target = baseline.parent.parent / variant / "v1"
    if target.exists():
        if not resume or not (target / "asset.json").is_file():
            raise FileExistsError(target)
        manifest = json.loads((target / "asset.json").read_text())
        assert manifest["asset_id"] == "number_carrier_" + variant
        metadata = json.loads((target / "metadata.json").read_text())
        refresh_dependencies(target / "asset.json")
        return {
            "kind": "carrier",
            "target": str(target.relative_to(root)),
            "source": str(source.relative_to(root)),
            "style": variant,
            "floor_height_m": 0.008,
            "colliders": len(metadata["physics"]["colliders"]),
            "joint_equal": True,
            "resumed": True,
        }
    _, _, runtime = copy_graph(source, target / "parts/tray", "asset.usd")
    original = Usd.Stage.Open(str(baseline / "asset.usd"))
    layer = Sdf.Layer.CreateNew(str(target / "asset.usd"))
    Sdf.CopySpec(original.GetRootLayer(), "/Model", layer, "/Model")
    edits = Sdf.BatchNamespaceEdit()
    for i in range(3):
        edits.Add(Sdf.Path(f"/Model/moving/Slot{i}"), Sdf.Path.emptyPath)
    assert layer.Apply(edits)
    stage = Usd.Stage.Open(layer)
    stage.SetDefaultPrim(stage.GetPrimAtPath("/Model"))
    UsdGeom.SetStageMetersPerUnit(stage, 1)
    UsdGeom.SetStageUpAxis(stage, "Z")
    source_params = yaml.safe_load((source / "parameters.yaml").read_text())["parameters"]
    source_metadata = json.loads((source / "metadata.json").read_text())
    floor_part = next(p for p in source_params["parts"] if p["name"] == "body_floor")
    floor = floor_part["position"][2] + floor_part["half_size"][2]
    size = source_metadata["extents_m"]
    zscale = min(1.0, 0.04 / (size[2] - floor))
    scale = (0.22 / size[0], 0.164 / size[1], zscale)
    offset_z = 0.008 - floor * zscale
    colliders = []
    disabled_joints = []
    for i in range(3):
        node = UsdGeom.Xform.Define(stage, f"/Model/moving/Tray{i}")
        node.GetPrim().GetReferences().AddReference("parts/tray/asset.usd")
        node.AddTranslateOp().Set(Gf.Vec3d(0, i * 0.19, offset_z))
        node.AddScaleOp().Set(Gf.Vec3f(*scale))
        for prim in list(Usd.PrimRange(node.GetPrim())):
            if prim.IsA(UsdPhysics.Joint):
                disabled_joints.append(str(prim.GetPath()))
                prim.SetActive(False)
                continue
            for schema in (UsdPhysics.RigidBodyAPI, UsdPhysics.MassAPI):
                if prim.HasAPI(schema):
                    prim.RemoveAPI(schema)
            if (
                prim.HasAPI(UsdPhysics.CollisionAPI)
                and prim.GetAttribute("physics:collisionEnabled").Get() is not False
            ):
                colliders.append(str(prim.GetPath()))
    assert len(colliders) == source_metadata["collider_count"] * 3
    joint = original.GetPrimAtPath("/Model/slide")
    assert all(
        a.Get() == stage.GetPrimAtPath("/Model/slide").GetAttribute(a.GetName()).Get()
        for a in joint.GetAttributes()
    )
    stage.GetRootLayer().Save()
    params = yaml.safe_load((baseline / "parameters.yaml").read_text())
    params["parameters"]["tray_style"] = variant
    base_manifest = json.loads((baseline / "asset.json").read_text())
    source_manifest = json.loads((source / "asset.json").read_text())
    dump(target / "designs/source_asset.json", source_manifest)
    dump(target / "designs/carrier_asset.json", base_manifest)
    metadata = {
        "geometry": {
            "source_model": source_metadata["source_model"],
            "scale_xyz": scale,
            "source_floor_z_m": floor,
            "translation_z_m": offset_z,
            "support_height_m": 0.008,
            "slot_offsets_y_m": [0, 0.19, 0.38],
        },
        "physics": {
            "rigid_bodies": ["/Model/moving"],
            "joints": ["/Model/slide"],
            "colliders": colliders,
            "source_collision_retained": True,
            "drive_and_mass_unchanged": True,
            "disabled_unused_source_joints": disabled_joints,
        },
        "provenance": source_manifest["provenance"],
        "limitations": [
            "Source affine size derivative; rigid-body mass and prismatic drive retained from the original three-place carrier; full-task validation recorded separately"
        ],
    }
    manifest = {
        "asset_id": "number_carrier_" + variant,
        "version": 1,
        "category": "mechanisms",
        "family": "number_carrier",
        "variant": variant,
        "units": "m_kg_s",
        "provenance": {
            "source_asset": "designs/source_asset.json",
            "carrier_asset": "designs/carrier_asset.json",
            "license": source_manifest["provenance"]["license_declared"],
            "adaptation": "Three complete ArtVIP tray meshes and original collision pieces; affine fit, original carrier body and Y drive; no visible primitive substitute",
        },
    }
    finish(target, params, metadata, manifest, runtime)
    return {
        "kind": "carrier",
        "target": str(target.relative_to(root)),
        "source": str(source.relative_to(root)),
        "style": variant,
        "scale_xyz": scale,
        "floor_height_m": 0.008,
        "colliders": len(colliders),
        "joint_equal": True,
    }


def register_bundles(root, records):
    from rbench.env.scene.assets import AssetLibrary
    from scripts.build_assets.package import write_json

    library = AssetLibrary(root / "assets")
    registry = library.index()
    previous = copy.deepcopy(registry["assets"])
    path = library.root / "catalog/warehouse/manufactured_assets.yaml"
    manufactured = yaml.safe_load(path.read_text())
    folders = [root / row["target"] for row in records]
    folders += [
        root / f"assets/models/objects/box_lid/variants/{name}/v1"
        for name in ("oval_handle", "fin_handle")
    ]
    for folder in folders:
        manifest = library.verify_bundle(folder)
        key = f"{manifest['asset_id']}@{manifest['version']}"
        record = {
            "bundle": folder.relative_to(library.root).as_posix(),
            "category": manifest["category"],
            "version": manifest["version"],
        }
        if key in registry["assets"] and registry["assets"][key] != record:
            raise ValueError(f"Asset identity already points elsewhere: {key}")
        registry["assets"][key] = record
        manufactured["assets"][key] = {"asset": key, "bundle": record["bundle"]}
    assert all(registry["assets"][key] == value for key, value in previous.items())
    write_json(library.index_path, registry)
    path.write_text(yaml.safe_dump(manufactured, sort_keys=False))
    from scripts.build_assets.build_asset_index import build as build_index

    documents, index = build_index(root)
    additions = {}
    changed = []
    for category, document in documents.items():
        target = library.root / "catalog" / (category + ".yaml")
        old = yaml.safe_load(target.read_text())
        before = {entry["id"]: entry for entry in old["entries"]}
        after = {entry["id"]: entry for entry in document["entries"]}
        if any(after.get(key) != value for key, value in before.items()):
            raise ValueError(f"Index rebuild would change an existing entry: {category}")
        additions[category] = sorted(after.keys() - before.keys())
        text = yaml.safe_dump(document, sort_keys=False, allow_unicode=False)
        if text != target.read_text():
            target.write_text(text)
            changed.append(str(target.relative_to(root)))
    target = library.root / "catalog/index.yaml"
    text = yaml.safe_dump(index, sort_keys=False, allow_unicode=False)
    if text != target.read_text():
        target.write_text(text)
        changed.append(str(target.relative_to(root)))
    return {
        "added": sorted(registry["assets"].keys() - previous.keys()),
        "original_records_preserved": True,
        "index_additions": additions,
        "index_files_updated": changed,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--register", action="store_true")
    parser.add_argument("--register-only", action="store_true")
    args = parser.parse_args()
    root = args.root.resolve()
    if args.register_only:
        dump(
            args.report.with_name("registration.json"),
            register_bundles(root, json.loads(args.report.read_text())),
        )
        return
    records = [
        carrier_bundle(root, "t02", "letter_tray", args.resume),
        carrier_bundle(root, "t03", "storage_tray", args.resume),
    ]
    for family, variants in [
        ("containers/sorting_carrier", ["length_160", "length_110", "length_65", "empty", "solid"]),
        ("objects/box_lid", ["oval_handle", "fin_handle"]),
    ]:
        for variant in variants:
            version = "v2" if variant.startswith("length_") else "v1"
            for color in PALETTE:
                if color == "original":
                    continue
                existing = root / f"assets/models/{family}/variants/{variant}_{color}/v2"
                if existing.is_dir():
                    base = root / f"assets/models/{family}/variants/{variant}/{version}"
                    assert structural_snapshot(
                        Usd.Stage.Open(str(existing / "asset.usd"))
                    ) == structural_snapshot(Usd.Stage.Open(str(base / "asset.usd"))), existing
                    records.append(
                        {
                            "kind": "color",
                            "target": str(existing.relative_to(root)),
                            "color": color,
                            "reused": True,
                            "geometry_physics_equal": True,
                        }
                    )
                else:
                    records.append(
                        color_bundle(
                            root,
                            f"assets/models/{family}/variants/{variant}/{version}",
                            color,
                            args.resume,
                        )
                    )
    dump(args.report, records)
    if args.register:
        dump(args.report.with_name("registration.json"), register_bundles(root, records))
    print(
        json.dumps(
            {"packages": len(records), "new": sum(not r.get("reused") for r in records)}, indent=2
        )
    )


if __name__ == "__main__":
    main()
