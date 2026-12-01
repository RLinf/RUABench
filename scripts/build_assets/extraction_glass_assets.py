"""Create material-only extraction vessel candidates without registering them.

Preserve source geometry, collision, physical material, mass and calibrated
liquid parameters exactly. The two allowed USD property changes select a local
Fresnel glass material instead of modifying the shared marked_glass module.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
from pathlib import Path

from pxr import Sdf, Usd, UsdPhysics, UsdShade

from rbench.env.scene.assets import AssetLibrary
from scripts.build_assets.mixing_assets import COLORS, DESIGNS, ROOT
from scripts.build_assets.package import refresh_dependencies, write_json
from scripts.build_assets.separation_assets import PROFILES
from scripts.check_assets.inspect import check_usd

MODULE = ROOT / "assets/shared/materials/extraction_marked_glass.mdl"
APACHE_LICENSE = ROOT / "assets/shared/licenses/Apache-2.0.txt"
SHADER_PATH = "/Model/glass/Material/Transmission"
ALLOWED_PROPERTIES = frozenset(
    f"{SHADER_PATH}.{name}"
    for name in ("info:mdl:sourceAsset", "info:mdl:sourceAsset:subIdentifier")
)
FAMILIES = (
    ("transfer_beaker", tuple(DESIGNS), 2, 5),
    ("collection_beaker", tuple(DESIGNS), 1, 2),
    ("separatory_funnel", tuple(PROFILES), 3, 4),
)


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def snapshot(folder):
    return {str(p.relative_to(folder)): digest(p) for p in sorted(folder.rglob("*")) if p.is_file()}


def stable_value(value):
    """Normalize USD values without wrapper memory addresses or truncated arrays."""
    if value is None or isinstance(value, (str, bool, int, float)):
        return value
    if isinstance(value, dict):
        return {str(k): stable_value(v) for k, v in sorted(value.items())}
    if isinstance(value, Sdf.AssetPath):
        return {"asset_path": value.path}
    if hasattr(value, "explicitItems"):
        return {
            "type": type(value).__name__,
            "explicit": value.isExplicit,
            **{
                k: stable_value(getattr(value, k))
                for k in (
                    "explicitItems",
                    "addedItems",
                    "deletedItems",
                    "orderedItems",
                    "prependedItems",
                    "appendedItems",
                )
            },
        }
    try:
        return [stable_value(v) for v in value]
    except TypeError:
        return str(value)


def unchanged_stage_fingerprint(stage):
    """Hash every composed property except the two explicitly changed MDL IDs.

    This is deliberately stronger than collision-only equality: visible meshes,
    UVs, transforms, physics, liquid display geometry and all existing shader inputs
    must remain identical too. Time samples and relationship targets are included.
    """
    records = []
    for prim in stage.TraverseAll():
        properties = []
        for prop in prim.GetProperties():
            if str(prop.GetPath()) in ALLOWED_PROPERTIES:
                continue
            if isinstance(prop, Usd.Attribute):
                properties.append(
                    (
                        str(prop.GetName()),
                        str(prop.GetTypeName()),
                        stable_value(prop.Get()),
                        stable_value(prop.GetAllMetadata()),
                        [str(p) for p in prop.GetConnections()],
                        [(t, stable_value(prop.Get(t))) for t in prop.GetTimeSamples()],
                    )
                )
            else:
                properties.append(
                    (
                        str(prop.GetName()),
                        stable_value(prop.GetAllMetadata()),
                        [str(p) for p in prop.GetTargets()],
                    )
                )
        records.append(
            (
                str(prim.GetPath()),
                str(prim.GetTypeName()),
                stable_value(prim.GetAllMetadata()),
                properties,
            )
        )
    payload = json.dumps(records, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode()).hexdigest()


def glass_shader(stage):
    shader = UsdShade.Shader(stage.GetPrimAtPath(SHADER_PATH))
    if not shader:
        raise ValueError(f"Missing printed glass shader: {SHADER_PATH}")
    return shader


def ensure_license_dependencies(target):
    """Keep source attribution and licence text in isolated exported packages."""
    path = target / "asset.json"
    manifest = json.loads(path.read_text())
    dependencies = set(manifest.get("dependencies", []))
    linked = [APACHE_LICENSE]
    for field in ("source", "license_file"):
        if field in manifest:
            source = (target / manifest[field]).resolve()
            linked.append(source)
            if field == "source":
                attribution = source.with_name("ATTRIBUTION.txt")
                if attribution.is_file():
                    linked.append(attribution)
    if "license_file" not in manifest:
        manifest["license_file"] = os.path.relpath(APACHE_LICENSE, target)
    for source in linked:
        if not source.is_relative_to(ROOT / "assets") or not source.is_file():
            raise ValueError(f"Portable source/licence dependency is missing: {source}")
        dependencies.add(os.path.relpath(source, target).replace("\\", "/"))
    manifest["dependencies"] = sorted(dependencies)
    if json.loads(path.read_text()) != manifest:
        write_json(path, manifest)


def verify_candidate(source, target):
    before = check_usd(source / "asset.usd")
    after = check_usd(target / "asset.usd")
    source_fingerprint = unchanged_stage_fingerprint(before)
    target_fingerprint = unchanged_stage_fingerprint(after)
    if source_fingerprint != target_fingerprint:
        raise ValueError(f"Unexpected geometry, physics or other property change in {target}")
    if (source / "parameters.yaml").read_bytes() != (target / "parameters.yaml").read_bytes():
        raise ValueError(f"Material-only candidate changed runtime parameters: {target}")
    shader = glass_shader(after)
    selected = shader.GetSourceAsset("mdl")
    resolved = Path(selected.resolvedPath or target / selected.path).resolve()
    if resolved != MODULE.resolve():
        raise ValueError(f"Candidate does not select extraction glass: {target}")
    if shader.GetSourceAssetSubIdentifier("mdl") != "extraction_marked_glass":
        raise ValueError(f"Candidate selects a different MDL material: {target}")
    original_meta = json.loads((source / "metadata.json").read_text())
    current_meta = json.loads((target / "metadata.json").read_text())
    for field in ("physics", "geometry", "active", "passive"):
        if original_meta.get(field) != current_meta.get(field):
            raise ValueError(f"Material-only candidate changed {field}: {target}")
    if original_meta["visual"]["attributes"] != current_meta["visual"]["attributes"]:
        raise ValueError(f"Material-only candidate changed attribute selection: {target}")
    manifest = AssetLibrary.verify_bundle(target)
    return {
        "source": str(source.relative_to(ROOT)),
        "target": str(target.relative_to(ROOT)),
        "source_usd_sha256": digest(source / "asset.usd"),
        "target_usd_sha256": digest(target / "asset.usd"),
        "target_manifest_sha256": digest(target / "asset.json"),
        "license_file": manifest.get("license_file"),
        "export_dependencies": manifest["dependencies"],
        "source_unchanged_properties_sha256": source_fingerprint,
        "target_unchanged_properties_sha256": target_fingerprint,
        "parameters_sha256": digest(source / "parameters.yaml"),
        "parameters_byte_identical": True,
        "geometry_collision_mass_and_liquid_parameters_unchanged": True,
        "source_enabled_colliders": sum(
            p.HasAPI(UsdPhysics.CollisionAPI)
            and UsdPhysics.CollisionAPI(p).GetCollisionEnabledAttr().Get() is not False
            for p in before.Traverse()
        ),
    }


def build_candidate(source, target):
    """Create once, or verify an existing candidate without rewriting it."""
    original_files = snapshot(source)
    if not target.exists():
        shutil.copytree(source, target)
        stage = Usd.Stage.Open(str(target / "asset.usd"))
        shader = glass_shader(stage)
        old_module = shader.GetSourceAsset("mdl")
        if Path(old_module.path).name != "marked_glass.mdl":
            raise ValueError(f"Source is not the expected printed-glass material: {source}")
        shader.SetSourceAsset(Sdf.AssetPath(os.path.relpath(MODULE, target)), "mdl")
        shader.SetSourceAssetSubIdentifier("extraction_marked_glass", "mdl")
        stage.GetRootLayer().Save()
        metadata = json.loads((target / "metadata.json").read_text())
        metadata["visual"]["extraction_glass_revision"] = {
            "material": "extraction_marked_glass",
            "source_version": int(source.name[1:]),
            "ior": 1.45,
            "fresnel_layer_weight": 0.55,
            "print": "Original source tick spacing, widened ticks and two narrow viewing columns; no numeric labels or colored bottom ring.",
            "scope": "Material only; geometry, collision, mass, UVs, parameters and liquid-height calibration are unchanged.",
        }
        write_json(target / "metadata.json", metadata)
        manifest = json.loads((target / "asset.json").read_text())
        manifest["version"] = int(target.name[1:])
        manifest["author_script"] = "scripts/build_assets/extraction_glass_assets.py"
        manifest["acceptance"] = dict.fromkeys(
            ("collision_overlay", "functions", "robot_video"), "not_checked"
        )
        write_json(target / "asset.json", manifest)
        refresh_dependencies(target / "asset.json")
    ensure_license_dependencies(target)
    result = verify_candidate(source, target)
    if original_files != snapshot(source):
        raise ValueError(f"Source bundle changed while making its candidate: {source}")
    result["source_files_unchanged"] = True
    return result


def build_all(audit_output):
    """Create the 75 appearance candidates; leave catalogue ownership to integration."""
    licence_text = (ROOT / "LICENSE").read_bytes()
    APACHE_LICENSE.parent.mkdir(parents=True, exist_ok=True)
    if APACHE_LICENSE.exists():
        if APACHE_LICENSE.read_bytes() != licence_text:
            raise ValueError("Shared Apache licence differs from the repository licence")
    else:
        APACHE_LICENSE.write_bytes(licence_text)
    shared = ROOT / "assets/shared/materials"
    original_shared = {
        name: digest(shared / name)
        for name in ("marked_glass.mdl", "science_process.mdl", "electrorecovery_optics.mdl")
    }
    records = []
    for family, designs, source_version, target_version in FAMILIES:
        for design in designs:
            for color in COLORS:
                variant = (
                    ROOT / f"assets/models/containers/{family}/variants/{design}_clear_{color}"
                )
                # Plain-rim transfer beakers never needed the pouring-lip v2
                # collision repair; their corresponding frozen source is v1.
                selected_version = (
                    1
                    if family == "transfer_beaker" and design.endswith("plain")
                    else source_version
                )
                source, target = variant / f"v{selected_version}", variant / f"v{target_version}"
                records.append(build_candidate(source, target))
        print(f"{family}: {len(designs) * len(COLORS)} material-only candidates", flush=True)
    if original_shared != {name: digest(shared / name) for name in original_shared}:
        raise ValueError("An existing shared material was unexpectedly changed")
    output = {
        "scope": "Material-only Fresnel/printed-marking candidates, not native visual or physics validation.",
        "count": len(records),
        "registered": False,
        "existing_shared_material_sha256": original_shared,
        "extraction_material_sha256": digest(MODULE),
        "all_source_files_unchanged": all(r["source_files_unchanged"] for r in records),
        "all_runtime_parameters_byte_identical": all(
            r["parameters_byte_identical"] for r in records
        ),
        "all_unchanged_usd_properties_match": all(
            r["source_unchanged_properties_sha256"] == r["target_unchanged_properties_sha256"]
            for r in records
        ),
        "records": records,
    }
    write_json(audit_output, output)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--audit-output",
        type=Path,
        default=ROOT / "outputs/extraction-refinement/glass-material-audit.json",
    )
    args = parser.parse_args()
    result = build_all(args.audit_output)
    print(f"Verified {result['count']} candidates; no catalogue or registry updates")


if __name__ == "__main__":
    main()
