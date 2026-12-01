"""Author small, relative USD material layers for existing background props.

This does not recolor source files, flatten geometry, or alter physics. Source
packages must remain available alongside the generated variants after install.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from copy import deepcopy
from pathlib import Path

from pxr import Gf, Usd, UsdGeom, UsdShade

PALETTE = {
    "blue": {"label_zh": "蓝色", "linear_rgb": [0.035, 0.18, 0.6]},
    "green": {"label_zh": "绿色", "linear_rgb": [0.035, 0.30, 0.12]},
    "orange": {"label_zh": "橙色", "linear_rgb": [0.65, 0.16, 0.025]},
    "charcoal": {"label_zh": "深灰色", "linear_rgb": [0.11, 0.13, 0.16]},
    "ivory": {"label_zh": "米白色", "linear_rgb": [0.72, 0.68, 0.54]},
}
SOURCES = [
    {
        "name": "chemlab_opentrons_flex_tiprack_200ul",
        "path": "models/laboratory/chemlab_opentrons_flex_tiprack_200ul/variants/source_original/v1",
        "role": "rack body only; source tips keep their color and opacity",
        "targets": [
            ("/Model/Visuals/opentrons_flex_tiprack_200ul__body_Material/Shader", "diffuseColor")
        ],
        "colors": ["blue", "green", "orange", "ivory"],
    },
    {
        "name": "chemlab_globe_weighing_boat_3620",
        "path": "models/laboratory/chemlab_globe_weighing_boat_3620/variants/source_original/v1",
        "role": "empty plastic boat body only; no liquid is added",
        "targets": [
            ("/Model/Visuals/globe_weighing_boat_3620__body_Material/Shader", "diffuseColor")
        ],
        "colors": ["blue", "green", "orange", "charcoal"],
    },
    {
        "name": "chemlab_nest_12_reservoir_15ml",
        "path": "models/laboratory/chemlab_nest_12_reservoir_15ml/variants/source_original/v1",
        "role": "empty reservoir plastic body; original translucent opacity remains unchanged",
        "targets": [
            ("/Model/Visuals/nest_12_reservoir_15ml__body_Material/Shader", "diffuseColor")
        ],
        "colors": ["blue", "green", "orange", "charcoal"],
    },
    {
        "name": "chemlab_biorad_hardshell_pcr_plate_96",
        "path": "models/laboratory/chemlab_biorad_hardshell_pcr_plate_96/variants/source_original/v1",
        "role": "plate plastic body only; no contents or well-operation capability is added",
        "targets": [
            ("/Model/Visuals/biorad_hardshell_pcr_plate_96__body_Material/Shader", "diffuseColor")
        ],
        "colors": ["blue", "green", "orange", "charcoal"],
    },
    {
        "name": "chemlab_duran_gl45_100ml_amber",
        "path": "models/laboratory/chemlab_duran_gl45_100ml_amber/variants/closed_cap_rigid_background/v1",
        "role": "closed plastic cap only; amber body and rigid-background approximation retained",
        "targets": [("/Model/Visuals/duran_gl45_100ml_amber__cap_Material/Shader", "diffuseColor")],
        "colors": ["green", "orange", "charcoal", "ivory"],
    },
    {
        "name": "tape_measure_robodojo_yellow_5m",
        "path": "models/tools/tape_measure/variants/robodojo_yellow_5m/v1",
        "role": "two colored plastic shell materials only; paper label, black plastic and metal retained",
        "targets": [
            ("/Model/Source/Looks/plastik_002/plastik_002", "base_color_factor"),
            ("/Model/Source/Looks/plastik_gładki_002/plastik_gładki_002", "base_color_factor"),
        ],
        "colors": ["blue", "green", "charcoal", "ivory"],
    },
]


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path: Path, value) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")


def source_relative_paths(value, source: Path, target: Path):
    """Keep existing metadata file references valid in a sibling derivative."""
    if isinstance(value, str) and not value.startswith(("/", "http:", "https:")):
        candidate = source / value
        if candidate.is_file():
            return os.path.relpath(candidate, target)
    if isinstance(value, dict):
        return {k: source_relative_paths(v, source, target) for k, v in value.items()}
    if isinstance(value, list):
        return [source_relative_paths(v, source, target) for v in value]
    return value


def composed_properties(stage):
    """Compare composed property values, connections and relationships, not layer stacks."""
    result = {}
    for prim in stage.Traverse():
        prefix = str(prim.GetPath())
        result[prefix + "|type"] = prim.GetTypeName()
        result[prefix + "|apis"] = list(prim.GetAppliedSchemas())
        for attr in prim.GetAttributes():
            result[str(attr.GetPath())] = {
                "type": str(attr.GetTypeName()),
                "value": str(attr.Get()),
                "connections": [str(p) for p in attr.GetConnections()],
                "time_samples": [(t, str(attr.Get(t))) for t in attr.GetTimeSamples()],
            }
        for rel in prim.GetRelationships():
            result[str(rel.GetPath())] = [str(p) for p in rel.GetTargets()]
    return result


def build(source_root: Path, output_root: Path, report_dir: Path):
    if output_root == source_root or output_root.is_relative_to(source_root):
        raise ValueError("Author into a separate staging asset root, never production assets")
    output_root.mkdir(parents=True, exist_ok=True)
    report_dir.mkdir(parents=True, exist_ok=True)
    generated_files, records, mapping, source_files = [], [], {}, {}
    for spec in SOURCES:
        source_dir = source_root / spec["path"]
        base_layer = source_dir / "asset.usd"
        base_stage = Usd.Stage.Open(str(base_layer))
        if not base_stage or str(base_stage.GetDefaultPrim().GetPath()) != "/Model":
            raise ValueError("Expected source default prim /Model: " + str(base_layer))
        # Read-only staging links let the portable references be composed before install.
        # These links are not generated assets and are never listed for installation.
        source_link = output_root / spec["path"]
        source_link.parent.mkdir(parents=True, exist_ok=True)
        if not source_link.exists():
            source_link.symlink_to(source_dir, target_is_directory=True)
        elif source_link.resolve() != source_dir:
            raise FileExistsError(source_link)
        base_manifest = json.loads((source_dir / "asset.json").read_text())
        base_metadata = json.loads((source_dir / "metadata.json").read_text())
        base_properties = composed_properties(base_stage)
        for p in source_dir.rglob("*"):
            if p.is_file():
                source_files[str(p.relative_to(source_root))] = sha(p)
        target_specs = []
        for prim, field in spec["targets"]:
            inp = UsdShade.Shader(base_stage.GetPrimAtPath(prim)).GetInput(field)
            if not inp or inp.HasConnectedSource() or str(inp.GetTypeName()) != "color3f":
                raise ValueError(f"Expected direct color3f input: {prim}.inputs:{field}")
            target_specs.append(
                {"shader_path": prim, "input": field, "source_linear_rgb": list(inp.Get())}
            )
        mapping[spec["name"]] = [
            {
                "name": "source",
                "label_zh": "原色",
                "asset": spec["path"] + "/parameters.yaml",
                "linear_rgb": target_specs[0]["source_linear_rgb"],
                "target_materials": target_specs,
                "scope": spec["role"],
            }
        ]
        base_variant = source_dir.parent.name
        for color in spec["colors"]:
            variant = base_variant + "_color_" + color
            relative = Path(spec["path"]).parent.parent / variant / "v1"
            dest = output_root / relative
            dest.mkdir(parents=True, exist_ok=False)
            source_ref = "../../" + base_variant + "/v1/asset.usd"
            stage = Usd.Stage.CreateNew(str(dest / "asset.usd"))
            root = UsdGeom.Xform.Define(stage, "/Model").GetPrim()
            stage.SetDefaultPrim(root)
            UsdGeom.SetStageUpAxis(stage, UsdGeom.GetStageUpAxis(base_stage))
            UsdGeom.SetStageMetersPerUnit(stage, UsdGeom.GetStageMetersPerUnit(base_stage))
            root.GetReferences().AddReference(source_ref)
            rgb = PALETTE[color]["linear_rgb"]
            for prim, field in spec["targets"]:
                inp = UsdShade.Shader(stage.GetPrimAtPath(prim)).GetInput(field)
                if not inp or inp.HasConnectedSource():
                    raise ValueError("Reference did not preserve direct target input")
                inp.Set(Gf.Vec3f(*rgb))
            stage.GetRootLayer().Save()
            # Runtime parameters stay byte-identical, including mass, parts and collision flags.
            (dest / "parameters.yaml").write_bytes((source_dir / "parameters.yaml").read_bytes())
            metadata = source_relative_paths(deepcopy(base_metadata), source_link, dest)
            visual = metadata.setdefault("visual", {})
            visual.setdefault("attributes", {})["color"] = color
            visual["material_color_derivative"] = {
                "source_asset": source_ref,
                "source_sha256": sha(base_layer),
                "scope": spec["role"],
                "linear_rgb": rgb,
                "target_materials": target_specs,
                "source_opacity_roughness_unchanged": True,
                "manufacturer_variant_claim": False,
            }
            metadata["acceptance"] = {
                "color_variant": "native_preview_pending",
                "source_physics": "unchanged; source evidence may be reused within its scope",
            }
            write_json(dest / "metadata.json", metadata)
            manifest = {
                "asset_id": base_manifest["asset_id"] + "_color_" + color,
                "category": base_manifest["category"],
                "family": base_manifest["family"],
                "variant": variant,
                "version": 1,
                "usd": "asset.usd",
                "parameters": "parameters.yaml",
                "metadata": "metadata.json",
                "units": base_manifest.get("units", "m_kg_s"),
                "license": base_manifest.get("license", "Apache-2.0"),
                "provenance": deepcopy(base_manifest.get("provenance", {})),
                "source_asset_manifest": "../../" + base_variant + "/v1/asset.json",
                "source_asset_usd_sha256": sha(base_layer),
                "files": ["asset.usd", "parameters.yaml", "metadata.json", "asset.json"],
                "dependencies": [
                    source_ref,
                    "../../" + base_variant + "/v1/asset.json",
                    "../../" + base_variant + "/v1/metadata.json",
                ],
                "runtime_dependencies": base_manifest.get("runtime_dependencies", []),
                "author_script": "scripts/build_assets/background_color_variants.py",
                "derivative_scope": spec["role"],
                "manufacturer_variant_claim": False,
            }
            if "license_file" in base_manifest:
                manifest["license_file"] = (
                    "../../" + base_variant + "/v1/" + base_manifest["license_file"]
                )
                manifest["dependencies"].append(manifest["license_file"])
            if "license_reference" in base_manifest:
                manifest["license_reference"] = base_manifest["license_reference"]
            if "contract" in manifest["provenance"]:
                manifest["provenance"]["contract"] = (
                    "../../" + base_variant + "/v1/" + manifest["provenance"]["contract"]
                )
            write_json(dest / "asset.json", manifest)
            after = composed_properties(stage)
            changed = [
                k
                for k in set(base_properties) | set(after)
                if base_properties.get(k) != after.get(k)
            ]
            allowed = [prim + ".inputs:" + field for prim, field in spec["targets"]]
            if sorted(changed) != sorted(allowed):
                raise ValueError(f"Unexpected composed property changes: {changed} != {allowed}")
            if (dest / "parameters.yaml").read_bytes() != (
                source_dir / "parameters.yaml"
            ).read_bytes():
                raise ValueError("Runtime parameters changed")
            records.append(
                {
                    "asset": spec["name"],
                    "color": color,
                    "path": str(relative),
                    "changed_properties": sorted(changed),
                    "only_allowed_color_properties_changed": True,
                    "runtime_parameters_byte_identical": True,
                    "composed_property_count": len(after),
                }
            )
            mapping[spec["name"]].append(
                {
                    "name": color,
                    "label_zh": PALETTE[color]["label_zh"],
                    "asset": str(relative / "parameters.yaml"),
                    "linear_rgb": rgb,
                    "target_materials": target_specs,
                    "scope": spec["role"],
                }
            )
            for file in manifest["files"]:
                p = dest / file
                generated_files.append(
                    {
                        "path": str(p.relative_to(output_root)),
                        "bytes": p.stat().st_size,
                        "sha256": sha(p),
                    }
                )
    for file, digest in source_files.items():
        if sha(source_root / file) != digest:
            raise ValueError("Source file changed: " + file)
    write_json(report_dir / "color-variants.json", mapping)
    report = {
        "status": "PASS_COMPOSED_COLOR_ONLY_CPU_AUDIT_NATIVE_PENDING",
        "source_asset_count": len(SOURCES),
        "generated_variant_count": len(records),
        "choices_per_asset_including_source": 5,
        "all_source_files_unchanged": True,
        "source_file_sha256": source_files,
        "records": records,
        "generated_files": generated_files,
        "note": "Staging original-source symlinks are not generated files or install entries. Install only generated_files. USD references remain relative and require original packages.",
        "limits": [
            "No native renderer or robot policy run is claimed here.",
            "Reservoir original opacity is translucent and preserved.",
            "Colors are authored visual variants, not manufacturer CAD color options.",
        ],
    }
    write_json(report_dir / "color-assets-audit.json", report)
    print(
        json.dumps(
            {
                "status": report["status"],
                "variants": len(records),
                "files": len(generated_files),
                "bytes": sum(r["bytes"] for r in generated_files),
            }
        )
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-asset-root", type=Path, required=True)
    parser.add_argument("--output-asset-root", type=Path, required=True)
    parser.add_argument("--report-dir", type=Path, required=True)
    args = parser.parse_args()
    build(
        args.source_asset_root.resolve(),
        args.output_asset_root.resolve(),
        args.report_dir.resolve(),
    )


if __name__ == "__main__":
    main()
