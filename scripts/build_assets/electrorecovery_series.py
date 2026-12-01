"""Build and select the four-family electrorecovery attribute library.

The immutable R4 prototype remains untouched. Every catalog entry is a real
125-way family member; cross-family scenes are explicit presets, not seeds.
"""

import argparse
import hashlib
import itertools
import json
import os
import shutil
from copy import deepcopy
from pathlib import Path

import numpy as np
import yaml
from pxr import Sdf, Usd, UsdGeom, UsdPhysics

from rbench.env.scene.assets import AssetLibrary, AssetResolver
from rbench.env.scene.scene_types import EntitySpec, SceneSpec
from scripts.build_assets.electrorecovery_series_common import (
    COLORS,
    REPO,
    ROOT,
    TEXTURES,
    apply_surface,
    clone_stage,
    create_surfaces,
)
from scripts.build_assets.package import AssetCatalogue, refresh_dependencies, write_json

LIBRARY = ROOT / "assets"
REPORT = REPO / "outputs/electrorecovery/series"
CATALOG = LIBRARY / "catalog/electrorecovery.yaml"
FAMILIES = {
    "knife_switch": ("mechanisms", "electrorecovery_knife_switch"),
    "dc_supply": ("tools", "electrorecovery_dc_supply"),
    "cell": ("containers", "electrorecovery_cell_fixture"),
    "cathode": ("objects", "electrorecovery_electrode_carrier"),
}
FUNCTIONS = {
    "knife_switch": [
        "passive hinge opening and reclosing by physical contact",
        "angle-driven circuit interruption through task adapter",
    ],
    "dc_supply": [
        "actual current display driven by process",
        "fixed terminals and polarity markings",
    ],
    "cell": [
        "fixed transparent vessel representation",
        "fixed electrode mounting and observation aperture",
    ],
    "cathode": [
        "fixed dry carrier representation",
        "grey to copper growth and nickel surface display",
    ],
}
LIMITATIONS = {
    "knife_switch": [
        "Finite hinge friction; permanent latching not claimed.",
        "Circuit uses angle hysteresis, not an electrical contact solver.",
    ],
    "dc_supply": [
        "Knobs are decorative; no interactive current or voltage adjustment.",
        "Factory current is configured by the task model.",
    ],
    "cell": [
        "Static vessel and fixtures, no fluid solver or free-body support validation.",
        "Glass and liquid optics stay fixed across surface combinations.",
    ],
    "cathode": [
        "Static mounted component; no removal, gripping or delivery function.",
        "Deposit thickness and colour are engineered displays, not a quantitative assay.",
    ],
}


def meniscus_geometry():
    """One bounded height field: 0.7mm rise only within 3mm of the walls."""
    spans = [0.0, 0.0002, 0.0005, 0.001, 0.00175, 0.003, 0.005]
    xs = sorted(set([0.0] + [s * (0.1445 - d) for s in [-1, 1] for d in spans]))
    ys = sorted(set([0.0] + [s * (0.0845 - d) for s in [-1, 1] for d in spans]))

    def edge(value, radius):
        distance = radius - abs(value)
        if distance >= 0.003:
            return 0.0, 0.0
        q = max(0.0, 1 - distance / 0.003)
        return q**3, (1 if value >= 0 else -1) * 3 * q * q / 0.003

    points, normals, indices = [], [], []
    for y in ys:
        for x in xs:
            fx, dx = edge(x, 0.1445)
            fy, dy = edge(y, 0.0845)
            height = 0.0007 * (fx + fy - fx * fy)
            points.append((x, y, 0.0825 + height))
            normal = np.array([-0.0007 * dx * (1 - fy), -0.0007 * dy * (1 - fx), 1.0])
            normal /= np.linalg.norm(normal)
            normals.append(tuple(normal))
    for j in range(len(ys) - 1):
        for i in range(len(xs) - 1):
            k = j * len(xs) + i
            indices.extend([k, k + 1, k + 1 + len(xs), k + len(xs)])
    return points, [4] * ((len(xs) - 1) * (len(ys) - 1)), indices, normals


def finish_liquid_surface(stage, *, save=True):
    mesh = UsdGeom.Mesh(stage.GetPrimAtPath("/Model/liquid/geometry"))
    assert mesh
    points, counts, indices, normals = meniscus_geometry()
    mesh.GetPointsAttr().Set(points)
    mesh.GetFaceVertexCountsAttr().Set(counts)
    mesh.GetFaceVertexIndicesAttr().Set(indices)
    mesh.CreateNormalsAttr(normals)
    mesh.SetNormalsInterpolation("vertex")
    mesh.CreateSubdivisionSchemeAttr("none")
    for side in ["front", "rear", "left", "right"]:
        UsdGeom.Imageable(stage.GetPrimAtPath("/Model/waterline_" + side)).MakeInvisible()
    if save:
        stage.GetRootLayer().Save()


def verify_liquid_surface(source, target):
    """An idempotent invocation verifies an existing version without rewriting it."""
    expected = Usd.Stage.Open(Usd.Stage.Open(str(source / "asset.usd")).Flatten())
    finish_liquid_surface(expected, save=False)
    actual = Usd.Stage.Open(str(target / "asset.usd"))

    def value(attr):
        result = attr.Get()
        return (
            result.resolvedPath or result.path if isinstance(result, Sdf.AssetPath) else str(result)
        )

    def properties(stage):
        return {
            str(prim.GetPath()): (
                prim.GetAllMetadata(),
                {
                    str(attr.GetName()): (
                        str(attr.GetTypeName()),
                        value(attr),
                        attr.GetAllMetadata(),
                        attr.GetConnections(),
                    )
                    for attr in prim.GetAttributes()
                },
                {
                    str(rel.GetName()): (rel.GetAllMetadata(), rel.GetTargets())
                    for rel in prim.GetRelationships()
                },
            )
            for prim in stage.TraverseAll()
        }

    if properties(expected) != properties(actual):
        raise ValueError(f"Existing revision differs from expected noncollision change: {target}")
    payload = yaml.safe_load((source / "parameters.yaml").read_text())
    for part in payload["parameters"]["parts"]:
        if part["name"].startswith("waterline_"):
            part["visible"] = False
    if yaml.safe_load((target / "parameters.yaml").read_text()) != payload:
        raise ValueError(f"Existing revision has unexpected parameters: {target}")
    AssetLibrary.verify_bundle(target)


def finish_installed_cells(output=REPORT, data=None):

    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    data = installed_series(version=1) if data is None else data
    current = deepcopy(data)
    registry_path = LIBRARY / "catalog/warehouse/registry.json"
    registry = json.loads(registry_path.read_text())
    before = deepcopy(registry["assets"])
    catalog_path = LIBRARY / "catalog/electrorecovery.yaml"
    catalog = yaml.safe_load(catalog_path.read_text())
    assets_path = LIBRARY / "catalog/warehouse/manufactured_assets.yaml"
    assets = yaml.safe_load(assets_path.read_text())
    designs_path = LIBRARY / "catalog/warehouse/manufactured_designs.yaml"
    designs = yaml.safe_load(designs_path.read_text())
    backup = output / "catalog-before-v2"
    if not backup.exists():
        backup.mkdir()
        for path in [registry_path, catalog_path, assets_path, designs_path]:
            shutil.copy2(path, backup / path.name)
    revised = []
    for record in current["records"]:
        if record["entity"] != "cell":
            continue
        source = LIBRARY / record["bundle"]
        target = source.parent / "v2"
        if target.exists():
            verify_liquid_surface(source, target)
            oldkey = record["asset"]
            manifest = AssetLibrary.verify_bundle(target)
            key = f"{manifest['asset_id']}@{manifest['version']}"
            bundle = str(target.relative_to(LIBRARY))
            if registry["assets"].get(key) != dict(bundle=bundle, category="containers", version=2):
                raise ValueError(f"Existing revision is not consistently registered: {key}")
            record.update(
                asset=key,
                bundle=bundle,
                usd_sha256=hashlib.sha256((target / "asset.usd").read_bytes()).hexdigest(),
                source_v1=oldkey,
                source_v1_bundle=str(source.relative_to(LIBRARY)),
            )
            revised.append(dict(old=oldkey, new=key, bundle=bundle, reused=True))
            continue
        shutil.copytree(source, target)
        stage = Usd.Stage.Open(str(target / "asset.usd"))
        finish_liquid_surface(stage)
        payload = yaml.safe_load((target / "parameters.yaml").read_text())
        for part in payload["parameters"]["parts"]:
            if part["name"].startswith("waterline_"):
                assert part.get("collision") is False
                part["visible"] = False
        (target / "parameters.yaml").write_text(yaml.safe_dump(payload, sort_keys=False))
        metadata = json.loads((target / "metadata.json").read_text())
        metadata["geometry"]["liquid_surface_revision"] = dict(
            kind="single continuous static visual meniscus",
            central_asset_z_m=0.170,
            wall_band_m=0.003,
            max_edge_rise_m=0.0007,
            physics_changed=False,
            limitations="Static optical approximation; not a contact-angle or fluid simulation. Model liquid volume is unchanged.",
        )
        metadata["verification"] = dict(
            physics="Reuse matching v1 physical runs after collider/physical-parameter equivalence audit.",
            appearance="surface-fix-r1: raw temporal A/B; versioned scene/full representative validation pending.",
            human="not_reviewed",
            source_asset=record["asset"],
            source_usd_sha256=record["usd_sha256"],
        )
        (target / "metadata.json").write_text(json.dumps(metadata, indent=2))
        manifest = json.loads((target / "asset.json").read_text())
        manifest["version"] = 2
        manifest["author_script"] = "scripts/build_assets/electrorecovery_liquid_display.py"
        manifest["source"] = "Noncollision static liquid-surface revision of " + record["asset"]
        write_json(target / "asset.json", manifest)
        refresh_dependencies(target / "asset.json")
        AssetLibrary.verify_bundle(target)
        oldkey = record["asset"]
        key = oldkey.rsplit("@", 1)[0] + "@2"
        bundle = str(target.relative_to(LIBRARY))
        registry["assets"][key] = dict(bundle=bundle, category="containers", version=2)
        assets["assets"][key] = dict(asset=key, bundle=bundle)
        designs["families"]["electrorecovery_cell_fixture"]["assets"][manifest["variant"]] = {
            "asset": key
        }
        model = catalog["categories"]["containers"]["models"][
            "electrorecovery_cell_fixture_" + record["design"]
        ]
        model["appearances"][record["texture"] + "_" + record["color"]] = {"asset": key}
        if model["reference_asset"] == oldkey:
            model["reference_asset"] = key
        record.update(
            asset=key,
            bundle=bundle,
            usd_sha256=hashlib.sha256((target / "asset.usd").read_bytes()).hexdigest(),
            source_v1=oldkey,
            source_v1_bundle=str(source.relative_to(LIBRARY)),
        )
        revised.append(dict(old=oldkey, new=key, bundle=bundle))
    assert len(revised) == 125 and all(registry["assets"][k] == v for k, v in before.items())
    write_json(registry_path, registry)
    catalog_path.write_text(yaml.safe_dump(catalog, sort_keys=False))
    assets_path.write_text(yaml.safe_dump(assets, sort_keys=False))
    designs_path.write_text(yaml.safe_dump(designs, sort_keys=False))
    resolver = AssetCatalogue(LIBRARY, catalog_path)
    categories = dict(
        knife_switch="mechanisms", dc_supply="tools", cell="containers", cathode="objects"
    )
    families = dict(
        knife_switch="electrorecovery_knife_switch",
        dc_supply="electrorecovery_dc_supply",
        cell="electrorecovery_cell_fixture",
        cathode="electrorecovery_electrode_carrier",
    )
    for record in current["records"]:
        key = resolver.resolve(
            dict(
                category=categories[record["entity"]],
                model=families[record["entity"]] + "_" + record["design"],
                appearance=record["texture"] + "_" + record["color"],
            )
        )
        assert key == record["asset"]
        AssetLibrary(LIBRARY).load(key)
    current["scope"] = (
        "500 current combinations: cell125 version2, other375 version1; historical v1 retained."
    )
    write_json(output / "series.json", current)
    write_json(
        output / "versioning.json",
        dict(
            revised=revised,
            all_old_registry_entries_preserved=len(before),
            new_versions=125,
            current_catalog_combinations=500,
            current_catalog_resolutions=500,
            old_assets_untouched=True,
        ),
    )
    print("VERSIONED", len(revised), "CURRENT_CATALOG", len(current["records"]))


def _modules():
    from scripts.build_assets import electrorecovery_series_controls as controls
    from scripts.build_assets import electrorecovery_series_fixtures as fixtures

    return {"knife_switch": controls, "dc_supply": controls, "cell": fixtures, "cathode": fixtures}


def _signature(stage):
    values = {}
    for p in stage.Traverse():
        if (
            p.HasAPI(UsdPhysics.CollisionAPI)
            or p.HasAPI(UsdPhysics.MassAPI)
            or p.IsA(UsdPhysics.Joint)
        ):
            values[str(p.GetPath())] = {
                a.GetName(): str(a.Get())
                for a in p.GetAttributes()
                if a.GetName().startswith(
                    (
                        "physics:",
                        "physx",
                        "xformOp",
                        "points",
                        "faceVertex",
                        "size",
                        "radius",
                        "height",
                        "axis",
                    )
                )
            }
    return hashlib.sha256(json.dumps(values, sort_keys=True).encode()).hexdigest()


def _save_bundle(entity, design, texture, color, folder, parameters, stage):
    category, family = FAMILIES[entity]
    variant = f"{design}_{texture}_{color}"
    metadata = dict(
        physics=dict(role="mechanism" if entity == "knife_switch" else "static"),
        visual=dict(
            attributes=dict(design=design, texture=texture, color=color),
            surface_scope="dry nonprocess shell/support only",
            physical_friction_changed=False,
        ),
        geometry=dict(units="m", design=design, process_interface="electrorecovery_r4"),
        passive=dict(functions=FUNCTIONS[entity]),
        active={},
        limitations=LIMITATIONS[entity]
        + [
            "Microfinish maps are an appearance approximation; electrical and chemical material ratings are not simulated."
        ],
        verification=dict(
            automatic="pending native geometry verification",
            human="not_reviewed",
            reused_baseline="R4 only for unchanged process and interface; no transfer of human approval",
        ),
    )
    (folder / "metadata.json").write_text(json.dumps(metadata, indent=2))
    (folder / "parameters.yaml").write_text(
        yaml.safe_dump(
            dict(
                asset_id="template/hinge" if entity == "knife_switch" else "template/compound",
                parameters={**parameters, "usd_path": "asset.usd"},
            ),
            sort_keys=False,
        )
    )
    manifest = dict(
        asset_id=f"{family}_{variant}",
        version=1,
        category=category,
        family=family,
        variant=variant,
        usd="asset.usd",
        parameters="parameters.yaml",
        metadata="metadata.json",
        units="m_kg_s",
        files=["asset.usd", "parameters.yaml", "metadata.json"],
        license="Apache-2.0",
        license_file=os.path.relpath(ROOT / "LICENSE", folder),
        source="Original parametric component derivatives of the immutable R4 electrorecovery prototype.",
        author_script="scripts/build_assets/electrorecovery_series.py",
        acceptance=dict(visual="not_reviewed", physics="not_reviewed", robot="not_reviewed"),
    )
    write_json(folder / "asset.json", manifest)
    refresh_dependencies(folder / "asset.json")
    AssetLibrary.verify_bundle(folder)
    return dict(
        entity=entity,
        design=design,
        texture=texture,
        color=color,
        asset=f"{manifest['asset_id']}@1",
        bundle=str(folder.relative_to(LIBRARY)),
        usd_sha256=hashlib.sha256((folder / "asset.usd").read_bytes()).hexdigest(),
        physics_signature=_signature(stage),
    )


def build(output=REPORT):
    # All authored versions are immutable, including a partially completed run.
    # Check before creating maps or writing a single production bundle.
    for category, family in FAMILIES.values():
        root = LIBRARY / "models" / category / family / "variants"
        if any(root.glob("*/v1")):
            raise FileExistsError(f"Existing electrorecovery versions under {root}")
    fixed = LIBRARY / "models/tools/electrorecovery_leads/variants/fixed_red_black/v1"
    if fixed.exists():
        raise FileExistsError(fixed)
    report = Path(output)
    report.mkdir(parents=True, exist_ok=True)
    create_surfaces()
    records = []
    modules = _modules()
    for entity, module in modules.items():
        category, family = FAMILIES[entity]
        for design in module.DESIGNS[entity]:
            cache = report / "design-sources" / entity / design
            parameters = module.build_design(entity, design, cache)
            source = Usd.Stage.Open(str(cache / "asset.usd"))
            appearance = getattr(
                module, "appearance_parts", getattr(module, "APPEARANCE_PARTS", None)
            )(entity, parameters)
            for texture, color in itertools.product(TEXTURES, COLORS):
                folder = (
                    LIBRARY
                    / "models"
                    / category
                    / family
                    / "variants"
                    / f"{design}_{texture}_{color}"
                    / "v1"
                )
                folder.mkdir(parents=True, exist_ok=True)
                # Sdf assets are relative to the design-source location; resolve
                # them before exporting another independent portable bundle.
                source.GetRootLayer().Export(str(folder / "asset.usd"))
                stage = Usd.Stage.Open(str(folder / "asset.usd"))
                for prim in stage.Traverse():
                    for attr in prim.GetAttributes():
                        if attr.GetTypeName() != Sdf.ValueTypeNames.Asset:
                            continue
                        v = attr.Get()
                        if not v:
                            continue
                        target = Path(v.path)
                        if not target.is_absolute():
                            target = (cache / target).resolve()
                        if not target.is_file():
                            raise FileNotFoundError(target)
                        attr.Set(Sdf.AssetPath(os.path.relpath(target, folder)))
                apply_surface(stage, appearance, texture, color)
                record = _save_bundle(entity, design, texture, color, folder, parameters, stage)
                record["appearance_parts"] = appearance
                records.append(record)
            print("BUILT", entity, design, "25 variants", flush=True)
    # Fixed wiring is a declared single attachment, not a fictitious 125-way family.
    folder = LIBRARY / "models/tools/electrorecovery_leads/variants/fixed_red_black/v1"
    stage, params = clone_stage("leads", folder)
    (folder / "parameters.yaml").write_text(
        yaml.safe_dump(
            dict(asset_id="template/compound", parameters={**params, "usd_path": "asset.usd"}),
            sort_keys=False,
        )
    )
    (folder / "metadata.json").write_text(
        json.dumps(
            dict(
                visual=dict(
                    attributes=dict(design="fixed_r4", texture="insulation", color="red_black")
                ),
                passive=dict(functions=["fixed wire route representation"]),
                limitations=[
                    "No flexibility, contact collision, insertion or electrical resistance solver."
                ],
                attribute_scope="Single fixed routed accessory; no five-axis family completion claimed.",
                acceptance="not_reviewed",
            ),
            indent=2,
        )
    )
    meta = dict(
        asset_id="electrorecovery_fixed_leads",
        version=1,
        category="tools",
        family="electrorecovery_leads",
        variant="fixed_red_black",
        units="m_kg_s",
        usd="asset.usd",
        parameters="parameters.yaml",
        metadata="metadata.json",
        files=["asset.usd", "parameters.yaml", "metadata.json"],
        license="Apache-2.0",
        license_file=os.path.relpath(ROOT / "LICENSE", folder),
    )
    write_json(folder / "asset.json", meta)
    refresh_dependencies(folder / "asset.json")
    AssetLibrary.verify_bundle(folder)
    data = dict(
        schema="rbench.electrorecovery.series.v1",
        records=records,
        family_count=4,
        family_combinations=len(records),
        fixed_accessory=str(folder.relative_to(LIBRARY)),
        axes=dict(textures=list(TEXTURES), colors=list(COLORS)),
        scope="per-family library entries, not cross-family scene enumeration",
    )
    write_json(report / "series.json", data)
    return data


def installed_series(version=None):
    """Read concrete bundles directly; no workstation report is an input.

    By default choose the latest installed version of each appearance. Version
    1 explicitly selects the retained source series for the liquid revision.
    """
    records = []
    for entity, module in _modules().items():
        category, family = FAMILIES[entity]
        for design in module.DESIGNS[entity]:
            for texture, color in itertools.product(TEXTURES, COLORS):
                variant = (
                    LIBRARY
                    / "models"
                    / category
                    / family
                    / "variants"
                    / f"{design}_{texture}_{color}"
                )
                versions = sorted(
                    (p for p in variant.glob("v*") if p.name[1:].isdigit()),
                    key=lambda p: int(p.name[1:]),
                )
                if version is not None:
                    folder = variant / f"v{version}"
                else:
                    folder = versions[-1] if versions else variant / "v1"
                manifest = AssetLibrary.verify_bundle(folder)
                records.append(
                    dict(
                        entity=entity,
                        design=design,
                        texture=texture,
                        color=color,
                        asset=f"{manifest['asset_id']}@{manifest['version']}",
                        bundle=str(folder.relative_to(LIBRARY)),
                        usd_sha256=hashlib.sha256((folder / "asset.usd").read_bytes()).hexdigest(),
                    )
                )
    return dict(
        schema="rbench.electrorecovery.series.v1",
        records=records,
        family_count=4,
        family_combinations=len(records),
        fixed_accessory="models/tools/electrorecovery_leads/variants/fixed_red_black/v1",
        axes=dict(textures=list(TEXTURES), colors=list(COLORS)),
        scope="Per-family installed combinations; historical versions are not additional appearances.",
    )


def register(data, output=REPORT):
    library = AssetLibrary(LIBRARY)
    registry = library.index()
    before = deepcopy(registry["assets"])
    mp = LIBRARY / "catalog/warehouse/manufactured_assets.yaml"
    dp = LIBRARY / "catalog/warehouse/manufactured_designs.yaml"
    manufactured = yaml.safe_load(mp.read_text())
    designs = yaml.safe_load(dp.read_text())
    catalog = dict(schema="rbench.asset_catalogue.v1", version=1, categories={})
    for entity, (category, family) in FAMILIES.items():
        entries = [r for r in data["records"] if r["entity"] == entity]
        family_designs = list(dict.fromkeys(r["design"] for r in entries))
        expected = set(itertools.product(family_designs, TEXTURES, COLORS))
        assert (
            len(entries) == 125
            and {(r["design"], r["texture"], r["color"]) for r in entries} == expected
        )
        family_record = dict(
            root=f"models/{category}/{family}",
            designs=family_designs,
            textures=list(TEXTURES),
            colors=list(COLORS),
            assets={},
        )
        models = catalog["categories"].setdefault(category, dict(models={}))["models"]
        for design in family_designs:
            subset = [r for r in entries if r["design"] == design]
            model_name = f"{family}_{design}"
            models[model_name] = dict(reference_asset=subset[0]["asset"], appearances={})
            for r in subset:
                folder = LIBRARY / r["bundle"]
                library.verify_bundle(folder)
                version = int(r["asset"].rsplit("@", 1)[1])
                record = dict(bundle=r["bundle"], category=category, version=version)
                if r["asset"] in registry["assets"] and registry["assets"][r["asset"]] != record:
                    raise ValueError("Conflicting existing identity " + r["asset"])
                registry["assets"][r["asset"]] = record
                manufactured["assets"][r["asset"]] = {"asset": r["asset"], "bundle": r["bundle"]}
                family_record["assets"][folder.parent.name] = {"asset": r["asset"]}
                models[model_name]["appearances"][f"{r['texture']}_{r['color']}"] = {
                    "asset": r["asset"]
                }
        existing = designs["families"].get(family)
        if existing is not None and existing != family_record:
            raise ValueError("Refusing to replace differing family " + family)
        designs["families"][family] = family_record
    fixed = data["fixed_accessory"]
    registry["assets"]["electrorecovery_fixed_leads@1"] = dict(
        bundle=fixed, category="tools", version=1
    )
    manufactured["assets"]["electrorecovery_fixed_leads@1"] = dict(
        asset="electrorecovery_fixed_leads@1", bundle=fixed
    )
    assert all(registry["assets"][key] == value for key, value in before.items())
    CATALOG.write_text(yaml.safe_dump(catalog, sort_keys=False))
    mp.write_text(yaml.safe_dump(manufactured, sort_keys=False))
    dp.write_text(yaml.safe_dump(designs, sort_keys=False))
    write_json(library.index_path, registry)
    resolved = []
    resolver = AssetCatalogue(LIBRARY, CATALOG)
    for r in data["records"]:
        category, family = FAMILIES[r["entity"]]
        value = resolver.resolve(
            dict(
                category=category,
                model=f"{family}_{r['design']}",
                appearance=f"{r['texture']}_{r['color']}",
            )
        )
        assert value == r["asset"], (value, r["asset"])
        resolved.append(r["asset"])
    write_json(
        Path(output) / "catalog-audit.json",
        dict(
            registered_combinations=len(resolved),
            fixed_accessories=1,
            old_registry_entries_preserved=len(before),
            all_resolved=True,
        ),
    )


def scene_spec(pairing=0, texture="smooth_satin", color="ivory", selection=None):
    entities = []
    chosen = {}
    definitions = yaml.safe_load(CATALOG.read_text())["categories"]
    original = json.loads((LIBRARY / "shared/electrorecovery_reference/v1/layout.json").read_text())
    catalog = AssetCatalogue(LIBRARY, CATALOG)
    for entity, (category, family) in FAMILIES.items():
        prefix = family + "_"
        designs = [
            key[len(prefix) :] for key in definitions[category]["models"] if key.startswith(prefix)
        ]
        values = (selection or {}).get(
            entity, dict(design=designs[pairing], texture=texture, color=color)
        )
        appearance = f"{values['texture']}_{values['color']}"
        result = catalog.resolve(
            dict(category=category, model=f"{family}_{values['design']}", appearance=appearance)
        )
        bundle, _ = AssetLibrary(LIBRARY).load(result)
        recipe = bundle / "parameters.yaml"
        payload = yaml.safe_load(recipe.read_text())
        p = payload["parameters"]
        p["usd_path"] = str((recipe.parent / p["usd_path"]).resolve())
        p["initial_orientation_wxyz"] = original[entity]["orientation_wxyz"]
        entities.append(
            EntitySpec(
                entity,
                original[entity]["role"],
                payload["asset_id"],
                tuple(original[entity]["position"]),
                p,
            )
        )
        chosen[entity] = dict(**values, asset=result, bundle=str(recipe.parent))
    fixed, _ = AssetLibrary(LIBRARY).load("electrorecovery_fixed_leads@1")
    recipe = fixed / "parameters.yaml"
    payload = yaml.safe_load(recipe.read_text())
    p = payload["parameters"]
    p["usd_path"] = str((recipe.parent / p["usd_path"]).resolve())
    p["initial_orientation_wxyz"] = original["leads"]["orientation_wxyz"]
    entities.append(
        EntitySpec("leads", "static", payload["asset_id"], tuple(original["leads"]["position"]), p)
    )
    AssetResolver().validate(entities, files=True)
    return SceneSpec(
        tuple(entities),
        dict(pairing=pairing, choices=chosen),
        label="electrorecovery_attribute_series",
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--build", action="store_true")
    parser.add_argument("--register", action="store_true")
    parser.add_argument(
        "--finish-liquid",
        action="store_true",
        help="Finish the installed cell surfaces from their source series",
    )
    parser.add_argument(
        "--series", type=Path, help="Explicit series manifest; otherwise inspect installed bundles"
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=REPORT,
        help="Preparation reports and temporary design sources",
    )
    args = parser.parse_args()
    if args.finish_liquid:
        data = json.loads(args.series.read_text()) if args.series else None
        finish_installed_cells(args.output, data)
        return
    if args.build and args.series:
        parser.error("--build and --series are mutually exclusive")
    data = (
        build(args.output)
        if args.build
        else json.loads(args.series.read_text())
        if args.series
        else installed_series()
    )
    if args.register:
        register(data, args.output)
    print("Series combinations", data["family_combinations"])


if __name__ == "__main__":
    main()
