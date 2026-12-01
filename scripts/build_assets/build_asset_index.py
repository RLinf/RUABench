"""Build a semantic browsing index without moving or rewriting source assets."""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import yaml

from scripts.build_assets.package import CATEGORIES, WAREHOUSE, catalogue_keys

ROOT = Path(__file__).resolve().parents[2]
NATIVE = {
    "robots": ["isaac/panda"],
    "conveyors": ["source/conveyor"],
    "objects": ["source/red_cube", "source/catch_ball"],
    "containers": [
        "source/green_box",
        "template/bottle",
        "template/open_box",
        "template/open_tray",
        "source/ycb_mug",
        "source/catch_cup",
        "source/catch_receiver",
    ],
    "mechanisms": [
        "template/slider",
        "template/hinge",
        "template/joint_chain",
        "source/catch_release_gate",
        "source/catch_fixtures",
    ],
    "tools": ["template/mounted_tool", "source/pipette"],
    "primitives": ["template/cube", "template/cuboid", "template/compound"],
}
ASSEMBLY = {
    "containers": [
        "tray",
        "recess_L",
        "recess_L_w_u19",
        "recess_wrench",
        "recess_screwdriver",
        "bowl_34",
        "bowl_29",
        "bowl_24",
        "mug",
        "seal_receiver",
        "closing_lid",
        "hook_receiver",
        "stamp_receiver",
        "rod_receiver",
    ],
    "objects": ["tile", "L", "L_mirror", "L_w_u19", "L_mirror_w_u19", "gasket", "rod_120"],
    "tools": ["wrench", "screwdriver", "stamp"],
    "mechanisms": ["lid_latch"],
}
RULES = {"containers": ["tray", "grid"], "objects": ["rod_160", "rod_110", "rod_65", "tile"]}


def standalone_manifests(root, registered):
    """Yield versioned bundles, leaving unregistered recipe sidecars alone."""
    root = Path(root)
    registered_paths = {entry["bundle"] for entry in registered.values()}
    for path in sorted((root / "assets/models").glob("*/*/variants/*/*/asset.json")):
        document = json.loads(path.read_text())
        if "parameters" not in document:
            continue
        if not {"asset_id", "version", "usd"} <= document.keys():
            relative = path.parent.relative_to(root / "assets").as_posix()
            if relative in registered_paths:
                raise ValueError(f"Registered bundle lacks identity or USD entry: {path}")
            # Some legacy adapters have a recipe-sidecar called asset.json;
            # do not invent a version or silently register them as products.
            continue
        if f"{document['asset_id']}@{document['version']}" not in registered:
            yield path, document


def build(root=ROOT):
    root = Path(root)
    rows = defaultdict(list)
    sources = {}

    def read(name):
        data = (root / name).read_bytes()
        sources[name] = {"path": name}
        return (
            json.loads(data)
            if name.endswith(".json")
            else yaml.load(data, Loader=getattr(yaml, "CSafeLoader", yaml.SafeLoader))
        )

    def add(category, identity, representation, source, key, **extra):
        rows[category].append(
            dict(id=identity, representation=representation, source=source, source_key=key, **extra)
        )

    registered = read("assets/catalog/warehouse/registry.json")["assets"]
    for manifest_path, document in standalone_manifests(root, registered):
        source = manifest_path.relative_to(root).as_posix()
        read(source)
        category = document.get(
            "category", manifest_path.relative_to(root / "assets/models").parts[0]
        )
        category = WAREHOUSE.get(category, category)
        if category not in CATEGORIES:
            # Standalone adapter manifests may use a loader kind as their category.
            category = manifest_path.relative_to(root / "assets/models").parts[0]
            category = {"fixtures": "tools"}.get(category, category)
        if category not in CATEGORIES:
            raise ValueError(f"Unknown standalone asset category: {category}")
        parameter_path = manifest_path.parent / document["parameters"]
        read(parameter_path.relative_to(root).as_posix())
        add(
            category,
            ("tool:" if category == "tools" else category + ":")
            + document["asset_id"]
            + ":"
            + manifest_path.parent.parent.name
            + ":v"
            + str(document["version"]),
            "versioned_tool" if category == "tools" else "versioned_asset",
            source,
            [],
            parameters=parameter_path.relative_to(root).as_posix(),
            usd=(manifest_path.parent / document["usd"]).relative_to(root).as_posix(),
        )

    model_index = read("assets/catalog/models.json")
    if model_index["schema"] != "rbench.model_catalog.v1":
        raise ValueError("Unsupported model catalogue")
    for mapping, namespace in ((NATIVE, "native"), (ASSEMBLY, "assembly"), (RULES, "rules")):
        entries = (
            model_index["definitions"]
            if namespace == "native"
            else model_index["components"][namespace]
        )
        declared = [key for keys in mapping.values() for key in keys]
        if len(set(declared)) != len(declared) or set(declared) != set(entries):
            raise ValueError(f"Update model classification: {set(entries) ^ set(declared)}")
        for category, keys in mapping.items():
            for key in keys:
                source = "assets/" + entries[key]
                doc = read(source)
                if doc["schema"] != "rbench.model.v1":
                    raise ValueError("Unsupported model description: " + source)
                extra = (
                    {"asset_id": key, "kind": doc["definition"]["kind"]}
                    if namespace == "native"
                    else {}
                )
                source_key = (
                    ["definition"]
                    if namespace == "native"
                    else ["component_templates", namespace, "parts"]
                )
                add(
                    category,
                    f"{namespace}:{key}",
                    "native_recipe" if namespace == "native" else "component_recipe",
                    source,
                    source_key,
                    **extra,
                )
    source = "assets/" + model_index["symbols"]
    read(source)
    add("primitives", "shared:symbols", "symbol_description", source, ["symbols"])

    for path in sorted((root / "assets/models").glob("*/*/parameters/*.yaml")):
        if path.name.startswith("._"):
            continue
        category = path.relative_to(root / "assets/models").parts[0]
        if category not in CATEGORIES:
            raise ValueError("Unknown recipe category: " + category)
        source = path.relative_to(root).as_posix()
        recipe = read(source)
        add(
            category,
            "recipe:" + category + "/" + path.parent.parent.name + "/" + path.stem,
            "entity_asset_recipe",
            source,
            [],
            asset_id=recipe["asset_id"],
        )

    package = "assets"
    source = package + "/catalog/warehouse/catalogue.yaml"
    for category, group in read(source)["categories"].items():
        for model, definition in group["models"].items():
            add(
                WAREHOUSE[category],
                f"warehouse:appearance:{category}/{model}",
                "warehouse_appearance_model",
                source,
                ["categories", category, "models", model],
                selector={"category": category, "model": model},
                appearances=sorted(definition["appearances"]),
                asset_versions=sorted({x["asset"] for x in definition["appearances"].values()}),
            )
    source = package + "/catalog/warehouse/asset_designs.yaml"
    for identity, definition in read(source)["models"].items():
        category, model = identity.split("/")
        extra = {}
        if model == "warehouse_workcell":
            extra["embedded_components"] = [
                "racks",
                "inventory cartons",
                "totes",
                "pallets",
                "roller shutter",
                "signs",
                "ceiling lights",
            ]
            extra["component_note"] = (
                "These remain parts of one background asset, not independent task selectors."
            )
        if model == "warehouse_racks":
            extra["embedded_components"] = ["racks", "roller shutter", "signs", "ceiling lights"]
            extra["component_note"] = (
                "Current warehouse with empty racks; inventory geometry is removed. "
                "Remaining furnishings are embedded, not independent task selectors."
            )
        if category == "robot":
            extra["component_note"] = (
                "Static preview mesh; native execution uses models/robots/panda/v1 articulation USD."
            )
        add(
            WAREHOUSE[category],
            f"warehouse:components:{identity}",
            "warehouse_component_model",
            source,
            ["models", identity],
            selector={"category": category, "model": model},
            dimensions=definition["dimensions"],
            styles=sorted(definition["styles"]),
            asset_versions=sorted({x["asset"] for x in definition["assets"].values()}),
            **extra,
        )
    source = package + "/catalog/warehouse/drawer_designs.yaml"
    definition = read(source)
    add(
        "containers",
        "warehouse:components:cabinet/" + definition["model"],
        "warehouse_component_model",
        source,
        [],
        selector={"category": "cabinet", "model": definition["model"]},
        dimensions=definition["dimensions"],
        styles=sorted(definition["styles"]),
        asset_versions=sorted({x["asset"] for x in definition["assets"].values()}),
    )

    for scene in ("closed", "conveyor"):
        source = f"assets/scenes/warehouse/{scene}/asset.json"
        doc = read(source)
        add(
            "environments",
            "scene:warehouse:" + scene,
            "usd_scene",
            source,
            [],
            asset_id=doc["asset_id"],
            version=doc["version"],
            usd=f"assets/scenes/warehouse/{scene}/{doc['usd']}",
        )
    source = "assets/shared/provenance/warehouse_pbr.json"
    doc = read(source)
    add(
        "materials",
        "material:warehouse:metal012",
        "material_record",
        source,
        ["maps"],
        license=doc["license"],
    )
    add("materials", "lighting:warehouse:hdr", "lighting_record", source, ["hdr"])
    source = "assets/catalog/warehouse/appearance.json"
    appearance = read(source)
    resource_root = (root / source).parent / appearance["resource_root"]
    for identity, material in appearance["materials"].items():
        add(
            "materials",
            "material:robodojo:" + identity,
            "material_record",
            source,
            ["materials", identity],
            name=material["name"],
            roles=[role for role, pool in appearance["pools"].items() if identity in pool],
            mdl=(resource_root / material["mdl"]).resolve().relative_to(root.resolve()).as_posix(),
        )
    for identity, hdr in appearance["hdrs"].items():
        add(
            "materials",
            "lighting:robodojo:" + identity,
            "lighting_record",
            source,
            ["hdrs", identity],
            hdr=(resource_root / hdr["path"]).resolve().relative_to(root.resolve()).as_posix(),
        )
    source = "assets/shared/provenance/robodojo_conveyor.json"
    read(source)
    add(
        "conveyors",
        "external:robodojo_conveyor",
        "external_usd_record",
        source,
        [],
        requires_external_files=True,
    )

    # A selected version must exist; registered packages may also be referenced directly.
    source = package + "/catalog/warehouse/registry.json"
    package_doc = read(source)
    selected = catalogue_keys(
        root / package,
        [
            "catalog/warehouse/catalogue.yaml",
            "catalog/warehouse/asset_designs.yaml",
            "catalog/warehouse/drawer_designs.yaml",
            "catalog/warehouse/manufactured_assets.yaml",
        ],
    )
    if selected - set(package_doc["assets"]):
        raise ValueError("Current catalogues select missing asset versions")
    source_manufactured = "assets/catalog/warehouse/manufactured_assets.yaml"
    for key, record in read(source_manufactured)["assets"].items():
        meta = json.loads((root / package / record["bundle"] / "asset.json").read_text())
        add(
            WAREHOUSE.get(
                meta["category"], "tools" if meta["category"] == "fixtures" else meta["category"]
            ),
            "manufactured:" + key,
            "manufactured_asset",
            source_manufactured,
            ["assets", key],
            asset_versions=[key],
        )
    browsed = {
        key for entries in rows.values() for row in entries for key in row.get("asset_versions", [])
    }
    for key in sorted(set(package_doc["assets"]) - browsed):
        record = package_doc["assets"][key]
        registered_source = f"assets/{record['bundle']}/asset.json"
        meta = read(registered_source)
        category = WAREHOUSE.get(meta["category"], meta["category"])
        category = "tools" if category == "fixtures" else category
        add(
            category,
            "registered:" + key,
            "versioned_asset",
            registered_source,
            [],
            asset_versions=[key],
            usd=f"assets/{record['bundle']}/{meta['usd']}",
        )
    versions = Counter()
    for entry in package_doc["assets"].values():
        meta = json.loads((root / package / entry["bundle"] / "asset.json").read_text())
        category = WAREHOUSE.get(
            meta["category"], "tools" if meta["category"] == "fixtures" else meta["category"]
        )
        versions[category] += 1
    for entries in rows.values():
        for row in entries:
            for key in row.get("asset_versions", []):
                if key not in package_doc["assets"]:
                    raise ValueError("Unknown pinned asset version: " + key)
    documents = {
        category: {
            "schema": "rbench.asset_index.v1",
            "category": category,
            "title": title,
            "entries": sorted(rows[category], key=lambda x: x["id"]),
        }
        for category, title in CATEGORIES.items()
    }
    manifest = {
        "schema": "rbench.asset_index_manifest.v1",
        "categories": {
            k: {"file": k + ".yaml", "entries": len(v["entries"])} for k, v in documents.items()
        },
        "sources": sources,
        "warehouse_package": {
            "source": source,
            "asset_versions": len(package_doc["assets"]),
            "versions_by_category": dict(sorted(versions.items())),
        },
    }
    return documents, manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="fail if the committed index is stale")
    args = parser.parse_args()
    documents, manifest = build()
    expected = {name + ".yaml": doc for name, doc in documents.items()}
    expected["index.yaml"] = manifest
    folder = ROOT / "assets/catalog"
    folder.mkdir(exist_ok=True)
    for name, doc in expected.items():
        text = yaml.safe_dump(doc, sort_keys=False, allow_unicode=False)
        path = folder / name
        if args.check:
            if not path.is_file() or path.read_text() != text:
                raise SystemExit(
                    f"Stale asset index: {path}; run scripts/build_assets/build_asset_index.py"
                )
        else:
            path.write_text(text)
    print(
        f"{sum(len(d['entries']) for d in documents.values())} entries in {len(documents)} categories; "
        f"{manifest['warehouse_package']['asset_versions']} current warehouse versions"
    )


if __name__ == "__main__":
    main()
