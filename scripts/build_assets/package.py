"""Build and verify offline asset packages."""

import argparse
import copy
import json
import re
import shutil
import tempfile
from pathlib import Path

from rbench.env.scene.assets import AssetLibrary, inside
from rbench.utils.config import keys, read_yaml
from scripts.check_assets.inspect import check_usd

WAREHOUSE_CATALOG = Path("catalog/warehouse")
WORKCELL = Path("scenes/warehouse")
SCENE_CONFIG = WORKCELL / "configs"
CATALOGUES = tuple(
    "catalog/warehouse/" + name
    for name in (
        "catalogue.yaml",
        "asset_designs.yaml",
        "drawer_designs.yaml",
        "manufactured_assets.yaml",
    )
)


CATEGORIES = {
    "robots": "Robots",
    "environments": "Rooms and warehouse backgrounds",
    "furniture": "Tables, worktops, frames and pedestals",
    "conveyors": "Conveyors, inlets and outlets",
    "containers": "Drawers, baskets, trays and holders",
    "objects": "Parcels and manipulation objects",
    "tools": "Hand tools and robot-mounted tools",
    "mechanisms": "Gates, sliders, hinges and joint chains",
    "materials": "Materials, textures and HDR lighting",
    "primitives": "Generic geometry recipes",
}
WAREHOUSE = {
    "objects": "objects",
    "containers": "containers",
    "mechanisms": "mechanisms",
    "fixtures": "tools",
    "tools": "tools",
    "robot": "robots",
    "environment": "environments",
    "frame": "furniture",
    "slab": "furniture",
    "conveyor": "conveyors",
    "fixture": "conveyors",
    "chute": "conveyors",
    "cabinet": "containers",
    "receiver": "containers",
    "package": "objects",
    "object": "objects",
    "tool": "tools",
    "container": "containers",
    "furniture": "furniture",
    "mechanism": "mechanisms",
}


def bundle_path(metadata):
    """Place an immutable model version under its functional category."""
    category = "fixtures" if metadata["category"] == "fixtures" else WAREHOUSE[metadata["category"]]
    # Preserve existing task references for known legacy bundles.
    legacy_layout = metadata.get("legacy_layout")
    if legacy_layout == "timed_toolbox":
        match = re.fullmatch(r"timed_toolbox_(w[0-9]{2})", metadata["asset_id"])
        if metadata["category"] != "fixture" or not match:
            raise ValueError("Invalid timed toolbox bundle identity")
        return f"models/timed_toolbox/{match.group(1).upper()}/v{metadata['version']}"
    if legacy_layout == "liquid_flow_leak":
        if (
            metadata["category"] != "fixture"
            or metadata["asset_id"] != "leak_water_readable_grey_blue"
        ):
            raise ValueError("Invalid liquid effect bundle identity")
        return f"shared/effects/liquid_flow/leak/v{metadata['version']}"
    if legacy_layout == "workcell_scene":
        known = {
            (
                "manufactured_industrial_industrial__low_rail_brushed_metal_ivory",
                1,
            ): "scenes/warehouse/manufactured/industrial_industrial__low_rail_brushed_metal_ivory/v1",
            ("conveyor_workcell", 1): "scenes/warehouse/conveyor",
            ("closed_workcell", 1): "scenes/warehouse/closed",
            ("letter_trays_workcell", 1): "scenes/warehouse/letter_trays",
            (
                "task46_repository_conveyor_workcell",
                2,
            ): "models/mechanisms/loop_workcell/designs/workcell_conveyor/v2",
            ("task47_pool_workcell", 1): "scenes/warehouse/task47_pool_v4",
        }
        identity = (metadata["asset_id"], metadata["version"])
        if category != "environments" or identity not in known:
            raise ValueError("Invalid workcell scene bundle identity")
        return known[identity]
    if legacy_layout is not None:
        raise ValueError("Unknown legacy bundle layout")
    if "scene_group" in metadata or "scene_name" in metadata:
        group, name = metadata.get("scene_group"), metadata.get("scene_name")
        if category != "environments" or not all(
            isinstance(value, str) and re.fullmatch(r"[a-z][a-z0-9_]*", value)
            for value in (group, name)
        ):
            raise ValueError("Scene bundle requires valid group and name")
        return f"scenes/{group}/{name}/v{metadata['version']}"
    if metadata.get("family") and metadata.get("variant"):
        return f"models/{category}/{metadata['family']}/variants/{metadata['variant']}/v{metadata['version']}"
    parent = "scenes/warehouse/backgrounds" if category == "environments" else f"models/{category}"
    return f"{parent}/{metadata['asset_id']}/v{metadata['version']}"


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    # Readers may be loading the registry while another asset is registered.
    with tempfile.NamedTemporaryFile(
        mode="w", dir=path.parent, encoding="utf-8", newline="\n", delete=False
    ) as stream:
        stream.write(json.dumps(value, indent=2, ensure_ascii=False) + "\n")
    temporary = Path(stream.name)
    temporary.chmod(path.stat().st_mode & 0o777 if path.exists() else 0o644)
    temporary.replace(path)


def refresh_dependencies(manifest):
    """Record relative layer/texture paths for human inspection, without fingerprints."""
    import os

    from pxr import Ar, UsdUtils

    manifest = Path(manifest).resolve()
    meta = json.loads(manifest.read_text(encoding="utf-8"))
    source = manifest.parent / meta["usd"]
    layers, assets, missing = UsdUtils.ComputeAllDependencies(source.as_posix())
    unexpected = set(missing) - set(meta.get("runtime_dependencies", []))
    if unexpected:
        raise FileNotFoundError(f"Missing dependencies: {sorted(unexpected)}")
    paths = {
        Path(Ar.SplitPackageRelativePathOuter(p)[0] if Ar.IsPackageRelativePath(p) else p).resolve()
        for p in [*(layer.realPath for layer in layers), *assets]
        if p
    }
    paths.discard(source.resolve())
    # License/source records are not USD layers, but remain declared package
    # dependencies when a builder refreshes rendering references.
    provenance = meta.get("provenance_dependencies", [])
    if not isinstance(provenance, list):
        raise ValueError("Provenance dependencies must be a list of relative paths")
    for relative in provenance:
        if not isinstance(relative, str) or not relative or Path(relative).is_absolute():
            raise ValueError("Provenance dependencies must be nonempty relative paths")
        path = (manifest.parent / relative).resolve()
        if not path.is_file():
            raise FileNotFoundError(f"Missing provenance dependency: {path}")
        paths.add(path)
    meta["dependencies"] = sorted(
        os.path.relpath(path, manifest.parent).replace("\\", "/") for path in paths
    )
    write_json(manifest, meta)


def register(library, relative, meta):
    """Register a bundle using the manifest already checked by the caller."""
    bundle = inside(library.root, relative)
    key = f"{meta['asset_id']}@{meta['version']}"
    data = library.index()
    record = {
        "bundle": bundle.relative_to(library.root).as_posix(),
        "category": meta["category"],
        "version": meta["version"],
    }
    if key in data["assets"] and data["assets"][key]["bundle"] != record["bundle"]:
        raise ValueError(f"Asset identity registered at another path: {key}")
    data["assets"][key] = record
    write_json(library.index_path, data)
    return key


DRAWER_AXES = {"panel", "handle", "finish"}


def geometry_signature(bundle, metadata):
    """Conservative equality check: retain geometry, joints, mass and semantics.

    Only material declarations and visual colour references are ignored. This
    deliberately also retains visual geometry: a different handle is a model,
    not an appearance. This is a structural contract, not a collision audit.
    """
    geometry = dict(metadata.get("geometry", {}))
    geometry.pop("color_cue", None)
    return {"geometry": geometry, "semantics": metadata.get("semantics", {})}


class AssetCatalogue:
    """A versioned category/model/appearance index; never chooses using seed."""

    def __init__(self, root, path=None):
        self.library = AssetLibrary(root)
        self.path = Path(path) if path else self.library.root / "catalog/warehouse/catalogue.yaml"
        self.document = read_yaml(self.path)
        keys(self.document, {"schema", "version", "categories"}, context="catalogue")
        if self.document["schema"] != "rbench.asset_catalogue.v1":
            raise ValueError("Unsupported asset catalogue schema")
        if type(self.document["version"]) is not int or self.document["version"] < 1:
            raise ValueError("Invalid catalogue version")
        categories = self.document["categories"]
        if not isinstance(categories, dict) or not categories:
            raise ValueError("Catalogue requires category mappings")
        for group in categories.values():
            keys(group, {"models"}, context="catalogue category")
            if not isinstance(group["models"], dict) or not group["models"]:
                raise ValueError("Category requires model mappings")
            for model in group["models"].values():
                keys(model, {"reference_asset", "appearances"}, context="catalogue model")
                if not isinstance(model["appearances"], dict) or not model["appearances"]:
                    raise ValueError("Model requires appearance mappings")
        self.version = self.document["version"]

    def resolve(self, selection):
        keys(selection, {"category", "model", "appearance"}, context="asset selection")
        if not all(isinstance(v, str) and v for v in selection.values()):
            raise ValueError("Asset selection requires explicit nonempty names")
        try:
            model = self.document["categories"][selection["category"]]["models"][selection["model"]]
            entry = model["appearances"][selection["appearance"]]
        except (KeyError, TypeError) as exc:
            raise ValueError(f"Unknown category/model/appearance: {selection}") from exc
        keys(model, {"reference_asset", "appearances"}, context="catalogue model")
        keys(entry, {"asset"}, context="catalogue appearance")
        key = entry["asset"]
        if key not in self.library.index()["assets"]:
            raise ValueError(f"Unregistered catalogue asset: {key}")
        bundle, metadata = self.library.load(key)
        reference, ref_metadata = self.library.load(model["reference_asset"])
        if (
            metadata["category"] != selection["category"]
            or ref_metadata["category"] != selection["category"]
        ):
            raise ValueError(f"Catalogue category mismatch: {key}")
        if geometry_signature(bundle, metadata) != geometry_signature(reference, ref_metadata):
            raise ValueError(f"Appearance changes model geometry or semantics: {key}")
        return key

    def entries(self):
        """Validate and enumerate available explicit selections."""
        rows = []
        for category, group in self.document["categories"].items():
            for model, spec in group["models"].items():
                for appearance in spec["appearances"]:
                    selection = dict(category=category, model=model, appearance=appearance)
                    rows.append({**selection, "asset": self.resolve(selection)})
        return rows


def validate_drawer_selection(selection):
    keys(selection, {"category", "model"}, {"style", "components"}, "drawer selection")
    if selection["category"] != "cabinet" or selection["model"] != "modular_desktop":
        raise ValueError("Unsupported component model")
    if "style" in selection and not isinstance(selection["style"], str):
        raise ValueError("style must be a preset name")
    components = selection.get("components", {})
    keys(components, set(), DRAWER_AXES, "drawer components")
    if any(not isinstance(v, str) or not v for v in components.values()):
        raise ValueError("Invalid component name")


def validate_drawer_frozen(selection, resolution, metadata):
    """Validate a saved expansion without consulting mutable style defaults."""

    validate_drawer_selection(selection)
    keys(
        resolution,
        {"components", "origins", "catalogue_version"},
        context="design resolution",
    )
    keys(resolution["components"], DRAWER_AXES, context="resolved components")
    keys(resolution["origins"], DRAWER_AXES, context="component origins")
    if resolution["components"] != metadata["geometry"].get("design_components"):
        raise ValueError("Frozen components disagree with pinned physical asset")
    for axis, value in resolution["components"].items():
        overridden = axis in selection.get("components", {})
        if overridden and selection["components"][axis] != value:
            raise ValueError("Frozen component override mismatch")
        expected = "instance" if overridden else "style"
        if resolution["origins"][axis] != expected or (not overridden and "style" not in selection):
            raise ValueError("Invalid component origin")
    if type(resolution["catalogue_version"]) is not int or resolution["catalogue_version"] < 1:
        raise ValueError("Invalid asset catalogue version")


class DrawerStyles:
    def __init__(self, root):
        self.library = AssetLibrary(root)
        path = Path(root) / "catalog/warehouse/drawer_designs.yaml"
        self.document = read_yaml(path)
        self.version = self.document["version"]
        keys(
            self.document,
            {"schema", "version", "model", "dimensions", "styles", "assets"},
            context="drawer designs",
        )
        if (
            self.document["schema"] != "rbench.drawer_designs.v1"
            or self.document["model"] != "modular_desktop"
        ):
            raise ValueError("Unsupported drawer designs")
        keys(self.document["dimensions"], DRAWER_AXES, context="design dimensions")
        for preset in self.document["styles"].values():
            keys(preset, DRAWER_AXES, context="style preset")
            self._validate_components(preset)

    def _validate_components(self, components):
        if set(components) != DRAWER_AXES:
            raise ValueError("Specify a style or all three components")
        for axis, value in components.items():
            if value not in self.document["dimensions"][axis]:
                raise ValueError(f"Unknown {axis}: {value}")

    def resolve(self, selection):
        validate_drawer_selection(selection)
        defaults = {}
        if "style" in selection:
            try:
                defaults = self.document["styles"][selection["style"]]
            except KeyError as exc:
                raise ValueError(f"Unknown drawer style: {selection['style']}") from exc
        components = {**defaults, **selection.get("components", {})}
        self._validate_components(components)
        entry = self.document["assets"][
            "/".join(components[a] for a in ("panel", "handle", "finish"))
        ]
        key = entry["asset"]
        _, metadata = self.library.load(key)
        resolution = dict(
            components=copy.deepcopy(components),
            origins={
                a: "instance" if a in selection.get("components", {}) else "style"
                for a in DRAWER_AXES
            },
            catalogue_version=self.version,
        )
        validate_drawer_frozen(selection, resolution, metadata)
        return key, resolution


def validate_design_frozen(selection, resolution, metadata):
    keys(selection, {"category", "model"}, {"style", "components"}, "component selection")
    keys(
        resolution, {"model", "components", "origins", "catalogue_version"}, context="asset design"
    )
    model = f"{selection['category']}/{selection['model']}"
    if resolution["model"] != model or metadata["geometry"].get("design_model") != model:
        raise ValueError("Frozen asset design model mismatch")
    components = resolution["components"]
    if not components or components != metadata["geometry"].get("design_components"):
        raise ValueError("Frozen components disagree with pinned asset")
    overrides = selection.get("components", {})
    keys(overrides, set(), set(components), "component overrides")
    keys(resolution["origins"], set(components), context="component origins")
    for axis, value in components.items():
        if axis in overrides:
            if overrides[axis] != value or resolution["origins"][axis] != "instance":
                raise ValueError("Frozen component override mismatch")
        elif not selection.get("style") or resolution["origins"][axis] != "style":
            raise ValueError("Missing component source")
    if type(resolution["catalogue_version"]) is not int or resolution["catalogue_version"] < 1:
        raise ValueError("Invalid asset catalogue version")


class AssetDesigns:
    def __init__(self, root):
        self.library = AssetLibrary(root)
        path = Path(root) / "catalog/warehouse/asset_designs.yaml"
        self.document = read_yaml(path)
        keys(self.document, {"schema", "version", "models"}, context="asset designs")
        if self.document["schema"] != "rbench.asset_designs.v1":
            raise ValueError("Unsupported asset designs")
        self.version = self.document["version"]

    def resolve(self, selection):
        keys(selection, {"category", "model"}, {"style", "components"}, "component selection")
        model_name = f"{selection['category']}/{selection['model']}"
        try:
            model = self.document["models"][model_name]
        except KeyError as exc:
            raise ValueError(f"Unknown component model: {model_name}") from exc
        keys(model, {"dimensions", "styles", "assets"}, context="component model")
        defaults = {}
        if "style" in selection:
            try:
                defaults = model["styles"][selection["style"]]
            except (KeyError, TypeError) as exc:
                raise ValueError(f"Unknown asset style: {selection['style']}") from exc
        overrides = selection.get("components", {})
        keys(overrides, set(), set(model["dimensions"]), "component overrides")
        components = {**defaults, **overrides}
        keys(components, set(model["dimensions"]), context="resolved components")
        for axis, value in components.items():
            if value not in model["dimensions"][axis]:
                raise ValueError(f"Unknown {axis}: {value}")
        entry = model["assets"]["/".join(components[a] for a in model["dimensions"])]
        keys(entry, {"asset"}, context="component asset")
        _, metadata = self.library.load(entry["asset"])
        if metadata["category"] != selection["category"]:
            raise ValueError("Component category mismatch")
        resolution = {
            "model": model_name,
            "components": components,
            "origins": {a: "instance" if a in overrides else "style" for a in components},
            "catalogue_version": self.version,
        }
        validate_design_frozen(selection, resolution, metadata)
        return entry["asset"], resolution


def pin_assets(instance, root):
    """Return a frozen instance, role identities and versions of the catalogues actually used."""
    instance = copy.deepcopy(instance)
    resolvers, pins, sources = {}, {}, {}
    for group in ("fixtures", "objects"):
        bindings = instance.get(group, {})
        if not isinstance(bindings, dict):
            raise ValueError(f"instance.{group} must be a role mapping")
        for role, binding in bindings.items():
            selection = binding.get("asset") if isinstance(binding, dict) else None
            if not isinstance(selection, dict):
                raise ValueError(
                    "Asset selection must specify category/model and appearance or components"
                )
            if (
                selection.get("category") == "cabinet"
                and selection.get("model") == "modular_desktop"
            ):
                resolver_type, source = DrawerStyles, "drawer_designs_version"
            elif "style" in selection or "components" in selection:
                resolver_type, source = AssetDesigns, "asset_designs_version"
            else:
                resolver_type, source = AssetCatalogue, "catalogue_version"
            if source not in resolvers:
                resolvers[source] = resolver_type(root)
            resolver = resolvers[source]
            if instance["version"] != resolver.document["version"]:
                raise ValueError("Instance and asset catalogues must use the same version")
            if resolver_type is AssetCatalogue:
                key = resolver.resolve(selection)
            else:
                key, binding["design_resolution"] = resolver.resolve(selection)
            binding["selection"] = copy.deepcopy(selection)
            binding["asset"] = key
            if role in pins:
                raise ValueError(f"Duplicate asset role: {role}")
            pins[role] = key
            sources[source] = resolver.version
    return instance, pins, sources


SCHEMA = "rbench.asset_package.v2"


def catalogue_keys(root, catalogues):
    """Collect selected versions, including geometry references used for validation."""
    selected = set()

    def visit(value):
        if isinstance(value, dict):
            for key, child in value.items():
                if key in {"asset", "reference_asset"} and isinstance(child, str):
                    selected.add(child)
                else:
                    visit(child)
        elif isinstance(value, list):
            for child in value:
                visit(child)

    for name in catalogues:
        visit(read_yaml(inside(root, name)))
    if not selected:
        raise ValueError("Asset catalogues select no versions")
    return selected


def copy_dependencies(source_root, source_folder, metadata, destination_root):
    for relative in metadata.get("dependencies", []):
        source = (source_folder / relative).resolve()
        try:
            path = source.relative_to(source_root)
        except ValueError as error:
            raise ValueError(f"Dependency outside package root: {source}") from error
        target = inside(destination_root, path.as_posix())
        if not target.exists():
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, target)


def export_package(root, keys, output, catalogues=()):
    root, output = Path(root).resolve(), Path(output).resolve()
    if output.exists():
        raise FileExistsError(output)
    source = AssetLibrary(root)
    names = catalogue_paths(root, catalogues)
    for key in sorted(set(keys)):
        folder, meta = source.load(key)
        check_usd(folder / meta["usd"], runtime_dependencies=meta.get("runtime_dependencies", ()))
        relative = source.index()["assets"][key]["bundle"]
        shutil.copytree(folder, inside(output, relative), dirs_exist_ok=True)
        copy_dependencies(root, folder, meta, output)
        register(AssetLibrary(output), relative, meta)
    for name in names:
        target = inside(output, name)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(inside(root, name), target)
    library = AssetLibrary(output)
    index = library.index()
    index["catalogues"] = names
    write_json(library.index_path, index)
    return verify_package(output)


def catalogue_paths(root, names):
    """Validate and normalize explicitly recorded package-relative files."""
    if not isinstance(names, (list, tuple)):
        raise ValueError("Package catalogues must be a list of relative paths")
    result = set()
    for name in names:
        if not isinstance(name, str) or not name:
            raise ValueError("Package catalogues require nonempty relative paths")
        path = inside(root, name)
        if not path.is_file():
            raise FileNotFoundError(f"Missing package catalogue: {path}")
        result.add(path.relative_to(Path(root).resolve()).as_posix())
    return sorted(result)


def verify_package(package):
    package = Path(package).resolve()
    library = AssetLibrary(package)
    legacy = [name for name in CATALOGUES if (package / name).is_file()]
    catalogues = sorted(
        set(catalogue_paths(package, library.index().get("catalogues", [])))
        | set(catalogue_paths(package, legacy))
    )
    entries, resources = {}, []
    for key, record in library.index()["assets"].items():
        folder, meta = library.load(key)
        if record["bundle"] != bundle_path(meta):
            raise ValueError("Package bundle identity mismatch")
        check_usd(folder / meta["usd"], runtime_dependencies=meta.get("runtime_dependencies", ()))
        # Installation reuses this checked manifest instead of reading it again.
        entries[key] = {**record, "manifest": record["bundle"] + "/asset.json", "metadata": meta}
        resources.extend((folder / p).relative_to(package).as_posix() for p in meta["files"])
        resources.extend(
            (folder / p).resolve().relative_to(package).as_posix()
            for p in meta.get("dependencies", [])
        )
    if not entries:
        raise ValueError("Empty USD package")
    return {
        "schema": SCHEMA,
        "assets": entries,
        "resources": sorted(set(resources)),
        "catalogues": catalogues,
    }


def install_package(package, output):
    package, output = Path(package).resolve(), Path(output).resolve()
    document = verify_package(package)
    library = AssetLibrary(output)
    # Reject an alias conflict before installing any assets. Identical local
    # aliases may be reused; a different selection is never silently reported
    # as the catalogue from this package.
    reused_catalogues = []
    for name in document["catalogues"]:
        target = inside(output, name)
        if target.exists():
            if not target.is_file() or target.read_bytes() != inside(package, name).read_bytes():
                raise FileExistsError(f"Conflicting installed asset catalogue: {target}")
            reused_catalogues.append(name)
    existing_catalogues = catalogue_paths(output, library.index().get("catalogues", []))
    # Install complete bundles before a dependency can create a sibling directory.
    for key, record in document["assets"].items():
        target = inside(output, record["bundle"])
        if not target.exists():
            shutil.copytree(inside(package, record["bundle"]), target)
    for key, record in document["assets"].items():
        target = inside(output, record["bundle"])
        source_folder = inside(package, record["bundle"])
        copy_dependencies(package, source_folder, record["metadata"], output)
        target_meta = library.verify_bundle(target)
        check_usd(
            target / target_meta["usd"],
            runtime_dependencies=target_meta.get("runtime_dependencies", ()),
        )
        register(library, record["bundle"], target_meta)
    for name in document["catalogues"]:
        target = inside(output, name)
        if not target.exists():
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(inside(package, name), target)
    index = library.index()
    index["catalogues"] = sorted(set(existing_catalogues) | set(document["catalogues"]))
    write_json(library.index_path, index)
    return {
        "assets": len(document["assets"]),
        "resources": len(document["resources"]),
        "output": str(output),
        "catalogues": document["catalogues"],
        "catalogues_reused": reused_catalogues,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("export", "verify", "install"))
    parser.add_argument("--library", type=Path, default=Path("assets"))
    parser.add_argument("--package", type=Path, default=Path("assets"))
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    if args.command == "export":
        if args.output is None:
            parser.error("export requires --output")
        selected = catalogue_keys(args.library, CATALOGUES)
        document = export_package(args.library, selected, args.output, CATALOGUES)
        result = {
            "assets": len(document["assets"]),
            "unique_resources": len(document["resources"]),
            "output": str(args.output.resolve()),
        }
    elif args.command == "verify":
        document = verify_package(args.package)
        result = {
            "assets": len(document["assets"]),
            "unique_resources": len(document["resources"]),
        }
    else:
        result = install_package(args.package, args.output or Path("assets"))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
