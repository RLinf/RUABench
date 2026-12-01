"""Check or CPU-rebuild the current275 using only portable source references.

Default is read-only verification. --rebuild authors all intermediate versions
inside a private temporary library, compares current runtime payloads, and deletes
that library. --baseline limits this to one representative of each family.
--publish-missing additionally publishes only absent final versions atomically;
it never overwrites any existing bundle or registers historical versions.
No old burette bundles, output-directory series, or obsolete layout are inputs.
"""

import argparse
import hashlib
import itertools
import json
import shutil
import tempfile
from contextlib import contextmanager
from pathlib import Path

from pxr import Sdf

from rbench.env.scene.assets import AssetLibrary
from scripts.build_assets import burette_assets as apparatus
from scripts.build_assets import burette_drop_assets as drops
from scripts.build_assets import burette_optics as optics
from scripts.build_assets import burette_package as portable
from scripts.build_assets import electrorecovery_series_common as surfaces
from scripts.build_assets import mixing_assets as mixing
from scripts.build_assets.package import write_json

ROOT = Path(__file__).resolve().parents[2]
LIBRARY = ROOT / "assets"


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def records():
    result = []
    for entity, family, category, designs, textures, colors, version in (
        (
            "burette",
            "burette_fixture",
            "containers",
            apparatus.FIXTURE_DESIGNS,
            tuple(apparatus.TEXTURES),
            tuple(apparatus.COLORS),
            7,
        ),
        (
            "valve",
            "burette_stopcock",
            "mechanisms",
            apparatus.VALVE_DESIGNS,
            tuple(apparatus.TEXTURES),
            tuple(apparatus.COLORS),
            2,
        ),
        (
            "receiver",
            "pipetting_beaker",
            "containers",
            apparatus.RECEIVER_DESIGNS,
            ("clear",),
            apparatus.RECEIVER_COLORS,
            4,
        ),
    ):
        for design, texture, color in itertools.product(designs, textures, colors):
            variant = (
                f"200ml_{design}_clear_{color}"
                if entity == "receiver"
                else f"{design}_{texture}_{color}"
            )
            asset_id = f"{family}_{variant}"
            result.append(
                dict(
                    entity=entity,
                    family=family,
                    category=category,
                    design=design,
                    texture=texture,
                    color=color,
                    version=version,
                    asset=f"{asset_id}@{version}",
                    bundle=f"models/{category}/{family}/variants/{variant}/v{version}",
                )
            )
    assert len(result) == 275
    return result


def required_references():
    """Immutable upstream inputs; all older task55 model versions are excluded."""
    files = {ROOT / "LICENSE"}
    for design, color in itertools.product(apparatus.RECEIVER_DESIGNS, apparatus.RECEIVER_COLORS):
        folder = (
            LIBRARY / f"models/containers/pipetting_beaker/variants/200ml_{design}_clear_{color}/v1"
        )
        manifest = AssetLibrary.verify_bundle(folder)
        files.update(p for p in folder.iterdir() if p.is_file())
        files.update((folder / n).resolve() for n in manifest.get("dependencies", []))
    files.update(
        p
        for p in (LIBRARY / "models/containers/laboratory_beaker/designs").iterdir()
        if p.is_file()
    )
    files.update(
        p for p in (LIBRARY / "shared/electrorecovery_surfaces/v1").iterdir() if p.is_file()
    )
    files.update(
        (LIBRARY / "shared/materials" / n)
        for n in ("electrorecovery_optics.mdl", "titration_solution.mdl")
    )
    for path in files:
        if not path.is_relative_to(ROOT) or not path.is_file():
            raise FileNotFoundError(path)
    return sorted(files)


@contextmanager
def private_bindings(root):
    """Reuse the original authors, with their path globals scoped to scratch."""
    library = root / "assets"
    replacements = {
        apparatus: dict(
            ROOT=root, LIBRARY=library, REFERENCE=library / "shared/burette_reference/v1"
        ),
        mixing: dict(ROOT=root),
        surfaces: dict(
            ROOT=root,
            REPO=root,
            SURFACES=library / "shared/electrorecovery_surfaces/v1",
            OPTICS=library / "shared/materials/electrorecovery_optics.mdl",
        ),
        optics: dict(ROOT=root, LIBRARY=library, MATERIALS=library / "shared/burette_materials/v1"),
        portable: dict(
            ROOT=root, LIBRARY=library, PROVENANCE=library / "shared/burette_provenance/v1"
        ),
        drops: dict(
            LIBRARY=library,
            MATERIALS=library / "shared/burette_materials/v2",
            SOLID_MATERIALS=library / "shared/burette_materials/v3",
            CONTRAST_MATERIALS=library / "shared/burette_materials/v4",
        ),
    }
    before = {
        (module, name): getattr(module, name)
        for module, fields in replacements.items()
        for name in fields
    }
    try:
        for module, fields in replacements.items():
            for name, value in fields.items():
                setattr(module, name, value)
        yield library
    finally:
        for (module, name), value in before.items():
            setattr(module, name, value)


def source_record(record, folder, version):
    manifest = AssetLibrary.verify_bundle(folder)
    return {
        **record,
        "asset": f"{manifest['asset_id']}@{version}",
        "version": version,
        "bundle": folder.relative_to(apparatus.LIBRARY).as_posix(),
    }


def rebuild(record, legal):
    if record["entity"] == "receiver":
        apparatus.make_receiver(record["design"], record["color"])
        _, source = optics.receiver_candidate(record["design"], record["color"])
        updated, _ = portable.make_version(source_record(record, source, 3), legal)
    else:
        source = apparatus.make_bundle(
            record["family"], record["design"], record["texture"], record["color"]
        )
        version = 1
        if record["entity"] == "burette":
            _, source = optics.fixture_candidate(
                record["design"], record["texture"], record["color"]
            )
            version = 2
        updated, _ = portable.make_version(source_record(record, source, version), legal)
        if record["entity"] == "burette":
            final, _, _ = drops.author_final(updated, 7)
            return final
    return apparatus.LIBRARY / updated["bundle"]


def validate_current(folder, record):
    manifest = AssetLibrary.verify_bundle(folder)
    assert f"{manifest['asset_id']}@{manifest['version']}" == record["asset"]
    assert manifest["license"] == (
        "CC-BY-NC-4.0 AND Apache-2.0" if record["entity"] == "receiver" else "Apache-2.0"
    )
    if record["entity"] == "burette":
        drops.validate_target(folder, 7)
    return manifest


def compare(reference, candidate):
    # USDC history may affect bytes without altering the authored scene. Both
    # exact bytes and complete canonical layer semantics are reported.
    exact = {
        name: sha(reference / name) == sha(candidate / name)
        for name in ("asset.usd", "parameters.yaml")
    }
    semantic = (
        Sdf.Layer.FindOrOpen(str(reference / "asset.usd")).ExportToString()
        == Sdf.Layer.FindOrOpen(str(candidate / "asset.usd")).ExportToString()
    )
    assert exact["parameters.yaml"] and semantic, (reference, candidate, exact)
    a, b = [json.loads((folder / "asset.json").read_text()) for folder in (reference, candidate)]
    resources_a = {n: sha((reference / n).resolve()) for n in a.get("dependencies", [])}
    resources_b = {n: sha((candidate / n).resolve()) for n in b.get("dependencies", [])}
    assert resources_a == resources_b, set(resources_a) ^ set(resources_b)
    return dict(
        byte_exact=exact,
        complete_USD_layer_semantics_exact=semantic,
        all_runtime_and_legal_dependency_bytes_exact=True,
        usd_sha256=sha(candidate / "asset.usd"),
        parameters_sha256=sha(candidate / "parameters.yaml"),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--rebuild", action="store_true")
    parser.add_argument("--baseline", action="store_true")
    parser.add_argument("--publish-missing", action="store_true")
    args = parser.parse_args()
    if args.publish_missing and not args.rebuild:
        parser.error("--publish-missing requires --rebuild")
    selected = records()
    if args.baseline:
        selected = [
            next(r for r in selected if r["entity"] == entity and r["color"] == color)
            for entity, color in (("burette", "ivory"), ("valve", "navy"), ("receiver", "white"))
        ]
    references = required_references()
    protected = set(references)
    for r in selected:
        folder = LIBRARY / r["bundle"]
        if folder.exists():
            manifest = validate_current(folder, r)
            protected.update(p for p in folder.iterdir() if p.is_file())
            protected.update((folder / n).resolve() for n in manifest.get("dependencies", []))
        elif not args.publish_missing:
            raise FileNotFoundError(folder)
    before = {str(p): sha(p) for p in protected}
    report = dict(
        status="current_only_structure_verified",
        selected=len(selected),
        old_burette_model_inputs=0,
        private_intermediates_published=0,
        GPU_started=False,
        registry_catalog_modified=False,
        authoring_references=[
            dict(path=p.relative_to(ROOT).as_posix(), sha256=sha(p)) for p in references
        ],
        records=[],
    )
    args.output.mkdir(parents=True, exist_ok=True)
    if args.rebuild:
        with tempfile.TemporaryDirectory(prefix="rbench-burette-current-") as temporary:
            scratch = Path(temporary)
            for p in references:
                target = scratch / p.relative_to(ROOT)
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(p, target)
            with private_bindings(scratch) as library:
                optics.write_materials()
                drops.resources()
                drops.write_water_material()
                drops.write_contrast_material()
                legal = portable.provenance_files()
                for index, r in enumerate(selected):
                    candidate = rebuild(r, legal)
                    validate_current(candidate, r)
                    reference = LIBRARY / r["bundle"]
                    row = dict(asset=r["asset"], bundle=r["bundle"])
                    if reference.exists():
                        row.update(
                            compare(reference, candidate), action="verified_existing_unchanged"
                        )
                    else:
                        reference.parent.mkdir(parents=True, exist_ok=True)
                        staging = Path(
                            tempfile.mkdtemp(prefix=".current-final-", dir=reference.parent)
                        )
                        try:
                            shutil.copytree(candidate, staging, dirs_exist_ok=True)
                            # Publish supporting shared resources first, refusing
                            # any conflict. No other model versions are copied.
                            manifest = AssetLibrary.verify_bundle(candidate)
                            for n in manifest.get("dependencies", []):
                                resource = (candidate / n).resolve()
                                relative = resource.relative_to(library)
                                portable.immutable_write(LIBRARY / relative, resource.read_bytes())
                            AssetLibrary.verify_bundle(staging)
                            assert sha(staging / "asset.usd") == sha(candidate / "asset.usd")
                            assert sha(staging / "parameters.yaml") == sha(
                                candidate / "parameters.yaml"
                            )
                            if reference.exists():
                                raise FileExistsError(reference)
                            staging.rename(reference)
                        finally:
                            if staging.exists():
                                shutil.rmtree(staging)
                        row["action"] = "atomically_published_missing_final_only"
                    report["records"].append(row)
                    write_json(args.output / "progress.json", report)
                    print(f"VERIFIED {index + 1}/{len(selected)} {r['asset']}", flush=True)
            for r in selected:
                validate_current(LIBRARY / r["bundle"], r)
            report["status"] = "PASS_private_current_only_rebuild"
    assert all(sha(Path(p)) == value for p, value in before.items())
    report.update(
        existing_assets_and_references_unchanged=True, private_temporary_library_removed=True
    )
    write_json(args.output / "current-series-audit.json", report)
    print(report["status"], flush=True)


if __name__ == "__main__":
    main()
