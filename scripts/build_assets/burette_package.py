"""Version task-55 attribution/packaging metadata without changing live payloads.

USD, native parameters and every original runtime dependency remain byte-exact.
The selected input series is read-only. Emit a separate series/equivalence report
and retain all older bundles. This does not create native or human acceptance.
"""

import hashlib
import json
import os
import shutil
import tempfile
from pathlib import Path

from rbench.env.scene.assets import AssetLibrary
from scripts.build_assets.package import refresh_dependencies, write_json

ROOT = Path(__file__).resolve().parents[2]
LIBRARY = ROOT / "assets"
PROVENANCE = LIBRARY / "shared/burette_provenance/v1"
VERSIONS = {"burette": (2, 3), "valve": (1, 2), "receiver": (3, 4)}


def read(path):
    return json.loads(path.read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def immutable_write(path, contents):
    if path.exists():
        if path.read_bytes() != contents:
            raise FileExistsError(f"Immutable provenance differs: {path}")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(contents)


def provenance_files():
    source = LIBRARY / "models/containers/laboratory_beaker/designs"
    copies = {
        "LICENSE.Apache-2.0": ROOT / "LICENSE",
        "source.json": source / "source.json",
        "DATA_LICENSE.txt": source / "DATA_LICENSE.txt",
        "ATTRIBUTION.txt": source / "ATTRIBUTION.txt",
        "burette-materials-source.json": LIBRARY / "shared/burette_materials/v1/source.json",
        "electrorecovery-surfaces-source.json": LIBRARY
        / "shared/electrorecovery_surfaces/v1/source.json",
    }
    for name, path in copies.items():
        immutable_write(PROVENANCE / name, path.read_bytes())
    declaration = {
        "license": "Apache-2.0",
        "source": "Original parametric apparatus and procedural surfaces by RBench contributors.",
        "authoring_scripts": [
            "scripts/build_assets/burette_assets.py",
            "scripts/build_assets/burette_optics.py",
        ],
        "packaging_script": "scripts/build_assets/burette_package.py",
        "receiver_geometry": "LabUtopia extracted beaker mesh; source.json, DATA_LICENSE.txt and ATTRIBUTION.txt preserve the pinned upstream attribution and data-license notice.",
        "scope": "Portable provenance only. No geometry, physics, actuation, process display or appearance payload is changed.",
    }
    immutable_write(
        PROVENANCE / "apparatus-source.json", (json.dumps(declaration, indent=2) + "\n").encode()
    )
    notice = (
        "RBench fixed-burette apparatus and authored modifications: Apache-2.0; see LICENSE.Apache-2.0.\n"
        "Source-derived receiving-beaker mesh: CC-BY-NC-4.0; see the unchanged upstream source.json, DATA_LICENSE.txt and ATTRIBUTION.txt.\n"
        "The upstream data license is not replaced by the code/material license.\n"
        "This provenance-only version retains the original USD, parameters and rendering dependencies. Native/human acceptance is recorded separately.\n"
    )
    immutable_write(PROVENANCE / "NOTICE.txt", notice.encode())
    return sorted(PROVENANCE.iterdir())


def make_version(record, legal_files):
    source = LIBRARY / record["bundle"]
    old = AssetLibrary.verify_bundle(source)
    before_version, next_version = VERSIONS[record["entity"]]
    assert old["version"] == record["version"] == before_version
    target = source.with_name(f"v{next_version}")
    if target.exists():
        raise FileExistsError(f"Refuse to overwrite an existing asset version: {target}")
    payload = {name: sha(source / name) for name in ("asset.usd", "parameters.yaml")}
    dependencies = {
        (source / relative).resolve(): sha((source / relative).resolve())
        for relative in old.get("dependencies", [])
    }
    staging = Path(tempfile.mkdtemp(prefix=".portable-", dir=target.parent))
    try:
        shutil.copytree(source, staging, dirs_exist_ok=True)
        manifest = read(staging / "asset.json")

        def relative(path):
            return os.path.relpath(path, staging).replace("\\", "/")

        manifest.update(
            version=next_version,
            author_script="scripts/build_assets/burette_package.py",
            source=relative(
                PROVENANCE
                / ("source.json" if record["entity"] == "receiver" else "apparatus-source.json")
            ),
            license_file=relative(
                PROVENANCE
                / ("DATA_LICENSE.txt" if record["entity"] == "receiver" else "LICENSE.Apache-2.0")
            ),
            license_files=[relative(PROVENANCE / "LICENSE.Apache-2.0")],
            attribution=relative(PROVENANCE / "NOTICE.txt"),
            provenance_dependencies=[relative(path) for path in legal_files],
            modification="Portable source/license/attribution dependencies only; original USD, parameters and all runtime resource bytes retained. No new native or human acceptance.",
            acceptance={
                "collision_overlay": "not_checked",
                "functions": "not_checked",
                "robot_video": "not_checked",
            },
        )
        if record["entity"] == "receiver":
            manifest["license_files"].append(relative(PROVENANCE / "DATA_LICENSE.txt"))
            manifest["attribution"] = relative(PROVENANCE / "ATTRIBUTION.txt")
        write_json(staging / "asset.json", manifest)
        metadata = read(staging / "metadata.json")
        metadata["portability_revision"] = {
            "source_asset": record["asset"],
            "scope": "Source/license dependency metadata only; USD, parameters and original material/layer/texture bytes are identical. Existing physical evidence may be associated only through the separate exact-payload mapping; human acceptance remains not_checked.",
        }
        metadata["acceptance"] = {
            "geometry": "not_checked",
            "functions": "not_checked",
            "robot": "not_checked",
        }
        write_json(staging / "metadata.json", metadata)
        refresh_dependencies(staging / "asset.json")
        manifest = read(staging / "asset.json")
        # Retain every pre-existing declared runtime resource as well as the USD
        # scan and explicit legal dependencies. Future refreshes retain the legal
        # set through package.refresh_dependencies' provenance_dependencies rule.
        manifest["dependencies"] = sorted(
            set(manifest["dependencies"]) | {relative(path) for path in dependencies}
        )
        write_json(staging / "asset.json", manifest)
        AssetLibrary.verify_bundle(staging)
        assert all(sha(staging / name) == digest for name, digest in payload.items())
        assert all(
            path.is_relative_to(LIBRARY) and sha(path) == digest
            for path, digest in dependencies.items()
        )
        staging.rename(target)
    finally:
        if staging.exists():
            shutil.rmtree(staging)
    new = read(target / "asset.json")
    updated = {
        **record,
        "version": next_version,
        "asset": f"{new['asset_id']}@{next_version}",
        "bundle": target.relative_to(LIBRARY).as_posix(),
        "parameters": (target / "parameters.yaml").relative_to(LIBRARY).as_posix(),
    }
    equivalence = {
        "old_asset": record["asset"],
        "new_asset": updated["asset"],
        "old_bundle": record["bundle"],
        "new_bundle": updated["bundle"],
        "payload_sha256": payload,
        "original_runtime_dependency_sha256": {
            path.relative_to(LIBRARY).as_posix(): digest for path, digest in dependencies.items()
        },
        "USD_identical": True,
        "parameters_identical": True,
        "original_runtime_dependencies_identical": True,
        "metadata_only": True,
        "human_acceptance": "not_checked",
    }
    return updated, equivalence
