"""Exercise actual USD measurement when usd-core is installed; never fake meshes."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest
import yaml

from scripts.build_assets.prepare_track_packing import derivative, prepare, required_recipes


def test_default_contract_covers_high_and_optional_low_candidates():
    recipes = required_recipes()
    assert len(recipes) == 19
    assert all("_packing" not in str(recipe) for recipe in recipes)
    assert all("storage_box" not in str(recipe) for recipe in recipes)
    assert len({derivative(recipe) for recipe in recipes}) == 19


@pytest.fixture
def sources(tmp_path):
    pytest.importorskip("pxr.Usd", reason="Real USD asset preparation requires usd-core")
    from pxr import Usd, UsdGeom

    root = tmp_path / "assets"

    def create(name):
        relative = Path("models/objects/block/variants") / name / "v1/parameters.yaml"
        directory = root / relative.parent
        directory.mkdir(parents=True)
        stage = Usd.Stage.CreateNew(str(directory / "asset.usd"))
        model = UsdGeom.Xform.Define(stage, "/Model")
        stage.SetDefaultPrim(model.GetPrim())
        mesh = UsdGeom.Mesh.Define(stage, "/Model/visual")
        mesh.GetPointsAttr().Set([(0, 0, 0), (0.02, 0, 0), (0, 0.03, 0), (0, 0, 0.04)])
        mesh.GetFaceVertexCountsAttr().Set([3, 3, 3, 3])
        mesh.GetFaceVertexIndicesAttr().Set([0, 1, 2, 0, 1, 3, 0, 2, 3, 1, 2, 3])
        stage.GetRootLayer().Save()
        (directory / "parameters.yaml").write_text(
            yaml.safe_dump(
                {
                    "asset_id": "template/compound",
                    "parameters": {"usd_path": "asset.usd", "mass_kg": 0.1},
                }
            )
        )
        (directory / "metadata.json").write_text("{}")
        (directory / "asset.json").write_text(
            json.dumps(
                {
                    "files": ["asset.usd", "parameters.yaml", "metadata.json", "asset.json"],
                    "runtime_dependencies": [],
                }
            )
        )
        return relative

    first = create("first")

    def config(recipes=(first,)):
        ids = [f"high{i}" for i in range(5)]
        path = tmp_path / "task.yaml"
        path.write_text(
            yaml.safe_dump(
                {
                    "parameters": {"obstacle_placement": {"obstacle_ids": ids + ["low"]}},
                    "entities": [
                        {
                            "entity_id": name,
                            "asset": "../../assets/" + str(recipes[0]),
                            "asset_choices": ["../../assets/" + str(recipe) for recipe in recipes],
                        }
                        for name in ids
                    ]
                    + [{"entity_id": "low", "asset": "../../assets/" + str(recipes[0])}],
                }
            )
        )
        return path

    return root, first, create, config


def fingerprints(directory):
    return {
        path.relative_to(directory).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in directory.rglob("*")
        if path.is_file()
    }


def test_check_is_read_only_generate_missing_and_repeat_without_changes(sources):
    root, first, _, config = sources
    before = fingerprints(root)
    assert prepare(root, check=True, config=config())[0]["status"] == "missing"
    assert fingerprints(root) == before
    assert prepare(root, config=config())[0]["status"] == "generated"
    target = root / derivative(first)
    with np.load(target / "containment.npz") as data:
        assert data["vertices"].shape == (4, 3)
    installed = fingerprints(root)
    assert prepare(root, config=config())[0]["status"] == "verified"
    assert prepare(root, check=True, config=config())[0]["status"] == "verified"
    assert fingerprints(root) == installed
    assert all(installed[key] == value for key, value in before.items())


@pytest.mark.parametrize(
    "corruption", ["vertices", "reference", "parameters", "incomplete", "source_mesh"]
)
def test_corrupt_existing_bundle_is_preserved_and_blocks_other_installations(sources, corruption):
    root, first, create, config = sources
    prepare(root, config=config())
    target = root / derivative(first)
    if corruption == "vertices":
        np.savez(target / "containment.npz", vertices=np.zeros((4, 3)))
    elif corruption == "reference":
        from pxr import Sdf

        layer = Sdf.Layer.FindOrOpen(str(target / "asset.usd"))
        layer.defaultPrim = "WrongRoot"
        layer.Save()
    elif corruption == "parameters":
        (target / "parameters.yaml").write_text("parameters: {mass_kg: 999}\n")
    elif corruption == "incomplete":
        (target / "metadata.json").unlink()
    else:
        from pxr import Usd, UsdGeom

        stage = Usd.Stage.Open(str(root / first.parent / "asset.usd"))
        UsdGeom.Mesh(stage.GetPrimAtPath("/Model/visual")).GetPointsAttr().Set(
            [(0, 0, 0), (0.02, 0, 0), (0, 0.03, 0), (0, 0, 0.08)]
        )
        stage.GetRootLayer().Save()
    second = create("second")
    before = fingerprints(root)
    with pytest.raises(ValueError):
        prepare(root, config=config((first, second)))
    assert fingerprints(root) == before
    assert not (root / derivative(second)).exists()


def test_missing_source_dependency_is_explicit_and_installs_nothing(sources):
    from pxr import Sdf

    root, first, create, config = sources
    second = create("second")
    layer = Sdf.Layer.FindOrOpen(str(root / second.parent / "asset.usd"))
    layer.subLayerPaths = ["missing_mesh.usda"]
    layer.Save()
    before = fingerprints(root)
    with pytest.raises(FileNotFoundError, match="missing_mesh.usda"):
        prepare(root, config=config((first, second)))
    assert fingerprints(root) == before
    assert not (root / derivative(first)).exists()


def test_published_builder_module_rename_preserves_existing_package(sources):
    root, first, _, config = sources
    prepare(root, config=config())
    manifest = root / derivative(first) / "asset.json"
    data = json.loads(manifest.read_text())
    data["provenance"]["builder"] = "scripts.prepare.build_track_packing_geometry"
    manifest.write_text(json.dumps(data))
    before = fingerprints(root)
    assert prepare(root, check=True, config=config())[0]["status"] == "verified"
    assert fingerprints(root) == before
