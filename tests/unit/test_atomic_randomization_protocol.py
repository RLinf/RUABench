from pathlib import Path

import pytest

from rbench.task.registry import TASK_CATALOGUE, task_config_path
from rbench.task.shared.configuration import read_task_layers
from rbench.utils.config import merge, read_document

ATOMIC_TASKS = [entry for entry in TASK_CATALOGUE if entry["number"] <= 32]


def _read_definition(path: Path, variant: str | None = None) -> dict:
    # Use the runner's layer merge rules without expanding external asset recipes.
    definition = {}
    for _, layer in read_task_layers(path, variant=variant):
        if layer.get("distractors", {}).get("enabled") is False:
            definition.pop("distractors", None)
        definition = merge(definition, layer, atomic_keys={"asset"})
    return definition


def _assert_fixed_lighting(definition: dict, label: str) -> None:
    lighting = definition.get("lighting", {})
    if lighting.get("enabled"):
        assert lighting.get("intensity_scale") == [1.0, 1.0], label
    randomization = definition.get("randomization", {})
    if "light_scale_range" in randomization:
        assert randomization["light_scale_range"] == [1.0, 1.0], label
    rendering = definition.get("overrides", {}).get("rendering", {})
    assert "hdr" not in rendering and "fill_lights" not in rendering, label
    background = rendering.get("background", {})
    assert set(background) <= {"random"}, label
    assert background.get("random") is not True, label


def _has_native_distractors(task_id: str, definition: dict) -> bool:
    parameters = definition.get("parameters", {})
    entities = {entity["entity_id"]: entity for entity in definition.get("entities", [])}
    if task_id in {"W-U07", "W-U12", "LID-PROP-01", "WIND-SHIELD-01"}:
        # These task samplers consume the declared pool of movable desk objects.
        return any(
            name.startswith("clutter_") and entity.get("asset") for name, entity in entities.items()
        )
    if task_id in {"W-U03", "W-U08"}:
        return (
            bool(parameters.get("clutter_assets")) and min(parameters.get("clutter_count", [0])) > 0
        )
    if task_id == "BOOK-EXTRACT-01":
        ids = parameters.get("distractor_ids", [])
        return (
            bool(ids)
            and set(ids) <= entities.keys()
            and min(parameters.get("distractor_count_range", [0])) > 0
        )
    if task_id in {"BASKET-RECOVER-01", "COLD-RETRIEVE-01"}:
        return min(parameters.get("decoy_layout", {}).get("item_count", [0])) > 0 and any(
            name.startswith("decoy_item") for name in entities
        )
    if task_id == "WORD-ASSEMBLY-01":
        return parameters.get("distractor_count", 0) > 0
    if task_id == "TRACK-CLEAR-01":
        ids = parameters.get("obstacle_placement", {}).get("obstacle_ids", [])
        return bool(ids) and set(ids) <= entities.keys()
    if task_id == "W-U15":
        # Four tiles compete for the three winning slots.
        tiles = {"part0", "part1", "part2", "part3"}
        return tiles <= entities.keys() and tiles <= definition.get("asset_pool", {}).keys()
    if task_id == "W-U17":
        # The native box sampler shuffles these two decoys among the target boxes.
        return {"empty_prototype", "solid_prototype"} <= entities.keys()
    return False


def test_atomic_catalogue_coverage():
    assert sorted(entry["number"] for entry in ATOMIC_TASKS) == list(range(1, 33))
    assert len({entry["task_id"] for entry in ATOMIC_TASKS}) == 32


@pytest.mark.parametrize("task_id", [entry["task_id"] for entry in TASK_CATALOGUE])
def test_fixed_lighting_in_task_profiles(task_id):
    path = task_config_path(task_id)
    for source in (path, *sorted(path.parent.glob("task_*.yaml"))):
        document = read_document(source)
        if "task_id" not in document:
            variant = source.stem.removeprefix("task_")
            _assert_fixed_lighting(_read_definition(path, variant), str(source))
            continue
        _assert_fixed_lighting(_read_definition(source), str(source))
        for variant in document.get("variants", {}):
            _assert_fixed_lighting(_read_definition(source, variant), f"{source}:{variant}")


@pytest.mark.parametrize("task_id", [entry["task_id"] for entry in ATOMIC_TASKS])
def test_atomic_randomization_protocol(task_id):
    path = task_config_path(task_id)
    default = _read_definition(path)
    assert default["task_id"] == task_id
    assert default.get("distractors", {}).get("enabled") is True or _has_native_distractors(
        task_id, default
    ), f"{task_id} has no default distractors"

    if "random" in read_document(path).get("variants", {}):
        random = _read_definition(path, variant="random")
        assert random["task_id"] == task_id
        if task_id == "C-TR-02":
            assert default["randomization"]["pickup_jitter_m"] == [0, 0]
            assert random["randomization"]["pickup_jitter_m"] == [0.006, 0.015]
            random["randomization"]["pickup_jitter_m"] = [0, 0]
        assert random == default, f"{task_id} random diverges from default"


def test_carbonate_randomized_v1_aliases_randomized_default():
    path = task_config_path("L-CARBONATE-01")
    default = _read_definition(path)
    assert default["parameters"]["core_randomization"]
    assert {"baseline", "rounded"} <= default["asset_pool"]["combinations"].keys()
    assert _read_definition(path, variant="randomized_v1") == default
