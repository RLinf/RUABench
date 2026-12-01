"""Task language follows the current ID mapping and public episode goal."""

import re
from pathlib import Path
from random import Random
from types import SimpleNamespace

import pytest
import yaml

from rbench.task.language import task_language
from rbench.task.registry import TASK_IDS, tasks

RESOURCES = [
    Path(__file__).parents[2] / "rbench/task/config" / task_id / "language.yaml"
    for task_id in TASK_IDS
]


@pytest.mark.parametrize("path", RESOURCES, ids=lambda p: p.parent.name)
def test_language_resources_have_only_description_and_instructions(path):
    assert path.parent.name in TASK_IDS
    resource = yaml.safe_load(path.read_text())
    assert set(resource) == {"description", "instructions"}
    commands = resource["instructions"]
    assert len(commands) == len(set(commands)) == 10
    for command in commands:
        assert command.endswith(".") and command.count(".") == 1
        forbidden = ("!", "?", ";", "\n")
        assert not any(mark in command for mark in forbidden)
    for text in (*commands, resource["description"]):
        assert text.strip() and text.isascii()
        assert not re.search(r"\b\d+(?:\.\d+)?\s*(?:s|sec|seconds?|minutes?)\b", text)


def test_language_resources_cover_both_merged_task_groups():
    assert len(TASK_IDS) == 44
    assert all(path.is_file() for path in RESOURCES)


def test_paraphrases_follow_the_requested_number_without_touching_rng():
    rng = Random(7)
    before = rng.getstate()
    task = SimpleNamespace(
        task_id="C-TR-01",
        instruction="legacy",
        target_number=3,
        config={"numbered_parcels": True, "release_s": 12345},
        rng=rng,
        _mapping="SECRET_MAPPING",
        future_order="SECRET_ORDER",
    )
    assert all("3" in text for text in task_language(task).instructions)
    task.target_number = 6
    text = task_language(task)
    assert all("6" in command and "3" not in command for command in text.instructions)
    assert rng.getstate() == before
    assert not any(token in str(text) for token in ("12345", "SECRET_MAPPING", "SECRET_ORDER"))


@pytest.mark.parametrize("name", ["H-DEV-01", "D-ROLL-02", "C-MOVING-CUP-WATER"])
def test_retired_tasks_cannot_be_selected(name):
    from rbench.task.registry import task_config_path

    with pytest.raises(ValueError):
        task_config_path(name)


@pytest.mark.parametrize("task_id", ["W-U14", "C-ORDER-CARTON-LAPTOP"])
def test_order_language_requires_screen_observation_without_revealing_goods(task_id):
    task = object.__new__(tasks()[task_id])
    language = task_language(task)
    text = " ".join((*language.instructions, language.description)).lower()
    assert "order" in text and ("screen" in text or "laptop" in text)
    assert not any(
        name in text
        for name in ("apple", "pepper", "wooden toy", "spray can", "stapler", "a+b", "a+c")
    )
    if task_id == "W-U14":
        assert "order on the screen" in language.description
        assert "return cancelled items to their original boxes" in language.description
    else:
        assert "latest screen order" in language.description
        assert "return cancelled items" in language.description
        assert "closed carton" in language.description
        assert "after the order changes" not in text


@pytest.mark.parametrize(
    "task_id,config",
    [
        ("C-TR-01", {"numbered_parcels": False}),
        ("F-DEV-01", {}),
        ("D-LEAK-02", {"require_catch": True}),
        ("D-LEAK-02", {}),
        ("L-DISTILL-01", {"distillation_shutdown": False}),
        ("L-EXTRACT-01", {"initial_extracted": 0}),
        ("CONVEYOR-OXYGEN-01", {"supply_kind": "jar"}),
    ],
)
def test_other_task_configurations_keep_their_own_instruction(task_id, config):
    task = object.__new__(tasks()[task_id])
    task.config = config
    if not isinstance(getattr(type(task), "instruction", None), property):
        task.instruction = "Original behaviour"
    original = task.instruction
    assert task_language(task).instructions == (original,)
    assert task_language(task).description == original


@pytest.mark.parametrize(
    "task_id",
    [
        "BOOK-EXTRACT-01",
        "BASKET-RECOVER-01",
        "C-EXTRACT-TITRATE",
        "C-PICKLE-IRON-OXYGEN",
        "DRAWER-DISPATCH-01",
    ],
)
def test_second_group_resources_expose_ten_candidates(task_id):
    task = object.__new__(tasks()[task_id])
    task.config = {}
    assert len(task.instructions) == 10
    assert task.description


def test_faucet_task_owns_catch_vessel_compatibility():
    from rbench.task.tasks.d_leak_02 import FaucetLeakTask

    task = object.__new__(FaucetLeakTask)
    task.config = {"require_catch": False}
    assert len(task.instructions) == 10
    task.config = {"require_catch": True}
    assert task.instructions == (task.instruction,)
    assert "catch cup" in task.description


@pytest.mark.parametrize(
    "task_id,config",
    [
        ("W-U15", {}),
        ("W-U17", {}),
        ("CUP-BOUNCE-01", {}),
        ("CONVEYOR-DISTILL-01", {}),
        ("CONVEYOR-OXYGEN-01", {"supply_kind": "lamp"}),
        ("C-ORDER-CARTON-LAPTOP", {}),
    ],
)
def test_added_tasks_expose_ten_commands_and_default_instruction(task_id, config):
    task = object.__new__(tasks()[task_id])
    task.config = config
    assert len(task.instructions) == 10
    assert task.instruction == task.instructions[0]
    assert task.description


def test_lamp_instruction_never_includes_future_release_times():
    from rbench.task.tasks.conveyor_oxygen import ConveyorOxygenTask

    task = object.__new__(ConveyorOxygenTask)
    task.config = {"supply_kind": "lamp", "supply_departure_s": 12345}
    assert task._describe_instruction() == task.instructions[0]
    assert "12345" not in task.description


def test_mock_or_external_task_keeps_its_instruction():
    task = SimpleNamespace(instruction="External task")
    assert task_language(task).instructions == ("External task",)


def test_conveyor_distillation_replaces_the_parent_operating_recipe(monkeypatch):
    from rbench.task.tasks.conveyor_distill import ConveyorDistillTask, DistillationTask

    def initialize(task, config):
        task.config = config
        task.instruction = "Legacy action-start temperatures and receiver recipe"

    monkeypatch.setattr(DistillationTask, "__init__", initialize)
    task = ConveyorDistillTask({"distillation_model": "ideal_column_v1"})
    assert task.instruction == task.instructions[0]
    assert len(task.instructions) == 10
    assert "Legacy" not in task.instruction


def test_oxygen_jar_supply_keeps_its_own_instruction():
    from rbench.task.tasks.conveyor_oxygen import ConveyorOxygenTask

    task = object.__new__(ConveyorOxygenTask)
    task.config = {"supply_kind": "jar"}
    task.components = {
        "chemistry": SimpleNamespace(
            model=SimpleNamespace(
                config={
                    "required_jar_conversion_fraction": 0.6,
                    "required_sustained_reaction_s": 3,
                }
            )
        )
    }
    text = task._describe_instruction()
    assert "capped oxygen jar from the conveyor" in text
    assert "60%" in text and "3 seconds" in text
