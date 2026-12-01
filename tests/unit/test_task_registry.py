"""Public task numbers select the reviewed basic and composite task identities."""

import json

import pytest

from rbench import cli
from rbench.task.registry import (
    TASK_CATALOGUE,
    TASK_IDS,
    TASK_NUMBERS,
    public_task_id,
    resolve_task_id,
    task_config_path,
    tasks,
)

BASIC_TASK_IDS = (
    "C-TR-01",
    "C-TR-02",
    "W-U15",
    "W-U17",
    "W-U12",
    "F-DEV-01",
    "D-LEAK-02",
    "L-DISTILL-01",
    "W-U01",
    "W-U02",
    "W-U03",
    "W-U07",
    "W-U08",
    "W-U14",
    "L-TITRATE-01",
    "L-EXTRACT-01",
    "BOOK-EXTRACT-01",
    "BASKET-RECOVER-01",
    "COLD-RETRIEVE-01",
    "CARTON-SHIP-01",
    "LID-PROP-01",
    "WORD-ASSEMBLY-01",
    "WIND-SHIELD-01",
    "BALL-REFLECT-01",
    "TRACK-CLEAR-01",
    "CUP-SEARCH-01",
    "PANCAKE-FLIP-01",
    "R-FOAM-01",
    "R-PICKLE-01",
    "R-ELECTRORECOVERY-01",
    "R-IRON-OXYGEN-01",
    "L-CARBONATE-01",
)
COMPOSITE_TASKS = (
    (36, "TRACK-PACK-01"),
    (37, "CUP-BOUNCE-01"),
    (38, "CONVEYOR-DISTILL-01"),
    (39, "CONVEYOR-OXYGEN-01"),
    (40, "C-ORDER-CARTON-LAPTOP"),
    (41, "C-BOWL-SETS"),
    (43, "C-EXTRACT-TITRATE"),
    (44, "C-PICKLE-IRON-OXYGEN"),
    (45, "DRAWER-DISPATCH-01"),
    (46, "W-CUP-RESCUE-01"),
    (47, "L-COLD-CRYSTALLIZE-01"),
    (48, "C-STEAK-SERVICE"),
)
COMPOSITE_TASK_IDS = tuple(task_id for _, task_id in COMPOSITE_TASKS)


def test_catalogue_registers_exactly_the_reviewed_tasks():
    assert TASK_IDS == BASIC_TASK_IDS + COMPOSITE_TASK_IDS
    assert len({row["number"] for row in TASK_CATALOGUE}) == len(TASK_CATALOGUE)


@pytest.mark.parametrize("number,task_id", tuple(enumerate(BASIC_TASK_IDS, 1)))
def test_basic_task_numbers_select_the_expected_identity(number, task_id):
    assert TASK_NUMBERS[task_id] == number
    assert public_task_id(task_id) == f"task {number:02d}"
    for alias in (
        str(number),
        f"{number:02d}",
        f"task {number}",
        f"task {number:02d}",
        f"task-{number:02d}",
        f"TASK_{number:02d}",
        task_id,
    ):
        assert resolve_task_id(alias) == task_id
        assert task_config_path(alias).parent.name == task_id


@pytest.mark.parametrize("number,task_id", COMPOSITE_TASKS)
def test_composite_task_numbers_are_preserved(number, task_id):
    assert TASK_NUMBERS[task_id] == number
    assert resolve_task_id(f"task {number}") == task_id
    assert public_task_id(task_id) == f"task {number}"


@pytest.mark.parametrize("number", (0, 33, 34, 35, 42, 49))
def test_unassigned_numbers_do_not_select_another_task(number):
    with pytest.raises(ValueError, match="Unknown task number"):
        resolve_task_id(f"{number:02d}")


@pytest.mark.parametrize("task_id", ("H-DEV-01", "D-ROLL-02", "C-MOVING-CUP-WATER"))
def test_retired_task_ids_remain_unregistered(task_id):
    assert task_id not in TASK_IDS
    with pytest.raises(ValueError, match="Unknown task"):
        task_config_path(task_id)


def test_cli_lists_padded_numbers_with_stable_ids(capsys, monkeypatch):
    monkeypatch.setattr(cli, "task_instruction", lambda task_id, task_type: task_id)

    assert cli.main(["list", "--json"]) == 0

    rows = json.loads(capsys.readouterr().out)
    assert [(row["task_id"], row["config_id"]) for row in rows] == [
        (f"task {number:02d}", task_id)
        for number, task_id in (
            *enumerate(BASIC_TASK_IDS, 1),
            *COMPOSITE_TASKS,
        )
    ]
    assert set(tasks()) == set(BASIC_TASK_IDS + COMPOSITE_TASK_IDS)
