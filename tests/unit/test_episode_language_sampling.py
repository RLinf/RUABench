import random
from random import Random
from types import SimpleNamespace

import pytest

from rbench.task.language import (
    episode_instruction,
    sample_episode_language,
    task_language,
)
from rbench.task.registry import TASK_IDS, tasks


@pytest.mark.parametrize("task_id", TASK_IDS)
def test_each_resource_samples_reproducibly_and_reaches_all_candidates(task_id):
    task = SimpleNamespace(task_id=task_id, instruction="legacy", target_number=3)
    indices = set()
    for seed in range(256):
        first = sample_episode_language(task, seed)
        assert first.index == Random(seed).randrange(len(first.language.instructions))
        assert first == sample_episode_language(task, seed)
        assert episode_instruction(task) == first.language.instructions[first.index]
        indices.add(first.index)
    assert indices == set(range(10))


def test_language_sampling_leaves_scene_and_global_rng_untouched():
    scene = Random(45)
    task = SimpleNamespace(task_id="C-TR-01", instruction="legacy", target_number=6, rng=scene)
    scene_before, global_before = scene.getstate(), random.getstate()
    sample_episode_language(task, 45)
    assert scene.getstate() == scene_before
    assert random.getstate() == global_before
    assert scene.random() == Random(45).random()


def test_episode_freezes_rendered_goal_until_explicitly_resampled():
    task = SimpleNamespace(task_id="C-TR-01", instruction="legacy", target_number=3)
    selected = sample_episode_language(task, 12)
    task.target_number = 6
    task.instruction = "changed legacy text"
    for _ in range(10):
        assert episode_instruction(task) == selected.instruction
        assert task_language(task) == selected.language
    assert "3" in episode_instruction(task)
    next_episode = sample_episode_language(task, 12)
    assert next_episode.index == selected.index
    assert "6" in next_episode.instruction and "{target_number}" not in next_episode.instruction


@pytest.mark.parametrize("task_id,enabled", [("EXTERNAL", True), ("W-U03", False)])
def test_uncovered_and_incompatible_configurations_preserve_legacy(task_id, enabled):
    task = SimpleNamespace(
        task_id=task_id, instruction="Original variant goal", _language_enabled=enabled
    )
    choice = sample_episode_language(task, 9)
    assert choice.index == 0
    assert episode_instruction(task) == "Original variant goal"
    assert task_language(task).instructions == ("Original variant goal",)


def test_scene_draw_count_and_sampling_order_do_not_change_language():
    tasks = [
        SimpleNamespace(task_id="W-U03", instruction="legacy", rng=Random(1)) for _ in range(2)
    ]
    for _ in range(100):
        tasks[0].rng.random()
    assert sample_episode_language(tasks[0], 3) == sample_episode_language(tasks[1], 3)
    other = SimpleNamespace(task_id="C-TR-01", instruction="legacy", target_number=3)
    sample_episode_language(other, 8)
    assert sample_episode_language(tasks[1], 3) == sample_episode_language(tasks[0], 3)


def test_selection_uses_the_episode_seed_directly():
    for seed in range(30):
        expected = Random(seed).randrange(10)
        for task_id in ["W-U03", "C-TR-01"]:
            task = SimpleNamespace(task_id=task_id, instruction="legacy", target_number=3)
            selected = sample_episode_language(task, seed)
            assert selected.index == expected
            assert task.instruction == selected.instruction


@pytest.mark.parametrize("task_id", TASK_IDS)
def test_each_registered_task_exposes_one_consistent_selected_instruction(task_id):
    task_type = tasks()[task_id]
    if task_id == "D-LEAK-02":
        from rbench.task.tasks.d_leak_02 import FaucetLeakTask

        task_type = FaucetLeakTask
    elif task_id == "L-DISTILL-01":
        from rbench.task.tasks.distillation_shutdown import DistillationShutdownTask

        task_type = DistillationShutdownTask
    task = object.__new__(task_type)
    task.config = {
        "numbered_parcels": True,
        "require_catch": False,
        "water_dispenser": {},
        "initial_extracted": 0.95,
        "supply_kind": "lamp",
        "distillation_shutdown": True,
    }
    task.target_number = 4
    if not isinstance(getattr(type(task), "instruction", None), property):
        task.instruction = "before reset"
    choice = sample_episode_language(task, 19)
    assert len(choice.language.instructions) == 10
    assert task.instruction == episode_instruction(task) == choice.instruction
    assert task.description == task_language(task).description == choice.language.description
    assert "{target_number}" not in choice.instruction
