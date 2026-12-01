"""Resolve installed scenes without starting Isaac or consuming GPU resources."""

import os
from copy import deepcopy
from dataclasses import asdict
from pathlib import Path

import pytest
from omegaconf import OmegaConf

# The configuration resolver imports camera utilities, but does not start rendering.
pytest.importorskip("cv2")

from rbench.runner import resolve_episode
from rbench.task.registry import create_task

pytestmark = pytest.mark.skipif(
    os.environ.get("RBENCH_RUN_ASSET_TESTS") != "1",
    reason="requires the separately installed RBench task assets; set RBENCH_RUN_ASSET_TESTS=1",
)

ROOT = Path(__file__).parents[2]
ROBOT_CONFIG = ROOT / "rbench/configs/robots/fr3_sharpa.yaml"


def without_robot_asset(entities):
    entities = deepcopy(entities)
    for entity in entities:
        if entity["role"] == "robot":
            entity["asset_id"] = "selected_robot"
    return entities


@pytest.mark.parametrize(
    ("task_id", "seed"),
    [("D-LEAK-02", 0), ("D-LEAK-02", 1), ("D-LEAK-02", 2), ("W-U15", 0)],
)
def test_embodiment_preserves_sampled_task_and_rng(task_id, seed):
    common = dict(scene="warehouse", seed=seed, expert=False, hdf5=False)
    panda = resolve_episode(task_id, **common)
    dexterous = resolve_episode(task_id, robot_config=ROBOT_CONFIG, **common)
    assert panda.run == dexterous.run
    assert panda.policy == dexterous.policy
    assert panda.expert == dexterous.expert

    environments = [OmegaConf.to_container(c.environment, resolve=True) for c in (panda, dexterous)]
    for environment in environments:
        # The embodiment and wrist attachment are the only permitted environmental changes.
        environment.pop("robot")
        for key in ("parent_frame", "position_m", "orientation_wxyz"):
            environment["camera"]["wrist"].pop(key)
    assert environments[0] == environments[1]

    task_configs, scenes, fields, instructions, rng_states = [], [], [], [], []
    for config in (panda, dexterous):
        raw = OmegaConf.to_container(config.runtime_task, resolve=True)
        raw["entities"] = without_robot_asset(raw["entities"])
        task_configs.append(raw)
        task = create_task(task_id, config.runtime_task)
        task.sample_episode(seed)
        scene = asdict(task.scene_spec())
        scene["entities"] = without_robot_asset(scene["entities"])
        scenes.append(scene)
        fields.append(task.state_fields())
        instructions.append(task.instruction)
        rng_states.append(task.rng.getstate())
    assert task_configs[0] == task_configs[1]  # Includes success thresholds and time settings.
    assert scenes[0] == scenes[1]  # Includes clutter, appearance, geometry and sampled poses.
    assert fields[0] == fields[1]
    assert instructions[0] == instructions[1]
    assert rng_states[0] == rng_states[1]  # Embodiment selection must not consume task randomness.


def test_task_camera_defaults_keep_main_view_but_get_correct_robot_mount(tmp_path, monkeypatch):
    import rbench.runner as runner

    camera = tmp_path / "task-camera.yaml"
    camera.write_text("vertical_fov_degrees: 47.0\nwrist:\n  parent_frame: panda_hand\n")
    original = runner.load_task_definition

    def task_with_camera(*args, **kwargs):
        definition = original(*args, **kwargs)
        definition.setdefault("defaults", {})["camera"] = str(camera)
        return definition

    monkeypatch.setattr(runner, "load_task_definition", task_with_camera)
    config = runner.resolve_episode(
        "D-LEAK-02",
        scene="warehouse",
        seed=0,
        expert=False,
        hdf5=False,
        robot_config=ROBOT_CONFIG,
    )
    assert config.environment.camera.vertical_fov_degrees == 47.0
    assert config.environment.camera.wrist.parent_frame == "fr3_link7"
