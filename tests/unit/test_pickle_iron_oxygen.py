"""Task 44 scoring boundaries and seeded scene/physical exposure contracts."""

from pathlib import Path
from random import Random
from types import SimpleNamespace

import numpy as np
import pytest
from omegaconf import OmegaConf

from rbench.env.scene.assets import expand_entity
from rbench.env.scene.scene_manager import sample_appearance
from rbench.experts.movement import Movement
from rbench.runner import load_task_definition
from rbench.task.base import TaskStatus
from rbench.task.shared.background_clutter import _main_view_projection, bounds_after, entity_bounds
from rbench.task.shared.configuration import select_combination
from rbench.task.tasks.pickle_iron_oxygen import Task
from rbench.task.tasks.pickle_iron_oxygen_process import (
    FULL_WETTING,
    NO_WETTING,
    PickleIronOxygenProcess,
)
from rbench.task.tasks.pickle_iron_oxygen_visuals import rotation
from rbench.utils.config import read_document

TASK_PATH = (
    Path(__file__).resolve().parents[2] / "rbench/task/config/C-PICKLE-IRON-OXYGEN/task.yaml"
)


@pytest.fixture
def scorer():
    task = object.__new__(Task)
    task.config = OmegaConf.create(
        {
            "preparation_requires_rinse": False,
            "timeout_s": 360,
            "required_dwell_s": 0.3,
            "drawer_ids": ["lower", "upper"],
        }
    )
    # Chemistry boundary cases begin after a valid extraction. Source-history
    # counterexamples below exercise the production geometry separately.
    task._retrieval = dict.fromkeys(("source_supported", "source_accessible", "extracted"), True)
    task._score_status = TaskStatus.RUNNING
    task._support_windows = {}
    task._stable_handoffs = {}
    task._subtask_completed_at = {}
    task._subtask_conditions = dict.fromkeys(Task.subtask_names, False)
    task._prepared_flame_energy_j = 0.0
    task._drawer_bounds = {}
    task.model = PickleIronOxygenProcess()
    task.latest = task.model.observe(include_segments=False)
    task.flags = {
        "in_jar": False,
        "in_flame": False,
        "lid_open": False,
        "acid_wetted_fraction": 0.0,
    }
    task._prepared = task._overall_success = task._acid_severed = False
    task._qualified_jar_iron_g = task._qualified_sustained_s = task._last_jar_iron_g = 0.0
    return task


def prepare(task, rust=0.05):
    task.latest["old_rust_remaining_fraction"] = rust
    task._update_success(0.01)


def burn(task, mass=0.15, duration=5.0):
    task.flags["in_jar"] = True
    task.latest.update(jar_reacted_iron_g=mass, sustained_reaction_s=duration)
    task._update_success(duration)


def state(now=1.0, height=1.0):
    return {"sim_time_s": now, "entities": {"fixture": {"position": [0, 0, height]}}}


@pytest.mark.parametrize(
    "rust,mass,duration,success",
    [
        (0.05, 0.15, 5.0, True),
        (0.050001, 0.15, 5.0, False),
        (0.05, 0.149999, 5.0, False),
        (0.05, 0.15, 4.999, False),
    ],
)
def test_success_requires_all_thresholds(scorer, rust, mass, duration, success):
    prepare(scorer, rust)
    burn(scorer, mass, duration)
    assert (scorer.evaluate(state()).status == TaskStatus.SUCCESS) is success


@pytest.mark.parametrize("flag", ["in_jar", "in_flame", "acid_wetted_fraction"])
def test_preparation_must_be_established_clear_of_acid_flame_and_jar(scorer, flag):
    scorer.flags[flag] = True
    prepare(scorer)
    assert not scorer._prepared
    scorer.flags[flag] = False
    burn(scorer)
    assert not scorer._overall_success


def test_dirty_reaction_cannot_be_credited_after_cleaning(scorer):
    burn(scorer, mass=0.2)
    scorer.flags["in_jar"] = False
    prepare(scorer)
    burn(scorer, mass=0.3)
    assert scorer._qualified_jar_iron_g == pytest.approx(0.1)
    assert not scorer._overall_success
    burn(scorer, mass=0.36)
    assert scorer._overall_success


@pytest.mark.parametrize("interruption", ["outside", "flame", "extinguished", "dirty"])
def test_interrupted_reaction_resets_continuous_duration(scorer, interruption):
    prepare(scorer)
    burn(scorer, mass=0.1, duration=4.0)
    if interruption == "outside":
        scorer.flags["in_jar"] = False
    elif interruption == "flame":
        scorer.flags["in_flame"] = True
    elif interruption == "extinguished":
        scorer.latest["sustained_reaction_s"] = 0
    else:
        scorer.latest["old_rust_remaining_fraction"] = 0.1
    scorer._update_success(0.01)
    assert scorer._qualified_sustained_s == 0
    scorer.flags.update(in_jar=True, in_flame=False)
    scorer.latest["old_rust_remaining_fraction"] = 0.05
    burn(scorer, mass=0.2, duration=1.0)
    assert not scorer._overall_success
    burn(scorer, mass=0.3, duration=5.0)
    assert scorer._overall_success


def test_acid_loss_does_not_reduce_conversion_denominator(scorer):
    prepare(scorer)
    scorer.latest.update(metal_acid_dissolved_iron_g=0.5, iron_remaining_g=0.4)
    burn(scorer, mass=0.1)
    result = scorer.evaluate(state())
    assert result.metrics["qualified_jar_conversion_fraction"] == pytest.approx(0.1)
    assert result.status == TaskStatus.RUNNING


def test_acid_severing_is_irreversible_and_prevents_success(scorer):
    prepare(scorer)
    scorer.latest["acid_wire_severed"] = True
    scorer._update_success(0.01)
    scorer.latest["acid_wire_severed"] = False
    burn(scorer)
    assert scorer.evaluate(state()).reason == "acid_severed_wire"


@pytest.mark.parametrize("failure", ["drop", "timeout", "insufficient_metal"])
def test_terminal_failure_paths(scorer, failure):
    prepare(scorer)
    observation = state()
    if failure == "drop":
        observation = state(height=0.649)
        expected = "sample_dropped"
    elif failure == "timeout":
        observation = state(now=360)
        expected = "preparation_or_reaction_target_not_reached"
    else:
        scorer.latest["iron_remaining_g"] = 0.149
        expected = "irreversible_insufficient_metal"
    result = scorer.evaluate(observation)
    assert result.status == TaskStatus.FAILURE
    assert result.reason == expected


@pytest.fixture(scope="module")
def scene_config():
    """Resolve actual task recipes without requiring the external room or Isaac."""
    if not (TASK_PATH.parents[4] / "assets/compositions/pickle_iron_oxygen").exists():
        pytest.skip("Task 44 external assets are not installed")
    definition = load_task_definition(TASK_PATH)
    config = OmegaConf.create(
        {
            **definition["parameters"],
            "timeout_s": 360,
            "entities": [
                expand_entity(e, TASK_PATH, read_document) for e in definition["entities"]
            ],
        }
    )
    return config, definition["expert"]["steps"]


def overlaps(a, b):
    return all(a[0][i] < b[1][i] and a[1][i] > b[0][i] for i in range(2))


@pytest.mark.parametrize("seed", range(32))
def test_seeded_layout_is_replayable_clear_and_on_table(scene_config, seed):
    config, _ = scene_config
    task = Task(config)
    task.sample_episode(seed)
    task.validate_config()
    scene = task.scene_spec()
    task.sample_episode(seed)
    replay = task.scene_spec()
    assert scene == replay
    entities = {e.entity_id: e for e in scene.entities}
    original = {e["entity_id"]: e for e in config.entities}
    offsets = scene.sampled["apparatus_offsets_xy_m"]
    support = entity_bounds(entities["table_support"])
    for group in config.apparatus_layout.values():
        anchor = group.anchor
        assert group.x_m[0] <= entities[anchor].position[0] <= group.x_m[1]
        assert group.y_m[0] <= entities[anchor].position[1] <= group.y_m[1]
        assert len({offsets[name] for name in group.entities}) == 1
        for name in group.entities:
            entity = entities[name]
            assert entity.parameters.get("initial_orientation_wxyz") == original[
                name
            ].parameters.get("initial_orientation_wxyz")
            if name != "fixture":
                assert entity.position[2] == original[name].position[2]
            lo, hi = entity_bounds(entity)
            assert all(support[0][i] <= lo[i] < hi[i] <= support[1][i] for i in range(2))
    drawer = config.drawer_ids[scene.sampled["fixture_slot"]]
    assert np.subtract(entities["fixture"].position, entities[drawer].position) == pytest.approx(
        [0, 0.065, 0.05288]
    )
    assert np.subtract(entities["lid"].position, entities["jar"].position) == pytest.approx(
        [0, 0, 0.24]
    )
    assert entities["acid_bath"].position[0] - entities["lower"].position[0] >= 0.34
    lo, hi = entity_bounds(entities[drawer])
    reserved = scene.sampled["apparatus_occupied_xy_m"][0]
    assert reserved[0][1] <= lo[1]
    assert reserved[1][1] >= hi[1] + 0.27
    props = scene.sampled["background_clutter"]["objects"]
    assert 2 <= len(props) <= 4
    assert len({p["category"] for p in props}) >= 2
    assert sum(p["near"] for p in props) == 1
    assert sum(not p["near"] for p in props) >= 1
    for prop in props:
        entity = entities[prop["entity_id"]]
        assert entity.role == "movable"
        assert entity.parameters["robot_contact"]
        assert entity.parameters["mass_kg"] > 0
        assert entity.parameters["passive_contacts"]
        assert entity.parameters["allow_sleep"]
        assert not entity.parameters["collider_contacts"]
        assert entity.parameters["support_contacts"] == []
        assert prop["support"] == "table_support"
    occupied = list(task.background_clutter_spec()["reserved_xy_m"])
    for prop in props:
        box = prop["bounds_xy_m"]
        assert all(support[0][i] <= box[0][i] < box[1][i] <= support[1][i] for i in range(2))
        assert not any(overlaps(box, other) for other in occupied)
        occupied.append(box)


def test_seeds_vary_layout_and_cover_both_drawers(scene_config):
    config, _ = scene_config
    task = Task(config)
    slots, layouts = set(), set()
    for seed in range(32):
        task.sample_episode(seed)
        slots.add(task.sampled["fixture_slot"])
        layouts.add(tuple(tuple(e.position) for e in task.definitions))
    assert slots == {0, 1}
    assert len(layouts) == 32


@pytest.mark.parametrize("minimum", [-0.01, float("nan"), True, 1.0])
def test_operating_clearance_rejects_invalid_or_impossible_ranges(scene_config, minimum):
    config, _ = scene_config
    config = OmegaConf.create(OmegaConf.to_container(config, resolve=True))
    config.minimum_cabinet_acid_dx_m = minimum
    with pytest.raises(ValueError, match="minimum_cabinet_acid_dx_m|operating clearance"):
        Task(config)


@pytest.mark.parametrize("seed", [0, 1, 7, 19, 31])
def test_live_expert_targets_match_measured_exposure(scene_config, seed):
    config, steps = scene_config
    task = Task(config)
    task.sample_episode(seed)
    observation = {
        "entities": {
            e.entity_id: {
                "position": list(e.position),
                "rotation": rotation(e.parameters.get("initial_orientation_wxyz", [1, 0, 0, 0])),
            }
            for e in task.definitions
        }
    }
    moves = [s for s in steps if s.get("skill") == "move_object"]
    assert len(moves) == 13
    for target, height, shift in [
        ("acid_bath", 1.117, 0.3),
        ("lamp", 0.919, 0.05),
        ("jar", 1.075, 0.07),
    ]:
        step = next(s for s in moves if s["target_id"] == target and s["height_m"] == height)
        fixture = observation["entities"]["fixture"]
        fixture["position"] = Movement.target(SimpleNamespace(config=step), observation)
        fixture["rotation"] = rotation(step["orientation_wxyz"])
        if target == "acid_bath":
            assert task._wetting(observation, target)[1] > 0.95
        else:
            assert task.geometric_conditions(observation)[
                "in_flame" if target == "lamp" else "in_jar"
            ]
        fixture["position"][0] += shift
        if target == "acid_bath":
            assert task._wetting(observation, target)[1] == 0
        else:
            assert not task.geometric_conditions(observation)[
                "in_flame" if target == "lamp" else "in_jar"
            ]


def test_jar_rotation_uses_measured_pose_despite_joint_settling_bias():
    # Native seed 1 reached this pose, but a 0.0198 rad joint bias never met the
    # executor's 0.005 rad settle threshold; the original expert timed out.
    steps = OmegaConf.to_container(OmegaConf.load(TASK_PATH).expert.steps, resolve=True)
    step = [s for s in steps if s.get("target_id") == "jar"][1]
    move = Movement(step, None)
    move.submitted, move.arrived = True, False
    observation = {
        "robot": {"finger_mid_position": [0, 0, 0]},
        "entities": {
            "jar": {"position": [-0.270607167, 0.503599023, 0.8]},
            "fixture": {
                "position": [-0.282687008, 0.508014023, 1.298398733],
                "orientation_wxyz": [0.709682643, 0.011371781, 0.704427898, -0.001639920],
            },
        },
    }
    assert move.complete(observation)
    observation["entities"]["fixture"]["position"][0] += 0.02
    assert not move.complete(observation)
    observation["entities"]["fixture"]["position"] = move.target(observation)
    observation["entities"]["fixture"]["orientation_wxyz"] = [1, 0, 0, 0]
    assert not move.complete(observation)


def test_jar_insertion_keeps_three_millimetre_pose_tolerance():
    steps = OmegaConf.to_container(OmegaConf.load(TASK_PATH).expert.steps, resolve=True)
    step = [s for s in steps if s.get("target_id") == "jar"][-1]
    move = Movement(step, None)
    move.submitted, move.arrived = True, False
    observation = {
        "robot": {"finger_mid_position": [0, 0, 0]},
        "entities": {
            "jar": {"position": [-0.27, 0.48, 0.8]},
            "fixture": {
                "position": [-0.28, 0.48, 1.075],
                "orientation_wxyz": step["orientation_wxyz"],
            },
        },
    }
    assert not move.complete(observation)  # Four millimetres from the target.
    observation["entities"]["fixture"]["position"][0] = -0.282
    assert move.complete(observation)


@pytest.mark.parametrize("target", ["acid_bath", "lamp"])
def test_acid_and_heating_moves_use_actual_pose_without_relaxing_tolerance(target):
    steps = OmegaConf.to_container(OmegaConf.load(TASK_PATH).expert.steps, resolve=True)
    step = min(
        (s for s in steps if s.get("target_id") == target and not s.get("until")),
        key=lambda s: s["height_m"],
    )
    move = Movement(step, None)
    move.submitted, move.arrived = True, False
    observation = {
        "robot": {"finger_mid_position": [0, 0, 0]},
        "entities": {
            target: {"position": [0.18, -0.3, 0.8]},
            "fixture": {"position": [0, 0, 0], "orientation_wxyz": step["orientation_wxyz"]},
        },
    }
    observation["entities"]["fixture"]["position"] = list(move.target(observation))
    assert move.complete(observation)
    observation["entities"]["fixture"]["position"][2] += 1.01 * step["tolerance_m"]
    assert not move.complete(observation)
    assert step["settle_recovery"] == {"wait_s": 0.3, "max_retries": 3}


@pytest.mark.parametrize(
    "rust,wetted,severed,complete",
    [
        (0.04, 1.0, False, True),
        (0.040001, 1.0, False, False),
        (0.04, 0.98, False, False),
        (0.04, 1.0, True, False),
    ],
)
def test_pickling_move_requires_measured_exposure_and_quality(
    scorer, rust, wetted, severed, complete
):
    steps = OmegaConf.to_container(OmegaConf.load(TASK_PATH).expert.steps, resolve=True)
    step = next(s for s in steps if s.get("until", {}).get("name") == "wire_pickled")
    sequence = SimpleNamespace(
        condition=lambda condition, observation: scorer.expert_condition(
            condition["name"], observation, None, condition
        )
    )
    move = Movement(step, sequence)
    move.submitted, move.arrived = True, False
    scorer.latest["old_rust_remaining_fraction"] = rust
    scorer.flags["acid_wetted_fraction"] = wetted
    scorer._acid_severed = severed
    assert bool(move.complete(state())) is complete


@pytest.mark.parametrize(
    "prepared,flame,temperature,complete",
    [
        (True, True, 1025, True),
        (False, True, 1025, False),
        (True, False, 1025, False),
        (True, True, 1024.999, False),
    ],
)
def test_heating_move_requires_prepared_sample_actual_flame_and_original_temperature(
    scorer, prepared, flame, temperature, complete
):
    scorer._prepared = prepared
    scorer.flags["in_flame"] = flame
    scorer.latest["sample_temperature_k"] = temperature
    assert (
        scorer.expert_condition("wire_heated", state(), None, {"temperature_k": 1025}) is complete
    )


def support_observation(object_id="fixture", target_id="stand"):
    return {
        "sim_time_s": 0.0,
        "entities": {
            object_id: {
                "position": [0.06, 0, 0.88],
                "rotation": np.eye(3),
                "grasped": False,
                "velocity": [0, 0, 0],
                "angular_velocity": [0, 0, 0],
                "support_contact_n": {target_id: 0.95},
                "support_contact_force_w": {target_id: [0, 0, 0.95]},
                "contact_force_n": {"robot_n": 0},
            },
            target_id: {"position": [0, 0, 0.8], "velocity": [0, 0, 0]},
        },
    }


def settle_support(task, observation, condition, start=0.0):
    ready = False
    for elapsed in np.arange(0, 0.351, 0.05):
        observation["sim_time_s"] = start + float(elapsed)
        ready = task.expert_condition("iron_supported", observation, {}, condition)
    return ready


@pytest.mark.parametrize("object_id,target_id", [("fixture", "stand"), ("lid", "lid_pad")])
def test_support_handoff_accepts_released_and_settled_objects(scorer, object_id, target_id):
    observation = support_observation(object_id, target_id)
    condition = {"object_id": object_id, "target_id": target_id}
    assert not scorer.expert_condition("iron_supported", observation, {}, condition)
    assert settle_support(scorer, observation, condition)
    assert scorer._stable_handoffs[f"{object_id}:{target_id}"] >= 0.3


@pytest.mark.parametrize(
    "change",
    [
        {"support_contact_force_w": {"stand": [0.95, 0, 0]}},  # Sideways contact.
        {"support_contact_force_w": {"stand": [0, 0, -0.95]}},  # Supported from above.
        {"support_contact_force_w": {"lid_pad": [0, 0, 0.95]}},  # Wrong support.
        {"support_contact_force_w": {}},  # Normal force alone does not prove support.
        {"grasped": True},
        {"contact_force_n": {"robot_n": 0.2}},  # Palm contact without finger contact.
        {"velocity": [0.03, 0, 0]},
        {"rotation": rotation([np.cos(0.1), 0, 0, np.sin(0.1)])},
    ],
)
def test_support_handoff_rejects_unstable_or_unreleased_objects(scorer, change):
    observation = support_observation()
    condition = {"object_id": "fixture", "target_id": "stand"}
    assert settle_support(scorer, observation, condition)
    observation["entities"]["fixture"].update(change)
    observation["sim_time_s"] = 0.4
    assert not scorer.expert_condition("iron_supported", observation, {}, condition)


def test_support_handoff_uses_relative_motion(scorer):
    observation = support_observation()
    condition = {"object_id": "fixture", "target_id": "stand"}
    omega, velocity = np.array([0, 0, 0.3]), np.array([0.1, 0, 0])
    ready = False
    for now in np.arange(0, 0.351, 0.05):
        frame = rotation([np.cos(0.15 * now), 0, 0, np.sin(0.15 * now)])
        offset = frame @ [0.06, 0, 0.08]
        support, item = observation["entities"]["stand"], observation["entities"]["fixture"]
        support.update(position=velocity * now + [0, 0, 0.8], rotation=frame, velocity=velocity)
        item.update(
            position=support["position"] + offset,
            rotation=frame,
            velocity=velocity + np.cross(omega, offset),
            angular_velocity=omega,
        )
        observation["sim_time_s"] = float(now)
        ready = scorer.expert_condition("iron_supported", observation, {}, condition)
    assert ready


@pytest.mark.parametrize("motion", ["contact_jitter", "spin", "slide"])
def test_support_pose_window_distinguishes_jitter_from_continuous_motion(scorer, motion):
    observation = support_observation()
    condition = {"object_id": "fixture", "target_id": "stand"}
    ready = []
    for now in np.arange(0, 1.001, 0.005):
        item = observation["entities"]["fixture"]
        if motion == "contact_jitter":
            angle = 0.002 * np.sin(150 * now)
            item["angular_velocity"] = [0, 0, 0.3 * np.cos(150 * now)]
        elif motion == "spin":
            angle = 0.3 * now
            item["angular_velocity"] = [0, 0, 0.3]
        else:
            angle = 0
            item["position"] = [0.06 + 0.01 * now, 0, 0.88]
            item["velocity"] = [0.01, 0, 0]
        item["rotation"] = rotation([np.cos(angle / 2), 0, 0, np.sin(angle / 2)])
        observation["sim_time_s"] = float(now)
        ready.append(scorer.expert_condition("iron_supported", observation, {}, condition))
    assert any(ready) is (motion == "contact_jitter")
    assert not any(ready[:60])  # The complete 0.3 s window is required.


def test_support_window_resets_after_a_gap_in_observations(scorer):
    observation = support_observation()
    condition = {"object_id": "fixture", "target_id": "stand"}
    assert settle_support(scorer, observation, condition)
    observation["sim_time_s"] = 1.0
    assert not scorer.expert_condition("iron_supported", observation, {}, condition)
    assert settle_support(scorer, observation, condition, start=1.0)


def test_episode_reset_discards_previous_support_windows(scene_config):
    config, _ = scene_config
    task = Task(config)
    assert settle_support(
        task, support_observation(), {"object_id": "fixture", "target_id": "stand"}
    )
    task._subtask_completed_at = dict.fromkeys(task.subtask_names, 0.3)
    task._overall_success = True
    task._score_status = TaskStatus.SUCCESS
    task._retrieval = dict.fromkeys(task._retrieval, True)
    assert task._score_metrics()["score"] == 100.0
    task.sample_episode(7)
    assert task._support_windows == {}
    assert task._stable_handoffs == {}
    assert task._subtask_completed_at == {}
    assert not any(task._subtask_conditions.values())
    assert task._score_metrics() == {
        "subtask_score": 0.0,
        "native_success_score": 0.0,
        "native_success_override": 0.0,
        "score": 0.0,
        "max_score": 100.0,
        "score_native": 0,
        "score_completion_adjustment": 0,
    }
    assert not any(task._retrieval.values())


@pytest.mark.parametrize("seed", [0, 7])
def test_appearance_sampling_preserves_task_rng_and_physical_scene(scene_config, seed):
    config, _ = scene_config
    task = Task(config)
    task.sample_episode(seed)
    before, rng_before = task.scene_spec(), task.rng.getstate()
    settings = OmegaConf.to_container(OmegaConf.load(TASK_PATH).overrides.rendering.appearance)
    settings["candidates"] = str(TASK_PATH.parents[4] / "assets/catalog/warehouse/appearance.json")
    assert sample_appearance(settings, seed, rng=task.rng) == {"enabled": False}
    # Exercise the actual optional material sampler without enabling appearance
    # changes in the delivered task or starting a renderer.
    settings["enabled"] = True
    first = sample_appearance(settings, seed, rng=task.rng)
    assert first == sample_appearance(settings, seed, rng=task.rng)
    sample_appearance(settings, seed + 1, rng=task.rng)
    assert task.rng.getstate() == rng_before
    assert task.scene_spec() == before


@pytest.mark.parametrize("placement,expected", [("coil", True), ("handle", False), ("rim", False)])
def test_only_measured_coil_containment_can_qualify_reaction(scene_config, placement, expected):
    config, steps = scene_config
    task = Task(config)
    observation = {
        "entities": {
            e.entity_id: {
                "position": list(e.position),
                "rotation": rotation(e.parameters.get("initial_orientation_wxyz", [1, 0, 0, 0])),
            }
            for e in task.definitions
        }
    }
    # Isolate coil geometry after a valid source extraction.
    task._retrieval = dict.fromkeys(task._retrieval, True)
    task.latest["old_rust_remaining_fraction"] = 0.05
    task.flags = {**task.geometric_conditions(observation), "acid_wetted_fraction": 0.0}
    task._update_success(0.01)
    assert task._prepared
    step = next(s for s in steps if s.get("target_id") == "jar" and s.get("height_m") == 1.075)
    fixture = observation["entities"]["fixture"]
    fixture["position"] = list(Movement.target(SimpleNamespace(config=step), observation))
    fixture["rotation"] = rotation(step["orientation_wxyz"])
    if placement == "handle":
        fixture["position"] = [*observation["entities"]["jar"]["position"][:2], 0.9]
        fixture["rotation"] = np.eye(3)
    elif placement == "rim":
        fixture["position"][0] += 0.05
    task.flags = {**task.geometric_conditions(observation), "acid_wetted_fraction": 0.0}
    task.latest.update(jar_reacted_iron_g=0.2, sustained_reaction_s=6.0)
    task._update_success(6.0)
    result = task.evaluate(observation | {"sim_time_s": 1.0})
    assert (result.status == TaskStatus.SUCCESS) is expected
    assert result.metrics["coil_in_jar"] == float(expected)
    assert result.metrics["coil_in_flame"] == 0.0
    assert result.metrics["preparation_completed"] == 1.0


@pytest.fixture(scope="module")
def selected_assets(scene_config):
    definition = load_task_definition(TASK_PATH)

    def select(seed, requested=None):
        rng = Random(seed)
        chosen, record = select_combination(definition, seed, [], requested, rng=rng)
        config = OmegaConf.create(
            {
                **chosen["parameters"],
                "timeout_s": 360,
                "_random_state": {"seed": seed, "state": rng.getstate()},
                "entities": [
                    expand_entity(e, TASK_PATH, read_document) for e in chosen["entities"]
                ],
            }
        )
        return config, chosen["expert"]["steps"], record

    return select


@pytest.mark.parametrize("seed", range(32))
def test_selected_assets_replay_and_keep_random_layout_valid(selected_assets, seed):
    config, steps, first = selected_assets(seed)
    again, _, second = selected_assets(seed)
    assert config == again
    assert first == second
    test_seeded_layout_is_replayable_clear_and_on_table((config, steps), seed)
    task = Task(config)
    scene = task.scene_spec()
    actual = {e.entity_id: e for e in scene.entities}
    assert actual["lower"].parameters["usd_path"] == actual["upper"].parameters["usd_path"]
    assert (
        Path(actual["jar"].parameters["usd_path"]).parents[1].name
        == Path(actual["lid"].parameters["usd_path"]).parents[1].name
    )
    assert actual["lid"].parameters["support_contacts"] == ["jar", "lid_pad"]
    assert actual["fixture"].parameters["robot_contact"]
    assert actual["stand"].parameters["mesh_height_m"] == pytest.approx(0.08)
    assert actual["lid_pad"].parameters["support_height_m"] == pytest.approx(0.012)


def test_asset_pool_covers_replacement_choices_and_explicit_replay(selected_assets):
    observed = {}
    samples = set()
    for seed in range(32):
        config, _, record = selected_assets(seed)
        choices = {name: item["choice"] for name, item in record["entities"].items()}
        samples.add(tuple(sorted(choices.items())))
        for name, choice in choices.items():
            observed.setdefault(name, set()).add(choice)
    assert len(samples) > 1
    assert set(observed) == {"cabinet", "lamp", "stand", "lid_pad", "oxygen"}
    assert all(len(choices) == 2 for choices in observed.values())
    explicit, _, record = selected_assets(31, choices)
    assert {name: item["choice"] for name, item in record["entities"].items()} == choices
    assert explicit.entities == config.entities


@pytest.mark.parametrize("seed", [0, 1, 4, 5, 9, 31, 63, 127, 255])
def test_clutter_envelopes_clear_default_camera_edges_and_captions(selected_assets, seed):
    config, _, _ = selected_assets(seed)
    task = Task(config)
    scene = task.scene_spec()
    camera = read_document(TASK_PATH.parents[3] / "configs/camera.yaml")
    project = _main_view_projection(camera)
    # Reserve two caption lines with the recorder's minimum font and padding,
    # leaving room for a task label as well as the current one-line clock.
    font_size = max(14, camera["width"] // 48)
    caption_top = camera["height"] - 2 * (font_size + 8) - 8
    props = {e.entity_id: e for e in scene.entities}
    for record in scene.sampled["background_clutter"]["objects"]:
        entity = props[record["entity_id"]]
        low, high = bounds_after(entity.parameters["clutter_bounds_m"], record["orientation_wxyz"])
        screen = project(low + entity.position, high + entity.position, contained=False)
        assert screen is not None
        lower, upper, _, _ = screen
        assert lower[0] >= -0.96 and upper[0] <= 0.96
        assert upper[1] <= 0.96
        assert (1 - lower[1]) * camera["height"] / 2 <= caption_top - 2


@pytest.mark.parametrize("seed", [0, 31])
def test_same_task_reset_restores_chemical_state_and_sampled_scene(selected_assets, seed):
    config, _, _ = selected_assets(seed)
    task = Task(config)
    first = task.scene_spec()
    initial_process = dict(task.latest)
    rng_before = task.rng.getstate()
    # Exercise both same-seed reset and changed-seed sampling on a reused task.
    # Config-time asset selection stays fixed here; the runtime separately
    # resolves a new asset combination when changing an episode's config.
    for next_seed in (seed, seed + 1, seed):
        changed = task.model.step(
            0.1,
            acid_fractions=FULL_WETTING,
            rinse_fractions=NO_WETTING,
            in_flame=False,
            in_jar=False,
            lid_open=False,
            on_gauze=False,
        )
        assert changed["old_rust_remaining_fraction"] < 1.0
        task._radii[:] = 0.5
        task._acid_severed = True
        task._qualified_jar_iron_g = 0.15
        task._qualified_sustained_s = 5.0
        task._support_windows["fixture:stand"] = {"start": 0.0}
        task.sample_episode(next_seed)
        poses = {}
        context = SimpleNamespace(
            set_initial_pose=lambda name, position, orientation: poses.update(
                {name: (tuple(position), tuple(orientation))}
            )
        )
        task.reset(context, task.rng)
        assert task.latest == initial_process
        assert task.model.observe(include_segments=False) == initial_process
        assert not task._acid_severed
        assert task._qualified_jar_iron_g == task._qualified_sustained_s == 0.0
        assert task._support_windows == {}
        assert np.all(task._radii == 1.0)
        for entity in task.definitions:
            if entity.role in {"mechanism", "movable"}:
                assert poses[entity.entity_id] == (
                    entity.position,
                    tuple(entity.parameters.get("initial_orientation_wxyz", (1, 0, 0, 0))),
                )
        replay = task.scene_spec()
        if next_seed == seed:
            assert replay == first
            assert task.rng.getstate() == rng_before
        else:
            assert replay != first


@pytest.mark.parametrize("turn", [0.0, np.pi / 3])
@pytest.mark.parametrize("placement", ["immersed", "surface", "outside"])
def test_acid_exposure_follows_measured_vessel_pose(scene_config, turn, placement):
    config, _ = scene_config
    task = Task(config)
    frame = rotation([np.cos(turn / 2), 0, np.sin(turn / 2), 0])
    bath_position = np.array([0.15, -0.3, 0.9])
    target = {
        "immersed": [0, 0, 0.12],
        "surface": [0, 0, config.acid_liquid_bounds_m[1][2]],
        "outside": [config.acid_liquid_bounds_m[1][0] + 0.05, 0, 0.12],
    }[placement]
    center = np.array([0.122, 0, 0.014])
    observation = {
        "entities": {
            "fixture": {
                "position": bath_position + frame @ (np.asarray(target) - center),
                "rotation": frame,
            },
            "acid_bath": {"position": bath_position, "rotation": frame},
        }
    }
    fractions, wet = task._wetting(observation, "acid_bath")
    if placement == "immersed":
        assert wet == 1.0 and fractions == FULL_WETTING
    elif placement == "surface":
        assert 0 < wet < 1.0
    else:
        assert wet == 0.0 and fractions == NO_WETTING


def progress_state(task, now=0.0, position=(0, 0, 1.05)):
    task._drawer_bounds = {
        name: (np.array([-0.14, -0.12, -0.02]), np.array([0.14, 0.12, 0.18]))
        for name in task.config.drawer_ids
    }
    return {
        "sim_time_s": now,
        "entities": {
            "fixture": {"position": list(position)},
            "lower": {"position": [0, 0, 1.0], "rotation": np.eye(3)},
            "upper": {"position": [0, 0, 1.21], "rotation": np.eye(3)},
            "jar": {"position": [-0.3, 0.5, 0.8], "rotation": np.eye(3)},
            "lid": {"position": [-0.3, 0.5, 1.04], "rotation": np.eye(3)},
        },
    }


def test_subtasks_track_physical_progress_and_allow_early_jar_opening(scorer, monkeypatch):
    # Isolate milestone accounting. The source geometry/history is exercised by
    # the positive and negative retrieval cases below.
    monkeypatch.setattr(scorer, "_observe_retrieval", lambda state: None)
    observation = progress_state(scorer)
    scorer._retrieval["extracted"] = False
    scorer._update_subtasks(observation)
    assert not scorer._subtask_completed_at
    assert scorer.evaluate(observation).metrics["score"] == 0.0
    scorer.flags["lid_open"] = True
    observation["entities"]["lid"]["position"][2] += 0.05
    scorer._update_subtasks(observation | {"sim_time_s": 1.0})
    assert scorer.evaluate(observation).metrics["score"] == 10.0
    scorer._retrieval["extracted"] = True
    observation["entities"]["fixture"]["position"] = [0.5, 0, 1.3]
    scorer._update_subtasks(observation | {"sim_time_s": 2.0})
    assert scorer.evaluate(observation).metrics["score"] == 20.0
    prepare(scorer)
    scorer._update_subtasks(observation | {"sim_time_s": 3.0})
    assert scorer.evaluate(observation).metrics["score"] == 45.0
    scorer.flags["in_flame"] = True
    scorer.latest["flame_energy_j"] = 10.0
    scorer._update_subtasks(observation | {"sim_time_s": 4.0})
    assert scorer.evaluate(observation).metrics["score"] == 65.0
    scorer.flags.update(in_flame=False, in_jar=True)
    scorer._update_subtasks(observation | {"sim_time_s": 5.0})
    assert not scorer._overall_success
    partial = scorer.evaluate(observation)
    assert partial.status == TaskStatus.RUNNING
    assert partial.metrics["score"] == 75.0
    assert partial.metrics["native_success_score"] == 0.0
    assert scorer.subtask_status()["heat_coil"]["completed"]
    assert not scorer.subtask_status()["heat_coil"]["condition_met"]
    burn(scorer)
    scorer._update_subtasks(observation | {"sim_time_s": 6.0})
    status = scorer.subtask_status()
    assert all(item["completed"] for item in status.values())
    assert status["open_jar"]["completed_at_s"] == 1.0
    assert status["heat_coil"]["completed_at_s"] == 4.0
    result = scorer.evaluate(observation)
    assert result.status == TaskStatus.SUCCESS
    assert result.metrics["subtask_progress"] == 1.0
    assert result.metrics["subtask_score"] == 90.0
    assert result.metrics["native_success_score"] == 10.0
    assert result.metrics["native_success_override"] == 1.0
    assert result.metrics["score"] == result.metrics["max_score"] == 100.0
    for name, points in {
        "retrieve_holder": 10,
        "derust_coil": 25,
        "heat_coil": 20,
        "open_jar": 10,
        "insert_coil": 10,
        "sustain_reaction": 15,
    }.items():
        assert status[name]["score"] == status[name]["max_score"] == points
        assert result.metrics[f"subtask_{name}_score"] == points
        assert result.metrics[f"subtask_{name}"] == 1.0
    # Polling or observing a completed milestone again never awards it twice.
    scorer._update_subtasks(observation | {"sim_time_s": 7.0})
    assert scorer.evaluate(observation).metrics["score"] == 100.0


@pytest.mark.parametrize(
    "completed_names",
    [(), ("derust_coil",), ("retrieve_holder", "open_jar"), Task.subtask_names],
    ids=["none", "one", "some", "all"],
)
def test_native_success_awards_full_score_with_incomplete_milestones(scorer, completed_names):
    scorer._subtask_completed_at = dict.fromkeys(completed_names, 1.0)
    observation = state()
    before = scorer.evaluate(observation)
    assert before.status == TaskStatus.RUNNING
    assert before.metrics["score"] == before.metrics["subtask_score"]
    assert before.metrics["native_success_override"] == 0.0
    # Establish native success through the original chemical thresholds while
    # retaining the recorded milestones, including an alternative route's gaps.
    prepare(scorer)
    burn(scorer)
    result = scorer.evaluate(observation)
    assert result.status == TaskStatus.SUCCESS
    assert result.metrics["score"] == result.metrics["max_score"] == 100.0
    assert result.metrics["native_success_score"] == 10.0
    assert result.metrics["native_success_override"] == 1.0
    assert result.metrics["subtask_score"] == before.metrics["subtask_score"]
    assert result.metrics["subtask_progress"] == len(completed_names) / len(Task.subtask_names)
    for name, status in scorer.subtask_status().items():
        assert status["completed"] == (name in completed_names)
        assert result.metrics[f"subtask_{name}"] == float(name in completed_names)
    assert scorer.evaluate(observation).metrics["score"] == 100.0


@pytest.mark.parametrize("failure", ["acid_severed", "insufficient_metal", "dropped", "timeout"])
def test_partial_score_survives_failure_without_native_success_bonus(scorer, failure):
    scorer._subtask_completed_at = {"retrieve_holder": 1.0, "open_jar": 2.0}
    observation = state()
    if failure == "acid_severed":
        scorer._acid_severed = True
    elif failure == "insufficient_metal":
        scorer.latest["iron_remaining_g"] = 0.1
    elif failure == "dropped":
        observation["entities"]["fixture"]["position"][2] = 0.5
    else:
        observation["sim_time_s"] = 360
    result = scorer.evaluate(observation)
    assert result.status == TaskStatus.FAILURE
    assert result.metrics["subtask_score"] == result.metrics["score"] == 20.0
    assert result.metrics["native_success_score"] == 0.0
    assert result.metrics["native_success_override"] == 0.0
    assert result.metrics["max_score"] == 100.0


@pytest.mark.parametrize("case", ["inside", "moving_drawer", "contact", "dropped"])
def test_retrieval_subtask_rejects_incomplete_or_dropped_holder(scorer, case):
    observation = progress_state(scorer)
    scorer._retrieval["extracted"] = False
    fixture = observation["entities"]["fixture"]
    fixture["grasped"] = True
    if case == "moving_drawer":
        observation["entities"]["lower"]["position"][1] += 0.24
        fixture["position"][1] += 0.24
    elif case == "contact":
        fixture.update(position=[0.5, 0, 1.3], support_contact_n={"lower": 1.0})
    elif case == "dropped":
        fixture["position"] = [0.5, 0, 0.6]
    scorer._update_subtasks(observation)
    assert not scorer.subtask_status()["retrieve_holder"]["completed"]


def test_heating_subtask_excludes_heat_before_preparation_and_acid_contact(scorer):
    observation = progress_state(scorer, position=(0.5, 0, 1.3))
    scorer.flags["in_flame"] = True
    scorer.latest["flame_energy_j"] = 10.0
    scorer._update_subtasks(observation)
    assert not scorer.subtask_status()["heat_coil"]["completed"]
    scorer.flags["in_flame"] = False
    prepare(scorer)
    scorer.flags["in_flame"] = True
    scorer._update_subtasks(observation)
    assert not scorer.subtask_status()["heat_coil"]["completed"]
    scorer.latest["flame_energy_j"] = 11.0
    scorer.flags["acid_wetted_fraction"] = 0.1
    scorer._update_subtasks(observation)
    assert not scorer.subtask_status()["heat_coil"]["completed"]
    scorer.flags["acid_wetted_fraction"] = 0.0
    scorer._update_subtasks(observation)
    assert scorer.subtask_status()["heat_coil"]["completed"]


def test_open_jar_subtask_requires_measured_lid_motion(scorer):
    observation = progress_state(scorer)
    scorer.flags["lid_open"] = True
    scorer._update_subtasks(observation)
    assert not scorer.subtask_status()["open_jar"]["completed"]
    observation["entities"]["lid"]["position"][2] += 0.02
    scorer._update_subtasks(observation | {"sim_time_s": 1.0})
    assert scorer.subtask_status()["open_jar"]["completed_at_s"] == 1.0


@pytest.mark.parametrize(
    "rust,mass,duration", [(0.06, 0.2, 6.0), (0.05, 0.14, 6.0), (0.05, 0.2, 4.0)]
)
def test_reaction_subtask_requires_chemical_success(scorer, rust, mass, duration):
    observation = progress_state(scorer, position=(0.5, 0, 1.3))
    prepare(scorer, rust)
    burn(scorer, mass, duration)
    scorer._update_subtasks(observation)
    assert not scorer.subtask_status()["sustain_reaction"]["completed"]
    result = scorer.evaluate(observation)
    assert result.status != TaskStatus.SUCCESS
    assert result.metrics["subtask_sustain_reaction_score"] == 0.0
    assert result.metrics["native_success_score"] == 0.0
    assert result.metrics["native_success_override"] == 0.0


def test_partial_milestones_reach_native_integer_score(scorer):
    scorer._subtask_completed_at = {"retrieve_holder": 1.0, "open_jar": 2.0}
    result = scorer.evaluate(state())
    assert type(result.score) is int and result.score == 20
    assert result.metrics["score_retrieve_holder"] == 10
    assert result.metrics["score_open_jar"] == 10
    assert (
        sum(value for key, value in result.metrics.items() if key.startswith("score_"))
        == result.score
    )
    scorer.latest["iron_remaining_g"] = 0.1
    failed = scorer.evaluate(state())
    assert failed.status == TaskStatus.FAILURE and failed.score == 20


def test_native_success_reports_missing_milestone_adjustment(scorer):
    prepare(scorer)
    burn(scorer)
    result = scorer.evaluate(state())
    assert result.score == 100
    assert result.metrics["score_completion_adjustment"] == 90
    assert result.metrics["score_native"] == 10


@pytest.mark.parametrize(
    "time,expected",
    [(359.999, TaskStatus.SUCCESS), (360, TaskStatus.SUCCESS), (360.001, TaskStatus.FAILURE)],
)
def test_success_cannot_first_settle_after_episode_deadline(scorer, time, expected):
    prepare(scorer)
    burn(scorer)
    result = scorer.evaluate(state(now=time))
    assert result.status == expected
    if expected == TaskStatus.FAILURE:
        assert result.score < 100


def retrieval_state(task):
    task.flags.update(in_jar=False, in_flame=False, lid_open=False, acid_wetted_fraction=0.0)
    entities = {
        e.entity_id: {
            "position": list(e.position),
            "rotation": rotation(e.parameters.get("initial_orientation_wxyz", (1, 0, 0, 0))),
            "velocity": (0, 0, 0),
        }
        for e in task.definitions
    }
    entities["fixture"]["support_contact_n"] = {name: 0.0 for name in task.config.drawer_ids}
    entities["fixture"]["support_contact_n"][task._source_drawer] = 1.0
    entities["fixture"]["support_contact_force_w"] = {task._source_drawer: (0, 0, 1)}
    entities[task._source_drawer]["displacement_m"] = 0.0
    return {"sim_time_s": 0.0, "entities": entities}


def open_source(task, observation, distance=0.16, *, move_fixture=True):
    drawer = observation["entities"][task._source_drawer]
    delta = task._source_frame @ task._source_axis * distance
    drawer["position"] = np.asarray(drawer["position"]) + delta
    drawer["displacement_m"] = distance
    if move_fixture:
        item = observation["entities"]["fixture"]
        item["position"] = np.asarray(item["position"]) + delta


@pytest.mark.parametrize("seed", [0, 1, 3, 4])
def test_source_history_accepts_measured_access_and_complete_extraction(selected_assets, seed):
    config, _, _ = selected_assets(seed)
    task = Task(config)
    observation = retrieval_state(task)
    task._observe_retrieval(observation)
    assert task._retrieval == {
        "source_supported": True,
        "source_accessible": False,
        "extracted": False,
    }
    open_source(task, observation)
    observation["sim_time_s"] = 1.0
    task._observe_retrieval(observation)
    assert task._retrieval["source_accessible"] and not task._retrieval["extracted"]
    item = observation["entities"]["fixture"]
    item["position"] = np.asarray(item["position"]) + (0, 0, 0.4)
    item["support_contact_n"][task._source_drawer] = 0
    item["support_contact_force_w"][task._source_drawer] = (0, 0, 0)
    observation["sim_time_s"] = 2.0
    task._observe_retrieval(observation)
    assert task._retrieval["extracted"]
    task._update_subtasks(observation)
    assert task.subtask_status()["retrieve_holder"]["completed"]
    task.sample_episode(seed)
    assert not any(task._retrieval.values())


@pytest.mark.parametrize(
    "case", ["no_source", "closed_drawer", "late_opening", "wrong_source_force"]
)
def test_final_pose_and_retroactive_opening_do_not_establish_retrieval(selected_assets, case):
    config, _, _ = selected_assets(0)
    task = Task(config)
    observation = retrieval_state(task)
    item = observation["entities"]["fixture"]
    if case != "no_source":
        if case == "wrong_source_force":
            other = next(n for n in task.config.drawer_ids if n != task._source_drawer)
            item["support_contact_n"] = {other: 1.0}
            item["support_contact_force_w"] = {other: (0, 0, 1)}
        task._observe_retrieval(observation)
    item["position"] = np.asarray(item["position"]) + (0.4, 0, 0.4)
    item["support_contact_n"][task._source_drawer] = 0
    observation["sim_time_s"] = 1
    task._observe_retrieval(observation)
    if case in ("late_opening", "wrong_source_force"):
        open_source(task, observation, move_fixture=False)
        observation["sim_time_s"] = 2
        task._observe_retrieval(observation)
    assert not task._retrieval["extracted"]
    task._update_subtasks(observation)
    assert not task.subtask_status()["retrieve_holder"]["completed"]
    task._overall_success = True
    assert task.evaluate(observation).status != TaskStatus.SUCCESS


def test_extraction_on_terminal_snapshot_keeps_earned_points(selected_assets):
    config, _, _ = selected_assets(0)
    task = Task(config)
    observation = retrieval_state(task)
    task._observe_retrieval(observation)
    open_source(task, observation)
    observation["sim_time_s"] = 1
    task._observe_retrieval(observation)
    item = observation["entities"]["fixture"]
    item["position"] = np.asarray(item["position"]) + (0, 0, 0.4)
    item["support_contact_n"][task._source_drawer] = 0
    observation["sim_time_s"] = task.config.timeout_s
    result = task.evaluate(observation)
    assert result.status == TaskStatus.FAILURE
    assert result.score == result.metrics["score_retrieve_holder"] == 10
    assert task._subtask_completed_at["retrieve_holder"] == task.config.timeout_s
