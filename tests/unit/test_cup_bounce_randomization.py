"""Combined-layout geometry on declared asset envelopes, not robot rollouts."""

from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import yaml
from omegaconf import OmegaConf

from rbench.env.scene.scene_types import EntitySpec
from rbench.task.shared.background_clutter import entity_bounds, sample_background_clutter
from rbench.task.tasks.cup_bounce import CupBounceTask

TASK_PATH = Path(__file__).resolve().parents[2] / "rbench/task/config/CUP-BOUNCE-01/task.yaml"
DOCUMENT = yaml.safe_load(TASK_PATH.read_text())
POOL_PATH = (TASK_PATH.parent / DOCUMENT["distractors"]["pool"]).resolve()
POOL = yaml.safe_load(POOL_PATH.read_text())


def box(name, position, half, role="static", parts=None):
    params = dict(half_size=half)
    if parts:
        params["parts"] = parts
    return EntitySpec(name, role, "template/compound", tuple(position), params)


def layout_fixture(width=0.11):
    task = object.__new__(CupBounceTask)
    task.config = OmegaConf.create({"composite_layout": DOCUMENT["parameters"]["composite_layout"]})
    task.board_ids = ["reflector"]
    task.loading_position = (-0.15, -0.09, 0.94)
    task.sampled = {}
    # Measured board asset parts, plus source support envelopes.
    parts = [
        dict(
            name="foot",
            position=[-0.0215, 0, 0.014],
            half_size=[0.035, width * 0.8235294118, 0.014],
        ),
        dict(name="face", position=[0, 0, 0.065], half_size=[0.006, width, 0.055]),
    ]
    task.definitions = (
        box("table_support", [0, 0, 0.75], [0.4, 1.75, 0.05]),
        box("ramp", [-0.15, -0.1, 0.913], [0.23, 0.05, 0.025]),
        box("gate0", [-0.15, -0.116, 0.921], [0.03, 0.01, 0.02], "mechanism"),
        box("collector", [0.2, -0.44, 0.8], [0.105, 0.105, 0.025]),
        box("reflector", [-0.28, -0.57, 0.8], [0.056, width, 0.078], "movable", parts),
        box("ball", [-0.05, 0.305, 0.869], [0.018] * 3, "movable"),
    )
    task.search = SimpleNamespace(
        definitions=(
            box("turntable", [-0.05, 0.4, 0.835], [0.17, 0.17, 0.012], "mechanism"),
            box("pad0", [-0.33, 0.28, 0.8], [0.065, 0.065, 0.004]),
            box("pad1", [-0.33, 0.52, 0.8], [0.065, 0.065, 0.004]),
            box("bowl", [-0.28, 0.73, 0.8], [0.09, 0.09, 0.04]),
        ),
        origins={},
        sampled={"jittered_positions": {}},
    )
    return task


def prepared_clutter():
    spec = {
        **deepcopy(DOCUMENT["distractors"]),
        "placement": deepcopy(POOL["placement"]),
        "assets": deepcopy(POOL["assets"]),
    }
    spec["assets"] = [
        entry for entry in spec["assets"] if entry["name"] not in spec.get("exclude_assets", [])
    ]
    for entry in spec["assets"]:
        entry["entity"] = {
            "asset_id": "template/compound",
            "parameters": {"half_size": [0.01] * 3, "mass_kg": 0.1},
        }
        entry.pop("color_variants", None)
    return spec


@pytest.mark.parametrize("seed", range(100))
def test_joint_layout_and_extra_clutter_are_reproducible_and_separated(seed):
    task = layout_fixture([0.065, 0.085, 0.11][seed % 3])
    original = {e.entity_id: e for e in task.definitions}
    loading = np.array(task.loading_position)
    task.sample_combined_layout(seed)
    again = layout_fixture([0.065, 0.085, 0.11][seed % 3])
    again.sample_combined_layout(seed)
    assert (
        task.definitions == again.definitions
        and task.search.definitions == again.search.definitions
    )
    shift = np.r_[task.sampled["composite_layout"]["assembly_shift_xy_m"], 0]
    by_id = {e.entity_id: e for e in task.definitions}
    for n in ("ramp", "gate0", "collector"):
        assert np.array(by_id[n].position) - original[n].position == pytest.approx(shift)
    assert np.array(task.loading_position) - loading == pytest.approx(shift)
    assert by_id["ball"] == original["ball"]  # One hidden ball: do not teleport it with the ramp.
    for e in (*task.search.definitions, by_id["reflector"]):
        if e.entity_id not in {"pad0", "pad1", "reflector"}:
            continue
        lo, hi = entity_bounds(e)
        assert lo[0] >= -0.395 - 1e-9 and hi[0] <= 0.395 + 1e-9
        assert lo[1] >= -0.795 and hi[1] <= 0.795
    entities = (*task.definitions, *task.search.definitions)
    spec = prepared_clutter()
    with_props, record = sample_background_clutter(entities, spec, seed, "CUP-BOUNCE-01")
    assert 3 <= len(record["objects"]) <= 5
    assert len({o["category"] for o in record["objects"]}) >= 2
    assert 1 <= sum(o["near"] for o in record["objects"]) <= 2
    for row in record["objects"]:
        a = np.array(row["bounds_xy_m"])
        for reserved in spec["reserved_xy_m"]:
            b = np.array(reserved)
            assert not (np.all(a[0] < b[1]) and np.all(a[1] > b[0]))
    assert len({e.entity_id for e in with_props}) == len(with_props)
    assert sample_background_clutter(entities, spec, seed, "CUP-BOUNCE-01") == (with_props, record)


def test_task_layout_changes_across_seeds():
    records = []
    for seed in range(20):
        task = layout_fixture()
        task.sample_combined_layout(seed)
        records.append(task.sampled["composite_layout"])
    for key in ("assembly_shift_xy_m", "pads", "boards"):
        assert len({repr(r[key]) for r in records}) == 20


def test_impossible_pad_region_is_rejected_instead_of_silently_accepted():
    task = layout_fixture()
    task.config.composite_layout.pad_regions_xy_m.pad0 = [[-0.5, 0.2], [-0.45, 0.3]]
    with pytest.raises(ValueError, match="cannot place supported separated pad0"):
        task.sample_combined_layout(1)


@pytest.mark.parametrize("combined", [False, True])
def test_source_sampling_only_changes_for_new_combined_layout(monkeypatch, combined):
    from rbench.task.tasks import cup_bounce

    source = OmegaConf.create(
        {
            "entities": [],
            "clutter": {"enabled": True},
            "placement_bounds": {"max_attempts": 64},
            "position_jitter_m": {"pad0": [0.01, 0.01, 0]},
        }
    )
    original = OmegaConf.to_container(source, resolve=True)
    monkeypatch.setattr(cup_bounce, "source_config", lambda task_id: source)
    monkeypatch.setattr(cup_bounce, "CupSearchTask", lambda config: SimpleNamespace(config=config))
    monkeypatch.setattr(cup_bounce.ReboundTask, "__init__", lambda self, config: None)
    config = OmegaConf.create(
        {"composite_layout": DOCUMENT["parameters"]["composite_layout"]} if combined else {}
    )
    task = CupBounceTask(config)
    for field, replacement in (("placement_bounds", None), ("position_jitter_m", {})):
        assert task.search.config[field] == (replacement if combined else original[field])


def test_reset_restores_resampled_static_fixtures_without_rebuilding_world():
    from rbench.task.base import ContinuousTask

    # Freeze assets and board orientation: only fixture positions change, which
    # does not itself trigger the runtime's asset/parameter scene rebuild check.
    old, task = layout_fixture(), layout_fixture()
    for candidate, seed in ((old, 3), (task, 17)):
        candidate.config.composite_layout.board_yaw_jitter_rad = 0
        candidate.sample_combined_layout(seed)
    previous = {e.entity_id: e for e in (*old.definitions, *old.search.definitions)}
    current = {e.entity_id: e for e in (*task.definitions, *task.search.definitions)}
    assert all(previous[n].parameters == current[n].parameters for n in current)
    static_ids = {"ramp", "collector", "pad0", "pad1"}
    poses = {n: (previous[n].position, (1, 0, 0, 0)) for n in static_ids}
    assert all(poses[n][0] != current[n].position for n in static_ids)
    context = SimpleNamespace(
        set_initial_pose=lambda name, position, orientation: poses.update(
            {name: (position, tuple(orientation))}
        )
    )
    task.search.reset = lambda context, rng: ContinuousTask.reset(task.search, context, rng)
    task.search.reset_state = lambda: None
    task.reset(context, None)
    for name in static_ids:
        assert poses[name] == (current[name].position, (1, 0, 0, 0))
    assert task.origins == {e.entity_id: e.position for e in task.definitions}
    assert task.loaded is False and task.load_since is None


def combined_scene_with_background(seed=5):
    task = layout_fixture()
    task.config.background_clutter = prepared_clutter()
    task.sampled["seed"] = seed
    task.sample_combined_layout(seed)
    return task, task.scene_spec()


def test_final_scene_enables_reports_for_background_relays_without_changing_task_props():
    task, scene = combined_scene_with_background()
    names = {row["entity_id"] for row in scene.sampled["background_clutter"]["objects"]}
    original = {e.entity_id: e for e in (*task.definitions, *task.search.definitions)}
    assert len(names) >= 3
    for entity in scene.entities:
        if entity.entity_id in names:
            assert entity.role == "movable"
            assert entity.parameters["passive_contacts"] is False
            assert entity.parameters["allow_sleep"] is False
            assert entity.parameters["robot_contact"] is True
            # Global tracking is enabled on the ball, not separately per relay.
            assert entity.parameters["collider_contacts"] is False
        else:
            assert entity == original[entity.entity_id]


@pytest.mark.parametrize("native", [False, True])
def test_two_background_relays_preserve_thrown_tool_history_and_fail_after_release(native):
    from rbench.env.scene.contacts import ContactPairs
    from rbench.task.base import TaskStatus
    from tests.unit.test_cup_bounce_stages import load, observe
    from tests.unit.test_cup_bounce_stages import scene as scored_scene
    from tests.unit.test_routing_indirect_contact import FakeNativeReader
    from tests.unit.test_routing_thrown_tool import step

    _, physical_scene = combined_scene_with_background()
    names = [row["entity_id"] for row in physical_scene.sampled["background_clutter"]["objects"]]
    first, second = names[:2]
    paths = {name: f"/World/Objects/{name}" for name in ("ball", first, second)}
    motion = {
        name: dict(velocity=[0, 0, 0], angular_velocity=[0, 0, 0], grasped=False) for name in paths
    }
    reader = ContactPairs(
        object(),
        entity_paths=paths,
        movable_paths=paths,
        robot_paths=("/World/Robot",),
        motion_reader=motion.__getitem__,
    )
    if native:
        reader._native_reader = FakeNativeReader()
    task, state = scored_scene()
    load(task, state)
    observe(task, state, 1.0)
    assert task.release_verified
    motion[first]["velocity"] = [1, 0, 0]
    step(reader, 1.01, [("/World/Robot/finger", paths[first] + "/handle")])
    motion[second]["velocity"] = [1, 0, 0]
    step(reader, 1.02, [(paths[first] + "/tip", paths[second] + "/handle")])
    history = step(reader, 1.03, [(paths[second] + "/tip", paths["ball"] + "/sphere")])
    assert history["ball"]["via_entity_ids"] == [first, second]
    state["robot_indirect_contact_history"] = history
    result = observe(task, state, 1.04)
    assert result.status == TaskStatus.FAILURE
    assert result.reason == "ball_manipulated_after_release"
    assert result.metrics["score_loaded"] == 20
