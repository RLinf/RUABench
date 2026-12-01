"""Extra clutter geometry contracts, not native scene or robot feasibility tests.

Most checks use real checked-in pool bounds with synthetic inert recipes and a
support envelope copied from task.yaml. The optional asset-metadata check also
resolves installed source recipes; neither fixture imports the full scene USD.
"""

from copy import deepcopy
from pathlib import Path

import numpy as np
import pytest
import yaml

from rbench.env.scene.scene_types import EntitySpec
from rbench.task.shared.background_clutter import (
    prepare_background_clutter,
    reset_background_clutter,
    sample_background_clutter,
)
from rbench.task.shared.clutter import bounds_after

TASK_PATH = Path(__file__).resolve().parents[2] / "rbench/task/config/TRACK-PACK-01/task.yaml"
DECLARATION = yaml.safe_load(TASK_PATH.read_text())
SPEC = DECLARATION["distractors"]
POOL_PATH = (TASK_PATH.parent / SPEC["pool"]).resolve()
POOL = yaml.safe_load(POOL_PATH.read_text())


def support_fixture():
    declared = next(e for e in DECLARATION["entities"] if e["entity_id"] == "table_support")
    # No scene import: only its declared conservative support envelope is tested.
    return EntitySpec(
        "table_support",
        "static",
        "template/compound",
        tuple(declared["position"]),
        dict(reuse_prim=True, half_size=declared["parameters"]["half_size"]),
    )


@pytest.fixture(scope="module")
def prepared_bounds():
    spec = {
        **deepcopy(SPEC),
        "assets": deepcopy(POOL["assets"]),
        "placement": deepcopy(POOL["placement"]),
    }
    spec["assets"] = [
        asset for asset in spec["assets"] if asset["name"] not in SPEC.get("exclude_assets", [])
    ]
    for entry in spec["assets"]:
        # Sampling uses measured bounds and stable orientations from the shared pool.
        # Synthetic recipes keep these unit tests independent of external assets.
        entry["entity"] = {
            "asset_id": "template/compound",
            "parameters": {"half_size": [0.01, 0.01, 0.01], "mass_kg": 0.1},
        }
        entry.pop("color_variants", None)
    return spec


def overlap_xy(first, second, margin=0.0):
    a, b = np.asarray(first), np.asarray(second)
    return bool(np.all(a[0] < b[1] + margin) and np.all(a[1] > b[0] - margin))


def assert_layout_contract(entities, record, spec):
    objects = record["objects"]
    assert 3 <= len(objects) <= 5
    assert len({obj["category"] for obj in objects}) >= 2
    names = [obj["entity_id"] for obj in objects]
    assert len(set(names)) == len(names)
    assert all(name.startswith("background_clutter_") for name in names)
    assert not set(names) & {f"obstacle{i}" for i in range(8)}
    assert not set(names) & {e["entity_id"] for e in DECLARATION["entities"]}
    by_id = {e.entity_id: e for e in entities}
    by_asset = {e["name"]: e for e in spec["assets"]}
    region = np.asarray(SPEC["regions"][0]["bounds_xy_m"])
    previous = []
    for obj in objects:
        box = np.asarray(obj["bounds_xy_m"])
        assert np.all(box[0] >= region[0]) and np.all(box[1] <= region[1])
        # The whole footprint is on the central slab, not its side-table notch.
        assert np.all(box[0] >= [-0.4, -1.75]) and np.all(box[1] <= [0.4, 1.75])
        for reserved in SPEC["reserved_xy_m"]:
            assert not overlap_xy(box, reserved, spec["placement"]["minimum_gap_m"] - 1e-9)
        for other in previous:
            assert not overlap_xy(box, other, spec["placement"]["minimum_gap_m"] - 1e-9)
        previous.append(box)
        entity = by_id[obj["entity_id"]]
        assert entity.role == "movable" and entity.parameters["robot_contact"]
        assert entity.parameters["passive_contacts"]
        assert not entity.parameters["collider_contacts"]
        assert not entity.parameters["support_contacts"]
        lo, _ = bounds_after(by_asset[obj["asset"]]["bounds_m"], obj["orientation_wxyz"])
        assert entity.position[2] + lo[2] == pytest.approx(0.801)
        assert np.linalg.norm(obj["orientation_wxyz"]) == pytest.approx(1)


@pytest.mark.parametrize("seed", range(100))
def test_extra_props_stay_off_task_workspaces(prepared_bounds, seed):
    entities, record = sample_background_clutter(
        (support_fixture(),), prepared_bounds, seed, "TRACK-PACK-01"
    )
    assert_layout_contract(entities, record, prepared_bounds)


def test_same_seed_repeats_and_different_seeds_vary(prepared_bounds):
    records = []
    for seed in range(16):
        first = sample_background_clutter(
            (support_fixture(),), prepared_bounds, seed, "TRACK-PACK-01"
        )
        again = sample_background_clutter(
            (support_fixture(),), prepared_bounds, seed, "TRACK-PACK-01"
        )
        assert first == again
        records.append(first[1])
    assert len({tuple(o["asset"] for o in r["objects"]) for r in records}) > 8
    assert len({tuple(tuple(o["position_m"]) for o in r["objects"]) for r in records}) == 16
    assert len({len(r["objects"]) for r in records}) == 3


def test_reset_restores_exact_sampled_prop_poses(prepared_bounds):
    from types import SimpleNamespace

    _, record = sample_background_clutter(
        (support_fixture(),), prepared_bounds, 14, "TRACK-PACK-01"
    )
    calls = []
    context = SimpleNamespace(set_initial_pose=lambda *args: calls.append(args))
    task = SimpleNamespace(sampled={"background_clutter": record})
    reset_background_clutter(task, context)
    assert calls == [
        (o["entity_id"], o["position_m"], o["orientation_wxyz"]) for o in record["objects"]
    ]


def test_installed_real_pool_metadata_uses_same_sampling_contract():
    missing = [a["asset"] for a in POOL["assets"] if not (POOL_PATH.parent / a["asset"]).is_file()]
    if missing:
        pytest.skip("External clutter recipe metadata not installed; bounds-only tests still run")
    spec = prepare_background_clutter(deepcopy(SPEC), TASK_PATH, task_id="TRACK-PACK-01")
    for seed in range(20):
        entities, record = sample_background_clutter(
            (support_fixture(),), spec, seed, "TRACK-PACK-01"
        )
        assert_layout_contract(entities, record, spec)


def scene_task_fixture(prepared_bounds, seed):
    """Keep the real composite SceneSpec path; only physical recipes are fixtures."""
    from omegaconf import OmegaConf

    from tests.unit.test_track_pack_stages import scene

    task, state = scene()
    task.config.background_clutter = OmegaConf.create(deepcopy(prepared_bounds))
    task.episode_seed = seed
    task.sampled = {"seed": seed}
    secondary_names = {"track", "low", "cart", *(f"wheel{i}" for i in range(4))}
    definitions = tuple(
        EntitySpec(
            name,
            "static" if name == "track" else "movable",
            "template/compound",
            tuple(body["position"]),
            {
                "half_size": body["half_size"],
                "support_contacts": list(body["support_contact_n"]),
            },
        )
        for name, body in state["entities"].items()
    )
    task.definitions = (
        support_fixture(),
        *(entity for entity in definitions if entity.entity_id not in secondary_names),
    )
    task.track.definitions = tuple(
        entity for entity in definitions if entity.entity_id in secondary_names
    )
    return task, state


@pytest.mark.parametrize("seed", [0, 2, 5, 14])
def test_scene_spec_wires_final_extra_props_without_turning_them_into_cargo(prepared_bounds, seed):
    task, _ = scene_task_fixture(prepared_bounds, seed)
    task.config.refresh_batched_wrench_pose = DECLARATION["parameters"][
        "refresh_batched_wrench_pose"
    ]
    source_definitions = deepcopy(task.track.definitions)
    cargo_ids = task.cargo_ids
    obstacle_ids, low_ids = task.track.obstacle_ids, task.track.low_ids
    scene = task.scene_spec()
    names = tuple(item["entity_id"] for item in scene.sampled["background_clutter"]["objects"])
    entities = {entity.entity_id: entity for entity in scene.entities}
    assert {
        name
        for name, entity in entities.items()
        if entity.parameters.get("refresh_batched_wrench_pose")
    } == {"cart", *task.corners}
    assert 3 <= len(names) <= 5
    assert task.track.background_collision_ids == names
    for part in ("cart", "wheel0", "wheel1", "wheel2", "wheel3"):
        parameters = entities[part].parameters
        assert set(names) <= set(parameters["support_contacts"])
        assert len(parameters["support_contacts"]) == len(set(parameters["support_contacts"]))
        assert not parameters.get("passive_contacts", False)
        if part.startswith("wheel"):
            assert "track" in parameters["support_contacts"]
    assert all(entities[name].parameters["passive_contacts"] for name in names)
    assert task.cargo_ids == cargo_ids
    assert task.track.obstacle_ids == obstacle_ids
    assert task.track.low_ids == low_ids
    assert set(names).isdisjoint((*cargo_ids, *obstacle_ids, *task.corners))
    assert task.track.definitions == source_definitions
    # Runtime calls this more than once while probing rays and building scenes.
    assert task.scene_spec() == scene


@pytest.mark.parametrize("part", ["cart", "wheel0", "wheel1", "wheel2", "wheel3"])
def test_final_sampled_props_are_real_train_collision_hazards(prepared_bounds, part):
    task, state = scene_task_fixture(prepared_bounds, 0)
    scene = task.scene_spec()
    name = scene.sampled["background_clutter"]["objects"][0]["entity_id"]
    assert not task.track.obstacle_contact(state)
    state["entities"][part]["support_contact_n"][name] = 0.021
    assert task.track.obstacle_contact(state)
    state["entities"][part]["support_contact_n"][name] = 0.0
    assert not task.track.obstacle_contact(state)


def assert_reserved(rectangle):
    rectangle = np.asarray(rectangle)
    assert any(
        np.all(np.asarray(reserved)[0] <= rectangle[0])
        and np.all(np.asarray(reserved)[1] >= rectangle[1])
        for reserved in SPEC["reserved_xy_m"]
    ), f"Workspace is not fully reserved: {rectangle}"


def test_reserved_regions_cover_full_train_sweep_conveyor_and_robot_base():
    atomic = yaml.safe_load((TASK_PATH.parent.parent / "TRACK-CLEAR-01/task.yaml").read_text())
    moving_parts = [
        item
        for item in atomic["entities"]
        if item["entity_id"] in {"cart", *(f"wheel{i}" for i in range(4))}
    ]
    source_center = np.asarray(atomic["parameters"]["center_xy_m"])
    # The outermost wheel centre, plus 30 mm wheel/body clearance, over a full lap.
    radius = max(
        np.linalg.norm(np.asarray(e["position"][:2]) - source_center) for e in moving_parts
    )
    center = np.array([-0.46, -0.49])
    assert_reserved([center - radius - 0.03, center + radius + 0.03])
    # Full belt length, including movement after the shipping deadline.
    tray = next(e for e in DECLARATION["entities"] if e["entity_id"] == "tray")
    assert_reserved([[tray["position"][0] - 0.2, -1.75], [tray["position"][0] + 0.2, 1.75]])
    robot = yaml.safe_load((TASK_PATH.parents[3] / "configs/robot.yaml").read_text())
    position = np.asarray(robot["position_m"][:2])
    assert_reserved([position - 0.17, position + 0.17])


def test_installed_carton_initial_envelope_and_jitter_are_reserved():
    from rbench.env.scene.assets import expand_entity
    from rbench.task.shared.background_clutter import entity_bounds
    from rbench.utils.config import read_document

    # Installed real carton recipes, still not a native USD/hinge sweep test.
    rows = DECLARATION["asset_pool"]["carton"]["carton3"]["entities"]
    if any(not (TASK_PATH.parent / row["asset"]).is_file() for row in rows.values()):
        pytest.skip("External carton recipe metadata not installed")
    jitter = np.asarray(DECLARATION["layout"]["native"]["randomization"]["carton_jitter_m"])
    for name, row in rows.items():
        spec = expand_entity({"entity_id": name, **row}, TASK_PATH, read_document, [])
        entity = EntitySpec(
            name, spec["role"], spec["asset_id"], tuple(spec["position"]), spec["parameters"]
        )
        low, high = entity_bounds(entity)
        assert_reserved([low[:2] - jitter, high[:2] + jitter])


@pytest.mark.parametrize("seed", [0, 1, 8, 31])
def test_downgraded_obstacles_cannot_keep_tall_recovery_reservations(seed):
    """Capture the real composite/source handoff, without external model loading."""
    from types import SimpleNamespace

    from omegaconf import OmegaConf

    from rbench.task.tasks.track_pack import TrackPackTask

    atomic = yaml.safe_load((TASK_PATH.parent.parent / "TRACK-CLEAR-01/task.yaml").read_text())
    config = OmegaConf.create({**atomic["parameters"], "entities": atomic["entities"]})
    original = OmegaConf.to_container(config, resolve=True)
    low_assets = {
        row["asset"]
        for row in atomic["entities"]
        if row["entity_id"] in config.obstacle_placement.obstacle_ids[5:]
    }
    captured = {}

    class SourceHandoffCaptured(Exception):
        pass

    def capture_source_configuration(actual_seed):
        assert actual_seed == seed
        captured.update(OmegaConf.to_container(task.track.config, resolve=True))
        raise SourceHandoffCaptured

    task = object.__new__(TrackPackTask)
    task.track_config = config
    task.track = SimpleNamespace(config=config, sample_episode=capture_source_configuration)
    with pytest.raises(SourceHandoffCaptured):
        task.sample_episode(seed)
    # The composite's temporary role reassignment must never mutate the atom.
    assert task.track.config is config
    assert OmegaConf.to_container(config, resolve=True) == original
    by_id = {row["entity_id"]: row for row in captured["entities"]}
    ids = captured["obstacle_placement"]["obstacle_ids"]
    assert len(ids) == 8 and set(ids) <= by_id.keys()
    tall_ids = {name for name in ids if by_id[name]["asset"] not in low_assets}
    assert len(tall_ids) in (3, 4)
    expected = {
        name: offsets
        for name, offsets in original["recovery_reserved_offsets_m"].items()
        if name in tall_ids
    }
    assert captured["recovery_reserved_offsets_m"] == expected
    if seed == 8:
        assert "obstacle4" in original["recovery_reserved_offsets_m"]
        assert "obstacle4" not in tall_ids
        assert "obstacle4" not in captured["recovery_reserved_offsets_m"]


def test_source_rail_poses_are_not_resampled_as_standalone_pickup_cargo():
    from random import Random

    from omegaconf import OmegaConf

    from rbench.task.tasks.carton_ship import CartonShipTask
    from rbench.task.tasks.track_pack import TrackPackTask

    task = object.__new__(TrackPackTask)
    task.cargo_ids = ("obstacle0", "obstacle1")
    # Separated on the rail, but closer than CARTON-SHIP's pickup clearance.
    # A different pickup-region rule must not reject the source rail layout.
    task.definitions = tuple(
        EntitySpec(name, "movable", "template/box", (x, 0, 0.84), {"half_size": [0.02] * 3})
        for name, x in zip(task.cargo_ids, (0.0, 0.07))
    )
    task.packing = OmegaConf.create(
        {"position_jitter_m": 0, "yaw_jitter_rad": 0, "pickup_gap_m": 0.04}
    )
    with pytest.raises(ValueError, match="could not sample separated cargo"):
        CartonShipTask.sample_pickup_poses(task, Random(7))
    rng = Random(7)
    before = rng.getstate()
    poses = task.sample_pickup_poses(rng)
    assert {name: value[0] for name, value in poses.items()} == {
        entity.entity_id: entity.position for entity in task.definitions
    }
    assert rng.getstate() == before
