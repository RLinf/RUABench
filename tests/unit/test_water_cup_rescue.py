"""Unit tests for sequential conveyor W-CUP-RESCUE-01 randomization and scoring."""

from math import atan2, cos, pi, sin
from types import SimpleNamespace

import pytest
from omegaconf import OmegaConf

from rbench.task.base import TaskStatus
from rbench.task.registry import task_config_path
from rbench.task.tasks import water_cup_rescue


def _load_task_config():
    raw = OmegaConf.load(task_config_path("W-CUP-RESCUE-01"))
    cfg = OmegaConf.merge(
        raw.parameters,
        {"entities": raw.entities, "timeout_s": raw.overrides.runtime.max_env_steps / 200.0},
    )
    return cfg


def _make_mock_task(monkeypatch, seed=0):
    mug = {
        "bounds_min_m": (-0.045, -0.032, 0.0),
        "bounds_max_m": (0.045, 0.032, 0.076),
        "handle_hole_outline_xz_m": [(-0.01, -0.01), (0.01, -0.01), (0.01, 0.01), (-0.01, 0.01)],
        "handle_hole_center_m": (0.0, 0.0, 0.0),
        "handle_half_thickness_m": 0.005,
        "handle_colliders": ["handle"],
    }
    rack = {
        "all_pegs": [
            {
                "collider": "rack_target_peg",
                "start_m": (-0.03, 0.0, 0.0),
                "axis": (-1.0, 0.0, 0.0),
                "length_m": 0.065,
                "radius_m": 0.004,
            },
            {
                "collider": "rack_component_01",
                "start_m": (0.03, 0.0, 0.0),
                "axis": (1.0, 0.0, 0.0),
                "length_m": 0.065,
                "radius_m": 0.004,
            },
        ],
    }
    monkeypatch.setattr(
        water_cup_rescue,
        "geometry",
        lambda code: rack if code == "H02" else dict(mug, review_id=code),
    )
    monkeypatch.setattr(
        water_cup_rescue,
        "_mug_recipe",
        lambda code: (
            f"mock/{code}",
            {"mass_kg": 0.25, "half_size": [0.045, 0.032, 0.076], "usd_path": f"{code}.usd"},
        ),
    )
    cfg = OmegaConf.create(
        {
            "required_dwell_s": 0.6,
            "timeout_s": 120.0,
            "cup_ids": ["cup0", "cup1"],
            "peg_names": ["rack_target_peg", "rack_component_01"],
            "mug_variants": ["M01", "M02", "M04"],
            "belt_speed_m_s": [0.012, 0.016],
            "departure_y_m": 0.65,
            "pickup_ready_y_m": -0.28,
            "cup_x_m": [0.09, 0.15],
            "lead_cup_y_m": [-0.30, -0.20],
            "cup_spacing_y_m": [0.34, 0.44],
            "cup_yaw_rad": [1.25, 1.85],
            "rack_x_m": [-0.20, -0.15],
            "rack_y_m": [0.18, 0.30],
            "rack_yaw_rad": [0.40, 0.70],
            "entities": [
                {
                    "entity_id": "conveyor",
                    "role": "conveyor",
                    "asset_id": "template/cuboid",
                    "position": [0.15, 0.0, 0.82],
                    "parameters": {"half_size": [0.14, 2.05, 0.02]},
                },
                {
                    "entity_id": "rack",
                    "role": "static",
                    "asset_id": "template/compound",
                    "position": [-0.175, 0.24, 0.792],
                    "parameters": {},
                    "prim_path": "/World/Rescue/rack",
                },
                {
                    "entity_id": "cup0",
                    "role": "movable",
                    "asset_id": "template/compound",
                    "position": [0.12, -0.28, 0.841],
                    "parameters": {"support_contacts": ["conveyor", "rack"]},
                    "prim_path": "/World/Rescue/cup0",
                },
                {
                    "entity_id": "cup1",
                    "role": "movable",
                    "asset_id": "template/compound",
                    "position": [0.12, -0.70, 0.841],
                    "parameters": {"support_contacts": ["conveyor", "rack"]},
                    "prim_path": "/World/Rescue/cup1",
                },
            ],
        }
    )
    task = water_cup_rescue.Task(cfg)
    task.sample_episode(seed)
    task.validate_config()
    return task


def _hanging_pose(cup_pos, yaw):
    c, s = cos(yaw), sin(yaw)
    return {
        "position": cup_pos,
        "rotation": ((c, -s, 0.0), (s, c, 0.0), (0.0, 0.0, 1.0)),
        "link_velocity": (0.0, 0.0, 0.0),
        "velocity": (0.0, 0.0, 0.0),
        "grasped": False,
        "support_contact_n": {},
        "support_contact_force_w": {},
        "contact_force_n": {"left_finger_n": 0.0, "right_finger_n": 0.0, "robot_n": 0.0},
    }


def _belt_pose(pos):
    return {
        "position": pos,
        "rotation": ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)),
        "link_velocity": (0.0, 0.014, 0.0),
        "velocity": (0.0, 0.014, 0.0),
        "grasped": False,
        "support_contact_n": {"conveyor": 2.45},
        "support_contact_force_w": {"conveyor": (0.0, 0.0, 2.45)},
        "contact_force_n": {"left_finger_n": 0.0, "right_finger_n": 0.0, "robot_n": 0.0},
    }


def _picked_pose(pos):
    return {
        "position": pos,
        "rotation": ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)),
        "link_velocity": (0.0, 0.0, 0.0),
        "velocity": (0.0, 0.0, 0.0),
        "grasped": True,
        "support_contact_n": {"conveyor": 0.0},
        "support_contact_force_w": {"conveyor": (0.0, 0.0, 0.0)},
        "contact_force_n": {"left_finger_n": 3.0, "right_finger_n": 3.0, "robot_n": 3.0},
    }


def _base_state(task):
    first, second = task.feed_order
    defs = {e.entity_id: e for e in task.definitions}
    return {
        "sim_time_s": 0.0,
        "robot": {"finger_gap": 0.08, "finger_mid_position": (-0.4, 0.0, 1.2)},
        "contact_pairs": [],
        "entities": {
            first: _belt_pose(defs[first].position),
            second: _belt_pose(defs[second].position),
            "rack": {
                "position": (0.0, 0.0, 1.0),
                "rotation": ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)),
                "velocity": (0.0, 0.0, 0.0),
            },
        },
    }


def test_randomization_varies_order_variants_and_stays_in_bounds(monkeypatch):
    orders = set()
    variant_pairs = set()
    rack_poses = set()
    speeds = set()
    for seed in range(12):
        task = _make_mock_task(monkeypatch, seed=seed)
        orders.add(task.feed_order)
        variant_pairs.add(tuple(task.cup_variants[c] for c in task.feed_order))
        defs = {e.entity_id: e for e in task.definitions}
        first, second = task.feed_order
        p1, p2 = defs[first].position, defs[second].position
        assert -0.30 <= p1[1] <= -0.20
        assert 0.34 <= p1[1] - p2[1] <= 0.44
        assert 0.09 <= p1[0] <= 0.15 and 0.09 <= p2[0] <= 0.15
        assert p1[2] == pytest.approx(0.841) and p2[2] == pytest.approx(0.841)
        assert len(set(task.cup_variants.values())) == 2
        rack = defs["rack"]
        assert -0.20 <= rack.position[0] <= -0.15
        assert 0.18 <= rack.position[1] <= 0.30
        q = rack.parameters["initial_orientation_wxyz"]
        yaw = 2 * atan2(q[3], q[0])
        assert 0.40 - 1e-9 <= yaw <= 0.70 + 1e-9
        rack_poses.add((round(rack.position[0], 4), round(rack.position[1], 4), round(yaw, 4)))
        speeds.add(round(task.belt_speed_m_s, 6))
    assert len(orders) == 2
    assert len(variant_pairs) >= 3
    assert len(rack_poses) >= 8
    assert len(speeds) >= 8


def test_reset_changes_only_rescue_instance_texture_wrap(monkeypatch, tmp_path):
    pytest.importorskip("pxr.Usd", reason="Texture overrides require OpenUSD")
    from pxr import Sdf, Usd, UsdGeom, UsdShade

    from rbench.env.scene.assets import bind_reference

    asset_path = tmp_path / "shared_mug.usda"
    source = Usd.Stage.CreateNew(str(asset_path))
    source.SetDefaultPrim(UsdGeom.Xform.Define(source, "/Asset").GetPrim())
    texture = UsdShade.Shader.Define(source, "/Asset/Texture")
    texture.CreateIdAttr("UsdUVTexture")
    texture.CreateInput("wrapS", Sdf.ValueTypeNames.Token).Set("clamp")
    missing = UsdShade.Shader.Define(source, "/Asset/MissingWrap")
    missing.CreateIdAttr("UsdUVTexture")
    source.GetRootLayer().Save()
    original = asset_path.read_bytes()

    task = _make_mock_task(monkeypatch)
    stage = Usd.Stage.CreateInMemory()
    sim = SimpleNamespace(stage=stage)
    objects = {}
    for name in (*task.config.cup_ids, "rack", "other_task_mug", "conveyor"):
        path = f"/World/{name}"
        bind_reference(stage, path, asset_path)
        objects[name] = SimpleNamespace(sim=sim, prim_path=path)
    context = SimpleNamespace(
        entity_specs={entity.entity_id: entity for entity in task.definitions},
        get=objects.__getitem__,
        set_initial_pose=lambda *_: None,
    )
    stage.SetEditTarget(stage.GetSessionLayer())
    task.reset(context, task.rng)

    exported = tmp_path / "stage.usda"
    stage.GetRootLayer().Export(str(exported))
    rendered = Usd.Stage.Open(str(exported))
    for name, obj in objects.items():
        is_rescue_asset = name in (*task.config.cup_ids, "rack")
        texture = UsdShade.Shader.Get(rendered, obj.prim_path + "/Texture")
        assert texture.GetInput("wrapS").Get() == "clamp"
        missing = UsdShade.Shader.Get(rendered, obj.prim_path + "/MissingWrap")
        if is_rescue_asset:
            assert texture.GetInput("wrapT").Get() == "repeat"
            assert missing.GetInput("wrapS").Get() == missing.GetInput("wrapT").Get() == "repeat"
        else:
            assert not texture.GetInput("wrapT")
            assert not missing.GetInput("wrapS") and not missing.GetInput("wrapT")
    assert asset_path.read_bytes() == original


def test_in_order_rescue_earns_progressive_subscores_and_succeeds(monkeypatch):
    task = _make_mock_task(monkeypatch, seed=0)
    first, second = task.feed_order
    state = _base_state(task)

    cmds = task.update(state, 0.05)
    assert len(cmds) == 1 and cmds[0].entity_id == "conveyor"
    assert task.evaluate(state).score == 0

    state["sim_time_s"] = 1.0
    state["entities"][first] = _picked_pose((0.12, -0.25, 1.05))
    res = task.evaluate(state)
    assert res.status == TaskStatus.RUNNING and res.score == 15

    state["sim_time_s"] = 2.0
    state["entities"][first] = _hanging_pose((-0.06, 0.0, 1.0), -pi / 2)
    state["contact_pairs"] = [
        (task.paths[first] + "/handle", task.paths["rack"] + "/rack_target_peg")
    ]
    res = task.evaluate(state)
    assert res.status == TaskStatus.RUNNING and res.score == 45

    state["sim_time_s"] = 3.0
    state["entities"][second] = _picked_pose((0.12, -0.20, 1.05))
    res = task.evaluate(state)
    assert res.status == TaskStatus.RUNNING and res.score == 60

    state["sim_time_s"] = 4.0
    state["entities"][second] = _hanging_pose((0.06, 0.0, 1.0), pi / 2)
    state["contact_pairs"].append(
        (task.paths[second] + "/handle", task.paths["rack"] + "/rack_component_01")
    )
    res = task.evaluate(state)
    assert res.status == TaskStatus.RUNNING and res.score == 85

    state["sim_time_s"] = 4.59
    assert task.evaluate(state).status == TaskStatus.RUNNING

    state["sim_time_s"] = 4.61
    res = task.evaluate(state)
    assert res.status == TaskStatus.SUCCESS
    assert res.reason == "both_cups_rescued_and_hanging"
    assert res.score == 100


def test_out_of_order_pickup_fails(monkeypatch):
    task = _make_mock_task(monkeypatch, seed=1)
    _, second = task.feed_order
    state = _base_state(task)
    task.update(state, 0.05)

    state["sim_time_s"] = 1.0
    state["entities"][second] = _picked_pose((0.12, -0.5, 1.05))
    res = task.evaluate(state)
    assert res.status == TaskStatus.FAILURE
    assert res.reason == "out_of_order_pickup"
    assert res.score == 0


def test_out_of_order_hang_fails(monkeypatch):
    task = _make_mock_task(monkeypatch, seed=2)
    first, second = task.feed_order
    state = _base_state(task)
    task.update(state, 0.05)

    state["sim_time_s"] = 1.0
    state["entities"][first] = _picked_pose((0.12, -0.25, 1.05))
    assert task.evaluate(state).status == TaskStatus.RUNNING

    # Put first cup down without hanging, pick second cup and hang second cup first.
    state["sim_time_s"] = 2.0
    state["entities"][first] = _hanging_pose((-0.3, -0.3, 0.84), 0.0)
    state["entities"][second] = _picked_pose((0.12, -0.2, 1.05))
    assert task.evaluate(state).status == TaskStatus.RUNNING

    state["sim_time_s"] = 3.0
    state["entities"][second] = _hanging_pose((-0.06, 0.0, 1.0), -pi / 2)
    state["contact_pairs"] = [
        (task.paths[second] + "/handle", task.paths["rack"] + "/rack_target_peg")
    ]
    res = task.evaluate(state)
    assert res.status == TaskStatus.FAILURE
    assert res.reason == "out_of_order_hang"


def test_missed_conveyor_window_and_dropped_cup_fail(monkeypatch):
    task = _make_mock_task(monkeypatch, seed=3)
    first, _ = task.feed_order
    state = _base_state(task)
    task.update(state, 0.05)
    state["sim_time_s"] = 5.0
    state["entities"][first]["position"] = (0.12, 0.66, 0.841)
    res = task.evaluate(state)
    assert res.status == TaskStatus.FAILURE
    assert res.reason == f"cup_missed_window:{first}"

    task2 = _make_mock_task(monkeypatch, seed=4)
    first2, _ = task2.feed_order
    state2 = _base_state(task2)
    task2.update(state2, 0.05)
    state2["sim_time_s"] = 2.0
    state2["entities"][first2]["position"] = (0.12, 0.0, 0.60)
    res2 = task2.evaluate(state2)
    assert res2.status == TaskStatus.FAILURE
    assert res2.reason == f"cup_lost:{first2}"


def test_task_yaml_config_is_well_formed():
    cfg = _load_task_config()
    assert list(cfg.cup_ids) == ["cup0", "cup1"]
    assert list(cfg.peg_names) == ["rack_target_peg", "rack_component_01"]
    assert set(cfg.mug_variants) == {"M01", "M04"}
