"""Native evaluators with controlled CPU states; no physics/exploit claim."""

import importlib.util
import json
from copy import deepcopy
from math import pi
from pathlib import Path

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from rbench.runner import resolve_episode
from rbench.task.registry import create_task


def helper(name):
    path = Path(__file__).parent / name
    spec = importlib.util.spec_from_file_location("bypass_" + path.stem, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def create(name):
    return create_task(name, resolve_episode(name, seed=0).task)


@pytest.fixture(scope="module")
def order_helpers(tmp_path_factory):
    folder = tmp_path_factory.mktemp("controlled-order-geometry")
    vertices = [[x, y, z] for x in [-0.02, 0.02] for y in [-0.015, 0.015] for z in [-0.025, 0.025]]
    (folder / "controlled-support.json").write_text(
        json.dumps(dict(frame="asset_root", units="m", vertices_m=vertices))
    )
    return helper("fixtures/wu14_controlled.py").build_helpers(
        Path(__file__).resolve().parents[2], folder
    )


@pytest.mark.parametrize(
    "case", ["skip_initial", "missing_return", "held_delivery", "legal_revision"]
)
def test_order_history_and_released_delivery(order_helpers, case):
    fixture, state_fn, step, prime, _ = order_helpers
    task = fixture()
    if case != "skip_initial":
        prime(task)
    s = state_fn(task, t=31.0, phase="revised")
    s["robot"] = {}
    if case == "missing_return":
        s["entities"]["part1"]["position"][0] += 0.2
    if case == "held_delivery":
        s["entities"]["part0"]["grasped"] = True
        s["entities"]["part0"]["contact_force_n"].update(
            robot_n=0.4, left_finger_n=0.2, right_finger_n=0.2
        )
        # W-U14 rejects real robot contact pairs, not an isolated abstract grasp flag.
        s["contact_pairs"].append((task.paths["part0"], task.robot_path + "/panda_leftfinger"))
    step(task, s)
    s["sim_time_s"] = 31.5
    result = step(task, s)
    assert (str(result.status) == "success") == (case == "legal_revision")
    if case != "legal_revision":
        assert result.score < 100


@pytest.fixture(scope="module")
def channel_template():
    return create("W-U17")


@pytest.mark.parametrize("case", ["no_reveal", "covered", "held", "legal_no_grasp"])
def test_channels_reject_shortcuts_but_allow_legal_non_grasp_route(channel_template, case):
    task, s, _ = helper("test_success_audit_wu17_native.py").fixture_from_resolved_task(
        channel_template
    )
    if case != "no_reveal":
        task.update(s, 0.005)
        s["sim_time_s"] = 0.25
        task.update(s, 0.005)
    if case == "covered":
        carrier = task.carriers[0].entity_id
        s["entities"]["lid" + carrier.removeprefix("carrier")]["position"] = [
            *s["entities"][carrier]["position"][:2],
            s["entities"][carrier]["position"][2] + task.config.lid_root_height_m,
        ]
    if case == "held":
        item = s["entities"]["part0"]
        item["grasped"] = True
        item["contact_force_n"].update(left_finger_n=0.2, right_finger_n=0.2, robot_n=0.4)
    task.evaluate(s)
    s["sim_time_s"] += 0.5
    result = task.evaluate(s)
    assert (str(result.status) == "success") == (case == "legal_no_grasp")
    if case != "legal_no_grasp":
        assert result.score < 100


def test_syringe_does_not_redose_previous_travel_and_retraction_is_device_invalid():
    task = create("R-FOAM-01")
    model = task.model
    model.advance(0.005, dict(pump_q_m=0.001, hand_contact=True))
    dose = model.metered_ml
    assert dose > 0
    model.advance(0.005, dict(pump_q_m=0.0009, hand_contact=True))
    model.advance(0.005, dict(pump_q_m=0.001, hand_contact=True))
    assert model.metered_ml == dose
    model.advance(0.005, dict(pump_q_m=0.0, hand_contact=True))
    assert model.failure == "manual_plunger_retraction"
    with pytest.raises(RuntimeError):
        task.evaluate({})


def test_syringe_unforced_travel_is_not_a_successful_or_ranked_episode():
    task = create("R-FOAM-01")
    task.model.advance(0.005, dict(pump_q_m=0.001, hand_contact=False))
    assert task.model.failure == "uncommanded_plunger_motion"
    with pytest.raises(RuntimeError):
        task.evaluate({})


def delivered_plate_state(task):
    specs = {e.entity_id: e for e in task.scene_spec().entities}
    entities = {
        name: dict(
            position=list(specs[name].position),
            rotation=np.eye(3).tolist(),
            orientation_wxyz=[1.0, 0.0, 0.0, 0.0],
            velocity=[0, 0, 0],
            angular_velocity=[0, 0, 0],
            grasped=False,
            contact_force_n=dict(robot_n=0.0, left_finger_n=0.0, right_finger_n=0.0),
        )
        for name in [task._plate_id, task._bath_id, task._tray_id]
    }
    plate, tray = entities[task._plate_id], entities[task._tray_id]
    plate["support_contact_n"] = {task._tray_id: 1.0}
    for flip in [-1.0, 1.0]:
        flatten = np.array([[1, 0, 0], [0, 0, -flip], [0, flip, 0]])
        for yaw in np.linspace(0, pi, 73):
            rz = np.array(
                [[np.cos(yaw), -np.sin(yaw), 0], [np.sin(yaw), np.cos(yaw), 0], [0, 0, 1]]
            )
            rotation = rz @ flatten
            points = np.asarray(task.delivery_corners) @ rotation.T
            shift = -(points.max(0) + points.min(0)) / 2
            shift[2] = task._tray_floor + 0.003 - points[:, 2].min()
            plate.update(
                rotation=rotation.tolist(),
                orientation_wxyz=Rotation.from_matrix(rotation).as_quat()[[3, 0, 1, 2]].tolist(),
                position=(np.asarray(tray["position"]) + shift).tolist(),
            )
            s = dict(sim_time_s=0.0, entities=deepcopy(entities))
            task._refresh_delivery(s)
            if task.is_delivered:
                return s
    raise AssertionError(
        "Native plate delivery pose not constructed; do not invent chemistry evidence"
    )


def test_pickling_requires_material_processing_and_released_delivery():
    task = create("R-PICKLE-01")
    s = delivered_plate_state(task)
    task.evaluate(s)
    s["sim_time_s"] += 0.7
    assert str(task.evaluate(s).status) == "running"
    # Controlled full-wet exposure; the native material model integrates the chemistry.
    while (
        not task.model.failure
        and not task.model.observe()["material_ready"]
        and task.model.time_s < 90
    ):
        task.model.advance(0.05, np.ones(len(task.samples)))
    task.latest = task.model.observe()
    assert task.latest["material_ready"]
    s["sim_time_s"] = task.model.time_s
    s["entities"][task._plate_id]["grasped"] = True
    assert str(task.evaluate(s).status) == "running"
    s["sim_time_s"] += 0.7
    assert str(task.evaluate(s).status) == "running"
    s["entities"][task._plate_id]["grasped"] = False
    s["sim_time_s"] += 0.002
    task.evaluate(s)
    s["sim_time_s"] += 0.705
    result = task.evaluate(s)
    assert str(result.status) == "success" and result.score == 100


def test_electro_allows_early_exploration_but_requires_quality_and_release():
    task = create("R-ELECTRORECOVERY-01")
    s = {
        "entities": {
            "knife_switch": dict(
                angle_rad=pi / 2,
                angular_velocity_rad_s=0.0,
                grasped=False,
                contact_force_n=dict(left_finger_n=0.0, right_finger_n=0.0),
            )
        }
    }
    task.circuit_closed = False
    task.off_since_s = task.model.time_s
    task.switch_events.append(dict(closed=False))
    task.evaluate(s)
    task.model.step(2.0, enabled=False)
    assert str(task.evaluate(s).status) == "running"
    task.circuit_closed = True
    task.model.step(75.0, enabled=True)
    task.circuit_closed = False
    task.off_since_s = task.model.time_s
    task.evaluate(s)
    task.model.step(2.0, enabled=False)
    switch = s["entities"]["knife_switch"]
    switch.update(grasped=True, contact_force_n=dict(left_finger_n=0.2, right_finger_n=0.2))
    assert str(task.evaluate(s).status) == "running"
    switch.update(grasped=False, contact_force_n=dict(left_finger_n=0.0, right_finger_n=0.0))
    task.evaluate(s)
    task.model.step(2.0, enabled=False)
    result = task.evaluate(s)
    assert str(result.status) == "success" and result.score == 100
