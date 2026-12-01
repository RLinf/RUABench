"""Actual formal task, constructed CPU poses/contact vectors, not robot exploits."""

from copy import deepcopy

import numpy as np
import pytest

from rbench.env.scene.objects import _rotation_matrix
from rbench.runner import resolve_episode
from rbench.task.registry import create_task


def create(seed=0):
    return create_task("DRAWER-DISPATCH-01", resolve_episode("DRAWER-DISPATCH-01", seed=seed).task)


def initial(task):
    entities = {}
    for definition in task.definitions:
        p = definition.parameters
        entities[definition.entity_id] = dict(
            position=list(definition.position),
            rotation=_rotation_matrix(p.get("initial_orientation_wxyz", (1, 0, 0, 0))),
            half_size=list(p.get("half_size", [0.02, 0.02, 0.02])),
            velocity=[0, 0, 0],
            angular_velocity=[0, 0, 0],
            grasped=False,
            contact_force_n={"robot_n": 0.0, "left_finger_n": 0.0, "right_finger_n": 0.0},
            support_contact_n={},
            support_contact_force_w={},
            displacement_m=0.0,
        )
    for name, drawer in task.drawer_for.items():
        entities[name]["support_contact_n"][drawer] = 0.9
        entities[name]["support_contact_force_w"][drawer] = [0, 0, 0.9]
    tray = entities["tray"]
    tray.update(
        velocity=[0, 0.004, 0],
        floor_z=tray["position"][2] + 0.008,
        support_contact_n={"conveyor": 1.0},
        support_contact_force_w={"conveyor": [0, 0, 1]},
    )
    return dict(sim_time_s=0.0, entities=entities)


def targets(task):
    return [
        next(n for n, tag in task.stock.items() if tag[0] == "tube"),
        next(n for n, tag in task.stock.items() if tag == ("carton", 3)),
    ]


def open_source(task, s, name, distance=0.27):
    drawer_id = task.drawer_for[name]
    definition = next(e for e in task.definitions if e.entity_id == drawer_id)
    drawer = s["entities"][drawer_id]
    previous = drawer["displacement_m"]
    axis = np.asarray(drawer["rotation"]) @ np.asarray(definition.parameters["axis"])
    delta = axis * (distance - previous)
    drawer["position"] = (np.asarray(drawer["position"]) + delta).tolist()
    drawer["displacement_m"] = distance
    for stock, source in task.drawer_for.items():
        if source == drawer_id:
            s["entities"][stock]["position"] = (
                np.asarray(s["entities"][stock]["position"]) + delta
            ).tolist()
    s["sim_time_s"] += 0.1
    task.evaluate(s)


def extract(task, s, name, lift=0.25):
    item = s["entities"][name]
    item["position"][2] += lift
    item["support_contact_n"][task.drawer_for[name]] = 0.0
    item["support_contact_force_w"][task.drawer_for[name]] = [0, 0, 0]
    s["sim_time_s"] += 0.1
    task.evaluate(s)


def load_and_dispatch(task, s, cargo=None):
    cargo = targets(task) if cargo is None else cargo
    tray = s["entities"]["tray"]
    for name, y in zip(cargo, [-0.065, 0.065]):
        item = s["entities"][name]
        item.update(
            rotation=np.eye(3).tolist(),
            grasped=False,
            velocity=[0, 0.004, 0],
            angular_velocity=[0, 0, 0],
            support_contact_n={"tray": 1.0},
            support_contact_force_w={"tray": [0, 0, 1.0]},
        )
        item["position"] = [
            tray["position"][0],
            tray["position"][1] + y,
            tray["floor_z"] + item["half_size"][2],
        ]
    s["sim_time_s"] += 0.1
    task.evaluate(s)
    s["sim_time_s"] += 0.7
    task.evaluate(s)
    delta = task.config.departure_y_m - tray["position"][1] + 0.001
    tray["position"][1] += delta
    tray["floor_z"] = tray["position"][2] + 0.008
    for name in cargo:
        s["entities"][name]["position"][1] += delta
    return task.evaluate(s)


@pytest.fixture(scope="module")
def template():
    return create()


def test_closed_drawers_direct_loading_has_no_verified_retrieval(template):
    task = deepcopy(template)
    s = initial(task)
    task.evaluate(s)
    result = load_and_dispatch(task, s)
    assert str(result.status) == "failure" and result.score < 100
    assert not any(task.retrieval.extracted(n) for n in targets(task))


@pytest.mark.parametrize("distance", [0.0, 0.01])
def test_closed_or_tiny_opening_cannot_certify_source_extraction(template, distance):
    task = deepcopy(template)
    s = initial(task)
    task.evaluate(s)
    for name in targets(task):
        open_source(task, s, name, distance)
        extract(task, s, name)
    result = load_and_dispatch(task, s)
    assert str(result.status) == "failure" and result.score < 100


@pytest.mark.parametrize("reverse", [False, True])
def test_exposed_source_then_exit_can_ship_in_either_order(template, reverse):
    task = deepcopy(template)
    s = initial(task)
    task.evaluate(s)
    for name in targets(task)[::-1] if reverse else targets(task):
        open_source(task, s, name)
        assert task.retrieval.progress[name]["source_accessible"]
        extract(task, s, name)
        assert task.retrieval.extracted(name)
    result = load_and_dispatch(task, s)
    assert str(result.status) == "success" and result.score == 100


def test_open_only_after_closed_source_exit_does_not_repair_history(template):
    task = deepcopy(template)
    s = initial(task)
    task.evaluate(s)
    for name in targets(task):
        extract(task, s, name)
        s["entities"][name]["position"] = [0.17, -0.15, 0.9]
        open_source(task, s, name)
    assert str(load_and_dispatch(task, s).status) == "failure"


def test_source_support_cannot_be_replaced_by_wrong_drawer_or_missing_force(template):
    task = deepcopy(template)
    s = initial(task)
    for name in targets(task):
        s["entities"][name]["support_contact_n"] = {"wrong_drawer": 0.9}
        s["entities"][name]["support_contact_force_w"] = {}
    task.evaluate(s)
    for name in targets(task):
        open_source(task, s, name)
        extract(task, s, name)
    assert str(load_and_dispatch(task, s).status) == "failure"


def test_new_sample_clears_source_history(template):
    task = deepcopy(template)
    s = initial(task)
    task.evaluate(s)
    name = targets(task)[0]
    open_source(task, s, name)
    extract(task, s, name)
    assert task.retrieval.extracted(name)
    task.sample_episode(0)
    assert not any(p["extracted"] for p in task.retrieval.progress.values())


@pytest.mark.parametrize("seed", [0, 1, 18])
def test_retrieval_uses_seeded_source_and_not_expert_fixed_opening(seed):
    task = create(seed)
    s = initial(task)
    task.evaluate(s)
    for name in targets(task):
        # Smaller than the expert's 0.27m, but these objects clear the physical cabinet front.
        open_source(task, s, name, distance=0.20)
        assert task.retrieval.progress[name]["source_accessible"]
        extract(task, s, name)
    assert str(load_and_dispatch(task, s).status) == "success"
