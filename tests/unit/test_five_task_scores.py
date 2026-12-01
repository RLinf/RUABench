"""Exercise native score transitions using controlled task states."""

from functools import partial
from math import pi
from types import SimpleNamespace

import pytest

from rbench.task.base import TaskStatus
from rbench.task.tasks.basket_recovery import BasketRecoveryTask
from rbench.task.tasks.book_extract import BookExtractTask
from rbench.task.tasks.extraction_titration import SampleBurette
from rbench.task.tasks.extraction_titration import Task as CombinedTask
from rbench.task.tasks.l_extract_01 import ExtractionModel
from rbench.task.tasks.l_extract_01 import Task as ExtractionTask
from rbench.task.tasks.l_titrate_01 import BuretteConfig, BuretteModel
from rbench.task.tasks.l_titrate_01 import Task as TitrationTask


def body(position, **fields):
    return dict(
        {
            "position": list(position),
            "orientation_wxyz": (1, 0, 0, 0),
            "rotation": ((1, 0, 0), (0, 1, 0), (0, 0, 1)),
            "velocity": (0, 0, 0),
            "angular_velocity": (0, 0, 0),
            "link_velocity": (0, 0, 0),
            "grasped": False,
        },
        **fields,
    )


def closed_valve():
    return dict(
        angle_rad=0.0,
        angular_velocity_rad_s=0.0,
        grasped=False,
        handle_position=(0, 0, 0.8),
        contact_force_n={"left_finger_n": 0.0, "right_finger_n": 0.0},
    )


def snapshot(entities, **fields):
    return dict(
        sim_time_s=0.0, entities=entities, robot={"finger_mid_position": (1, 0, 1)}, **fields
    )


def finish_mixing(model):
    model.mixed_ml = model.equivalence_ml
    model.reservoir_ml = model.config.initial_burette_ml - model.mixed_ml


def collected_sample():
    model = ExtractionModel(initial_extracted=0.95)
    model.volumes.update(work=0.0, receiver=32.0, separator=48.0)
    model.received, model.drained = 80.0, 32.0
    model.target, model.settled = 0.8, 1.0
    return model


def titration_ready():
    task = object.__new__(TitrationTask)
    task.model = BuretteModel()
    task.process_config = task.model.config
    finish_mixing(task.model)
    task.receiver_vessel = {"rim_m": 0.10, "floor_m": 0.0025, "access_radius_m": 0.03}
    task.fixture_parts = {"outlet": {"half_size": (0.002, 0.002, 0.002)}}
    task.outlet_local = (0, 0, 0.13)
    task.by_id = {}
    task.receiver_lost = False
    task._terminal = task.stable_since_s = None
    task.initial_receiver_ml = 60.0
    task.max_dt_s = 0.005
    task.timeout_s, task.dwell_s = 240.0, 0.5
    task.release_contact_n, task.release_distance_m, task.max_closed_speed = 0.1, 0.08, 0.05
    return task, snapshot(
        {"burette": body((0, 0, 0.8)), "receiver": body((0, 0, 0.8)), "valve": closed_valve()}
    )


def extraction_ready():
    task = object.__new__(ExtractionTask)
    task.config = SimpleNamespace(
        receiver_id="receiver",
        separator_id="separator",
        work_ids=["work"],
        valve_id="valve",
        variant=0,
        required_dwell_s=0.5,
        entities=[{"entity_id": "receiver", "parameters": {"half_size": (0.025, 0.025, 0.04)}}],
    )
    task.definitions = [SimpleNamespace(entity_id="separator", position=(0, 0, 1), parameters={})]
    task._sampled_outlet = (0, 0, 0.95)
    task._declared_vessels = {
        "receiver": dict(access_radius_m=0.02, rim_m=0.08, floor_m=0, section_area_m2=pi * 0.02**2),
        "separator": {"profile_m": [(0, 0.004), (0.125, 0.016)]},
        "work": dict(shape="cylinder", inner_radius_m=0.02, rim_m=0.08, floor_m=0),
    }
    task.model = collected_sample()
    task.since = None
    ray_pos = (0, 0, 0.8)
    return task, snapshot(
        {
            "separator": body((0, 0, 1)),
            "receiver": body(ray_pos),
            "work": body((0.2, 0, 0.9)),
            "valve": closed_valve(),
        },
        rays={
            "outlet": {"entity_id": "receiver", "position": ray_pos},
            **{f"lip{i}": {"entity_id": None, "position": ray_pos} for i in range(4)},
        },
    )


def book_ready():
    task = object.__new__(BookExtractTask)
    task.config = SimpleNamespace(
        target_id="target", max_tilt_rad=pi / 4, upright_tilt_rad=pi / 18, required_dwell_s=0.5
    )
    task.protected_ids = ("neighbour",)
    task.since = None
    return task, snapshot(
        {
            "table_support": body((0, 0, 0.775), floor_z=0.8, half_size=(0.5, 0.5, 0.025)),
            "neighbour": body(
                (0, 0, 0.9), half_size=(0.04, 0.02, 0.10), support_contact_n={"table_support": 1}
            ),
            "target": body(
                (0, -0.3, 0.82),
                rotation=((1, 0, 0), (0, 0, -1), (0, 1, 0)),
                half_size=(0.04, 0.02, 0.10),
                support_contact_n={"table_support": 1},
            ),
        }
    )


def basket_ready():
    task = object.__new__(BasketRecoveryTask)
    task.config = SimpleNamespace(
        table_z_m=0.8, required_count=3, required_dwell_s=0.5, timeout_s=90.0, shot_count=5
    )
    names = [f"ball{i}" for i in range(task.config.shot_count)]
    task.sampled = {"shots": [{"object_id": name} for name in names]}
    task.basket = SimpleNamespace(
        parameters={"support_height_m": 0.008, "interior_half_size": (0.12, 0.1, 0.1)}
    )
    task.released, task.caught, task.missed = set(names[:3]), set(names[:3]), set()
    task.since = None
    balls = {
        name: body(
            ((i - 1) * 0.045, 0, 0.826), half_size=(0.018,) * 3, support_contact_n={"basket": 1}
        )
        for i, name in enumerate(names[:3])
    }
    return task, snapshot({"basket": body((0, 0, 0.8)), **balls})


def combined_ready():
    task = object.__new__(CombinedTask)
    task.config = SimpleNamespace(required_dwell_s=0.5)
    task.since = None
    task.model = collected_sample()
    task.aqueous_ml, task.organic_ml = 32.0, 0.0
    task.acid_c, task.organic_acid_c = 0.005, 0.003
    task.acid_mol = task.aqueous_ml * task.acid_c * 1e-3
    task.sample_spill_ml = 0.0
    task.species_ml = {
        "work": {"aqueous": 0, "organic": 0},
        "receiver": {"aqueous": 32, "organic": 0},
        "separator": {"aqueous": 8, "organic": 40},
        "waste": {"aqueous": 0, "organic": 0},
    }
    task.process_config = BuretteConfig()
    task.titration = SampleBurette(task.process_config)
    task.titration.initial_receiver_ml = task.aqueous_ml
    task.titration.equivalence_ml = (
        task.acid_mol / task.process_config.base_concentration_mol_l * 1e3
    )
    finish_mixing(task.titration)
    task.receiver_vessel = {"access_radius_m": 0.02, "rim_m": 0.06}
    task.by_id = {
        "receiver": SimpleNamespace(parameters={"half_size": (0.025, 0.025, 0.035), "mass_kg": 0.2})
    }
    task.fixture = SimpleNamespace(position=(0, 0, 0.8))
    task.outlet_local = (0, 0, 0.15)
    return task, snapshot(
        {
            "work": body((0.2, 0, 0.84)),
            "receiver": body(
                (0, 0, 0.835),
                support_contact_n={"titration_pad": 2},
                support_contact_force_w={"titration_pad": (0, 0, 2)},
                contact_force_n={"robot_n": 0, "left_finger_n": 0, "right_finger_n": 0},
            ),
            "titration_pad": body((0, 0, 0.79), floor_z=0.8),
            "separation_valve": closed_valve(),
            "valve": closed_valve(),
        },
        rays={"titrant_outlet": {"entity_id": "receiver"}},
    )


PREPARE = {
    TitrationTask.task_id: titration_ready,
    ExtractionTask.task_id: extraction_ready,
    BookExtractTask.task_id: book_ready,
    BasketRecoveryTask.task_id: basket_ready,
    CombinedTask.task_id: combined_ready,
}
TASKS = list(PREPARE)


@pytest.fixture
def prepare():
    return lambda task_id: PREPARE[task_id]()


@pytest.mark.parametrize("task_id", TASKS)
def test_progress_then_native_completion_settles_100(prepare, task_id):
    task, state = prepare(task_id)
    first = task.evaluate(state)
    assert first.status == TaskStatus.RUNNING
    assert first.score == (65 if task_id == "L-TITRATE-01" else 90)
    # Same timestamp, same score: evaluation is not an additive reward.
    for _ in range(5):
        assert task.evaluate(state).score == (65 if task_id == "L-TITRATE-01" else 90)
    state["sim_time_s"] = 0.501
    done = task.evaluate(state)
    assert done.status == TaskStatus.SUCCESS
    assert done.score == 100
    assert (
        sum(done.metrics["score_" + key] for key in task.subtask_weights)
        + done.metrics["score_completion_adjustment"]
        == 100
    )


@pytest.mark.parametrize("task_id,remaining", list(zip(TASKS, [55, 88, 60, 60, 70], strict=True)))
def test_current_condition_loss_revokes_points_and_restarts_dwell(prepare, task_id, remaining):
    task, state = prepare(task_id)
    assert task.evaluate(state).score == (65 if task_id == "L-TITRATE-01" else 90)
    state["sim_time_s"] = 0.1
    if task_id == "L-TITRATE-01":
        entity = state["entities"]["valve"]
        old = entity["grasped"]
        entity["grasped"] = True
        restore = partial(entity.__setitem__, "grasped", old)
    elif task_id == "L-EXTRACT-01":
        old = task.model.target
        task.model.target = 0.7
        restore = partial(setattr, task.model, "target", old)
    elif task_id == "BOOK-EXTRACT-01":
        entity = state["entities"][task.protected_ids[0]]
        old = entity["velocity"]
        entity["velocity"] = [0.03, 0, 0]
        restore = partial(entity.__setitem__, "velocity", old)
    elif task_id == "BASKET-RECOVER-01":
        entity = state["entities"][task.sampled["shots"][0]["object_id"]]
        old = entity["velocity"]
        entity["velocity"] = [0.035, 0, 0]
        restore = partial(entity.__setitem__, "velocity", old)
    else:
        entity = state["entities"]["receiver"]
        old = entity["grasped"]
        entity["grasped"] = True
        restore = partial(entity.__setitem__, "grasped", old)
    assert task.evaluate(state).score == remaining
    restore()
    state["sim_time_s"] = 0.2
    assert task.evaluate(state).score == (65 if task_id == "L-TITRATE-01" else 90)
    state["sim_time_s"] = 0.699
    assert task.evaluate(state).status == TaskStatus.RUNNING
    state["sim_time_s"] = 0.701
    assert task.evaluate(state).score == 100


@pytest.mark.parametrize(
    "task_id,key,weight", [("L-EXTRACT-01", "E1", 20), ("C-EXTRACT-TITRATE", "C1", 15)]
)
def test_native_success_settles_100_with_missing_progress_milestone(prepare, task_id, key, weight):
    task, state = prepare(task_id)
    task.model.received = 78.999
    first = task.evaluate(state)
    assert first.score == 90 - weight
    assert not first.metrics["subtask_" + key]
    state["sim_time_s"] = 0.501
    result = task.evaluate(state)
    assert result.status == TaskStatus.SUCCESS
    assert result.score == 100
    assert not result.metrics["subtask_" + key]
    assert result.metrics["score_" + key] == 0
    assert result.metrics["score_completion_adjustment"] == weight


def test_basket_failure_preserves_only_current_valid_balls(prepare):
    task, state = prepare("BASKET-RECOVER-01")
    state["entities"][task.sampled["shots"][0]["object_id"]]["velocity"] = [0.035, 0, 0]
    state["sim_time_s"] = task.config.timeout_s
    result = task.evaluate(state)
    assert result.status == TaskStatus.FAILURE
    assert result.reason == "round_finished"
    assert result.score == 60


def test_titration_terminal_score_remains_latched(prepare):
    task, state = prepare("L-TITRATE-01")
    state["entities"]["valve"]["grasped"] = True
    state["sim_time_s"] = task.timeout_s
    result = task.evaluate(state)
    assert result.status == TaskStatus.FAILURE
    assert result.score == 80
    state["entities"]["valve"]["grasped"] = False
    state["sim_time_s"] += 1
    assert task.evaluate(state) is result


def test_titration_placement_points_only_settle_at_terminal(prepare):
    task, state = prepare("L-TITRATE-01")
    result = task.evaluate(state)
    assert result.metrics["receiver_accepts"]
    assert result.metrics["score_T1"] == 0
    state["sim_time_s"] = 0.501
    result = task.evaluate(state)
    assert result.status == TaskStatus.SUCCESS
    assert result.metrics["score_T1"] == 25


@pytest.mark.parametrize("offset,points", [(0, 25), (0.2, 0)])
def test_titration_terminal_placement_uses_final_aperture(prepare, offset, points):
    task, state = prepare("L-TITRATE-01")
    assert task.evaluate(state).metrics["score_T1"] == 0
    state["entities"]["receiver"]["position"][0] += offset
    state["entities"]["valve"]["grasped"] = True
    state["sim_time_s"] = task.timeout_s
    result = task.evaluate(state)
    assert result.status == TaskStatus.FAILURE
    assert result.metrics["score_T1"] == points


@pytest.mark.parametrize(
    "target,impurity,points",
    [
        (0, 0, 0),
        (0.18, 0, 12),
        (0.36, 0, 25),
        (0.7, 0, 48),
        (0.719999, 0, 49),
        (0.72, 0, 50),
        (0.720001, 0, 50),
        (1, 0, 50),
        (0.36, 1.999999, 25),
        (0.8, 2, 0),
        (0.8, 2.1, 0),
    ],
)
def test_extraction_recovery_scales_progress_without_changing_success(
    prepare, target, impurity, points
):
    task, state = prepare("L-EXTRACT-01")
    task.model.target = target
    task.model.impurity = impurity
    result = task.evaluate(state)
    assert result.metrics["score_E2"] == points
    assert result.metrics["subtask_E2"] == (target > 0.72 and impurity < 2)
    assert result.score == 40 + points
    state["sim_time_s"] = 0.501
    result = task.evaluate(state)
    assert (result.status == TaskStatus.SUCCESS) == (target > 0.72 and impurity < 2)


def test_extraction_partial_progress_is_revoked_after_spill(prepare):
    task, state = prepare("L-EXTRACT-01")
    assert task.evaluate(state).metrics["score_E2"] == 50
    task.model.target = 0.36
    assert task.evaluate(state).metrics["score_E2"] == 25
    task.model.impurity = 2
    assert task.evaluate(state).metrics["score_E2"] == 0


@pytest.mark.parametrize("task_id", TASKS)
def test_audit_uses_native_points_without_advancing_predicates(prepare, task_id, monkeypatch):
    from scripts.reports.task_subtasks import assess

    task, state = prepare(task_id)
    if task_id == "L-EXTRACT-01":
        task.model.target = 0.36
    result = task.evaluate(state)
    monkeypatch.setattr(task, "evaluate", lambda *_: pytest.fail("report evaluated twice"))
    monkeypatch.setattr(task, "check_subtasks", lambda *_: pytest.fail("report checked twice"))
    row = assess(task_id, task, state, result)
    assert row["native_score"] == result.score
    assert row["subtotal_score"] + row["completion_adjustment"] == result.score
    for group in row["groups"]:
        key = group["id"]
        assert group["weight"] == task.subtask_weights[key]
        assert group["passed"] == result.metrics["subtask_" + key]
        assert group["score"] == result.metrics["score_" + key]
    if task_id == "L-EXTRACT-01":
        group = next(g for g in row["groups"] if g["id"] == "E2")
        assert not group["passed"] and group["score"] == 25
    if task_id == "L-TITRATE-01":
        group = next(g for g in row["groups"] if g["id"] == "T1")
        assert not group["passed"] and group["score"] == 0


def test_audit_retains_success_adjustment_for_missing_c1(prepare):
    from scripts.reports.task_subtasks import assess

    task, state = prepare("C-EXTRACT-TITRATE")
    task.model.received = 78
    task.evaluate(state)
    state["sim_time_s"] = 0.501
    result = task.evaluate(state)
    row = assess(task.task_id, task, state, result)
    assert row["native_score"] == 100
    assert row["subtotal_score"] == 85
    assert row["completion_adjustment"] == 15
    assert row["groups"][0]["score"] == 0
    assert not row["groups"][0]["passed"]
