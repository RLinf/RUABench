from math import nan

import pytest

from rbench.runner import resolve_episode
from rbench.task.registry import create_task
from rbench.task.tasks.l_extract_01 import ExtractionModel, ExtractionTask

IDENTITY = ((1, 0, 0), (0, 1, 0), (0, 0, 1))


def sample(model, *, pour=False, valve=0, catch=True):
    return dict(
        time=model.time,
        work_speed=0,
        work_lifted=False,
        upright=0 if pour else 1,
        retained_capacity_ml=0 if pour else 100,
        pour_hits_separator=True,
        valve=valve,
        valve_hits_receiver=catch,
        lip=(0, 0, 1),
        pour_end=(0, 0, 0),
        outlet=(0, 0, 1),
        outlet_end=(0, 0, 0),
    )


@pytest.mark.parametrize("amount", [-0.1, 5.1, nan, float("inf")])
def test_invalid_precharge_rejected(amount):
    with pytest.raises(ValueError):
        ExtractionModel(initial_solvent_ml=amount)


@pytest.mark.parametrize("catch", [True, False])
def test_precharge_can_drain_without_creating_recovery_or_consuming_future_lower_phase(catch):
    model = ExtractionModel(initial_extracted=0.95, initial_solvent_ml=3)
    for _ in range(200):
        model.advance(0.01, sample(model, valve=0.035, catch=catch))
    assert model.received == model.target == model.lower_drained_ml == 0
    assert model.solvent_ml["receiver" if catch else "waste"] == pytest.approx(3)
    for _ in range(600):
        model.advance(0.01, sample(model, pour=True))
    assert model.received == pytest.approx(80)
    assert model.separator_lower_ml == pytest.approx(40)
    assert sum(model.volumes.values()) == pytest.approx(83)
    assert model.failure == ""


def test_settled_target_drain_leaves_clear_solvent_in_upper_phase():
    model = ExtractionModel(initial_extracted=0.95, initial_solvent_ml=3)
    for _ in range(600):
        model.advance(0.01, sample(model, pour=True))
    model.settled = 1
    for _ in range(1000):
        model.advance(0.01, sample(model, valve=0.035))
    assert model.target == pytest.approx(0.95 * 30 / 40)
    assert model.solvent_ml["separator"] == pytest.approx(3)
    assert model.solvent_ml["receiver"] == 0
    assert model.impurity == pytest.approx(0)
    for _ in range(2000):
        model.advance(0.01, sample(model, valve=0.035))
    assert model.solvent_ml["receiver"] == pytest.approx(3)
    assert sum(model.volumes.values()) == pytest.approx(83)
    assert model.failure == ""


def test_precharge_does_not_advance_sample_settling_or_change_lower_phase_recovery():
    baseline = ExtractionModel(initial_extracted=0.95)
    precharged = ExtractionModel(initial_extracted=0.95, initial_solvent_ml=3)
    for steps, actions in (
        (2000, {}),
        (600, {"pour": True}),
        (2000, {}),
        (1000, {"valve": 0.035}),
    ):
        for _ in range(steps):
            for model in (baseline, precharged):
                model.advance(0.01, sample(model, **actions))
            assert precharged.settled == pytest.approx(baseline.settled, abs=1e-12)
            assert precharged.target == pytest.approx(baseline.target, abs=1e-12)
            assert precharged.impurity == pytest.approx(baseline.impurity, abs=1e-12)
    assert precharged.solvent_ml["separator"] == pytest.approx(3)
    assert precharged.solvent_ml["receiver"] == 0


@pytest.mark.parametrize("task_id", ["L-EXTRACT-01", "C-EXTRACT-TITRATE"])
@pytest.mark.parametrize("seed", [0, 1, 7, 19])
def test_default_small_clear_meniscus_and_reset(task_id, seed):
    episode = resolve_episode({"task": task_id, "seed": seed})
    task = create_task(task_id, episode.task)
    assert task.model.volumes["separator"] == 3
    assert task.model.volumes["work"] == 80
    task.visual_state = {"entities": {"work": {"rotation": IDENTITY}}}
    commands = ExtractionTask.visual_commands(task)
    surface = next(
        c for c in commands if c.entity_id == "separator" and c.part_id == "liquid_surface"
    )
    assert surface.opacity == 0.04
    assert surface.color == (0.92, 0.96, 1)
    assert 0 < surface.translation[2] < 0.03
    assert task.model.target == task.model.received == 0
    task.model.move("separator", "receiver", 3)
    receiver = next(
        command
        for command in ExtractionTask.visual_commands(task)
        if command.entity_id == "receiver" and command.part_id == "liquid"
    )
    assert receiver.color == pytest.approx((0.92, 0.96, 1))
    assert receiver.opacity == pytest.approx(0.04)
    task._reset_process(0)
    assert task.model.solvent_ml["separator"] == 3


def test_composite_neutral_precharge_never_creates_acid_and_spill_preserves_ledgers():
    episode = resolve_episode({"task": "C-EXTRACT-TITRATE", "seed": 0})
    task = create_task("C-EXTRACT-TITRATE", episode.task)
    task.sample = lambda state: sample(task.model, valve=0.035)
    task._cup_under_burette = lambda state: False
    task._friction = lambda state, dt: None
    task.visual_commands = lambda: ()
    state = {
        "sim_time_s": 0,
        "entities": {
            "receiver": {"rotation": IDENTITY},
            "valve": {"angle_rad": 0},
            "separation_valve": {"angle_rad": 0.5},
        },
    }
    for _ in range(200):
        state["sim_time_s"] = task.model.time
        task.update(state, 0.01)
    assert task.species_ml["receiver"]["solvent"] == pytest.approx(3)
    assert task.acid_mol == task.aqueous_ml == task.organic_ml == 0
    assert task.model.target == 0
    state["entities"]["receiver"]["rotation"] = ((1, 0, 0), (0, -1, 0), (0, 0, -1))
    task.update(state, 0.01)
    assert task.species_ml["receiver"]["solvent"] == 0
    assert task.species_ml["waste"]["solvent"] == pytest.approx(3)
    snap = task.titration_snapshot()
    for key in [
        "neutral_solvent_balance_error_ml",
        "acid_equivalent_balance_error_mol",
        "aqueous_balance_error_ml",
        "organic_balance_error_ml",
    ]:
        assert snap[key] == pytest.approx(0, abs=1e-9)

    # The same cup then receives actual sample: the prior neutral drain must
    # neither consume its lower phase nor alter its acid equivalence.
    state["entities"]["receiver"]["rotation"] = IDENTITY
    task.sample = lambda state: sample(task.model, pour=True)
    for _ in range(600):
        state["sim_time_s"] = task.model.time
        task.update(state, 0.01)
    task.model.settled = 1
    task.sample = lambda state: sample(task.model, valve=0.035)
    for _ in range(1000):
        state["sim_time_s"] = task.model.time
        task.update(state, 0.01)
    assert task.aqueous_ml == pytest.approx(30)
    assert task.organic_ml == pytest.approx(0, abs=1e-10)
    assert task.acid_mol == pytest.approx(0.00015)
    assert task.titration.equivalence_ml == pytest.approx(3)
    assert task.species_ml["receiver"]["solvent"] == pytest.approx(0, abs=1e-10)
    for name, contents in task.species_ml.items():
        assert sum(contents.values()) == pytest.approx(task.model.volumes[name], abs=1e-9)


@pytest.mark.parametrize("seed", [3, 17, 101])
def test_random_pouring_and_valve_order_conserves_sample_and_solvent(seed):
    from random import Random

    rng = Random(seed)
    model = ExtractionModel(initial_extracted=0.95, initial_solvent_ml=3)
    for _ in range(3000):
        model.advance(
            rng.uniform(0.001, 0.05),
            sample(
                model, pour=rng.random() < 0.4, valve=rng.uniform(0, 0.05), catch=rng.random() < 0.8
            ),
        )
        assert sum(model.volumes.values()) == pytest.approx(83, abs=1e-8)
        assert sum(model.solvent_ml.values()) == pytest.approx(3, abs=1e-8)
        assert 0 <= model.target <= 0.95 + 1e-8
        assert 0 <= model.separator_lower_ml <= model.volumes["separator"]
        for name, amount in model.solvent_ml.items():
            assert -1e-8 <= amount <= model.volumes[name] + 1e-8
        assert model.failure == ""
