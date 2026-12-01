"""Native score lifecycle and SDK export; no simulator or asset download."""

from pathlib import Path

import pytest
from omegaconf import OmegaConf

from rbench.runtime.environment import EnvironmentSlot, RBenchEnvironment
from rbench.task.base import TaskResult, TaskStatus
from rbench.task.shared.scoring import reset_scoring, scored_evaluation


class ControlledTask:
    task_id = "R-FOAM-01"
    status = TaskStatus.RUNNING
    calls = 0
    facts = {
        "metered_dose_ml": 1.0,
        "metering_valid": True,
        "process_time_s": 60.0,
        "duration_s": 120.0,
        "first_safety_event_s": None,
    }

    @scored_evaluation
    def evaluate(self, state):
        self.calls += 1
        return TaskResult(self.status, metrics={"native": 7.0})

    @reset_scoring
    def reset(self, context=None, rng=None):
        self.calls = 0
        self.status = TaskStatus.RUNNING


@pytest.fixture
def task(monkeypatch):
    monkeypatch.setattr(
        "rbench.task.shared.scoring.collect_native_facts", lambda task, state: task.facts
    )
    return ControlledTask()


def test_evaluate_once_publishes_partial_and_preserves_native_metrics(task):
    result = task.evaluate({})
    assert task.calls == 1
    assert result.score == result.metrics["score_total"] == 50
    assert result.metrics["native"] == 7


@pytest.mark.parametrize("status, score", [(TaskStatus.FAILURE, 50), (TaskStatus.SUCCESS, 100)])
def test_terminal_score_freezes_without_rechecking_or_double_counting(task, status, score):
    task.status = status
    first = task.evaluate({})
    task.facts = {**task.facts, "process_time_s": 120}
    assert task.evaluate({}) is first
    assert task.calls == 1 and first.score == score


def test_same_object_reset_clears_partial_and_terminal_history(task):
    task.status = TaskStatus.SUCCESS
    assert task.evaluate({}).score == 100
    task.reset()
    task.facts = {**task.facts, "metered_dose_ml": 0, "process_time_s": 0}
    assert task.evaluate({}).score == 0
    assert task.calls == 1


def test_separate_tasks_do_not_share_progress(task):
    another = ControlledTask()
    another.facts = {**task.facts, "process_time_s": 0}
    assert task.evaluate({}).score == 50
    assert another.evaluate({}).score == 10


def test_native_scores_reach_info_without_changing_sparse_reward(task):
    running = task.evaluate({})
    task.status = TaskStatus.SUCCESS
    success = task.evaluate({})
    env = object.__new__(RBenchEnvironment)
    env.config = OmegaConf.create({"environment": {"simulation": {"physics_hz": 200}}})
    env.renderer, env.steps = None, 0
    env.slots = [
        EnvironmentSlot(i, 0, None, None, None, Path("."), None, result=result)
        for i, result in enumerate([running, success])
    ]
    assert env._info()["score"].tolist() == [50, 100]
    assert env._reward(env._info()["success"]).tolist() == [0.0, 1.0]
    assert env._reward(env._info()["success"]).tolist() == [0.0, 0.0]


def test_supplied_iron_keeps_composed_evaluation():
    from rbench.task.registry import task_config_path, tasks
    from rbench.task.tasks.conveyor_oxygen import _SuppliedIron
    from rbench.task.tasks.iron_oxygen_standalone import StandaloneIronOxygenTask

    authored = OmegaConf.load(task_config_path("R-IRON-OXYGEN-01"))
    fixture = next(entity for entity in authored.entities if entity.entity_id == "fixture")
    assert "handling_rules" not in authored.parameters
    assert "lid" not in fixture.parameters.support_contacts
    source = OmegaConf.create(
        {
            "drawer_ids": [],
            "fixture_slots_m": [],
            "timeout_s": 20.0,
            "entities": [
                {
                    "entity_id": "fixture",
                    "role": "movable",
                    "asset_id": "template/cuboid",
                    "position": [0.0, 0.0, 0.8],
                    "parameters": {"support_contacts": list(fixture.parameters.support_contacts)},
                }
            ],
        }
    )
    component = _SuppliedIron(source)
    assert tasks()["R-IRON-OXYGEN-01"] is StandaloneIronOxygenTask
    assert component.definitions[0].parameters["support_contacts"] == list(
        fixture.parameters.support_contacts
    )

    state = {"sim_time_s": 19.0, "entities": {"fixture": {"position": [0.0, 0.0, 0.8]}}}
    component.latest["success"] = True
    result = component.evaluate(state)
    assert (result.status, result.reason, result.score) == (
        TaskStatus.SUCCESS,
        "sustained_iron_oxidation",
        100,
    )
    assert "score_total" not in result.metrics
    assert "handling" not in component.state_fields()
    assert "_native_scored_terminal" not in vars(component)

    component.latest["success"] = False
    state["entities"]["fixture"]["position"][2] = 0.64
    dropped = component.evaluate(state)
    assert (dropped.status, dropped.reason, dropped.score) == (
        TaskStatus.FAILURE,
        "sample_dropped",
        0,
    )
