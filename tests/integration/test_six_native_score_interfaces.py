"""Current official-task evaluators expose scores; controlled CPU states."""

from copy import deepcopy

import pytest

from rbench.evaluation.native import task_score
from rbench.runner import resolve_episode
from rbench.task.registry import create_task
from rbench.task.shared.scoring import task_score_weights
from rbench.task.shared.scoring.native_progress import collect_native_facts
from rbench.task.shared.scoring.settlement_adapter import ProgressLedger
from rbench.task.tasks.w_u17 import WU17Scorer

TASKS = ["W-U14", "R-FOAM-01", "R-PICKLE-01", "R-ELECTRORECOVERY-01", "R-IRON-OXYGEN-01", "W-U17"]


@pytest.mark.parametrize("task_id", TASKS)
def test_current_native_evaluate_matches_independent_rubric(task_id):
    try:
        config = resolve_episode(task_id, seed=0)
    except FileNotFoundError as exc:
        pytest.skip("Official task metadata is required: " + str(exc))
    task = create_task(task_id, config.task)
    entities = {}
    definitions = getattr(task, "definitions", getattr(task, "_episode_entities", ()))
    for definition in definitions:
        params = definition.parameters
        entities[definition.entity_id] = {
            "position": list(definition.position),
            "rotation": [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
            "orientation_wxyz": [1.0, 0.0, 0.0, 0.0],
            "half_size": list(params.get("half_size", [0.02, 0.02, 0.02])),
            "velocity": [0.0, 0.0, 0.0],
            "link_velocity": [0.0, 0.0, 0.0],
            "angular_velocity": [0.0, 0.0, 0.0],
            "angle_rad": 0.0,
            "angular_velocity_rad_s": 0.0,
            "displacement_m": 0.0,
            "grasped": False,
            "grasped_source": "bilateral_contact",
            "contact_force_n": {"robot_n": 0.0, "left_finger_n": 0.0, "right_finger_n": 0.0},
            "support_contact_n": {},
        }
    state = {
        "sim_time_s": 0.0,
        "entities": entities,
        "robot": {},
        "contact_pairs": (),
        **task.state_fields(),
    }
    result = task.evaluate(state)
    if task_id == "W-U17":
        ledger = WU17Scorer("external-check")
        ledger.observe_native(task, state, episode_id="external-check", source="cpu-native")
    else:
        ledger = ProgressLedger(task_id, "external-check")
        ledger.observe(
            collect_native_facts(task, state), episode_id="external-check", source="cpu-native"
        )
    expected = ledger.settle(result.status, reason=result.reason)
    assert type(result.score) is int
    assert result.score == expected["score"] == result.metrics["score_total"]
    exported = task_score(result, task_score_weights(task))
    assert exported["total"] == expected["score"]
    assert exported["points"] == expected["components"]
    assert exported["weights"].keys() == exported["points"].keys()
    assert sum(exported["weights"].values()) == 100
    assert exported["completion_adjustment"] == expected["settlement_adjustment"]
    # Re-reading at the same physical time cannot create extra credit.
    assert task.evaluate(deepcopy(state)).score == result.score
