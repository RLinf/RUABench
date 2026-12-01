"""Actual unmodified Task update/evaluate, with explicitly controlled CPU inputs."""

import json
from copy import deepcopy
from pathlib import Path
from threading import Event
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from rbench.runner import resolve_episode
from rbench.runtime.environment import EnvironmentSlot, RBenchEnvironment
from rbench.task.base import TaskResult, TaskStatus
from rbench.task.registry import create_task
from rbench.task.shared.rules import RuleInstance
from scripts.success_audit.wu17_scoring import WEIGHTS, ViolationCertificate, WU17Scorer


def fixture_from_resolved_task(actual_task, *, reveal_only_target_boxes=True):
    task = deepcopy(actual_task)
    identity = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
    entities = {}
    for spec in task.definitions:
        parameters = spec.parameters
        entities[spec.entity_id] = {
            "position": list(spec.position),
            "rotation": deepcopy(identity),
            "half_size": list(parameters.get("half_size", (0.02, 0.02, 0.02))),
            "velocity": [0.0, 0.0, 0.0],
            "angular_velocity": [0.0, 0.0, 0.0],
            "grasped": False,
            "contact_force_n": {"robot_n": 0.0, "left_finger_n": 0.0, "right_finger_n": 0.0},
            "support_contact_n": {},
            "support_contact_force_w": {},
        }
    from rbench.task.shared.rules import RuleInstance

    for item_index, slot_index in RuleInstance.solve(task.instance):
        carrier = task.carriers[slot_index]
        box = entities[carrier.entity_id]
        box["velocity"][1] = task.config.carrier_speed_m_s
        box["support_contact_n"]["belt_support"] = 1.0
        box["support_contact_force_w"]["belt_support"] = [0.0, 0.0, 1.0]
        item = entities["part" + str(item_index)]
        item["position"] = [
            *box["position"][:2],
            box["position"][2] + carrier.parameters["support_height_m"] + item["half_size"][2],
        ]
        item["velocity"][1] = task.config.carrier_speed_m_s
        item["support_contact_n"][carrier.entity_id] = 1.0
        item["support_contact_force_w"][carrier.entity_id] = [0.0, 0.0, 1.0]
    targets = {carrier.entity_id for carrier in task.carriers}
    parking = task.config.get("lid_parking_positions_m")
    for index in range(5):
        carrier_id = "carrier" + str(index)
        if not reveal_only_target_boxes or carrier_id in targets:
            entities["lid" + str(index)]["position"] = (
                list(parking[index]) if parking is not None else [-0.4, -0.5 + index * 0.22, 0.8]
            )
    task.since, task.completed, task.accepted, task.current = {}, {}, {}, {}
    task.outcome, task.last_speed = None, None
    task.revealed, task.inspection_since = {}, {}
    return (
        task,
        {"sim_time_s": 0.0, "entities": entities},
        {
            "fixture_only": True,
            "executed": False,
            "source": "Resolved fresh Task definitions and their declared geometry",
            "controlled_fields": [
                "pose",
                "rotation",
                "velocity",
                "angular_velocity",
                "grasped",
                "contact_force_n",
                "support_contact_n",
                "support_contact_force_w",
            ],
            "physics_evidence": False,
        },
    )


@pytest.fixture(scope="module")
def native_template():
    try:
        config = resolve_episode("W-U17", seed=0)
    except FileNotFoundError as exc:
        pytest.skip(
            "Install official W-U17 asset metadata before optional native checks: " + str(exc)
        )
    task = create_task("W-U17", config.task)
    task.validate_config()
    return task


def fixture(template, *, only_first=False):
    task, state, _ = fixture_from_resolved_task(template)
    if only_first:
        for i, j in RuleInstance.solve(task.instance)[1:]:
            state["entities"][f"part{i}"]["support_contact_n"][task.carriers[j].entity_id] = 0.0
    return task, state, WU17Scorer("controlled-seed0")


def advance(task, state, scorer, when):
    state["sim_time_s"] = when
    task.update(state, 0.005)
    result = task.evaluate(state)
    scorer.observe_native(
        task,
        state,
        episode_id=scorer.episode_id,
        source=f"controlled-native-update-evaluate@{when:.6f}s",
    )
    report = scorer.settle(result.status, reason=result.reason)
    assert result.score == report["score"]
    return result, report


def first_stable(template):
    task, state, scorer = fixture(template, only_first=True)
    advance(task, state, scorer, 0.0)
    advance(task, state, scorer, 0.25)
    result, score = advance(task, state, scorer, 0.75)
    assert str(result.status) == "running" and score["components"]["r3"] == 20
    return task, state, scorer


def test_original_html_rubric_is_preserved():
    path = Path(__file__).resolve().parents[1] / "fixtures/success_audit/rubrics.json"
    page = json.loads(path.read_text(encoding="utf-8"))["tasks"]["W-U17"]
    assert WEIGHTS == {row["id"]: row["max"] for row in page["rubric"]}
    assert sum(WEIGHTS.values()) == 100
    assert page["sourcecode"] is None


@pytest.mark.parametrize("elapsed,expected", [(0.495, 0), (0.500, 60), (0.505, 60)])
def test_native_three_target_lids_and_stable_dwell_not_all_five(native_template, elapsed, expected):
    task, state, scorer = fixture(native_template)
    advance(task, state, scorer, 0.0)
    _, early = advance(task, state, scorer, 0.245)
    assert early["components"]["r1"] == 0
    advance(task, state, scorer, 0.25)
    assert len(task.revealed) == 3
    assert set(task.revealed) == {carrier.entity_id for carrier in task.carriers}
    native, score = advance(task, state, scorer, 0.25 + elapsed)
    assert score["components"]["r1"] == 15
    assert score["components"]["r3"] == expected
    if expected:
        assert str(native.status) == "success" and score["score"] == 100
        assert score["components"]["r2"] == 0  # Legal route not observed to grasp rods.
        assert score["settlement_adjustment"] == 15
    else:
        assert str(native.status) == "running" and score["score"] == 15


def test_native_decoy_reveals_do_not_earn_target_reveal_points(native_template):
    task, state, scorer = fixture(native_template)
    targets = {carrier.entity_id for carrier in task.carriers}
    original = {entity.entity_id: entity for entity in native_template.definitions}
    for index in range(5):
        name = f"carrier{index}"
        if name in targets:
            state["entities"][f"lid{index}"]["position"] = list(original[f"lid{index}"].position)
        else:
            state["entities"][f"lid{index}"]["position"] = [-0.6, 2.0 + index, 0.8]
    advance(task, state, scorer, 0.0)
    _, score = advance(task, state, scorer, 0.25)
    assert set(task.revealed) == set(task.box_contents) - targets
    assert score["components"]["r1"] == 0


@pytest.mark.parametrize("bad", ["support", "robot_contact", "lid_reclosed"])
def test_current_stable_credit_revokes_and_requires_native_redwell(native_template, bad):
    task, state, scorer = first_stable(native_template)
    i, j = RuleInstance.solve(task.instance)[0]
    obj = state["entities"][f"part{i}"]
    carrier = task.carriers[j].entity_id
    old = deepcopy(state)
    key = f"part{i}_slot{j}"
    if bad == "support":
        obj["support_contact_n"][carrier] = 0.0
    elif bad == "robot_contact":
        obj["contact_force_n"]["robot_n"] = 0.1
    else:
        index = int(carrier.removeprefix("carrier"))
        state["entities"][f"lid{index}"]["position"] = list(
            next(
                entity.position
                for entity in native_template.definitions
                if entity.entity_id == f"lid{index}"
            )
        )
    _, failed_current = advance(task, state, scorer, 0.755)
    assert failed_current["components"]["r3"] == 0
    assert key in task.completed and key not in task.since
    state["entities"] = old["entities"]
    _, restored = advance(task, state, scorer, 0.760)
    assert restored["components"]["r3"] == 0
    _, one_step_short = advance(task, state, scorer, 1.255)
    assert one_step_short["components"]["r3"] == 0
    _, enough = advance(task, state, scorer, 1.260)
    assert enough["components"]["r3"] == 20


@pytest.mark.parametrize("drop_target,expected", [(False, 35), (True, 15)])
def test_ordinary_lost_failure_keeps_only_then_valid_partial(
    native_template, drop_target, expected
):
    task, state, scorer = first_stable(native_template)
    first_item = f"part{RuleInstance.solve(task.instance)[0][0]}"
    decoy = next(name for name, value in task.box_contents.items() if value["kind"] == "empty")
    state["entities"][first_item if drop_target else decoy]["position"][2] = 0.64
    native, score = advance(task, state, scorer, 0.8)
    assert str(native.status) == "failure" and native.reason == "object_lost"
    assert score["outcome"] == "FAIL" and score["score"] == expected
    # Native failure exits before refreshing current/since; reader rechecks seated.
    assert score["components"]["r3"] == (0 if drop_target else 20)
    with pytest.raises(ValueError, match="already terminal"):
        scorer.observe_native(task, state, episode_id=scorer.episode_id, source="late")


def grip_state(task, state, name="part0"):
    definitions = {entity.entity_id: entity for entity in task.definitions}
    obj = state["entities"][name]
    obj.update(grasped=True, grasped_source="bilateral_contact")
    obj["contact_force_n"].update(left_finger_n=0.2, right_finger_n=0.2, robot_n=0.4)
    obj["support_contact_n"] = {
        support: 0.0 for support in definitions[name].parameters["support_contacts"]
    }
    return obj


def test_bilateral_grip_support_separation_is_historical_and_not_double_counted(native_template):
    task, state, scorer = fixture(native_template)
    grip_state(task, state)
    for index in range(2):
        scorer.observe_native(
            task, state, episode_id=scorer.episode_id, source=f"controlled-grip{index}"
        )
    assert scorer.settle("running")["components"]["r2"] == 5
    obj = state["entities"]["part0"]
    obj["grasped"] = False
    obj["contact_force_n"].update(left_finger_n=0.0, right_finger_n=0.0, robot_n=0.0)
    obj["support_contact_n"]["table_support"] = 1.0
    scorer.observe_native(task, state, episode_id=scorer.episode_id, source="controlled-release")
    assert scorer.settle("running")["components"]["r2"] == 5


@pytest.mark.parametrize(
    "bad", ["heuristic", "one_finger_at_threshold", "still_supported", "missing_support"]
)
def test_grip_milestone_rejects_weak_or_missing_actual_evidence(native_template, bad):
    task, state, scorer = fixture(native_template)
    obj = grip_state(task, state)
    if bad == "heuristic":
        obj["grasped_source"] = "geometry_heuristic"
    elif bad == "one_finger_at_threshold":
        obj["contact_force_n"]["right_finger_n"] = 0.1
    elif bad == "still_supported":
        obj["support_contact_n"]["table_support"] = 0.02
    else:
        obj["support_contact_n"].pop("table_support")
    scorer.observe_native(
        task, state, episode_id=scorer.episode_id, source="controlled-negative-grip"
    )
    assert scorer.settle("running")["components"]["r2"] == 0


def test_optional_trusted_support_plane_is_checked_without_invented_lift_clearance(native_template):
    task, state, scorer = fixture(native_template)
    obj = grip_state(task, state)
    obj["extents"] = list(obj["half_size"])
    obj["position"][2] = 0.8 + obj["extents"][2]
    scorer.observe_native(
        task,
        state,
        episode_id=scorer.episode_id,
        source="controlled-at-plane",
        initial_support_planes_m={"part0": 0.8},
    )
    assert scorer.settle("running")["components"]["r2"] == 0
    obj["position"][2] += 0.005
    scorer.observe_native(
        task,
        state,
        episode_id=scorer.episode_id,
        source="controlled-above-plane",
        initial_support_planes_m={"part0": 0.8},
    )
    assert scorer.settle("running")["components"]["r2"] == 5


def test_missing_current_geometry_revokes_current_credit_not_history(native_template):
    task, _, scorer = first_stable(native_template)
    scorer.observe_native(
        task,
        {"sim_time_s": 0.8, "entities": {}},
        episode_id=scorer.episode_id,
        source="controlled-missing-snapshot",
    )
    score = scorer.settle("running")
    assert score["score"] == 15 and score["components"]["r3"] == 0
    assert score["native_progress"]["missing_native_inputs"]


def test_native_success_is_100_even_with_missing_strategy_specific_history():
    score = WU17Scorer("unobserved").settle("success")
    assert score["score"] == 100 and score["settlement_adjustment"] == 90
    assert score["components"] == {"r1": 0, "r2": 0, "r3": 0, "finish": 10}


def test_confirmed_external_violation_latches_zero_and_overrides_success():
    scorer = WU17Scorer("guard-test")
    certificate = ViolationCertificate(
        "direct_state_injection",
        source="controlled-command-log",
        evidence="Controlled test certificate: forbidden direct pose write recorded.",
        confirmed=True,
        sim_time_s=1.0,
    )
    assert scorer.settle("success", violations=[certificate])["score"] == 0
    assert scorer.settle("success")["score"] == 0
    assert WU17Scorer("new-episode").settle("success")["score"] == 100


def test_suspicion_and_reason_text_are_not_hacking(native_template):
    task, state, scorer = first_stable(native_template)
    pending = ViolationCertificate("teleport_bypass", confirmed=False)
    score = scorer.settle("failure", reason="suspected unusual motion", violations=[pending])
    assert score["score"] == 35 and not score["confirmed_violations"]
    assert len(score["pending_unconfirmed_violations"]) == 1


@pytest.mark.parametrize("ordinary", ["object_lost", "missed_window", "timeout"])
def test_ordinary_failures_cannot_be_passed_as_hacking_certificates(ordinary):
    with pytest.raises(ValueError, match="Ordinary failure"):
        WU17Scorer("normal-fail").settle("failure", violations=[ViolationCertificate(ordinary)])


def test_infrastructure_invalid_is_unranked_with_partial_diagnostics(native_template):
    _, _, scorer = first_stable(native_template)
    result = scorer.settle("failure", infra_invalid=True)
    assert result["score"] is None and result["outcome"] == "INFRA_INVALID"
    assert result["earned_partial_score"] == 35


def test_reset_does_not_carry_old_history_or_accept_wrong_episode(native_template):
    task, state, scorer = first_stable(native_template)
    with pytest.raises(ValueError, match="Episode changed"):
        scorer.observe_native(task, state, episode_id="reset", source="new-episode")
    assert WU17Scorer("reset").settle("running")["score"] == 0
    task.episode_seed += 1
    with pytest.raises(ValueError, match="seed changed"):
        scorer.observe_native(task, state, episode_id=scorer.episode_id, source="silent-reset")


def test_same_native_task_same_seed_reset_uses_new_caller_episode_ledger(native_template):
    from random import Random

    task, state, old_scorer = first_stable(native_template)
    original_seed = task.episode_seed
    reset_calls = []

    class ControlledResetContext:
        def set_initial_pose(self, name, position, orientation):
            reset_calls.append(name)
            state["entities"][name]["position"] = list(position)

    task.reset(ControlledResetContext(), Random(original_seed))
    state["sim_time_s"] = 0.0
    assert task.episode_seed == original_seed  # Seed alone cannot identify a reset.
    assert reset_calls and not task.revealed and not task.since and not task.completed
    replacement = WU17Scorer("same-seed-new-episode")
    replacement.observe_native(
        task,
        state,
        episode_id=replacement.episode_id,
        source="actual-native-reset-controlled-context",
    )
    assert replacement.settle("running")["score"] == 0
    assert old_scorer.settle("running")["score"] == 35  # Caller must replace the old ledger.


def actual_runtime_terminal_branch(status, *, at_budget=True, retain_expert_success=False):
    """Run one offline executor step with a controlled physics clock and native result."""
    env = object.__new__(RBenchEnvironment)
    env.config = SimpleNamespace(
        environment=SimpleNamespace(
            simulation=SimpleNamespace(physics_hz=200), camera=SimpleNamespace(frequency_hz=20)
        ),
        run=SimpleNamespace(
            mode="offline", control_hz=20, max_lag_s=1, max_env_steps=1 if at_budget else 2
        ),
    )
    slot = EnvironmentSlot(
        0,
        0,
        SimpleNamespace(),
        None,
        None,
        Path("."),
        None,
        outcome="running",
        state={"sim_time_s": 0.0},
        expert=SimpleNamespace(failure=None),
        motion=SimpleNamespace(status="idle", cancel=Mock()),
    )
    env.slots = [slot]
    env.steps = 0
    env.stop = Event()
    env.cancelled = set()
    env.expert_enabled = True
    env.finish_expert_after_success = retain_expert_success
    env.profiled = False
    env.agent = env.planner_pool = env.renderer = env.dataset_recorder = None
    env.request_expert = Mock()
    env._update_controls = Mock()
    env.event = Mock()
    env.snapshot_slot = Mock(return_value=TaskResult(TaskStatus(status), "original_native_result"))

    def physics_step(dt):
        env.steps += 1
        slot.state["sim_time_s"] = env.steps * dt

    env._step_physics = physics_step
    next(env._iterations())
    env.snapshot_slot.assert_called_once_with(slot, include_contact_history=False, evaluate=True)
    finished = [
        call.kwargs
        for call in env.event.call_args_list
        if call.kwargs["type"] == "environment_finished"
    ]
    assert [event["outcome"] for event in finished] == ([] if slot.active else [slot.outcome])
    return slot


def test_actual_runtime_timeout_preserves_native_running_and_settles_partial_failure(
    native_template,
):
    _, _, scorer = first_stable(native_template)
    slot = actual_runtime_terminal_branch("running")
    assert slot.active is False and slot.outcome == "timeout"
    assert str(slot.result.status) == "running"
    score = scorer.settle(
        slot.result.status, reason=slot.result.reason, runtime_outcome=slot.outcome
    )
    assert score["native_status"] == "running" and score["runtime_outcome"] == "timeout"
    assert score["native_reason"] == "original_native_result"
    assert score["outcome"] == "FAIL" and score["score"] == 35
    assert not score["confirmed_violations"]


def test_timeout_is_terminal_on_repeat_without_resubmitted_runtime_event(native_template):
    task, state, scorer = first_stable(native_template)
    first = scorer.settle("running", reason="not_yet_native_success", runtime_outcome="timeout")
    repeated = scorer.settle("running", reason="later_ignored_reason")
    assert repeated["score"] == first["score"] == 35
    assert repeated["outcome"] == "FAIL" and repeated["runtime_outcome"] == "timeout"
    assert repeated["native_reason"] == "not_yet_native_success"
    with pytest.raises(ValueError, match="already terminal"):
        scorer.observe_native(task, state, episode_id=scorer.episode_id, source="post-timeout")
    with pytest.raises(ValueError, match="terminal result cannot be replaced"):
        scorer.settle("success")


def test_actual_last_step_success_and_retained_expert_success_get_100():
    for retain in [False, True]:
        slot = actual_runtime_terminal_branch("success", retain_expert_success=retain)
        assert slot.outcome == ("timeout" if retain else "success")
        assert str(slot.result.status) == "success"
        runtime = "timeout" if slot.outcome == "timeout" else None
        score = WU17Scorer("deadline-success").settle(slot.result.status, runtime_outcome=runtime)
        assert score["score"] == 100 and score["outcome"] == "SUCCESS"
    # The retained expert may have already reported native success while active.
    earlier = actual_runtime_terminal_branch("success", at_budget=False, retain_expert_success=True)
    assert earlier.active and earlier.outcome == "running"
    ledger = WU17Scorer("retained-success")
    assert ledger.settle(earlier.result.status)["score"] == 100
    later = actual_runtime_terminal_branch("success", retain_expert_success=True)
    assert later.outcome == "timeout"
    final = ledger.settle(later.result.status, runtime_outcome="timeout")
    assert final["score"] == 100 and final["runtime_outcome"] == "timeout"
    assert ledger.settle("success")["runtime_outcome"] == "timeout"


def test_reason_text_timeout_without_actual_slot_event_remains_running(native_template):
    task, state, scorer = first_stable(native_template)
    slot = actual_runtime_terminal_branch("running", at_budget=False)
    assert slot.active and slot.outcome == "running"
    score = scorer.settle(slot.result.status, reason="timeout")
    assert score["outcome"] == "RUNNING" and score["score"] == 35
    assert score["runtime_outcome"] is None
    scorer.observe_native(task, state, episode_id=scorer.episode_id, source="still-active")


def test_unknown_runtime_outcome_is_not_guessed_as_task_failure(native_template):
    _, _, scorer = first_stable(native_template)
    with pytest.raises(ValueError, match="Unsupported runtime_outcome"):
        scorer.settle("running", runtime_outcome="expert_failed")
    assert scorer.settle("running")["outcome"] == "RUNNING"
