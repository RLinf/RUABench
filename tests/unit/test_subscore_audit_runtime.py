"""Independent runtime/score adversarial review; no simulator or planner needed."""

import json
from dataclasses import asdict
from itertools import product
from types import SimpleNamespace

import pytest
from omegaconf import OmegaConf

from rbench.evaluation.native import task_score
from rbench.runtime.environment import EnvironmentSlot, RBenchEnvironment
from rbench.task.base import TaskResult, TaskStatus
from rbench.task.shared.subscores import score_subtasks
from rbench.task.tasks.d_leak_02 import FaucetLeakTask
from rbench.task.tasks.distillation_shutdown import DistillationShutdownTask
from rbench.task.tasks.f_dev_01 import Task as DispenserTask
from rbench.task.tasks.w_u01 import Task as BananaCuttingTask
from rbench.task.tasks.w_u12 import Task as BallRoutingTask


def scored(status=TaskStatus.RUNNING, event=True, current=True):
    return score_subtasks(
        TaskResult(status),
        {"event": event, "current": current},
        {"event": 40, "current": 20},
    )


def runtime(result, tmp_path, *, active=True, task=None):
    env = object.__new__(RBenchEnvironment)
    env.config = OmegaConf.create(
        {
            "task_id": getattr(task, "task_id", "score-test"),
            "run": {
                "mode": "offline",
                "control_hz": 20,
                "max_lag_s": 0.25,
                "max_env_steps": 200,
                "max_sim_time_s": 1,
            },
            "environment": {
                "scene": {"kind": "warehouse"},
                "simulation": {"physics_hz": 200},
                "camera": {"frequency_hz": 20},
            },
        }
    )
    env.factory = None
    env.seeds = (2,)
    env.expert_enabled = True
    env._manual = False
    env._initialized = True
    env.profiled = False
    env.renderer = None
    env.epoch = None
    env.steps = 100
    env.frame_time = 0.5
    env.events = []
    env.event = lambda slot, **fields: env.events.append(fields)
    slot = EnvironmentSlot(
        0,
        2,
        task
        or SimpleNamespace(
            instruction="Collect water",
            _language_enabled=False,
            retain_partial_score_on_expert_failure=True,
        ),
        SimpleNamespace(contact_history=lambda: {}),
        SimpleNamespace(entities=[]),
        tmp_path,
        None,
        active=active,
        metrics=env._new_episode_metrics(env.config),
        result=result,
        state={"sim_time_s": 0.5, "entities": {}},
    )
    slot.metrics.start = 1.0
    slot.motion = SimpleNamespace(status="failed", error="motion_error", cancel=lambda **kw: None)
    slot.expert = SimpleNamespace(failure="planner_failed")
    env.slots = [slot]
    return env, slot


@pytest.mark.parametrize(
    "task_type, milestone, points",
    [
        pytest.param(BallRoutingTask, "button_triggered", 20, id="W-U12"),
        pytest.param(DispenserTask, "water_received", 20, id="F-DEV-01"),
        pytest.param(FaucetLeakTask, "parcel0_delivered_dry", 30, id="D-LEAK-02"),
        pytest.param(DistillationShutdownTask, "distillate_in_range", 50, id="L-DISTILL-01"),
    ],
)
def test_scored_tasks_keep_earned_points_on_expert_failure(tmp_path, task_type, milestone, points):
    task = object.__new__(task_type)
    if task_type is DispenserTask:
        task.config = {"water_dispenser": {}}
    checks = {name: name == milestone for name in task.subtask_points}
    before = score_subtasks(TaskResult(TaskStatus.RUNNING), checks, task.subtask_points)
    env, slot = runtime(before, tmp_path, task=task)

    env._check_expert_failure(slot, now=0.6)

    assert not slot.active and slot.outcome == "expert_failed"
    assert slot.result == TaskResult(
        TaskStatus.FAILURE, "planner_failed", score=points, metrics=before.metrics
    )


def test_w_u01_keeps_upstream_expert_failure_settlement(tmp_path):
    before = scored()
    task = object.__new__(BananaCuttingTask)
    env, slot = runtime(before, tmp_path, task=task)

    env._check_expert_failure(slot, now=0.6)

    assert before.score == 60
    assert not slot.active and slot.outcome == "expert_failed"
    assert slot.result.reason == "planner_failed" and slot.result.status == TaskStatus.FAILURE
    settled = task_score(slot.result)
    measured = task_score(before)
    assert settled["total"] == 0 and settled["completion_adjustment"] == 0
    assert settled["points"] == dict.fromkeys(measured["points"], 0)
    assert settled["checks"] == measured["checks"]
    assert settled["points_before_expert_failure"] == measured["points"]
    assert before.score == 60 and task_score(before) == measured


def test_expert_failure_without_a_scored_sample_has_no_measured_components(tmp_path):
    env, slot = runtime(None, tmp_path, task=SimpleNamespace(subtask_weights={"step": 45}))
    env._check_expert_failure(slot, now=0.6)
    exported = task_score(slot.result, slot.task.subtask_weights)
    assert exported["points"] == {} and exported["checks"] == {}
    assert "points_before_expert_failure" not in exported


@pytest.mark.parametrize("continued", [False, True])
@pytest.mark.parametrize("status", [TaskStatus.RUNNING, TaskStatus.FAILURE, TaskStatus.SUCCESS])
def test_inactive_episode_late_expert_error_does_not_rewrite_terminal_result(
    tmp_path, continued, status
):
    before = scored(status)
    env, slot = runtime(before, tmp_path, active=False)
    env.finish_expert_after_success = continued
    slot.outcome = "timeout" if status == TaskStatus.RUNNING else status.value
    slot.terminal_state = {"sim_time_s": 0.5, "entities": {}}
    outcome = slot.outcome
    env._check_expert_failure(slot, now=0.6)
    assert slot.result is before
    assert slot.outcome == outcome
    assert not env.events


def test_continue_expert_mode_does_not_promote_provisional_success_on_control_failure(tmp_path):
    # PANCAKE-FLIP-01 explicitly opts into this existing shared-runtime contract:
    # the first successful sample is not the required final expert state.
    env, slot = runtime(
        scored(TaskStatus.SUCCESS),
        tmp_path,
        task=SimpleNamespace(task_id="PANCAKE-FLIP-01", expert_failure_is_task_failure=True),
    )
    env.finish_expert_after_success = True
    env._check_expert_failure(slot, now=0.6)
    assert slot.result.status == TaskStatus.FAILURE
    assert slot.result.score < 100
    assert (
        sum(value for key, value in slot.result.metrics.items() if key.startswith("score_"))
        == slot.result.score
    )
    assert slot.outcome == "expert_failed"


@pytest.mark.parametrize(
    "current_status", [TaskStatus.RUNNING, TaskStatus.FAILURE, TaskStatus.SUCCESS]
)
def test_continue_expert_mode_respects_task_owned_current_verification(tmp_path, current_status):
    current = scored(current_status, event=True, current=False)
    calls = []

    def evaluate(state):
        calls.append(state)
        return current

    task = SimpleNamespace(expert_failure_is_task_failure=False, evaluate=evaluate)
    env, slot = runtime(scored(TaskStatus.SUCCESS), tmp_path, task=task)
    env.finish_expert_after_success = True
    env._check_expert_failure(slot, now=0.6)
    assert calls == [slot.state]
    assert slot.result is current
    assert slot.outcome == (
        "expert_failed" if current_status == TaskStatus.RUNNING else current_status.value
    )


@pytest.mark.parametrize("status", [TaskStatus.RUNNING, TaskStatus.FAILURE, TaskStatus.SUCCESS])
def test_terminal_finish_and_sdk_observation_preserve_score_once(tmp_path, status):
    before = scored(status)
    env, slot = runtime(before, tmp_path)
    outcome = "timeout" if status == TaskStatus.RUNNING else status.value
    env.finish_slot(slot, outcome)
    terminal = dict(slot.terminal_state)
    slot.state["sim_time_s"] = 999
    env.finish_slot(slot, "client_aborted", valid=False)
    assert slot.result is before
    assert slot.terminal_state == terminal
    assert slot.outcome == outcome and slot.valid
    for _ in range(10):
        info = env._info()
        assert info["score"].tolist() == [before.score]
        assert info["score"].dtype.name == "int64"
        assert info["timestamps"]["episode_sim_time_s"].tolist() == [0.5]
        assert info["metrics"] == [dict(before.metrics)]
    reward = env._reward(info["success"])
    assert reward.tolist() == ([1.0] if status == TaskStatus.SUCCESS else [0.0])
    assert env._reward(info["success"]).tolist() == [0.0]


@pytest.mark.parametrize("status", [TaskStatus.RUNNING, TaskStatus.FAILURE, TaskStatus.SUCCESS])
def test_terminal_json_and_reset_archive_keep_component_sum(tmp_path, status):
    before = scored(status)
    env, slot = runtime(before, tmp_path)
    outcome = "timeout" if status == TaskStatus.RUNNING else status.value
    env.finish_slot(slot, outcome)
    slot.log = object()  # Archive is enabled; its writer does not use log methods.
    env._archive_before_reset(slot)
    record = json.loads((tmp_path / "episodes" / slot.episode_id / "result.json").read_text())
    assert record["outcome"] == outcome
    assert record["task_result"] == json.loads(json.dumps(asdict(before)))
    parts = record["task_result"]["metrics"]
    assert sum(v for k, v in parts.items() if k.startswith("score_")) == before.score


@pytest.mark.parametrize("other_active", [True, False])
def test_partial_reset_replaces_only_selected_score_history_and_result(
    tmp_path, monkeypatch, other_active
):
    env, slot = runtime(scored(), tmp_path)
    other = EnvironmentSlot(
        1,
        3,
        SimpleNamespace(history={"event": True}),
        None,
        None,
        tmp_path,
        None,
        active=other_active,
        result=scored(TaskStatus.FAILURE),
    )
    env.slots = [slot, other]
    env.epoch = other.metrics.start = 50.0
    other.metrics.first_success = 55.0
    now = [80.0]
    monkeypatch.setattr("rbench.runtime.environment.time.monotonic", lambda: now[0])
    env.seeds = (2, 3)
    slot.task = SimpleNamespace(history={"event": True})
    old_task = slot.task
    old_other_result = other.result
    slot.actions = slot.motion = slot.expert = None
    slot.world = SimpleNamespace(appearance=None, reset=lambda: None, reset_appearance=lambda: None)
    spec = slot.original
    made = []

    def create(seed, config):
        now[0] += 12.0
        fresh = SimpleNamespace(history={"event": False}, scene_spec=lambda: spec)
        made.append(fresh)
        return fresh

    monkeypatch.setattr(env, "_create_task", create)
    monkeypatch.setattr(env, "_reset_task", lambda s: None)
    monkeypatch.setattr(env, "_settle_worlds", lambda slots: None)
    monkeypatch.setattr(env, "snapshot_slot", lambda s: None)
    monkeypatch.setattr(env, "_project_reset_visuals", lambda s: None)
    monkeypatch.setattr(env, "_save_reset_sample", lambda s: None)
    monkeypatch.setattr(env, "observe", lambda: {})
    _, info = env._reset(seeds=[2], env_ids=[0])
    assert slot.task is made[0] and slot.task is not old_task
    assert not slot.task.history["event"]
    assert old_task.history["event"]
    assert slot.result.score == 0 and slot.result.status == TaskStatus.RUNNING
    assert other.result is old_other_result and other.task.history["event"]
    assert info["score"].tolist() == [0, 60]
    assert info["reset_mask"].tolist() == [True, False]
    assert slot.metrics.start == 92.0
    assert other.metrics.start == (62.0 if other_active else 50.0)
    assert other.metrics.first_success - other.metrics.start == 5.0

    env.setup_wall_s = 0.0
    now[0] += 3.0
    env._finish_setup(92.0)
    assert env.epoch == 65.0
    assert slot.metrics.start == 95.0
    assert other.metrics.start == (65.0 if other_active else 50.0)
    assert other.metrics.first_success - other.metrics.start == 5.0


@pytest.mark.parametrize("terminal", [TaskStatus.RUNNING, TaskStatus.FAILURE, TaskStatus.SUCCESS])
@pytest.mark.parametrize("sequence", list(product((False, True), repeat=4)))
def test_score_history_is_idempotent_and_published_metrics_are_snapshots(terminal, sequence):
    history = {"event": False}
    saved = []
    observed = False
    for event in sequence:
        observed |= event
        checks = {"event": event, "current": not event}
        result = score_subtasks(
            TaskResult(terminal), checks, {"event": 40, "current": 20}, history=history
        )
        expected = (
            100
            if terminal == TaskStatus.SUCCESS
            else (40 if observed else 0) + (0 if event else 20)
        )
        assert result.score == expected
        snapshot = json.dumps(asdict(result), sort_keys=True)
        for _ in range(5):
            repeated = score_subtasks(
                TaskResult(terminal), checks, {"event": 40, "current": 20}, history=history
            )
            assert repeated == result
        for previous, serialized in saved:
            assert json.dumps(asdict(previous), sort_keys=True) == serialized
        assert sum(v for k, v in result.metrics.items() if k.startswith("score_")) == expected
        saved.append((result, snapshot))


@pytest.mark.parametrize(
    "metrics,expected",
    [
        pytest.param({}, 0, id="legacy-no-metrics"),
        pytest.param({"cook": 0.9, "served": 1.0}, 0, id="legacy-no-score-components"),
        pytest.param({"score_completion": 100}, 0, id="completion-only"),
        pytest.param({"score_event": 0, "score_completion": 100}, 0, id="zero-partial"),
        pytest.param({"score_event": 1, "score_completion": 99}, 1, id="one-partial"),
        pytest.param(
            {"score_event": 40, "score_current": 20, "score_completion": 40},
            60,
            id="normal-partials",
        ),
        pytest.param({"score_event": 99, "score_completion": 1}, 99, id="max-partial"),
        pytest.param(
            {"score_event": 100, "score_completion": 0}, 0, id="partial-total-100-invalid"
        ),
        pytest.param({"score_event": 99, "score_current": 2}, 0, id="partial-total-over-100"),
        pytest.param(
            {"score_event": 40, "score_completion": "bad"}, 40, id="completion-never-restored"
        ),
    ],
)
def test_provisional_success_failure_restores_only_integer_partial_breakdown(
    tmp_path, metrics, expected
):
    before = TaskResult(TaskStatus.SUCCESS, metrics=dict(metrics))
    snapshot = json.dumps(asdict(before), sort_keys=True)
    env, slot = runtime(before, tmp_path)
    env.finish_expert_after_success = True
    env._check_expert_failure(slot, now=0.6)
    assert slot.result.status == TaskStatus.FAILURE
    assert type(slot.result.score) is int and slot.result.score == expected
    assert slot.result.metrics["score_completion"] == 0
    assert (
        sum(value for key, value in slot.result.metrics.items() if key.startswith("score_"))
        == expected
    )
    assert json.dumps(asdict(before), sort_keys=True) == snapshot
    assert before.score == 100
    assert slot.outcome == "expert_failed"


@pytest.mark.parametrize(
    "value",
    [
        pytest.param(True, id="boolean"),
        pytest.param(-1, id="negative"),
        pytest.param(40.0, id="float-integral"),
        pytest.param(1.5, id="float-fractional"),
        pytest.param(float("nan"), id="nan"),
        pytest.param(float("inf"), id="infinity"),
        pytest.param("40", id="string"),
        pytest.param(None, id="none"),
        pytest.param([40], id="list"),
        pytest.param({"score": 40}, id="mapping"),
    ],
)
def test_invalid_provisional_partial_breakdown_fails_closed_without_throwing(tmp_path, value):
    # This is a deliberately malformed producer, not a simulated measurement.
    # An untrusted breakdown must never become 100 points on a failed episode.
    before = TaskResult(
        TaskStatus.SUCCESS,
        metrics={
            "score_event": value,
            "score_other": 20,
            "score_completion": 40,
        },
    )
    snapshot = json.dumps(asdict(before), sort_keys=True)
    env, slot = runtime(before, tmp_path)
    env.finish_expert_after_success = True
    env._check_expert_failure(slot, now=0.6)
    assert slot.result.status == TaskStatus.FAILURE
    assert slot.result.score == 0
    assert slot.result.metrics == {"score_event": 0, "score_other": 0, "score_completion": 0}
    assert json.dumps(asdict(before), sort_keys=True) == snapshot


def test_ordinary_success_with_legacy_metrics_is_still_authoritative(tmp_path):
    before = TaskResult(TaskStatus.SUCCESS, metrics={"cook": 0.9})
    env, slot = runtime(before, tmp_path)
    env.finish_expert_after_success = False
    env._check_expert_failure(slot, now=0.6)
    assert slot.result is before and slot.result.score == 100
    assert slot.outcome == "success"
