from itertools import product
from math import cos, pi, sin
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest
from omegaconf import OmegaConf

from rbench.task.base import TaskStatus
from rbench.task.registry import create_task
from rbench.task.tasks.track_clear import Task, TrackClearTask
from rbench.task.tasks.track_pack import _RecoveryTrack


def make_episode(count, cls=Task):
    task = object.__new__(cls)
    task.config = OmegaConf.create(
        {
            "center_xy_m": [0.0, 0.0],
            "track_radius_m": 0.2,
            "drive_speed_m_s": 0.1,
            "drive_force_limit_n": 1.0,
            "required_laps": 1.0,
            "required_dwell_s": 0.5,
        }
    )
    task.reset_state()
    task.since = None
    task.remove_ids = tuple(f"high{i}" for i in range(count))
    task.low_ids = ("low",)
    task.obstacle_ids = (*task.remove_ids, "low")
    task.recovery_vertices = {
        n: np.array(list(product((-0.01, 0.01), (-0.01, 0.01), (-0.02, 0.02))))
        for n in task.obstacle_ids
    }
    task.recovery_interior = (0.17, 0.12, 0.02)
    track_pos = (0.0, 0.0, 0.8)
    low_pos = (0.2, 0.0, 0.82)
    task.origins = {"low": low_pos}
    bodies = {
        "track": {"position": track_pos, "floor_z": 0.8},
        "recovery": {"position": [0.4, 0.2, 0.8], "floor_z": 0.8},
        "cart": {"position": [0.2, 0.0, 0.85]},
        **{f"wheel{i}": {"support_contact_n": {"track": 1.0}} for i in range(4)},
        **{
            n: {"position": low_pos, "velocity": [0.0] * 3, "support_contact_n": {"track": 1.0}}
            for n in task.obstacle_ids
        },
    }
    for body in bodies.values():
        body.update(
            grasped=False,
            contact_force_n={"robot_n": 0.0},
            rotation=[[1, 0, 0], [0, 1, 0], [0, 0, 1]],
        )
    return task, {"sim_time_s": 0.0, "entities": bodies}


def recover(state, name):
    state["entities"][name].update(position=[0.4, 0.2, 0.82], support_contact_n={"recovery": 1.0})


@pytest.mark.parametrize("count,piece", [(3, 20), (4, 15)])
def test_each_distinct_obstacle_scores_once_only_while_recovered(count, piece):
    task, state = make_episode(count)
    task.travel = task._supported_travel = pi
    assert task.evaluate(state).score == 0
    for i, n in enumerate(task.remove_ids, 1):
        recover(state, n)
        current = task.evaluate(state)
        assert current.metrics["score_high_recovered"] == piece * i
        assert current.metrics["subtask_high_recovered"] is (i == count)
        assert current.metrics["score_legal_lap"] == 10
        assert current.metrics["subtask_legal_lap"] is False
        assert current.metrics["score_low_in_place"] == 10
        assert current.metrics["subtask_low_in_place"] is True
        assert task.evaluate(state).score == current.score
    state["entities"]["high0"]["grasped"] = True
    assert task.evaluate(state).metrics["score_high_recovered"] == 60 - piece
    state["entities"]["low"]["position"] = (0.2, 0.01, 0.82)
    assert task.evaluate(state).metrics["score_low_in_place"] == 10
    state["entities"]["low"]["support_contact_n"] = {}
    assert task.evaluate(state).metrics["score_low_in_place"] == 0


@pytest.mark.parametrize(
    "laps,sectors",
    [(0.09999, 0), (0.1, 1), (0.19999, 1), (0.2, 2), (0.99999, 9), (1.0, 10), (1.5, 10)],
)
def test_ten_sectors_use_unrounded_supported_travel(laps, sectors):
    task, state = make_episode(3)
    recover(state, "high0")
    task.travel = task._supported_travel = 2 * pi * laps
    result = task.evaluate(state)
    assert result.metrics["legal_lap_sectors"] == sectors
    assert result.metrics["score_legal_lap"] == 2 * sectors
    assert result.metrics["subtask_legal_lap"] is (sectors == 10)


@pytest.mark.parametrize("fault", ["cart_manually_carried", "cart_derailed", "train_hit_obstacle"])
def test_illegal_patrol_failure_reports_valid_recovery_credit(fault):
    task, state = make_episode(3)
    recover(state, "high0")
    task.travel = task._supported_travel = 2 * pi
    cart = state["entities"]["cart"]
    if fault == "cart_manually_carried":
        cart["grasped"] = True
    elif fault == "cart_derailed":
        cart["position"][0] = 0.4
    else:
        cart["support_contact_n"] = {"high1": 0.1}
    result = task.evaluate(state)
    assert (result.status, result.reason) == (TaskStatus.FAILURE, fault)
    assert result.score == 30 and result.metrics["score_legal_lap"] == 0


def test_track_pack_embedded_carton_patrol_never_inherits_partial_score():
    task, state = make_episode(3, _RecoveryTrack)
    del state["entities"]["recovery"]
    task.carton = SimpleNamespace(cargo_inside=lambda name, state: True)
    task.travel = 2 * pi
    task.recovery_complete = True
    assert task.evaluate(state).score == 0
    state["entities"]["cart"]["grasped"] = True
    result = task.evaluate(state)
    assert result.reason == "cart_manually_carried" and result.score == 0
    assert not any(k.startswith("score_") for k in result.metrics)


def test_only_registered_basic_track_opts_in_to_scoring():
    # create_task resolves the catalogue target before invoking the constructor.
    with patch.object(Task, "__init__", return_value=None):
        basic = create_task("TRACK-CLEAR-01", {})
    assert type(basic) is Task
    assert basic.run_to_task_terminal
    assert not getattr(TrackClearTask, "run_to_task_terminal", False)
    assert not getattr(_RecoveryTrack, "run_to_task_terminal", False)


def test_live_recovery_can_be_revoked_and_new_episode_resets_the_gate():
    task, state = make_episode(3)
    task.travel = task._supported_travel = 0.4 * 2 * pi
    recover(state, "high0")
    assert task.evaluate(state).score == 38
    state["entities"]["high0"]["grasped"] = True
    result = task.evaluate(state)
    assert result.metrics["score_high_recovered"] == 0
    assert result.metrics["score_low_in_place"] == 10 and result.metrics["score_legal_lap"] == 8
    task.reset_state()
    assert task.evaluate(state).score == 0


def test_patrol_threshold_and_dwell_complete_the_standalone_score():
    task, state = make_episode(4)
    for name in task.remove_ids:
        recover(state, name)
    task.travel = task._supported_travel = 2 * pi
    assert task.evaluate(state).score == 90
    state["sim_time_s"] = 0.49
    assert task.evaluate(state).score == 90
    state["sim_time_s"] = 0.50
    final = task.evaluate(state)
    assert (final.status, final.reason, final.score) == (
        TaskStatus.SUCCESS,
        "track_cleared_and_patrolled",
        100,
    )
    assert sum(value for k, value in final.metrics.items() if k.startswith("score_")) == 100


def drive_step(task, state, angle, *, wheel_forces, height=0.85, robot_force=0.0):
    cart = state["entities"]["cart"]
    state["sim_time_s"] += 0.005
    radius = task._track_radius
    cart.update(
        position=[radius * cos(angle), radius * sin(angle), height],
        velocity=[-0.1 * sin(angle), 0.1 * cos(angle), 0.0],
        rotation=[[1, 0, 0], [0, 1, 0], [0, 0, 1]],
        angular_velocity=[0.0] * 3,
        contact_force_n={"robot_n": robot_force},
    )
    for i, force in enumerate(wheel_forces):
        state["entities"][f"wheel{i}"]["support_contact_n"] = {"track": force}
    task.update(state, 0.005)
    return task.evaluate(state)


def test_airborne_travel_does_not_earn_a_sector_on_landing():
    task, state = make_episode(3)
    recover(state, "high0")
    angle = 0.0
    grounded = (0.006, 0.006, 0.0, 0.0)
    # Accrue a fraction of one genuine sector before takeoff.
    for i in range(6):
        angle = i * 0.04
        drive_step(task, state, angle, wheel_forces=grounded)
    assert task._supported_travel == pytest.approx(0.2)
    for forces in [(0.0,) * 4, (0.01, 0.005, 0.01, 0.005)]:
        for _ in range(16):
            angle += 0.04
            result = drive_step(task, state, angle, wheel_forces=forces, height=1.10)
            assert result.metrics["score_legal_lap"] == 0
    landed = drive_step(task, state, angle + 0.04, wheel_forces=grounded)
    assert landed.metrics["supported_laps"] == pytest.approx(0.2 / (2 * pi))
    assert landed.metrics["laps"] > 0.2
    for _ in range(12):
        angle += 0.04
        current = drive_step(task, state, angle + 0.04, wheel_forces=grounded)
    assert current.metrics["score_legal_lap"] == 2
    # Reversing removes measured progress; a discontinuous angle resets both counters.
    for _ in range(3):
        angle -= 0.04
        current = drive_step(task, state, angle + 0.04, wheel_forces=grounded)
    assert current.metrics["score_legal_lap"] == 0
    jump = drive_step(task, state, angle + 0.6, wheel_forces=grounded)
    assert jump.metrics["laps"] == jump.metrics["supported_laps"] == 0


def test_patrol_score_expert_and_success_wait_for_supported_lap():
    task, state = make_episode(4)
    for name in task.remove_ids:
        recover(state, name)

    grounded = (0.006, 0.006, 0.0, 0.0)
    airborne = (0.0,) * 4
    for i in range(97):
        drive_step(task, state, 2 * pi * i / 100, wheel_forces=grounded)
    for i in range(97, 101):
        drive_step(task, state, 2 * pi * i / 100, wheel_forces=airborne)
    drive_step(task, state, 2 * pi * 1.01, wheel_forces=grounded)

    state["sim_time_s"] += 0.51
    landed = task.evaluate(state)
    assert landed.metrics["laps"] == pytest.approx(1.01)
    assert landed.metrics["supported_laps"] == pytest.approx(0.96)
    assert landed.metrics["score_legal_lap"] == 18
    assert landed.status == TaskStatus.RUNNING
    assert not task.expert_condition("laps_complete", state, None, {})
    assert "0.96/1" in task.video_labels(state)[1]

    # Cross the threshold by a small margin so angle rounding cannot decide this case.
    for turns in (1.02, 1.03, 1.04, 1.050001):
        full = drive_step(task, state, 2 * pi * turns, wheel_forces=grounded)
    assert full.metrics["supported_laps"] == pytest.approx(1.000001)
    assert full.metrics["score_legal_lap"] == 20 and full.metrics["subtask_legal_lap"]
    assert task.expert_condition("laps_complete", state, None, {})
    assert full.status == TaskStatus.RUNNING
    dwell_start = state["sim_time_s"]
    state["sim_time_s"] = dwell_start + 0.49
    assert task.evaluate(state).status == TaskStatus.RUNNING
    state["sim_time_s"] = dwell_start + 0.50
    final = task.evaluate(state)
    assert (final.status, final.score) == (TaskStatus.SUCCESS, 100)
    assert final.metrics["score_completion_adjustment"] == 0


def test_track_pack_counts_supported_travel_from_start_without_airborne_credit():
    task, state = make_episode(3, _RecoveryTrack)
    task.carton = SimpleNamespace(cargo_inside=lambda name, state: task.recovery_complete)
    for body in state["entities"].values():
        body["grasped"] = False
        body["contact_force_n"] = {"robot_n": 0.0}
    grounded = (0.006, 0.006, 0.0, 0.0)
    airborne = (0.0,) * 4
    # Valid progress before clearance is retained for the combined task.
    for i in range(41):
        drive_step(task, state, 2 * pi * i / 100, wheel_forces=grounded)
    assert not task.recovery_complete
    assert task.process["laps"] == pytest.approx(0.4)
    assert "from start: 0.40/1" in task.video_labels(state)[1]
    for i in range(41, 61):
        drive_step(task, state, 2 * pi * i / 100, wheel_forces=airborne)
    assert task.process["laps"] == pytest.approx(0.4)
    assert not task.expert_condition("laps_complete", state, None, {})

    task.recovery_complete = True
    drive_step(task, state, 2 * pi * 0.61, wheel_forces=grounded)
    assert task.process["laps"] == pytest.approx(0.4)  # Landing grants no airborne credit.
    for i in range(62, 123):
        current = drive_step(task, state, 2 * pi * i / 100, wheel_forces=grounded)
    assert task.process["laps"] == pytest.approx(1.01)
    assert task.expert_condition("laps_complete", state, None, {})
    assert current.status == TaskStatus.RUNNING
    state["sim_time_s"] += 0.49
    assert task.evaluate(state).status == TaskStatus.RUNNING
    state["sim_time_s"] += 0.02
    assert task.evaluate(state).status == TaskStatus.SUCCESS
