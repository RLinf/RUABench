"""Measured cup geometry must gate extraction receipt and completion."""

from copy import deepcopy
from math import cos, pi, sin
from types import SimpleNamespace

import pytest

from rbench.evaluation.native import EpisodeMetrics
from rbench.runtime.parallel import ParallelRun
from rbench.task.base import TaskStatus
from rbench.task.tasks.l_extract_01 import ExtractionModel, Task

IDENTITY = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]


@pytest.fixture
def setup():
    t = object.__new__(Task)
    vessel = dict(access_radius_m=0.02, section_area_m2=pi * 0.02**2, floor_m=0.0, rim_m=0.08)
    t.config = SimpleNamespace(
        receiver_id="receiver",
        separator_id="separator",
        work_ids=["work"],
        valve_id="valve",
        variant=0,
        required_dwell_s=0.5,
        visual_hz=30,
        entities=[
            dict(
                entity_id="receiver",
                parameters=dict(half_size=[0.025, 0.025, 0.04], liquid_vessel=vessel),
            )
        ],
    )
    t._declared_vessels = {
        "receiver": vessel,
        "separator": dict(profile_m=[[0.0, 0.004], [0.06, 0.028], [0.125, 0.016]]),
        "work": dict(shape="cylinder", inner_radius_m=0.02, rim_m=0.08, floor_m=0.0),
    }
    t.definitions = [
        SimpleNamespace(entity_id="separator", position=(0.0, 0.0, 1.0), parameters={})
    ]
    t._sampled_outlet = (0.0, 0.0, 0.95)
    t.model = ExtractionModel(initial_extracted=0.95)
    t.model.volumes.update(work=0.0, separator=80.0)
    t.model.received = 80.0
    t.model.settled = 1.0
    t.since = None
    t.visual_tick = -1
    t.visual_commands = lambda: ()

    def entity(p):
        return dict(
            position=list(p),
            orientation_wxyz=[1.0, 0.0, 0.0, 0.0],
            rotation=deepcopy(IDENTITY),
            velocity=[0.0, 0.0, 0.0],
            angular_velocity=[0.0, 0.0, 0.0],
            link_velocity=[0.0, 0.0, 0.0],
            grasped=False,
        )

    s = dict(
        sim_time_s=0.0,
        entities={
            "separator": entity((0, 0, 1.0)),
            "receiver": entity((0, 0, 0.8)),
            "work": entity((0.2, 0, 0.9)),
            "valve": dict(angle_rad=-pi / 2),
        },
        rays={
            k: dict(entity_id="receiver" if k == "outlet" else None, position=[0.0, 0.0, 0.8])
            for k in ["outlet", "lip0", "lip1", "lip2", "lip3"]
        },
    )
    return t, s


@pytest.mark.parametrize(
    "offset,hit", [(0, True), (0.019, True), (0.021, False), (0.08, False), (0.2, False)]
)
def test_stale_ray_label_cannot_credit_a_moved_receiver(setup, offset, hit):
    t, s = setup
    s["entities"]["receiver"]["position"][0] = offset
    for i in range(120):
        s["sim_time_s"] = t.model.time
        t.update(s, 1 / 120)
    assert (t.model.volumes["receiver"] > 0) is hit
    assert (t.model.target > 0) is hit
    assert (t.model.volumes["waste"] > 0) is (not hit)
    assert sum(t.model.volumes.values()) == pytest.approx(80)


def good(t, s):
    t.model.volumes.update(separator=48.0, receiver=32.0)
    t.model.target = 0.8
    t.model.impurity = 0.0
    s["entities"]["valve"]["angle_rad"] = 0.0


def test_success_requires_current_alignment_and_restarts_dwell(setup):
    t, s = setup
    good(t, s)
    assert str(t.evaluate(s).status) == "running"
    s["sim_time_s"] = 0.4
    s["entities"]["receiver"]["position"][0] = 0.08
    assert str(t.evaluate(s).status) == "running"
    s["sim_time_s"] = 0.5
    s["entities"]["receiver"]["position"][0] = 0.0
    assert str(t.evaluate(s).status) == "running"
    s["sim_time_s"] = 1.0
    assert str(t.evaluate(s).status) == "success"


def test_tipped_contents_are_lost_and_do_not_return_with_cup(setup):
    t, s = setup
    good(t, s)
    s["entities"]["receiver"]["orientation_wxyz"] = [cos(pi / 4), sin(pi / 4), 0.0, 0.0]
    assert str(t.evaluate(s).status) != "success"
    assert t.model.volumes["receiver"] == 0 and t.model.target == 0
    assert t.model.volumes["waste"] == pytest.approx(32)
    s["entities"]["receiver"]["orientation_wxyz"] = [1.0, 0.0, 0.0, 0.0]
    s["sim_time_s"] = 1.0
    assert str(t.evaluate(s).status) == "running"
    assert sum(t.model.volumes.values()) == pytest.approx(80)


def test_terminal_snapshot_records_the_spill_used_for_scoring(setup):
    task, measured = setup
    good(task, measured)
    measured["robot"] = {}
    measured["entities"]["receiver"].update(
        position=[0, 0, 0.55],
        orientation_wxyz=(0, 1, 0, 0),
        rotation=((1, 0, 0), (0, -1, 0), (0, 0, -1)),
    )
    for ray in measured["rays"].values():
        ray.update(origin=(0, 0, 1), collision_path="")
    run = object.__new__(ParallelRun)
    run.expert_enabled = True
    run._manual = False
    run.epoch = None
    run.event = lambda *args, **kwargs: None
    slot = SimpleNamespace(
        task=task,
        metrics=EpisodeMetrics(),
        world=SimpleNamespace(
            get_state=lambda **kwargs: deepcopy(measured), namespace="/World/envs/env_0"
        ),
        offset=(0, 0, 0),
        start_step=0,
        active=True,
        valid=True,
        actions=None,
        motion=None,
    )
    assert task.model.volumes["receiver"] == 32
    slot.result = run.snapshot_slot(slot, include_contact_history=False, evaluate=True)
    assert slot.result.status == TaskStatus.FAILURE
    assert slot.result.reason == "extraction_receiver_lost"
    assert slot.result.metrics["score_E2"] == 0
    run.finish_slot(slot, str(slot.result.status))
    for snapshot in (slot.state, slot.world_state, slot.terminal_state):
        process = snapshot["process"]
        assert process["volumes_ml"]["receiver"] == 0
        assert process["volumes_ml"]["waste"] == pytest.approx(32)
        assert process["target_recovered"] == slot.result.metrics["target_recovered"] == 0
        assert process["failure"] == slot.result.reason


def test_missing_pose_and_blocked_ray_cannot_receive(setup):
    t, s = setup
    s["rays"]["outlet"]["entity_id"] = None
    assert not t.sample(s)["valve_hits_receiver"]
    del s["entities"]["receiver"]["orientation_wxyz"]
    assert not t.receiver_geometry(s)["accepts"]


def test_receiver_must_be_released_and_stable(setup):
    t, s = setup
    good(t, s)
    s["entities"]["receiver"]["grasped"] = True
    assert str(t.evaluate(s).status) == "running"
    s["entities"]["receiver"]["grasped"] = False
    s["entities"]["receiver"]["velocity"] = [0.1, 0, 0]
    s["sim_time_s"] = 1.0
    assert str(t.evaluate(s).status) == "running"


def test_all_receiver_declarations_are_dynamic():
    from pathlib import Path

    import yaml

    c = yaml.safe_load(
        (Path(__file__).parents[2] / "rbench/task/config/L-EXTRACT-01/task.yaml").read_text()
    )
    receivers = [
        e
        for v in [c, *c["variants"].values()]
        for e in v.get("entities", [])
        if e["entity_id"] == "receiver"
    ]
    assert len(receivers) == 10
    assert all(
        e["role"] == "movable" and e["parameters"]["rigid_properties"]["create_body"]
        for e in receivers
    )


def test_rectangular_legacy_receiver_uses_actual_opening(setup):
    t, s = setup
    t._declared_vessels["receiver"].update(shape="box", inner_half_xy_m=[0.02, 0.03])
    s["entities"]["receiver"]["position"][0] = 0.019
    assert t.receiver_geometry(s)["accepts"]
    s["entities"]["receiver"]["position"][0] = 0.021
    assert not t.receiver_geometry(s)["accepts"]


def test_source_pose_and_mouth_height_are_measured(setup):
    t, s = setup
    s["entities"]["receiver"]["position"][0] = 0.08
    assert not t.receiver_geometry(s)["accepts"]
    s["entities"]["separator"]["position"][0] = 0.08
    assert t.receiver_geometry(s)["accepts"]
    s["entities"]["receiver"]["position"][2] = 1.0
    assert not t.receiver_geometry(s)["accepts"]


def test_source_loss_still_fails_when_receiver_is_misaligned(setup):
    t, s = setup
    s["entities"]["work"]["position"][2] = 0.5
    s["entities"]["receiver"]["position"][0] = 0.2
    result = t.evaluate(s)
    assert str(result.status) == "failure"
    assert result.reason == "object_lost"


@pytest.mark.parametrize("combined", [False, True])
@pytest.mark.parametrize(
    "offset,blocked,hit",
    [
        (0, False, True),
        (0.0159, False, True),
        (0.0161, False, False),
        (0.02, False, False),
        (0.08, False, False),
        (0, True, False),
    ],
)
def test_pour_must_cross_mouth_not_merely_hit_funnel_body(setup, combined, offset, blocked, hit):
    t, s = setup
    if combined:
        from rbench.task.tasks.extraction_titration import Task as CombinedTask

        other = object.__new__(CombinedTask)
        other.__dict__.update(t.__dict__)
        t = other
    t.model = ExtractionModel(initial_extracted=0.95)
    work = s["entities"]["work"]
    work["rotation"] = [[0, 0, 1], [0, 1, 0], [-1, 0, 0]]
    work["position"] = [-0.028 + offset, 0.0, 1.176]
    s["entities"]["valve"]["angle_rad"] = 0.0
    for name in ["lip0", "lip1", "lip2", "lip3"]:
        s["rays"][name]["entity_id"] = None if blocked else "separator"
    for _ in range(100):
        s["sim_time_s"] = t.model.time
        sample = t.sample(s)
        assert sample["pour_hits_separator"] is hit
        t.model.advance(0.05, sample)
    assert t.model.received == pytest.approx(80 if hit else 0)
    assert t.model.pour_spilled_ml == pytest.approx(0 if hit else 80)
    assert sum(t.model.volumes.values()) == pytest.approx(80)


def test_pour_below_mouth_or_with_missing_pose_cannot_enter(setup):
    t, s = setup
    assert t.pour_enters_separator(s, (0.0, 0.0, 1.15))
    assert not t.pour_enters_separator(s, (0.0, 0.0, 1.1))
    del s["entities"]["separator"]["orientation_wxyz"]
    assert not t.pour_enters_separator(s, (0.0, 0.0, 1.15))


def test_pour_projection_tracks_live_funnel_position_and_tilt(setup):
    from rbench.motion.types import Pose

    t, s = setup
    cup = s["entities"]["separator"]
    cup["position"] = [0.1, 0.0, 1.0]
    cup["orientation_wxyz"] = [cos(pi / 8), 0.0, sin(pi / 8), 0.0]
    rim = Pose(tuple(cup["position"]), tuple(cup["orientation_wxyz"])).apply((0.0, 0.0, 0.125))
    assert t.pour_enters_separator(s, (rim[0], rim[1], rim[2] + 0.03))
    assert not t.pour_enters_separator(s, (rim[0] + 0.013, rim[1], rim[2] + 0.03))
    assert t.pour_enters_separator(s, (rim[0], rim[1] + 0.013, rim[2] + 0.03))


def test_completed_pour_is_not_revoked_when_source_is_returned(setup):
    t, s = setup
    t.model = ExtractionModel(initial_extracted=0.95)
    sample = dict(
        time=0.0,
        work_speed=0.0,
        work_lifted=False,
        upright=0.0,
        retained_capacity_ml=0.0,
        pour_hits_separator=True,
        lip=(0, 0, 1),
        pour_end=(0, 0, 0.9),
        valve=0.0,
        valve_hits_receiver=False,
        outlet=(0, 0, 0.8),
        outlet_end=(0, 0, 0.7),
    )
    for _ in range(100):
        sample["time"] = t.model.time
        t.model.advance(0.05, sample)
    sample.update(
        time=t.model.time, upright=1.0, retained_capacity_ml=100.0, pour_hits_separator=False
    )
    t.model.advance(0.05, sample)
    assert t.model.received == pytest.approx(80)
    assert t.model.volumes["work"] < 1
    assert t.model.pour_spilled_ml == 0


def test_exact_inlet_edge_and_legacy_rectangular_aperture(setup):
    t, s = setup
    assert not t.pour_enters_separator(s, (0.016, 0.0, 1.15))
    t._declared_vessels["separator"] = {}
    del t._separator_aperture
    t.config.entities.append(
        dict(
            entity_id="separator",
            parameters=dict(
                pour_aperture=dict(shape="box", rim_m=0.07, inner_half_xy_m=[0.026, 0.026])
            ),
        )
    )
    assert t.pour_enters_separator(s, (0.0259, 0.0, 1.15))
    assert not t.pour_enters_separator(s, (0.0261, 0.0, 1.15))
