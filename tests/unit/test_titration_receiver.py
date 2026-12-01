"""Receipt depends on the measured cup opening, not on a fixed object label."""

from math import cos, pi, sin
from types import SimpleNamespace

import pytest

from rbench.task.base import TaskStatus
from rbench.task.tasks.l_titrate_01 import BuretteConfig, BuretteModel, Task


def model(drop_volume=0.025):
    return BuretteModel(BuretteConfig(drop_volume_ml=drop_volume), initial_receiver_ml=60)


def advance(m, seconds, angle, accepts=True):
    for _ in range(round(seconds / 0.005)):
        m.advance(0.005, angle, receiver_accepts=accepts)


@pytest.mark.parametrize("drop_volume", [0, 0.025])
def test_missed_drops_are_conserved_without_colouring_or_overdosing(drop_volume):
    m = model(drop_volume)
    advance(m, 40, pi / 2, False)
    advance(m, 20, 0, False)
    assert m.spilled_ml > m.equivalence_ml
    assert m.received_ml == pytest.approx(0, abs=1e-10)
    assert m.indicator_fraction == 0
    assert not m.overdose_latched
    assert not m.quality()["quality_ok"]
    snap = m.snapshot()
    for key in (
        "titrant_volume_balance_error_ml",
        "liquid_volume_balance_error_ml",
        "base_equivalent_balance_error_mol",
        "acid_equivalent_balance_error_mol",
    ):
        assert abs(snap[key]) < 1e-9


@pytest.mark.parametrize("drop_volume", [0, 0.025])
def test_returning_cup_receives_only_new_liquid_and_can_finish(drop_volume):
    m = model(drop_volume)
    advance(m, 5, pi / 2, False)
    lost = m.spilled_ml
    for _ in range(10000):
        if m.committed_ml >= m.equivalence_ml:
            break
        m.advance(0.005, pi / 2, receiver_accepts=True)
    advance(m, 20, 0)
    assert m.spilled_ml == lost
    assert m.quality()["quality_ok"]
    assert m.received_ml == pytest.approx(m.equivalence_ml, abs=0.002)
    assert abs(m.snapshot()["titrant_volume_balance_error_ml"]) < 1e-9


def test_receiver_is_checked_at_arrival_not_detachment():
    m = model()
    m._detach(0, 0.025)
    # Register a parcel that already left the reservoir.
    m.reservoir_ml -= 0.025
    m.line_ml = 0.025
    m.advance(0.02, 0, receiver_accepts=True)
    assert not m.received_ml
    m.advance(0.2, 0, receiver_accepts=False)
    assert m.spilled_ml == pytest.approx(0.025)
    assert not m.received_ml


@pytest.fixture
def task():
    t = object.__new__(Task)
    t.model = model()
    t.process_config = t.model.config
    t.receiver_vessel = {"rim_m": 0.1, "floor_m": 0.0025, "access_radius_m": 0.03}
    t.fixture_parts = {"outlet": {"half_size": (0.002, 0.002, 0.002)}}
    t.outlet_local = (0, 0, 0.13)
    t.by_id = {
        "table_support": SimpleNamespace(
            position=(0, 0, 0.775), parameters={"half_size": (1, 1, 0.025)}
        )
    }
    t.receiver_lost = False
    t._terminal = None
    t.stable_since_s = None
    t.initial_receiver_ml = 60
    t.max_dt_s = 0.005
    t.timeout_s = 240
    t.dwell_s = 0.5
    t.release_contact_n = 0.1
    t.release_distance_m = 0.08
    t.max_closed_speed = 0.05
    return t


def state(x=0.0, z=0.8, tilt=0.0, now=0.0):
    return {
        "sim_time_s": now,
        "robot": {"finger_mid_position": (1, 0, 0)},
        "entities": {
            "burette": {"position": (0, 0, 0.8), "orientation_wxyz": (1, 0, 0, 0)},
            "receiver": {
                "position": (x, 0, z),
                "orientation_wxyz": (cos(tilt / 2), 0, sin(tilt / 2), 0),
                "velocity": (0, 0, 0),
                "angular_velocity": (0, 0, 0),
                "grasped": False,
            },
            "valve": {
                "angle_rad": 0,
                "angular_velocity_rad_s": 0,
                "grasped": False,
                "handle_position": (0, 0, 0),
                "contact_force_n": {"left_finger_n": 0, "right_finger_n": 0},
            },
        },
    }


@pytest.mark.parametrize(
    ("offset", "accepted"), [(0, True), (0.027999, True), (0.028, False), (0.04, False)]
)
def test_full_outlet_must_fit_inside_live_cup_opening(task, offset, accepted):
    assert task.receiver_geometry(state(x=offset))["accepts"] is accepted


def test_live_fixture_and_cup_poses_are_used(task):
    s = state(x=0.2)
    assert not task.receiver_geometry(s)["accepts"]
    s["entities"]["burette"]["position"] = (0.2, 0, 0.8)
    assert task.receiver_geometry(s)["accepts"]


@pytest.mark.parametrize(
    "change",
    [
        {"position": (0, 0, 1)},
        {"orientation_wxyz": (0, 1, 0, 0)},
        {"position": (float("nan"), 0, 0.8)},
    ],
)
def test_height_tipping_and_invalid_pose_cannot_receive(task, change):
    s = state()
    s["entities"]["receiver"].update(change)
    assert not task.receiver_geometry(s)["accepts"]


def prepare_good_dose(t):
    while t.model.committed_ml < t.model.equivalence_ml:
        t.model.advance(0.005, pi / 2)
    advance(t.model, 20, 0)
    assert t.model.quality()["quality_ok"]


def test_success_dwell_restarts_after_cup_moves(task):
    prepare_good_dose(task)
    assert task.evaluate(state(now=30)).status == TaskStatus.RUNNING
    assert task.evaluate(state(x=0.04, now=30.4)).status == TaskStatus.RUNNING
    assert task.evaluate(state(now=31)).status == TaskStatus.RUNNING
    assert task.evaluate(state(now=31.5)).status == TaskStatus.SUCCESS


@pytest.mark.parametrize(
    "start_step,held,expected_status,expected_score",
    [(47_004, True, TaskStatus.FAILURE, 80), (34, False, TaskStatus.SUCCESS, 100)],
)
def test_last_step_rounding_does_not_change_terminal_score(
    task, start_step, held, expected_status, expected_score
):
    prepare_good_dose(task)
    current = state(now=task.timeout_s - task.dwell_s)
    current["entities"]["valve"]["grasped"] = held
    assert task.evaluate(current).status == TaskStatus.RUNNING
    physics_hz = 200
    # Use the runtime's global tick time minus the reset offset.
    current["sim_time_s"] = (start_step + 47_999) * (1 / physics_hz) - start_step / physics_hz
    before = task.evaluate(current)
    assert before.status == TaskStatus.RUNNING
    assert before.metrics["score_T1"] == 0
    current["sim_time_s"] = (start_step + 48_000) * (1 / physics_hz) - start_step / physics_hz
    assert current["sim_time_s"] != task.timeout_s
    result = task.evaluate(current)
    assert result.status == expected_status
    assert result.score == expected_score
    assert result.metrics["score_T1"] == 25


@pytest.mark.parametrize("kind", ["tilt", "fall"])
def test_lost_sample_cannot_be_restored_by_returning_cup(task, kind):
    prepare_good_dose(task)
    s = state(tilt=pi / 2) if kind == "tilt" else state(z=0.6)
    assert task.evaluate(s).status == TaskStatus.FAILURE
    assert task.evaluate(state(now=1)).status == TaskStatus.FAILURE


def test_moving_cup_cannot_finish_even_when_aligned(task):
    prepare_good_dose(task)
    s = state(now=30)
    s["entities"]["receiver"]["velocity"] = (0.1, 0, 0)
    task.evaluate(s)
    s["sim_time_s"] = 31
    assert task.evaluate(s).status == TaskStatus.RUNNING


def test_every_receiver_design_is_dynamic():
    from pathlib import Path

    import yaml

    path = Path(__file__).parents[2] / "rbench/task/config/L-TITRATE-01/task.yaml"
    config = yaml.safe_load(path.read_text())
    declarations = [config, *config["variants"].values()]
    receivers = [
        entity
        for variant in declarations
        for entity in variant.get("entities", [])
        if entity["entity_id"] == "receiver"
    ]
    assert len(receivers) == 5
    for receiver in receivers:
        assert receiver["role"] == "movable"
        assert receiver["parameters"]["rigid_properties"]["create_body"] is True
        assert receiver["parameters"]["mass_kg"] > 0


def tilted_aligned_state(task, tilt, yaw=0.0, dx=0.0, dy=0.0, now=0.0):
    # Rotate a circular mouth and compensate body position to keep its centre
    # under the outlet. dx/dy are offsets in world horizontal coordinates.
    from rbench.motion.types import Pose

    q = (
        cos(yaw / 2) * cos(tilt / 2),
        -sin(yaw / 2) * sin(tilt / 2),
        cos(yaw / 2) * sin(tilt / 2),
        sin(yaw / 2) * cos(tilt / 2),
    )
    rim = Pose((0, 0, 0), q).apply((0, 0, task.receiver_vessel["rim_m"]))
    s = state(now=now)
    s["entities"]["receiver"].update(position=(-rim[0] + dx, -rim[1] + dy, 0.8), orientation_wxyz=q)
    return s


@pytest.mark.parametrize("angle", [12, 20, 30, 45])
def test_tilted_projected_opening_can_receive_and_finish(task, angle):
    prepare_good_dose(task)
    s = tilted_aligned_state(task, angle * pi / 180, now=30)
    assert task.receiver_geometry(s)["accepts"]
    assert task.evaluate(s).status == TaskStatus.RUNNING
    s["sim_time_s"] = 30.5
    assert task.evaluate(s).status == TaskStatus.SUCCESS


@pytest.mark.parametrize("yaw", [0, pi / 2, pi, -pi / 2])
def test_projected_minor_axis_rejects_what_body_radius_would_accept(task, yaw):
    # At 45 degrees: projected minor radius ~21.2 mm. Offset 23 mm is
    # inside the old 30 mm circle (even including a 2 mm outlet) but outside
    # the actual projected opening. Rotating yaw must rotate the rejection.
    s = tilted_aligned_state(task, pi / 4, yaw, 0.023 * cos(yaw), 0.023 * sin(yaw))
    assert task.receiver_geometry(s)["liquid_retained"]
    assert not task.receiver_geometry(s)["accepts"]
    s = tilted_aligned_state(task, pi / 4, yaw, -0.023 * sin(yaw), 0.023 * cos(yaw))
    assert task.receiver_geometry(s)["accepts"]


def test_projected_aperture_keeps_full_outlet_margin(task):
    b = task.receiver_vessel["access_radius_m"] * cos(pi / 4)
    r = task.fixture_parts["outlet"]["half_size"][0]
    for offset, expected in [(b - r - 1e-7, True), (b - r + 1e-7, False)]:
        assert (
            task.receiver_geometry(tilted_aligned_state(task, pi / 4, dx=offset))["accepts"]
            is expected
        )


def test_ellipse_clearance_matches_independent_dense_boundary_samples():
    import numpy as np

    from rbench.task.tasks.l_titrate_01 import _ellipse_inside_clearance

    rng = np.random.default_rng(123)
    theta = np.linspace(0, 2 * pi, 200001)
    for minor in [0.03, 0.025, 0.01]:
        for _ in range(12):
            direction, radial = rng.uniform(0, 2 * pi), rng.uniform(0, 0.98)
            x, y = 0.03 * radial * cos(direction), minor * radial * sin(direction)
            expected = np.sqrt(
                (0.03 * np.cos(theta) - x) ** 2 + (minor * np.sin(theta) - y) ** 2
            ).min()
            assert _ellipse_inside_clearance(x, y, 0.03, minor) == pytest.approx(expected, abs=2e-8)
    assert _ellipse_inside_clearance(0, 0, 0.03, 0.02) == pytest.approx(0.02)
    assert _ellipse_inside_clearance(0, 1e-17, 0.03, 0.02) == pytest.approx(0.02, abs=1e-12)
    assert _ellipse_inside_clearance(0, 0.02, 0.03, 0.02) == 0
    assert _ellipse_inside_clearance(0, 0, 0.03, 0) == 0


@pytest.mark.parametrize("offset,accepted", [(0, True), (0.023, False)])
def test_tilted_projection_controls_actual_delivered_volume(task, offset, accepted):
    s = tilted_aligned_state(task, pi / 4, dx=offset)
    s["entities"]["valve"]["angle_rad"] = pi / 2
    for i in range(600):
        s["sim_time_s"] = (i + 1) * 0.005
        task.model.advance(0.005, pi / 2, receiver_accepts=task.receiver_geometry(s)["accepts"])
    assert (task.model.received_ml > 0) is accepted
    assert (task.model.spilled_ml > 0) is (not accepted)


def test_tilted_opening_above_tip_cannot_receive_despite_xy_overlap(task):
    s = tilted_aligned_state(task, pi / 4)
    e = s["entities"]["receiver"]
    e["position"] = (*e["position"][:2], 0.95)
    g = task.receiver_geometry(s)
    assert g["projected_clearance_m"] > 0.002
    assert not g["opening_below_outlet"]
    assert not g["accepts"]
