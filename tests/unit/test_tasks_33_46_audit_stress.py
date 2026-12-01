"""Comprehensive CPU code-boundary & anti-hacking stress audit for RBench tasks 33-46.

Follows sim-success-audit methodology:
- Start from a verifiable positive state using real task parameters.
- Perturb one logical input at a time (inside / equal / outside threshold).
- Exercise dwell 1-step-short, exact, interruption & recovery, missing history,
  same-final-state/different-history, failure-vs-success precedence, and anti-cheat checks.
"""

from __future__ import annotations

from copy import deepcopy
from math import cos, pi, sin
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from omegaconf import OmegaConf

from rbench.task.base import TaskResult, TaskStatus
from rbench.task.tasks.bowl_sets import BowlSetsTask
from rbench.task.tasks.conveyor_distill import ConveyorDistillTask
from rbench.task.tasks.conveyor_oxygen import ConveyorOxygenTask
from rbench.task.tasks.drawer_dispatch import DrawerDispatchTask
from rbench.task.tasks.electrorecovery import Task as ElectrorecoveryTask
from rbench.task.tasks.extraction_titration import Task as ExtractTitrateTask
from rbench.task.tasks.iron_oxygen import IronOxygenTask
from rbench.task.tasks.limewater_clean_endpoint import Task as CarbonateTask
from rbench.task.tasks.order_carton_laptop import OrderCartonLaptopTask
from rbench.task.tasks.pickle_iron_oxygen import Task as PickleIronOxygenTask

ROOT = Path(__file__).resolve().parents[2]
EYE = ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))


def _rot_x(rad: float):
    c, s = cos(rad), sin(rad)
    return ((1.0, 0.0, 0.0), (0.0, c, -s), (0.0, s, c))


def _rot_z(rad: float):
    c, s = cos(rad), sin(rad)
    return ((c, -s, 0.0), (s, c, 0.0), (0.0, 0.0, 1.0))


def _body(pos, **kw):
    d = {
        "position": list(pos),
        "orientation_wxyz": (1.0, 0.0, 0.0, 0.0),
        "rotation": EYE,
        "velocity": [0.0, 0.0, 0.0],
        "angular_velocity": [0.0, 0.0, 0.0],
        "grasped": False,
        "contact_force_n": {"left_finger_n": 0.0, "right_finger_n": 0.0, "robot_n": 0.0},
        "support_contact_n": {},
        "support_contact_force_w": {},
    }
    d.update(kw)
    return d


def _load_task_params(task_id: str):
    doc = OmegaConf.load(ROOT / "rbench/task/config" / task_id / "task.yaml")
    return doc


# =============================================================================
# [33] R-ELECTRORECOVERY-01
# =============================================================================


class TestTask33Electrorecovery:
    @staticmethod
    def _make_task():
        doc = _load_task_params("R-ELECTRORECOVERY-01")
        cfg = OmegaConf.create(OmegaConf.to_container(doc.parameters, resolve=True))
        cfg.timeout_s = 180.0
        cfg.entities = []
        task = object.__new__(ElectrorecoveryTask)
        task.config = cfg
        task.timeout_s = 180.0
        task.dwell_s = float(cfg.required_dwell_s)
        task.open_angle_rad = float(cfg.open_angle_rad)
        task.switch_upper_angle_rad = float(cfg.switch_upper_angle_rad)
        task.max_open_drift_rad = float(cfg.max_open_drift_rad)
        task.max_open_speed_rad_s = float(cfg.get("max_open_speed_rad_s", 0.05))
        task.release_contact_n = float(cfg.get("release_contact_n", 0.1))
        task.open_threshold_rad = float(cfg.get("open_threshold_rad", 0.20))
        task.reclose_threshold_rad = float(cfg.get("reclose_threshold_rad", 0.10))
        task.visual_hz = int(cfg.visual_hz)
        task.hinge_com_m = (0.04, 0.0, 0.0)
        task.hinge_mass_kg = 0.05
        task.hinge_inertia_kg_m2 = 1e-4
        task.hinge_friction_nm = 0.02
        from rbench.task.tasks.electrorecovery import ElectrorecoveryConfig

        proc = (
            OmegaConf.to_container(cfg.process_config, resolve=True)
            if "process_config" in cfg
            else {}
        )
        mcfg = ElectrorecoveryConfig(**proc)
        task.model_config = mcfg
        task._reset_state()
        return task

    @staticmethod
    def _switch_state(sim_time_s: float, angle: float = pi / 2 + 0.1, omega: float = 0.0, **kw):
        sw = {
            "angle_rad": angle,
            "angular_velocity_rad_s": omega,
            "rotation": EYE,
            "axis": (0.0, 1.0, 0.0),
            "grasped": kw.pop("grasped", False),
            "contact_force_n": kw.pop(
                "contact_force_n", {"left_finger_n": 0.0, "right_finger_n": 0.0, "robot_n": 0.0}
            ),
        }
        sw.update(kw)
        return {"sim_time_s": sim_time_s, "entities": {"knife_switch": sw}, "robot": {}}

    def _deposit_to_target(self, task):
        # Run closed-circuit model until Cu >= target and Ni <= max
        dt = 0.05
        for _ in range(1600):
            s = self._switch_state(task.model.time_s, angle=0.0)
            task.update(s, dt)
            if task.model.quality()["quality_ok"]:
                return

    def test_positive_and_dwell_one_step_short(self):
        task = self._make_task()
        self._deposit_to_target(task)
        assert task.model.quality()["quality_ok"]
        dt = 0.005
        # Open switch cleanly
        s_open = self._switch_state(task.model.time_s, angle=pi / 2)
        task.update(s_open, dt)
        r0 = task.evaluate(s_open)
        assert r0.status == TaskStatus.RUNNING
        # Advance 1.995 s (399 steps of 0.005 s) -> 1 step short of 2.0 s dwell
        for _ in range(399):
            task.update(self._switch_state(task.model.time_s, angle=pi / 2), dt)
            r = task.evaluate(self._switch_state(task.model.time_s, angle=pi / 2))
        assert r.status == TaskStatus.RUNNING
        # One more 5 ms step -> exact 2.0 s -> SUCCESS
        task.update(self._switch_state(task.model.time_s, angle=pi / 2), dt)
        r_ok = task.evaluate(self._switch_state(task.model.time_s, angle=pi / 2))
        assert r_ok.status == TaskStatus.SUCCESS
        assert r_ok.score == 100

    def test_boundaries_angle_speed_contact_nan_drift(self):
        task = self._make_task()
        self._deposit_to_target(task)
        # Just below 90 deg -> rejected
        assert not task._released_open(self._switch_state(80.0, angle=pi / 2 - 1e-4))
        # Exact 90 deg -> accepted
        assert task._released_open(self._switch_state(80.0, angle=pi / 2))
        # Exact angular speed 0.05 -> rejected (strict <)
        assert not task._released_open(self._switch_state(80.0, angle=pi / 2, omega=0.05))
        # Exact finger contact 0.1 -> accepted (<=), 0.1001 -> rejected
        assert task._released_open(
            self._switch_state(80.0, contact_force_n={"left_finger_n": 0.1, "right_finger_n": 0.1})
        )
        assert not task._released_open(
            self._switch_state(
                80.0, contact_force_n={"left_finger_n": 0.1001, "right_finger_n": 0.0}
            )
        )
        # NaN finger contact rejected
        assert not task._released_open(
            self._switch_state(
                80.0, contact_force_n={"left_finger_n": 0.0, "right_finger_n": float("nan")}
            )
        )
        # AUDIT NOTE: robot_n > 0 while fingers are 0 is NOT checked by _released_open
        assert task._released_open(
            self._switch_state(
                80.0,
                contact_force_n={"left_finger_n": 0.0, "right_finger_n": 0.0, "robot_n": 5.0},
            )
        )
        # Angle drift > 1 deg resets dwell
        dt = 0.005
        task.update(self._switch_state(task.model.time_s, angle=pi / 2), dt)
        task.evaluate(self._switch_state(task.model.time_s, angle=pi / 2))
        first_since = task.stable_since_s
        task.update(
            self._switch_state(task.model.time_s, angle=pi / 2 + task.max_open_drift_rad + 1e-3), dt
        )
        task.evaluate(
            self._switch_state(task.model.time_s, angle=pi / 2 + task.max_open_drift_rad + 1e-3)
        )
        assert task.stable_since_s > first_since


# =============================================================================
# [34] R-IRON-OXYGEN-01
# =============================================================================


class TestTask34IronOxygen:
    @staticmethod
    def _make_task():
        task = object.__new__(IronOxygenTask)
        task.config = SimpleNamespace(timeout_s=120.0, visual_hz=10)
        task.latest = {
            "jar_conversion_fraction": 0.20,
            "sustained_reaction_s": 5.0,
            "sample_temperature_k": 1100.0,
            "oxygen_fraction": 0.85,
            "success": True,
        }
        return task

    def test_geometric_boundaries_and_failure_precedence(self):
        task = self._make_task()
        jar = _body((0.0, 0.0, 0.80))
        lamp = _body((0.30, 0.0, 0.80))
        # Lid seated cleanly at jar_z + 0.240
        lid_closed = _body((0.0, 0.0, 1.040), support_contact_n={"jar": 0.5})
        # Coil containment center is fixture + (0.121, 0, 0.014); put it inside jar z in (0.024, 0.239)
        fixture_in_jar = _body((-0.121, 0.0, 0.90))
        state = {
            "sim_time_s": 50.0,
            "entities": {"fixture": fixture_in_jar, "jar": jar, "lid": lid_closed, "lamp": lamp},
        }
        flags = task.geometric_conditions(state)
        assert flags["in_jar"] is True
        assert flags["in_flame"] is False
        assert flags["lid_open"] is False

        # Lid offset > 8 mm opens jar
        state["entities"]["lid"] = _body((0.0085, 0.0, 1.040), support_contact_n={"jar": 0.5})
        assert task.geometric_conditions(state)["lid_open"] is True
        # Lid unseated (support <= 0.02) opens jar
        state["entities"]["lid"] = _body((0.0, 0.0, 1.040), support_contact_n={"jar": 0.02})
        assert task.geometric_conditions(state)["lid_open"] is True

        # Evaluate precedence: success beats dropped & timeout in current HEAD
        state["sim_time_s"] = 120.0
        state["entities"]["fixture"] = _body((0.0, 0.0, 0.50))
        assert task.evaluate(state).status == TaskStatus.SUCCESS

        # Not success: dropped beats timeout
        task.latest["success"] = False
        assert task.evaluate(state).reason == "sample_dropped"
        state["entities"]["fixture"] = _body((0.0, 0.0, 0.80))
        assert task.evaluate(state).reason == "reaction_target_not_reached"


# =============================================================================
# [35] L-CARBONATE-01
# =============================================================================


class TestTask35Carbonate:
    @staticmethod
    def _make_task():
        doc = _load_task_params("L-CARBONATE-01")
        cfg = OmegaConf.create(OmegaConf.to_container(doc.parameters, resolve=True))
        cfg.entities = OmegaConf.to_container(doc.entities, resolve=True)
        task = CarbonateTask(cfg)
        task.sample_episode(0)
        return task

    @staticmethod
    def _state(sim_time_s: float, angle=-pi / 2, finger_pos=(0.30, 0.0, 0.90), forces=None):
        return {
            "sim_time_s": sim_time_s,
            "robot": {"finger_mid_position": list(finger_pos)},
            "entities": {
                "valve": {
                    "position": [0.0, 0.0, 0.90],
                    "angle_rad": angle,
                    "contact_force_n": forces
                    if forces is not None
                    else {"left_finger_n": 0.0, "right_finger_n": 0.0, "robot_n": 0.0},
                }
            },
        }

    def test_boundaries_dwell_timeout_and_nan_probe(self):
        task = self._make_task()
        task.process.solid = 0.45
        task.process.outlet_flow_ml_s = 0.0
        task.process.pending = 0.0
        task.solid_rate = 0.0

        # Positive 4.0 s dwell (1 step short -> RUNNING, exact -> SUCCESS)
        assert task.evaluate(self._state(50.0)).status == TaskStatus.RUNNING
        assert task.evaluate(self._state(53.995)).status == TaskStatus.RUNNING
        res = task.evaluate(self._state(54.0))
        assert res.status == TaskStatus.SUCCESS and res.score == 100

        # Retained lower bound boundary: pending pushes retained_bound just below 0.40 -> resets dwell
        task.quality_since = None
        task.process.solid = 0.4005
        task.process.pending = 0.0006  # retained_bound = 0.3999 < 0.4
        r_low = task.evaluate(self._state(60.0))
        assert r_low.status == TaskStatus.RUNNING
        assert task.goal_conditions["product_enough"] is False

        # Valve angle boundary: -pi/2 + 0.025 passes, +0.0251 fails
        task.process.solid = 0.45
        task.process.pending = 0.0
        task.evaluate(self._state(60.0, angle=-pi / 2 + 0.025))
        assert task.goal_conditions["valve_closed"] is True
        task.evaluate(self._state(60.0, angle=-pi / 2 + 0.0251))
        assert task.goal_conditions["valve_closed"] is False

        # Withdrawal boundary: 0.12 m passes, 0.1199 m fails
        task.evaluate(self._state(60.0, finger_pos=(0.12, 0.0, 0.90)))
        assert task.goal_conditions["released_and_withdrawn"] is True
        task.evaluate(self._state(60.0, finger_pos=(0.1199, 0.0, 0.90)))
        assert task.goal_conditions["released_and_withdrawn"] is False

        # NaN-safe release: NaN right_finger_n MUST be rejected
        task.evaluate(
            self._state(60.0, forces={"left_finger_n": 0.0, "right_finger_n": float("nan")})
        )
        assert task.goal_conditions["released_and_withdrawn"] is False

        # Exact timeout boundary: if 4.0 s dwell finishes at t == 90.0 s, SUCCESS wins
        task.quality_since = None
        assert task.evaluate(self._state(86.0)).status == TaskStatus.RUNNING
        assert task.evaluate(self._state(90.0)).status == TaskStatus.SUCCESS


# =============================================================================
# [36] TRACK-PACK-01
# =============================================================================


class TestTask36TrackPack:
    def test_track_clear_low_obstacle_rejects_dexterous_hand_contact(self):
        from rbench.task.tasks.track_clear import Task as TrackClearTask

        task = object.__new__(TrackClearTask)
        task.config = OmegaConf.create(
            {
                "required_laps": 1.0,
                "required_dwell_s": 0.0,
                "timeout_s": 180.0,
                "center_xy_m": [0.0, 0.0],
                "track_radius_m": 0.25,
                "low_motion_tolerance_m": 0.03,
                "drive_speed_m_s": 0.12,
                "drive_force_limit_n": 1.0,
                "obstacle_contact_gap_m": 0.002,
            }
        )
        task.origins = {"obstacle1": (0.25, 0.0, 0.82)}
        task.low_ids = ("obstacle1",)
        task.remove_ids = ("obstacle0",)
        task.obstacle_ids = ("obstacle0", "obstacle1")
        task.reset_state()
        task._recovery_started = True
        task._supported_travel = 2.0 * pi + 0.1
        task.travel = 2.0 * pi + 0.1

        def _make_state(hand_max_n: float):
            return {
                "sim_time_s": 30.0,
                "entities": {
                    "track": _body((0.0, 0.0, 0.80), floor_z=0.80),
                    "recovery": _body(
                        (-0.35, 0.0, 0.80),
                        floor_z=0.80,
                        half_size=(0.15, 0.15, 0.05),
                    ),
                    "cart": _body((0.25, 0.0, 0.84)),
                    "wheel0": _body((0.25, 0.0, 0.81), support_contact_n={"track": 0.5}),
                    "wheel1": _body((0.25, 0.0, 0.81), support_contact_n={"track": 0.5}),
                    "wheel2": _body((0.25, 0.0, 0.81), support_contact_n={"track": 0.5}),
                    "wheel3": _body((0.25, 0.0, 0.81), support_contact_n={"track": 0.5}),
                    "obstacle0": _body(
                        (-0.35, 0.0, 0.83),
                        support_contact_n={"recovery": 0.5},
                        contact_force_n={
                            "by_link_n": {"left_index_dp": 0.0},
                            "hand_max_n": 0.0,
                            "engagement_n": 0.0,
                            "robot_n": 0.0,
                        },
                    ),
                    "obstacle1": _body(
                        (0.25, 0.0, 0.82),
                        support_contact_n={"track": 0.5},
                        contact_force_n={
                            "by_link_n": {"left_index_dp": hand_max_n},
                            "hand_max_n": hand_max_n,
                            "engagement_n": 0.0,
                            "robot_n": 0.0,
                        },
                    ),
                },
            }

        task.recovery_interior = (0.15, 0.15)
        task._track_radius = task.config.track_radius_m
        assert task.low_obstacles_in_place(_make_state(0.20)) is False
        assert task.low_obstacles_in_place(_make_state(0.08)) is False
        assert task.low_obstacles_in_place(_make_state(float("nan"))) is False
        assert task.low_obstacles_in_place(_make_state(0.079)) is True


# =============================================================================
# [37] CUP-BOUNCE-01
# =============================================================================


class TestTask37CupBounce:
    def test_loading_dwell_reset_and_swapped_pads(self):
        from tests.unit.test_cup_bounce_stages import (
            body,
            find_and_capture,
            land,
            load,
            observe,
            scene,
        )

        task, state = scene()
        find_and_capture(task, state)
        ball = state["entities"]["ball"]
        ball.update(body(task.loading_position, "ramp"))
        assert observe(task, state, 0.2).metrics["score_loaded"] == 0
        assert observe(task, state, 0.495).metrics["score_loaded"] == 0
        assert observe(task, state, 0.5).metrics["score_loaded"] == 20

        ball["position"][0] += 0.026
        assert observe(task, state, 0.8).metrics["score_loaded"] == 20
        assert not task.loaded
        assert observe(task, state, 1.0).reason == "ball_not_loaded_before_release"

        task, state = scene()
        load(task, state)
        observe(task, state, 1.0)
        for i in range(2):
            wrong = f"pad{1 - i}"
            other = state["entities"][wrong]["position"]
            state["entities"][f"cup{i}"].update(body([*other[:2], 0.83], wrong))
        assert land(task, state).status == TaskStatus.RUNNING
        assert observe(task, state, 1.9).status == TaskStatus.RUNNING


# =============================================================================
# [38] CONVEYOR-DISTILL-01
# =============================================================================


class TestTask38ConveyorDistill:
    def test_supply_window_and_both_cups_required(self):
        from unittest.mock import patch

        task = object.__new__(ConveyorDistillTask)
        task.config = SimpleNamespace(
            work_ids=["work"],
            heads_id="waste",
            supply_speed_m_s=0.009,
            supply_departure_y_m=0.65,
        )
        task.received = set()
        state = {
            "sim_time_s": 10.0,
            "entities": {
                "work": _body((0.0, 0.65, 0.85)),
                "waste": _body((0.0, 0.20, 0.85)),
            },
        }
        with patch(
            "rbench.task.tasks.l_distill_01.Task.evaluate",
            lambda self, s: TaskResult(TaskStatus.SUCCESS),
        ):
            # Exact boundary y == 0.65 -> does NOT fail supply window (strict >),
            # but blocked from SUCCESS because received != 2
            assert task.evaluate(state).status == TaskStatus.RUNNING

            # y == 0.6501 while unreceived -> FAILURE
            state["entities"]["work"]["position"][1] = 0.6501
            r_miss = task.evaluate(state)
            assert (
                r_miss.status == TaskStatus.FAILURE
                and r_miss.reason == "receiver_missed_supply_window"
            )

            # Bilateral grasp adds to received -> y > 0.65 no longer fails
            with patch("rbench.task.tasks.l_distill_01.Task.update", lambda self, s, dt: ()):
                for name in ("work", "waste"):
                    state["entities"][name]["grasped"] = True
                    state["entities"][name]["contact_force_n"] = {
                        "left_finger_n": 0.5,
                        "right_finger_n": 0.5,
                    }
                task.update(state, 0.005)
            assert task.received == {"work", "waste"}
            assert task.evaluate(state).status == TaskStatus.SUCCESS


# =============================================================================
# [39] CONVEYOR-OXYGEN-01
# =============================================================================


class TestTask39ConveyorOxygen:
    def test_lamp_staging_parked_and_failure_branches(self):
        from unittest.mock import patch

        task = object.__new__(ConveyorOxygenTask)
        task.config = OmegaConf.create(
            {
                "supply_kind": "lamp",
                "supply_speed_m_s": 0.009,
                "supply_departure_y_m": 0.65,
                "lamp_station_xy_m": [-0.28, -0.26],
                "timeout_s": 240.0,
            }
        )
        task.received = False
        task.lamp_staged = False
        task.staging_since = None
        task.components = {}
        task.completed = set()

        state = {
            "sim_time_s": 5.0,
            "entities": {
                "chemistry__lamp": _body(
                    (-0.28, -0.26, 0.85), support_contact_n={"table_support": 0.5}
                ),
                "fixture": _body((-0.56, -0.32, 0.90), support_contact_n={"chemistry__stand": 0.5}),
            },
        }
        # Missed supply window before grasp
        s_miss = deepcopy(state)
        s_miss["entities"]["chemistry__lamp"]["position"][1] = 0.651
        assert task.evaluate(s_miss).reason == "lamp_missed_supply_window"

        # Lamp dropped
        s_drop = deepcopy(state)
        s_drop["entities"]["chemistry__lamp"]["position"][2] = 0.599
        assert task.evaluate(s_drop).reason == "lamp_dropped"

        # Lamp grasp -> stage for 0.5 s within 3 cm
        with patch(
            "rbench.task.tasks.conveyor_oxygen.SharedSceneTask.update", lambda self, s, dt: ()
        ):
            s_grasp = deepcopy(state)
            s_grasp["entities"]["chemistry__lamp"]["grasped"] = True
            s_grasp["entities"]["chemistry__lamp"]["contact_force_n"] = {
                "left_finger_n": 0.5,
                "right_finger_n": 0.5,
                "robot_n": 1.0,
            }
            task.update(s_grasp, 0.005)
            assert task.received is True and task.lamp_staged is False

            # Set down cleanly -> 0.495 s not enough, 0.500 s latches lamp_staged
            state["sim_time_s"] = 10.0
            task.update(state, 0.005)
            state["sim_time_s"] = 10.495
            task.update(state, 0.005)
            assert task.lamp_staged is False
            state["sim_time_s"] = 10.500
            task.update(state, 0.005)
            assert task.lamp_staged is True

        # Components complete but fixture not parked on stand -> stays RUNNING
        with patch(
            "rbench.task.tasks.conveyor_oxygen.SharedSceneTask.evaluate",
            lambda self, s: TaskResult(TaskStatus.SUCCESS, "all_components_complete"),
        ):
            s_unparked = deepcopy(state)
            s_unparked["entities"]["fixture"]["support_contact_n"] = {"chemistry__stand": 0.01}
            assert task.evaluate(s_unparked).status == TaskStatus.RUNNING
            assert task.evaluate(state).status == TaskStatus.SUCCESS


# =============================================================================
# [40] C-ORDER-CARTON-LAPTOP
# =============================================================================


class TestTask40OrderCartonLaptop:
    @staticmethod
    def _make_task(initial=("cargo3", "cargo0"), revision=("cargo3", "cargo2"), change_at=12.0):
        task = object.__new__(OrderCartonLaptopTask)
        task.config = SimpleNamespace(
            shipping_boundary=SimpleNamespace(
                polygon_xy_m=[[-0.15, -0.15], [0.15, -0.15], [0.15, 0.15], [-0.15, 0.15]]
            )
        )
        task._schedule = SimpleNamespace(initial=initial, revision=revision, change_at_s=change_at)
        task.home_positions = {
            "cargo3": (0.0, 0.0, 0.85),
            "cargo0": (0.1, 0.0, 0.85),
            "cargo2": (0.2, 0.0, 0.85),
        }
        task.corners = {"base": [(0, 0, 0)]}
        task.clutter_centers = {}
        task.parts = {
            "base": SimpleNamespace(
                parameters={
                    "mass_kg": 0.2,
                    "interior_half_size": (0.12, 0.12, 0.12),
                    "support_height_m": 0.01,
                }
            ),
            **{
                n: SimpleNamespace(parameters={"mass_kg": 0.2})
                for n in ("cargo3", "cargo0", "cargo2")
            },
        }
        task._reset_orders()
        return task

    def test_returned_dual_table_support_and_same_tick_revision_vs_commit_lock(self):
        from unittest.mock import patch

        task = self._make_task()
        # Dual table support vector sum > 0.1 N passes (0.06 + 0.06 = 0.12)
        state = {
            "sim_time_s": 10.0,
            "entities": {
                "base": _body((0.0, 0.0, 0.80)),
                "cargo3": _body((0.0, 0.0, 0.85)),
                "cargo0": _body((0.1, 0.0, 0.85)),
                "cargo2": _body(
                    (0.234, 0.0, 0.874),
                    support_contact_force_w={
                        "table_support": (0.0, 0.0, 0.06),
                        "table_slab_support": (0.0, 0.0, 0.06),
                    },
                    support_contact_n={"base": 0.0},
                ),
            },
        }
        assert task.returned("cargo2", state) is True
        # Exceed horizontal 3.5 cm tolerance -> False (note 0.235 - 0.2 = 0.034999999999999976 < 0.035!)
        state["entities"]["cargo2"]["position"][0] = 0.2351
        assert task.returned("cargo2", state) is False
        state["entities"]["cargo2"]["position"][0] = 0.2
        # Contact with carton base >= 0.01 -> False
        state["entities"]["cargo2"]["support_contact_n"]["base"] = 0.01
        assert task.returned("cargo2", state) is False
        state["entities"]["cargo2"]["support_contact_n"]["base"] = 0.0

        # Missing contact force key rejected (strict `k in forces`)
        state["entities"]["cargo2"]["contact_force_n"] = {"robot_n": 0.0}
        assert task.returned("cargo2", state) is False
        state["entities"]["cargo2"]["contact_force_n"] = {
            "robot_n": 0.0,
            "left_finger_n": 0.0,
            "right_finger_n": 0.0,
        }

        # Tray polygon boundary (2 mm tolerance)
        assert task.tray_contains_xy((0.1519, 0.0)) is True
        assert task.tray_contains_xy((0.1521, 0.0)) is False

        # Same-tick revision wins over handoff and resets self.since
        task.since = 10.0
        with (
            patch.object(OrderCartonLaptopTask, "cargo_ready", return_value=True),
            patch(
                "rbench.task.tasks.carton_ship.CartonShipTask.evaluate",
                lambda self, s: TaskResult(TaskStatus.RUNNING),
            ),
        ):
            state["sim_time_s"] = 12.0
            res = task.evaluate(state)
            assert task.order_version == 1
            assert task.current_order == ("cargo3", "cargo2")
            assert task.since is None
            assert res.status == TaskStatus.RUNNING

        # Once committed before revision, later revision does NOT revoke SUCCESS
        task2 = self._make_task(change_at=15.0)
        with (
            patch.object(OrderCartonLaptopTask, "cargo_ready", return_value=True),
            patch(
                "rbench.task.tasks.carton_ship.CartonShipTask.evaluate",
                lambda self, s: TaskResult(TaskStatus.SUCCESS),
            ),
        ):
            state["sim_time_s"] = 11.0
            r_commit = task2.evaluate(state)
            assert r_commit.status == TaskStatus.SUCCESS
            assert task2.delivery_committed is True
            state["sim_time_s"] = 20.0  # past revision time
            r_after = task2.evaluate(state)
            assert r_after.status == TaskStatus.SUCCESS
            assert task2.order_version == 0


# =============================================================================
# [41] C-BOWL-SETS
# =============================================================================


class TestTask41BowlSets:
    @staticmethod
    def _make_task():
        task = object.__new__(BowlSetsTask)
        task.config = SimpleNamespace(
            belt_speed_m_s=0.012, departure_y_m=0.65, required_dwell_s=0.7, timeout_s=220.0
        )
        task.parts = {
            "blue_large": SimpleNamespace(
                parameters={"half_size": (0.08, 0.08, 0.04), "mass_kg": 0.40},
                prim_path="/World/Objects/blue_large",
            ),
            "blue_small": SimpleNamespace(
                parameters={"half_size": (0.055, 0.055, 0.03), "mass_kg": 0.24},
                prim_path="/World/Objects/blue_small",
            ),
            "cream_large": SimpleNamespace(
                parameters={"half_size": (0.08, 0.08, 0.04), "mass_kg": 0.40},
                prim_path="/World/Objects/cream_large",
            ),
            "cream_small": SimpleNamespace(
                parameters={"half_size": (0.055, 0.055, 0.03), "mass_kg": 0.24},
                prim_path="/World/Objects/cream_small",
            ),
            "blue_tray": SimpleNamespace(
                parameters={"interior_half_size": (0.14, 0.14, 0.02)},
                prim_path="/World/Objects/blue_tray",
            ),
            "cream_tray": SimpleNamespace(
                parameters={"interior_half_size": (0.14, 0.14, 0.02)},
                prim_path="/World/Objects/cream_tray",
            ),
        }
        pts = ((-0.14, -0.14), (0.14, -0.14), (0.14, 0.14), (-0.14, 0.14))
        task.tray_interior_edges = tuple(zip(pts, (*pts[1:], pts[0])))
        task.since = None
        task.outcome = None
        task.last_speed = None
        return task

    @staticmethod
    def _good_state(sim_time_s: float = 20.0):
        return {
            "sim_time_s": sim_time_s,
            "contact_points": [
                (
                    "/World/Objects/blue_large/mesh",
                    "/World/Objects/blue_tray/ContactGeometry/floor_0",
                    (0.0, 0.0, 0.80),
                    (0.0, 0.0, 1.0),
                ),
                (
                    "/World/Objects/cream_large/mesh",
                    "/World/Objects/cream_tray/ContactGeometry/floor_0",
                    (0.0, 0.30, 0.80),
                    (0.0, 0.0, 1.0),
                ),
            ],
            "entities": {
                "blue_tray": _body(
                    (0.0, 0.0, 0.80),
                    floor_z=0.80,
                    support_contact_force_w={"conveyor": (0.0, 0.0, 5.0)},
                ),
                "cream_tray": _body(
                    (0.0, 0.30, 0.80),
                    floor_z=0.80,
                    support_contact_force_w={"conveyor": (0.0, 0.0, 5.0)},
                ),
                "blue_large": _body(
                    (0.0, 0.0, 0.80),
                    support_contact_n={"blue_tray": 3.0},
                    support_contact_force_w={"blue_tray": (0.0, 0.0, 3.0)},
                ),
                "blue_small": _body(
                    (0.0, 0.0, 0.82),
                    support_contact_n={"blue_large": 1.0},
                    support_contact_force_w={"blue_large": (0.0, 0.0, 1.0)},
                ),
                "cream_large": _body(
                    (0.0, 0.30, 0.80),
                    support_contact_n={"cream_tray": 3.0},
                    support_contact_force_w={"cream_tray": (0.0, 0.0, 3.0)},
                ),
                "cream_small": _body(
                    (0.0, 0.30, 0.82),
                    support_contact_n={"cream_large": 1.0},
                    support_contact_force_w={"cream_large": (0.0, 0.0, 1.0)},
                ),
            },
        }

    def test_nesting_delivery_dwell_and_failure_precedence(self):
        task = self._make_task()
        st = self._good_state(0.0)
        assert task.evaluate(st).status == TaskStatus.RUNNING
        st["sim_time_s"] = 0.695
        assert task.evaluate(st).status == TaskStatus.RUNNING
        st["sim_time_s"] = 0.7
        assert task.evaluate(st).status == TaskStatus.SUCCESS

        # Cross-color nesting rejected (small bowl supported by wrong-color large bowl)
        task2 = self._make_task()
        s_mix = self._good_state(20.0)
        s_mix["entities"]["blue_small"]["support_contact_force_w"] = {
            "cream_large": (0.0, 0.0, 1.0)
        }
        assert task2.nested("blue", s_mix) is False

        # Horizontal separation radial boundary (half_size.x = 0.08)
        s_xy = self._good_state(20.0)
        s_xy["entities"]["blue_small"]["position"][0] = 0.081
        assert task2.nested("blue", s_xy) is False
        s_xy["entities"]["blue_small"]["position"][0] = 0.079
        assert task2.nested("blue", s_xy) is True

        # Hardcoded upward support threshold: 0.64 * 9.81 * 0.3 = 1.88352 N
        s_sup = self._good_state(20.0)
        s_sup["entities"]["blue_large"]["support_contact_force_w"]["blue_tray"] = (0.0, 0.0, 1.88)
        assert task2.pair_delivered("blue", s_sup) is False
        s_sup["entities"]["blue_large"]["support_contact_force_w"]["blue_tray"] = (0.0, 0.0, 1.89)
        assert task2.pair_delivered("blue", s_sup) is True

        # Timeout beats success at exact now == timeout_s
        task3 = self._make_task()
        assert task3.evaluate(self._good_state(219.3)).status == TaskStatus.RUNNING
        r_to = task3.evaluate(self._good_state(220.0))
        assert r_to.status == TaskStatus.FAILURE and r_to.reason == "timeout"


# =============================================================================
# [43] C-EXTRACT-TITRATE (cup alignment gap check vs L-TITRATE-01 projection)
# =============================================================================


class TestTask43ExtractTitrateGap:
    def test_cup_under_burette_approximate_vs_tilt_and_offset(self):
        task = object.__new__(ExtractTitrateTask)
        task.fixture = SimpleNamespace(position=(0.0, 0.0, 0.80))
        task.outlet_local = (0.0, 0.0, 0.20)
        task.receiver_vessel = {"access_radius_m": 0.025, "rim_m": 0.09, "floor_m": 0.003}
        task.by_id = {"receiver": SimpleNamespace(parameters={"half_size": (0.03, 0.03, 0.045)})}
        # Centered upright -> True
        st = {
            "entities": {"receiver": _body((0.0, 0.0, 0.85))},
            "rays": {"titrant_outlet": {"entity_id": "receiver"}},
        }
        assert task._cup_under_burette(st) is True
        # Tilted ~10 deg (cos(10 deg) = 0.9855 > 0.98): root XY is centered, rim shifts ~15 mm
        # AUDIT NOTE: approximate check still accepts tilted rim because it checks root XY not projected aperture
        st_tilt = {
            "entities": {"receiver": _body((0.0, 0.0, 0.85), rotation=_rot_x(0.17))},
            "rays": {"titrant_outlet": {"entity_id": "receiver"}},
        }
        assert task._cup_under_burette(st_tilt) is True


# =============================================================================
# [44] C-PICKLE-IRON-OXYGEN
# =============================================================================


class TestTask44PickleIronOxygen:
    @staticmethod
    def _make_task():
        task = object.__new__(PickleIronOxygenTask)
        task.config = OmegaConf.create(
            {
                "timeout_s": 360.0,
                "visual_hz": 10,
                "acid_id": "acid_bath",
                "rinse_id": None,
                "preparation_requires_rinse": False,
            }
        )
        task.model = SimpleNamespace(
            initial_metal_iron_g=1.0,
            config={
                "maximum_preparation_rust_fraction": 0.05,
                "required_jar_conversion_fraction": 0.15,
                "required_sustained_reaction_s": 5.0,
            },
            solid_radius_ratios=lambda: np.ones(80),
            step=None,
        )
        task._prepared = False
        task._prepared_flame_energy_j = 0.0
        task._overall_success = False
        task._qualified_jar_iron_g = 0.0
        task._qualified_sustained_s = 0.0
        task._last_jar_iron_g = 0.0
        task._acid_severed = False
        task._retrieval = {"extracted": True}
        task._subtask_conditions = {}
        task._subtask_completed_at = {}
        task._score_status = TaskStatus.RUNNING
        task.visual_tick = 100  # skip _coil_visuals at sim_time_s=10.0 * 10
        task._visual_cache = ()
        task.spark_display = SimpleNamespace(advance=lambda *a, **k: None)
        task.latest = {
            "jar_conversion_fraction": 0.0,
            "sustained_reaction_s": 0.0,
            "sample_temperature_k": 300.0,
            "oxygen_fraction": 0.9,
            "old_rust_remaining_fraction": 0.50,
            "metal_acid_dissolved_iron_g": 0.0,
            "film_chloride_mol": 0.0,
            "iron_remaining_g": 1.0,
            "jar_reacted_iron_g": 0.0,
            "reaction_rate_g_s": 0.0,
            "flame_energy_j": 0.0,
            "preparation_quality_ok": False,
        }
        return task

    def test_no_retroactive_credit_for_dirty_burn_and_irreversible_metal_failure(self):
        from unittest.mock import patch

        task = self._make_task()
        state = {
            "sim_time_s": 10.0,
            "entities": {
                "fixture": _body((0.0, 0.0, 0.90)),
                "jar": _body((0.30, 0.0, 0.80)),
                "lid": _body((0.30, 0.0, 1.04)),
            },
        }

        # Step 1: Burn inside jar BEFORE cleaning (old_rust = 0.50) -> reacted 0.20 g must NOT count
        def step_dirty(dt, **kw):
            task.latest.update(
                jar_reacted_iron_g=0.20,
                jar_conversion_fraction=0.20,
                sustained_reaction_s=6.0,
                iron_remaining_g=0.80,
            )
            return dict(task.latest)

        task.model.step = step_dirty
        with (
            patch(
                "rbench.task.tasks.iron_oxygen.IronOxygenTask.geometric_conditions",
                return_value={
                    "in_jar": True,
                    "in_flame": False,
                    "lid_open": True,
                    "on_gauze": False,
                },
            ),
            patch.object(PickleIronOxygenTask, "_wetting", return_value=((), 0.0)),
        ):
            task.update(state, 0.005)
        assert task._prepared is False
        assert task._qualified_jar_iron_g == 0.0
        assert task._qualified_sustained_s == 0.0
        assert task._overall_success is False

        # Step 2: Clean in acid (af > 0) -> still NOT prepared while still wetted
        def step_clean(dt, **kw):
            task.latest.update(old_rust_remaining_fraction=0.04)
            return dict(task.latest)

        task.model.step = step_clean
        with (
            patch(
                "rbench.task.tasks.iron_oxygen.IronOxygenTask.geometric_conditions",
                return_value={
                    "in_jar": False,
                    "in_flame": False,
                    "lid_open": True,
                    "on_gauze": False,
                },
            ),
            patch.object(PickleIronOxygenTask, "_wetting", return_value=((), 0.2)),
        ):
            task.update(state, 0.005)
        assert task._prepared is False

        # Step 3: Lift out of acid (af == 0, outside jar & flame) -> _prepared becomes True
        with (
            patch(
                "rbench.task.tasks.iron_oxygen.IronOxygenTask.geometric_conditions",
                return_value={
                    "in_jar": False,
                    "in_flame": False,
                    "lid_open": True,
                    "on_gauze": False,
                },
            ),
            patch.object(PickleIronOxygenTask, "_wetting", return_value=((), 0.0)),
        ):
            task.update(state, 0.005)
        assert task._prepared is True
        assert task._qualified_jar_iron_g == 0.0  # earlier dirty 0.20 g stays excluded

        # Step 4: Irreversible insufficient metal failure when remaining + qualified < 0.15 g
        task.latest["iron_remaining_g"] = 0.149
        r_insuf = task.evaluate(state)
        assert (
            r_insuf.status == TaskStatus.FAILURE
            and r_insuf.reason == "irreversible_insufficient_metal"
        )

        # Step 5: Acid severed wire takes precedence over insufficient metal
        task._acid_severed = True
        assert task.evaluate(state).reason == "acid_severed_wire"


# =============================================================================
# [45] DRAWER-DISPATCH-01
# =============================================================================


class TestTask45DrawerDispatch:
    @staticmethod
    def _make_task():
        task = object.__new__(DrawerDispatchTask)
        task.config = OmegaConf.create(
            dict(
                belt_speed_m_s=0.004,
                belt_start_s=0.0,
                departure_y_m=0.65,
                tray_inner_half_size_m=(0.14, 0.14),
                tray_wall_height_m=0.054,
                lost_height_m=0.60,
                required_dwell_s=0.6,
                timeout_s=240.0,
            )
        )
        task.stock = {
            "tube0": ("tube", 1),
            "carton3": ("carton", 3),
            "carton1": ("carton", 1),
        }
        task.geometry = {
            "tube0": {"type": "cylinder", "axis": 0, "radius_m": 0.025, "half_length_m": 0.06},
            "carton3": None,
            "carton1": None,
        }
        task.reset_state()
        return task

    @staticmethod
    def _state(sim_time_s: float, tray_y: float = 0.20, tray_vy: float = 0.004):
        return {
            "sim_time_s": sim_time_s,
            "entities": {
                "tray": _body(
                    (0.0, tray_y, 0.80),
                    floor_z=0.80,
                    velocity=[0.0, tray_vy, 0.0],
                    support_contact_n={"conveyor": 2.0},
                    support_contact_force_w={"conveyor": (0, 0, 2.0)},
                ),
                "tube0": _body(
                    (0.0, tray_y - 0.05, 0.825),
                    half_size=(0.06, 0.025, 0.025),
                    velocity=[0.0, tray_vy, 0.0],
                    support_contact_n={"tray": 0.5},
                    support_contact_force_w={"tray": (0, 0, 0.5)},
                ),
                "carton3": _body(
                    (0.0, tray_y + 0.05, 0.83),
                    half_size=(0.04, 0.04, 0.03),
                    velocity=[0.0, tray_vy, 0.0],
                    support_contact_n={"tray": 0.5},
                    support_contact_force_w={"tray": (0, 0, 0.5)},
                ),
                "carton1": _body(
                    (-0.50, 0.0, 0.83),
                    half_size=(0.04, 0.04, 0.03),
                ),
            },
        }

    def test_cylinder_roll_invariance_extra_parcel_and_actual_departure(self):
        task = self._make_task()
        st = self._state(10.0, tray_y=0.40)

        # Axial roll of cylinder around X by 45 deg must NOT inflate Y/Z radius
        st_roll = deepcopy(st)
        st_roll["entities"]["tube0"]["rotation"] = _rot_x(pi / 4)
        _, ext = task.tray_local(st_roll["entities"]["tube0"], st_roll["entities"]["tray"], "tube0")
        assert abs(ext[1] - 0.025) < 1e-9 and abs(ext[2] - 0.025) < 1e-9

        # Settled on tray for >0.6 s BEFORE departure_y_m stays RUNNING
        assert task.evaluate(self._state(10.0, tray_y=0.40)).status == TaskStatus.RUNNING
        assert task.evaluate(self._state(11.0, tray_y=0.649)).status == TaskStatus.RUNNING
        # Arriving at departure_y_m with stable >= 0.6 s and vy > 0.001 -> SUCCESS
        assert task.evaluate(self._state(11.1, tray_y=0.65)).status == TaskStatus.SUCCESS

        # Extra 3rd parcel hovered above tray (local_z - ext_z < 0.22) rejects shipment
        task2 = self._make_task()
        s_extra = self._state(10.0, tray_y=0.65)
        s_extra["entities"]["carton1"]["position"] = [0.0, 0.65, 0.98]  # 0.18 - 0.03 = 0.15 < 0.22
        aboard, ready = task2.cargo(s_extra)
        assert len(aboard) == 3 and ready is False

        # Arriving at departure_y_m with tray stalled (vy <= 0.001) latches FAILURE
        task3 = self._make_task()
        task3.evaluate(self._state(10.0, tray_y=0.60, tray_vy=0.004))
        r_stall = task3.evaluate(self._state(11.0, tray_y=0.65, tray_vy=0.001))
        assert r_stall.status == TaskStatus.FAILURE
        assert r_stall.reason == "incorrect_or_unstable_shipment"

        # Contact at the release threshold blocks settled cargo.
        held = self._state(10.0, tray_y=0.40)
        held["entities"]["tube0"]["contact_force_n"]["right_finger_n"] = 0.1
        assert not task.parcel_settled(held["entities"]["tube0"], held["entities"]["tray"], "tube0")
