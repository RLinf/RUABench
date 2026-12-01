"""Small-fix regressions using native predicates/models, no HF or simulator.

Poses and contacts are controlled CPU fixtures. The metadata-free W-U14 test
uses the original unannotated support-height fallback; real apple/tray evidence
belongs to the separate physical audit and is not recreated here.
"""

from math import pi
from types import SimpleNamespace

import pytest
from omegaconf import OmegaConf

from rbench.task.base import TaskStatus
from rbench.task.shared.assembly import assembly_seated
from rbench.task.tasks.electrorecovery import ElectrorecoveryConfig
from rbench.task.tasks.electrorecovery import Task as ElectroTask
from rbench.task.tasks.w_u14 import Task as OrderTask


def order_seat(x=0.0, y=0.0):
    task = OrderTask.__new__(OrderTask)
    task.config = OmegaConf.create({"return_to_source_box": False})
    half_size = [0.020, 0.015, 0.025]
    task.definitions = [
        SimpleNamespace(entity_id="part0", parameters={"half_size": half_size}),
        SimpleNamespace(entity_id="carrier0", parameters={"support_height_m": 0.01}),
    ]
    paths = {"part0": "/World/part0", "carrier0": "/World/carrier0"}
    rotation = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
    state = {
        "entities": {
            "part0": {
                "position": [x, y, 0.835],
                "half_size": half_size,
                "extents": half_size,
                "rotation": rotation,
                "velocity": [0.0, 0.0, 0.0],
                "link_velocity": [0.0, 0.0, 0.0],
            },
            "carrier0": {
                "position": [0.0, 0.0, 0.8],
                "floor_z": 0.81,
                "velocity": [0.0, 0.0, 0.0],
            },
        },
        "assembly": {
            "kind": "tools",
            "slots": [{"entity_id": "carrier0", "floor_part": "body_floor"}],
            "paths": paths,
            "robot_path": "/World/Robot",
        },
        "contact_pairs": [(paths["part0"], paths["carrier0"] + "/body_floor")],
    }
    return task, state


def test_wu14_accepts_60mm_offset_without_changing_shared_default():
    task, state = order_seat(x=0.060)
    assert task.placement_good(state, 0, 0)
    assert not assembly_seated(state, 0, 0)


@pytest.mark.parametrize("sign", [-1, 1])
@pytest.mark.parametrize("offset,allowed", [(0.064999, True), (0.065, False), (0.065001, False)])
def test_wu14_x_window_remains_strict_on_both_sides(sign, offset, allowed):
    task, state = order_seat(x=sign * offset)
    assert bool(task.placement_good(state, 0, 0)) is allowed


@pytest.mark.parametrize("sign", [-1, 1])
@pytest.mark.parametrize("offset,allowed", [(0.037999, True), (0.038, False)])
def test_wu14_y_window_is_still_38mm(sign, offset, allowed):
    task, state = order_seat(y=sign * offset)
    assert bool(task.placement_good(state, 0, 0)) is allowed


@pytest.mark.parametrize("fault", ["no_floor_support", "robot_contact", "relative_speed", "height"])
def test_wu14_wider_x_window_preserves_other_physical_conditions(fault):
    task, state = order_seat(x=0.060)
    if fault == "no_floor_support":
        state["contact_pairs"] = []
    elif fault == "robot_contact":
        state["contact_pairs"].append(("/World/part0", "/World/Robot/finger"))
    elif fault == "relative_speed":
        state["entities"]["part0"]["link_velocity"][0] = 0.05
    else:
        state["entities"]["part0"]["position"][2] += 0.009
    assert not task.placement_good(state, 0, 0)


@pytest.mark.parametrize("offset,allowed", [(0.044999, True), (0.045, False), (0.060, False)])
def test_shared_assembly_default_stays_at_strict_45mm(offset, allowed):
    _, state = order_seat(x=offset)
    assert bool(assembly_seated(state, 0, 0)) is allowed


def released_electro_process():
    task = ElectroTask.__new__(ElectroTask)
    task.model_config = ElectrorecoveryConfig(current_a=0.30)
    task.open_angle_rad = pi / 2
    task.max_open_speed_rad_s = 0.05
    task.release_contact_n = 0.1
    task.max_open_drift_rad = pi / 180
    task.dwell_s = 2.0
    task.timeout_s = 420.0
    task._reset_state()
    # Actual native integration supplies a valid deposit precondition. The
    # released circuit state is explicitly controlled, not a robot trajectory.
    task.model.step(75.0, enabled=True)
    assert task.model.quality()["quality_ok"]
    task.circuit_closed = False
    task.off_since_s = task.model.time_s
    state = {
        "entities": {
            "knife_switch": {
                "angle_rad": pi / 2,
                "angular_velocity_rad_s": 0.0,
                "grasped": False,
                "contact_force_n": {"left_finger_n": 0.0, "right_finger_n": 0.0},
            }
        }
    }
    assert task.evaluate(state).status == TaskStatus.RUNNING
    return task, state


def test_electro_exact_one_degree_does_not_restart_the_two_second_timer():
    task, state = released_electro_process()
    started = task.stable_since_s
    task.model.step(1.995, enabled=False)
    state["entities"]["knife_switch"]["angle_rad"] += pi / 180
    # Binary subtraction produces a tiny excess over the nominal one degree.
    consumed = state["entities"]["knife_switch"]["angle_rad"] - pi / 2
    assert consumed > task.max_open_drift_rad
    assert task.evaluate(state).status == TaskStatus.RUNNING
    assert task.stable_since_s == started
    task.model.step(0.005, enabled=False)
    assert task.evaluate(state).status == TaskStatus.SUCCESS


def test_electro_one_degree_plus_meaningful_excess_still_restarts_timer():
    task, state = released_electro_process()
    task.model.step(1.995, enabled=False)
    state["entities"]["knife_switch"]["angle_rad"] += pi / 180 + 1e-8
    assert task.evaluate(state).status == TaskStatus.RUNNING
    assert task.stable_since_s == task.model.time_s
    task.model.step(0.005, enabled=False)
    assert task.evaluate(state).status == TaskStatus.RUNNING
