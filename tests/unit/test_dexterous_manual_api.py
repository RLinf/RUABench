"""Public batched actions retain real hand coordinates and atomic validation."""

from types import SimpleNamespace

import numpy as np
import pytest

from rbench.motion.actions import ActionController
from rbench.motion.types import ordered_positions
from rbench.runtime.environment import RBenchEnvironment


class Robot:
    robot_id = "panda"
    joint_names = tuple(f"arm{i}" for i in range(7))
    joint_limits = ((-2.0, 2.0),) * 7
    hand_joint_names = tuple(f"finger{i}" for i in range(22))
    hand_joint_limits = ((-0.5, 1.5),) * 22
    supports_gripper_width = False
    gripper_max_width_m = None

    def arm_positions(self):
        return (0.0,) * 7

    def hand_positions(self):
        return (0.1,) * 22

    def validate_hand_positions(self, values, names=None):
        return ordered_positions(
            names or self.hand_joint_names, values, self.hand_joint_names, self.hand_joint_limits
        )


def run_fixture(mode="joint_abs", *, count=1, panda=False):
    run = object.__new__(RBenchEnvironment)
    run._client, run._initialized, run._manual = False, True, True
    run.action_mode = mode
    run.config = SimpleNamespace(run=SimpleNamespace(control_hz=25))
    run.slots = []
    for i in range(count):
        robot = Robot()
        if panda:
            robot.supports_gripper_width = True
            robot.gripper_max_width_m = 0.08
        motion = SimpleNamespace(config={"goal_timeout_s": 10}, status="idle")
        controller = ActionController(robot, motion, control_hz=25)
        run.slots.append(
            SimpleNamespace(
                index=i,
                active=True,
                world=SimpleNamespace(robot=robot),
                actions=controller,
                world_state={"sim_time_s": 0},
            )
        )
    return run


@pytest.mark.parametrize("mode", ["hand_abs", "hand_delta"])
def test_constructor_accepts_native_hand_modes(mode, tmp_path):
    config = SimpleNamespace(
        run=SimpleNamespace(
            mode="offline",
            seeds=[0],
            parallel_physics_threads=1,
            control_hz=25,
            parallel_planners=1,
            output=str(tmp_path),
        ),
        environment=SimpleNamespace(
            rendering=SimpleNamespace(gpu_id=0),
            simulation=SimpleNamespace(physics_hz=200, profile_timing=False),
        ),
        policy=SimpleNamespace(kind="manual"),
    )
    env = RBenchEnvironment(object(), config, action_mode=mode)
    assert env.action_mode == mode


@pytest.mark.parametrize("mode", ["hand_abs", "hand_delta"])
def test_hand_action_spec_has_real_dimension_limits_and_units(mode):
    spec = run_fixture(mode, count=2).action_spec
    assert spec["shape"] == (2, 22)
    assert spec["joint_names"] == Robot.hand_joint_names
    assert spec["hand_joint_limits"] == Robot.hand_joint_limits
    assert spec["hand_joint_units"] == "rad"
    assert spec["supports_gripper_width"] is False
    assert "gripper_unit" not in spec


def test_panda_action_spec_preserves_original_schema():
    assert run_fixture(panda=True).action_spec == {
        "kind": "joint_abs",
        "shape": (1, 7),
        "joint_names": Robot.joint_names,
        "frame": "base",
        "quaternion_order": "wxyz",
        "control_hz": 25,
        "gripper_unit": "m",
        "delta_reference": "chunk_start",
    }


def test_step_expands_hand_targets_without_changing_name_order():
    run = run_fixture()
    captured = {}
    run.chunk_step = lambda payload: captured.update(payload)
    names = list(reversed(Robot.hand_joint_names))
    run.step(
        {
            "values": np.zeros((1, 7)),
            "hand_positions_rad": np.ones((1, 22)),
            "hand_joint_names": names,
        }
    )
    assert captured["values"].shape == (1, 1, 7)
    assert captured["hand_positions_rad"].shape == (1, 1, 22)
    assert captured["hand_joint_names"] == names


@pytest.mark.parametrize("mode,expected", [("hand_abs", 0.2), ("hand_delta", 0.3)])
def test_hand_modes_reach_production_controller_with_every_joint(mode, expected):
    run = run_fixture(mode)
    keys, count = run._submit_chunk({"values": np.full((1, 1, 22), 0.2)})
    assert count == 1 and len(keys) == 1
    queued = run.slots[0].actions.queue[0]
    assert queued["action"].joint_names == Robot.hand_joint_names
    np.testing.assert_allclose(queued["hand_target"], expected)
    assert queued["goal"].positions_rad == (0.0,) * 7


def test_joint_plus_hand_reorders_names_and_keeps_arm_goal():
    run = run_fixture()
    names = tuple(reversed(Robot.hand_joint_names))
    hand = np.linspace(0.0, 1.0, 22)
    run._submit_chunk(
        {
            "values": np.full((1, 1, 7), 0.2),
            "hand_positions_rad": hand[None, None, :],
            "hand_joint_names": names,
        }
    )
    queued = run.slots[0].actions.queue[0]
    np.testing.assert_allclose(queued["goal"].positions_rad, 0.2)
    np.testing.assert_allclose(queued["hand_target"], hand[::-1])


@pytest.mark.parametrize("shape", [(1, 22), (1, 2, 22), (1, 1, 21), (2, 1, 22)])
def test_invalid_hand_shape_does_not_enqueue(shape):
    run = run_fixture()
    with pytest.raises(ValueError):
        run._submit_chunk({"values": np.zeros((1, 1, 7)), "hand_positions_rad": np.zeros(shape)})
    assert not run.slots[0].actions.queue


@pytest.mark.parametrize("bad", [2.0, float("nan"), float("inf")])
def test_bad_second_environment_rejects_whole_batch(bad):
    run = run_fixture(count=2)
    targets = np.zeros((2, 1, 22))
    targets[1, 0, 3] = bad
    with pytest.raises(ValueError):
        run._submit_chunk({"values": np.zeros((2, 1, 7)), "hand_positions_rad": targets})
    assert all(not slot.actions.queue and not slot.actions.chunks for slot in run.slots)


def test_ee_plus_hand_stays_rejected_before_enqueue():
    run = run_fixture("ee_abs")
    with pytest.raises(ValueError, match="locks the measured hand"):
        run._submit_chunk(
            {
                "values": np.asarray([[[0.1, 0.2, 0.3, 1, 0, 0, 0]]]),
                "hand_positions_rad": np.zeros((1, 1, 22)),
            }
        )
    assert not run.slots[0].actions.queue


def test_panda_gripper_width_still_supported_and_hand_side_channel_rejected():
    run = run_fixture(panda=True)
    run._submit_chunk({"values": np.zeros((1, 1, 7)), "gripper_width_m": np.full((1, 1, 1), 0.04)})
    assert run.slots[0].actions.queue[0]["action"].gripper_width_m == 0.04
    fresh = run_fixture(panda=True)
    with pytest.raises(ValueError, match="independently controlled"):
        fresh._submit_chunk(
            {"values": np.zeros((1, 1, 7)), "hand_positions_rad": np.zeros((1, 1, 22))}
        )


def test_multi_delta_requires_explicit_acceptance_reference():
    run = run_fixture("hand_delta")
    with pytest.raises(ValueError, match="chunk_start"):
        run._submit_chunk({"values": np.full((1, 2, 22), 0.1)})
    run._submit_chunk({"values": np.full((1, 2, 22), 0.1), "delta_reference": "chunk_start"})
    assert len(run.slots[0].actions.queue) == 2
    for queued in run.slots[0].actions.queue:
        np.testing.assert_allclose(queued["hand_target"], 0.2)
