"""Exercise the owner queue and real RGB-D buffer reads without Isaac Sim."""

from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace as NS
from unittest.mock import Mock

import numpy as np
import pytest
from omegaconf import OmegaConf

from policy.common.embodiment import EMBODIMENT_PRESETS, EmbodimentContract
from ruabench.core.config import merge, read_document
from ruabench.env.camera.render import Renderer
from ruabench.env.planner.actions import (
    ActionController,
    RobotAction,
    resolve_action,
    resolve_hand_action,
)
from ruabench.env.planner.arm_actions import ArmActions
from ruabench.env.robot.manager import RobotManager
from ruabench.env.robot.profile import ROBOT_CONFIGS, load_robot_profile, resolve_robot_config
from ruabench.runner.environment import RUABenchEnvironment
from ruabench.runner.evaluation.run.layouts import check_policy_arms
from ruabench.runner.interactive import InteractiveBridgeGroup, Request
from ruabench.runner.recording.eval_layout import layout_target, robot_embodiment
from ruabench.task.registry import task_config_path


def _episode(embodiment="panda_gripper", *, depth=True, overrides=None):
    config = read_document(ROBOT_CONFIGS[embodiment])
    robot_config = resolve_robot_config(merge(config, overrides or {}))
    assert robot_embodiment(robot_config) == embodiment
    arms = robot_config.arms
    dual = len(arms) == 2
    camera = OmegaConf.create(
        {
            "width": 3,
            "height": 2,
            "frequency_hz": 10,
            "depth": depth,
            "view": "front",
            "wrist": {
                "vertical_fov_degrees": 90,
                "clipping_range_m": [0.01, 5],
                "per_arm": {"right": {"vertical_fov_degrees": 60, "clipping_range_m": [0.02, 4]}},
            },
        }
    )
    renderer = object.__new__(Renderer)
    renderer.view_names = (
        ("external", "wrist_left", "wrist_right") if dual else ("external", "wrist")
    )
    if dual:
        renderer.primary_wrist_view = "wrist_right"
    # Two environment slots per view. Only the second one may be read.
    renderer.buffers = np.zeros((1, len(renderer.view_names) * 2, 2, 3, 4), np.uint8)
    renderer.depth_buffers = np.zeros(renderer.buffers.shape[:-1], np.float32) if depth else None
    renderer.last = {"buffer": 0, "frame_id": 7, "sim_time_s": 1.05, "cameras": {}}
    for i, name in enumerate(renderer.view_names):
        renderer.buffers[0, 2 * i + 1] = (i + 1, 2, 3, 255)
        if depth:
            renderer.depth_buffers[0, 2 * i + 1] = [[i + 1, -1, np.inf], [np.nan, 0, 0.5]]
        renderer.last["cameras"][name] = {"poses": [None, [32 + i, 0, 1, 0, 0, 0, 1]]}
    robots, states = {}, {}
    for i, (name, arm) in enumerate(arms.items()):
        profile = load_robot_profile(arm)
        dof = len(profile.arm_joint_names)
        fingers = len(profile.hand_joint_names)
        positions = [i + j / 10 for j in range(dof)]
        base = {"position_m": [32 + i, 0, 0], "orientation_wxyz": [1, 0, 0, 0], "hidden": True}
        robots[name] = NS(
            robot_id=name,
            arm_ids=tuple(range(dof, 0, -1)),
            joint_names=profile.arm_joint_names,
            joint_limits=tuple((-i - 1, i + 1) for i in range(dof)),
            arm_positions=Mock(return_value=positions),
            description=Mock(return_value={"base_pose": base, "asset_path": "private"}),
            supports_gripper_width=profile.supports_gripper_width,
            gripper_max_width_m=profile.gripper_max_width_m,
            profile=profile,
            tactile_pads=profile.tactile_pads,
            ee_link=profile.ee_link,
            hand_joint_names=profile.hand_joint_names,
            hand_joint_limits=((-1, 1),) * fingers,
        )
        states[name] = {
            "joint_pos": [99, *reversed(positions)],
            "hand_position": [i, 0, 0.5],
            "hand_quaternion": [1, 0, 0, 0],
            "finger_gap": 0.04,
            "hand_joint_pos": [j / 100 for j in range(fingers)],
            "tactile": {"by_link_n": {"wrist": 42}},
            "finger_applied_effort_n": [9, 9],
            "object_pose": "private",
        }
    world = NS(
        robot=next(iter(robots.values())),
        robots=robots,
        camera=NS(camera_pose=lambda view: {"vertical_fov_degrees": 90}),
    )
    state = {"sim_time_s": 0.09, "robot": next(iter(states.values())), "objects": "private"}
    if dual:
        state["robots"] = states
    slot = NS(
        index=1,
        world=world,
        state=state,
        world_state={
            "sensors": {
                name: {
                    "joint_vel": [-i - j / 10 for j in range(len(robot.arm_ids))],
                    "hand_joint_vel": [i - j / 100 for j in range(len(robot.hand_joint_names))],
                    "joint_torque_nm": [0.5] * len(robot.arm_ids),
                    "tactile": {
                        **{
                            finger: [i, j, 3, 4, 5, 6]
                            for j, finger in enumerate(robot.tactile_pads)
                        },
                        "palm": [42] * 6,
                    },
                }
                for i, (name, robot) in enumerate(robots.items())
            }
        },
        offset=(32, 0, 0),
        start_step=200,
        active=True,
        valid=True,
        outcome=None,
        actions=NS(error=None),
        request_id=1,
        episode_id="private",
        seed=123,
        task=NS(instruction="Lift", description="private"),
    )
    config = NS(
        run=NS(control_hz=20),
        task_id="private",
        environment=NS(camera=camera, simulation=NS(physics_hz=200, tactile_feedback=True)),
    )
    run = object.__new__(RUABenchEnvironment)
    run.config, run.slots, run.steps, run.renderer = config, [None, slot], 220, renderer
    run.frame_time = 1.05
    renderer._rgb_views = renderer.buffers[..., :3]
    group = InteractiveBridgeGroup(2)
    group.select(1).prepare(run, wait_for_start=False)
    return group, run


@pytest.mark.parametrize("embodiment", ROBOT_CONFIGS)
def test_policy_observation(embodiment):
    group, run = _episode(embodiment)
    bridge = group.select(1)
    meta = group.get_policy_metadata(env_id=1)
    assert not bridge.started.is_set()
    assert set(meta) == {"version", "control_hz", "cameras", "robots"}
    assert meta["control_hz"] == 20
    assert set(meta["cameras"]) == set(run.renderer.view_names)
    for name, c in meta["cameras"].items():
        assert set(c) == {"resolution", "intrinsics", "fps", "depth_enabled", "clipping_range_m"}
        assert c["depth_enabled"] is True
        clips = {"external": [0.01, 100], "wrist_right": [0.02, 4]}
        assert c["clipping_range_m"] == clips.get(name, [0.01, 5])
        assert c["resolution"] == [3, 2] and c["fps"] == 10
        focal = np.sqrt(3) if name == "wrist_right" else 1
        np.testing.assert_allclose(c["intrinsics"], [[focal, 0, 1.5], [0, focal, 1], [0, 0, 1]])
    with ThreadPoolExecutor(max_workers=1) as pool:
        result = pool.submit(group.call, "observe_policy", env_id=1, timeout_s=3)
        assert bridge.started.wait(2)
        bridge.service(run)
        obs = result.result()
    assert set(obs) == {"timestamp", "instruction", "vision", "state"}
    assert obs["timestamp"] == 0.1 and obs["instruction"] == "Lift"
    assert set(obs["state"]) == set(meta["robots"]) == set(run.slots[1].world.robots)
    for i, (name, robot) in enumerate(meta["robots"].items()):
        native = run.slots[1].world.robots[name]
        native.arm_positions.assert_not_called()
        hand = not native.profile.supports_gripper_width
        measured_torque = native.profile.name in {"panda", "fr3_sharpa"}
        assert robot == {
            "model": native.profile.name,
            "ee_link": native.ee_link,
            "base_pose": {"position_m": [i, 0, 0], "orientation_wxyz": [1, 0, 0, 0]},
            "joint_names": list(native.joint_names),
            "has_joint_torque_sensors": measured_torque,
            "joint_limits_rad": [list(pair) for pair in native.joint_limits],
            "end_effector": "hand" if hand else "gripper",
            **(
                {
                    "hand_joint_names": list(native.hand_joint_names),
                    "hand_joint_limits_rad": [list(pair) for pair in native.hand_joint_limits],
                    "tactile_pads": native.profile.tactile_pads,
                }
                if hand
                else {"gripper_max_width_m": native.profile.gripper_max_width_m}
            ),
        }
        assert obs["state"][name] == {
            "timestamp": 0.09,
            "joint_pos": native.arm_positions.return_value,
            "joint_vel": [-v for v in native.arm_positions.return_value],
            **({"joint_torque_nm": [0.5] * 7} if measured_torque else {}),
            "ee_pose": {"position_m": [i, 0, 0.5], "orientation_wxyz": [1, 0, 0, 0]},
            "end_effector": {
                "joint_pos": [j / 100 for j in range(22)],
                "joint_vel": [i - j / 100 for j in range(22)],
                "tactile": {
                    finger: {"force_n": [i, j, 3], "torque_nm": [4, 5, 6]}
                    for j, finger in enumerate(("thumb", "index", "middle", "ring", "pinky"))
                },
            }
            if hand
            else {"width_m": 0.04},
        }
    assert set(obs["vision"]) == set(meta["cameras"])
    run.renderer.buffers.fill(0)
    run.renderer.depth_buffers.fill(0)
    for i, (name, view) in enumerate(obs["vision"].items()):
        assert set(view) == {"frame_id", "timestamp", "rgb", "depth_m", "camera_to_world"}
        assert view["frame_id"] == 7 and view["timestamp"] == pytest.approx(0.05)
        assert view["camera_to_world"] == [[-1, 0, 0, i], [0, -1, 0, 0], [0, 0, 1, 1], [0, 0, 0, 1]]
        assert view["rgb"].dtype == np.uint8 and view["rgb"].shape == (2, 3, 3)
        np.testing.assert_array_equal(view["rgb"][0, 0], [i + 1, 2, 3])
        assert view["depth_m"].dtype == np.float32
        np.testing.assert_array_equal(view["depth_m"], [[i + 1, 0, 0], [0, 0, 0.5]])
    meta["robots"].clear()
    meta["cameras"]["external"]["intrinsics"][0][0] = -1
    fresh = bridge.get_policy_metadata()
    assert fresh["robots"] and fresh["cameras"]["external"]["intrinsics"][0][0] > 0


def test_fr3_hand_action_maps_observed_joints_by_name():
    group, run = _episode("fr3_sharpa")
    bridge = group.select(1)
    spec = bridge.get_policy_metadata()["robots"]["arm"]
    assert (spec["model"], spec["ee_link"]) == ("fr3_sharpa", "right_hand_C_MC")
    request = Request("observe_policy", {})
    bridge.requests.put(request)
    bridge.service(run)
    measured = request.result["state"]["arm"]["end_effector"]["joint_pos"]
    names = spec["hand_joint_names"]
    by_name = dict(zip(names, measured, strict=True))
    # The FR3 planner URDF lists the little finger before the ring finger.
    planner_order = tuple(
        n
        for finger in ("index", "middle", "pinky", "ring", "thumb")
        for n in names
        if n.startswith(f"right_{finger}_")
    )
    action = RobotAction(
        robot_id="arm",
        kind="hand_abs",
        joint_names=planner_order,
        values=tuple(by_name[n] for n in planner_order),
        duration_s=0.05,
    )
    robot = RobotManager({"model": "fr3_sharpa"})
    robot.hand_joint_limits = ((-1, 1),) * len(names)
    assert list(resolve_hand_action(action, robot)) == measured


@pytest.mark.parametrize("embodiment", ["dual_arx5_gripper", "dual_arx5_sharpa"])
def test_selected_wrist_alias_is_native_only(embodiment):
    group, run = _episode(embodiment)
    bridge = group.select(1)
    assert bridge.get_metadata()["primary_wrist_camera"] == "wrist_right"
    cameras = bridge.observation(run)["cameras"]
    assert cameras["wrist"] == cameras["wrist_right"]
    assert cameras["wrist"]["pose"] != cameras["wrist_left"]["pose"]
    assert set(bridge.get_policy_metadata()["cameras"]) == {"external", "wrist_left", "wrist_right"}


def test_rgb_only_native_client_remains_available():
    group, run = _episode(depth=False)
    bridge = group.select(1)
    assert bridge.get_metadata()["seed"] == 123
    native = bridge.observation(run)
    assert "depth_frames" not in native
    assert native["cameras"]["external"]["pose"][0] == 32
    assert native["robots"]["arm"]["state"]["tactile"]
    metadata = bridge.get_policy_metadata()
    assert all(not c["depth_enabled"] for c in metadata["cameras"].values())
    request = Request("observe_policy", {})
    bridge.requests.put(request)
    bridge.service(run)
    assert request.error is None
    assert set(request.result["vision"]) == set(metadata["cameras"])
    for frame in request.result["vision"].values():
        assert frame["depth_m"] is None and frame["rgb"].shape == (2, 3, 3)


@pytest.mark.parametrize(
    "fault",
    ["depth_missing", "depth_dtype", "velocity_nan", "velocity_count", "torque_nan", "hand_count"],
)
def test_policy_read_rejects_inconsistent_sensor_data(fault):
    group, run = _episode("fr3_sharpa")
    bridge = group.select(1)
    sensors = next(iter(run.slots[1].world_state["sensors"].values()))
    if fault == "depth_missing":
        run.renderer.depth_buffers = None
    elif fault == "depth_dtype":
        run.renderer.depth_buffers = run.renderer.depth_buffers.astype(np.float64)
    elif fault == "velocity_nan":
        sensors["joint_vel"][0] = float("nan")
    elif fault == "torque_nan":
        sensors["joint_torque_nm"][0] = float("nan")
    elif fault == "hand_count":
        sensors["hand_joint_vel"].pop()
    else:
        sensors["joint_vel"].pop()
    request = Request("observe_policy", {})
    bridge.requests.put(request)
    bridge.service(run)
    assert isinstance(request.error, ValueError) and request.result is None


@pytest.mark.parametrize("finish", [True, False])
def test_deferred_public_read_never_receives_terminal_cache(finish):
    group, run = _episode()
    bridge = group.select(1)
    run.visual_observation_ready = lambda: False
    request = Request("observe_policy", {})
    bridge.requests.put(request)
    bridge.service(run)
    assert not request.done.is_set()
    if finish:
        bridge.last_observation = {"evaluation": "private"}
        bridge.close()
        assert isinstance(request.error, RuntimeError) and request.result is None
        with pytest.raises(RuntimeError, match="closed"):
            bridge.call("observe_policy")
    else:
        run.visual_observation_ready = lambda: True
        bridge.service(run)
        assert set(request.result) == {"timestamp", "instruction", "vision", "state"}
    assert request.done.is_set()


@pytest.mark.parametrize("deferred", [False, True])
def test_inactive_slot_rejects_policy_read_before_group_closes(deferred):
    group, run = _episode()
    bridge = group.select(1)
    run.slots[0] = NS(active=True)
    run.visual_observation_ready = lambda: False
    request = Request("observe_policy", {})
    bridge.requests.put(request)
    if deferred:
        group.service(run)
        assert not request.done.is_set()

    slot = run.slots[1]
    slot.active = False
    slot.metrics = NS(start=0)
    run.reporter = Mock()
    run.reporter.episode_metrics.return_value = {"score": 1}
    run.steps += 1
    group.service(run)

    assert request.done.is_set() and request.result is None
    assert request.error is not None and bridge.closed.is_set()
    assert bridge.call("observe")["evaluation"] == {"score": 1}
    assert not group.select(0).closed.is_set()


@pytest.mark.parametrize("hz", [60, 120, 240])
def test_first_sample_after_reset_tolerates_roundoff(hz):
    group, run = _episode()
    slot = run.slots[1]
    slot.start_step = 23
    frame_s = slot.start_step * (1 / hz)
    run.renderer.last["sim_time_s"] = frame_s
    slot.state["sim_time_s"] = frame_s - slot.start_step / hz
    obs = group.select(1).observations.get_obs(
        slot, run.renderer, step=slot.start_step, physics_hz=hz
    )
    assert obs["timestamp"] == 0
    assert all(view["timestamp"] == 0 for view in obs["vision"].values())
    assert all(arm["timestamp"] == 0 for arm in obs["state"].values())


@pytest.mark.parametrize("time_s", [0.99, 1.11, float("nan")])
def test_reject_invalid_frame_time(time_s):
    group, run = _episode()
    bridge = group.select(1)
    run.renderer.last["sim_time_s"] = time_s
    request = Request("observe_policy", {})
    bridge.requests.put(request)
    bridge.service(run)
    assert isinstance(request.error, ValueError) and request.result is None


def test_deferred_read_rejects_replaced_slot():
    group, run = _episode()
    bridge = group.select(1)
    run.visual_observation_ready = lambda: False
    request = Request("observe_policy", {})
    bridge.requests.put(request)
    bridge.service(run)
    run.slots[1].episode_id = "next"
    run.visual_observation_ready = lambda: True
    bridge.service(run)
    assert request.done.is_set() and isinstance(request.error, ValueError)
    assert request.result is None


def test_offline_read_refreshes_once_without_advancing_physics():
    group, run = _episode()
    bridge = group.select(1)
    run._offline = True
    run.camera = NS()
    run.record_frame = Mock()
    run.renderer.last.update(snapshot_s=0, finished_s=1)
    run.renderer.drain = Mock()
    run.renderer.visual_revisions = None
    run.visual_objects = []
    run.render_poses = Mock(return_value=[])
    run.slots[0] = NS(active=False, start_step=0, terminal_state={}, task=NS(frame_processors=()))
    slot = run.slots[1]
    slot.terminal_state = {}
    slot.task.frame_processors = ()
    slot.task.visual_commands_at_capture = Mock(return_value=["spark"])
    slot.world.apply_devices = Mock()

    def submit(poses, now, **kwargs):
        slot.world.apply_devices.assert_called_once_with(["spark"])
        run.renderer.last.update(frame_id=8, sim_time_s=now)

    run.renderer.submit = Mock(side_effect=submit)
    for _ in range(2):
        request = Request("observe_policy", {})
        bridge.requests.put(request)
        bridge.service(run)
        run.record_frame.assert_not_called()
        view = request.result["vision"]["external"]
        assert view["frame_id"] == 8 and view["timestamp"] == pytest.approx(0.1)
    run.renderer.submit.assert_called_once()
    assert run.steps == 220


@pytest.mark.parametrize(
    "embodiment, expected",
    [
        ("panda_gripper", {"arm": "panda"}),
        ("fr3_sharpa", {"arm": "fr3_sharpa"}),
        ("dual_arx5_gripper", {"left": "arx5", "right": "arx5"}),
        ("dual_arx5_sharpa", {"left": "arx5_sharpa_left", "right": "arx5_sharpa_right"}),
    ],
)
def test_observed_ids_route_joint_actions(embodiment, expected):
    group, run = _episode(embodiment)
    bridge = group.select(1)
    meta = bridge.get_policy_metadata()
    assert {k: v["model"] for k, v in meta["robots"].items()} == expected
    if len(expected) == 1:
        assert bridge.get_metadata()["robot_profile"] == expected["arm"]
    request = Request("observe_policy", {})
    bridge.requests.put(request)
    bridge.service(run)
    observed = request.result["state"]
    slot = run.slots[1]
    controllers = {
        k: ActionController(robot, NS(status="idle", config={"goal_timeout_s": 1.0}), control_hz=20)
        for k, robot in slot.world.robots.items()
    }
    actions = ArmActions(controllers) if len(controllers) > 1 else controllers["arm"]
    arms = {}
    for name, state in reversed(observed.items()):
        arms[name] = {
            "actions": [
                dict(
                    kind="joint_abs",
                    robot_id=name,
                    joint_names=meta["robots"][name]["joint_names"],
                    values=state["joint_pos"],
                    duration_s=0.05,
                )
            ]
        }
    last = next(reversed(arms))
    with pytest.raises(ValueError):
        actions.accept_chunk({"arms": {"panda": arms[last]}}, slot.state, chunk_id="unknown")
    arms[last]["actions"][0]["robot_id"] = "panda"
    with pytest.raises(ValueError):
        actions.accept_chunk({"arms": arms}, slot.state, chunk_id="mismatch")
    assert all(not member.queue and not member.chunks for member in controllers.values())
    arms[last]["actions"][0]["robot_id"] = last
    actions.accept_chunk({"arms": arms}, slot.state, chunk_id="hold")
    for name, member in controllers.items():
        (item,) = member.queue
        assert item["goal"].robot_id == name
        assert item["goal"].positions_rad == tuple(observed[name]["joint_pos"])


def test_harvest_task_overrides_left_model_without_changing_arm_ids():
    task = read_document(task_config_path("B-TOMATO-CONVEYOR-01"))
    group, _ = _episode("dual_arx5_gripper", overrides=task["overrides"]["robot"])
    robots = group.get_policy_metadata(env_id=1)["robots"]
    assert {k: v["model"] for k, v in robots.items()} == {
        "left": "arx5_harvest_shears",
        "right": "arx5",
    }
    assert all(spec["end_effector"] == "gripper" for spec in robots.values())


@pytest.mark.parametrize("task", ["R-PICKLE-01", "R-IRON-OXYGEN-01", "C-PICKLE-IRON-OXYGEN"])
def test_panda_task_overrides_apply_to_the_only_arm(task):
    base = read_document(ROBOT_CONFIGS["panda_gripper"])
    overrides = read_document(task_config_path(task))["overrides"]["robot"]
    config = resolve_robot_config(merge(base, overrides))
    assert list(config.arms) == ["arm"]
    assert config.arms.arm.actuators.panda_shoulder.stiffness == 4000
    assert RobotManager.entity_configs(config)[0]["entity_id"] == "arm"


@pytest.mark.parametrize(
    "embodiment", ["panda_gripper", "fr3_sharpa", "dual_arx5_gripper", "dual_arx5_sharpa"]
)
def test_ee_targets_use_the_measured_link(embodiment):
    group, run = _episode(embodiment)
    for name, spec in group.get_policy_metadata(env_id=1)["robots"].items():
        robot = run.slots[1].world.robots[name]
        robot.description.return_value["base_pose"].pop("hidden")
        action = RobotAction(name, "ee_abs", (0, 0, 0, 1, 0, 0, 0), 0.05)
        goal = resolve_action(action, robot, {})
        assert goal.robot_id == name
        assert goal.tool_frame == spec["ee_link"]


def test_only_supported_embodiments_are_registered(tmp_path):
    assert set(ROBOT_CONFIGS) == set(EMBODIMENT_PRESETS)
    dual = resolve_robot_config(read_document(ROBOT_CONFIGS["dual_arx5_sharpa"]))
    with pytest.raises(ValueError, match="unknown layout embodiment"):
        robot_embodiment({"arms": {"arm": dict(dual.arms.right)}})
    with pytest.raises(ValueError, match="Unsupported layout embodiment"):
        layout_target(tmp_path / "trial.json", {"embodiment": "arx5_dexterous"}, b"")


@pytest.mark.parametrize("embodiment", EMBODIMENT_PRESETS)
def test_policy_arm_contract_matches_robot(embodiment):
    arms = EmbodimentContract(EMBODIMENT_PRESETS[embodiment]).metadata()["contract"]["arms"]
    check_policy_arms(embodiment, arms)
    arm = arms[0]
    joints = arm["hand_joint_names"] or arm["joint_names"]
    joints.reverse()
    with pytest.raises(ValueError, match="joint order"):
        check_policy_arms(embodiment, arms)
    joints.reverse()
    arm["arm_id"] = "unregistered"
    with pytest.raises(ValueError, match="arm IDs"):
        check_policy_arms(embodiment, arms)
