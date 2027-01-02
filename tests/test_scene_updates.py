"""Scene updates and local snapshots without a running Isaac session."""

from types import SimpleNamespace as NS

import pytest

from ruabench.env.scene.physics.contacts import localize_contacts
from ruabench.env.scene.scene_manager import SceneManager
from ruabench.env.scene.state import _LazyRays, localize_rays
from ruabench.env.task_env import TaskEnv
from ruabench.env.world import IsaacWorld


def test_last_substep_samples_contact_before_advancing_process():
    events = []

    class Process:
        def update_process(self, dt):
            events.append(("process", dt))

    robot = NS(record_tactile_step=lambda: events.append("tactile"))
    world = NS(robots={"arm": robot}, scene=NS(objects={"obj": Process()}))
    arm = NS(_ruabench_link_transforms="stale")
    env = NS(
        config=NS(environment=NS(simulation={"tactile_feedback": True})),
        slots=[NS(world=world)],
        interactive_scene=NS(
            update=lambda dt: events.append(("scene", dt)),
            articulations={"arm": arm},
            rigid_objects={},
            sensors={},
        ),
    )
    TaskEnv._update_state(env, 0.005, advance_process=False)
    assert arm._ruabench_link_transforms is None
    assert events == [("scene", 0.005), "tactile"]
    events.clear()
    TaskEnv._update_state(env, 0.005, process_dt=0.025)
    assert events == [("scene", 0.005), "tactile", ("process", 0.025)]


@pytest.mark.parametrize("paired", [False, True])
@pytest.mark.parametrize("evaluate_first", [False, True])
def test_snapshot_localizes_once_and_preserves_scoring_order(paired, evaluate_first):
    def snapshot(x):
        arm = {"hand_position": (x, 1, 2)}
        return {
            "sim_time_s": 2.0,
            "robot": arm,
            "robots": {"arm": arm},
            "entities": {"box": {"position": (x, 1, 2)}},
            "contact_points": [("/env/arm", "/env/Static/box", (11, 1, 2), (0, 0, 1))],
        }

    robot = NS(robot_id="arm", sensor_readings=lambda: {"joint_vel": [1, 0]})
    world = NS(robot=robot, robots={"arm": robot}, namespace="/env", physics_hz=200)
    if paired:
        world.scene = NS(contact_pairs=None)
        world.get_state_pair = lambda *a, **kw: (snapshot(11), snapshot(1))
    else:
        world.get_state = lambda: snapshot(11)
    task = NS(
        evaluate_before_state_fields=evaluate_first,
        state_fields=lambda: {"value": 2},
        augment_snapshot=lambda state, *_: {**state, "score": state["value"] + 1},
        evaluate=lambda state: state.get("score", 0),
    )
    slot = NS(world=world, task=task, offset=(10, 0, 0), start_step=200, local_contact_pairs={})
    env = object.__new__(TaskEnv)
    result = env.snapshot_slot(slot, evaluate=True)
    assert result == (0 if evaluate_first else 3)
    assert slot.state["score"] == 3
    assert slot.state["sim_time_s"] == slot.world_state["sim_time_s"] == 1.0
    assert slot.world_state["sensors"] == {"arm": {"joint_vel": [1, 0]}}
    assert "sensors" not in slot.state
    assert slot.world_state["robot"]["hand_position"][0] == 11
    assert (
        slot.state["robot"]["hand_position"][0] == slot.state["entities"]["box"]["position"][0] == 1
    )
    assert slot.state["contact_points"] == [("/World/arm", "/World/box", (1, 1, 2), (0, 0, 1))]


def test_contact_loss_and_recontact_do_not_reuse_stale_pairs():
    pair = ("/envs/0/arm", "/envs/0/Static/cube")
    foreign = (pair[0], "/envs/1/cube")
    cache = {}
    for version, contacts in enumerate(([pair, foreign], [], [pair])):
        state = {
            "contact_pairs": contacts,
            "robot_indirect_contact_history": [],
            "contact_pair_history": [{"pair": pair}, {"pair": foreign}],
        }
        localize_contacts(state, (0, 0, 0), "/envs/0", cache, version)
        assert state["contact_pair_history"] == [{"pair": ["/World/arm", "/World/cube"]}]
        assert state["contact_pairs"] == ([("/World/arm", "/World/cube")] if contacts else [])


def test_localization_keeps_rays_lazy():
    reads = []

    def cast(name):
        reads.append(name)
        return {"position": (11, 1, 0), "origin": (10, 1, 2), "collision_path": "/env/Static/box"}

    rays = _LazyRays(["a", "b"], cast)
    rays["a"]
    localize_rays(rays, (10, 0, 0), "/env")
    assert reads == ["a"]
    assert (
        rays["a"]
        == rays["b"]
        == {"position": [1, 1, 0], "origin": [0, 1, 2], "collision_path": "/World/box"}
    )
    assert reads == ["a", "b"]


@pytest.mark.parametrize("paired", [False, True])
def test_dual_arm_snapshots_preserve_world_positions(paired):
    def arm(x):
        return {
            "hand_position": (x, -3, 2),
            "finger_mid_position": (x, -3, 1),
            "left_finger_position": (x, -4, 1),
            "right_finger_position": (x, -2, 1),
            "hand_quaternion": (1, 0, 0, 0),
        }

    world = object.__new__(IsaacWorld)
    world.robots = {
        "left": NS(
            robot_id="left", get_state=lambda: arm(11), sensor_readings=lambda: {"joint_vel": [1]}
        ),
        "right": NS(
            robot_id="right", get_state=lambda: arm(12), sensor_readings=lambda: {"joint_vel": [2]}
        ),
    }
    world.scene = NS(
        get_state=lambda robot: {},
        get_state_local=lambda robot, offset: {},
        contact_pairs=None,
        rays={},
    )
    world.steps, world.physics_dt, world.profiled, world.namespace = 0, 0.005, False, "/env"
    slot = NS(
        world=world,
        offset=(10, -3, 1),
        start_step=0,
        local_contact_pairs={},
        task=NS(use_paired_state_snapshot=paired, state_fields=lambda: {}, augment_snapshot=None),
    )
    object.__new__(TaskEnv).snapshot_slot(slot)
    assert slot.world_state["robots"] == {"left": arm(11), "right": arm(12)}
    assert slot.world_state["sensors"] == {"left": {"joint_vel": [1]}, "right": {"joint_vel": [2]}}
    assert slot.state["robot"] == slot.state["robots"]["left"]
    for i, row in enumerate(slot.state["robots"].values(), 1):
        assert row["hand_position"] == [i, 0, 1]
        assert row["finger_mid_position"] == [i, 0, 0]
        assert row["left_finger_position"] == [i, -1, 0]
        assert row["right_finger_position"] == [i, 1, 0]
        assert row["hand_quaternion"] == (1, 0, 0, 0)


def test_substep_contact_points_distinguish_unconfigured_from_empty():
    scene = object.__new__(SceneManager)
    scene.loader = NS(namespace="/env", offset=(10, 0, 0))
    scene.objects = {}
    contacts = NS(get_pairs=lambda: [], point_pairs=[], points=[])
    scene.contact_pairs = contacts

    def sample():
        return scene.read_substep_state([], 0.005, 0.01, contacts=True)

    assert "contact_points" not in sample()
    pair = ("/env/arm", "/env/Static/box")
    contacts.point_pairs = [pair]
    assert sample()["contact_points"] == []
    contacts.points = [(*pair, (11, 1, 2), (0, 0, 1))]
    assert sample()["contact_points"] == [("/World/arm", "/World/box", (1, 1, 2), (0, 0, 1))]
