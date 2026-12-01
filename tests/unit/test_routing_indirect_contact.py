"""Adversarial contact sequences; synthetic sensors, not native robot rollouts."""

from types import SimpleNamespace

import pytest

from rbench.env.scene.contacts import ContactPairs
from rbench.task.base import TaskStatus
from tests.unit.test_routing_retention import (
    DT,
    actual_press_episode,
    declared_contact_entities,
    press_button,
    run_interval,
)


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("custom_paths", [False, True])
def test_pair_history_preserves_direct_ball_handling_when_force_history_is_missing(
    reverse, custom_paths
):
    task, state = actual_press_episode(pressed=False)
    ball = "/World/CustomBall" if custom_paths else "/World/Objects/ball"
    robot = "/World/CellArm" if custom_paths else "/World/Robot"
    task.config.entities = declared_contact_entities(ball, robot)
    press_button(task, state)
    pair = [ball + "/sphere", robot + "/link6/collider"]
    state["contact_pair_history"] = [
        dict(
            pair=pair[::-1] if reverse else pair,
            physics_steps=1,
            first_time_s=30.1,
            last_time_s=30.1,
            min_separation_m=0.0,
        )
    ]
    assert "robot_contact_history" not in state
    state["contact_pairs"] = []
    task.update(state, DT)
    del state["contact_pair_history"]
    result = run_interval(task, state, 0, 0.7)
    assert result.status == TaskStatus.FAILURE
    assert result.reason == "ball_manipulated"


@pytest.mark.parametrize(
    "pair",
    [
        ["/World/Objects/ball_other/sphere", "/World/Robot/link"],
        ["/World/Objects/ball/sphere", "/World/RobotDecoration/collider"],
        ["/World/Objects/ball/sphere", "/World/Objects/slot0/bin"],
        ["/World/Objects/button0/button", "/World/Robot/finger"],
    ],
)
def test_pair_history_ignores_neighbor_names_static_support_and_button(pair):
    task, state = actual_press_episode()
    state["contact_pair_history"] = [
        dict(pair=pair, physics_steps=1, first_time_s=30.0, last_time_s=30.0)
    ]
    assert run_interval(task, state, 0, 0.6).status == TaskStatus.SUCCESS


@pytest.mark.parametrize("count", [0, -1, float("nan"), float("inf")])
def test_invalid_pair_history_count_does_not_prove_ball_manipulation(count):
    task, state = actual_press_episode()
    state["contact_pair_history"] = [
        dict(
            pair=["/World/Objects/ball/sphere", "/World/Robot/link"],
            physics_steps=count,
            first_time_s=30.0,
            last_time_s=30.0,
        )
    ]
    assert run_interval(task, state, 0, 0.6).status == TaskStatus.SUCCESS


def task_with_tool(role="movable"):
    task, state = actual_press_episode(pressed=False)
    definitions = declared_contact_entities()
    definitions.append(
        dict(
            entity_id="tool",
            role=role,
            prim_path="/World/Objects/tool",
            asset_id="template/compound",
            position=[0, 0, 0],
            parameters={},
        )
    )
    task.config.entities = definitions
    state["entities"]["tool"] = dict(role=role, prim_path="/World/Objects/tool")
    press_button(task, state)
    return task, state


def chain(root="/World"):
    # Two different colliders of one rigid movable must resolve to one entity.
    return [
        (root + "/Robot/finger", root + "/Objects/tool/handle"),
        (root + "/Objects/tool/tip", root + "/Objects/ball/sphere"),
    ]


@pytest.mark.parametrize("role", ["movable", "movable_container"])
@pytest.mark.parametrize("reverse", [False, True])
def test_current_tool_contact_chain_is_latched_after_release(role, reverse):
    task, state = task_with_tool(role)
    state["contact_pairs"] = [pair[::-1] if reverse else pair for pair in chain()]
    task.update(state, DT)
    state["contact_pairs"] = []
    assert run_interval(task, state, 0, 0.7).status == TaskStatus.FAILURE
    assert task.terminal.reason == "ball_manipulated"


@pytest.mark.parametrize("role", ["static", "container", "mechanism"])
def test_fixed_or_mechanism_contacts_cannot_form_manipulation_chain(role):
    # A hand on the track/button/receiver while the ball touches it is legitimate.
    task, state = task_with_tool(role)
    state["contact_pairs"] = chain()
    assert run_interval(task, state, 0, 0.6).status == TaskStatus.SUCCESS


def test_cumulative_indirect_history_latches_even_after_all_current_pairs_disappear():
    task, state = actual_press_episode()
    state["contact_pairs"] = []
    state["robot_indirect_contact_history"] = {
        "ball": dict(
            via_entity_id="background_clutter_3",
            physics_steps=1,
            first_time_s=30.5,
            last_time_s=30.5,
        )
    }
    task.update(state, DT)
    del state["robot_indirect_contact_history"]
    assert run_interval(task, state, 0, 0.7).status == TaskStatus.FAILURE
    assert task.terminal.reason == "ball_manipulated"


def test_unrelated_indirect_target_does_not_poison_ball_task():
    task, state = actual_press_episode()
    state["robot_indirect_contact_history"] = {
        "parcel": dict(via_entity_id="tool", physics_steps=1, first_time_s=30.0, last_time_s=30.0)
    }
    assert run_interval(task, state, 0, 0.6).status == TaskStatus.SUCCESS


class FakeNativeReader:
    """Mirror the native reader boundary without importing Isaac/PhysX."""

    def __init__(self):
        self.pairs = []

    def accumulate(self, describe, now):
        pass

    def robot_history(self):
        # This fixture supplies indirect edges only.
        return {}

    def current_pairs(self):
        return list(self.pairs)

    def begin_step(self):
        self.pairs.clear()

    def reset_history(self):
        self.pairs.clear()

    def close(self):
        pass


def contact_reader(native, root="/World"):
    paths = {
        "ball": root + "/Objects/ball",
        "tool": root + "/Objects/tool",
        "tool2": root + "/Objects/tool2",
    }
    reader = ContactPairs(
        object(), entity_paths=paths, robot_paths=(root + "/Robot",), movable_paths=paths
    )
    if native:
        reader._native_reader = FakeNativeReader()
    return reader


def inject(reader, pairs):
    if reader._native_reader:
        reader._native_reader.pairs = list(pairs)
    else:
        reader.pairs = set(pairs)


@pytest.mark.parametrize("native", [False, True])
def test_reader_keeps_between_snapshots_chain_and_counts_each_physics_step_once(native):
    reader = contact_reader(native)
    reader.begin_step(1.0)
    inject(reader, chain())
    # No world snapshot here: the next begin_step must retain the completed step.
    reader.begin_step(1.005)
    record = reader.get_robot_indirect_contacts()["ball"]
    assert record["physics_steps"] == 1
    assert record["first_time_s"] == record["last_time_s"] == 1.0
    assert record["via_entity_id"] == "tool"
    inject(reader, chain())
    history = reader.get_robot_indirect_contacts()
    assert history["ball"]["physics_steps"] == 2
    assert history["ball"]["last_time_s"] == 1.005
    assert reader.get_robot_indirect_contacts()["ball"]["physics_steps"] == 2
    history["ball"]["physics_steps"] = 99
    assert reader.get_robot_indirect_contacts()["ball"]["physics_steps"] == 2


@pytest.mark.parametrize("native", [False, True])
def test_reader_never_joins_contacts_from_different_physics_steps(native):
    reader = contact_reader(native)
    first, second = chain()
    # History intervals may overlap after recontact, but there is no same-step chain.
    for index, pair in enumerate([first, second, first, second]):
        reader.begin_step(1.0 + index * 0.005)
        inject(reader, [pair])
        assert "ball" not in reader.get_robot_indirect_contacts()
    reader.begin_step(1.02)
    assert "ball" not in reader.get_robot_indirect_contacts()


@pytest.mark.parametrize("native", [False, True])
def test_reader_cannot_use_unknown_static_geometry_as_bridge(native):
    reader = contact_reader(native)
    reader.begin_step(1.0)
    inject(
        reader,
        [
            ("/World/Robot/finger", "/World/Table/box"),
            ("/World/Table/box", "/World/Objects/ball/sphere"),
        ],
    )
    assert "ball" not in reader.get_robot_indirect_contacts()


@pytest.mark.parametrize("native", [False, True])
def test_reader_detects_two_movable_tool_chain_without_cross_entity_aliasing(native):
    reader = contact_reader(native)
    reader.begin_step(1.0)
    inject(
        reader,
        [
            ("/World/Robot/finger", "/World/Objects/tool/handle"),
            ("/World/Objects/tool/tip", "/World/Objects/tool2/handle"),
            ("/World/Objects/tool2/tip", "/World/Objects/ball/sphere"),
        ],
    )
    assert reader.get_robot_indirect_contacts()["ball"]["physics_steps"] == 1


@pytest.mark.parametrize("native", [False, True])
def test_reader_reset_erases_all_indirect_evidence(native):
    reader = contact_reader(native)
    reader.begin_step(1.0)
    inject(reader, chain())
    assert "ball" in reader.get_robot_indirect_contacts()
    reader.reset_history()
    assert reader.get_robot_indirect_contacts() == {}
    reader.begin_step(0.005)
    assert reader.get_robot_indirect_contacts() == {}
    inject(reader, chain())
    fresh = reader.get_robot_indirect_contacts()["ball"]
    assert fresh["first_time_s"] == fresh["last_time_s"] == 0.005
    assert fresh["physics_steps"] == 1


@pytest.mark.parametrize("native", [False, True])
def test_contact_graph_cycles_terminate_and_cannot_invent_robot_access(native):
    reader = contact_reader(native)
    reader.begin_step(1.0)
    cycle = [
        ("/World/Objects/tool/tip", "/World/Objects/tool2/handle"),
        ("/World/Objects/tool2/tip", "/World/Objects/ball/sphere"),
        ("/World/Objects/ball/sphere", "/World/Objects/tool/tip"),
    ]
    inject(reader, cycle)
    assert reader.get_robot_indirect_contacts() == {}
    inject(reader, cycle + [("/World/Robot/finger", "/World/Objects/tool/handle")])
    assert reader.get_robot_indirect_contacts()["ball"]["physics_steps"] == 1
    assert reader.get_robot_indirect_contacts()["ball"]["via_entity_ids"] == ["tool"]


@pytest.mark.parametrize("native", [False, True])
def test_reader_filters_other_environment_and_prefix_neighbors(native):
    root = "/World/envs/env_1"
    reader = contact_reader(native, root=root)
    reader.begin_step(1.0)
    inject(
        reader,
        chain("/World/envs/env_10")
        + [
            (root + "/RobotDecoration/link", root + "/Objects/tool/handle"),
            (root + "/Objects/tool_extra/tip", root + "/Objects/ball/sphere"),
        ],
    )
    assert reader.get_robot_indirect_contacts() == {}
    inject(reader, chain(root))
    assert reader.get_robot_indirect_contacts()["ball"]["physics_steps"] == 1


@pytest.mark.parametrize("track_indirect", [False, True])
def test_lightweight_runtime_snapshot_includes_indirect_history_only_when_enabled(track_indirect):
    from rbench.env.world import IsaacWorld

    reader = contact_reader(False)
    if not track_indirect:
        reader.movable_paths.clear()
    reader.begin_step(1.0)
    inject(reader, chain())
    reader.begin_step(1.005)
    world = SimpleNamespace(
        profiled=False,
        steps=201,
        physics_dt=0.005,
        robot=SimpleNamespace(get_state=lambda: {}),
        scene=SimpleNamespace(get_state=lambda robot: {}, rays={}, contact_pairs=reader),
    )
    # This is the runtime's post-physics fast path, used for task scoring.
    state = IsaacWorld.get_state(world, include_contact_history=False)
    if track_indirect:
        assert state["robot_indirect_contact_history"]["ball"]["physics_steps"] == 1
    else:
        assert "robot_indirect_contact_history" not in state
    assert "contact_pair_history" not in state


def test_wu12_rejects_brief_direct_ball_contact_after_separation():
    from rbench.env.world import IsaacWorld

    task, state = actual_press_episode()
    assert task.evaluate(state).score == 20

    reader = contact_reader(False)
    contact_step = round(state["sim_time_s"] / DT)
    pair = ("/World/Objects/ball/sphere", "/World/Robot/link6/collider")
    reader.begin_step(contact_step * DT)
    inject(reader, [pair])
    reader._record_robot_contact(pair, ["ball"])
    reader.begin_step((contact_step + 1) * DT)

    world = SimpleNamespace(
        profiled=False,
        steps=contact_step + 1,
        physics_dt=DT,
        robot=SimpleNamespace(get_state=dict),
        scene=SimpleNamespace(
            get_state=lambda robot: state["entities"], rays={}, contact_pairs=reader
        ),
    )
    # Score the first snapshot after separation, when the current pair is gone.
    snapshot = IsaacWorld.get_state(world, include_contact_history=False)
    assert not snapshot["contact_pairs"]
    assert not snapshot["robot_indirect_contact_history"]
    result = task.evaluate(snapshot)
    assert result.status == TaskStatus.FAILURE
    assert result.reason == "ball_manipulated"
    assert result.score == 20
    assert result.metrics["score_button_triggered"] == 20


@pytest.mark.parametrize("track_indirect", [False, True])
def test_pair_history_is_localized_only_for_indirect_contact_tracking(track_indirect):
    from rbench.runtime.environment import RBenchEnvironment

    root = "/World/envs/env_1"
    own = [root + "/Objects/ball/sphere", root + "/Robot/link"]
    foreign = ["/World/envs/env_10/Objects/ball/sphere", "/World/envs/env_10/Robot/link"]
    mixed = [root + "/Objects/ball/sphere", "/World/envs/env_10/Robot/link"]
    state = dict(
        sim_time_s=1.0,
        robot={},
        entities={},
        contact_pairs=[],
        contact_pair_history=[dict(pair=p, physics_steps=1) for p in (own, foreign, mixed)],
    )
    if track_indirect:
        state["robot_indirect_contact_history"] = {}
    localized = RBenchEnvironment._local_state(state, (64, 0, 0), namespace=root)
    if track_indirect:
        assert localized["contact_pair_history"] == [
            dict(pair=["/World/Objects/ball/sphere", "/World/Robot/link"], physics_steps=1)
        ]
    else:
        assert localized["contact_pair_history"] == state["contact_pair_history"]
    assert state["contact_pair_history"][0]["pair"] == own


def test_scene_build_cannot_disable_indirect_handling_detection_by_asset_override():
    from rbench.env.scene.scene_types import SceneBuilder, configured_entities

    task, _ = actual_press_episode()
    definitions = declared_contact_entities()
    definitions[0]["parameters"] = dict(
        robot_contact=False, collider_contacts=False, indirect_robot_contact=False
    )
    task.config.entities = definitions
    task._clutter_entities = configured_entities(task.task_id, definitions)
    task.track_index = None
    builder = SceneBuilder()
    task.build_scene(builder)
    ball = next(entity for entity in builder.entities if entity.entity_id == "ball")
    assert ball.parameters["collider_contacts"] is True
    assert ball.parameters["indirect_robot_contact"] is True


@pytest.mark.parametrize("native", [False, True])
def test_generated_clutter_history_survives_fast_snapshot_until_task_failure(native):
    from rbench.env.world import IsaacWorld

    # The task configuration does not know this runtime-generated tool entity.
    task, state = actual_press_episode()
    reader = contact_reader(native)
    reader.begin_step(30.5)
    inject(reader, chain())
    reader.begin_step(30.505)
    world = SimpleNamespace(
        profiled=False,
        steps=6200,
        physics_dt=0.005,
        robot=SimpleNamespace(get_state=lambda: {}),
        scene=SimpleNamespace(
            get_state=lambda robot: state["entities"], rays={}, contact_pairs=reader
        ),
    )
    snapshot = IsaacWorld.get_state(world, include_contact_history=False)
    assert snapshot["contact_pairs"] == []
    task.update(snapshot, DT)
    snapshot.pop("robot_indirect_contact_history")
    assert run_interval(task, snapshot, 0, 0.7).status == TaskStatus.FAILURE
    assert task.terminal.reason == "ball_manipulated"
