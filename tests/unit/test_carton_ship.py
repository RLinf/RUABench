from itertools import product
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
from omegaconf import OmegaConf

from rbench.task.base import TaskStatus
from rbench.task.tasks.carton_ship import ScoredCartonShipTask

UP = ((1, 0, 0), (0, 1, 0), (0, 0, 1))


@pytest.fixture
def episode():
    # Construct observed geometry/forces; no simulator contacts are claimed here.
    task = ScoredCartonShipTask.__new__(ScoredCartonShipTask)
    task.config = OmegaConf.create(
        {"packing_dwell_s": 0.2, "required_dwell_s": 2.0, "shipping_y_m": 0.25, "belt_speed_m_s": 0}
    )
    task.cargo_ids = tuple(f"cargo{i}" for i in range(4))
    task.parts = {
        "base": SimpleNamespace(
            parameters={"interior_half_size": (0.2, 0.2, 0.3), "support_height_m": 0}
        ),
        **{n: SimpleNamespace(parameters={}) for n in task.cargo_ids},
    }
    task.cargo_corners = {
        n: np.asarray(list(product((-0.01, 0.01), repeat=3))) for n in task.cargo_ids
    }
    task.cargo_bounds = {n: points.copy() for n, points in task.cargo_corners.items()}
    task.corners = {"base": tuple(product((-0.15, 0.15), (-0.15, 0.15), (0, 0.01)))}
    task.tray = SimpleNamespace(
        parameters={"interior_half_size": (0.3, 0.3), "support_height_m": 0}
    )
    task.hinges = {}
    task.packing = None
    task.definitions = ()
    task.mass_kg = 1
    task.reset(Mock(), None)
    entities = {
        "base": {
            "position": (0, 0, 1),
            "rotation": UP,
            "velocity": (0, 0, 0),
            "angular_velocity": (0, 0, 0),
            "support_contact_n": {"tray": 10},
            "support_contact_force_w": {"tray": (0, 0, 10)},
        },
        "tray": {"position": (0, 0, 1), "floor_z": 1, "rotation": UP, "velocity": (0, 0, 0)},
    }
    for i, name in enumerate(task.cargo_ids):
        entities[name] = {
            "position": (-0.12 + i * 0.08, 0, 1.05),
            "rotation": UP,
            "velocity": (0, 0, 0),
        }
    return task, {"sim_time_s": 0, "entities": entities}


def observe(task, state, now):
    state["sim_time_s"] = now
    task.update(state, 0.01)
    return task.evaluate(state)


def test_packing_requires_an_uninterrupted_initial_settle(episode):
    task, state = episode
    observe(task, state, 0)
    assert observe(task, state, 0.199).metrics["packed_count"] == 0
    state["entities"]["cargo0"]["velocity"] = (0.04, 0, 0)
    observe(task, state, 0.2)
    state["entities"]["cargo0"]["velocity"] = (0, 0, 0)
    observe(task, state, 0.3)
    assert observe(task, state, 0.499).metrics["packed_count"] == 3
    assert observe(task, state, 0.5).metrics["packed_count"] == 4


@pytest.mark.parametrize("start", [0.0, 1.0])
@pytest.mark.parametrize(("terminal_step", "score"), [(39, 0), (40, 30)])
def test_terminal_physics_sample_can_complete_packing_dwell(
    episode, monkeypatch, start, terminal_step, score
):
    task, state = episode
    monkeypatch.setattr(task, "closed", lambda state: False)
    state["sim_time_s"] = start
    for step in range(1, terminal_step + 1):
        task.update(state, 0.005)
        state["sim_time_s"] = start + step * 0.005
        if step == terminal_step:
            state["entities"]["cargo0"]["position"] = (0, 0, 0.55)
        state.update(task.state_fields())
        result = task.evaluate(state)
    assert result.status == TaskStatus.FAILURE
    assert result.reason == "cargo_dropped"
    assert result.metrics["score_r1"] == result.score == score
    assert state["packing_progress"]["confirmed_ids"] == (
        ["cargo1", "cargo2", "cargo3"] if score else []
    )


def test_moving_inside_cargo_keeps_credit_but_resets_final_stability(episode):
    task, state = episode
    observe(task, state, 0)
    observe(task, state, 0.2)
    state["entities"]["cargo0"]["velocity"] = (0.1, 0, 0)
    result = observe(task, state, 0.3)
    assert result.metrics["packed_count"] == 4
    assert result.metrics["packed_ready_count"] == 3
    assert not task.packed(state)
    assert task.since is None
    assert observe(task, state, 3).status == TaskStatus.RUNNING
    state["entities"]["cargo0"]["velocity"] = (0, 0, 0)
    observe(task, state, 4)
    assert observe(task, state, 5.999).status == TaskStatus.RUNNING
    assert observe(task, state, 6).status == TaskStatus.SUCCESS


@pytest.mark.parametrize("invalid", ["outside", "grasped", "robot_contact"])
def test_invalid_cargo_revokes_confirmation_and_preserves_earned_score(episode, invalid):
    task, state = episode
    observe(task, state, 0)
    observe(task, state, 0.2)
    item = state["entities"]["cargo0"]
    original = item.copy()
    item.update(
        {
            "outside": {"position": (0.3, 0, 1.05)},
            "grasped": {"grasped": True},
            "robot_contact": {"contact_force_n": {"robot_n": 0.06}},
        }[invalid]
    )
    result = observe(task, state, 0.3)
    assert result.metrics["packed_count"] == 3
    assert result.metrics["packed_ready_count"] == 3
    assert result.metrics["score_r1"] == 40
    assert "cargo0" not in task.state_fields()["packing_progress"]["confirmed_ids"]
    assert result.metrics["stable_s"] == 0
    assert task.subtask_scores() == {"r1": 40, "r2": 20, "r3": 30, "native": 0}
    assert observe(task, state, 3).status == TaskStatus.RUNNING
    item.clear()
    item.update(original)
    assert observe(task, state, 4).metrics["packed_count"] == 3
    assert observe(task, state, 4.199).metrics["packed_count"] == 3
    assert observe(task, state, 4.201).metrics["packed_count"] == 4
    assert observe(task, state, 5.999).status == TaskStatus.RUNNING
    assert observe(task, state, 6).status == TaskStatus.SUCCESS
    assert sum(task.subtask_scores().values()) == 100


@pytest.mark.parametrize("axis", [(0, 0, 1), (1, 0, 0)])
def test_cargo_rotating_with_the_carton_is_stable_in_its_frame(episode, axis):
    task, state = episode
    base = state["entities"]["base"]
    base["velocity"] = (0.2, 0.3, 0.4)
    base["angular_velocity"] = axis
    for name in task.cargo_ids:
        item = state["entities"][name]
        spin = np.cross(axis, np.asarray(item["position"]) - base["position"])
        item["velocity"] = np.asarray(base["velocity"]) + spin
        assert task.cargo_inside(name, state)
        item["velocity"][0] += 0.031
        assert not task.cargo_inside(name, state)


def test_relative_velocity_uses_origins_when_com_velocities_differ(episode):
    task, state = episode
    base, item = state["entities"]["base"], state["entities"]["cargo0"]
    base.update(velocity=(9, 0, 0), link_velocity=(0, 0, 0), angular_velocity=(0, 0, 1))
    spin = np.cross(base["angular_velocity"], np.asarray(item["position"]) - base["position"])
    item.update(velocity=(8, 0, 0), link_velocity=spin)
    assert task.cargo_inside("cargo0", state)


def test_carton_rotating_with_tray_passes_but_slipping_carton_does_not(episode):
    task, state = episode
    tray, base = state["entities"]["tray"], state["entities"]["base"]
    tray["angular_velocity"] = (0, 0, 1)
    base.update(position=(0.05, 0, 1), angular_velocity=(0, 0, 1), velocity=(0, 0.05, 0))
    for name in task.cargo_ids:
        item = state["entities"][name]
        item["velocity"] = np.cross(
            tray["angular_velocity"], np.asarray(item["position"]) - tray["position"]
        )
    assert task.loaded(state)
    base["velocity"] = (0.031, 0.05, 0)
    assert not task.loaded(state)


@pytest.mark.parametrize("broad_phase", [True, False])
@pytest.mark.parametrize("speed, accepted", [(0.029999, True), (0.03, False), (0.030001, False)])
def test_relative_speed_boundary_on_both_containment_paths(episode, broad_phase, speed, accepted):
    task, state = episode
    if not broad_phase:
        task.cargo_bounds = {}
    state["entities"]["cargo0"]["velocity"] = (speed, 0, 0)
    assert task.cargo_inside("cargo0", state) is accepted


def test_episode_reset_clears_packing_history(episode):
    task, state = episode
    observe(task, state, 0)
    observe(task, state, 0.2)
    assert task.state_fields()["packing_progress"]["confirmed_ids"] == list(task.cargo_ids)
    task.reset(Mock(), None)
    assert not task.packed_cargo
    assert not task.packing_since
    assert task.subtask_scores() == {"r1": 0, "r2": 0, "r3": 0, "native": 0}
    assert observe(task, state, 5).metrics["packed_count"] == 0


def test_milestones_survive_lid_motion_but_success_requires_current_stability(episode):
    task, state = episode
    state["entities"]["north"] = {"position": (0, 0, 1)}
    task.config.closed_angle_tolerance_rad = 0.2617993877991494
    task.config.closed_rate_tolerance_rad_s = 0.08
    task.hinges = {"north": Mock()}
    task.hinges["north"].measure.return_value = (0.19, 0.03, (1, 0, 0))
    # evaluate reads the observed state; no synthetic hinge forces are needed.
    task.evaluate(state)
    state["sim_time_s"] = 0.2
    task.evaluate(state)
    assert task.subtask_scores() == {"r1": 40, "r2": 20, "r3": 30, "native": 0}

    # Match the recorded issue: the lid stays closed but briefly speeds up.
    task.hinges["north"].measure.return_value = (0.19, -0.154, (1, 0, 0))
    result = task.evaluate({**state, "sim_time_s": 0.345})
    assert result.metrics["closed"] == result.metrics["loaded"] == 0
    assert result.metrics["closed_achieved"] == result.metrics["loaded_achieved"] == 1
    assert result.metrics["stable_s"] == 0
    assert task.subtask_scores() == {"r1": 40, "r2": 20, "r3": 30, "native": 0}

    # Previously earned points cannot turn an open lid into final success.
    task.hinges["north"].measure.return_value = (0.7, 0, (1, 0, 0))
    assert task.evaluate({**state, "sim_time_s": 3}).status == TaskStatus.RUNNING
    task.hinges["north"].measure.return_value = (0.1, 0, (1, 0, 0))
    assert task.evaluate({**state, "sim_time_s": 4}).status == TaskStatus.RUNNING
    assert task.evaluate({**state, "sim_time_s": 5.999}).status == TaskStatus.RUNNING
    assert task.evaluate({**state, "sim_time_s": 6}).status == TaskStatus.SUCCESS
    assert task.subtask_scores() == {"r1": 40, "r2": 20, "r3": 30, "native": 10}
    task.reset(Mock(), None)
    assert not any(task.state_fields()["shipping_progress"].values())


def test_delivery_milestone_requires_support_before_the_shipping_deadline(episode):
    task, state = episode
    state["entities"]["base"]["support_contact_n"]["tray"] = 0
    result = observe(task, state, 0)
    assert result.metrics["closed_achieved"] == 1
    assert result.metrics["loaded_achieved"] == 0
    state["entities"]["base"]["support_contact_n"]["tray"] = 10
    state["entities"]["tray"]["position"] = (0, 0.251, 1)
    for name, entity in state["entities"].items():
        if name != "tray":
            x, y, z = entity["position"]
            entity["position"] = (x, y + 0.251, z)
    assert task.loaded(state)
    result = observe(task, state, 1)
    assert result.status == TaskStatus.FAILURE
    assert result.metrics["loaded_achieved"] == 0


def test_delivery_milestone_cannot_mask_loss_of_support(episode):
    task, state = episode
    observe(task, state, 0)
    state["entities"]["base"]["support_contact_n"]["tray"] = 0
    result = observe(task, state, 3)
    assert result.metrics["loaded_achieved"] == 1
    assert result.metrics["loaded"] == 0
    assert result.metrics["stable_s"] == 0
    assert result.status == TaskStatus.RUNNING


def test_runtime_score_uses_retained_carton_milestones_on_failure(episode):
    task, state = episode
    assert observe(task, state, 0).score == 50
    assert observe(task, state, 0.2).score == 90
    state["entities"]["cargo0"]["position"] = (0, 0, 0.5)
    result = observe(task, state, 0.3)
    assert result.status == TaskStatus.FAILURE
    assert result.reason == "cargo_dropped"
    assert result.score == 90
    assert result.metrics["score_r1"] == 40
    assert result.metrics["score_r2"] == 20
    assert result.metrics["score_r3"] == 30
    assert result.metrics["score_native"] == 0


def test_runtime_score_awards_last_ten_only_on_native_success(episode):
    task, state = episode
    observe(task, state, 0)
    assert observe(task, state, 1.999).score == 90
    result = observe(task, state, 2)
    assert result.status == TaskStatus.SUCCESS
    assert result.score == 100
    assert result.metrics["score_native"] == 10


def test_native_success_reports_score_adjustment_when_packing_dwell_is_longer(episode):
    task, state = episode
    task.config.packing_dwell_s = 3.0
    assert observe(task, state, 0).score == 50
    result = observe(task, state, 2)
    assert result.status == TaskStatus.SUCCESS
    assert result.score == 100
    assert result.metrics["score_r1"] == 0
    assert result.metrics["score_completion_adjustment"] == 40


def test_carton_ship_config_has_no_extra_gripper_closing_effort():
    config_path = Path(__file__).parents[2] / "rbench/task/config/CARTON-SHIP-01/task.yaml"
    cfg = OmegaConf.load(config_path)
    assert "gripper_closing_effort_n" not in config_path.read_text()
    assert cfg.parameters.packing.expert_stage_empty_carton is True


def test_cargo_pickup_order_picks_tallest_remaining_first(episode):
    task, state = episode
    heights = {"cargo0": 0.03, "cargo1": 0.08, "cargo2": 0.05, "cargo3": 0.08}
    for name, hz in heights.items():
        task.parts[name].parameters["half_size"] = (0.02, 0.02, hz)
    targets, ordered = task.expert_targets("cargo_pickup_order", state, {"cargo1"}, {})
    assert ordered is True
    assert [t["object_id"] for t in targets] == ["cargo3", "cargo2", "cargo0"]


def test_elongated_cargo_near_belt_switches_to_belt_parallel_palm(episode):
    from rbench.motion.types import Pose

    task, state = episode
    task.packing = {"expert_stage_empty_carton": True}
    task.parts["panda"] = SimpleNamespace(position=(-0.55, 0.0, 0.85))
    state["robot"] = {
        "hand_quaternion": (0.0, 1.0, 0.0, 0.0),
        "gripper_max_width_m": 0.08,
    }
    # Elongated item whose narrow-axis palm would overhang the conveyor/tray rim (x > -0.160).
    state["entities"]["cargo0"].update(
        position=(-0.215, -0.05, 0.88),
        grasp_position=(-0.215, -0.05, 0.88),
        half_size=(0.015, 0.030, 0.020),
    )
    step = {"skill": "grasp", "object_id": "cargo0", "settings": {}}
    adjusted = task.expert_step(step, state)
    closing_axis = Pose((0, 0, 0), adjusted["settings"]["grasp_orientation_wxyz"]).apply((0, 1, 0))
    # Palm closing axis (local Y) stays aligned along the belt (world Y), keeping X component ~0.
    assert abs(closing_axis[0]) < 1e-6
    assert adjusted["settings"]["pre_grasp_waypoints_m"][0][2] == pytest.approx(1.22)


@pytest.mark.parametrize("hold_at_prelower", [{}, {"hold_grasp_orientation_at_prelower": True}])
def test_hold_grasp_orientation_during_prelower_is_opt_in(hold_at_prelower):
    from rbench.experts.manipulation import Manipulation

    held_quat = (0.0, 0.7071067811865476, 0.7071067811865476, 0.0)
    skill = Manipulation(
        "base",
        "tray",
        operation="place",
        settings={
            "hold_grasp_orientation": True,
            **hold_at_prelower,
            "closed_grasp_width_m": 0.005,
            "align_held_object": True,
            "placement_root_height_m": 0.0,
            "placement_entry_clearance_m": 0.05,
            "descent_linear_axis": "z",
        },
    )
    skill.phase = "prelower"
    skill._held_grasp_orientation = held_quat
    state = {
        "sim_time_s": 1.0,
        "robot": {
            "hand_position": (0.0, 0.0, 1.3),
            "hand_quaternion": held_quat,
            "finger_mid_position": (0.0, 0.0, 1.2),
            "finger_gap": 0.006,
            "finger_links": ("left", "right"),
        },
        "entities": {
            "base": {
                "position": (0.0, 0.0, 1.0),
                "velocity": (0.0, 0.0, 0.0),
                "rotation": UP,
                "orientation_wxyz": (1.0, 0.0, 0.0, 0.0),
                "grasped": True,
            },
            "tray": {"position": (0.08, 0.0, 0.85), "floor_z": 0.85},
        },
    }
    cmd = skill.advance(state)
    expected_orientation = held_quat if hold_at_prelower else (0.0, 1.0, 0.0, 0.0)
    assert cmd.pose.orientation_wxyz == pytest.approx(expected_orientation)
    assert cmd.gripper_width_m is None


@pytest.mark.parametrize(
    ("center_y", "needs_alignment"),
    [(0.0, False), (0.04, False), (0.16, True)],
    ids=["already-centered", "already-loaded", "push-then-release"],
)
def test_carton_alignment_releases_after_centering(episode, monkeypatch, center_y, needs_alignment):
    from rbench.experts.base import Decision
    from rbench.experts.sequence import SKILLS, SkillSequence

    task, state = episode
    task.packing = {"expert_stage_empty_carton": True}
    task.parts["base"].parameters["half_size"] = (0.15, 0.15, 0.05)
    base = state["entities"]["base"]
    base.update(position=(0.0, center_y, 1.0), contact_force_n={"robot_n": 0.0})
    if center_y == 0.0:
        state["entities"]["cargo0"]["position"] = (-0.5, 0.0, 1.0)
    assert task.loaded(state) == (center_y == 0.04)
    state["robot"] = {
        "hand_quaternion": (0.0, 1.0, 0.0, 0.0),
        "hand_position": (0.0, 0.3, 1.2),
        "finger_mid_position": (0.0, 0.3, 1.1),
    }
    config = OmegaConf.load(
        Path(__file__).parents[2] / "rbench/task/config/CARTON-SHIP-01/task.yaml"
    )
    recipe = OmegaConf.to_container(config.expert)
    SkillSequence(recipe, task)
    repeat = next(
        step
        for step in recipe["steps"]
        if step.get("repeat", {}).get("selector") == "carton_alignment"
    )
    sequence = SkillSequence({"steps": [repeat]}, task)
    actions = []

    class Move:
        def __init__(self, step, sequence):
            self.step_spec = step
            self.sequence = sequence
            actions.append(step["target_query"])

        def reset(self, state):
            self.started_s = state["sim_time_s"]

        def step(self, state, feedback):
            if self.step_spec["target_query"] == "carton_align_push":
                base.update(position=(0.0, 0.0, 1.0), contact_force_n={"robot_n": 1.0})
                assert self.sequence.condition(self.step_spec["until"], state)
                assert not task.loaded(state)
            if self.step_spec["target_query"] == "carton_align_release":
                base["contact_force_n"]["robot_n"] = 0.0
            return Decision(status="succeeded")

    monkeypatch.setitem(SKILLS, "move", Move)
    sequence.reset(state)
    for tick in range(20):
        state["sim_time_s"] = tick * 0.05
        if sequence.step(state, None).status == "succeeded":
            break
    else:
        pytest.fail("alignment did not finish")
    assert actions == (
        [
            "carton_align_stage",
            "carton_align_contact",
            "carton_align_push",
            "carton_align_release",
            "carton_align_retreat",
        ]
        if needs_alignment
        else []
    )


def test_flap_outside_is_noncontact_and_linear_z_over_tray(episode):
    task, state = episode
    task.packing = {"expert_stage_empty_carton": True}
    state["entities"]["tray"]["half_size"] = (0.3, 0.3, 0.05)
    east_step = {
        "skill": "move",
        "target_id": "east",
        "target_query": "flap_outside",
        "contacts": [["east", ["panda_hand"]]],
    }
    adjusted_east = task.expert_step(east_step, state)
    assert adjusted_east["contacts"] == []
    assert adjusted_east["linear_axis"] == "z"

    south_step = {
        "skill": "move",
        "target_id": "south",
        "target_query": "flap_outside",
        "contacts": [["south", ["panda_hand"]]],
    }
    adjusted_south = task.expert_step(south_step, state)
    assert adjusted_south["contacts"] == []
    assert adjusted_south["keep_orientation"] is True
    assert "linear_axis" not in adjusted_south
