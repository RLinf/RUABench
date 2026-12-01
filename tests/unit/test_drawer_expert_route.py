"""Measured drawer reuse avoids unnecessary handle motions; no physics is mocked as success."""

from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml
from omegaconf import OmegaConf

from rbench.experts.mechanisms import HandleSkill
from rbench.experts.sequence import SkillSequence, bind, validate_recipe
from rbench.motion.types import MotionFeedback
from rbench.task.tasks.drawer_dispatch import DrawerDispatchTask


def task_and_state():
    task = object.__new__(DrawerDispatchTask)
    stock = [
        dict(entity_id="box", shape="carton", number=3, drawer_id="drawer_bottom"),
        dict(entity_id="tube", shape="tube", number=6, drawer_id="drawer_bottom"),
        dict(entity_id="extra", shape="carton", number=1, drawer_id="drawer_bottom"),
    ]
    drawers = ["drawer_bottom", "drawer_middle", "drawer_top"]
    entities = [
        dict(entity_id=name, role="mechanism", parameters=dict(travel_m=0.3)) for name in drawers
    ]
    entities += [
        dict(entity_id="box", role="movable", parameters=dict(half_size=[0.02, 0.02, 0.02])),
        dict(entity_id="extra", role="movable", parameters=dict(half_size=[0.02, 0.02, 0.02])),
        dict(
            entity_id="tube",
            role="movable",
            parameters=dict(
                half_size=[0.09, 0.025, 0.025],
                containment_geometry=dict(
                    type="cylinder", axis=0, radius_m=0.025, half_length_m=0.09
                ),
            ),
        ),
    ]
    task.config = OmegaConf.create(
        dict(
            stock=stock,
            entities=entities,
            belt_speed_m_s=0.004,
            belt_start_s=0,
            tray_inner_half_size_m=[0.108, 0.138],
            required_dwell_s=0.6,
            timeout_s=240,
            expert_drawer_open_m=0.27,
        )
    )
    task.definitions = tuple(SimpleNamespace(entity_id=name, role="mechanism") for name in drawers)
    task.stock = {item["entity_id"]: (item["shape"], item["number"]) for item in stock}
    task.drawer_for = {item["entity_id"]: item["drawer_id"] for item in stock}
    task.origins = dict(
        panda=(-0.56, 0, 0.852),
        box=(-0.16, 0.66, 0.919),
        tube=(-0.43, 0.66, 0.922),
        extra=(-0.3, 0.66, 0.919),
        drawer_bottom=(-0.3, 0.76, 0.8935),
    )
    task.reset_state()
    state = dict(sim_time_s=22.35, entities={name: dict(displacement_m=0.0) for name in drawers})
    return task, state


def preparation_recipe():
    path = Path(__file__).parents[2] / "rbench/task/config/DRAWER-DISPATCH-01/task.yaml"
    data = yaml.safe_load(path.read_text())
    validate_recipe(data["expert"])
    return data, deepcopy(data["expert"]["steps"][0]["repeat"]["steps"][0])


def selection_decision(task, state, prepare):
    # Let the real runner bind each repeat at its own item scope. Binding an
    # entire nested recipe against the outer item would bypass that contract.
    sequence = SkillSequence(
        dict(steps=[dict(repeat=dict(selector="dispatch_stock", steps=[prepare]))]), task
    )
    sequence.reset(state)
    for _ in range(8):
        decision = sequence.step(state, MotionFeedback())
        assert decision.goal is None and decision.gripper_width_m is None
        if sequence.active is not None or decision.status == "succeeded":
            return sequence, decision
        state["sim_time_s"] += 0.05
    raise AssertionError("Preparation selection did not resolve")


def test_same_open_drawer_completes_preparation_without_a_motion_or_grip_command():
    task, state = task_and_state()
    state["entities"]["drawer_bottom"]["displacement_m"] = 0.2749165
    targets, finished = task.expert_targets("dispatch_stock", state, set(), {})
    assert finished and [target["object_id"] for target in targets] == ["box", "tube"]
    assert targets[0]["drawer_id"] == targets[1]["drawer_id"] == "drawer_bottom"
    _, prepare = preparation_recipe()
    sequence, decision = selection_decision(task, state, prepare)
    assert decision.status == "succeeded" and decision.action == "finish"
    assert decision.goal is None and decision.gripper_width_m is None
    assert sequence.active is None


def test_clear_selector_preserves_current_drawer_but_still_closes_other_open_drawers():
    task, state = task_and_state()
    state["entities"]["drawer_bottom"]["displacement_m"] = 0.2
    state["entities"]["drawer_top"]["displacement_m"] = 0.2
    targets, finished = task.expert_targets(
        "clear_open_drawers_except:drawer_bottom", state, set(), {}
    )
    assert finished and targets == [dict(key="drawer_top", close_drawer_id="drawer_top")]
    targets, _ = task.expert_targets("clear_open_drawers", state, set(), {})
    assert {target["close_drawer_id"] for target in targets} == {"drawer_bottom", "drawer_top"}


@pytest.mark.parametrize("opening", [0.0, 0.2, 0.269999])
def test_below_threshold_keeps_original_complete_handle_operation(opening):
    task, state = task_and_state()
    state["entities"]["drawer_bottom"]["displacement_m"] = opening
    targets, _ = task.expert_targets("dispatch_stock", state, set(), {})
    _, prepare = preparation_recipe()
    sequence, decision = selection_decision(task, state, prepare)
    assert decision.status == "running"
    assert isinstance(sequence.active, HandleSkill)
    assert sequence.active.goal.kind == "open"
    assert sequence.active.goal.threshold_m == 0.27
    assert sequence.active.settings.stable_duration_s == 0.2
    assert sequence.active.settings.release_duration_s == 0.3
    assert sequence.active.settings.retreat_height_m == 1.45
    assert not sequence.active.keep_grasp


def test_exact_opening_threshold_is_reused_and_queries_are_read_only():
    task, state = task_and_state()
    state["entities"]["drawer_bottom"]["displacement_m"] = 0.27
    before = deepcopy(state)
    assert task.expert_targets("prepare_dispatch_drawer:drawer_bottom", state, set(), {}) == (
        [],
        True,
    )
    assert state == before
    assert task.loaded_since is None and task.terminal is None


def test_one_declarative_opening_controls_prepare_query_and_bound_handle_goal():
    task, state = task_and_state()
    task.config.expert_drawer_open_m = 0.28
    state["entities"]["drawer_bottom"]["displacement_m"] = 0.275
    target = task.expert_targets("prepare_dispatch_drawer:drawer_bottom", state, set(), {})[0][0]
    _, prepare = preparation_recipe()
    bound = bind(prepare["repeat"]["steps"][1], target)
    assert target["open_threshold_m"] == bound["threshold_m"] == 0.28
    assert bound["target_id"] == "drawer_bottom"


def test_legacy_configs_keep_the_original_opening_default():
    task, state = task_and_state()
    del task.config.expert_drawer_open_m
    assert task._expert_drawer_open_m() == 0.27
    task.validate_config()


@pytest.mark.parametrize("opening", [True, 0, -0.1, float("inf"), float("nan"), "0.27"])
def test_invalid_expert_opening_rejected(opening):
    task, _ = task_and_state()
    task.config.expert_drawer_open_m = opening
    with pytest.raises(ValueError, match="expert_drawer_open_m"):
        task.validate_config()


@pytest.mark.parametrize("opening", [0.3, 0.31])
def test_opening_cannot_reach_or_exceed_physical_travel(opening):
    task, _ = task_and_state()
    task.config.expert_drawer_open_m = opening
    with pytest.raises(ValueError, match="physical travel"):
        task.validate_config()


@pytest.mark.parametrize("offset", [0.46, 0.40])
def test_configured_withdraw_offset_changes_only_world_y_in_targets_and_bound_move(offset):
    task, state = task_and_state()
    task.config.expert_withdraw_offset_y_m = offset
    target = task.expert_targets("dispatch_stock", state, set(), {})[0][0]
    assert target["withdraw_position"] == pytest.approx(
        [
            task.origins[target["object_id"]][0],
            task.origins[target["drawer_id"]][1] - offset,
            task.origins[target["drawer_id"]][2] + 0.27,
        ]
    )
    data, _ = preparation_recipe()
    move = next(
        step
        for step in data["expert"]["steps"][0]["repeat"]["steps"]
        if step.get("skill") == "move"
    )
    bound = bind(move, target)
    assert bound["position_m"] == target["withdraw_position"]
    assert bound["linear_axis"] == "y" and bound["keep_orientation"] and bound["grip"] == -1


def test_default_expert_withdraw_offset_routes_to_probe_supported_world_y():
    task, state = task_and_state()
    target = task.expert_targets("dispatch_stock", state, set(), {})[0][0]
    assert task._expert_withdraw_offset_y_m() == 0.46
    assert target["withdraw_position"][1] == pytest.approx(0.30)


@pytest.mark.parametrize("offset", [True, 0, -0.1, float("inf"), float("nan"), "0.46"])
def test_invalid_expert_withdraw_offset_rejected(offset):
    task, _ = task_and_state()
    task.config.expert_withdraw_offset_y_m = offset
    with pytest.raises(ValueError, match="expert_withdraw_offset_y_m"):
        task.validate_config()
