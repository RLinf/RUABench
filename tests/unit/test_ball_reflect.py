import pytest
from omegaconf import OmegaConf

from rbench.task.base import TaskStatus
from rbench.task.tasks.ball_reflect import BallReflectTask


def rebound_scene(task_type=BallReflectTask):
    # Supply observed physics directly without generating an asset-backed scene.
    task = task_type.__new__(task_type)
    task.config = OmegaConf.create(
        {"ball_id": "ball", "release_start_s": 1, "required_dwell_s": 0.6}
    )
    task.board_ids = ("reflector", "reflector_other")
    task.clearing_ids = ("blocker",)
    task.clutter_anchor = (0, 0)
    task._clutter_audit_time = -1
    task.collector_interior = (0.1, 0.1)
    task.since = None
    task.reset_state()
    entities = {
        "ball": {"position": (-0.3, 0, 0.1), "half_size": (0.01,) * 3, "velocity": (0,) * 3},
        "collector": {
            "position": (0.2, 0, 0),
            "rotation": ((1, 0, 0), (0, 1, 0), (0, 0, 1)),
            "floor_z": 0,
        },
        "table_support": {"floor_z": 0},
        "blocker": {
            "position": (0.3, 0, 0),
            "velocity": (0,) * 3,
            "support_contact_n": {"table_support": 1},
        },
    }
    for board in task.board_ids:
        entities[board] = {
            "position": (0, 0, 0),
            "velocity": (0,) * 3,
            "rotation": ((-1, 0, 0), (0, -1, 0), (0, 0, 1)),
            "support_contact_n": {"table_support": 1},
        }
    return task, {"entities": entities}


def observe(task, state, now):
    state["sim_time_s"] = now
    task.update(state, 0.01)
    return task.evaluate(state).status


BALL_SHAPE = "/World/Objects/ball/ContactSphere"
BASKET_FLOOR = "/World/Objects/collector/Visual/Floor/Cube_001"
BASKET_WIRE = "/World/Objects/collector/Visual/BasketWire_029/BasketWire_029"


def seat_ball_on_basket_floor(state):
    state["entities"]["ball"].update(
        position=(0.2, 0, 0.01),
        support_contact_n={"collector": 1},
        support_contact_force_w={"collector": [0, 0, 1]},
    )
    state["contact_pairs"] = [(BALL_SHAPE, BASKET_FLOOR)]


def collect_ball(task, state, board):
    ball = state["entities"]["ball"]
    ball["support_contact_n"] = {board: 0.1}
    assert observe(task, state, 1.2) == TaskStatus.RUNNING
    seat_ball_on_basket_floor(state)
    assert observe(task, state, 1.3) == TaskStatus.RUNNING
    return observe(task, state, 2)


@pytest.mark.parametrize("board", ["reflector", "reflector_other"])
def test_cleared_site_and_either_freestanding_board_can_score(board):
    task, state = rebound_scene()
    observe(task, state, 1)
    assert collect_ball(task, state, board) == TaskStatus.SUCCESS


@pytest.mark.parametrize("late_setup", ["clutter", "board", "spare_moved", "spare_rotated"])
def test_late_setup_cannot_credit_a_rebound(late_setup):
    task, state = rebound_scene()
    blocker = state["entities"]["blocker"]
    board = state["entities"]["reflector_other"]
    if late_setup == "clutter":
        blocker["position"] = (0, 0, 0)
    elif late_setup == "board":
        board["grasped"] = True
    observe(task, state, 1)
    if late_setup in {"spare_moved", "spare_rotated"}:
        board["contact_force_n"] = {"robot_n": 1}
        observe(task, state, 1.1)
        if late_setup == "spare_moved":
            board["position"] = (0.10, 0, 0)
        else:
            board["rotation"] = ((0, -1, 0), (1, 0, 0), (0, 0, 1))
    blocker["position"] = (0.3, 0, 0)
    board.update(grasped=False, contact_force_n={"robot_n": 0})
    assert collect_ball(task, state, "reflector_other") == TaskStatus.SUCCESS
    result = task.evaluate(state)
    assert result.score == 100
    assert not result.metrics["subtask_bounce"]
    assert result.metrics["score_bounce"] == 0


@pytest.mark.parametrize("impact_shift", [0, 0.02])
def test_brushing_a_stationary_board_after_launch_preserves_its_rebound(impact_shift):
    task, state = rebound_scene()
    observe(task, state, 1)
    board = state["entities"]["reflector"]
    board["contact_force_n"] = {"robot_n": 0.051}
    observe(task, state, 1.1)
    board["contact_force_n"] = {"robot_n": 0}
    observe(task, state, 1.15)
    board["position"] = (impact_shift, 0, 0)
    assert collect_ball(task, state, "reflector") == TaskStatus.SUCCESS


def test_holding_a_board_at_impact_cannot_earn_a_rebound():
    task, state = rebound_scene()
    observe(task, state, 1)
    state["entities"]["reflector"]["grasped"] = True
    state["entities"]["ball"]["support_contact_n"] = {"reflector": 0.1}
    observe(task, state, 1.2)
    assert not task.bounced
    assert task.evaluate(state).metrics["score_bounce"] == 0
    # Native contact history supplies the evidence for manipulation via the held board.
    state["robot_indirect_contact_history"] = {"ball": {"physics_steps": 1}}
    assert observe(task, state, 1.3) == TaskStatus.FAILURE
    assert task.evaluate(state).score == 0


def test_final_success_does_not_require_the_rebound_board_to_remain_supported():
    task, state = rebound_scene()
    observe(task, state, 1)
    state["entities"]["ball"]["support_contact_n"] = {"reflector": 0.1}
    observe(task, state, 1.2)
    entities = state["entities"]
    seat_ball_on_basket_floor(state)
    entities["reflector"]["support_contact_n"] = {}
    entities["blocker"]["position"] = (0, 0, 0)
    assert observe(task, state, 1.3) == TaskStatus.RUNNING
    assert observe(task, state, 2) == TaskStatus.SUCCESS
    assert task.evaluate(state).score == 100


def test_rebound_score_progression_retention_and_reset():
    task, state = rebound_scene()
    state["entities"]["blocker"]["position"] = (0, 0, 0)
    observe(task, state, 0)
    assert task.evaluate(state).score == 0
    state["entities"]["blocker"]["position"] = (0.3, 0, 0)
    observe(task, state, 1)
    assert task.evaluate(state).score == 30
    ball = state["entities"]["ball"]
    ball["support_contact_n"] = {"reflector": 0.1}
    observe(task, state, 1.2)
    assert task.evaluate(state).score == 70
    seat_ball_on_basket_floor(state)
    observe(task, state, 1.3)
    assert task.evaluate(state).score == 90
    ball["support_contact_n"] = {}
    observe(task, state, 1.8)
    assert task.evaluate(state).score == 90
    ball["support_contact_n"] = {"collector": 1}
    observe(task, state, 2)
    assert observe(task, state, 2.59) == TaskStatus.RUNNING
    assert observe(task, state, 2.61) == TaskStatus.SUCCESS
    assert task.evaluate(state).metrics["score_completion_adjustment"] == 0
    task.reset_state()
    state["entities"]["blocker"]["position"] = (0, 0, 0)
    ball.update(position=(-0.3, 0, 0.1), support_contact_n={})
    observe(task, state, 0)
    assert task.evaluate(state).score == 0


@pytest.mark.parametrize(
    "evidence", ["grasp", "force", "robot_contact_history", "robot_indirect_contact_history"]
)
@pytest.mark.parametrize("now", [0, 1, 2])
def test_robot_driven_ball_contact_is_latched(evidence, now):
    task, state = rebound_scene()
    state["sim_time_s"] = now
    ball = state["entities"]["ball"]
    if evidence == "force":
        ball["contact_force_n"] = {"robot_n": 0.000001}
    elif evidence == "grasp":
        ball["grasped"] = True
    else:
        state[evidence] = {"ball": {"physics_steps": 1}}
    assert task.evaluate(state).reason == "direct_ball_handling"
    ball.update(grasped=False, contact_force_n={"robot_n": 0})
    state.pop(evidence, None)
    result = task.evaluate(state)
    assert (result.status, result.score) == (TaskStatus.FAILURE, 0)


@pytest.mark.parametrize("evidence", ["force", "grasp", "direct_history", "indirect_history"])
@pytest.mark.parametrize("prior_score", [30, 70, 90])
def test_illegal_collection_voids_all_prior_points(evidence, prior_score):
    task, state = rebound_scene()
    observe(task, state, 1)
    ball = state["entities"]["ball"]
    if prior_score >= 70:
        ball["support_contact_n"] = {"reflector": 0.1}
        observe(task, state, 1.1)
    if prior_score >= 90:
        seat_ball_on_basket_floor(state)
        observe(task, state, 1.2)
    assert task.evaluate(state).score == prior_score
    if evidence == "force":
        ball["contact_force_n"] = {"robot_n": 0.000001}
    elif evidence == "grasp":
        ball["grasped"] = True
    else:
        key = (
            "robot_contact_history"
            if evidence == "direct_history"
            else "robot_indirect_contact_history"
        )
        state[key] = {"ball": {"physics_steps": 1}}
    assert observe(task, state, 1.3) == TaskStatus.FAILURE
    result = task.evaluate(state)
    assert result.score == 0
    assert all(result.metrics["score_" + key] == 0 for key in task.subtask_weights)
    ball.update(grasped=False, contact_force_n={"robot_n": 0})
    state.pop("robot_contact_history", None)
    state.pop("robot_indirect_contact_history", None)
    assert observe(task, state, 2) == TaskStatus.FAILURE
    assert task.evaluate(state).score == 0


def test_prelaunch_contact_must_end_before_a_new_impact_counts():
    task, state = rebound_scene()
    ball = state["entities"]["ball"]
    ball["support_contact_n"] = {"reflector": 0.01}
    for now in (0.995, 1.0, 1.005):
        observe(task, state, now)
        assert task.evaluate(state).score == 30
        assert not task.bounced
    ball["support_contact_n"] = {"reflector": 0.003}
    observe(task, state, 1.010)
    ball["support_contact_n"] = {"reflector": 0.003001}
    observe(task, state, 1.015)
    assert task.evaluate(state).score == 70


def test_clearing_only_after_release_earns_no_setup_credit():
    task, state = rebound_scene()
    state["entities"]["blocker"]["position"] = (0, 0, 0)
    observe(task, state, 1)
    state["entities"]["blocker"]["position"] = (0.3, 0, 0)
    for now in (1.005, 14):
        observe(task, state, now)
        assert task.evaluate(state).score == 0


def test_prelaunch_contact_does_not_block_the_other_board():
    task, state = rebound_scene()
    ball = state["entities"]["ball"]
    ball["support_contact_n"] = {"reflector": 0.02}
    observe(task, state, 1)
    ball["support_contact_n"]["reflector_other"] = 0.01
    observe(task, state, 1.005)
    assert task.bounced == {"reflector_other"}


def test_direct_grasp_voids_prior_credit_and_release_cannot_restore_it():
    task, state = rebound_scene()
    observe(task, state, 1)
    ball = state["entities"]["ball"]
    ball["support_contact_n"] = {"reflector": 0.01}
    observe(task, state, 1.005)
    assert task.evaluate(state).score == 70
    ball["grasped"] = True
    state["sim_time_s"] = 1.01
    task.update(state, 0.005)
    ball["grasped"] = False
    result = task.evaluate(state)
    assert (result.status, result.reason, result.score) == (
        TaskStatus.FAILURE,
        "direct_ball_handling",
        0,
    )

    assert result.metrics["score_cleared"] == result.metrics["score_bounce"] == 0
    task.reset_state()
    assert observe(task, state, 0) == TaskStatus.RUNNING
    assert task.evaluate(state).score == 30


def test_native_success_settles_to_100_with_unearned_process_credit():
    task, state = rebound_scene()
    # The supported layout without clearing objects has no clearing milestone.
    task.clearing_ids = ()
    observe(task, state, 1)
    assert collect_ball(task, state, "reflector") == TaskStatus.SUCCESS
    result = task.evaluate(state)
    assert result.score == 100
    assert not result.metrics["subtask_cleared"]
    assert result.metrics["score_cleared"] == 0
    assert result.metrics["score_completion_adjustment"] == 30


def open_collection_scene():
    task, state = rebound_scene()
    state["entities"]["blocker"]["position"] = (0, 0, 0)
    for board in task.board_ids:
        state["entities"][board]["support_contact_n"] = {}
    seat_ball_on_basket_floor(state)
    return task, state


@pytest.mark.parametrize("start", [0.05, 1])
def test_open_collection_requires_only_collection_and_dwell(start):
    task, state = open_collection_scene()
    assert observe(task, state, start) == TaskStatus.RUNNING
    assert task.evaluate(state).score == 20
    assert observe(task, state, start + 0.595) == TaskStatus.RUNNING
    assert observe(task, state, start + 0.605) == TaskStatus.SUCCESS
    result = task.evaluate(state)
    assert (result.score, result.reason) == (100, "ball_collected")
    assert task.released == int(start >= 1)
    assert not task.bounced
    assert not result.metrics["subtask_cleared"]
    assert not result.metrics["subtask_bounce"]
    assert result.metrics["score_collected"] == 20
    assert result.metrics["score_native"] == 10
    assert result.metrics["score_completion_adjustment"] == 70


@pytest.mark.parametrize("interruption", ["outside", "height", "support", "speed"])
def test_open_collection_still_requires_continuous_geometric_and_physical_readiness(interruption):
    task, state = open_collection_scene()
    observe(task, state, 1)
    ball = state["entities"]["ball"]
    if interruption == "outside":
        ball["position"] = (0.4, 0, 0.01)
    elif interruption == "height":
        ball["position"] = (0.2, 0, 0.065)  # Perched above the upper rim.
    elif interruption == "support":
        ball["support_contact_n"] = {}
    else:
        ball["velocity"] = (0.03, 0, 0)
    assert observe(task, state, 1.5) == TaskStatus.RUNNING
    result = task.evaluate(state)
    assert result.score == 20
    assert not result.metrics["current_subtask_collected"]
    ball.update(position=(0.2, 0, 0.01), support_contact_n={"collector": 1}, velocity=(0, 0, 0))
    assert observe(task, state, 2) == TaskStatus.RUNNING
    assert observe(task, state, 2.595) == TaskStatus.RUNNING
    assert observe(task, state, 2.605) == TaskStatus.SUCCESS


@pytest.mark.parametrize(
    "evidence", ["grasp", "force", "robot_contact_history", "robot_indirect_contact_history"]
)
@pytest.mark.parametrize("start", [0.05, 1])
def test_manipulation_overrides_open_collection_success(evidence, start):
    task, state = open_collection_scene()
    observe(task, state, start)
    assert task.evaluate(state).score == 20
    ball = state["entities"]["ball"]
    if evidence == "grasp":
        ball["grasped"] = True
    elif evidence == "force":
        ball["contact_force_n"] = {"robot_n": 0.000001}
    else:
        state[evidence] = {"ball": {"physics_steps": 1}}
    assert observe(task, state, start + 0.605) == TaskStatus.FAILURE
    result = task.evaluate(state)
    assert (result.reason, result.score) == ("direct_ball_handling", 0)
    ball.update(grasped=False, contact_force_n={})
    state.pop(evidence, None)
    assert observe(task, state, 2.5) == TaskStatus.FAILURE
    assert task.evaluate(state).score == 0


@pytest.mark.parametrize(
    ("local_x", "local_y", "other_shape", "expected"),
    [
        (0.08179, -0.05222, BASKET_FLOOR, True),  # Recorded resting against the inside wire.
        (0.08179, -0.05222, BASKET_WIRE, True),  # A supporting wire also retains the ball.
        (0.115, 0, BASKET_WIRE, False),
        (-0.103, 0, BASKET_FLOOR, False),  # Floor extends beneath the entrance lip.
        (0, 0.1, BASKET_FLOOR, False),
    ],
)
def test_ball_collection_uses_basket_local_bounds_and_the_balls_own_basket_contact(
    local_x, local_y, other_shape, expected
):
    task, state = open_collection_scene()
    state["entities"]["collector"]["rotation"] = ((0, -1, 0), (1, 0, 0), (0, 0, 1))
    state["entities"]["ball"]["position"] = (0.2 - local_y, local_x, 0.01)
    state["contact_pairs"] = [
        (other_shape, BALL_SHAPE),
        ("/World/Objects/blocker/shape", BASKET_FLOOR),
    ]
    assert task.ball_collected(state) is expected
