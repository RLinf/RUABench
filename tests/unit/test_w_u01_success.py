from collections import deque
from math import cos, radians, sin
from types import SimpleNamespace

import pytest

from rbench.env.scene.scene_types import ReleaseConnectionCommand
from rbench.evaluation.native import task_score
from rbench.runtime.environment import RBenchEnvironment
from rbench.task.tasks.w_u01 import CuttingTask, TaskStatus, point, release_evidence

IDENTITY = ((1, 0, 0), (0, 1, 0), (0, 0, 1))
ZERO = (0, 0, 0)
MASS = 0.1476225


def item(position, support=None, force=0.0, rotation=IDENTITY):
    return {
        "position": position,
        "rotation": rotation,
        "velocity": ZERO,
        "angular_velocity": ZERO,
        "grasped": False,
        "contact_force_n": {"robot_n": 0.0},
        "support_contact_n": {support: force},
        "support_contact_force_w": {support: (0, 0, force)},
    }


@pytest.fixture
def setup():
    task = object.__new__(CuttingTask)
    task.config = SimpleNamespace(departure_y_m=0.65, timeout_s=60, required_dwell_s=0.5)
    task.specs = {
        name: SimpleNamespace(parameters=p)
        for name, p in {
            "banana_left": {"mass_kg": MASS, "seam_local_m": (0.01, 0, 0)},
            "banana_right": {"mass_kg": MASS, "seam_local_m": (-0.01, 0, 0)},
            "cutting_board": {
                "top_bounds_xy_m": ((-0.075, -0.142), (0.075, 0.142)),
                "support_height_m": 0.009,
            },
            "knife_rack": {
                "slots_m": ((-0.095, 0.006, 0.012, 0.075), (0.065, 0.006, 0.004, 0.075))
            },
            "plate": {"mass_kg": 0.5, "belt_base_radius_m": 0.041},
        }.items()
    }
    task.plate_parked = True
    task.cut_complete = False
    task.board_loaded = False
    task.board_since = task.since = None
    task.belt_load_history = deque()
    task.robot_paths = ("/World/Robot", "/World/Robot2")
    quarter_turn = ((0, -1, 0), (1, 0, 0), (0, 0, 1))
    state = {
        "sim_time_s": 0.0,
        "robot": {"finger_gap": 0.08},
        "entities": {
            "cutting_board": item((1, 2, 0.81), rotation=quarter_turn),
            "banana_left": item((1, 2.01, 0.83), "cutting_board", 1.15),
            "banana_right": item((1, 2.04, 0.83), "cutting_board", 1.15),
            "knife_rack": item((0, 0, 0.8), rotation=quarter_turn),
            "knife": item((0, 0, 0.9), "knife_rack", 1.2, rotation=quarter_turn),
            "plate": item((0.1, 0, 0.84), "conveyor", 8.0),
            "conveyor": {
                "surface_bounds_w": ((-0.04, -2.05, 0.8), (0.24, 2.05, 0.84)),
                "surface_velocity_w": (0, 0.009, 0),
            },
        },
    }
    state["entities"]["banana_left"]["connections"] = {"cut_seam": True}
    for name in ("banana_left", "banana_right"):
        half = state["entities"][name]
        half["center_of_mass_w"] = half["position"]
        half["support_contact_force_w"]["table_support"] = (0, 0, 0.10)
    task.paths = {name: f"/World/Objects/{name}" for name in state["entities"]}
    state["entities"]["knife"]["support_contact_points_w"] = {
        "knife_rack": [((0, -0.095, 0.875), (0, 0, 0.3)), ((0, 0.065, 0.875), (0, 0, 0.9))]
    }
    return task, state


def test_board_dwell_restarts_after_gripper_contact_then_latches(setup):
    task, state = setup
    half = state["entities"]["banana_left"]
    for time, robot_contact, expected in (
        (0.0, 0.0, False),
        (0.19, 0.0, False),
        (0.20, 0.04, False),
        (0.21, 0.0, False),
        (0.409, 0.0, False),
        (0.41, 0.0, True),
        (0.42, 0.1, True),
    ):
        state["sim_time_s"] = time
        half["contact_force_n"]["robot_n"] = robot_contact
        task.update_board(state)
        assert task.board_loaded is expected


@pytest.mark.parametrize("finger_gap", [None, 0.0, 0.070])
def test_board_latches_without_requiring_gripper_opening(setup, finger_gap):
    task, state = setup
    if finger_gap is None:
        state.pop("robot")
    else:
        state["robot"]["finger_gap"] = finger_gap
    task.update_board(state)
    state["sim_time_s"] = 0.20
    task.update_board(state)
    assert task.board_loaded


@pytest.mark.parametrize("reason", ["contact", "grasped", "com", "load", "velocity"])
def test_board_rejects_each_disqualifying_condition(setup, reason):
    task, state = setup
    half = state["entities"]["banana_left"]
    assert task.board_ready(state)
    if reason == "contact":
        state["contact_pairs"] = [
            (f"{task.paths['banana_right']}/Collider", "/World/Robot2/Finger")
        ]
    elif reason == "grasped":
        half["grasped"] = True
    elif reason == "com":
        half["center_of_mass_w"] = (1, 2.076, 0.83)
    elif reason == "load":
        half["support_contact_force_w"]["cutting_board"] = (1.3, 0, 0.7 * MASS * 9.81)
    else:
        half["angular_velocity"] = (0.6, 0, 0)
    assert not task.board_ready(state)


@pytest.mark.parametrize("overhanging_half", ["banana_left", "banana_right"])
def test_seam_overhang_allows_board_loading_but_blocks_cutting(setup, overhanging_half):
    task, state = setup
    entities = state["entities"]
    half = entities[overhanging_half]
    original_position = half["position"]
    seam_offset_x = task.specs[overhanging_half].parameters["seam_local_m"][0]
    half["position"] = (1.145 - seam_offset_x, 2.01, 0.83)
    half["center_of_mass_w"] = (1.134, 2.01, 0.83)
    task.update_board(state)
    state["sim_time_s"] = 0.2
    task.update_board(state)
    assert task.board_loaded

    task.started = True
    task.released = False
    task.cut_lowest_height = None
    task.events = []
    entities["cutting_board"]["floor_z"] = 0.819
    task.paths = {name: f"/World/Objects/{name}" for name in entities}
    knife_parameters = {"blade_colliders": ["Blade"], "blade_contact_local_m": ZERO}
    task.specs["knife"] = SimpleNamespace(parameters=knife_parameters)
    state["robot"]["finger_gap"] = 0.03
    state["contact_pairs"] = [(f"{task.paths['knife']}/Blade", task.paths["banana_left"])]
    knife = entities["knife"]
    knife.update(grasped=True, velocity=(0.0, 0.0, -0.01))
    left_parameters = task.specs["banana_left"].parameters
    knife["position"] = point(entities["banana_left"], left_parameters["seam_local_m"])
    assert release_evidence(state, task.paths, knife_parameters, left_parameters)["eligible"]
    assert task.update(state, 0.005) == ()

    half["position"] = original_position
    knife["position"] = point(entities["banana_left"], left_parameters["seam_local_m"])
    assert task.update(state, 0.005) == ()
    assert task.cut_lowest_height is not None
    x, y, _ = knife["position"]
    knife["position"] = (x, y, 0.824)
    assert task.update(state, 0.005) == (ReleaseConnectionCommand("banana_left", "cut_seam"),)


@pytest.mark.parametrize(
    "moves, completed",
    [
        ([(0.0, 0.0, 0.005, True, True)], True),
        ([(0.0, 0.0, 0.005, True, False)], False),
        ([(0.4, 0.0, 0.005, True, True)], False),
        ([(0.007, 0.0, 0.005, True, True)], False),
        ([(0.0, 0.026, 0.005, True, True)], False),
        ([(0.0, 0.0, 0.005, False, False)], False),
        ([(0.0, 0.0, 0.035, True, False)], False),
        ([(0.4, 0.0, 0.005, True, False), (0.0, 0.0, 0.004, True, False)], False),
        ([(0.0, 0.0, 0.035, True, False), (0.0, 0.0, 0.005, True, False)], False),
        ([(0.0, 0.0, 0.0115, True, False), (0.0, 0.0, 0.005, True, True)], True),
        (
            [
                (0.0, 0.0, 0.0116, True, False),
                (0.0, 0.0, 0.0122, True, False),
                (0.0, 0.0, 0.005, True, False),
            ],
            False,
        ),
        (
            [
                (0.0, 0.0, 0.035, True, False),
                (0.0, 0.0, 0.011, True, True),
                (0.0, 0.0, 0.005, True, True),
            ],
            True,
        ),
    ],
)
def test_seam_stays_joined_until_the_blade_reaches_cut_depth(setup, moves, completed):
    task, state, seam = begin_cut_attempt(setup)
    knife = state["entities"]["knife"]
    depth = state["entities"]["cutting_board"]["floor_z"]
    blade_contacts = state["contact_pairs"]
    emitted = []
    for frame, (dx, dy, height, held, contact) in enumerate(moves, 1):
        state["sim_time_s"] = frame * 0.005
        state["contact_pairs"] = blade_contacts if contact else []
        knife.update(position=(seam[0] + dx, seam[1] + dy, depth + height), grasped=held)
        emitted.extend(task.update(state, 0.005))
    assert task.released == task.cut_complete == completed
    assert emitted == ([ReleaseConnectionCommand("banana_left", "cut_seam")] if completed else [])
    assert task.events[0]["event"] == "actual_blade_contact"
    if completed:
        assert task.events[-1]["event"] == "blade_completed_downstroke"
        assert task.events[-1]["sim_time_s"] == state["sim_time_s"]
        assert task.update(state, 0.005) == ()


def begin_cut_attempt(setup):
    task, state = setup
    entities = state["entities"]
    board, knife = entities["cutting_board"], entities["knife"]
    board["floor_z"] = 0.819
    task.started = True
    task.reset_parking()
    task.board_loaded = False
    task.released = task.cut_complete = False
    task.cut_lowest_height = None
    task.events = []
    task.paths = {name: f"/World/Objects/{name}" for name in entities}
    task.specs["knife"] = SimpleNamespace(
        parameters={"blade_colliders": ["Blade"], "blade_contact_local_m": ZERO}
    )
    seam = point(entities["banana_left"], task.specs["banana_left"].parameters["seam_local_m"])
    knife.update(position=seam, grasped=True, velocity=(0.0, 0.0, -0.02))
    blade_contacts = [(f"{task.paths['knife']}/Blade", task.paths["banana_left"])]
    state["contact_pairs"] = blade_contacts
    assert task.update(state, 0.005) == ()
    assert not task.released and not task.cut_complete
    return task, state, seam


@pytest.mark.parametrize("half", ["banana_left", "banana_right"])
def test_cut_cannot_release_if_either_half_loses_board_support_at_depth(setup, half):
    task, state, seam = begin_cut_attempt(setup)
    entities = state["entities"]
    entities[half]["support_contact_force_w"]["cutting_board"] = (1.15, 0, 0)
    entities["knife"]["position"] = (seam[0], seam[1], 0.824)
    state["sim_time_s"] = 0.005
    assert task.update_cut(state) == ()
    assert not task.cut_complete
    assert task.cut_lowest_height is None

    entities[half]["support_contact_force_w"]["cutting_board"] = (0, 0, 1.15)
    entities["knife"]["position"] = seam
    state["sim_time_s"] = 0.01
    assert task.update_cut(state) == ()
    entities["knife"]["position"] = (seam[0], seam[1], 0.824)
    state["sim_time_s"] = 0.015
    assert task.update_cut(state) == (ReleaseConnectionCommand("banana_left", "cut_seam"),)


@pytest.mark.parametrize("knife_velocity, starts_cut", [(-0.015, False), (-0.020, True)])
def test_cut_starts_only_when_blade_closes_on_the_moving_board(setup, knife_velocity, starts_cut):
    task, state, _ = begin_cut_attempt(setup)
    task.cut_lowest_height = None
    task.events.clear()
    entities = state["entities"]
    # At the seam, board rotation contributes +5 mm/s to its downward translation.
    entities["cutting_board"].update(link_velocity=(0, 0, -0.020), angular_velocity=(0.5, 0, 0))
    entities["knife"]["velocity"] = (0, 0, knife_velocity)
    assert task.update_cut(state) == ()
    assert (task.cut_lowest_height is not None) is starts_cut


@pytest.mark.parametrize("follows_seam", [False, True])
def test_cut_depth_uses_current_seam_after_fruit_moves(setup, follows_seam):
    task, state, seam = begin_cut_attempt(setup)
    entities = state["entities"]
    for name in ("banana_left", "banana_right"):
        x, y, z = entities[name]["position"]
        entities[name]["position"] = (x + 0.04, y, z)
    x = seam[0] + (0.04 if follows_seam else 0.0)
    entities["knife"]["position"] = (x, seam[1], 0.824)
    state["sim_time_s"] = 0.005
    expected = (ReleaseConnectionCommand("banana_left", "cut_seam"),) if follows_seam else ()
    assert task.update(state, 0.005) == expected
    assert task.cut_complete is follows_seam


@pytest.mark.parametrize(
    "tilt_deg, finish_height, expected", [(-5, 0.005, True), (5, 0.007, False)]
)
def test_cut_depth_measures_from_tilted_board_surface(setup, tilt_deg, finish_height, expected):
    task, state, seam = begin_cut_attempt(setup)
    entities = state["entities"]
    board, knife = entities["cutting_board"], entities["knife"]
    lean = radians(tilt_deg)
    rotation = ((1, 0, 0), (0, cos(lean), -sin(lean)), (0, sin(lean), cos(lean)))
    moved_frame = item((0.2, 0.3, 0.9), rotation=rotation)
    old_origin = board["position"]
    base_z = board["floor_z"]
    knife_x, knife_y = seam[0], seam[1] - 0.075
    for name in ("banana_left", "banana_right", "knife"):
        entity = entities[name]
        x, y, z = entity["position"]
        entity["position"] = (x, y - 0.075, z)

    def move(p):
        return point(moved_frame, tuple(a - b for a, b in zip(p, old_origin, strict=True)))

    for name in ("cutting_board", "banana_left", "banana_right", "knife"):
        entity = entities[name]
        entity["position"] = move(entity["position"])
        entity["rotation"] = tuple(
            tuple(sum(row[k] * column[k] for k in range(3)) for column in zip(*entity["rotation"]))
            for row in rotation
        )
    board["floor_z"] = move((old_origin[0], old_origin[1], base_z))[2]
    task.cut_lowest_height = None
    knife["velocity"] = (0, 0.02 * sin(lean), -0.02 * cos(lean))
    assert task.update_cut(state) == ()
    assert task.cut_lowest_height is not None

    knife["position"] = move((knife_x, knife_y, base_z + finish_height))
    old_height = knife["position"][2] - board["floor_z"]
    assert (old_height <= 0.006) is not expected
    assert bool(task.update_cut(state)) is expected
    assert task.cut_complete is expected


def test_knife_handle_contact_cannot_finish_cut(setup):
    task, state, seam = begin_cut_attempt(setup)
    state["contact_pairs"] = [(f"{task.paths['knife']}/Handle", task.paths["banana_left"])]
    state["entities"]["knife"]["position"] = (seam[0], seam[1], 0.824)
    state["sim_time_s"] = 0.005
    assert task.update(state, 0.005) == ()
    assert not task.released


def test_rack_rejects_reversal_even_with_two_loaded_slots(setup):
    task, state = setup
    knife = state["entities"]["knife"]
    assert task.knife_home(state)
    knife["rotation"] = ((0, 1, 0), (-1, 0, 0), (0, 0, 1))
    assert all(load > 0.05 for load in task.rack_slot_loads(state))
    assert not task.knife_home(state)


def test_rack_distinguishes_slot_lip_from_floor(setup):
    task, state = setup
    knife = state["entities"]["knife"]
    assert task.knife_home(state)
    first, second = knife["support_contact_points_w"]["knife_rack"]
    knife["support_contact_points_w"]["knife_rack"] = [first, ((0, 0.065, 0.89), second[1])]
    assert not task.knife_home(state)
    knife["support_contact_points_w"]["knife_rack"] = [first, ((0.015, 0.065, 0.875), second[1])]
    assert not task.knife_home(state)


@pytest.mark.parametrize(
    ("force", "passes"), [(0.029, False), (0.030, False), (0.031, True), (0.047, True)]
)
def test_rack_requires_each_slot_to_exceed_the_force_threshold(setup, force, passes):
    task, state = setup
    contacts = state["entities"]["knife"]["support_contact_points_w"]["knife_rack"]
    original = contacts.copy()
    for index, (position, _) in enumerate(original):
        contacts[:] = original
        contacts[index] = (position, (0, 0, force))
        assert task.knife_home(state) == passes


def test_belt_seating_checks_footprint_and_height(setup):
    task, state = setup
    bowl = state["entities"]["plate"]
    bowl["position"] = (0.198, 0, 0.84)
    bowl["velocity"] = (0, 0.009, 0)
    assert task.plate_seated_on_belt(state)
    bowl["position"] = (0.200, 0, 0.84)
    assert not task.plate_seated_on_belt(state)
    bowl["position"] = (0.10, 0, 0.86)
    assert not task.plate_seated_on_belt(state)


@pytest.mark.parametrize(
    ("angle_deg", "passes"), [(0.0, True), (0.49, True), (0.50, True), (0.51, False)]
)
def test_belt_seating_requires_a_level_bowl_in_all_directions(setup, angle_deg, passes):
    task, state = setup
    bowl = state["entities"]["plate"]
    c, s = cos(radians(angle_deg)), sin(radians(angle_deg))
    for sign in (-1, 1):
        bowl["rotation"] = ((c, 0, sign * s), (0, 1, 0), (-sign * s, 0, c))
        assert task.plate_seated_on_belt(state) == passes
        bowl["rotation"] = ((1, 0, 0), (0, c, -sign * s), (0, sign * s, c))
        assert task.plate_seated_on_belt(state) == passes


@pytest.mark.parametrize(
    ("belt_ratio", "external", "passes"),
    [
        (0.96, {"table_support": 0.02, "conveyor_rail_left": 0.02}, True),
        (0.94, {}, False),
        (1.00, {"table_support": 0.06}, False),
        (1.00, {"conveyor_rail_right": 0.06}, False),
        (1.00, {"table_support": 0.03, "conveyor_rail_left": 0.03}, False),
    ],
)
def test_belt_requires_nearly_full_weight_and_limits_total_other_support(
    setup, belt_ratio, external, passes
):
    task, state = setup
    weight = (0.5 + 2 * MASS) * 9.81
    forces = state["entities"]["plate"]["support_contact_force_w"]
    forces["conveyor"] = (0, 0, belt_ratio * weight)
    forces.update({name: (0, 0, fraction * weight) for name, fraction in external.items()})
    assert not task.plate_on_belt(state)
    for step in range(1, 21):
        state["sim_time_s"] = step * 0.005
        result = task.plate_on_belt(state)
    assert result == passes


def test_belt_averages_normal_force_jitter_and_ignores_repeat_queries(setup):
    task, state = setup
    weight = (0.5 + 2 * MASS) * 9.81
    forces = state["entities"]["plate"]["support_contact_force_w"]
    for step in range(21):
        state["sim_time_s"] = step * 0.005
        forces["conveyor"] = (0, 0, weight * (0.85 if step % 2 == 0 else 1.15))
        assert task.plate_on_belt(state) == (step == 20)
        assert task.plate_on_belt(state) == (step == 20)


def test_final_success_dwell_resets_when_bowl_leaves_inner_belt(setup):
    task, state = setup
    task.board_loaded = task.cut_complete = True
    bowl = state["entities"]["plate"]
    for name, x in (("banana_left", 0.085), ("banana_right", 0.115)):
        state["entities"][name] = item((x, 0, 0.90), "plate", 1.2)
    state["entities"]["banana_left"]["connections"] = {"cut_seam": False}
    for time, x, status in (
        (0.0, 0.1, TaskStatus.RUNNING),
        (0.10, 0.1, TaskStatus.RUNNING),
        (0.49, 0.1, TaskStatus.RUNNING),
        (0.50, 0.2, TaskStatus.RUNNING),
        (0.51, 0.1, TaskStatus.RUNNING),
        (0.61, 0.1, TaskStatus.RUNNING),
        (1.10, 0.1, TaskStatus.RUNNING),
        (1.11, 0.1, TaskStatus.SUCCESS),
    ):
        state["sim_time_s"] = time
        bowl["position"] = (x, 0, 0.84)
        assert task.evaluate(state).status == status


def test_bowl_can_stay_on_belt_but_full_score_requires_stable_knife_return(setup):
    knife_at_home = setup[1]["entities"]["knife"].copy()
    task, state, seam = begin_cut_attempt(setup)
    entities = state["entities"]
    entities["plate"]["position"] = (0.1, 0.7, 0.84)
    assert (result := task.evaluate(state)).status == TaskStatus.RUNNING
    assert result.score == 0
    entities["knife"]["position"] = (seam[0], seam[1], 0.824)
    state["sim_time_s"] = 0.005
    assert task.update_cut(state) == (ReleaseConnectionCommand("banana_left", "cut_seam"),)
    assert task.evaluate(state).score == 0  # The connection is still present in this snapshot.
    for name, x in (("banana_left", 0.085), ("banana_right", 0.115)):
        entities[name] = item((x, 0.7, 0.9), "plate", 1.2)
    entities["banana_left"]["connections"] = {"cut_seam": False}
    knife_held = entities["knife"]
    for time, knife, status, score in (
        (0.01, knife_held, TaskStatus.RUNNING, 50),
        (0.10, knife_held, TaskStatus.RUNNING, 50),
        (0.61, knife_held, TaskStatus.RUNNING, 50),
        (0.70, knife_at_home, TaskStatus.RUNNING, 60),
        (0.90, knife_held, TaskStatus.RUNNING, 50),
        (0.91, knife_at_home, TaskStatus.RUNNING, 60),
        (1.409, knife_at_home, TaskStatus.RUNNING, 60),
        (1.411, knife_at_home, TaskStatus.SUCCESS, 100),
    ):
        state["sim_time_s"] = time
        entities["knife"] = knife
        result = task.evaluate(state)
        assert (result.status, result.score) == (status, score)
        assert result.metrics["score_knife_returned"] == (0 if knife is knife_held else 10)
        assert result.metrics["score_bowl_returned"] == (20 if status == TaskStatus.SUCCESS else 0)
    assert not task.plate_parked and not task.board_loaded
    detail = task_score(result, task.subtask_weights)
    assert detail["points"] == {
        "bowl_parked": 0,
        "banana_on_board": 0,
        "banana_cut": 30,
        "left_half_in_bowl": 10,
        "right_half_in_bowl": 10,
        "knife_returned": 10,
        "bowl_returned": 20,
    }
    assert detail["checks"] == {name: points > 0 for name, points in detail["points"].items()}
    assert detail["completion_adjustment"] == 20


@pytest.mark.parametrize(
    ("ready_step", "clock_offset_steps", "finish_step", "expected_status"),
    [
        pytest.param(5899, 80, 5999, TaskStatus.SUCCESS, id="one-step-early"),
        pytest.param(5900, 0, 6000, TaskStatus.SUCCESS, id="exact-deadline"),
        pytest.param(5900, 80, 6000, TaskStatus.SUCCESS, id="clock-rounds-up"),
        pytest.param(5900, 410, 6000, TaskStatus.SUCCESS, id="clock-rounds-down"),
        pytest.param(5901, 80, 6000, TaskStatus.FAILURE, id="one-step-short"),
        pytest.param(5901, 410, 6000, TaskStatus.FAILURE, id="one-step-short-clock-rounds-down"),
    ],
)
def test_final_dwell_at_episode_deadline(
    setup, ready_step, clock_offset_steps, finish_step, expected_status
):
    task, state = setup
    task.config.timeout_s = 30.0
    task.board_loaded = task.cut_complete = True
    entities = state["entities"]
    for name, x in (("banana_left", 0.085), ("banana_right", 0.115)):
        entities[name] = item((x, 0, 0.90), "plate", 1.2)
    entities["banana_left"]["connections"] = {"cut_seam": False}

    physics_hz = 200
    physics_dt = 1 / physics_hz
    for step in range(5870, finish_step + 1):
        # Match the world clock and episode reset offset used by the runtime.
        state["sim_time_s"] = (step + clock_offset_steps) * physics_dt - (
            clock_offset_steps / physics_hz
        )
        entities["knife"]["grasped"] = step < ready_step
        result = task.evaluate(state)
        if step < finish_step:
            assert result.status == TaskStatus.RUNNING

    expected = (
        ("cut_and_returned", 100)
        if expected_status == TaskStatus.SUCCESS
        else ("processing_window_closed", 80)
    )
    assert (result.status, result.reason, result.score) == (expected_status, *expected)


def test_partial_points_keep_preparation_but_recheck_knife_and_each_half(setup):
    task, state = setup
    entities = state["entities"]
    task.update_board(state)
    state["sim_time_s"] = 0.2
    task.update_board(state)
    assert task.board_loaded and task.knife_home(state)
    assert task.evaluate(state).score == 20  # No credit for the untouched knife.

    task.cut_complete = True
    entities["plate"] = item((0.1, 0, 0.8), "table_support", 8.0)
    for name, x in (("banana_left", 0.085), ("banana_right", 0.115)):
        entities[name] = item((x, 0, 0.86), "plate", 1.2)
    entities["banana_left"]["connections"] = {"cut_seam": False}
    assert task.evaluate(state).score == 80
    entities["banana_right"] = item((0.25, 0, 0.82), "table_support", 1.4)
    result = task.evaluate(state)
    assert result.score == 70
    assert result.metrics["score_left_half_in_bowl"] == 10
    assert result.metrics["score_right_half_in_bowl"] == 0
    entities["knife"]["grasped"] = True
    state["sim_time_s"] = task.config.timeout_s
    result = task.evaluate(state)
    assert (result.status, result.reason, result.score) == (
        TaskStatus.FAILURE,
        "processing_window_closed",
        60,
    )
    detail = task_score(result, task.subtask_weights)
    assert detail["points"] == {
        "bowl_parked": 10,
        "banana_on_board": 10,
        "banana_cut": 30,
        "left_half_in_bowl": 10,
        "right_half_in_bowl": 0,
        "knife_returned": 0,
        "bowl_returned": 0,
    }
    assert detail["completion_adjustment"] == 0


def test_unverified_seam_release_forfeits_earned_points(setup):
    task, state = setup
    task.board_loaded = True
    assert task.evaluate(state).score == 20
    state["entities"]["banana_left"]["connections"] = {"cut_seam": False}
    result = task.evaluate(state)
    assert (result.status, result.reason, result.score) == (
        TaskStatus.FAILURE,
        "unauthorized_seam_release",
        0,
    )
    detail = task_score(result, task.subtask_weights)
    assert detail["points"] == dict.fromkeys(task.subtask_weights, 0)
    assert detail["checks"] == dict.fromkeys(task.subtask_weights, False)


def test_ordinary_drop_keeps_earned_points(setup):
    task, state = setup
    task.board_loaded = task.cut_complete = True
    state["entities"]["banana_left"] = item((0.06, 0, 0.6))
    state["entities"]["banana_left"]["connections"] = {"cut_seam": False}
    result = task.evaluate(state)
    assert (result.status, result.reason, result.score) == (
        TaskStatus.FAILURE,
        "object_lost",
        60,
    )


def test_rebased_environment_translates_positions_and_leaves_forces_unchanged(setup):
    _, state = setup
    translated = RBenchEnvironment._local_state(state, (2, 4, 8))
    entities = translated["entities"]
    assert entities["banana_left"]["center_of_mass_w"] == pytest.approx((-1, -1.99, -7.17))
    assert entities["conveyor"]["surface_bounds_w"][0] == pytest.approx((-2.04, -6.05, -7.2))
    position, force = entities["knife"]["support_contact_points_w"]["knife_rack"][0]
    assert position == pytest.approx((-2, -4.095, -7.125))
    assert force == (0, 0, 0.3)
