import pytest
from omegaconf import OmegaConf

from rbench.task.base import TaskStatus
from rbench.task.tasks.feed import WordAssemblyTask

UP = ((1, 0, 0), (0, 1, 0), (0, 0, 1))


@pytest.fixture
def episode():
    task = WordAssemblyTask.__new__(WordAssemblyTask)
    task.config = OmegaConf.create(
        {
            "target_word": "RONDO",
            "alignment_tolerance_m": 0.018,
            "gap_range_m": [0.004, 0.08],
            "letter_yaw_rad": 0,
            "required_dwell_s": 0.7,
        }
    )
    task.symbols = {f"token{i}": letter for i, letter in enumerate("RONDO")}
    task.since = None
    task.reset_state()
    entities = {"table_support": {"floor_z": 1}}
    for i, name in enumerate(task.symbols):
        entities[name] = {
            "position": (0, i * 0.08, 1.01),
            "half_size": (0.02, 0.02, 0.01),
            "rotation": UP,
            "velocity": (0, 0, 0),
            "support_contact_n": {"table_support": 0.01},
        }
    return task, {"sim_time_s": 0, "entities": entities}


def test_word_scores_and_continuous_final_dwell(episode):
    task, state = episode
    assert task.evaluate(state).score == 90
    state["sim_time_s"] = 0.699
    assert task.evaluate(state).status == TaskStatus.RUNNING
    state["sim_time_s"] = 0.701
    result = task.evaluate(state)
    assert result.status == TaskStatus.SUCCESS
    assert result.score == 100
    assert result.metrics["score_completion_adjustment"] == 0


def test_credit_is_retained_but_breaking_word_restarts_success_dwell(episode):
    task, state = episode
    task.evaluate(state)
    state["sim_time_s"] = 0.6
    state["entities"]["token1"]["grasped"] = True
    result = task.evaluate(state)
    assert result.score == 90
    assert not result.metrics["current_subtask_pair_0"]
    assert task.since is None
    state["entities"]["token1"]["grasped"] = False
    state["sim_time_s"] = 1
    task.evaluate(state)
    state["sim_time_s"] = 1.699
    assert task.evaluate(state).status == TaskStatus.RUNNING
    state["sim_time_s"] = 1.701
    assert task.evaluate(state).status == TaskStatus.SUCCESS


def test_one_o_cannot_fill_both_o_positions(episode):
    task, state = episode
    state["entities"]["token4"]["grasped"] = True
    result = task.evaluate(state)
    assert result.score == 69
    assert result.status == TaskStatus.RUNNING
    assert result.metrics["score_pair_3"] == 0


def test_pairs_from_different_rows_are_not_combined(episode):
    task, state = episode
    task.symbols["other_n"] = "N"
    state["entities"]["other_n"] = dict(state["entities"]["token2"])
    for name in ("other_n", "token3", "token4"):
        p = state["entities"][name]["position"]
        state["entities"][name]["position"] = (0.1, p[1], p[2])
    result = task.evaluate(state)
    assert result.score == 60
    assert result.status == TaskStatus.RUNNING


def test_correctly_placed_distractor_between_letters_blocks_adjacency(episode):
    task, state = episode
    task.symbols["distractor"] = "X"
    state["entities"]["distractor"] = {
        **state["entities"]["token0"],
        "position": (0, 0.04, 1.01),
    }
    assert task.evaluate(state).score == 75
    assert not task.word_ready(state)


def test_disjoint_letter_placements_accumulate_and_reset(episode):
    task, state = episode
    for name in task.symbols:
        state["entities"][name]["grasped"] = True
    for i, name in enumerate(task.symbols):
        state["entities"][name]["grasped"] = False
        assert task.evaluate(state).score == 6 * (i + 1)
        state["entities"][name]["grasped"] = True
    task.reset_state()
    assert task.evaluate(state).score == 0


def test_reusing_one_o_across_frames_does_not_combine_pair_credit(episode):
    task, state = episode
    first_o, second_o = (state["entities"][name] for name in ("token1", "token4"))
    first_position = first_o["position"]
    second_o["grasped"] = True
    assert task.evaluate(state).score == 69

    state["sim_time_s"] = 0.1
    first_o["position"] = second_o["position"]
    result = task.evaluate(state)
    assert result.score == 69
    assert result.metrics["current_subtask_pair_3"]
    assert result.metrics["score_pair_3"] == 0

    first_o["position"] = first_position
    second_o["grasped"] = False
    assert task.evaluate(state).score == 90
