from rbench.experts.manipulation import Manipulation
from rbench.experts.sequence import SkillSequence
from rbench.motion.types import MotionFeedback
from rbench.task.tasks.conveyor_oxygen import ConveyorOxygenTask


def test_toolbox_prop_releases_only_after_stable_bilateral_support():
    sequence = SkillSequence({"steps": [{"skill": "wait", "condition": {"elapsed_s": 1}}]})
    placement = ConveyorOxygenTask.expert_skills["place"]
    skill = placement(
        {
            "skill": "place",
            "object_id": "toolbox__long_prop",
            "target_id": "toolbox__box",
            "settings": {"placement_settle_s": 0.25},
            "release_when": {
                "all": [
                    {"field": "forces.box", "min": 0.1},
                    {"field": "forces.lid", "min": 0.03},
                ]
            },
        },
        sequence,
    )
    prop = {"velocity": (0, 0, 0)}
    state = {
        "entities": {"toolbox__long_prop": prop},
        "robot": {"hand_quaternion": (1, 0, 0, 0)},
        "forces": {"box": 0.12, "lid": 0.0},
        "sim_time_s": 0.0,
    }
    skill.reset(state)
    executing = MotionFeedback(status="executing")
    assert skill.step(state, executing).action == "wait"
    state["forces"]["lid"] = 0.04
    state["sim_time_s"] = 0.2
    assert skill.step(state, executing).action == "wait"
    prop["velocity"] = (0.018, 0, 0)
    state["sim_time_s"] = 0.5
    assert skill.step(state, executing).action == "wait"
    prop["velocity"] = (0, 0, 0)
    state["sim_time_s"] = 0.6
    assert skill.step(state, executing).action == "wait"
    state["sim_time_s"] = 0.86
    decision = skill.step(state, executing)
    assert (decision.action, decision.reason, skill.phase) == (
        "cancel",
        "braced_prop_contact",
        "transfer",
    )
    skill.step(state, MotionFeedback(status="cancelled"))
    assert skill.phase == "release"


def test_other_conveyor_oxygen_placements_use_the_existing_skill():
    placement = ConveyorOxygenTask.expert_skills["place"]
    sequence = SkillSequence({"steps": [{"skill": "wait", "condition": {"elapsed_s": 1}}]})
    skill = placement(
        {"skill": "place", "object_id": "fixture", "target_id": "chemistry__stand"},
        sequence,
    )
    assert type(skill) is Manipulation
