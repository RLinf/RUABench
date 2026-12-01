"""复制到 tests/test_example_pick.py；不启动 Isaac 的任务判分检查。"""

from random import Random
from types import SimpleNamespace

from rbench.experts.sequence import SkillSequence
from rbench.runner import resolve_episode
from rbench.task.base import TaskStatus
from rbench.task.registry import create_task

TASK_ID = "EXAMPLE-PICK-01"


def test_pick_task_registration_reset_and_scoring():
    episode = resolve_episode(TASK_ID)
    task = create_task(TASK_ID, episode.task)
    task.sample_episode(0)
    entities = {entity.entity_id: entity for entity in task.scene_spec().entities}
    cfg = task.config
    assert {cfg.item_id, cfg.target_id} <= entities.keys()
    # 专家和判分使用相同实体，但判分不读取专家的动作阶段。
    assert episode.expert["steps"][0]["object_id"] == cfg.item_id
    assert episode.expert["steps"][1]["target_id"] == cfg.target_id
    expert = SkillSequence(episode.expert, task=task)
    assert all(callable(getattr(expert, name)) for name in ("reset", "step"))

    poses = []
    context = SimpleNamespace(
        entity_specs=entities,
        set_initial_pose=lambda name, position: poses.append((name, position)),
    )
    task.reset(context, Random(0))
    assert poses[0][0] == cfg.item_id
    assert poses[0][1] == tuple(entities[cfg.item_id].position)

    # 人工构造已放置真值，验证连续稳定时长和失败条件；不代表物理抓取成功。
    state = {
        "sim_time_s": 0.0,
        "robot": {},
        "entities": {
            cfg.item_id: {
                "position": [0.0, 0.0, 0.83],
                "half_size": [0.02, 0.02, 0.02],
                "velocity": [0.0, 0.0, 0.0],
                "grasped": False,
            },
            cfg.target_id: {
                "position": [0.0, 0.0, 0.81],
                "half_size": [0.067, 0.067, 0.02],
                "velocity": [0.0, 0.0, 0.0],
                "floor_z": 0.81,
            },
        },
    }
    assert task.evaluate(state).status == TaskStatus.RUNNING
    state["sim_time_s"] = cfg.required_dwell_s + 0.01
    assert task.evaluate(state).status == TaskStatus.SUCCESS
    task.reset(context, Random(0))
    assert task.evaluate(state).status == TaskStatus.RUNNING
    state["entities"][cfg.item_id]["position"][2] = cfg.lost_height_m - 0.03
    result = task.evaluate(state)
    assert result.status == TaskStatus.FAILURE
    assert result.reason == "object_lost"
