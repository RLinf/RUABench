"""Configuration and physical-entity helpers used by multiple composed tasks."""

from omegaconf import OmegaConf

from ruabench.task.shared.predicates import grasp_contact_n


def source_config(task_id):
    from ruabench.core.config import get_episode_resolver

    resolve_episode = get_episode_resolver()
    return OmegaConf.create(OmegaConf.to_container(resolve_episode(task_id).task, resolve=True))


def grasped_with_contact(entity):
    forces = entity.get("contact_force_n") or {}
    return entity.get("grasped", False) and grasp_contact_n(forces) > 0.1


def merge_scene(builder, primary, secondary, shared):
    for entity in primary:
        builder.add(entity)
    known = {e.entity_id: e.role for e in primary}
    for entity in secondary:
        if entity.entity_id in known:
            if entity.entity_id not in shared and not (
                entity.role == known[entity.entity_id] == "robot"
            ):
                raise ValueError(f"unbound duplicate entity: {entity.entity_id}")
            continue
        builder.add(entity)
