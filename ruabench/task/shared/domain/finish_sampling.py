"""Shared finish sampling for rod and tool sorting."""

from copy import deepcopy
from dataclasses import replace

_PRESERVED_ENTITY_KEYS = (
    "robot_contact",
    "collider_contacts",
    "contact_target",
    "support_contacts",
    "passive_contacts",
    "allow_sleep",
    "simplify_convex_collider",
    "simplify_convex_parts",
    "simplify_concave_collider",
    "simplify_z_splits_m",
    "preserve_collider_names",
    "replace_sdf_approximation",
    "solver_position_iteration_count",
    "solver_velocity_iteration_count",
    "rigid_properties",
)


def choose_finish(entity, rng):
    choices = entity.parameters.get("asset_choices")
    if not choices:
        return entity
    selected = rng.choice(choices)
    parameters = dict(selected["parameters"])
    for key in _PRESERVED_ENTITY_KEYS:
        if key in entity.parameters:
            if key == "rigid_properties" and isinstance(parameters.get(key), dict):
                parameters[key] = {**parameters[key], **deepcopy(entity.parameters[key])}
            else:
                parameters[key] = deepcopy(entity.parameters[key])
    return replace(entity, asset_id=selected["asset_id"], parameters=parameters)
