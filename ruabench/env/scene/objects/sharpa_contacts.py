"""Read named-arm contacts with the same hand channels as the full snapshot."""

from math import hypot

import numpy as np

from ruabench.env.scene.physics.contacts import measure_sharpa_arm_contacts_np


def _rows(sensor, index):
    ref = getattr(sensor, "_ruabench_live_view", None)
    if ref is not None and ref[0][0]:
        live, indices = ref
        row = indices[index]
        norms = live[3][row].cpu().numpy() if live[3] is not None else None
        return live[1][row].cpu().numpy(), live[2][row].cpu().numpy(), norms

    view = getattr(sensor, "contact_physx_view", None)
    if view is None:
        matrix, net = sensor.data.force_matrix_w, sensor.data.net_forces_w
    else:
        matrix = view.get_contact_force_matrix(dt=sensor._sim_physics_dt)
        net = view.get_net_contact_forces(dt=sensor._sim_physics_dt)
    matrix = matrix[index].cpu().numpy().reshape(-1, 3)
    return matrix, net[index].cpu().numpy().reshape(3), np.linalg.norm(matrix, axis=1)


def _measure_arms(obj):
    """Never pair adjacent links of one finger or combine thumbs across hands."""
    matrix, net, norms = _rows(obj.contact, obj.contact_index)
    net_n = hypot(*net)
    if norms is None:
        norms = np.zeros(len(matrix))
    arms = {
        name: measure_sharpa_arm_contacts_np(
            matrix, norms, obj.arm_contact_indices[name], net_n, hand
        )
        for name, hand in obj.dexterous_contact_arms.items()
    }
    return arms, matrix, norms


def read_sharpa_arm_contacts(obj):
    """Return simultaneous measurements for every hand, even with no opposing grip."""
    return _measure_arms(obj)[0]


def read_sharpa_contacts(obj, *, support=False):
    arms, matrix, norms = _measure_arms(obj)
    assigned = obj.spec.parameters.get("grasp_arm_id")
    contact = arms.get(assigned) or max(arms.values(), key=lambda row: row["engagement_n"])
    robot_n = sum(row["hand_n"] for row in arms.values())
    if obj.robot_filter_count:
        robot_n += float(norms[-obj.robot_filter_count :].sum())
    contact["robot_n"] = robot_n
    supports = {}
    if support:
        for i, name in enumerate(obj.support_names):
            indices = obj.support_filter_indices.get(name, (obj.finger_filter_count + i,))
            supports[name] = tuple(float(v) for v in matrix[list(indices)].sum(axis=0))
    return contact, supports
