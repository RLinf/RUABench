"""Rotating insert contact measurements."""

from ruabench.core.state import contact_forces_by_arm


def board_finger_forces(board):
    contacts = contact_forces_by_arm(board)
    return tuple(
        contacts.get(arm, {}).get(finger, 0.0)
        for arm in ("left", "right")
        for finger in ("left_finger_n", "right_finger_n")
    )
