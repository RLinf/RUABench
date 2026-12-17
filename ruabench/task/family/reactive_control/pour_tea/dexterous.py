"""Measured poses and individual digit contacts from native Isaac snapshots."""

from ruabench.core.types import Pose


def pose(item):
    return Pose(tuple(item["position"]), tuple(item["orientation_wxyz"]))


def touching(state, body, side, digit, part=""):
    """Match both colliders in the same physical contact pair, including distal phalanges."""
    body_path = f"/{body}/{part}"
    finger_path = f"/{side}_{digit}_"
    return any(
        (body_path in a and finger_path in b) or (body_path in b and finger_path in a)
        for a, b in state.get("contact_pairs", ())
    )
