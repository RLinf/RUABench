"""Parcel bounds and expert release geometry for X-axis mailing-tube assets.

A tube's circular cylinder contains its polygonal collision mesh. Its analytic
bounds avoid the nonexistent corners of a rotated bounding cuboid, whose size
changes with axial roll. Only explicitly identified tube assets use these bounds;
placement contact, containment, speed and dwell thresholds remain unchanged.
"""

from itertools import product
from math import atan2, cos, hypot, sin

from rbench.motion.types import Pose


def cylinder_item(item):
    """Return a copy with world extents of its circular X-axis cylinder."""
    half_length, radius_y, radius_z = item["half_size"]
    if abs(radius_y - radius_z) > 1e-6:
        raise ValueError("mailing-tube bounds require a circular X-axis envelope")
    radius = max(radius_y, radius_z)
    extents = tuple(
        half_length * abs(row[0]) + radius * hypot(row[1], row[2]) for row in item["rotation"]
    )
    return {**item, "extents": extents}


def _align_long_axis(item, target_axis):
    """Rotate toward the nearer equivalent long-axis direction, retaining roll.

    A round tube has no preferred end or axial label orientation. This vector
    construction avoids Euler-angle flips and rotates by at most 90 degrees.
    """
    source_axis = [row[0] for row in item["rotation"]]
    target_axis = list(target_axis)
    dot = sum(source * target for source, target in zip(source_axis, target_axis))
    if dot < 0:
        target_axis = [-value for value in target_axis]
        dot = -dot
    cross = [
        source_axis[1] * target_axis[2] - source_axis[2] * target_axis[1],
        source_axis[2] * target_axis[0] - source_axis[0] * target_axis[2],
        source_axis[0] * target_axis[1] - source_axis[1] * target_axis[0],
    ]
    raw_quaternion = [1 + dot, *cross]
    norm = sum(value * value for value in raw_quaternion) ** 0.5
    turn_w, turn_x, turn_y, turn_z = [value / norm for value in raw_quaternion]
    item_w, item_x, item_y, item_z = item["orientation_wxyz"]
    return [
        turn_w * item_w - turn_x * item_x - turn_y * item_y - turn_z * item_z,
        turn_w * item_x + turn_x * item_w + turn_y * item_z - turn_z * item_y,
        turn_w * item_y - turn_x * item_z + turn_y * item_w + turn_z * item_x,
        turn_w * item_z + turn_x * item_y - turn_y * item_x + turn_z * item_w,
    ]


def align_long_axis_for_level_hand(item, hand_orientation, target_axis):
    """Choose payload roll for a level palm; callers check payload tilt stability."""
    origin = (0.0, 0.0, 0.0)
    current = Pose(origin, tuple(item["orientation_wxyz"]))
    aligned = Pose(origin, tuple(_align_long_axis(item, target_axis)))
    hand = aligned.compose(current.inverse()).compose(Pose(origin, tuple(hand_orientation)))
    axis = aligned.apply((1.0, 0.0, 0.0))
    tool_z = hand.apply((0.0, 0.0, 1.0))
    # Signed angle of the tool Z axis toward world-down around the payload axis.
    cross_with_down = (-tool_z[1], tool_z[0], 0.0)
    angle = atan2(sum(axis[i] * cross_with_down[i] for i in range(3)), -tool_z[2])
    correction = Pose(origin, (cos(angle / 2), *(value * sin(angle / 2) for value in axis)))
    return correction.compose(aligned).orientation_wxyz


def rim_clear_release_height(
    item,
    hand_position,
    hand_orientation,
    target_orientation,
    rim_above_floor,
    *,
    minimum=0.100,
    clearance=0.008,
):
    """Keep the Panda palm above the rim using its measured grasp transform.

    Conservative local bounds cover the source USD palm collision mesh and the
    planner's palm spheres: x +/-32 mm, y +/-104 mm, z [-26,67] mm. This selects
    an expert waypoint; full native collision checks still run.
    """
    origin = (0.0, 0.0, 0.0)
    payload_turn = Pose(origin, tuple(target_orientation)).compose(
        Pose(origin, tuple(item["orientation_wxyz"])).inverse()
    )
    release_hand = payload_turn.compose(Pose(origin, tuple(hand_orientation)))
    hand_offset = payload_turn.apply(
        tuple(hand_position[i] - item["position"][i] for i in range(3))
    )
    palm_corners = product((-0.032, 0.032), (-0.104, 0.104), (-0.026, 0.067))
    palm_bottom = min(release_hand.apply(corner)[2] for corner in palm_corners)
    return max(minimum, rim_above_floor + clearance - hand_offset[2] - palm_bottom)
