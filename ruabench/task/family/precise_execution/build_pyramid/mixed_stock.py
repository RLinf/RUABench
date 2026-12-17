"""Sample the geometry and initial stock for an unsegregated conveyor."""

from dataclasses import replace
from math import cos, sin
from random import Random

MIN_PICK_X_M = 0.145
MAX_PICK_X_M = 0.202
WIDE_STOCK_BANDS = (
    ((0.147, 0.180), 0.144, 17),
    ((0.253, 0.280), 0.083, 29),
    ((0.303, 0.340), 0.083, 29),
)


def mixed_stock_pose(rng, x_range=(MIN_PICK_X_M, MAX_PICK_X_M)):
    """Use one pose distribution for every item profile and both arm stations."""
    yaw = rng.uniform(-0.12, 0.12)
    return rng.uniform(*x_range), (cos(yaw / 2), 0.0, 0.0, sin(yaw / 2))


def sample_mixed_stock(
    definitions,
    seed,
    deck_z_m,
    *,
    x_range=(MIN_PICK_X_M, MAX_PICK_X_M),
    wide=False,
    outer_only=False,
):
    """Shuffle the visible rows, inlet order and lateral placement per episode."""
    rng = Random(seed)
    stock = [entity for entity in definitions if entity.parameters.get("conveyor_stock")]
    rng.shuffle(stock)
    if wide:
        slots = [
            (
                *mixed_stock_pose(rng, bounds),
                -1.13
                + index * spacing
                + rng.uniform(-0.012 if band == 0 else -0.021, 0.012 if band == 0 else 0.021)
                + band * 0.017,
            )
            for band, (bounds, spacing, count) in enumerate(WIDE_STOCK_BANDS)
            if not outer_only or band != 0
            for index in range(count)
        ]
        rng.shuffle(slots)
    else:
        slots = None
    initial_count = min(len(slots) if wide else 17, len(stock))
    replacement = {}
    for index, entity in enumerate(stock):
        parameters = dict(entity.parameters)
        if wide and index < initial_count:
            x, orientation, y = slots[index]
        else:
            x, orientation = mixed_stock_pose(rng, x_range)
            y = -1.12 + index * 0.132 + rng.uniform(-0.017, 0.017)
        parameters.update(
            stock_x=x,
            stock_first_s=0.0,
            stock_on_belt=index < initial_count,
            initial_orientation_wxyz=orientation,
        )
        position = (
            (x, y, deck_z_m + parameters["stock_half_z"] + 0.00003)
            if index < initial_count
            else tuple(parameters["stock_park"])
        )
        replacement[entity.entity_id] = replace(entity, position=position, parameters=parameters)
    return tuple(replacement.get(entity.entity_id, entity) for entity in definitions)
