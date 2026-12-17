"""Parcel bounds for X-axis mailing-tube assets.

A tube's circular cylinder contains its polygonal collision mesh. Its analytic
bounds avoid the nonexistent corners of a rotated bounding cuboid, whose size
changes with axial roll. Only explicitly identified tube assets use these bounds;
placement contact, containment, speed and dwell thresholds remain unchanged.
"""

import json
from math import hypot
from pathlib import Path

import numpy as np


def load_label_metadata(usd_path):
    """Read label identity before SDK startup without importing USD."""
    path = Path(usd_path)
    metadata = json.loads(path.with_name("metadata.json").read_text())
    number, face = metadata["number"], metadata["label_face"]
    if (
        isinstance(number, (bool, np.bool_))
        or not isinstance(number, (int, np.integer))
        or face not in {"front", "back"}
    ):
        raise ValueError("number label metadata requires an integer number and front/back face")
    return {"number": number, "normal": [0, 0, 1 if face == "front" else -1]}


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
