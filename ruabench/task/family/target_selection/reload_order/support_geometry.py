"""Asset-authored extremal collision points for orientation-aware support checks."""

import json
from functools import lru_cache
from pathlib import Path

import numpy as np


@lru_cache(maxsize=128)
def _vertices(path):
    data = json.loads(Path(path).read_text())
    if data.get("frame") != "asset_root" or data.get("units") != "m":
        raise ValueError("support geometry requires metre coordinates in the asset root frame")
    points = np.asarray(data["vertices_m"], dtype=float)
    if points.ndim != 2 or points.shape[1] != 3 or not len(points) or not np.isfinite(points).all():
        raise ValueError("invalid asset support geometry vertices")
    return points


def asset_support_bounds(parameters, rotation, *, axis=None):
    """Return actual extremal offsets; absent annotations retain caller's fallback.

    When axis is given, return just that axis without reducing the other two.
    Convex-hull vertices preserve support extrema even for a nonconvex object.
    This does not fill an object's interior for collision/containment tests.
    """
    source = parameters.get("support_geometry_file")
    if source is None:
        return None
    path = (Path(parameters["usd_path"]).parent / source).resolve()
    points = _vertices(str(path)) @ np.asarray(rotation, dtype=float).T
    if axis is not None:
        points = points[:, axis]
    return points.min(axis=0), points.max(axis=0)
