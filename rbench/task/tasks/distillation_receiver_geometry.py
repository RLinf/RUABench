"""Exact geometry of a flat collection cell with a flared entry.

The straight observation chamber has constant internal width and depth. Above
it, width stays fixed while depth increases linearly toward the entry. Returned
heights are measured from the *inner bottom*, not a world or apparatus origin.
This module maps volume and height only; it supplies no heat, flow or score.
"""

from math import isfinite, sqrt


def _number(value, name, *, positive=False):
    if isinstance(value, bool):
        raise ValueError(f"{name} must be a physical numerical value")
    result = float(value)
    if not isfinite(result) or (result <= 0 if positive else result < 0):
        raise ValueError(f"{name} must be finite and {'positive' if positive else 'nonnegative'}")
    return result


def _geometry(width_m, depth_m, straight_height_m, entry_height_m, entry_depth_m):
    width = _number(width_m, "width_m", positive=True)
    depth = _number(depth_m, "depth_m", positive=True)
    straight = _number(straight_height_m, "straight_height_m", positive=True)
    entry = _number(entry_height_m, "entry_height_m", positive=True)
    top_depth = _number(entry_depth_m, "entry_depth_m", positive=True)
    if top_depth < depth:
        raise ValueError("entry_depth_m must be at least depth_m")
    area = width * depth
    slope = (top_depth - depth) / entry
    straight_volume = area * straight
    total_volume = straight_volume + width * entry * (depth + top_depth) / 2
    return width, depth, straight, entry, area, slope, straight_volume, total_volume


def receiver_capacity_ml(
    width_m=0.04, depth_m=0.002, straight_height_m=0.08, entry_height_m=0.04, entry_depth_m=0.012
):
    """Geometric brimful capacity; it is not a recommended operating fill."""
    return _geometry(width_m, depth_m, straight_height_m, entry_height_m, entry_depth_m)[-1] * 1e6


def volume_to_height_m(
    volume_ml,
    width_m=0.04,
    depth_m=0.002,
    straight_height_m=0.08,
    entry_height_m=0.04,
    entry_depth_m=0.012,
):
    """Convert actual retained mL to height above the inner bottom.

    At defaults, 2mL is 25mm high, the straight chamber holds6.4mL,
    and the entire straight+flared chamber holds17.6mL up to120mm.
    Values exceeding the real capacity are rejected, never silently hidden.
    """
    width, depth, straight, entry, area, slope, straight_volume, total = _geometry(
        width_m, depth_m, straight_height_m, entry_height_m, entry_depth_m
    )
    volume = _number(volume_ml, "volume_ml") * 1e-6
    if volume > total + 1e-15:
        raise ValueError("volume exceeds geometric receiver capacity")
    volume = min(volume, total)
    if volume <= straight_volume:
        return volume / area
    extra = volume - straight_volume
    if slope == 0:
        return straight + extra / area
    # Stable positive root of .5*width*slope*s^2 + area*s - extra=0.
    rise = 2 * extra / (area + sqrt(area * area + 2 * width * slope * extra))
    return min(straight + rise, straight + entry)


def height_to_volume_ml(
    height_m,
    width_m=0.04,
    depth_m=0.002,
    straight_height_m=0.08,
    entry_height_m=0.04,
    entry_depth_m=0.012,
):
    """Inverse mapping, integrating the exact piecewise cross-section."""
    width, depth, straight, entry, area, slope, straight_volume, total = _geometry(
        width_m, depth_m, straight_height_m, entry_height_m, entry_depth_m
    )
    height = _number(height_m, "height_m")
    if height > straight + entry + 1e-12:
        raise ValueError("height exceeds geometric receiver mouth")
    height = min(height, straight + entry)
    if height <= straight:
        return area * height * 1e6
    rise = height - straight
    return min(straight_volume + area * rise + 0.5 * width * slope * rise * rise, total) * 1e6


def liquid_entry_mesh_points(
    height_above_entry_m, width=0.04, depth=0.002, entry_height=0.04, entry_depth=0.012
):
    """Eight actual-meter vertices for liquid in the linearly flared entry.

    Bottom four corners are (-X,-Y),(+X,-Y),(+X,+Y),(-X,+Y), Z=0;
    upper four follow the same ordering at Z=height_above_entry_m. Place the
    mesh origin at the straight chamber's top, without additional Z scaling.
    At zero height its volume is zero; the caller should hide the mesh.

    Closed outward quad faces are (3,2,1,0),(4,5,6,7),(0,1,5,4),
    (1,2,6,5),(2,3,7,6),(3,0,4,7).
    """
    width = _number(width, "width", positive=True)
    depth = _number(depth, "depth", positive=True)
    entry_height = _number(entry_height, "entry_height", positive=True)
    entry_depth = _number(entry_depth, "entry_depth", positive=True)
    if entry_depth < depth:
        raise ValueError("entry_depth must be at least depth")
    height = _number(height_above_entry_m, "height_above_entry_m")
    if height > entry_height + 1e-12:
        raise ValueError("entry liquid height exceeds geometric receiver mouth")
    height = min(height, entry_height)
    top_depth = depth + (entry_depth - depth) * height / entry_height
    corners = ((-1, -1), (1, -1), (1, 1), (-1, 1))
    return tuple(
        (sx * layer_depth / 2, sy * width / 2, z)
        for z, layer_depth in ((0.0, depth), (height, top_depth))
        for sx, sy in corners
    )
