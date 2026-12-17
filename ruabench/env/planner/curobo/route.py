"""Small, bounded corner blends for collision-checked joint paths."""

from bisect import bisect_right
from math import dist, sqrt


def _lengths(path):
    lengths = [0.0]
    for start, end in zip(path, path[1:]):
        lengths.append(lengths[-1] + dist(start, end))
    return lengths


def _sample(path, lengths, where):
    if where <= 0:
        return path[0]
    if where >= lengths[-1]:
        return path[-1]
    i = bisect_right(lengths, where) - 1
    fraction = (where - lengths[i]) / (lengths[i + 1] - lengths[i])
    return tuple(a + fraction * (b - a) for a, b in zip(path[i], path[i + 1]))


def blend_and_retime(segments, *, radius_rad=0.025, speed_rad_s=0.85, acceleration_rad_s2=1.15):
    """Round interior joins, then accelerate once and brake once."""
    paths = []
    for segment in segments:
        path = [tuple(segment[0])]
        for point in segment[1:]:
            if dist(path[-1], point) > 1e-7:
                path.append(tuple(point))
        if len(path) > 1:
            paths.append(path)
    if not paths:
        raise ValueError("route contains no movement")
    for before, after in zip(paths, paths[1:]):
        if dist(before[-1], after[0]) > 1e-4:
            raise ValueError("planned route segments do not join")

    lengths = [_lengths(path) for path in paths]
    trims = [
        min(radius_rad, before[-1] / 3, after[-1] / 3)
        for before, after in zip(lengths, lengths[1:])
    ]
    result = []
    for i, (path, cumulative) in enumerate(zip(paths, lengths)):
        start = trims[i - 1] if i else 0.0
        end = cumulative[-1] - (trims[i] if i < len(trims) else 0.0)
        first = _sample(path, cumulative, start)
        last = _sample(path, cumulative, end)
        result.extend([first, *(p for p, s in zip(path, cumulative) if start < s < end), last])
        if i < len(trims):
            following = _sample(paths[i + 1], lengths[i + 1], trims[i])
            # Bounded quadratic in joint space. The backend checks this path
            # again with all obstacles and the measured held object.
            for j in range(1, 8):
                u = j / 8
                result.append(
                    tuple(
                        (1 - u) ** 2 * a + 2 * u * (1 - u) * b + u * u * c
                        for a, b, c in zip(last, path[-1], following)
                    )
                )
    if len(result) == 2:
        result.insert(1, tuple((a + b) / 2 for a, b in zip(*result)))
    travelled = _lengths(result)
    total = travelled[-1]
    velocities = [
        min(speed_rad_s, sqrt(2 * acceleration_rad_s2 * min(s, total - s))) for s in travelled
    ]
    times = [0.0]
    for i, (start, end) in enumerate(zip(travelled, travelled[1:])):
        delta = end - start
        times.append(
            times[-1] + max(0.001, 2 * delta / max(1e-6, velocities[i] + velocities[i + 1]))
        )
    return result, times, len(trims)
