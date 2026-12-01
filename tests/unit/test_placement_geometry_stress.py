"""Independent half-space oracle for height clipping and footprint geometry."""

from itertools import combinations
from math import cos, pi, sin

import numpy as np
import pytest

from rbench.task.shared.placement import (
    BOX_CORNERS,
    BOX_EDGES,
    Primitive,
    footprint_distance,
    vertical_slice,
)


def orientation(seed):
    rng = np.random.default_rng(seed)
    matrix, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    matrix[:, 0] *= np.linalg.det(matrix)
    return matrix


def plane_intersection_oracle(center, rotation, half, low, high):
    """Solve intersections of triples of bounding planes, never clip edges."""
    normals = [*rotation.T, *(-rotation.T)]
    limits = [*half, *half]
    if np.isfinite(high):
        normals.append(np.array([0, 0, 1]))
        limits.append(high - center[2])
    if np.isfinite(low):
        normals.append(np.array([0, 0, -1]))
        limits.append(center[2] - low)
    normals, limits = np.asarray(normals), np.asarray(limits)
    points = []
    for indices in combinations(range(len(limits)), 3):
        matrix = normals[list(indices)]
        if abs(np.linalg.det(matrix)) < 1e-10:
            continue
        point = np.linalg.solve(matrix, limits[list(indices)])
        if np.all(normals @ point <= limits + 1e-10):
            points.append(point + center)
    return np.asarray(points)


@pytest.mark.parametrize("seed", range(10))
@pytest.mark.parametrize("bounds", [(-0.03, 0.04), (0.01, 0.01), (0.03, 0.15), (1, 2)])
def test_rotated_box_slices_match_independent_halfspace_oracle(seed, bounds):
    center = np.array([0.03, -0.02, 0.01])
    half = np.array([0.025, 0.04, 0.05])
    rotation = orientation(seed)
    vertices = (BOX_CORNERS * half) @ rotation.T + center
    low, high = bounds
    expected = plane_intersection_oracle(center, rotation, half, low, high)
    actual = vertical_slice(vertices, BOX_EDGES, low, high)
    assert bool(len(actual)) == bool(len(expected))
    if len(actual):
        assert np.allclose(actual.min(axis=0), expected.min(axis=0), atol=1e-10)
        assert np.allclose(actual.max(axis=0), expected.max(axis=0), atol=1e-10)
        assert np.all(actual[:, 2] >= low - 1e-12)
        assert np.all(actual[:, 2] <= high + 1e-12)


@pytest.mark.parametrize("height", [-1, 0, 1])
def test_flat_box_cross_section_has_correct_convex_footprint(height):
    vertices = BOX_CORNERS.astype(float)
    clipped = vertical_slice(vertices, BOX_EDGES, height, height)
    assert footprint_distance([0, 0], clipped) == 0
    assert footprint_distance([2, 2], clipped) == pytest.approx(2**0.5)
    assert footprint_distance([1, 0], clipped) == 0


@pytest.mark.parametrize(
    "vertices,point,expected",
    [
        ([[1, 2, 0]], [4, 6], 5),
        ([[0, 0, 0], [1, 0, 0], [2, 0, 0]], [1, 2], 2),
        ([[0, 0, 0], [1, 0, 0], [2, 0, 0]], [3, 0], 1),
        ([[0, 0, 0], [2, 0, 0], [0, 2, 0]], [0.5, 0.5], 0),
        ([[0, 0, 0], [2, 0, 0], [0, 2, 0]], [2, 2], 2**0.5),
        ([[0, 0, 0], [2, 0, 0], [0, 2, 0]], [0, -1], 1),
    ],
)
def test_convex_footprint_distances_include_degenerate_hulls(vertices, point, expected):
    assert footprint_distance(point, vertices) == pytest.approx(expected)
    assert footprint_distance(point, list(reversed(vertices))) == pytest.approx(expected)
    assert footprint_distance(point, vertices + vertices) == pytest.approx(expected)


def test_empty_and_nonfinite_slice_cannot_create_footprint():
    assert np.isinf(footprint_distance([0, 0], np.empty((0, 3))))
    vertices = BOX_CORNERS.astype(float)
    vertices[0, 0] = float("nan")
    actual = vertical_slice(vertices, BOX_EDGES, -1, 1)
    assert not len(actual)


@pytest.mark.parametrize("angle", [0, 0.1, 0.77, pi / 2])
def test_cylinder_polyhedron_is_conservative_with_bounded_radial_error(angle):
    radius = 0.03
    r = np.array([[cos(angle), 0, sin(angle)], [0, 1, 0], [-sin(angle), 0, cos(angle)]])
    cylinder = Primitive(
        "cylinder", np.array([0.01, 0.02, 0.03]), np.array([radius, radius, 0.01]), r
    )
    vertices, edges = cylinder.polyhedron
    local = (vertices - cylinder.center) @ r
    assert np.max(np.abs(local[:, 2])) == pytest.approx(0.01)
    radial = np.linalg.norm(local[:, :2], axis=1)
    assert np.all(radial >= radius - 1e-12)
    assert np.max(radial) - radius < 3e-6
    # Every sampled true circle point lies inside the polygon cross section.
    for phase in np.linspace(0, 2 * pi, 129):
        assert footprint_distance([radius * cos(phase), radius * sin(phase)], local) == 0
    assert len(edges) == 768


def test_batched_compound_clipping_does_not_bridge_empty_gap_between_parts():
    from rbench.task.shared.placement import collision_geometry

    geometry = collision_geometry(
        {
            "parts": [
                {"shape": "box", "half_size": [0.5, 0.5, 0.5], "position": [0, 0, z]}
                for z in (-2, 2)
            ]
        }
    )
    vertices, edges = geometry.polyhedron
    assert len(vertices) == 16
    assert len(edges) == 24
    assert len(vertical_slice(vertices, edges, -0.1, 0.1)) == 0
