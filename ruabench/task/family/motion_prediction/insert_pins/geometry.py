"""Independent geometry measurements for the prototype's two-pin fixture.

Rotations map local vectors to world vectors. These measurements do not prove
contact, release, prior two-arm grasping, or a sustained success interval.
"""

from dataclasses import asdict, dataclass
from math import acos, atan2, cos, hypot, pi, remainder, sin, sqrt


@dataclass(frozen=True)
class InsertionGeometry:
    pin_to_hole: tuple[int, int]
    hole_axis_error_m: tuple[float | None, float | None]
    hole_clearance_m: tuple[float | None, float | None]
    pin_base_clearance_m: tuple[float | None, float | None]
    pin_tip_clearance_m: tuple[float | None, float | None]
    two_pins_through: bool
    geometrically_seated: bool
    tilt_rad: float
    normal_alignment: float
    seat_gap_min_m: float
    seat_gap_max_m: float
    relative_position_m: tuple[float, float, float]
    relative_yaw_rad: float
    relative_linear_speed_m_s: float
    relative_angular_speed_rad_s: float

    def as_metrics(self):
        return asdict(self)


def _dot(a, b):
    return sum(x * y for x, y in zip(a, b))


def _sub(a, b):
    return tuple(x - y for x, y in zip(a, b))


def _in_frame(rotation, vector):
    return tuple(sum(rotation[i][j] * vector[i] for i in range(3)) for j in range(3))


def _cross(a, b):
    return (a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0])


def measure_insertion(
    plate, disk, *, geometric_tolerance_m=0.0001, seat_tolerance_m=0.001, tilt_tolerance_rad=0.035
):
    """Measure insertion using a cylinder enclosing each pin's shared shaft mesh.

    Dimensions match scripts/build_assets/rotating_insert.py: octagon apothem .010 m, pin radius .007 m,
    centers x=+/-.060 m, pin z=.012..037 m, and plate z=+/-.006 m.
    Clearances are signed: negative means interference or insufficient reach.
    A circumcylinder bounds each polygonal pin; passing is conservative. For a
    tilted pin its plane section is an ellipse, not a circle of unchanged radius.
    The plate is symmetric through its thickness; tilt measures plane alignment,
    while normal_alignment preserves the sign for an optional face-up rule.
    Velocity and position must refer to the same body origin (not mixed COM/link).
    """
    plate_rotation, disk_rotation = plate["rotation"], disk["rotation"]
    separation = _sub(plate["position"], disk["position"])
    relative_position = _in_frame(disk_rotation, separation)
    disk_axis = tuple(row[2] for row in disk_rotation)
    direction = _in_frame(plate_rotation, disk_axis)
    normal_alignment = max(-1.0, min(1.0, direction[2]))
    tilt = acos(abs(normal_alignment))
    half_x, half_y, half_z = plate["half_size"]
    gap_center = relative_position[2] - abs(direction[2]) * half_z - 0.012
    gap_spread = half_x * abs(direction[0]) + half_y * abs(direction[1])
    gap_min, gap_max = gap_center - gap_spread, gap_center + gap_spread

    # Pin axes, including their finite endpoints, expressed in the plate frame.
    origins = []
    for x in (-0.060, 0.060):
        origin_world = tuple(disk["position"][j] + disk_rotation[j][0] * x for j in range(3))
        origins.append(_in_frame(plate_rotation, _sub(origin_world, plate["position"])))

    pairs = []
    if abs(direction[2]) > 1e-8:
        face_normals = [(cos(k * pi / 4), sin(k * pi / 4)) for k in range(8)]
        # Extent along the pin axis of the ellipse cut by a plate-normal plane.
        axis_extent = 0.007 * hypot(direction[0], direction[1]) / abs(direction[2])
        for matching in ((0, 1), (1, 0)):
            errors, clearances, base_gaps, tip_gaps = [], [], [], []
            for origin, hole in zip(origins, matching):
                hole_x = (-0.060, 0.060)[hole]
                middle_t = -origin[2] / direction[2]
                middle = tuple(origin[j] + direction[j] * middle_t for j in (0, 1))
                errors.append(hypot(middle[0] - hole_x, middle[1]))
                surface_t = [
                    (-half_z - origin[2]) / direction[2],
                    (half_z - origin[2]) / direction[2],
                ]
                margins = []
                for t in surface_t:
                    center = (origin[0] + direction[0] * t - hole_x, origin[1] + direction[1] * t)
                    for normal in face_normals:
                        slope = _dot(normal, direction[:2]) / direction[2]
                        radius = 0.007 * sqrt(1 + slope * slope)
                        margins.append(0.010 - _dot(normal, center) - radius)
                clearances.append(min(margins))
                base_gaps.append(min(surface_t) - axis_extent - 0.012)
                tip_gaps.append(0.037 - max(surface_t) - axis_extent)
            passes = all(
                value >= -geometric_tolerance_m for value in clearances + base_gaps + tip_gaps
            )
            pairs.append(
                (
                    passes,
                    -sum(error * error for error in errors),
                    matching,
                    tuple(errors),
                    tuple(clearances),
                    tuple(base_gaps),
                    tuple(tip_gaps),
                )
            )
        through, _, matching, errors, clearances, base_gaps, tip_gaps = max(pairs)
    else:
        through, matching = False, (0, 1)
        errors = clearances = base_gaps = tip_gaps = (None, None)

    disk_omega = disk.get("angular_velocity")
    if disk_omega is None:
        disk_omega = tuple(disk["angular_velocity_rad_s"] * value for value in disk_axis)
    # Subtract the disk's velocity at the plate origin, including tangential motion.
    relative_velocity = _sub(
        _sub(plate["velocity"], disk["velocity"]), _cross(disk_omega, separation)
    )
    relative_omega = _sub(plate["angular_velocity"], disk_omega)
    plate_x_in_disk = _in_frame(disk_rotation, tuple(row[0] for row in plate_rotation))
    return InsertionGeometry(
        matching,
        errors,
        clearances,
        base_gaps,
        tip_gaps,
        through,
        through
        and tilt <= tilt_tolerance_rad
        and gap_min >= -seat_tolerance_m
        and gap_max <= seat_tolerance_m,
        tilt,
        normal_alignment,
        gap_min,
        gap_max,
        relative_position,
        remainder(atan2(plate_x_in_disk[1], plate_x_in_disk[0]), pi),
        sqrt(_dot(relative_velocity, relative_velocity)),
        sqrt(_dot(relative_omega, relative_omega)),
    )
