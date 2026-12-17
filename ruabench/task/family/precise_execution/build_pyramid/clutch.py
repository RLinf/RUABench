"""Compliant stud retention for open-shell LDraw bricks.

Rigid contact shapes bear compressive loads. This model adds the small elastic
shear and tensile retention of engaged studs, which rigid PhysX shapes alone
cannot reproduce. A bond can engage only at a seated, loaded stud alignment.
"""

from collections import defaultdict
from dataclasses import dataclass
from math import acos, atan2, cos, hypot, pi, sin, sqrt

from ruabench.core.types import Pose
from ruabench.env.scene.scene_types import BodyWrenchCommand
from ruabench.task.family.precise_execution.build_pyramid.dimensions import (
    BODY_HEIGHT_M,
    IMPORT_SCALE,
    MASS_SCALE,
    STUD_HEIGHT_M,
    STUD_PITCH_M,
)

# With four or fewer studs the block is still retained, but it pulls apart
# after a finite axial displacement.
# Per-stud insertion is measured against the nominal 1.6 mm stud.
PEG_RADIAL_TOLERANCE_M = 0.0030 * IMPORT_SCALE
MIN_INSERTION_M = 0.0048 * IMPORT_SCALE
MAX_INSERTION_M = 0.0064 * IMPORT_SCALE
ENGAGE_HEIGHT_M = 0.0008 * IMPORT_SCALE
ENGAGE_ANGLE_RAD = 0.069
ENGAGE_FORCE_N = 0.008 * MASS_SCALE
ENGAGE_DWELL_S = 0.035
PULL_OFF_M = 0.0026 * IMPORT_SCALE


@dataclass(frozen=True)
class StudConnection:
    lower: str
    upper: str
    rest: Pose
    studs: tuple

    @property
    def stud_count(self):
        return len(self.studs)

    @property
    def key(self):
        return f"{self.lower}/{self.upper}"


def brick_pose(entity):
    return Pose(tuple(entity["position"]), tuple(entity["orientation_wxyz"]))


def yaw(quaternion):
    w, x, y, z = quaternion
    return atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def stud_grid(name):
    columns = 2 if name.startswith("black") else 4
    return tuple(
        ((index - (columns - 1) / 2) * STUD_PITCH_M, y, 0.0)
        for index in range(columns)
        for y in (-STUD_PITCH_M / 2, STUD_PITCH_M / 2)
    )


def assembly_connections(sites):
    """Derive actual stud overlaps from the LDraw grid between adjacent courses."""
    poses = {name: Pose(site["position"], site["orientation_wxyz"]) for name, site in sites.items()}
    grids = {
        name: [(stud, pose.apply(stud)[:2]) for stud in stud_grid(name)]
        for name, pose in poses.items()
    }
    overlaps = []
    for lower, lower_pose in poses.items():
        for upper, upper_pose in poses.items():
            height = upper_pose.position_m[2] - lower_pose.position_m[2]
            if abs(height - BODY_HEIGHT_M) > 1e-5:
                continue
            studs = tuple(
                (lower_stud, upper_stud)
                for lower_stud, (x, y) in grids[lower]
                for upper_stud, (u, v) in grids[upper]
                if hypot(x - u, y - v) < 1e-5
            )
            if studs:
                overlaps.append(
                    StudConnection(lower, upper, upper_pose.relative_to(lower_pose), studs)
                )
    return tuple(overlaps)


def peg_measurements(pair, lower, upper):
    """Measure each projected stud centerline relative to its intended cavity."""
    into_upper = lower.relative_to(upper)
    half = BODY_HEIGHT_M / 2
    measurements = []
    for (x, y, _), (u, v, _) in pair.studs:
        base = into_upper.apply((x, y, half))
        tip = into_upper.apply((x, y, half + STUD_HEIGHT_M))
        offset = max(hypot(base[0] - u, base[1] - v), hypot(tip[0] - u, tip[1] - v))
        gap = -half - base[2]
        depth = tip[2] + half
        seated = (
            offset <= PEG_RADIAL_TOLERANCE_M
            and abs(gap) <= ENGAGE_HEIGHT_M
            and MIN_INSERTION_M <= depth <= MAX_INSERTION_M
        )
        measurements.append((offset, depth, gap, seated))
    return tuple(measurements)


def fitted_planar_pose(entities, pairs, nominal):
    """Fit the upper stud grid to measured lower stud centers as a rigid plate."""
    world, local = [], []
    heights = []
    for pair in pairs:
        lower = brick_pose(entities[pair.lower])
        heights.append(lower.compose(pair.rest).position_m[2])
        for lower_stud, upper_stud in pair.studs:
            world.append(lower.apply((*lower_stud[:2], BODY_HEIGHT_M / 2))[:2])
            local.append(upper_stud[:2])
    count = len(local)
    a, b = (sum(values) / count for values in zip(*local))
    x, y = (sum(values) / count for values in zip(*world))
    cross = dot = 0.0
    for (u, v), (p, q) in zip(local, world):
        cross += (u - a) * (q - y) - (v - b) * (p - x)
        dot += (u - a) * (p - x) + (v - b) * (q - y)
    theta = (
        atan2(cross, dot)
        if count > 1 and abs(cross) + abs(dot) > 1e-12
        else yaw(nominal.orientation_wxyz)
    )
    best = None
    for step in (-2, -1, 0, 1, 2):
        heading = theta + step * 0.012
        c, s = cos(heading), sin(heading)
        offsets = [(p - c * u + s * v, q - s * u - c * v) for (u, v), (p, q) in zip(local, world)]
        tx, ty = ((max(values) + min(values)) / 2.0 for values in zip(*offsets))
        error = max(hypot(p - tx, q - ty) for p, q in offsets)
        error += 0.12 * hypot(tx - nominal.position_m[0], ty - nominal.position_m[1])
        if best is None or error < best[0]:
            best = (error, tx, ty, heading)
    _, tx, ty, heading = best
    return Pose(
        (tx, ty, sum(heights) / len(heights)),
        (cos(heading / 2), 0.0, 0.0, sin(heading / 2)),
    )


class StudClutch:
    def __init__(self, connections, *, guide_target=None):
        self.connections = tuple(connections)
        self.guide_target = guide_target
        by_upper = defaultdict(list)
        for connection in self.connections:
            by_upper[connection.upper].append(connection)
        self.by_upper = dict(by_upper)
        self.loaded_since = {}
        self.last_support_s = {}
        self.engaged = {}
        self.peak_tension_n = {}

    def measure(self, entities):
        poses = {
            name: brick_pose(entity)
            for name, entity in entities.items()
            if name in self.by_upper or any(pair.lower == name for pair in self.connections)
        }
        return {
            pair.key: peg_measurements(pair, poses[pair.lower], poses[pair.upper])
            for pair in self.connections
        }

    def step(self, entities, now, *, fixture_wrenches=()):
        forces = defaultdict(lambda: [0.0, 0.0, 0.0])
        moments = defaultdict(lambda: [0.0, 0.0, 0.0])
        for wrench in fixture_wrenches:
            forces[wrench.entity_id] = list(wrench.force_n)
            moments[wrench.entity_id] = list(wrench.torque_nm)
        seated_groups = {}
        for pair in self.connections:
            lower, upper = entities[pair.lower], entities[pair.upper]
            gap = upper["position"][2] - lower["position"][2] - BODY_HEIGHT_M
            key = pair.key
            if (upper.get("support_contact_n") or {}).get(pair.lower, 0.0) >= ENGAGE_FORCE_N:
                self.last_support_s[key] = now
            if abs(gap) > 0.008 * IMPORT_SCALE:
                self.engaged.pop(key, None)
                self.loaded_since.pop(key, None)
                continue
            lower_pose = brick_pose(lower)
            target = lower_pose.compose(self.engaged.get(key, pair.rest))
            dx, dy, dz = (target.position_m[i] - upper["position"][i] for i in range(3))
            radial = hypot(dx, dy)
            angle = 2 * acos(
                min(
                    1.0,
                    abs(
                        sum(
                            a * b
                            for a, b in zip(target.orientation_wxyz, upper["orientation_wxyz"])
                        )
                    ),
                )
            )
            twist = (yaw(target.orientation_wxyz) - yaw(upper["orientation_wxyz"]) + pi) % (
                2 * pi
            ) - pi
            if key in self.engaged:
                if -dz > PULL_OFF_M or radial > 0.006 * IMPORT_SCALE or angle > 0.12:
                    self.engaged.pop(key)
                    self.loaded_since.pop(key, None)
                    continue
            else:
                if pair.upper not in seated_groups:
                    upper_pose = brick_pose(upper)
                    supports = self.by_upper[pair.upper]
                    loads = tuple(
                        now - self.last_support_s.get(candidate.key, float("-inf")) <= 0.15
                        for candidate in supports
                    )
                    # A bonded course can share load between its contacts.
                    # Independent foundation bricks each need a load witness.
                    bonded_course = all(
                        self.by_upper.get(candidate.lower)
                        and all(
                            lower_pair.key in self.engaged
                            for lower_pair in self.by_upper[candidate.lower]
                        )
                        for candidate in supports
                    )
                    loaded = all(loads) or (bonded_course and any(loads))
                    seated_groups[pair.upper] = loaded and all(
                        all(
                            row[3]
                            for row in peg_measurements(
                                candidate, brick_pose(entities[candidate.lower]), upper_pose
                            )
                        )
                        for candidate in supports
                    )
                seated = seated_groups[pair.upper] and angle <= ENGAGE_ANGLE_RAD
                if not seated:
                    self.loaded_since.pop(key, None)
                    continue
                since = self.loaded_since.setdefault(key, now)
                if now - since < ENGAGE_DWELL_S:
                    continue
                # Seat at the measured inserted pose. Clutch forces resist
                # movement from that pose instead of pulling a seated course
                # sideways to match the design drawing.
                self.engaged[key] = brick_pose(upper).relative_to(lower_pose)
                dx = dy = dz = radial = twist = 0.0

            relative_velocity = tuple(upper["velocity"][i] - lower["velocity"][i] for i in range(3))
            stiffness = (400.0 + 85.0 * pair.stud_count) * MASS_SCALE / IMPORT_SCALE
            damping = 1.1 * MASS_SCALE / sqrt(IMPORT_SCALE)
            shear = min(1.0, 1.5 * MASS_SCALE / max(1e-9, stiffness * radial))
            pull = max(
                0.0, stiffness * (-dz - 0.00015 * IMPORT_SCALE) + damping * relative_velocity[2]
            )
            pull = min(pull, stiffness * (PULL_OFF_M - 0.00015 * IMPORT_SCALE))
            self.peak_tension_n[key] = max(pull, self.peak_tension_n.get(key, 0.0))
            force = (
                shear * (stiffness * dx - damping * relative_velocity[0]),
                shear * (stiffness * dy - damping * relative_velocity[1]),
                -pull,
            )
            twist_moment = max(-0.018, min(0.018, 0.32 * twist)) * MASS_SCALE * IMPORT_SCALE
            moments[pair.upper][2] += twist_moment
            moments[pair.lower][2] -= twist_moment
            for index, value in enumerate(force):
                forces[pair.upper][index] += value
                forces[pair.lower][index] -= value
        self._guide_entries(entities, forces, moments)
        return tuple(
            BodyWrenchCommand(name, tuple(force), tuple(moments[name]))
            for name, force in forces.items()
        )

    def _guide_entries(self, entities, forces, moments):
        """Approximate the lateral reaction of stud lead-ins under measured load."""
        for name, pairs in self.by_upper.items():
            upper = entities[name]
            if upper.get("grasped") or all(pair.key in self.engaged for pair in pairs):
                continue
            position = upper["position"]
            supported = upper.get("support_contact_n") or {}
            loaded = [
                pair for pair in pairs if supported.get(pair.lower, 0.0) >= 0.025 * MASS_SCALE
            ]
            if not loaded:
                continue
            relative_height = (
                position[2]
                - max(entities[pair.lower]["position"][2] for pair in loaded)
                - BODY_HEIGHT_M
            )
            # A corner can touch the lead-in while the center is still higher.
            corner_rise = 0.016 * hypot(upper["rotation"][0][2], upper["rotation"][1][2])
            if not -0.0005 * IMPORT_SCALE <= relative_height <= 0.007 * IMPORT_SCALE + corner_rise:
                continue
            target = fitted_planar_pose(entities, pairs, brick_pose(upper))
            guide_position = (
                self.guide_target(entities, name, target)
                if self.guide_target
                else target.position_m
            )
            dx, dy = (guide_position[i] - position[i] for i in range(2))
            radial = hypot(dx, dy)
            if radial >= 0.009 * IMPORT_SCALE:
                continue
            twist = (yaw(target.orientation_wxyz) - yaw(upper["orientation_wxyz"]) + pi) % (
                2 * pi
            ) - pi
            if abs(twist) >= 0.20:
                continue
            # React against the surfaces that actually carry the compressive load.
            total = sum(supported[pair.lower] for pair in loaded)
            gain = min(440.0 * MASS_SCALE / IMPORT_SCALE, 0.86 * MASS_SCALE / max(radial, 1e-9))
            reaction = (
                gain * dx - 1.5 * MASS_SCALE / sqrt(IMPORT_SCALE) * upper["velocity"][0],
                gain * dy - 1.5 * MASS_SCALE / sqrt(IMPORT_SCALE) * upper["velocity"][1],
            )
            w, x, y, z = upper["orientation_wxyz"]
            up_x, up_y = 2 * (w * y + x * z), 2 * (y * z - w * x)
            alignment = tuple(
                max(-0.042, min(0.042, m)) * MASS_SCALE * IMPORT_SCALE
                for m in (
                    0.30 * up_y,
                    -0.30 * up_x,
                    0.92 * twist - 0.0075 * upper["angular_velocity"][2],
                )
            )
            for i, value in enumerate(reaction):
                forces[name][i] += value
                for pair in loaded:
                    forces[pair.lower][i] -= value * supported[pair.lower] / total
            for i, value in enumerate(alignment):
                moments[name][i] += value
                for pair in loaded:
                    moments[pair.lower][i] -= value * supported[pair.lower] / total
