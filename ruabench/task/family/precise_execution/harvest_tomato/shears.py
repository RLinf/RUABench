"""Measured rigid-blade geometry and stem severance for the mounted ScissorBot head."""

from math import sqrt

import numpy as np
from scipy.spatial.transform import Rotation

from ruabench.env.robot.harvest_shears import MAX_ANGLE_RAD

PIVOT_M = 0.182
CUT_POINT_M = PIVOT_M + 0.035
STEM_RADIUS_M = 0.0016
# Fracture parameters for the simulated 3.2 mm pedicel.
SHEAR_LOAD_N = 0.5
SHEAR_DWELL_S = 0.015
_INV_EDGE_NORM = 1.0 / float(np.hypot(1.0, 0.112445))


def blade_angle(right):
    if "shears" in right:
        return right["shears"]["blade_angle_rad"]
    # Nominal input is used only for planning sweeps and historical trace playback.
    return MAX_ANGLE_RAD * np.clip(right["finger_gap"] / right["gripper_max_width_m"], 0.0, 1.0)


def nominal_blades(right, pivot_m=PIVOT_M):
    """Predict blade transforms for an explicitly planned wrist and actuator command."""
    rotation = Rotation.from_quat(np.roll(right["hand_quaternion"], -1))
    pivot = np.asarray(right["hand_position"]) + rotation.apply([pivot_m, 0.0, 0.0])
    angle = blade_angle(right)
    parts = {}
    for side, sign in (("left", 1), ("right", -1)):
        frame = rotation * Rotation.from_rotvec([0.0, 0.0, sign * angle / 2])
        parts[side] = {"position": pivot, "orientation_wxyz": np.roll(frame.as_quat(), 1)}
    return {
        "parts": parts,
        "left_blade": "left",
        "right_blade": "right",
        "blade_angle_rad": angle,
        "commanded_aperture_rad": angle,
    }


def blade_frames(shears):
    return tuple(shears["parts"][shears[key]] for key in ("left_blade", "right_blade"))


def precompute_blade_xforms(shears):
    parts = shears["parts"]
    out = []
    for key in ("left_blade", "right_blade"):
        body = parts[shears[key]]
        q = body["orientation_wxyz"]
        w, x, y, z = float(q[0]), float(q[1]), float(q[2]), float(q[3])
        n2 = w * w + x * x + y * y + z * z
        if abs(n2 - 1.0) > 1.0e-15 and n2 > 0.0:
            inv = 1.0 / sqrt(n2)
            w *= inv
            x *= inv
            y *= inv
            z *= inv
        bp = body["position"]
        xx, yy, zz = x * x, y * y, z * z
        xy, xz, yz = x * y, x * z, y * z
        wx, wy, wz = w * x, w * y, w * z
        out.append(
            (
                float(bp[0]),
                float(bp[1]),
                float(bp[2]),
                1.0 - 2.0 * (yy + zz),
                2.0 * (xy + wz),
                2.0 * (xz - wy),
                2.0 * (xy - wz),
                1.0 - 2.0 * (xx + zz),
                2.0 * (yz + wx),
                2.0 * (xz + wy),
                2.0 * (yz - wx),
                1.0 - 2.0 * (xx + yy),
            )
        )
    return (out[0], out[1])


def inner_edge_distance(point, side):
    # The two ScissorBot working edges are straight, from 21 to 74 mm along +X.
    return (0.112445 * point[0] - 0.00968163 - side * point[1]) * _INV_EDGE_NORM


def working_point(shears):
    parts = shears["parts"]
    ox = oy = oz = 0.0
    fx = fy = fz = 0.0
    for key in ("left_blade", "right_blade"):
        body = parts[shears[key]]
        bp = body["position"]
        ox += float(bp[0])
        oy += float(bp[1])
        oz += float(bp[2])
        q = body["orientation_wxyz"]
        w, x, y, z = float(q[0]), float(q[1]), float(q[2]), float(q[3])
        n2 = w * w + x * x + y * y + z * z
        if abs(n2 - 1.0) > 1.0e-15 and n2 > 0.0:
            inv = 1.0 / sqrt(n2)
            w *= inv
            x *= inv
            y *= inv
            z *= inv
        # First column of rotation matrix = R @ [1, 0, 0]
        fx += 1.0 - 2.0 * (y * y + z * z)
        fy += 2.0 * (x * y + w * z)
        fz += 2.0 * (x * z - w * y)
    scale = (CUT_POINT_M - PIVOT_M) / sqrt(fx * fx + fy * fy + fz * fz)
    return np.array(
        (0.5 * ox + scale * fx, 0.5 * oy + scale * fy, 0.5 * oz + scale * fz),
        dtype=float,
    )


class Scissors:
    """Track a particular stem entering the jaws before a closing sweep."""

    def __init__(self):
        self.armed = False
        self.previous_angle = None
        self.previous_command = None
        self.previous_edges = None
        self.armed_command = None
        self.armed_angle = None
        self.pressure_time = 0.0

    def sample(self, shears, stem_xyz, blocked=False, *, blade_loads_n=None, dt=0.0, _blades=None):
        sx, sy, sz = float(stem_xyz[0]), float(stem_xyz[1]), float(stem_xyz[2])
        if _blades is None:
            _blades = precompute_blade_xforms(shears)
        b0, b1 = _blades
        dx0, dy0, dz0 = sx - b0[0], sy - b0[1], sz - b0[2]
        dx1, dy1, dz1 = sx - b1[0], sy - b1[1], sz - b1[2]
        s0x = b0[3] * dx0 + b0[4] * dy0 + b0[5] * dz0
        s0y = b0[6] * dx0 + b0[7] * dy0 + b0[8] * dz0
        s0z = b0[9] * dx0 + b0[10] * dy0 + b0[11] * dz0
        s1x = b1[3] * dx1 + b1[4] * dy1 + b1[5] * dz1
        s1y = b1[6] * dx1 + b1[7] * dy1 + b1[8] * dz1
        s1z = b1[9] * dx1 + b1[10] * dy1 + b1[11] * dz1
        angle = shears["blade_angle_rad"]
        command = shears["commanded_aperture_rad"]
        # Each inner edge is straight between 21 and 74 mm from its own pivot.
        # Use both measured frames so unequal link motion or hinge play is observable.
        edges = (
            (0.112445 * s0x - 0.00968163 - s0y) * _INV_EDGE_NORM,
            (0.112445 * s1x - 0.00968163 + s1y) * _INV_EDGE_NORM,
        )
        axial = 0.5 * (s0x + s1x)
        offset = 0.5 * (s0y + s1y)
        z0 = abs(s0z)
        z1 = abs(s1z)
        plane = z0 if z0 >= z1 else z1
        in_slab = (
            not blocked and (0.015 <= s0x <= 0.082) and (0.015 <= s1x <= 0.082) and plane <= 0.012
        )
        pinched = blade_loads_n is not None and min(blade_loads_n) >= SHEAR_LOAD_N
        expanding = self.previous_angle is not None and angle > self.previous_angle + 0.002
        # Under opposing contact loads the two linkages can rebound briefly
        # during a held close command. Real reopening ends the armed stroke.
        release = expanding and (
            not pinched or command > self.previous_command + 1.0e-4 or command > angle + 1.0e-3
        )
        cut = False
        if not in_slab or release:
            self.armed = False
            self.armed_command = None
        if in_slab and min(edges) > STEM_RADIUS_M and not self.armed:
            self.armed = True
            self.armed_command = command
            self.armed_angle = angle
        active_close = (
            self.armed and command < self.armed_command - 1.0e-4 and command <= angle + 1.0e-3
        )
        if blade_loads_n is not None:
            # Solid colliders stop the blades at the surface. Require a measured
            # opposing load on this same pedicel and allow a 0.25 mm contact skin.
            loaded = (
                active_close
                and angle < self.armed_angle - 0.002
                and max(edges) <= STEM_RADIUS_M + 0.00025
                and pinched
            )
            self.pressure_time = self.pressure_time + dt if loaded else 0.0
            cut = self.pressure_time >= SHEAR_DWELL_S
        elif active_close and self.previous_angle is not None and angle < self.previous_angle:
            # Contact-free geometry replay measures a completed edge sweep.
            cut = max(self.previous_edges) > -STEM_RADIUS_M >= max(edges)
        if cut:
            self.armed = False
        self.previous_angle = angle
        self.previous_command = command
        self.previous_edges = edges
        return {
            "cut": cut,
            "blade_angle_rad": angle,
            "axial_m": axial,
            "offset_m": offset,
            "plane_error_m": plane,
            "edge_clearances_m": edges,
            "armed": self.armed,
            "blocked": bool(blocked),
            "blade_loads_n": blade_loads_n,
            "pressure_time_s": self.pressure_time,
        }
