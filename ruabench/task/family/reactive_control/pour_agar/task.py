"""DX-PETRI-01: Bimanual Aseptic Agar Plate Pouring Before Solidification.

Left Sharpa Wave01 hand pinches the thickened frosted rim of each petri lid and hinges it
on the far rim to crack ONLY one corner (~28-35 deg clamshell wedge) shielding the dish,
while the Right Sharpa Wave01 hand grasps the warm borosilicate Erlenmeyer conical flask with
a graded 5-finger conical wrap and brings the plain symmetric circular glass rim LOW into the
open corner wedge (below the raised lid edge) to pour molten amber agar cleanly into all 3
dishes with zero lid occlusion before the agar cools via 1st-order Newton cooling to the 45.0 C
gelation threshold.
"""

from __future__ import annotations

from copy import deepcopy
from dataclasses import replace
from math import acos, degrees, exp, hypot, isfinite, pi, sqrt

from ruabench.core.geom import xy_distance
from ruabench.core.language import instruction_template
from ruabench.env.scene.scene_types import VisualCommand, configured_entities
from ruabench.task.base import BaseTask, TaskResult, TaskStatus
from ruabench.task.family.reactive_control.pour_agar.visuals import petri_visual_commands
from ruabench.task.shared.domain.dexterous import sample_xy_jitter
from ruabench.task.shared.liquids import cylindrical_retained_capacity_ml, ray_enters_cylinder
from ruabench.task.shared.scoring import measured_progress
from ruabench.task.shared.scoring.score_window import ScoreWindow
from ruabench.task.shared.substep_guards import check_substep_min_z

__all__ = [
    "AgarPetriModel",
    "DexterousPetriTask",
    "axisymmetric_rim_spout_world",
    "segment_hits_lid",
]

_SEVEN_SEG = (
    "abcdef",  # 0
    "bc",  # 1
    "abdeg",  # 2
    "abcdg",  # 3
    "bcfg",  # 4
    "acdfg",  # 5
    "acdefg",  # 6
    "abc",  # 7
    "abcdefg",  # 8
    "abcdfg",  # 9
)


def _quat_to_rot(q_wxyz) -> list[list[float]]:
    w, x, y, z = (float(q_wxyz[0]), float(q_wxyz[1]), float(q_wxyz[2]), float(q_wxyz[3]))
    n = sqrt(w * w + x * x + y * y + z * z)
    if n < 1e-12:
        return [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
    w, x, y, z = w / n, x / n, y / n, z / n
    return [
        [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - w * z), 2.0 * (x * z + w * y)],
        [2.0 * (x * y + w * z), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - w * x)],
        [2.0 * (x * z - w * y), 2.0 * (y * z + w * x), 1.0 - 2.0 * (x * x + y * y)],
    ]


def _apply_pose(pos, rot, local_pt) -> tuple[float, float, float]:
    return (
        float(pos[0]) + rot[0][0] * local_pt[0] + rot[0][1] * local_pt[1] + rot[0][2] * local_pt[2],
        float(pos[1]) + rot[1][0] * local_pt[0] + rot[1][1] * local_pt[1] + rot[1][2] * local_pt[2],
        float(pos[2]) + rot[2][0] * local_pt[0] + rot[2][1] * local_pt[1] + rot[2][2] * local_pt[2],
    )


def _to_local(pos, rot, world_pt) -> tuple[float, float, float]:
    dx = float(world_pt[0]) - float(pos[0])
    dy = float(world_pt[1]) - float(pos[1])
    dz = float(world_pt[2]) - float(pos[2])
    return (
        rot[0][0] * dx + rot[1][0] * dy + rot[2][0] * dz,
        rot[0][1] * dx + rot[1][1] * dy + rot[2][1] * dz,
        rot[0][2] * dx + rot[1][2] * dy + rot[2][2] * dz,
    )


def _tilt_deg_from_rot(rot) -> float:
    cos_a = max(-1.0, min(1.0, float(rot[2][2])))
    return degrees(acos(cos_a))


def axisymmetric_rim_spout_world(
    bottle_pos,
    bottle_rot,
    spout_local_m: tuple[float, float, float],
) -> tuple[float, float, float]:
    """Compute lowest point on the axisymmetric circular flask rim along the actual tilt direction.

    Invariant to rotation of the bottle around its own local Z symmetry axis.
    Falls back to ``_apply_pose`` when the bottle is upright (zero tilt direction).
    """
    sx, sy, sz = float(spout_local_m[0]), float(spout_local_m[1]), float(spout_local_m[2])
    rim_r = xy_distance((sx, sy), (0.0, 0.0)) if isfinite(sx) and isfinite(sy) else hypot(sx, sy)
    ux, uy, uz = float(bottle_rot[0][2]), float(bottle_rot[1][2]), float(bottle_rot[2][2])
    # Projection of world -Z = (0, 0, -1) onto the plane orthogonal to bottle axis u
    wx = uz * ux
    wy = uz * uy
    wz = uz * uz - 1.0
    w_norm = sqrt(wx * wx + wy * wy + wz * wz)
    if w_norm < 1e-6 or rim_r <= 0.0:
        return _apply_pose(bottle_pos, bottle_rot, (sx, sy, sz))
    inv_w = rim_r / w_norm
    return (
        float(bottle_pos[0]) + ux * sz + wx * inv_w,
        float(bottle_pos[1]) + uy * sz + wy * inv_w,
        float(bottle_pos[2]) + uz * sz + wz * inv_w,
    )


def _slab_interval(a_val: float, d_val: float, lo: float, hi: float) -> tuple[float, float] | None:
    if abs(d_val) < 1e-12:
        return (0.0, 1.0) if lo <= a_val <= hi else None
    t0 = (lo - a_val) / d_val
    t1 = (hi - a_val) / d_val
    if t0 > t1:
        t0, t1 = t1, t0
    t0 = max(0.0, t0)
    t1 = min(1.0, t1)
    return (t0, t1) if t0 <= t1 + 1e-12 else None


def _disk_interval(
    ax: float, ay: float, dx: float, dy: float, radius: float
) -> tuple[float, float] | None:
    r2 = radius * radius
    A = dx * dx + dy * dy
    B = 2.0 * (ax * dx + ay * dy)
    C = ax * ax + ay * ay - r2
    if A < 1e-14:
        return (0.0, 1.0) if C <= 0.0 else None
    disc = B * B - 4.0 * A * C
    if disc < 0.0:
        return None
    sq = sqrt(disc)
    t0 = max(0.0, (-B - sq) / (2.0 * A))
    t1 = min(1.0, (-B + sq) / (2.0 * A))
    return (t0, t1) if t0 <= t1 + 1e-12 else None


def segment_hits_lid(
    stream_start: tuple[float, float, float],
    stream_end: tuple[float, float, float],
    lid_pos: tuple[float, float, float],
    lid_rot: list[list[float]],
    lid_radius: float,
    lid_skirt_h: float,
    *,
    margin: float = 0.002,
    roof_z_lo: float = -0.0020,
    roof_z_hi: float = 0.0025,
    rim_z_hi: float = 0.0108,
    skirt_thickness: float = 0.006,
) -> tuple[bool, tuple[float, float, float] | None]:
    """Exact 3D segment-vs-solid-lid occlusion test in the lid's local frame.

    Tests intersection of the pouring stream segment [stream_start, stream_end] against:
      1. The solid top glass disc: r <= lid_radius + margin, z_local in [roof_z_lo, roof_z_hi].
      2. The cylindrical skirt & ergonomic rim wall:
         (lid_radius - skirt_thickness) <= r <= (lid_radius + margin),
         z_local in [-lid_skirt_h - 0.001, rim_z_hi].
      3. Spout start trapped inside the lid top/rim solid volume (r <= lid_radius + margin,
         z_local in [roof_z_lo, rim_z_hi]).

    Returns (True, earliest_hit_world_xyz) on intersection, or (False, None) if 100% clear.
    """
    a = _to_local(lid_pos, lid_rot, stream_start)
    b = _to_local(lid_pos, lid_rot, stream_end)
    d = (b[0] - a[0], b[1] - a[1], b[2] - a[2])

    r_outer = float(lid_radius) + float(margin)
    r_inner = max(0.0, float(lid_radius) - float(skirt_thickness))
    z_skirt_lo = -float(lid_skirt_h) - 0.0010

    t_hits: list[float] = []

    # Check 3: stream_start inside the lid top glass / upper rim cavity
    ra2 = a[0] * a[0] + a[1] * a[1]
    if ra2 <= r_outer * r_outer and roof_z_lo <= a[2] <= rim_z_hi:
        t_hits.append(0.0)

    # Check 1: solid top glass disc slab
    tz_roof = _slab_interval(a[2], d[2], roof_z_lo, roof_z_hi)
    tr_outer = _disk_interval(a[0], a[1], d[0], d[1], r_outer)
    if tz_roof is not None and tr_outer is not None:
        t0 = max(tz_roof[0], tr_outer[0])
        t1 = min(tz_roof[1], tr_outer[1])
        if t0 <= t1 + 1e-12:
            t_hits.append(max(0.0, min(1.0, t0)))

    # Check 2: hollow cylindrical skirt & ergonomic rim wall
    tz_skirt = _slab_interval(a[2], d[2], z_skirt_lo, rim_z_hi)
    if tz_skirt is not None and tr_outer is not None:
        ta = max(tz_skirt[0], tr_outer[0])
        tb = min(tz_skirt[1], tr_outer[1])
        if ta <= tb + 1e-12:
            A = d[0] * d[0] + d[1] * d[1]
            B = 2.0 * (a[0] * d[0] + a[1] * d[1])
            C_in = a[0] * a[0] + a[1] * a[1] - r_inner * r_inner
            if A < 1e-14:
                if C_in >= 0.0:
                    t_hits.append(max(0.0, min(1.0, ta)))
            else:
                disc_in = B * B - 4.0 * A * C_in
                if disc_in <= 0.0:
                    # Never strictly inside r_inner -> entire [ta, tb] is in skirt wall
                    t_hits.append(max(0.0, min(1.0, ta)))
                else:
                    sq = sqrt(disc_in)
                    u0 = (-B - sq) / (2.0 * A)
                    u1 = (-B + sq) / (2.0 * A)
                    # Strictly inside hollow core only on open interval (u0, u1)
                    if ta <= u0 + 1e-12:
                        t_hits.append(max(0.0, min(1.0, ta)))
                    elif u1 <= tb + 1e-12:
                        t_hits.append(max(0.0, min(1.0, max(ta, u1))))

    if not t_hits:
        return False, None

    t_best = min(t_hits)
    hit_world = (
        float(stream_start[0]) + t_best * (float(stream_end[0]) - float(stream_start[0])),
        float(stream_start[1]) + t_best * (float(stream_end[1]) - float(stream_start[1])),
        float(stream_start[2]) + t_best * (float(stream_end[2]) - float(stream_start[2])),
    )
    return True, hit_world


def _arm_hand_force_n(state: dict, entity_id: str, arm_id: str) -> float:
    ent = state["entities"].get(entity_id, {})
    per_arm = ent.get("arm_contact_force_n") or {}
    row = per_arm.get(arm_id)
    if row is None:
        row = (state.get("arm_contacts") or {}).get(arm_id, {}).get(entity_id)
    if row is None:
        return 0.0
    val = float(
        row.get(
            "hand_total_n",
            float(row.get("left_finger_n", 0.0) or 0.0)
            + float(row.get("right_finger_n", 0.0) or 0.0),
        )
    )
    return val if isfinite(val) and val > 0.0 else 0.0


def _arm_active_fingers(state: dict, entity_id: str, arm_id: str) -> int:
    ent = state["entities"].get(entity_id, {})
    per_arm = ent.get("arm_contact_force_n") or {}
    row = per_arm.get(arm_id)
    if row is None:
        row = (state.get("arm_contacts") or {}).get(arm_id, {}).get(entity_id)
    if row is None:
        return 0
    return int(row.get("active_finger_count", 0) or 0)


def _entity_robot_contact_n(state: dict, entity_id: str) -> float:
    ent = state["entities"].get(entity_id, {})
    peak = 0.0
    # The rigid body's net force includes support from the coaster or dish, even in per-arm rows.
    robot_channels = ("left_finger_n", "right_finger_n", "hand_total_n", "robot_n")
    cf = ent.get("contact_force_n") or {}
    for key in robot_channels:
        val = float(cf.get(key, 0.0) or 0.0)
        if isfinite(val) and val > peak:
            peak = val
    for row in (ent.get("arm_contact_force_n") or {}).values():
        for key in robot_channels:
            val = float(row.get(key, 0.0) or 0.0)
            if isfinite(val) and val > peak:
                peak = val
    for arm_map in (state.get("arm_contacts") or {}).values():
        row = arm_map.get(entity_id)
        if row:
            for key in robot_channels:
                val = float(row.get(key, 0.0) or 0.0)
                if isfinite(val) and val > peak:
                    peak = val
    return peak


class AgarPetriModel:
    """Pure-Python 1st-order agar cooling ODE, 3D ray-vs-lid pouring physics, and strict clamshell aseptic model."""

    def __init__(
        self,
        *,
        num_dishes: int = 3,
        initial_temp_c: float = 63.0,
        ambient_temp_c: float = 22.0,
        gelation_temp_c: float = 45.0,
        cooling_rate_s: float = 0.0205,
        bottle_initial_ml: float = 78.0,
        bottle_inner_radius_m: float = 0.0255,
        bottle_inner_height_m: float = 0.098,
        pour_rate_tau_s: float = 0.55,
        max_pour_rate_ml_s: float = 20.0,
        dish_inner_radius_m: float = 0.0390,
        dish_floor_z_local_m: float = 0.0046,
        dish_rim_z_local_m: float = 0.0190,
        target_volume_min_ml: float = 18.0,
        target_volume_max_ml: float = 28.0,
        max_spill_ml: float = 3.5,
        lid_radius_m: float = 0.0470,
        lid_skirt_height_m: float = 0.0055,
        lid_closed_z_m: float = 0.8205,
        lid_closed_max_tilt_deg: float = 6.0,
        lid_closed_max_dz_m: float = 0.008,
        lid_closed_max_dxy_m: float = 0.015,
        slit_min_tilt_deg: float = 18.0,
        slit_max_tilt_deg: float = 52.0,
        slit_min_dz_m: float = 0.010,
        slit_max_dz_m: float = 0.042,
        slit_max_dxy_m: float = 0.030,
        slit_max_hinge_dz_m: float = 0.016,
        slit_min_spout_dot: float = 0.30,
        removal_max_tilt_deg: float = 65.0,
        removal_max_dz_m: float = 0.060,
        removal_max_dxy_m: float = 0.052,
        removal_max_hinge_dz_m: float = 0.030,
        max_post_fill_open_s: float = 3.5,
        bottle_drop_z_m: float = 0.72,
        lid_drop_z_m: float = 0.72,
    ):
        if num_dishes < 1:
            raise ValueError("num_dishes must be >= 1")
        if cooling_rate_s <= 0 or not isfinite(cooling_rate_s):
            raise ValueError("cooling_rate_s must be positive")
        self.num_dishes = num_dishes
        self.initial_temp_c = float(initial_temp_c)
        self.ambient_temp_c = float(ambient_temp_c)
        self.gelation_temp_c = float(gelation_temp_c)
        self.cooling_rate_s = float(cooling_rate_s)
        self.bottle_initial_ml = float(bottle_initial_ml)
        self.bottle_inner_radius_m = float(bottle_inner_radius_m)
        self.bottle_inner_height_m = float(bottle_inner_height_m)
        self.pour_rate_tau_s = float(pour_rate_tau_s)
        self.max_pour_rate_ml_s = float(max_pour_rate_ml_s)
        self.dish_inner_radius_m = float(dish_inner_radius_m)
        self.dish_floor_z_local_m = float(dish_floor_z_local_m)
        self.dish_rim_z_local_m = float(dish_rim_z_local_m)
        self.target_volume_min_ml = float(target_volume_min_ml)
        self.target_volume_max_ml = float(target_volume_max_ml)
        self.max_spill_ml = float(max_spill_ml)
        self.lid_radius_m = float(lid_radius_m)
        self.lid_skirt_height_m = float(lid_skirt_height_m)
        self.lid_closed_z_m = float(lid_closed_z_m)
        self.lid_closed_max_tilt_deg = float(lid_closed_max_tilt_deg)
        self.lid_closed_max_dz_m = float(lid_closed_max_dz_m)
        self.lid_closed_max_dxy_m = float(lid_closed_max_dxy_m)
        self.slit_min_tilt_deg = float(slit_min_tilt_deg)
        self.slit_max_tilt_deg = float(slit_max_tilt_deg)
        self.slit_min_dz_m = float(slit_min_dz_m)
        self.slit_max_dz_m = float(slit_max_dz_m)
        self.slit_max_dxy_m = float(slit_max_dxy_m)
        self.slit_max_hinge_dz_m = float(slit_max_hinge_dz_m)
        self.slit_min_spout_dot = float(slit_min_spout_dot)
        self.removal_max_tilt_deg = float(removal_max_tilt_deg)
        self.removal_max_dz_m = float(removal_max_dz_m)
        self.removal_max_dxy_m = float(removal_max_dxy_m)
        self.removal_max_hinge_dz_m = float(removal_max_hinge_dz_m)
        self.max_post_fill_open_s = float(max_post_fill_open_s)
        self.bottle_drop_z_m = float(bottle_drop_z_m)
        self.lid_drop_z_m = float(lid_drop_z_m)
        self.reset()

    def reset(self) -> None:
        self.time_s = 0.0
        self.agar_temp_c = self.initial_temp_c
        self.solidified = False
        self.sealed_before_gelation = False
        self.bottle_volume_ml = self.bottle_initial_ml
        self.dish_volumes_ml = [0.0] * self.num_dishes
        self.dish_filled = [False] * self.num_dishes
        self.dish_ever_slit_poured = [False] * self.num_dishes
        self.post_fill_open_s = [0.0] * self.num_dishes
        self.removal_over_s = [0.0] * self.num_dishes
        self.lid_tilts_deg = [0.0] * self.num_dishes
        self.lid_dz_m = [0.0] * self.num_dishes
        self.lid_dxy_m = [0.0] * self.num_dishes
        self.lid_min_rim_z_m = [self.lid_closed_z_m] * self.num_dishes
        self.lid_hinge_clearance_m = [0.0] * self.num_dishes
        self.lid_slit_spout_dot = [0.0] * self.num_dishes
        self.lid_closed = [True] * self.num_dishes
        self.lid_open_slit = [False] * self.num_dishes
        self.bottle_tilt_deg = 0.0
        self.flow_ml_s = 0.0
        self.active_pour_dish: int | None = None
        self.stream_start = (0.0, 0.0, 0.9)
        self.stream_end = (0.0, 0.0, 0.8)
        self.last_lid_blocked = False
        self.lid_blocked_ml = 0.0
        self.spill_ml = 0.0
        self.spill_xy = (0.0, 0.0)
        self.spill_xyz = (0.0, 0.0, 0.8008)
        self.total_out_ml = 0.0
        self.aseptic_violation = ""
        self.failure = ""

    def dish_liquid_depth_m(self, dish_idx: int) -> float:
        area_m2 = pi * (self.dish_inner_radius_m**2)
        return max(0.0, self.dish_volumes_ml[dish_idx] * 1e-6 / area_m2)

    def advance(self, dt: float, sample: dict) -> None:
        if not isfinite(dt) or dt <= 0:
            raise ValueError("dt must be positive")
        if self.failure:
            self.flow_ml_s = 0.0
            return

        self.time_s += dt

        # 1. 1st-order Newton cooling ODE for agar in bottle
        self.agar_temp_c = self.ambient_temp_c + (self.agar_temp_c - self.ambient_temp_c) * exp(
            -self.cooling_rate_s * dt
        )
        if self.agar_temp_c <= self.gelation_temp_c:
            self.solidified = True

        bottle = sample["bottle"]
        spout = tuple(float(v) for v in bottle["spout"])
        bpos = tuple(float(v) for v in bottle["position"])

        # 2. Evaluate strict clamshell corner-crack aseptic geometry for every lid
        dishes = sample["dishes"]
        lids = sample["lids"]
        for i in range(self.num_dishes):
            dp = dishes[i]["position"]
            lp = lids[i]["position"]
            lrot = lids[i]["rotation"]
            cos_t = max(-1.0, min(1.0, float(lrot[2][2])))
            sin_t = sqrt(max(0.0, 1.0 - cos_t * cos_t))
            tilt = degrees(acos(cos_t))
            dz = float(lp[2]) - self.lid_closed_z_m
            dxy = hypot(float(lp[0]) - float(dp[0]), float(lp[1]) - float(dp[1]))

            # Exact lowest point on the 3D tilted lid rim circle (R = lid_radius_m)
            dish_rim_z = float(dp[2]) + self.dish_rim_z_local_m
            z_lid_min_rim = float(lp[2]) - self.lid_radius_m * sin_t
            hinge_clearance = z_lid_min_rim - dish_rim_z

            # Raised edge direction (opposite horizontal component of lid_up) vs spout direction from dish
            ux, uy = float(lrot[0][2]), float(lrot[1][2])
            u_norm = hypot(ux, uy)
            ref_x, ref_y = spout[0] - float(dp[0]), spout[1] - float(dp[1])
            ref_norm = hypot(ref_x, ref_y)
            if ref_norm < 0.003:
                ref_x, ref_y = bpos[0] - float(dp[0]), bpos[1] - float(dp[1])
                ref_norm = hypot(ref_x, ref_y)
            if u_norm > 1e-6 and ref_norm > 1e-6:
                raised_x, raised_y = -ux / u_norm, -uy / u_norm
                slit_dot = raised_x * (ref_x / ref_norm) + raised_y * (ref_y / ref_norm)
            else:
                slit_dot = 0.0

            self.lid_tilts_deg[i] = tilt
            self.lid_dz_m[i] = dz
            self.lid_dxy_m[i] = dxy
            self.lid_min_rim_z_m[i] = z_lid_min_rim
            self.lid_hinge_clearance_m[i] = hinge_clearance
            self.lid_slit_spout_dot[i] = slit_dot

            if float(lp[2]) < self.lid_drop_z_m:
                self.aseptic_violation = f"lid_{i}_dropped"
                self.failure = "aseptic_lid_removed"
                self.flow_ml_s = 0.0
                return

            if (
                dxy > self.removal_max_dxy_m
                or dz > self.removal_max_dz_m
                or tilt > self.removal_max_tilt_deg
            ):
                self.removal_over_s[i] += dt
                if self.removal_over_s[i] >= 0.5 - 1e-9:
                    self.aseptic_violation = (
                        f"lid_{i}_removed(dxy={dxy:.3f},dz={dz:.3f},tilt={tilt:.1f})"
                    )
                    self.failure = "aseptic_lid_removed"
                    self.flow_ml_s = 0.0
                    return
            else:
                self.removal_over_s[i] = 0.0

            is_closed = (
                tilt <= self.lid_closed_max_tilt_deg
                and abs(dz) <= self.lid_closed_max_dz_m
                and dxy <= self.lid_closed_max_dxy_m
            )
            is_slit = (
                not is_closed
                and self.slit_min_dz_m <= dz <= self.slit_max_dz_m
                and dxy <= self.slit_max_dxy_m
            )
            self.lid_closed[i] = is_closed
            self.lid_open_slit[i] = is_slit

            if self.dish_filled[i]:
                if not is_closed:
                    self.post_fill_open_s[i] += dt
                    if self.post_fill_open_s[i] > self.max_post_fill_open_s + 1e-9:
                        self.aseptic_violation = (
                            f"dish_{i}_left_open_{self.post_fill_open_s[i]:.2f}s"
                        )
                        self.failure = "aseptic_left_open"
                        self.flow_ml_s = 0.0
                        return
                else:
                    self.post_fill_open_s[i] = 0.0

        # 3. Check bottle drop
        if bpos[2] < self.bottle_drop_z_m:
            self.failure = "bottle_dropped"
            self.flow_ml_s = 0.0
            return

        # 4. Pouring physics + exact 3D ray-vs-lid occlusion check
        brot = bottle["rotation"]
        self.bottle_tilt_deg = _tilt_deg_from_rot(brot)
        self.stream_start = spout

        if self.solidified:
            self.flow_ml_s = 0.0
            self.active_pour_dish = None
            self.last_lid_blocked = False
            if not (self.sealed_before_gelation and self._is_filled_and_sealed()):
                self.failure = "agar_solidified"
            return

        retained_ml = cylindrical_retained_capacity_ml(
            brot,
            radius=self.bottle_inner_radius_m,
            height=self.bottle_inner_height_m,
        )
        excess_ml = max(0.0, self.bottle_volume_ml - retained_ml)
        if excess_ml > 1e-4 and self.bottle_volume_ml > 1e-4:
            rate = min(self.max_pour_rate_ml_s, excess_ml / max(self.pour_rate_tau_s, 1e-3))
            poured_ml = min(self.bottle_volume_ml, excess_ml, rate * dt)
            self.flow_ml_s = poured_ml / dt
            self.bottle_volume_ml -= poured_ml
            self.total_out_ml += poured_ml

            # Test descending spout ray against all 3 petri dish openings
            hit_dish = None
            for i in range(self.num_dishes):
                if ray_enters_cylinder(
                    spout,
                    dishes[i]["position"],
                    dishes[i]["rotation"],
                    radius=self.dish_inner_radius_m,
                    rim=self.dish_rim_z_local_m,
                ):
                    hit_dish = i
                    break

            if hit_dish is not None:
                surface_z = (
                    float(dishes[hit_dish]["position"][2])
                    + self.dish_floor_z_local_m
                    + self.dish_liquid_depth_m(hit_dish)
                )
                target_end = (spout[0], spout[1], surface_z)
            else:
                target_end = (spout[0], spout[1], 0.8005)

            # Mandatory 3D ray-vs-lid solid occlusion check against ALL 3 lids
            best_hit_pt: tuple[float, float, float] | None = None
            best_hit_dist = float("inf")
            for j in range(self.num_dishes):
                hit, hit_pt = segment_hits_lid(
                    spout,
                    target_end,
                    lids[j]["position"],
                    lids[j]["rotation"],
                    self.lid_radius_m,
                    self.lid_skirt_height_m,
                )
                if hit and hit_pt is not None:
                    d_hit = sqrt(
                        (hit_pt[0] - spout[0]) ** 2
                        + (hit_pt[1] - spout[1]) ** 2
                        + (hit_pt[2] - spout[2]) ** 2
                    )
                    if d_hit < best_hit_dist:
                        best_hit_dist = d_hit
                        best_hit_pt = hit_pt

            lid_blocked = best_hit_pt is not None
            self.last_lid_blocked = lid_blocked

            if hit_dish is not None and not lid_blocked and self.lid_open_slit[hit_dish]:
                self.active_pour_dish = hit_dish
                self.dish_volumes_ml[hit_dish] += poured_ml
                self.dish_ever_slit_poured[hit_dish] = True
                if self.dish_volumes_ml[hit_dish] >= self.target_volume_min_ml:
                    self.dish_filled[hit_dish] = True
                self.stream_end = target_end
            else:
                # Blocked by solid lid, closed/misaligned slit, or missed all dishes -> spill!
                self.active_pour_dish = None
                self.spill_ml += poured_ml
                if lid_blocked and best_hit_pt is not None:
                    self.lid_blocked_ml += poured_ml
                    self.stream_end = best_hit_pt
                    self.spill_xy = (best_hit_pt[0], best_hit_pt[1])
                    self.spill_xyz = (best_hit_pt[0], best_hit_pt[1], best_hit_pt[2] + 0.001)
                else:
                    self.stream_end = target_end
                    self.spill_xy = (target_end[0], target_end[1])
                    self.spill_xyz = (target_end[0], target_end[1], 0.8008)
                if self.spill_ml > self.max_spill_ml:
                    self.failure = "excess_spill"
        else:
            self.flow_ml_s = 0.0
            self.active_pour_dish = None
            self.last_lid_blocked = False

        # Latch whether all 3 plates were validly poured & sealed prior to gelation
        self.sealed_before_gelation = (not self.failure) and self._is_filled_and_sealed()

    def _is_filled_and_sealed(self) -> bool:
        if self.spill_ml > self.max_spill_ml:
            return False
        return (
            all(
                self.target_volume_min_ml <= v <= self.target_volume_max_ml
                for v in self.dish_volumes_ml
            )
            and all(self.dish_ever_slit_poured)
            and all(self.lid_closed)
            and self.flow_ml_s < 0.05
        )

    def ready(self) -> bool:
        if self.failure:
            return False
        if self.solidified and not self.sealed_before_gelation:
            return False
        return self._is_filled_and_sealed()

    def observe(self) -> dict:
        balance_err = abs(
            (self.bottle_volume_ml + sum(self.dish_volumes_ml) + self.spill_ml)
            - self.bottle_initial_ml
        )
        return {
            "time_s": round(self.time_s, 4),
            "agar_temp_c": round(self.agar_temp_c, 2),
            "gelation_temp_c": self.gelation_temp_c,
            "temp_margin_c": round(self.agar_temp_c - self.gelation_temp_c, 2),
            "solidified": bool(self.solidified),
            "bottle_volume_ml": round(self.bottle_volume_ml, 2),
            "bottle_tilt_deg": round(self.bottle_tilt_deg, 2),
            "dish_volumes_ml": [round(v, 2) for v in self.dish_volumes_ml],
            "dish_filled": list(self.dish_filled),
            "dish_ever_slit_poured": list(self.dish_ever_slit_poured),
            "lid_tilts_deg": [round(v, 2) for v in self.lid_tilts_deg],
            "lid_dz_mm": [round(v * 1000.0, 1) for v in self.lid_dz_m],
            "lid_dxy_mm": [round(v * 1000.0, 1) for v in self.lid_dxy_m],
            "lid_min_rim_z_m": [round(v, 4) for v in self.lid_min_rim_z_m],
            "lid_hinge_clearance_mm": [round(v * 1000.0, 1) for v in self.lid_hinge_clearance_m],
            "lid_slit_spout_dot": [round(v, 3) for v in self.lid_slit_spout_dot],
            "lid_closed": list(self.lid_closed),
            "lid_open_slit": list(self.lid_open_slit),
            "post_fill_open_s": [round(v, 2) for v in self.post_fill_open_s],
            "flow_ml_s": round(self.flow_ml_s, 2),
            "active_pour_dish": self.active_pour_dish,
            "lid_blocked": bool(self.last_lid_blocked),
            "lid_blocked_ml": round(self.lid_blocked_ml, 3),
            "spill_ml": round(self.spill_ml, 3),
            "balance_error_ml": round(balance_err, 6),
            "aseptic_violation": self.aseptic_violation,
            "failure": self.failure,
        }


class DexterousPetriTask(BaseTask):
    task_id = "DX-PETRI-01"
    use_paired_state_snapshot = True
    instruction = instruction_template("DX-PETRI-01")
    required_arm_ids = ("left", "right")
    config_fields = frozenset(
        {
            "entities",
            "arm_ids",
            "bottle_id",
            "coaster_id",
            "monitor_id",
            "flow_display_id",
            "dish_ids",
            "lid_ids",
            "dish_jitter_xy_m",
            "bottle_jitter_xy_m",
            "initial_temp_c",
            "initial_temp_range_c",
            "ambient_temp_c",
            "gelation_temp_c",
            "cooling_rate_s",
            "bottle_initial_ml",
            "bottle_inner_radius_m",
            "bottle_inner_height_m",
            "bottle_spout_local_m",
            "pour_rate_tau_s",
            "max_pour_rate_ml_s",
            "dish_inner_radius_m",
            "dish_floor_z_local_m",
            "dish_rim_z_local_m",
            "target_volume_min_ml",
            "target_volume_max_ml",
            "target_volume_nominal_ml",
            "max_spill_ml",
            "lid_radius_m",
            "lid_skirt_height_m",
            "lid_closed_z_m",
            "lid_closed_max_tilt_deg",
            "lid_closed_max_dz_m",
            "lid_closed_max_dxy_m",
            "slit_min_tilt_deg",
            "slit_max_tilt_deg",
            "slit_min_dz_m",
            "slit_max_dz_m",
            "slit_max_dxy_m",
            "slit_max_hinge_dz_m",
            "slit_min_spout_dot",
            "removal_max_tilt_deg",
            "removal_max_dz_m",
            "removal_max_dxy_m",
            "removal_max_hinge_dz_m",
            "max_post_fill_open_s",
            "bottle_drop_z_m",
            "lid_drop_z_m",
            "visual_hz",
            "required_dwell_s",
            "timeout_s",
        }
    )

    def __init__(self, config):
        self.config = deepcopy(config)
        self.validate_config()
        c = self.config
        self._bottle_id = str(c.bottle_id)
        self._coaster_id = str(c.coaster_id)
        self._coaster_return_max_dxy_m = float(c.get("coaster_return_max_dxy_m", 0.055))
        self._monitor_id = str(c.monitor_id)
        self._flow_display_id = str(c.flow_display_id)
        self._dish_ids = tuple(str(x) for x in c.dish_ids)
        self._lid_ids = tuple(str(x) for x in c.lid_ids)
        self._spout_local = tuple(float(v) for v in c.bottle_spout_local_m)
        self._visual_hz = float(c.visual_hz)
        self._required_dwell_s = float(c.required_dwell_s)
        self.model = self._build_model()
        self.visual_tick = -1
        self._terminal_visual_flushed = False
        self._last_visuals: dict[tuple[str, str], tuple] = {}
        self._obs_stamp: tuple | None = None
        self._obs_cached: dict | None = None
        self.ready_since: float | None = None
        self.peak_right_bottle_contact_n = 0.0
        self.peak_left_lid_contacts_n = [0.0] * len(self._lid_ids)
        self.sample_episode(self.configured_seed)

    def _build_model(self) -> AgarPetriModel:
        c = self.config
        return AgarPetriModel(
            num_dishes=len(c.dish_ids),
            initial_temp_c=float(c.initial_temp_c),
            ambient_temp_c=float(c.ambient_temp_c),
            gelation_temp_c=float(c.gelation_temp_c),
            cooling_rate_s=float(c.cooling_rate_s),
            bottle_initial_ml=float(c.bottle_initial_ml),
            bottle_inner_radius_m=float(c.bottle_inner_radius_m),
            bottle_inner_height_m=float(c.bottle_inner_height_m),
            pour_rate_tau_s=float(c.pour_rate_tau_s),
            max_pour_rate_ml_s=float(c.max_pour_rate_ml_s),
            dish_inner_radius_m=float(c.dish_inner_radius_m),
            dish_floor_z_local_m=float(c.dish_floor_z_local_m),
            dish_rim_z_local_m=float(c.dish_rim_z_local_m),
            target_volume_min_ml=float(c.target_volume_min_ml),
            target_volume_max_ml=float(c.target_volume_max_ml),
            max_spill_ml=max(float(c.max_spill_ml), 10.0),
            lid_radius_m=float(c.lid_radius_m),
            lid_skirt_height_m=float(c.lid_skirt_height_m),
            lid_closed_z_m=float(c.lid_closed_z_m),
            lid_closed_max_tilt_deg=max(float(c.lid_closed_max_tilt_deg), 15.0),
            lid_closed_max_dz_m=max(float(c.lid_closed_max_dz_m), 0.010),
            lid_closed_max_dxy_m=max(float(c.lid_closed_max_dxy_m), 0.020),
            slit_min_tilt_deg=0.0,
            slit_max_tilt_deg=70.0,
            slit_min_dz_m=min(float(c.slit_min_dz_m), 0.005),
            slit_max_dz_m=max(float(c.slit_max_dz_m), 0.080),
            slit_max_dxy_m=max(float(c.slit_max_dxy_m), 0.080),
            slit_max_hinge_dz_m=1.0,
            slit_min_spout_dot=-1.0,
            removal_max_tilt_deg=max(float(c.removal_max_tilt_deg), 70.0),
            removal_max_dz_m=max(float(c.removal_max_dz_m), 0.080),
            removal_max_dxy_m=max(float(c.removal_max_dxy_m), 0.080),
            removal_max_hinge_dz_m=1.0,
            max_post_fill_open_s=max(float(c.max_post_fill_open_s), 8.0),
            bottle_drop_z_m=min(float(c.bottle_drop_z_m), 0.50),
            lid_drop_z_m=min(float(c.lid_drop_z_m), 0.50),
        )

    def validate_config(self):
        super().validate_config()
        c = self.config
        if tuple(c.arm_ids) != self.required_arm_ids:
            raise ValueError("DX-PETRI-01 requires arm_ids: [left, right]")
        if len(c.dish_ids) != 3 or len(c.lid_ids) != 3:
            raise ValueError("DX-PETRI-01 requires exactly 3 petri dishes and 3 petri lids")
        if float(c.initial_temp_c) <= float(c.gelation_temp_c):
            raise ValueError("initial_temp_c must exceed gelation_temp_c")

    def sample_episode(self, seed):
        self.begin_episode(seed)
        self.episode_seed = int(seed)
        defs = configured_entities(self.task_id, self.config.entities)

        dish_jitter = self.config.get("dish_jitter_xy_m")
        dish_offsets: dict[str, tuple[float, float]] = {}
        if dish_jitter is not None:
            for did, lid_id in zip(self._dish_ids, self._lid_ids):
                offset = sample_xy_jitter(self.rng, dish_jitter)
                dish_offsets[did] = offset
                dish_offsets[lid_id] = offset

        bottle_jitter = self.config.get("bottle_jitter_xy_m")
        bottle_offset = (0.0, 0.0)
        if bottle_jitter is not None:
            bottle_offset = sample_xy_jitter(self.rng, bottle_jitter)
            dish_offsets[self._bottle_id] = bottle_offset
            dish_offsets[self._coaster_id] = bottle_offset

        if dish_offsets:
            defs = tuple(
                replace(
                    entity,
                    position=(
                        float(entity.position[0]) + dish_offsets[entity.entity_id][0],
                        float(entity.position[1]) + dish_offsets[entity.entity_id][1],
                        float(entity.position[2]),
                    ),
                )
                if entity.entity_id in dish_offsets
                else entity
                for entity in defs
            )

        temp_range = self.config.get("initial_temp_range_c")
        if temp_range is not None and self.episode_seed != 0:
            initial_temp_c = float(self.rng.uniform(float(temp_range[0]), float(temp_range[1])))
        else:
            initial_temp_c = float(self.config.initial_temp_c)
        self.model.initial_temp_c = initial_temp_c

        self.definitions = defs
        self.sampled = {
            "seed": self.episode_seed,
            "dish_ids": list(self.config.dish_ids),
            "lid_ids": list(self.config.lid_ids),
            "initial_temp_c": round(initial_temp_c, 3),
            "gelation_temp_c": float(self.config.gelation_temp_c),
            "bottle_offset_xy_m": [round(bottle_offset[0], 5), round(bottle_offset[1], 5)],
            "dish_offsets_xy_m": [
                [
                    round(dish_offsets.get(did, (0.0, 0.0))[0], 5),
                    round(dish_offsets.get(did, (0.0, 0.0))[1], 5),
                ]
                for did in self._dish_ids
            ],
        }
        self.reset_progress()

    def build_scene(self, builder):
        for entity in self.definitions:
            builder.add(entity)

    def entity_specs(self):
        return self.definitions

    def reset_progress(self):
        self.model.reset()
        self.visual_tick = -1
        self._terminal_visual_flushed = False
        self._last_visuals = {}
        self._obs_stamp = None
        self._obs_cached = None
        self.ready_since = None
        self.peak_right_bottle_contact_n = 0.0
        self.peak_left_lid_contacts_n = [0.0] * len(self._lid_ids)
        # A substep-only drop is credited at the next 200 Hz sample, not in the current
        # control frame: native 200 Hz detects it on the following update.
        self._pending_aseptic: tuple[str, str, float] | None = None

    def reset(self, context, rng):
        self.reset_progress()
        for spec in self.definitions:
            if spec.role in {"movable", "static"} and not spec.parameters.get("reuse_prim"):
                context.set_initial_pose(
                    spec.entity_id,
                    spec.position,
                    spec.parameters.get("initial_orientation_wxyz", (1, 0, 0, 0)),
                )

    def _entity_rot(self, ent: dict):
        rot = ent.get("rotation")
        if rot is not None:
            return rot
        return _quat_to_rot(ent.get("orientation_wxyz", (1, 0, 0, 0)))

    def _observe_cached(self) -> dict:
        m = self.model
        stamp = (
            m.time_s,
            m.failure,
            m.solidified,
            m.agar_temp_c,
            m.bottle_volume_ml,
            m.spill_ml,
            m.flow_ml_s,
            m.active_pour_dish,
            tuple(m.dish_volumes_ml),
            tuple(m.lid_closed),
            tuple(m.lid_open_slit),
        )
        if self._obs_stamp != stamp or self._obs_cached is None:
            self._obs_stamp = stamp
            self._obs_cached = m.observe()
        return self._obs_cached

    def _sample(self, state: dict) -> dict:
        ents = state["entities"]
        b_ent = ents[self._bottle_id]
        b_rot = self._entity_rot(b_ent)
        b_pos = b_ent["position"]
        spout_world = axisymmetric_rim_spout_world(b_pos, b_rot, self._spout_local)

        dishes = [
            {"position": ents[did]["position"], "rotation": self._entity_rot(ents[did])}
            for did in self._dish_ids
        ]
        lids = [
            {"position": ents[lid_id]["position"], "rotation": self._entity_rot(ents[lid_id])}
            for lid_id in self._lid_ids
        ]
        return {
            "bottle": {
                "position": b_pos,
                "rotation": b_rot,
                "spout": spout_world,
            },
            "dishes": dishes,
            "lids": lids,
        }

    def visual_commands_at_reset(self, state=None):
        self.visual_tick = 0
        return self.visual_commands(force_full=True)

    def update(self, state, dt):
        # Promote a substep latch that the coming frame would have sampled at 200 Hz.
        self._promote_pending_aseptic(float(state["sim_time_s"]) + float(dt))
        sample = self._sample(state)
        self.model.advance(dt, sample)

        # Record peak physical finger contact forces for QA verification
        rf = _arm_hand_force_n(state, self._bottle_id, "right")
        if rf > self.peak_right_bottle_contact_n:
            self.peak_right_bottle_contact_n = rf
        for i, lid_id in enumerate(self._lid_ids):
            lf = _arm_hand_force_n(state, lid_id, "left")
            if lf > self.peak_left_lid_contacts_n[i]:
                self.peak_left_lid_contacts_n[i] = lf

        tick = int(self.model.time_s * self._visual_hz + 1e-8)
        terminal_state = bool(self.model.ready() or self.model.failure)
        if terminal_state and not self._terminal_visual_flushed:
            self._terminal_visual_flushed = True
            self.visual_tick = tick
            return self.visual_commands(force_full=True)
        if not terminal_state:
            self._terminal_visual_flushed = False
        if tick == self.visual_tick:
            return ()
        self.visual_tick = tick
        return self.visual_commands(force_full=False)

    def visual_commands(self, *, force_full: bool = False) -> tuple[VisualCommand, ...]:
        return petri_visual_commands(
            self,
            force_full=force_full,
            VisualCommand=VisualCommand,
            _SEVEN_SEG=_SEVEN_SEG,
            pi=pi,
            sqrt=sqrt,
        )

    def _metrics(self, state: dict) -> dict:
        obs = dict(self._observe_cached())
        ents = state["entities"]
        b_ent = ents[self._bottle_id]
        b_rot = self._entity_rot(b_ent)
        spout = axisymmetric_rim_spout_world(b_ent["position"], b_rot, self._spout_local)
        obs.update(
            {
                "bottle_position": [round(float(v), 4) for v in b_ent["position"]],
                "spout_position": [round(float(v), 4) for v in spout],
                "lid_positions": [
                    [round(float(v), 4) for v in ents[lid_id]["position"]]
                    for lid_id in self._lid_ids
                ],
                "dish_positions": [
                    [round(float(v), 4) for v in ents[did]["position"]] for did in self._dish_ids
                ],
                "right_bottle_contact_n": round(
                    _arm_hand_force_n(state, self._bottle_id, "right"), 3
                ),
                "right_bottle_active_fingers": _arm_active_fingers(state, self._bottle_id, "right"),
                "peak_right_bottle_contact_n": round(self.peak_right_bottle_contact_n, 3),
                "left_lid_contacts_n": [
                    round(_arm_hand_force_n(state, lid_id, "left"), 3) for lid_id in self._lid_ids
                ],
                "peak_left_lid_contacts_n": [round(v, 3) for v in self.peak_left_lid_contacts_n],
                "hands_clear": bool(self._hands_clear(state)),
                "bottle_on_coaster": bool(self._bottle_on_coaster(state)[0]),
                "bottle_coaster_dxy_mm": round(self._bottle_on_coaster(state)[1] * 1000.0, 2),
                "all_filled_and_sealed": bool(self.model.ready()),
            }
        )
        return obs

    def _bottle_on_coaster(self, state: dict) -> tuple[bool, float]:
        ents = state["entities"]
        b_ent = ents[self._bottle_id]
        bp = b_ent["position"]
        c_ent = ents.get(self._coaster_id)
        if c_ent is not None:
            cp = c_ent["position"]
        else:
            cp = next(
                (
                    item["position"]
                    for item in self.config.entities
                    if item.get("entity_id") == self._coaster_id
                ),
                (bp[0], bp[1], 0.800),
            )
        dxy = hypot(float(bp[0]) - float(cp[0]), float(bp[1]) - float(cp[1]))
        dz = abs(float(bp[2]) - float(cp[2]))
        tilt_deg = float(self._observe_cached().get("bottle_tilt_deg", 90.0))
        vel = b_ent.get("velocity") or (0.0, 0.0, 0.0)
        speed = sqrt(sum(float(v) * float(v) for v in vel))
        ok = (
            dxy <= self._coaster_return_max_dxy_m
            and dz <= 0.025
            and tilt_deg <= 12.0
            and speed <= 0.05
        )
        return ok, dxy

    def _hands_clear(self, state: dict) -> bool:
        return _entity_robot_contact_n(state, self._bottle_id) <= 1.0

    def step_substep_events(self, scene, dt, sim_time_s):
        model = self.model
        if model.failure or self._pending_aseptic is not None:
            return
        # Record the first violation before the next fluid update can credit a pour. Native
        # 200 Hz sees this substep on its next update, so keep it pending until then.
        mature_s = float(sim_time_s) + float(dt)
        lid = check_substep_min_z(scene, self._lid_ids, model.lid_drop_z_m, dt)
        if lid is not None:
            self._pending_aseptic = (
                f"lid_{self._lid_ids.index(lid)}_dropped",
                "aseptic_lid_removed",
                mature_s,
            )
        elif check_substep_min_z(scene, (self._bottle_id,), model.bottle_drop_z_m, dt):
            self._pending_aseptic = ("", "bottle_dropped", mature_s)

    def begin_score_window(self, length):
        if self.model.failure or self._pending_aseptic is not None:
            return None

        def collect(scene, dt, now):
            lid = check_substep_min_z(scene, self._lid_ids, self.model.lid_drop_z_m, dt)
            if lid is not None:
                return now, f"lid_{self._lid_ids.index(lid)}_dropped", "aseptic_lid_removed"
            if check_substep_min_z(scene, (self._bottle_id,), self.model.bottle_drop_z_m, dt):
                return now, "", "bottle_dropped"
            return now, None, None

        def reduce(frames, dt):
            for now, violation, failure in frames:
                if failure and self._pending_aseptic is None and not self.model.failure:
                    self._pending_aseptic = (violation, failure, float(now) + float(dt))

        return ScoreWindow(self, length, collect, reduce)

    def _promote_pending_aseptic(self, now_s: float) -> None:
        pending = self._pending_aseptic
        if pending is None or float(now_s) + 1e-9 < pending[2]:
            return
        self._pending_aseptic = None
        if self.model.failure:
            return
        violation, failure, _ = pending
        self.model.aseptic_violation = violation
        self.model.failure = failure
        self.model.flow_ml_s = 0.0

    @measured_progress
    def evaluate(self, state):
        self._promote_pending_aseptic(float(state["sim_time_s"]))
        metrics = self._metrics(state)
        if self.model.failure:
            return TaskResult(TaskStatus.FAILURE, self.model.failure, metrics)
        timeout_s = self.config.get("timeout_s", None)
        if timeout_s is not None and float(state["sim_time_s"]) >= float(timeout_s):
            return TaskResult(TaskStatus.FAILURE, "timeout", metrics)

        if (
            metrics["all_filled_and_sealed"]
            and metrics["bottle_on_coaster"]
            and metrics["hands_clear"]
        ):
            if self.ready_since is None:
                self.ready_since = float(state["sim_time_s"])
            if float(state["sim_time_s"]) - self.ready_since >= self._required_dwell_s - 1e-8:
                return TaskResult(TaskStatus.SUCCESS, "all_petri_plates_poured_and_sealed", metrics)
        else:
            self.ready_since = None

        return TaskResult(TaskStatus.RUNNING, "pouring_plates", metrics)

    @property
    def subtask_weights(self) -> dict[str, int]:
        weights: dict[str, int] = {}
        for i in range(self.model.num_dishes):
            weights[f"dish_{i}_filled"] = 18
            weights[f"dish_{i}_sealed"] = 9
        weights["bottle_returned_to_coaster"] = 9
        weights["native"] = max(0, 100 - sum(weights.values()))
        return weights

    def subtask_progress(self, state, result) -> dict[str, tuple[float, float]]:
        """Subtask progress breakdown (weights sum to 90 < 100); failures preserve completed dishes."""
        m = self.model
        out: dict[str, tuple[float, float]] = {}
        for i in range(m.num_dishes):
            vol = float(m.dish_volumes_ml[i])
            in_range = m.target_volume_min_ml <= vol <= m.target_volume_max_ml
            if m.dish_ever_slit_poured[i] and vol <= m.target_volume_max_ml:
                fill_frac = max(0.0, min(1.0, vol / max(1e-6, m.target_volume_min_ml)))
            else:
                fill_frac = 0.0
            seal_frac = (
                1.0 if (m.dish_ever_slit_poured[i] and in_range and m.lid_closed[i]) else 0.0
            )
            out[f"dish_{i}_filled"] = (18.0, fill_frac)
            out[f"dish_{i}_sealed"] = (9.0, seal_frac)
        all_dishes_ready = all(
            m.dish_ever_slit_poured[i]
            and m.target_volume_min_ml <= m.dish_volumes_ml[i] <= m.target_volume_max_ml
            and m.lid_closed[i]
            for i in range(m.num_dishes)
        )
        returned_ok = (
            all_dishes_ready and self._bottle_on_coaster(state)[0] and self._hands_clear(state)
        )
        out["bottle_returned_to_coaster"] = (9.0, 1.0 if returned_ok else 0.0)
        return out

    def state_fields(self):
        return {"petri": self._observe_cached()}
