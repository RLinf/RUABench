"""Pour-over fluid surface, airborne stream, supported slurry/water sheet, and optical wetting.

Adapts the optical and geometric fluid representation from PR #137 (task18 water_sheet):
- 0.05 mm optical wall-wetting clearance inside glass vessels (eliminating air-gap reflections),
- acceleration-driven damped sloshing with calm capillary meniscus relaxation,
- ballistic gravity-accelerated airborne pouring jets with mass-conserving vena-contracta taper,
- volume-conserving contact-supported liquid sheets inside the filter cone and waste vessel, and
- two-flux dielectric pore-wetting reflectance (wet_albedo) for the paper filter.
"""

from functools import lru_cache
from math import cos, hypot, isfinite, pi, sin, sqrt

import numpy as np

from ruabench.task.shared.domain.extraction_liquid_geometry import (
    cavity,
    clipped_faces,
    plane_solver,
    triangulate_faces,
)

TRIANGLE_SLOTS = 4096
STREAM_RINGS = 16
STREAM_SEGMENTS = 12
STREAM_TRIANGLES = (STREAM_RINGS - 1) * STREAM_SEGMENTS * 2 + 2 * (STREAM_SEGMENTS - 2)  # 380
SHEET_RINGS = 5
SHEET_SEGMENTS = 24
SHEET_TRIANGLES = (
    SHEET_SEGMENTS * 2 + (SHEET_RINGS - 1) * SHEET_SEGMENTS * 4 + SHEET_SEGMENTS * 2
)  # 480

# PR #137 optical wall contact gap (0.05 mm inside the 2.0 mm Chemex borosilicate shell).
OPTICAL_WALL_GAP_M = 0.00005
PROFILE = (
    (0.00205, 0.03395),
    (0.01600, 0.04395),
    (0.05400, 0.04195),
    (0.08800, 0.02595),
    (0.11400, 0.02595),
    (0.16650, 0.05195),
)

DRY_FILTER_RGB = (0.91, 0.86, 0.74)
COFFEE_STAIN_RGB = (0.42, 0.25, 0.11)
WATER_IOR = 1.333
CELLULOSE_IOR = 1.53


def rotation_matrix(pose):
    origin = np.asarray(pose.position_m, dtype=float)
    return np.column_stack(
        [np.asarray(pose.apply(axis), dtype=float) - origin for axis in np.eye(3)]
    )


def wet_albedo(dry_rgb, accessible, *, water_n=WATER_IOR, substrate_n=CELLULOSE_IOR):
    """Two-flux Kubelka-Munk / Fresnel pore-wetting reflectance (adapted from PR #137 wet_receiver)."""
    acc = float(np.clip(accessible, 0.0, 1.0))

    def f0(n):
        return ((substrate_n - n) / (substrate_n + n)) ** 2

    rel_s = (1.0 - acc) + acc * (f0(water_n) / f0(1.0))
    dry = np.clip(np.asarray(dry_rgb, dtype=float), 1e-4, 0.999)
    k_s = (1.0 - dry) ** 2 / (2.0 * dry * rel_s)
    wet = 1.0 / (1.0 + k_s + np.sqrt(k_s * k_s + 2.0 * k_s))
    return tuple(float(np.clip(c, 0.0, 1.0)) for c in wet)


def wet_paper_albedo(rinse_water_g, coffee_g, *, rinse_done=False):
    """Physical filter paper color from dry -> water-wetted pores -> coffee-stained cellulose."""
    wetness = 1.0 if (rinse_done or coffee_g > 0.0) else min(1.0, max(0.0, rinse_water_g) / 14.0)
    water_wet = np.asarray(wet_albedo(DRY_FILTER_RGB, 0.62 * wetness), dtype=float)
    stain = min(1.0, max(0.0, coffee_g) / 160.0)
    stained_target = np.asarray(wet_albedo(COFFEE_STAIN_RGB, 0.55), dtype=float)
    rgb = (1.0 - stain) * water_wet + stain * stained_target
    return tuple(round(float(c), 4) for c in rgb)


def advance_slosh(slosh_xy, slosh_vel_xy, accel_world_xy, dt, *, omega_n=15.0, zeta=0.45):
    """Advance a damped 2-D gravity-wave slosh mode driven by measured vessel acceleration."""
    if dt <= 0.0 or not isfinite(dt):
        return tuple(slosh_xy), tuple(slosh_vel_xy)
    dt_clamped = min(float(dt), 0.05)
    sx, sy = float(slosh_xy[0]), float(slosh_xy[1])
    vx, vy = float(slosh_vel_xy[0]), float(slosh_vel_xy[1])
    ax = float(np.clip(accel_world_xy[0], -6.0, 6.0))
    ay = float(np.clip(accel_world_xy[1], -6.0, 6.0))
    substeps = max(1, int(np.ceil(dt_clamped / 0.005)))
    h = dt_clamped / substeps
    for _ in range(substeps):
        ddx = -ax / 9.81 - 2.0 * zeta * omega_n * vx - (omega_n**2) * sx
        ddy = -ay / 9.81 - 2.0 * zeta * omega_n * vy - (omega_n**2) * sy
        vx += ddx * h
        vy += ddy * h
        sx += vx * h
        sy += vy * h
    norm = hypot(sx, sy)
    if norm > 0.22:
        scale = 0.22 / norm
        sx, sy = sx * scale, sy * scale
        vx, vy = vx * scale, vy * scale
    return (sx, sy), (vx, vy)


def vessel_calmness(lin_vel, ang_vel, pose):
    """PR #137 calmness weight: 1.0 when upright and quiescent, 0.0 during active motion/tilt."""
    speed = float(np.linalg.norm(lin_vel)) + 0.08 * float(np.linalg.norm(ang_vel))
    rot = rotation_matrix(pose)
    tilt_deg = float(np.degrees(np.arccos(np.clip(rot[2, 2], -1.0, 1.0))))
    return float(
        np.clip((0.015 - speed) / 0.012, 0.0, 1.0) * np.clip((3.0 - tilt_deg) / 2.2, 0.0, 1.0)
    )


@lru_cache(maxsize=1)
def _sections():
    return tuple(
        cavity(None, None, profile[0][0], profile[-1][0], profile)
        for profile in (PROFILE[:4], PROFILE[3:5], PROFILE[4:])
    )


@lru_cache(maxsize=1)
def _whole():
    return cavity(None, None, PROFILE[0][0], PROFILE[-1][0], PROFILE)


def _volume_below(plane, normal):
    """Signed clipped volume; valid for the nonconvex hourglass envelope too."""
    _, triangles, crosses, six_tetra, capacity, _ = _whole()
    low, middle, high = np.sort(triangles @ normal, axis=1).T
    fraction = np.zeros(len(low))
    fraction[plane >= high] = 1
    lower = (plane > low) & (plane < middle)
    upper = (plane >= middle) & (plane < high)
    fraction[lower] = (plane - low[lower]) ** 2 / (
        (middle[lower] - low[lower]) * (high[lower] - low[lower])
    )
    fraction[upper] = 1 - (high[upper] - plane) ** 2 / (
        (high[upper] - middle[upper]) * (high[upper] - low[upper])
    )
    volume = float(np.dot(six_tetra - plane * (crosses @ normal), fraction) / 6)
    return max(0.0, min(capacity, volume))


def retained_volume_ml(pose, lip):
    """Volume below the actual pouring lip under gravity."""
    normal = rotation_matrix(pose)[2]
    return _volume_below(float(np.dot(lip, normal)), normal) * 1e6


def liquid_mesh_points(volume_ml, pose, *, slosh_xy=(0.0, 0.0), calm_weight=1.0, meniscus_m=0.0):
    """Fixed topology, conserved volume, dynamic sloshing free surface, and volume-conserving meniscus."""
    if not isfinite(volume_ml) or volume_ml < 0:
        raise ValueError("coffee liquid volume must be finite and nonnegative")
    _, triangles, crosses, six_tetra, capacity, _ = _whole()
    target = min(capacity * 0.995, volume_ml * 1e-6)
    if volume_ml * 1e-6 > capacity * 1.05:
        raise ValueError("coffee liquid exceeds the Chemex cavity")
    rot = rotation_matrix(pose)
    sx, sy = (
        (1.0 - 0.85 * float(calm_weight)) * float(slosh_xy[0]),
        (1.0 - 0.85 * float(calm_weight)) * float(slosh_xy[1]),
    )
    world_up_tilted = np.array([-sx, -sy, 1.0], dtype=float)
    world_up_tilted /= np.linalg.norm(world_up_tilted)
    normal = rot.T @ world_up_tilted
    normal /= np.linalg.norm(normal)

    points = np.empty((TRIANGLE_SLOTS * 3, 3), dtype=np.float32)
    if target <= 1e-12:
        points[:] = triangles.reshape(-1, 3)[np.argmin(triangles.reshape(-1, 3) @ normal)]
    else:
        plane = plane_solver(triangles, crosses, six_tetra, normal, target)
        polygons = [
            face for section in _sections() for face in clipped_faces(section[0], normal, plane)
        ]
        occupied = triangulate_faces(polygons).reshape(-1, 3).copy()
        if len(occupied) > len(points):
            raise ValueError("coffee liquid triangle budget exceeded")
        # Volume-conserving upward wall meniscus when calm and nearly upright (PR #137 calm_surface).
        h_men = float(meniscus_m) * float(calm_weight)
        if h_men > 1e-6 and normal[2] > 0.95:
            dist_to_top = np.abs(occupied @ normal - plane)
            on_surface = dist_to_top < 0.0006
            if np.any(on_surface):
                r = np.linalg.norm(occupied[on_surface, :2], axis=1)
                r_wall = np.interp(
                    occupied[on_surface, 2],
                    [p[0] for p in PROFILE],
                    [p[1] for p in PROFILE],
                )
                ratio = np.clip(r / np.maximum(r_wall, 1e-4), 0.0, 1.0)
                surf_idx = np.flatnonzero(on_surface)
                rim_idx = surf_idx[ratio > 0.5]
                ctr_idx = surf_idx[ratio <= 0.5]
                if len(rim_idx) > 0 and len(ctr_idx) > 0:
                    occupied[rim_idx, 2] += h_men * (ratio[ratio > 0.5] ** 4)
                    tris_occ = occupied.reshape(-1, 3, 3)
                    vol_lifted = (
                        float(
                            np.einsum(
                                "ij,ij->", np.cross(tris_occ[:, 0], tris_occ[:, 1]), tris_occ[:, 2]
                            )
                        )
                        / 6.0
                    )
                    probe = occupied.copy()
                    probe[ctr_idx, 2] -= 0.001
                    tris_prb = probe.reshape(-1, 3, 3)
                    vol_prb = (
                        float(
                            np.einsum(
                                "ij,ij->", np.cross(tris_prb[:, 0], tris_prb[:, 1]), tris_prb[:, 2]
                            )
                        )
                        / 6.0
                    )
                    dv_per_m = (vol_lifted - vol_prb) / 0.001
                    if dv_per_m > 1e-9:
                        occupied[ctr_idx, 2] -= (vol_lifted - target) / dv_per_m
        points[: len(occupied)] = occupied
        points[len(occupied) :] = occupied.mean(axis=0)
    points.flags.writeable = False
    return points


@lru_cache(maxsize=1)
def stream_face_indices():
    """Fixed triangle vertex indices for a closed 16-ring x 12-segment ballistic stream."""
    tris = []
    s = STREAM_SEGMENTS
    for j in range(STREAM_RINGS - 1):
        for i in range(s):
            n = (i + 1) % s
            a, b, c, d = j * s + i, j * s + n, (j + 1) * s + n, (j + 1) * s + i
            tris.append((a, b, c))
            tris.append((a, c, d))
    for i in range(1, s - 1):
        tris.append((0, i + 1, i))
    top_base = (STREAM_RINGS - 1) * s
    for i in range(1, s - 1):
        tris.append((top_base, top_base + i, top_base + i + 1))
    assert len(tris) == STREAM_TRIANGLES
    return np.asarray(tris, dtype=np.int32)


def airborne_stream_mesh_points(
    start_w,
    end_w,
    parent_pose,
    *,
    spout_dir_w=(0.0, 0.0, -1.0),
    rate_ml_s=65.0,
    sim_time_s=0.0,
    spout_radius_m=0.0022,
):
    """Ballistic gravity-curved stream with mass-conserving vena-contracta narrowing (PR #137)."""
    tris = stream_face_indices()
    p0 = np.asarray(start_w, dtype=float)
    p1 = np.asarray(end_w, dtype=float)
    span = p1 - p0
    drop = max(0.006, float(p0[2] - p1[2]))
    tangent = np.asarray(spout_dir_w, dtype=float)
    tnorm = float(np.linalg.norm(tangent))
    tangent = tangent / tnorm if tnorm > 1e-8 else np.array([0.0, 0.0, -1.0])
    # Horizontal ballistic throw from spout tangent, bounded so stream enters narrow mouths cleanly.
    horiz_tan = np.array([tangent[0], tangent[1], 0.0], dtype=float)
    hnorm = float(np.linalg.norm(horiz_tan))
    arc_throw = min(0.018, 0.24 * drop) * (horiz_tan / hnorm if hnorm > 1e-6 else np.zeros(3))

    q_m3_s = max(5.0, float(rate_ml_s)) * 1e-6
    v0 = max(0.30, q_m3_s / (pi * spout_radius_m**2))
    angles = np.linspace(0.0, 2.0 * pi, STREAM_SEGMENTS, endpoint=False)
    cos_a, sin_a = np.cos(angles), np.sin(angles)

    us = np.linspace(0.0, 1.0, STREAM_RINGS)
    centers = np.empty((STREAM_RINGS, 3), dtype=float)
    radii = np.empty(STREAM_RINGS, dtype=float)
    for j, u in enumerate(us):
        # Parabolic gravity curve: z accelerates quadratically downward while xy arcs smoothly to p1.
        xy = p0[:2] + u * span[:2] + u * (1.0 - u) * arc_throw[:2]
        z = p0[2] + (0.25 * u + 0.75 * u * u) * span[2]
        centers[j] = (xy[0], xy[1], z)
        dz = max(0.0, p0[2] - z)
        speed = sqrt(v0 * v0 + 2.0 * 9.81 * dz)
        r_mass = sqrt(q_m3_s / (pi * speed))
        ripple = 1.0 + 0.055 * sin(15.0 * u - 16.0 * float(sim_time_s))
        spout_flare = 1.0 + 0.22 * max(0.0, 1.0 - u / 0.14)
        foot_flare = 1.0 + 0.42 * max(0.0, (u - 0.86) / 0.14) ** 2
        radii[j] = np.clip(r_mass * ripple * spout_flare * foot_flare, 0.0009, 0.0038)

    rings_w = np.empty((STREAM_RINGS * STREAM_SEGMENTS, 3), dtype=float)
    for j in range(STREAM_RINGS):
        t_vec = centers[min(j + 1, STREAM_RINGS - 1)] - centers[max(j - 1, 0)]
        t_len = float(np.linalg.norm(t_vec))
        t_hat = t_vec / t_len if t_len > 1e-9 else np.array([0.0, 0.0, -1.0])
        ref = np.array([1.0, 0.0, 0.0]) if abs(t_hat[1]) > 0.9 else np.array([0.0, 1.0, 0.0])
        u_hat = np.cross(t_hat, ref)
        u_hat /= np.linalg.norm(u_hat)
        v_hat = np.cross(t_hat, u_hat)
        ring = centers[j][None, :] + radii[j] * (
            cos_a[:, None] * u_hat[None, :] + sin_a[:, None] * v_hat[None, :]
        )
        rings_w[j * STREAM_SEGMENTS : (j + 1) * STREAM_SEGMENTS] = ring

    rot = rotation_matrix(parent_pose)
    origin = np.asarray(parent_pose.position_m, dtype=float)
    local_verts = (rings_w - origin[None, :]) @ rot
    soup = np.ascontiguousarray(local_verts[tris].reshape(-1, 3), dtype=np.float32)
    soup.flags.writeable = False
    return soup


@lru_cache(maxsize=1)
def sheet_face_indices():
    """Fixed triangle soup indices for a closed contact-supported sheet (top + bottom + skirt)."""
    s = SHEET_SEGMENTS
    n_top = 1 + SHEET_RINGS * s
    tris = []
    # Top center fan (0 -> ring 1)
    for i in range(s):
        n = (i + 1) % s
        tris.append((0, 1 + i, 1 + n))
    # Top annular bands
    for r in range(1, SHEET_RINGS):
        b0 = 1 + (r - 1) * s
        b1 = 1 + r * s
        for i in range(s):
            n = (i + 1) % s
            tris.append((b0 + i, b1 + i, b1 + n))
            tris.append((b0 + i, b1 + n, b0 + n))
    # Bottom center fan (reversed winding)
    for i in range(s):
        n = (i + 1) % s
        tris.append((n_top, n_top + 1 + n, n_top + 1 + i))
    # Bottom annular bands
    for r in range(1, SHEET_RINGS):
        b0 = n_top + 1 + (r - 1) * s
        b1 = n_top + 1 + r * s
        for i in range(s):
            n = (i + 1) % s
            tris.append((b0 + i, b1 + n, b1 + i))
            tris.append((b0 + i, b0 + n, b1 + n))
    # Outer skirt closing top outer ring to bottom outer ring
    top_out = 1 + (SHEET_RINGS - 1) * s
    bot_out = n_top + 1 + (SHEET_RINGS - 1) * s
    for i in range(s):
        n = (i + 1) % s
        tris.append((top_out + i, bot_out + i, bot_out + n))
        tris.append((top_out + i, bot_out + n, top_out + n))
    assert len(tris) == SHEET_TRIANGLES
    return np.asarray(tris, dtype=np.int32)


def _build_closed_sheet(r_outer_top, r_outer_bot, z_bot, z_top_fn):
    tris = sheet_face_indices()
    s = SHEET_SEGMENTS
    n_half = 1 + SHEET_RINGS * s
    verts = np.empty((2 * n_half, 3), dtype=float)
    angles = np.linspace(0.0, 2.0 * pi, s, endpoint=False)
    cos_a, sin_a = np.cos(angles), np.sin(angles)

    verts[0] = (0.0, 0.0, z_top_fn(0.0, 0.0))
    verts[n_half] = (0.0, 0.0, z_bot)
    for r_idx in range(1, SHEET_RINGS + 1):
        frac = r_idx / SHEET_RINGS
        rt = r_outer_top * frac
        rb = r_outer_bot * frac
        b_top = 1 + (r_idx - 1) * s
        b_bot = n_half + b_top
        for i in range(s):
            zt = z_top_fn(frac, angles[i])
            verts[b_top + i] = (rt * cos_a[i], rt * sin_a[i], zt)
            verts[b_bot + i] = (rb * cos_a[i], rb * sin_a[i], z_bot)
    soup = np.ascontiguousarray(verts[tris].reshape(-1, 3), dtype=np.float32)
    soup.flags.writeable = False
    return soup


def _filter_inner_radius(z):
    # Matches concentric filter_paper cone [(0.002, 0.0150), (0.016, 0.0215), (0.056, 0.0395)] minus thickness.
    if z <= 0.016:
        r_out = 0.0150 + (0.0215 - 0.0150) * max(0.0, z - 0.002) / 0.014
    else:
        r_out = 0.0215 + (0.0395 - 0.0215) * (z - 0.016) / 0.040
    return max(0.004, r_out - 0.00085)


def slurry_sheet_mesh_points(sheet_ml, grounds_frac, *, pour_active=False, sim_time_s=0.0):
    """Volume-conserving contact-supported slurry/water sheet inside the filter cone."""
    z_bot = 0.0035 + 0.0185 * float(np.clip(grounds_frac, 0.0, 1.0))
    if sheet_ml <= 0.05:
        return _build_closed_sheet(0.0005, 0.0005, z_bot, lambda _f, _a: z_bot + 0.0002)
    target_v = min(85.0, float(sheet_ml)) * 1e-6
    r_bot = _filter_inner_radius(z_bot)
    lo, hi = 0.0004, max(0.001, 0.053 - z_bot)
    for _ in range(14):
        mid = 0.5 * (lo + hi)
        r_top = _filter_inner_radius(z_bot + mid)
        vol = (pi * mid / 3.0) * (r_bot * r_bot + r_bot * r_top + r_top * r_top)
        if vol > target_v:
            hi = mid
        else:
            lo = mid
    dz = 0.5 * (lo + hi)
    z_mean = z_bot + dz
    r_top = _filter_inner_radius(z_mean)
    amp = 0.00075 if pour_active else 0.00012
    t = float(sim_time_s)

    def z_top_fn(frac, angle):
        ripple = amp * cos(9.5 * frac - 14.0 * t) * (1.0 - 0.55 * frac)
        meniscus = 0.00045 * (frac**4)
        swirl = 0.00018 * sin(2.0 * angle + 4.0 * t) * frac if pour_active else 0.0
        return max(z_bot + 0.0003, z_mean + ripple + meniscus + swirl)

    return _build_closed_sheet(r_top, r_bot, z_bot, z_top_fn)


def waste_sheet_mesh_points(
    waste_ml, *, drain_active=False, sim_time_s=0.0, inner_radius_m=0.03495
):
    """Supported spreading water sheet & bulk volume inside the glass waste cup (PR #137)."""
    z_bot = 0.00305
    if waste_ml <= 0.02:
        return _build_closed_sheet(0.0005, 0.0005, z_bot, lambda _f, _a: z_bot + 0.0002)
    vol = float(waste_ml) * 1e-6
    # Below ~5 mL, spread radially across the glass floor like PR #137 table_sheet before climbing walls.
    min_film_h = 0.0013
    r_spread = min(inner_radius_m, max(0.006, sqrt(vol / (pi * min_film_h))))
    mean_h = vol / (pi * r_spread * r_spread)
    amp = 0.00085 if drain_active else 0.00006
    t = float(sim_time_s)
    full_wall = r_spread >= inner_radius_m - 1e-4

    def z_top_fn(frac, angle):
        if not full_wall:
            # Smooth contact-line taper at outer margin (supported_sheet.py limited_h).
            taper = min(1.0, (1.0 - frac) / 0.22) if frac > 0.78 else 1.0
            h_local = 0.00015 + (mean_h - 0.00015) * taper
        else:
            h_local = mean_h + 0.00055 * (frac**4)
        ripple = amp * cos(10.0 * frac - 15.0 * t) * (1.0 - 0.4 * frac)
        asymmetry = 0.00020 * sin(angle - 8.0 * t) * frac if drain_active else 0.0
        return max(z_bot + 0.00015, z_bot + h_local + ripple + asymmetry)

    return _build_closed_sheet(r_spread, r_spread, z_bot, z_top_fn)
