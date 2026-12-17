"""Geometry shared by the authored fruit trusses and their live, bending tips."""

import json
from array import array as _darray
from functools import lru_cache
from math import cos, sin, sqrt
from pathlib import Path

import numpy as np
from scipy.optimize import brentq
from scipy.spatial.transform import Rotation

from ruabench.env.scene.assets import asset_root

from .stem import STEM_LENGTH

TRUSS_STEM_GROUPS = ("StemP9", "StemP8", "StemP10")

_ROUNDED_T = np.linspace(0.0, 1.0, 4)
_ROUNDED_TR = _ROUNDED_T[None, :]
_ROUNDED_1MTR = 1.0 - _ROUNDED_TR
_TRUSS_STATIC_CACHE = {}
_BEND_STATIC_CACHE = {}
_BEND_STATIC_ID_CACHE = {}
_BEND_FACTOR_CACHE = {}
_TUBE_WEIGHTS_ID_CACHE = {}
_TUBE_WEIGHTS_BYTES_CACHE = {}
_ROUNDED_OP_ID_CACHE = {}
_ROUNDED_OP_BYTES_CACHE = {}
_TRUSS_POSE_CACHE = {}


def _quat_wxyz_to_matrix(q):
    w, x, y, z = float(q[0]), float(q[1]), float(q[2]), float(q[3])
    n2 = w * w + x * x + y * y + z * z
    if abs(n2 - 1.0) > 1.0e-15 and n2 > 0.0:
        inv = 1.0 / sqrt(n2)
        w *= inv
        x *= inv
        y *= inv
        z *= inv
    xx, yy, zz = x * x, y * y, z * z
    xy, xz, yz = x * y, x * z, y * z
    wx, wy, wz = w * x, w * y, w * z
    return np.array(
        (
            (1.0 - 2.0 * (yy + zz), 2.0 * (xy - wz), 2.0 * (xz + wy)),
            (2.0 * (xy + wz), 1.0 - 2.0 * (xx + zz), 2.0 * (yz - wx)),
            (2.0 * (xz - wy), 2.0 * (yz + wx), 1.0 - 2.0 * (xx + yy)),
        ),
        dtype=float,
    )


def _mat_to_quat_wxyz(m):
    m00, m01, m02 = float(m[0, 0]), float(m[0, 1]), float(m[0, 2])
    m10, m11, m12 = float(m[1, 0]), float(m[1, 1]), float(m[1, 2])
    m20, m21, m22 = float(m[2, 0]), float(m[2, 1]), float(m[2, 2])
    tr = m00 + m11 + m22
    if tr > 0.0:
        s = 2.0 * sqrt(tr + 1.0)
        return (0.25 * s, (m21 - m12) / s, (m02 - m20) / s, (m10 - m01) / s)
    if m00 > m11 and m00 > m22:
        s = 2.0 * sqrt(1.0 + m00 - m11 - m22)
        return ((m21 - m12) / s, 0.25 * s, (m01 + m10) / s, (m02 + m20) / s)
    if m11 > m22:
        s = 2.0 * sqrt(1.0 + m11 - m00 - m22)
        return ((m02 - m20) / s, (m01 + m10) / s, 0.25 * s, (m12 + m21) / s)
    s = 2.0 * sqrt(1.0 + m22 - m00 - m11)
    return ((m10 - m01) / s, (m02 + m20) / s, (m12 + m21) / s, 0.25 * s)


def _quat_mul_wxyz(q1, q2):
    w1, x1, y1, z1 = q1
    w2, x2, y2, z2 = q2
    return (
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
    )


def _align_unit_matrix(dst, src):
    """Minimum-angle 3x3 rotation matrix mapping unit vector src to unit vector dst."""
    c = float(src[0] * dst[0] + src[1] * dst[1] + src[2] * dst[2])
    if c > 1.0 - 1.0e-12:
        return np.eye(3)
    if c < -1.0 + 1.0e-9:
        rot, _ = Rotation.align_vectors([dst], [src])
        return rot.as_matrix()
    kx = float(src[1] * dst[2] - src[2] * dst[1])
    ky = float(src[2] * dst[0] - src[0] * dst[2])
    kz = float(src[0] * dst[1] - src[1] * dst[0])
    inv = 1.0 / (1.0 + c)
    kxx, kyy, kzz = kx * kx * inv, ky * ky * inv, kz * kz * inv
    kxy, kxz, kyz = kx * ky * inv, kx * kz * inv, ky * kz * inv
    return np.array(
        (
            (1.0 - kyy - kzz, kxy - kz, kxz + ky),
            (kxy + kz, 1.0 - kxx - kzz, kyz - kx),
            (kxz - ky, kyz + kx, 1.0 - kxx - kyy),
        ),
        dtype=float,
    )


def _tube_ring_weights(radii, sides):
    rid = (id(radii), sides)
    hit = _TUBE_WEIGHTS_ID_CACHE.get(rid)
    if hit is not None and hit[0] is radii:
        return hit[1]
    bkey = (sides, radii.shape, radii.tobytes())
    w = _TUBE_WEIGHTS_BYTES_CACHE.get(bkey)
    if w is None:
        angles = np.arange(sides) * (2.0 * np.pi / sides)
        ca = np.cos(angles)
        sa = np.sin(angles)
        w = np.empty((len(radii), sides, 3), dtype=float)
        w[:, :, 0] = 1.0
        w[:, :, 1] = radii[:, None] * ca[None, :]
        w[:, :, 2] = radii[:, None] * sa[None, :]
        w.flags.writeable = False
        if len(_TUBE_WEIGHTS_BYTES_CACHE) < 128:
            _TUBE_WEIGHTS_BYTES_CACHE[bkey] = w
    if not radii.flags.writeable and len(_TUBE_WEIGHTS_ID_CACHE) < 128:
        _TUBE_WEIGHTS_ID_CACHE[rid] = (radii, w)
    return w


def _rounded_operator(n_line, radii):
    rid = (n_line, id(radii))
    hit = _ROUNDED_OP_ID_CACHE.get(rid)
    if hit is not None and hit[0] is radii:
        return hit[1]
    bkey = (n_line, radii.shape, radii.tobytes())
    op = _ROUNDED_OP_BYTES_CACHE.get(bkey)
    if op is None:
        m = n_line - 2
        k_sub = len(_ROUNDED_T)
        n_out = m * k_sub + 2
        mat = np.zeros((n_out, n_line), dtype=float)
        mat[0, 0] = 1.0
        mat[-1, -1] = 1.0
        for i in range(m):
            for j, tj in enumerate(_ROUNDED_T):
                w0 = (1.0 - tj) * (1.0 - tj)
                w1 = 2.0 * (1.0 - tj) * tj
                w2 = tj * tj
                row = 1 + i * k_sub + j
                mat[row, i] += 0.27 * w0
                mat[row, i + 1] += 0.73 * w0 + w1 + 0.73 * w2
                mat[row, i + 2] += 0.27 * w2
        mat.flags.writeable = False
        before_r = 0.27 * radii[:-2] + 0.73 * radii[1:-1]
        after_r = 0.73 * radii[1:-1] + 0.27 * radii[2:]
        rad_out = np.empty(n_out, dtype=float)
        rad_out[0] = radii[0]
        rad_out[1:-1] = (_ROUNDED_1MTR * before_r[:, None] + _ROUNDED_TR * after_r[:, None]).ravel()
        rad_out[-1] = radii[-1]
        rad_out.flags.writeable = False
        _tube_ring_weights(rad_out, 8)
        op = (mat, rad_out)
        if len(_ROUNDED_OP_BYTES_CACHE) < 128:
            _ROUNDED_OP_BYTES_CACHE[bkey] = op
    if not radii.flags.writeable and len(_ROUNDED_OP_ID_CACHE) < 128:
        _ROUNDED_OP_ID_CACHE[rid] = (radii, op)
    return op


def _attachment_matrix(canopy_poses, name):
    if not canopy_poses:
        return None, None
    pose = canopy_poses.get(name)
    if pose is None:
        return None, None
    return _quat_wxyz_to_matrix(pose["orientation_wxyz"]), np.asarray(
        pose["translation"], dtype=float
    )


def tube_points(line, radii, sides=8, end_tangent=None):
    """Parallel-transport a circular cross section along a tapered centreline."""
    line = np.asarray(line, dtype=float)
    radii = np.asarray(radii, dtype=float)
    n = len(line)
    pts = line.tolist()
    p0x, p0y, p0z = pts[0]
    p1x, p1y, p1z = pts[1]
    e0x, e0y, e0z = p1x - p0x, p1y - p0y, p1z - p0z
    inv_e0 = 1.0 / sqrt(e0x * e0x + e0y * e0y + e0z * e0z)
    t_list = [None] * n
    t_list[0] = (e0x * inv_e0, e0y * inv_e0, e0z * inv_e0)
    if n > 2:
        ux_prev, uy_prev, uz_prev = t_list[0]
        px_prev, py_prev, pz_prev = p0x, p0y, p0z
        px_cur, py_cur, pz_cur = p1x, p1y, p1z
        for k in range(1, n - 1):
            px_nxt, py_nxt, pz_nxt = pts[k + 1]
            ex, ey, ez = px_nxt - px_cur, py_nxt - py_cur, pz_nxt - pz_cur
            inv_e = 1.0 / sqrt(ex * ex + ey * ey + ez * ez)
            ux, uy, uz = ex * inv_e, ey * inv_e, ez * inv_e
            if ux_prev * ux + uy_prev * uy + uz_prev * uz < 0.0:
                tx, ty, tz = ux_prev + ux, uy_prev + uy, uz_prev + uz
            else:
                tx, ty, tz = (
                    0.5 * (px_nxt - px_prev),
                    0.5 * (py_nxt - py_prev),
                    0.5 * (pz_nxt - pz_prev),
                )
            inv_t = 1.0 / sqrt(tx * tx + ty * ty + tz * tz)
            t_list[k] = (tx * inv_t, ty * inv_t, tz * inv_t)
            ux_prev, uy_prev, uz_prev = ux, uy, uz
            px_prev, py_prev, pz_prev = px_cur, py_cur, pz_cur
            px_cur, py_cur, pz_cur = px_nxt, py_nxt, pz_nxt
        if end_tangent is None:
            t_list[n - 1] = (ux_prev, uy_prev, uz_prev)
        else:
            t_list[n - 1] = (float(end_tangent[0]), float(end_tangent[1]), float(end_tangent[2]))
    else:
        if end_tangent is None:
            t_list[1] = t_list[0]
        else:
            t_list[1] = (float(end_tangent[0]), float(end_tangent[1]), float(end_tangent[2]))
    # Choose one reference for the full curve, including near-vertical segments.
    t0x, t0y, t0z = t_list[0]
    ax = abs(t0x)
    ay = abs(t0y)
    az = abs(t0z)
    if ax <= ay and ax <= az:
        sx, sy, sz = 1.0, 0.0, 0.0
    elif ay <= az:
        sx, sy, sz = 0.0, 1.0, 0.0
    else:
        sx, sy, sz = 0.0, 0.0, 1.0
    lsu_flat = [0.0] * (9 * n)
    idx = 0
    for k in range(n):
        lx, ly, lz = pts[k]
        tx, ty, tz = t_list[k]
        dot = sx * tx + sy * ty + sz * tz
        sx -= dot * tx
        sy -= dot * ty
        sz -= dot * tz
        inv_n = 1.0 / sqrt(sx * sx + sy * sy + sz * sz)
        sx *= inv_n
        sy *= inv_n
        sz *= inv_n
        lsu_flat[idx] = lx
        lsu_flat[idx + 1] = ly
        lsu_flat[idx + 2] = lz
        lsu_flat[idx + 3] = sx
        lsu_flat[idx + 4] = sy
        lsu_flat[idx + 5] = sz
        lsu_flat[idx + 6] = ty * sz - tz * sy
        lsu_flat[idx + 7] = tz * sx - tx * sz
        lsu_flat[idx + 8] = tx * sy - ty * sx
        idx += 9
    lsu = np.frombuffer(_darray("d", lsu_flat), dtype=float).reshape(n, 3, 3)
    w = _tube_ring_weights(radii, sides)
    return (w @ lsu).reshape(-1, 3)


def _bend_static(line):
    lid = id(line)
    hit = _BEND_STATIC_ID_CACHE.get(lid)
    if hit is not None and hit[0] is line:
        return hit[1]
    key = (line.shape, line.tobytes())
    cached = _BEND_STATIC_CACHE.get(key)
    if cached is not None:
        if len(_BEND_STATIC_ID_CACHE) < 64:
            _BEND_STATIC_ID_CACHE[lid] = (line, cached)
        return cached
    segments = np.diff(line, axis=0)
    lengths = np.sqrt((segments * segments).sum(axis=1))
    total_length = float(lengths.sum())
    cum_lengths = np.r_[0.0, np.cumsum(lengths)][:, None]
    chord = line[-1] - line[0]
    chord_len = float(np.sqrt(chord @ chord))
    forward = chord / chord_len
    directions = segments / lengths[:, None]
    cosines = np.clip(directions @ forward, -1.0, 1.0)
    angles = np.arccos(cosines)[:, None]
    cross_section = directions - cosines[:, None] * forward
    norms = np.sqrt((cross_section * cross_section).sum(axis=1))
    cross_section /= np.maximum(norms[:, None], 1.0e-12)
    lf = lengths[:, None] * forward
    lc = lengths[:, None] * cross_section
    cached = (
        lengths,
        total_length,
        cum_lengths,
        chord_len,
        lf,
        line[0].copy(),
        line[-1].copy(),
        tuple(
            (
                float(angles[k, 0]),
                float(lf[k, 0]),
                float(lf[k, 1]),
                float(lf[k, 2]),
                float(lc[k, 0]),
                float(lc[k, 1]),
                float(lc[k, 2]),
            )
            for k in range(len(lengths))
        ),
    )
    if len(_BEND_STATIC_CACHE) < 32:
        _BEND_STATIC_CACHE[key] = cached
    if len(_BEND_STATIC_ID_CACHE) < 64:
        _BEND_STATIC_ID_CACHE[lid] = (line, cached)
    return cached


def bend_truss(line, tip):
    """Keep all measured arc segments inextensible as the fruit clears a leaf."""
    line = np.asarray(line, dtype=float)
    tip = np.asarray(tip, dtype=float)

    lengths, total_length, cum_lengths, chord_len, lf, root, end, segs = _bend_static(line)
    dtx = float(tip[0] - end[0])
    dty = float(tip[1] - end[1])
    dtz = float(tip[2] - end[2])
    if dtx * dtx + dty * dty + dtz * dtz < 1.0e-16:
        return line
    des_x = float(tip[0] - root[0])
    des_y = float(tip[1] - root[1])
    des_z = float(tip[2] - root[2])
    distance = sqrt(des_x * des_x + des_y * des_y + des_z * des_z)
    if distance >= total_length:
        # Physical reach limit; the task monitors over-pull at this same reach.
        inv_d = 1.0 / distance
        direction = np.array((des_x * inv_d, des_y * inv_d, des_z * inv_d), dtype=float)
        return root + cum_lengths * direction

    def excess(factor):
        sx = sy = sz = 0.0
        for a, fx, fy, fz, cx, cy, cz in segs:
            fa = factor * a
            c = cos(fa)
            s = sin(fa)
            sx += c * fx + s * cx
            sy += c * fy + s * cy
            sz += c * fz + s * cz
        return sqrt(sx * sx + sy * sy + sz * sz) - distance

    # On a deeply folded branch the chord may pass its minimum; retain that
    # bend and solve the remaining displacement by the standard FABRIK sweep.
    upper = 1.0 if distance >= chord_len else 1.6
    if excess(upper) > 0.0:
        bent = line.copy()
        for _ in range(100):
            bent[-1] = tip
            for j in reversed(range(len(lengths))):
                v = bent[j] - bent[j + 1]
                nv = sqrt(float(v @ v))
                bent[j] = bent[j + 1] + lengths[j] * v / max(nv, 1.0e-12)
            bent[0] = root
            for j in range(len(lengths)):
                v = bent[j + 1] - bent[j]
                nv = sqrt(float(v @ v))
                bent[j + 1] = bent[j] + lengths[j] * v / max(nv, 1.0e-12)
            err = bent[-1] - tip
            if float(err @ err) < 1.0e-14:
                break
        return bent

    # Pure-Python scalar Newton over the 5-7 segments (avoids numpy dispatch overhead).
    f0 = _BEND_FACTOR_CACHE.get(id(lf), 0.5 * upper)
    if not (0.0 <= f0 <= upper):
        f0 = 0.5 * upper
    factor = None
    f = f0
    for _ in range(8):
        sx = sy = sz = 0.0
        dsx = dsy = dsz = 0.0
        for a, fx, fy, fz, cx, cy, cz in segs:
            fa = f * a
            c = cos(fa)
            s = sin(fa)
            sx += c * fx + s * cx
            sy += c * fy + s * cy
            sz += c * fz + s * cz
            dsx += a * (-s * fx + c * cx)
            dsy += a * (-s * fy + c * cy)
            dsz += a * (-s * fz + c * cz)
        dn = sqrt(sx * sx + sy * sy + sz * sz)
        err = dn - distance
        if abs(err) < 1.0e-12:
            factor = f
            break
        d_err = (sx * dsx + sy * dsy + sz * dsz) / (dn if dn > 1.0e-12 else 1.0e-12)
        if abs(d_err) < 1.0e-12:
            break
        fn = f - err / d_err
        if not (0.0 <= fn <= upper):
            break
        if abs(fn - f) < 1.0e-11:
            factor = fn
            break
        f = fn
    if factor is None:
        factor = brentq(excess, 0.0, upper, xtol=1.0e-11)
    _BEND_FACTOR_CACHE[id(lf)] = factor

    vx_l = []
    sx = sy = sz = 0.0
    for a, fx, fy, fz, cx, cy, cz in segs:
        fa = factor * a
        c = cos(fa)
        s = sin(fa)
        ex = c * fx + s * cx
        ey = c * fy + s * cy
        ez = c * fz + s * cz
        vx_l.append((ex, ey, ez))
        sx += ex
        sy += ey
        sz += ez
    inv_d = 1.0 / distance
    rot_m = _align_unit_matrix(
        (des_x * inv_d, des_y * inv_d, des_z * inv_d),
        (sx * inv_d, sy * inv_d, sz * inv_d),
    )
    r00, r01, r02 = float(rot_m[0, 0]), float(rot_m[0, 1]), float(rot_m[0, 2])
    r10, r11, r12 = float(rot_m[1, 0]), float(rot_m[1, 1]), float(rot_m[1, 2])
    r20, r21, r22 = float(rot_m[2, 0]), float(rot_m[2, 1]), float(rot_m[2, 2])
    px, py, pz = float(root[0]), float(root[1]), float(root[2])
    out = np.empty_like(line)
    out[0, 0] = px
    out[0, 1] = py
    out[0, 2] = pz
    for k, (ex, ey, ez) in enumerate(vx_l, 1):
        px += r00 * ex + r01 * ey + r02 * ez
        py += r10 * ex + r11 * ey + r12 * ez
        pz += r20 * ex + r21 * ey + r22 * ez
        out[k, 0] = px
        out[k, 1] = py
        out[k, 2] = pz
    return out


def twig_centerline(line, tip, axis, pedicel_coupled_tip=False, coupled_data=None):
    if pedicel_coupled_tip:
        # The last two short segments form the graft to the rigid pedicel.
        # Tilt the graft with its measured axis and bend the native five segments
        # to its moving proximal end without changing any segment length.
        if coupled_data is not None:
            head_line, graft_off = coupled_data
        else:
            samples = np.asarray(line, dtype=float)
            head_line = samples[:-2]
            graft_off = samples[-3:] - samples[-1]
        ax = np.asarray(axis, dtype=float)
        ax_n = sqrt(float(ax @ ax))
        unit_ax = ax / ax_n if ax_n > 0.0 else ax
        tilt_m = _align_unit_matrix(unit_ax, (0.0, 0.0, 1.0))
        graft = np.asarray(tip, dtype=float) + graft_off @ tilt_m.T
        bent_head = bend_truss(head_line, graft[0])
        out = np.empty((len(bent_head) + 2, 3), dtype=float)
        out[:-2] = bent_head
        out[-2:] = graft[1:]
        return out
    return bend_truss(line, tip)


def twig_points(line, radii, tip, axis, pedicel_coupled_tip=False, coupled_data=None):
    bent = twig_centerline(line, tip, axis, pedicel_coupled_tip, coupled_data)
    return tube_points(bent, radii, end_tangent=-np.asarray(axis, dtype=float))


def rounded_tube(line, radii, end_axis=None):
    """Round the joints of the inextensible support without changing its endpoints."""
    line = np.asarray(line, dtype=float)
    radii = np.asarray(radii, dtype=float)
    mat, radius = _rounded_operator(len(line), radii)
    return tube_points(mat @ line, radius, end_tangent=end_axis)


def _layout_static(layout):
    lid = id(layout)
    cached = _TRUSS_STATIC_CACHE.get(lid)
    if cached is not None and cached[0] is layout:
        return cached[1]
    line = np.asarray(layout["axis_m"], dtype=float)
    radii = np.asarray(layout["radii_m"], dtype=float)
    radii.flags.writeable = False
    coupled = layout.get("pedicel_coupled_tip", False)
    sides_info = None
    if "sides" in layout:
        sides_info = []
        for side in layout["sides"]:
            j = side["root_knot"]
            direction = line[j + 1] - line[j - 1]
            unit_dir = direction / sqrt(float(direction @ direction))
            knots = np.asarray(side["knots_m"], dtype=float)
            s_radii = np.asarray(side["radii_m"], dtype=float)
            s_radii.flags.writeable = False
            fruit_off = (
                np.asarray(side["fruit_offset_m"], dtype=float)
                if "fruit_offset_m" in side
                else None
            )
            fruit_rot = (
                _quat_wxyz_to_matrix(side["fruit_orientation_wxyz"])
                if "fruit_offset_m" in side
                else None
            )
            sides_info.append((j, unit_dir, knots, s_radii, fruit_off, fruit_rot))
        sides_info = tuple(sides_info)
    coupled_data = (
        (np.ascontiguousarray(line[:-2]), np.ascontiguousarray(line[-3:] - line[-1]))
        if coupled
        else None
    )
    info = (line, radii, coupled, sides_info, coupled_data)
    _TRUSS_STATIC_CACHE[lid] = (layout, info)
    return info


def truss_pose(layout, tip, axis):
    lid = id(layout)
    t0, t1, t2 = float(tip[0]), float(tip[1]), float(tip[2])
    a0, a1, a2 = float(axis[0]), float(axis[1]), float(axis[2])
    cached_pair = _TRUSS_POSE_CACHE.get(lid)
    if cached_pair is not None:
        for ct, ca, res in cached_pair:
            if (
                abs(t0 - ct[0]) < 1.0e-12
                and abs(t1 - ct[1]) < 1.0e-12
                and abs(t2 - ct[2]) < 1.0e-12
                and abs(a0 - ca[0]) < 1.0e-12
                and abs(a1 - ca[1]) < 1.0e-12
                and abs(a2 - ca[2]) < 1.0e-12
            ):
                return res
    line, radii, coupled, sides_info, coupled_data = _layout_static(layout)
    if sides_info is None:
        res = (twig_points(line, radii, tip, axis, coupled, coupled_data), ())
    else:
        bent = twig_centerline(line, tip, axis, coupled, coupled_data)
        main = rounded_tube(bent, radii, (-a0, -a1, -a2))
        sides = []
        for j, unit_dir, knots_m, s_radii, fruit_off, fruit_rot in sides_info:
            actual = bent[j + 1] - bent[j - 1]
            rot_m = _align_unit_matrix(actual / sqrt(float(actual @ actual)), unit_dir)
            # The graft sits on the rounded parent curve, not on the corner that
            # was trimmed away from the rendered mesh.
            root = bent[j] + 0.0675 * (bent[j - 1] + bent[j + 1] - 2.0 * bent[j])
            knots = root + knots_m @ rot_m.T
            stalk = rounded_tube(knots, s_radii)
            fruit = None
            if fruit_off is not None:
                center = root + rot_m @ fruit_off
                fruit = (tuple(center.tolist()), _mat_to_quat_wxyz(rot_m @ fruit_rot))
            sides.append((stalk, fruit))
        res = (main, tuple(sides))
    entry = ((t0, t1, t2), (a0, a1, a2), res)
    if cached_pair is None:
        _TRUSS_POSE_CACHE[lid] = (entry,)
    else:
        _TRUSS_POSE_CACHE[lid] = (entry, cached_pair[0])
    return res


@lru_cache(maxsize=4)
def _read_truss_layout(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))["slots"]


def truss_layout():
    return _read_truss_layout(asset_root() / "tasks/B-TOMATO-PICK-01/fruiting_nodes.json")


def _stem_tip(shoot_origin, stem):
    w, x, y, z = stem["orientation_wxyz"]
    n2 = w * w + x * x + y * y + z * z
    if abs(n2 - 1.0) > 1.0e-15 and n2 > 0.0:
        inv = 1.0 / sqrt(n2)
        w *= inv
        x *= inv
        y *= inv
        z *= inv
    ax = 2.0 * (x * z + w * y)
    ay = 2.0 * (y * z - w * x)
    az = 1.0 - 2.0 * (x * x + y * y)
    axis = np.array((ax, ay, az), dtype=float)
    pos = stem["position"]
    tip = np.array(
        (
            float(pos[0]) - float(shoot_origin[0]) + STEM_LENGTH * ax,
            float(pos[1]) - float(shoot_origin[1]) + STEM_LENGTH * ay,
            float(pos[2]) - float(shoot_origin[2]) + STEM_LENGTH * az,
        ),
        dtype=float,
    )
    return tip, axis


@lru_cache(maxsize=3)
def _truss_reach(slot):
    line = np.asarray(truss_layout()[slot]["axis_m"])
    r0 = line[0]
    return (float(r0[0]), float(r0[1]), float(r0[2])), float(
        np.linalg.norm(np.diff(line, axis=0), axis=1).sum()
    )


def truss_extension_m(slot, shoot_origin, stem, canopy_poses=None):
    (rt0, rt1, rt2), reach = _truss_reach(slot)
    spos = stem["position"]
    w, x, y, z = stem["orientation_wxyz"]
    n2 = w * w + x * x + y * y + z * z
    if abs(n2 - 1.0) > 1.0e-15 and n2 > 0.0:
        inv = 1.0 / sqrt(n2)
        w *= inv
        x *= inv
        y *= inv
        z *= inv
    tx = float(spos[0]) - float(shoot_origin[0]) + STEM_LENGTH * (2.0 * (x * z + w * y))
    ty = float(spos[1]) - float(shoot_origin[1]) + STEM_LENGTH * (2.0 * (y * z - w * x))
    tz = float(spos[2]) - float(shoot_origin[2]) + STEM_LENGTH * (1.0 - 2.0 * (x * x + y * y))
    if canopy_poses:
        rot_m, translation = _attachment_matrix(canopy_poses, TRUSS_STEM_GROUPS[slot])
        if rot_m is not None:
            rx = float(rot_m[0, 0] * rt0 + rot_m[0, 1] * rt1 + rot_m[0, 2] * rt2 + translation[0])
            ry = float(rot_m[1, 0] * rt0 + rot_m[1, 1] * rt1 + rot_m[1, 2] * rt2 + translation[1])
            rz = float(rot_m[2, 0] * rt0 + rot_m[2, 1] * rt1 + rot_m[2, 2] * rt2 + translation[2])
        else:
            rx, ry, rz = rt0, rt1, rt2
    else:
        rx, ry, rz = rt0, rt1, rt2
    dx, dy, dz = tx - rx, ty - ry, tz - rz
    return sqrt(dx * dx + dy * dy + dz * dz) - reach


def truss_geometry(entities, shoot_origin, slot_permutation, layouts, canopy_poses=None):
    so0, so1, so2 = float(shoot_origin[0]), float(shoot_origin[1]), float(shoot_origin[2])
    so_tuple = (so0, so1, so2)
    for i, slot in enumerate(slot_permutation):
        stem = entities[f"stem{i}"]
        tip, axis = _stem_tip(so_tuple, stem)
        layout = layouts[slot]
        rot_m, translation = _attachment_matrix(canopy_poses, TRUSS_STEM_GROUPS[slot])
        if rot_m is not None:
            local_tip = rot_m.T @ (tip - translation)
            local_axis = rot_m.T @ axis
            points, sides = truss_pose(layout, local_tip, local_axis)
            points = points @ rot_m.T + translation
            rot_q = _mat_to_quat_wxyz(rot_m)
        else:
            points, sides = truss_pose(layout, tip, axis)
            rot_q = None
        yield f"Twig{slot}", points, None
        for j, (stalk, fruit) in enumerate(sides):
            if rot_m is not None:
                stalk = stalk @ rot_m.T + translation
                if fruit is not None:
                    center, orient = fruit
                    fruit = (
                        tuple((rot_m @ np.asarray(center, dtype=float) + translation).tolist()),
                        _quat_mul_wxyz(rot_q, orient),
                    )
            yield f"TrussSide{slot}_{j}", stalk, None
            if fruit is not None:
                for kind in ("GreenFruit", "GreenCalyx"):
                    yield f"{kind}{slot}_{j}", None, fruit
