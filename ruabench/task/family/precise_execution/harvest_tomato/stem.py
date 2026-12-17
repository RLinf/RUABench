"""Elastic support of the branch-side pedicel after its fruit joint is severed."""

from functools import lru_cache
from math import acos, sin, sqrt

import numpy as np
from scipy.spatial.transform import Rotation

# The terminal body frame is at the cut face; the distal cylinder points along +Z.
STEM_LENGTH = 0.006
STEM_RADIUS = 0.0016
STEM_COM = np.array([0.0, 0.0, STEM_LENGTH / 2])
BENDING_STIFFNESS = np.array([12.0, 45.0, 45.0])  # N/m, same lateral as the loaded branch
_STILL_ROTATION = Rotation.identity()
_STILL_TWIST = np.zeros(6)
_EYE3 = np.eye(3)
_WRENCH_SCHUR_CACHE = {}


def truss_mass_properties(slot):
    """Lump the connected fruiting lateral's translational mass and rotational inertia at the cut end."""
    line = np.vstack((np.asarray(slot["axis_m"]) - slot["cut_m"], np.zeros(3))) - STEM_COM
    radii = np.r_[slot["radii_m"], STEM_RADIUS]
    mass, inertia = 0.0, np.zeros((3, 3))
    for p, q, radius in zip(line, line[1:], (radii[:-1] + radii[1:]) / 2):
        length = np.linalg.norm(q - p)
        axis = (q - p) / length
        center = (p + q) / 2
        dm = 1000.0 * np.pi * radius**2 * length  # water-density tissue approximation, kg/m³
        transverse = dm * (3 * radius**2 + length**2) / 12
        inertia += transverse * np.eye(3) + (dm * radius**2 / 2 - transverse) * np.outer(axis, axis)
        inertia += dm * (center @ center * np.eye(3) - np.outer(center, center))
        mass += dm
    return mass, inertia


def attached_inverse_mass(stem_mass, stem_inertia):
    """Spatial inverse mass at the stem COM where the restoring wrench is applied."""
    fruit_mass = 0.018
    total_mass = stem_mass + fruit_mass
    separation = STEM_COM[2] + 0.023
    fruit_intrinsic = 0.4 * fruit_mass * 0.018**2
    parallel_axis = stem_mass * fruit_mass / total_mass * separation**2
    inertia_com = (
        stem_inertia + np.diag([parallel_axis, parallel_axis, 0.0]) + fruit_intrinsic * np.eye(3)
    )
    inverse_com = np.zeros((6, 6))
    inverse_com[:3, :3] = np.eye(3) / total_mass
    inverse_com[3:, 3:] = np.linalg.inv(inertia_com)
    # v_stem = v_com + omega × r. The corresponding wrench transform is J.T.
    r = separation * fruit_mass / total_mass
    jacobian = np.eye(6)
    jacobian[0, 4] = r
    jacobian[1, 3] = -r
    return jacobian @ inverse_com @ jacobian.T


def _quat_wxyz_to_matrix_rows(q):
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
    return (
        (1.0 - 2.0 * (yy + zz), 2.0 * (xy - wz), 2.0 * (xz + wy)),
        (2.0 * (xy + wz), 1.0 - 2.0 * (xx + zz), 2.0 * (yz - wx)),
        (2.0 * (xz - wy), 2.0 * (yz + wx), 1.0 - 2.0 * (xx + yy)),
    )


def _stem_rotation_rows(stem):
    rot = stem.get("rotation")
    if rot is not None:
        return rot[0], rot[1], rot[2]
    return _quat_wxyz_to_matrix_rows(stem["orientation_wxyz"])


def _as_rot_mat(rot):
    if isinstance(rot, np.ndarray):
        return rot
    if rot is _STILL_ROTATION:
        return _EYE3
    return rot.as_matrix()


def _rotvec_from_matrix(r):
    r0, r1, r2 = r[0], r[1], r[2]
    tr = float(r0[0] + r1[1] + r2[2])
    c = 0.5 * (tr - 1.0)
    if c >= 1.0:
        return np.zeros(3)
    if c <= -1.0:
        return Rotation.from_matrix(r).as_rotvec()
    theta = acos(c)
    if theta < 1.0e-7:
        s = 0.5 * (1.0 + theta * theta / 6.0)
    else:
        s = theta / (2.0 * sin(theta))
    return np.array(
        (
            s * float(r2[1] - r1[2]),
            s * float(r0[2] - r2[0]),
            s * float(r1[0] - r0[1]),
        ),
        dtype=float,
    )


def _wrench_schur_blocks(inverse_mass, dt):
    key = (id(inverse_mass), dt)
    hit = _WRENCH_SCHUR_CACHE.get(key)
    if hit is not None and hit[0] is inverse_mass:
        return hit[1]
    p_rot = 0.002 + dt * 0.05
    w00 = inverse_mass[:3, :3]
    w01 = inverse_mass[:3, 3:]
    w10 = inverse_mass[3:, :3]
    w11 = inverse_mass[3:, 3:]
    b11 = _EYE3 + (dt * p_rot) * w11
    b11_inv = np.linalg.inv(b11)
    g = (dt * p_rot) * (b11_inv @ w10)
    h = dt * (w00 - w01 @ g)
    k_tau = dt * (w01 @ b11_inv)
    blocks = (
        p_rot,
        tuple(map(tuple, b11_inv.tolist())),
        tuple(map(tuple, g.tolist())),
        tuple(map(tuple, h.tolist())),
        tuple(map(tuple, k_tau.tolist())),
    )
    if len(_WRENCH_SCHUR_CACHE) < 64:
        _WRENCH_SCHUR_CACHE[key] = (inverse_mass, blocks)
    return blocks


def attached_wrench(
    stem,
    rest_cut,
    outward,
    dt,
    stem_mass,
    inverse_mass,
    *,
    rest_rotation=_STILL_ROTATION,
    rest_twist=_STILL_TWIST,
):
    """Evaluate the spring at the next position and velocity of the whole attached pair."""
    dt_f = float(dt)
    p_rot, b11_inv, g_mat, h_mat, k_tau = _wrench_schur_blocks(inverse_mass, dt_f)
    r0, r1, r2 = _stem_rotation_rows(stem)
    r00, r01, r02 = float(r0[0]), float(r0[1]), float(r0[2])
    r10, r11, r12 = float(r1[0]), float(r1[1]), float(r1[2])
    r20, r21, r22 = float(r2[0]), float(r2[1]), float(r2[2])

    ox_w, oy_w, oz_w = float(outward[0]), float(outward[1]), float(outward[2])
    ob0 = r00 * ox_w + r10 * oy_w + r20 * oz_w
    ob1 = r01 * ox_w + r11 * oy_w + r21 * oz_w
    ob2 = r02 * ox_w + r12 * oy_w + r22 * oz_w

    half_l = STEM_LENGTH * 0.5
    spos = stem["position"]
    if rest_rotation is _STILL_ROTATION:
        dx = float(spos[0]) - float(rest_cut[0]) + r02 * half_l
        dy = float(spos[1]) - float(rest_cut[1]) + r12 * half_l
        dz = float(spos[2]) - float(rest_cut[2]) + (r22 - 1.0) * half_l
        m00, m01, m02 = r00, r01, r02
        m10, m11, m12 = r10, r11, r12
        m20, m21, m22 = r20, r21, r22
    else:
        rr = _as_rot_mat(rest_rotation)
        rr0, rr1, rr2 = rr[0], rr[1], rr[2]
        rr00, rr01, rr02 = float(rr0[0]), float(rr0[1]), float(rr0[2])
        rr10, rr11, rr12 = float(rr1[0]), float(rr1[1]), float(rr1[2])
        rr20, rr21, rr22 = float(rr2[0]), float(rr2[1]), float(rr2[2])
        dx = float(spos[0]) - float(rest_cut[0]) + (r02 - rr02) * half_l
        dy = float(spos[1]) - float(rest_cut[1]) + (r12 - rr12) * half_l
        dz = float(spos[2]) - float(rest_cut[2]) + (r22 - rr22) * half_l
        # rr.T @ r_mat for relative rotation vector
        m00 = rr00 * r00 + rr10 * r10 + rr20 * r20
        m01 = rr00 * r01 + rr10 * r11 + rr20 * r21
        m02 = rr00 * r02 + rr10 * r12 + rr20 * r22
        m10 = rr01 * r00 + rr11 * r10 + rr21 * r20
        m11 = rr01 * r01 + rr11 * r11 + rr21 * r21
        m12 = rr01 * r02 + rr11 * r12 + rr21 * r22
        m20 = rr02 * r00 + rr12 * r10 + rr22 * r20
        m21 = rr02 * r01 + rr12 * r11 + rr22 * r21
        m22 = rr02 * r02 + rr12 * r12 + rr22 * r22

    e0 = r00 * dx + r10 * dy + r20 * dz
    e1 = r01 * dx + r11 * dy + r21 * dz
    e2 = r02 * dx + r12 * dy + r22 * dz

    c_rv = 0.5 * (m00 + m11 + m22 - 1.0)
    if c_rv >= 1.0:
        er0 = er1 = er2 = 0.0
    elif c_rv <= -1.0:
        rv_fb = Rotation.from_matrix(
            ((m00, m01, m02), (m10, m11, m12), (m20, m21, m22))
        ).as_rotvec()
        er0, er1, er2 = float(rv_fb[0]), float(rv_fb[1]), float(rv_fb[2])
    else:
        th = acos(c_rv)
        s_rv = 0.5 * (1.0 + th * th / 6.0) if th < 1.0e-7 else th / (2.0 * sin(th))
        er0 = s_rv * (m21 - m12)
        er1 = s_rv * (m02 - m20)
        er2 = s_rv * (m10 - m01)

    svel = stem["velocity"]
    vx_d = float(svel[0]) - float(rest_twist[0])
    vy_d = float(svel[1]) - float(rest_twist[1])
    vz_d = float(svel[2]) - float(rest_twist[2])
    v0 = r00 * vx_d + r10 * vy_d + r20 * vz_d
    v1 = r01 * vx_d + r11 * vy_d + r21 * vz_d
    v2 = r02 * vx_d + r12 * vy_d + r22 * vz_d

    avel = stem["angular_velocity"]
    wx_d = float(avel[0]) - float(rest_twist[3])
    wy_d = float(avel[1]) - float(rest_twist[4])
    wz_d = float(avel[2]) - float(rest_twist[5])
    w0 = r00 * wx_d + r10 * wy_d + r20 * wz_d
    w1 = r01 * wx_d + r11 * wy_d + r21 * wz_d
    w2 = r02 * wx_d + r12 * wy_d + r22 * wz_d

    # k3 = 45*I - 33*outer(ob, ob); p3 = (1.2 + 45*dt)*I + (-0.55 - 33*dt)*outer(ob, ob)
    p_iso = 1.2 + 45.0 * dt_f
    p_ani = -0.55 - 33.0 * dt_f
    p00 = p_iso + p_ani * ob0 * ob0
    p01 = p_ani * ob0 * ob1
    p02 = p_ani * ob0 * ob2
    p11 = p_iso + p_ani * ob1 * ob1
    p12 = p_ani * ob1 * ob2
    p22 = p_iso + p_ani * ob2 * ob2

    ob_e = ob0 * e0 + ob1 * e1 + ob2 * e2
    ke0 = 45.0 * e0 - 33.0 * ob_e * ob0
    ke1 = 45.0 * e1 - 33.0 * ob_e * ob1
    ke2 = 45.0 * e2 - 33.0 * ob_e * ob2

    pv0 = p00 * v0 + p01 * v1 + p02 * v2
    pv1 = p01 * v0 + p11 * v1 + p12 * v2
    pv2 = p02 * v0 + p12 * v1 + p22 * v2

    rf0 = -(ke0 + pv0)
    rf1 = -(ke1 + pv1)
    rf2 = -(ke2 + pv2)
    rt0 = -(0.05 * er0 + p_rot * w0)
    rt1 = -(0.05 * er1 + p_rot * w1)
    rt2 = -(0.05 * er2 + p_rot * w2)

    kt0 = k_tau[0][0] * rt0 + k_tau[0][1] * rt1 + k_tau[0][2] * rt2
    kt1 = k_tau[1][0] * rt0 + k_tau[1][1] * rt1 + k_tau[1][2] * rt2
    kt2 = k_tau[2][0] * rt0 + k_tau[2][1] * rt1 + k_tau[2][2] * rt2

    b0 = rf0 - (p00 * kt0 + p01 * kt1 + p02 * kt2)
    b1 = rf1 - (p01 * kt0 + p11 * kt1 + p12 * kt2)
    b2 = rf2 - (p02 * kt0 + p12 * kt1 + p22 * kt2)

    (h00, h01, h02), (h10, h11, h12), (h20, h21, h22) = h_mat
    a00 = 1.0 + p00 * h00 + p01 * h10 + p02 * h20
    a01 = p00 * h01 + p01 * h11 + p02 * h21
    a02 = p00 * h02 + p01 * h12 + p02 * h22
    a10 = p01 * h00 + p11 * h10 + p12 * h20
    a11 = 1.0 + p01 * h01 + p11 * h11 + p12 * h21
    a12 = p01 * h02 + p11 * h12 + p12 * h22
    a20 = p02 * h00 + p12 * h10 + p22 * h20
    a21 = p02 * h01 + p12 * h11 + p22 * h21
    a22 = 1.0 + p02 * h02 + p12 * h12 + p22 * h22

    c00 = a11 * a22 - a12 * a21
    c01 = a12 * a20 - a10 * a22
    c02 = a10 * a21 - a11 * a20
    det = a00 * c00 + a01 * c01 + a02 * c02
    inv_det = 1.0 / det
    c10 = a21 * a02 - a22 * a01
    c11 = a00 * a22 - a02 * a20
    c12 = a20 * a01 - a00 * a21
    c20 = a01 * a12 - a02 * a11
    c21 = a10 * a02 - a00 * a12
    c22 = a00 * a11 - a01 * a10

    wb0 = (c00 * b0 + c10 * b1 + c20 * b2) * inv_det
    wb1 = (c01 * b0 + c11 * b1 + c21 * b2) * inv_det
    wb2 = (c02 * b0 + c12 * b1 + c22 * b2) * inv_det

    tb0 = (b11_inv[0][0] * rt0 + b11_inv[0][1] * rt1 + b11_inv[0][2] * rt2) - (
        g_mat[0][0] * wb0 + g_mat[0][1] * wb1 + g_mat[0][2] * wb2
    )
    tb1 = (b11_inv[1][0] * rt0 + b11_inv[1][1] * rt1 + b11_inv[1][2] * rt2) - (
        g_mat[1][0] * wb0 + g_mat[1][1] * wb1 + g_mat[1][2] * wb2
    )
    tb2 = (b11_inv[2][0] * rt0 + b11_inv[2][1] * rt1 + b11_inv[2][2] * rt2) - (
        g_mat[2][0] * wb0 + g_mat[2][1] * wb1 + g_mat[2][2] * wb2
    )

    fx = r00 * wb0 + r01 * wb1 + r02 * wb2
    fy = r10 * wb0 + r11 * wb1 + r12 * wb2
    fz = r20 * wb0 + r21 * wb1 + r22 * wb2 + 9.81 * (0.018 + stem_mass)
    tx = r00 * tb0 + r01 * tb1 + r02 * tb2
    ty = r10 * tb0 + r11 * tb1 + r12 * tb2
    tz = r20 * tb0 + r21 * tb1 + r22 * tb2
    return (float(fx), float(fy), float(fz)), (float(tx), float(ty), float(tz))


@lru_cache(maxsize=32)
def _remnant_coefficients(mass, dt):
    """Only the response coefficients are constant across steps of a cut stem."""
    rate = np.sqrt(BENDING_STIFFNESS / mass)
    return rate**2, 2 * rate + dt * rate**2, (1 + dt * rate) ** 2


def remnant_wrench(
    stem, rest_cut, dt, mass, inertia, *, rest_rotation=_STILL_ROTATION, rest_twist=_STILL_TWIST
):
    """Critical spring/damper in the stem's rest frame; contact still acts through PhysX."""
    r_mat = np.asarray(_stem_rotation_rows(stem), dtype=float)
    rr_mat = _as_rot_mat(rest_rotation)
    # RUABench reports the cut-face pose and the COM velocity. Evaluate the spring
    # at that same COM so a tilted stem cannot turn gravity compensation into an orbit.
    error = (
        np.asarray(stem["position"], dtype=float)
        - np.asarray(rest_cut, dtype=float)
        + r_mat[:, 2] * (STEM_LENGTH * 0.5)
        - rr_mat[:, 2] * (STEM_LENGTH * 0.5)
    )
    velocity = np.asarray(stem["velocity"], dtype=float) - np.asarray(rest_twist[:3], dtype=float)
    # The conveyor translates without rotating. Skip identity transforms on that path.
    if rest_rotation is not _STILL_ROTATION:
        error = rr_mat.T @ error
        velocity = rr_mat.T @ velocity
    stiffness, damping, denominator = _remnant_coefficients(mass, dt)
    acceleration = -(stiffness * error + damping * velocity)
    force = mass * acceleration / denominator
    if rest_rotation is not _STILL_ROTATION:
        force = rr_mat @ force
    force[2] += mass * 9.81

    # Apply the damped response in the actual body frame, including the curved
    # lateral's products of inertia and gyroscopic torque.
    angular_rate = 36.0  # rad/s natural frequency of the unloaded bending mode
    omega = r_mat.T @ np.asarray(stem["angular_velocity"], dtype=float)
    relative_omega = omega
    if any(rest_twist[3:]):
        relative_omega = omega - r_mat.T @ np.asarray(rest_twist[3:], dtype=float)
    relative_rotation = r_mat if rest_rotation is _STILL_ROTATION else rr_mat.T @ r_mat
    alpha = (
        -(
            angular_rate**2 * _rotvec_from_matrix(relative_rotation)
            + (2 * angular_rate + dt * angular_rate**2) * relative_omega
        )
        / (1 + dt * angular_rate) ** 2
    )
    i_omega = inertia @ omega
    torque_b = inertia @ alpha + np.array(
        (
            omega[1] * i_omega[2] - omega[2] * i_omega[1],
            omega[2] * i_omega[0] - omega[0] * i_omega[2],
            omega[0] * i_omega[1] - omega[1] * i_omega[0],
        ),
        dtype=float,
    )
    t = r_mat @ torque_b
    return (float(force[0]), float(force[1]), float(force[2])), (
        float(t[0]),
        float(t[1]),
        float(t[2]),
    )
