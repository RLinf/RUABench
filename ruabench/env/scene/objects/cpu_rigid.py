"""CPU rigid-body rotations for batched PhysX transforms."""

import numpy as np

from ruabench.core import fast_flags
from ruabench.core.native import load_optional

native = load_optional("_fast_kinematics")


def rigid_rotations(transforms, out):
    """Convert PhysX XYZW rows into the reusable float64 rotation buffer."""
    if (
        fast_flags.fast_tick_20hz()
        and hasattr(native, "rigid_rotations")
        and transforms.dtype == np.float32
        and transforms.ndim == 2
        and transforms.shape[1] == 7
        and transforms.flags.c_contiguous
        and transforms.flags.aligned
        and native.rigid_rotations(transforms, out)
    ):
        return

    qx = transforms[:, 3].astype(np.float64)
    qy = transforms[:, 4].astype(np.float64)
    qz = transforms[:, 5].astype(np.float64)
    qw = transforms[:, 6].astype(np.float64)
    s = 2.0 / (qw * qw + qx * qx + qy * qy + qz * qz)
    xx, yy, zz = s * qx * qx, s * qy * qy, s * qz * qz
    xy, xz, yz = s * qx * qy, s * qx * qz, s * qy * qz
    wx, wy, wz = s * qw * qx, s * qw * qy, s * qw * qz
    out[:, 0, 0] = 1.0 - (yy + zz)
    out[:, 0, 1] = xy - wz
    out[:, 0, 2] = xz + wy
    out[:, 1, 0] = xy + wz
    out[:, 1, 1] = 1.0 - (xx + zz)
    out[:, 1, 2] = yz - wx
    out[:, 2, 0] = xz - wy
    out[:, 2, 1] = yz + wx
    out[:, 2, 2] = 1.0 - (xx + yy)
