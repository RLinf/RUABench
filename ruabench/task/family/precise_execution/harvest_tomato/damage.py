"""Contact-based, latched bruise proxy for a rigid simulated tomato."""

from math import isfinite


class GripDamage:
    def __init__(self, threshold_n=3.0, duration_s=0.16):
        self.threshold_n = threshold_n
        self.duration_s = duration_s
        self.dwell_s = 0.0
        self.peak_n = 0.0
        self.damaged = False

    def update(self, forces, dt_s):
        # Bilateral squeeze is bounded by the weaker finger. The vector sum
        # would suppress precisely the opposing contact pair of interest.
        if not all(isfinite(f) and f >= 0 for f in forces) or not isfinite(dt_s) or dt_s <= 0:
            raise ValueError("expected nonnegative contact magnitudes and positive dt")
        squeeze_n = min(forces)
        self.peak_n = max(self.peak_n, squeeze_n)
        # Accumulate time under overload. An unloaded interval recovers the
        # same duration, so a single low-force tick cannot erase a long squeeze.
        if not self.damaged:
            delta = dt_s if squeeze_n > self.threshold_n else -dt_s
            self.dwell_s = max(0.0, self.dwell_s + delta)
        self.damaged |= self.dwell_s >= self.duration_s
        return self.damaged


def _fruit_mesh(fruit_prim):
    from pxr import Usd, UsdGeom

    mesh = next(
        (
            UsdGeom.Mesh(p)
            for p in Usd.PrimRange(fruit_prim)
            if p.GetName() == "fruit" and p.IsA(UsdGeom.Mesh)
        ),
        None,
    )
    if mesh is None:
        raise ValueError(f"fruit visual mesh missing under {fruit_prim.GetPath()}")
    return mesh


def restore_visual(fruit_prim):
    """Remove this episode's dent override, revealing the original referenced mesh."""
    mesh = _fruit_mesh(fruit_prim)
    if mesh.GetPrim().GetCustomDataByKey("tomatoDented"):
        mesh.GetPointsAttr().Clear()
        mesh.GetPrim().ClearCustomDataByKey("tomatoDented")


def indent_visual(fruit_prim, robot, fruit_quaternion):
    """Deform visual vertices near both contact faces once, in the fruit frame."""
    import numpy as np
    from pxr import Vt
    from scipy.spatial.transform import Rotation

    mesh = _fruit_mesh(fruit_prim)
    if mesh.GetPrim().GetCustomDataByKey("tomatoDented"):
        return
    w, x, y, z = fruit_quaternion
    axis = np.subtract(robot["left_finger_position"], robot["right_finger_position"])
    axis = Rotation.from_quat((x, y, z, w)).inv().apply(axis / np.linalg.norm(axis))
    attr = mesh.GetPointsAttr()
    points = np.array(attr.Get(), dtype=float)
    along = points @ axis
    # Source mesh diameter = 1. Use a compact smooth depression on each side.
    radial_sq = (points * points).sum(axis=1) - along * along
    weights = np.maximum(0.0, 1.0 - radial_sq / 0.26**2) ** 2
    points -= (0.09 * weights * np.sign(along))[:, None] * axis
    attr.Set(Vt.Vec3fArray.FromNumpy(points.astype(np.float32)))
    mesh.GetPrim().SetCustomDataByKey("tomatoDented", True)
