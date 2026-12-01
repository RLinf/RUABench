"""Match the packing scene's belt geometry to its declared 0.42 m width.

Run with a USD-enabled Python. Scales the complete conveyor, including visible
geometry and all colliders; preserves the original shared conveyor asset.
"""

import json
import shutil
from pathlib import Path

from pxr import Gf, Usd, UsdGeom


def main():
    root = Path(__file__).resolve().parents[2] / "assets/scenes/warehouse/packing_conveyor"
    path = root / "asset.usd"
    temporary = root / "belt-width-fix.usd"
    shutil.copy2(path, temporary)
    stage = Usd.Stage.Open(str(temporary))
    conveyor = UsdGeom.Xformable(stage.GetPrimAtPath("/World/Workcell/conveyor"))
    scales = [
        op for op in conveyor.GetOrderedXformOps() if op.GetOpType() == UsdGeom.XformOp.TypeScale
    ]
    scale = scales[0] if scales else conveyor.AddScaleOp()
    scale.Set(Gf.Vec3f(1.5, 1, 1))
    # Mount the optical sensor outside the widened transport lane. Its old
    # position blocked the 0.375 m tray and silently removed the moving deadline.
    sensor = UsdGeom.Xformable(stage.GetPrimAtPath("/World/Workcell/infeed/root/sensor"))
    translation = next(
        op for op in sensor.GetOrderedXformOps() if op.GetOpType() == UsdGeom.XformOp.TypeTranslate
    )
    point = translation.Get()
    translation.Set(Gf.Vec3d(0.242, point[1], point[2]))
    stage.GetRootLayer().Save()
    del stage
    temporary.replace(path)
    path = root / "asset.json"
    metadata = json.loads(path.read_text())
    metadata["fixtures"]["conveyor"]["scale_xyz"] = [1.5, 1, 1]
    metadata["infeed_sensor_local_x_m"] = 0.242
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(metadata, indent=2) + "\n")
    temporary.replace(path)


if __name__ == "__main__":
    main()
