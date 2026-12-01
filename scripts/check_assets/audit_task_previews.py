"""Check exported task bounds against the camera, workbench and northern wall."""

import argparse
import itertools
import json
import math
from pathlib import Path

from pxr import Gf, Usd, UsdGeom

from rbench.env.scene.assets import AssetLibrary


def audit(folder):
    evidence = json.loads((folder / "asset_bindings.json").read_text())
    config = json.loads((folder / "resolved_config.json").read_text())
    profile = config["environment"]["scene"]["workcell"]
    _, room = AssetLibrary(profile["asset_library"]).load(profile["fixtures"]["workroom"]["asset"])
    north = room["geometry"]["room_back_inner_x_m"]
    stage = Usd.Stage.Open(str(folder / "scene.usd"))
    camera = UsdGeom.Camera(stage.GetPrimAtPath("/World/AgentView"))
    inverse = UsdGeom.XformCache().GetLocalToWorldTransform(camera.GetPrim()).GetInverse()
    vertical = math.tan(math.radians(evidence["agent_camera"]["fov_deg"]) / 2)
    dimensions = config["environment"]["camera"]
    horizontal = vertical * dimensions["width"] / dimensions["height"]
    support = (
        UsdGeom.BBoxCache(0, ["default"])
        .ComputeWorldBound(stage.GetPrimAtPath("/World/Workcell/TableSupport"))
        .ComputeAlignedRange()
    )
    offscreen, behind_wall, overhang = [], [], []
    for name, bound in evidence["entity_bounds"].items():
        corners = [
            inverse.Transform(Gf.Vec3d(*p))
            for p in itertools.product(*zip(bound["min"], bound["max"]))
        ]
        if any(
            p[2] >= 0 or abs(p[0]) > -p[2] * horizontal or abs(p[1]) > -p[2] * vertical
            for p in corners
        ):
            offscreen.append(name)
        if bound["min"][0] < north - 1e-5:
            behind_wall.append(name)
        if any(
            bound["min"][axis] < support.GetMin()[axis] - 1e-5
            or bound["max"][axis] > support.GetMax()[axis] + 1e-5
            for axis in (0, 1)
        ):
            overhang.append(name)
    return {
        "task_id": evidence["task_id"],
        "outside_agent_frustum": offscreen,
        "behind_north_wall": behind_wall,
        "workbench_overhangs": overhang,
        "omissions": evidence["omissions"],
        "passed": not offscreen and not behind_wall,
        "scope": "Declared static geometry only; overhang is informational, not a support/contact certification",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    rows = [audit(p.parent) for p in sorted(args.root.glob("*/asset_bindings.json"))]
    (args.root / "geometry_audit.json").write_text(json.dumps(rows, indent=2) + "\n")
    print(
        f"Audited {len(rows)} task previews; {sum(r['passed'] for r in rows)} pass static framing/wall checks"
    )
    if not rows or not all(r["passed"] for r in rows):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
