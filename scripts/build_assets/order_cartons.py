"""Rebuild the approved W-U14 carton variant and seed-layout defaults.

Run from the repository root: python -m scripts.build_assets.order_cartons.
Uses existing assets only; never modifies their shared source geometry.
"""

import json
import os
from pathlib import Path

import yaml
from pxr import Gf, Usd, UsdGeom, UsdPhysics

from scripts.build_assets.inspection_cartons import build


def main():
    R = Path(__file__).resolve().parents[2]
    P = R / "rbench/task/config/W-U14/task.yaml"
    D = yaml.safe_load(P.read_text())
    build(
        "artvip_order_380_open",
        140,
        scale=(0.38 / 0.14, 0.28 / 0.065, 0.2 / 0.085),
        rotate_z=0,
        mass_kg=0.4,
        kinematic=True,
    )
    root = P.parent
    box = (
        R
        / "assets/models/containers/inspection_carton/variants/artvip_order_380_open/v1/parameters.yaml"
    )
    items = [
        ("stock0", "objects/food_can/variants/tomato_soup/v2"),
        ("stock1", "objects/food_can/variants/tuna_fish/v1"),
        ("stock2", "objects/food_box/variants/gelatin/v1"),
        ("stock3", "objects/food_box/variants/pudding/v1"),
        ("stock4", "containers/soda_bottle/variants/recovery_juice/v2"),
    ]
    entities = [
        e
        for e in D["entities"]
        if e["entity_id"] != "carrier2"
        and not e["entity_id"].startswith(
            ("stock_box", "stock0", "stock1", "stock2", "stock3", "stock4")
        )
    ]
    for i in range(2):
        entities.append(
            {
                "entity_id": f"stock_box{i}",
                "role": "static",
                "position": [-0.28, -0.36 if i == 0 else 0.36, 0.8],
                "asset": os.path.relpath(box, root),
                "parameters": {"contact_target": True, "support_contacts": []},
            }
        )
    for n, rel in items:
        entities.append(
            {
                "entity_id": n,
                "role": "movable",
                "position": [-0.23, 0, 0.9],
                "asset": os.path.relpath(R / "assets/models" / rel / "parameters.yaml", root),
            }
        )
    all_items = ["part0", "part1", "part2", *[n for n, _ in items]]
    positions = [
        (x, y)
        for bx, by in [(-0.28, -0.36), (-0.28, 0.36)]
        for x, y in [(bx - 0.09, by), (bx + 0.09, by), (bx, by - 0.075), (bx, by + 0.075)]
    ]
    source_audit = []
    for e in entities:
        n = e["entity_id"]
        if n == "order_screen":
            e["position"] = [-0.23, 0, 0.8]
            e.setdefault("parameters", {})["initial_orientation_wxyz"] = [1, 0, 0, 0]
        if n not in all_items:
            continue
        path = (root / e["asset"]).resolve()
        recipe = yaml.safe_load(path.read_text())
        usd = (path.parent / recipe["parameters"]["usd_path"]).resolve()
        s = Usd.Stage.Open(str(usd))
        boxes = []
        for prim in s.Traverse():
            if not prim.HasAPI(UsdPhysics.CollisionAPI):
                continue
            ext = UsdGeom.Boundable.ComputeExtentFromPlugins(
                UsdGeom.Boundable(prim), Usd.TimeCode.Default()
            )
            if not ext:
                raise ValueError(n + " unsupported collider " + str(prim.GetPath()))
            boxes.append(
                Gf.BBox3d(
                    Gf.Range3d(Gf.Vec3d(ext[0]), Gf.Vec3d(ext[1])),
                    UsdGeom.XformCache().GetLocalToWorldTransform(prim),
                ).ComputeAlignedRange()
            )
        if not boxes:
            raise ValueError(n + " no collider")
        zmin = min(b.GetMin()[2] for b in boxes)
        floor = 0.8 + 0.0015 * (0.2 / 0.085)
        x, y = positions[all_items.index(n)]
        e["position"] = [x, y, floor - zmin + 0.001]
        e.setdefault("parameters", {}).update(
            support_contacts=["carrier0", "carrier1", "stock_box0", "stock_box1"],
            robot_contact=True,
        )
        if n == "part2":
            e["parameters"].update(mesh_attachment_radius_m=0.02, mesh_attachment_min_cells=1)
        source_audit.append(
            {
                "id": n,
                "asset": str(path.relative_to(R)),
                "collider_min_z": zmin,
                "root_z": e["position"][2],
                "shape_count": len(boxes),
            }
        )
    D["entities"] = entities
    D["parameters"]["return_to_source_box"] = True
    D["parameters"]["search_boxes"] = {
        "container_ids": ["stock_box0", "stock_box1"],
        "target_ids": ["part0", "part1", "part2"],
        "distractor_ids": [n for n, _ in items],
        "count_range": [6, 8],
        "slots_m": [[-0.09, 0], [0.09, 0], [0, -0.075], [0, 0.075]],
        "jitter_m": 0.002,
    }
    # Clear box rim (1.0m) before transporting or approaching; original order timings untouched.
    for step in D["expert"]["steps"][0]["repeat"]["steps"]:
        settings = step.setdefault("settings", {})
        settings["transport_height_m"] = 1.22
        settings["retreat_height_m"] = 1.23
        settings["approach_clearance_m"] = 0.25
        settings["gripper_yaw_rad"] = 0
        settings["descent_linear_axis"] = "z"
        settings["lift_linear_axis"] = "z"
        if step["skill"] == "grasp":
            settings.pop("delivery_bounds_xy_m", None)
            settings["lift_contact_completion"] = True
            for name in ("part1", "part2"):
                step.setdefault("settings_by_object", {}).setdefault(name, {})[
                    "grasp_clearance_m"
                ] = 0.037
    D["overrides"].setdefault("robot", {}).setdefault("motion", {}).update(
        attachment_spheres=1024, goal_timeout_s=60, startup_timeout_s=300
    )
    P.write_text(yaml.safe_dump(D, sort_keys=False))
    print(json.dumps(source_audit, indent=2))


if __name__ == "__main__":
    main()
