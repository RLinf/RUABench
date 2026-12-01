"""Author selected carton cubic test fixture and non-expert diagnostic configuration."""

import json
import os
from pathlib import Path

import yaml
from pxr import Usd, UsdGeom, UsdPhysics

from scripts.build_assets import read_task_profile, write_task_profile


def main():
    R = Path(__file__).resolve().parents[2]
    source = (
        R
        / "assets/selected_user_work/transport/assets/models/objects/shipping_carton/variants/polyprops_kraft_red_flat_large/v1"
    )
    out = R / "assets/models/objects/inspection_cube/variants/polyprops_kraft_65/v1"
    out.mkdir(parents=True, exist_ok=True)
    f = out / "asset.usda"
    f.unlink(missing_ok=True)
    s = Usd.Stage.CreateNew(str(f))
    root = UsdGeom.Xform.Define(s, "/Model").GetPrim()
    s.SetDefaultPrim(root)
    UsdGeom.SetStageMetersPerUnit(s, 1)
    UsdGeom.SetStageUpAxis(s, "Z")
    v = UsdGeom.Xform.Define(s, "/Model/Visual")
    v.GetPrim().GetReferences().AddReference(os.path.relpath(source / "asset.usd", out))
    v.AddScaleOp().Set((0.065 / 0.16, 0.065 / 0.065, 0.065 / 0.045))
    for p in list(s.Traverse()):
        if p.HasAPI(UsdPhysics.CollisionAPI):
            p.RemoveAPI(UsdPhysics.CollisionAPI)
        for api in [UsdPhysics.RigidBodyAPI, UsdPhysics.MassAPI]:
            if p.HasAPI(api):
                p.RemoveAPI(api)
    UsdPhysics.RigidBodyAPI.Apply(root)
    UsdPhysics.MassAPI.Apply(root).CreateMassAttr(0.08)
    c = UsdGeom.Cube.Define(s, "/Model/Collider")
    c.CreateSizeAttr(0.065)
    c.CreateVisibilityAttr("invisible")
    UsdPhysics.CollisionAPI.Apply(c.GetPrim())
    s.GetRootLayer().Save()
    (out / "parameters.yaml").write_text(
        yaml.safe_dump(
            {
                "asset_id": "template/cuboid",
                "parameters": {
                    "usd_path": "asset.usda",
                    "half_size": [0.0325] * 3,
                    "mass_kg": 0.08,
                    "robot_contact": True,
                    "support_contacts": ["outer0", "outer1", "conveyor"],
                    "grasp_local_offset_m": [0, 0, 0],
                },
            },
            sort_keys=False,
        )
    )
    (out / "asset.json").write_text(
        json.dumps(
            {
                "asset_id": "inspection_cube_polyprops_kraft_65",
                "family": "inspection_cube",
                "variant": "polyprops_kraft_65",
                "version": 1,
                "usd": "asset.usda",
                "parameters": "parameters.yaml",
                "dependencies": [os.path.relpath(source / "asset.usd", out)],
                "provenance": {
                    "source_manifest": os.path.relpath(source / "asset.json", out),
                    "changes": "Independent65mm cube variant of selected paper parcel; original visual materials retained. Mass80g engineering estimate.",
                },
                "acceptance": {"robot": "pending"},
            },
            indent=2,
        )
        + "\n"
    )
    (out / "metadata.json").write_text(
        json.dumps(
            {
                "geometry": {"size_m": [0.065] * 3},
                "active": {
                    "grasp": {
                        "frame": "Model",
                        "position_m": [0, 0, 0],
                        "consumer": "existinggrasp skill via grasp_local_offset_m",
                    }
                },
                "acceptance": "diagnostic only; full sorting awaits oval package",
            },
            indent=2,
        )
        + "\n"
    )
    conf = R / "rbench/task/config/C-TR-02"
    d = read_task_profile(conf / "task.yaml")
    cube = os.path.relpath(out / "parameters.yaml", conf)
    for e in d["entities"]:
        if e["entity_id"] in ["red", "blue"]:
            e["asset"] = cube
            e["position"] = [0.08, 0.1 if e["entity_id"] == "red" else -0.6, 0.879]
            e.pop("prim_path", None)
    for i, y in enumerate([0.1, -0.6, -1.3]):
        name = "artvip_large_half_open" if i == 1 else "artvip_large_open"
        d["entities"].append(
            {
                "entity_id": f"outer{i}",
                "role": "movable_container",
                "position": [0.08, y, 0.842],
                "asset": os.path.relpath(
                    R
                    / f"assets/models/containers/inspection_carton/variants/{name}/v1/parameters.yaml",
                    conf,
                ),
            }
        )
    d["expert"] = {"steps": [{"skill": "wait", "condition": {"elapsed_s": 6}}]}
    d["randomization"] = {"pickup_jitter_m": [0, 0]}
    write_task_profile(conf / "task.yaml", d, "carton_diagnostic")
    print(str(conf / "task.yaml") + " --variant carton_diagnostic")

    # Compose only the task1-specific wider-belt diagnostic.

    R = Path(__file__).resolve().parents[2]
    lib = R / "assets/selected_user_work/transport/assets"
    out = lib / "scenes/warehouse/task1_inspection"
    out.mkdir(exist_ok=True)
    p = out / "asset.usda"
    p.unlink(missing_ok=True)
    s = Usd.Stage.CreateNew(str(p))
    w = UsdGeom.Xform.Define(s, "/World/Workcell")
    w.GetPrim().GetReferences().AddReference("../conveyor/asset.usd", "/World/Workcell")
    s.SetDefaultPrim(w.GetPrim())
    UsdGeom.SetStageMetersPerUnit(s, 1)
    UsdGeom.SetStageUpAxis(s, "Z")
    for name in ["conveyor", "infeed", "chute"]:
        UsdGeom.Xformable(s.GetPrimAtPath("/World/Workcell/" + name)).AddScaleOp().Set((1.5, 1, 1))
    s.GetRootLayer().Save()
    meta = json.loads((lib / "scenes/warehouse/conveyor/asset.json").read_text())
    meta.update(
        usd="asset.usda",
        source_prim="/World/Workcell",
        asset_id="task1_inspection_wide_conveyor",
        files=["asset.usda", "asset.json"],
        dependencies=["../conveyor/asset.usd"],
    )
    meta["provenance"]["changes"] = (
        "Task1 diagnostic only, same conveyor/infeed/chute scaled1.5 in worldX (belt280→420mm). Shared source unchanged."
    )
    (out / "asset.json").write_text(json.dumps(meta, indent=2) + "\n")
    conf = R / "rbench/task/config/C-TR-02"
    profile = yaml.safe_load((lib / "scenes/warehouse/configs/warehouse_workcell.yaml").read_text())
    scene_configs = lib / "scenes/warehouse/configs"
    profile["asset_library"] = os.path.relpath(lib, scene_configs)
    profile["usd_scene"] = "scenes/warehouse/task1_inspection"
    (scene_configs / "carton_workcell.yaml").write_text(yaml.safe_dump(profile, sort_keys=False))
    scene = yaml.safe_load((lib / "scenes/warehouse/configs/warehouse_conveyor.yaml").read_text())
    scene["instance"]["workcell_path"] = "./carton_workcell.yaml"
    scene["instance"]["entities"][0]["parameters"]["half_size"][0] = 0.21
    (scene_configs / "carton_scene.yaml").write_text(yaml.safe_dump(scene, sort_keys=False))
    p = conf / "task.yaml"
    document = yaml.safe_load(p.read_text())
    d = document["variants"]["carton_diagnostic"]
    d.setdefault("defaults", {})["scene"] = os.path.relpath(
        scene_configs / "carton_scene.yaml", conf
    )
    for e in d["entities"]:
        n = e["entity_id"]
        if n.startswith("outer"):
            e["position"] = [0.1, [0.55, -0.15, -0.85][int(n[-1])], 0.844]
        if n in ["red", "blue"]:
            e["position"] = [0.1, 0.55 if n == "red" else -0.15, 0.88]
    p.write_text(
        "# Non-expert diagnostic, not final shape classification.\n"
        + yaml.safe_dump(document, sort_keys=False)
    )


if __name__ == "__main__":
    main()
