"""Author C-TR-03 visual variants around its existing native physics contract.

Requires bpy and pxr. New visuals/handle colliders are candidates, not accepted
robot grasps. Existing native body/joint paths and task behavior are preserved.
"""

import argparse
import copy
import itertools
import json
from pathlib import Path

import bpy
import yaml
from pxr import Gf, Usd, UsdGeom, UsdPhysics

from scripts.build_assets.blender_parts import box, cylinder, empty, material

ROOT = Path(__file__).resolve().parents[2]
ASSETS = ROOT / "assets"
PANELS = ["slab", "shaker", "raised", "beadboard", "fluted"]
HANDLES = ["round_bar", "square_bar", "bow_bar", "t_bar", "knob"]
FINISHES = ["walnut", "oak", "cream", "charcoal", "sage"]
COLORS = {
    "walnut": (0.26, 0.12, 0.055),
    "oak": (0.58, 0.38, 0.19),
    "cream": (0.78, 0.74, 0.63),
    "charcoal": (0.045, 0.055, 0.065),
    "sage": (0.25, 0.36, 0.28),
}


def native_record(kind, role, parameters):
    index = json.loads((ASSETS / "catalog/native.json").read_text())
    return next(
        r
        for r in index["assets"]
        if r["recipe"] == dict(kind=kind, role=role, parameters=parameters)
    )


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2) + "\n")


def make_visual(parameters, panel, handle, finish, path):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    wood_texture = (
        ASSETS / f"shared/textures/design_drawer_slab_square_bar_{finish}_v2_design_finish.png"
    )
    if not wood_texture.exists() and finish == "walnut":
        wood_texture = ASSETS / "shared/textures/design_drawer_slab_square_bar_v2_design_finish.png"
    mat = material(
        "Finish",
        COLORS[finish],
        roughness=0.48,
        texture=wood_texture if wood_texture.exists() and finish in ["walnut", "oak"] else None,
    )
    interior = material("Interior", (0.60, 0.44, 0.27), roughness=0.55)
    metal = material(
        "HandleMetal",
        (0.25, 0.27, 0.30) if finish == "charcoal" else (0.52, 0.42, 0.25),
        metallic=0.8,
        roughness=0.3,
    )
    fixed, moving = empty("fixed"), empty("moving")
    for group, parent in [("fixed_parts", fixed), ("moving_parts", moving)]:
        for p in parameters[group]:
            if p["name"] == "handle":
                continue
            box(
                p["name"],
                [2 * v for v in p["half_size"]],
                p["position"],
                mat if group == "fixed_parts" or p["name"] == "front" else interior,
                parent,
                bevel=0.0008,
            )
    # Decorative panel elements face -X. Noncollision decoration is explicitly reported.
    if panel == "shaker":
        for y in [-0.079, 0.079]:
            box(f"Stile_{y}", (0.005, 0.018, 0.073), (-0.109, y, 0.035), mat, moving, 0.0007)
        for z in [0.006, 0.064]:
            box(f"Rail_{z}", (0.005, 0.14, 0.012), (-0.109, 0, z), mat, moving, 0.0007)
    elif panel == "raised":
        box("RaisedPanel", (0.006, 0.143, 0.05), (-0.11, 0, 0.035), mat, moving, 0.002)
    elif panel in ["beadboard", "fluted"]:
        for i in range(15):
            y = -0.081 + i * 0.0116
            box(
                f"Rib_{i}",
                (0.004, 0.003 if panel == "beadboard" else 0.006, 0.07),
                (-0.109, y, 0.035),
                mat,
                moving,
                0.001,
            )
    grip = parameters["handle_offset_m"]
    handle_objects = []

    def bar(name, size, pos):
        obj = box(name, size, pos, metal, moving, bevel=0.001)
        handle_objects.append(obj)

    def rod(name, radius, length, pos, axis):
        obj = cylinder(name, radius, length, pos, metal, moving, axis)
        handle_objects.append(obj)

    x, y, z = grip
    if handle in ["round_bar", "square_bar", "bow_bar"]:
        for sign in [-1, 1]:
            rod(f"Mount_{sign}", 0.003, 0.023, (x + 0.011, sign * 0.024, z), "X")
        if handle == "round_bar":
            rod("Grip", 0.0035, 0.062, (x, 0, z), "Y")
        elif handle == "square_bar":
            bar("Grip", (0.007, 0.062, 0.007), (x, 0, z))
        else:
            for i in range(9):
                yy = -0.028 + i * 0.007
                xx = x - 0.004 * (1 - (yy / 0.028) ** 2)
                bar(f"Bow_{i}", (0.006, 0.008, 0.007), (xx, yy, z))
    elif handle == "t_bar":
        rod("Stem", 0.003, 0.023, (x + 0.011, 0, z), "X")
        rod("Grip", 0.004, 0.045, (x, 0, z), "Y")
    else:
        rod("Stem", 0.0035, 0.023, (x + 0.011, 0, z), "X")
        rod("Knob", 0.01, 0.007, (x, 0, z), "X")
    # Lightweight visible rail strips, not ball-bearing/telescopic mechanics.
    steel = material("SlideSteel", (0.34, 0.36, 0.38), metallic=0.85, roughness=0.28)
    for sign in [-1, 1]:
        box(f"Slide_{sign}", (0.18, 0.0015, 0.009), (0, sign * 0.091, 0.02), steel, moving, 0.0004)
    bpy.context.view_layer.update()
    colliders = []
    for obj in handle_objects:
        corners = [obj.matrix_world @ __import__("mathutils").Vector(v) for v in obj.bound_box]
        lo = [min(c[i] for c in corners) for i in range(3)]
        hi = [max(c[i] for c in corners) for i in range(3)]
        colliders.append(
            (obj.name, [(a + b) / 2 for a, b in zip(lo, hi)], [(b - a) / 2 for a, b in zip(lo, hi)])
        )
    bpy.ops.wm.usd_export(
        filepath=str(path),
        root_prim_path="/Visual",
        export_materials=True,
        export_textures=False,
        relative_paths=True,
    )
    return colliders


def drawer(panel, handle, finish, parameters, record):
    name = f"{panel}_{handle}_{finish}"
    folder = ASSETS / f"models/containers/task_drawer/variants/{name}/v1"
    folder.mkdir(parents=True, exist_ok=True)
    colliders = make_visual(parameters, panel, handle, finish, folder / "visual.usd")
    source = ASSETS / record["usd"]
    stage = Usd.Stage.Open(str(source))
    stage.GetRootLayer().Export(str(folder / "asset.usd"), args={"format": "usdc"})
    stage = Usd.Stage.Open(str(folder / "asset.usd"))
    front = stage.GetPrimAtPath("/Model/moving/front")
    geometry = stage.GetPrimAtPath("/Model/moving/front/geometry")
    for op in UsdGeom.Xformable(front).GetOrderedXformOps():
        if op.GetOpType() == UsdGeom.XformOp.TypeTranslate:
            op.Set(Gf.Vec3d(-0.1, 0, 0.055))
    for op in UsdGeom.Xformable(geometry).GetOrderedXformOps():
        if op.GetOpType() == UsdGeom.XformOp.TypeScale:
            values = list(op.Get())
            values[2] = 0.06
            op.Set(Gf.Vec3d(*values))
    # Keep a 5 mm closed-state gap behind the moving floor and side edges.
    back = stage.GetPrimAtPath("/Model/fixed/back")
    back_position = next(part for part in parameters["fixed_parts"] if part["name"] == "back")[
        "position"
    ]
    for op in UsdGeom.Xformable(back).GetOrderedXformOps():
        if op.GetOpType() == UsdGeom.XformOp.TypeTranslate:
            op.Set(Gf.Vec3d(*back_position))
    # Invisible native collision geometry remains active; detailed visuals follow its body.
    for prim in list(stage.Traverse()):
        if prim.IsA(UsdGeom.Gprim):
            UsdGeom.Imageable(prim).CreateVisibilityAttr("invisible")
    handle_root = stage.GetPrimAtPath("/Model/moving/handle")
    if handle_root:
        for prim in Usd.PrimRange(handle_root):
            if prim.HasAPI(UsdPhysics.CollisionAPI):
                UsdPhysics.CollisionAPI(prim).CreateCollisionEnabledAttr(False)
    for group in ["fixed", "moving"]:
        p = UsdGeom.Xform.Define(stage, f"/Model/{group}/Visual").GetPrim()
        p.GetReferences().AddReference("visual.usd", "/Visual")
        stage.OverridePrim(
            f"/Model/{group}/Visual/" + ("moving" if group == "fixed" else "fixed")
        ).SetActive(False)
    for i, (_, center, half) in enumerate(colliders):
        cube = UsdGeom.Cube.Define(stage, f"/Model/moving/HandleCollision/c{i}")
        cube.CreateSizeAttr(2)
        cube.AddTranslateOp().Set(Gf.Vec3d(*center))
        cube.AddScaleOp().Set(Gf.Vec3f(*half))
        cube.CreateVisibilityAttr("invisible")
        UsdPhysics.CollisionAPI.Apply(cube.GetPrim())
    stage.GetRootLayer().Save()
    p = copy.deepcopy(parameters)
    p["usd_path"] = "asset.usd"
    recipe = dict(asset_id="template/slider", parameters=p)
    (folder / "parameters.yaml").write_text(yaml.safe_dump(recipe, sort_keys=False))
    meta = {
        "physics": {
            "kind": "slider",
            "joint": "/Model/slide",
            "axis": parameters["axis"],
            "travel_m": parameters["travel_m"],
            "moving_body": "/Model/moving",
            "parameters_source": "parameters.yaml",
            "validation": "not_run",
        },
        "visual": {
            "usd": "asset.usd",
            "components": {"panel": panel, "handle": handle, "finish": finish},
            "limitations": [
                "Rail strips are visual approximations",
                "Panel relief is not an independent collision surface",
            ],
        },
        "geometry": {"units": "m", "front_axis": "-X", "cabinet_size_m": [0.23, 0.216, 0.152]},
        "active": {},
        "passive": {
            "functional": {
                "handle": {
                    "base_link": "/Model/moving",
                    "frame": [[*parameters["handle_offset_m"], 1, 0, 0, 0]],
                    "approach_axis": [1, 0, 0],
                    "robot_compatibility": "Panda grasp clearance and TCP calibration unverified",
                }
            },
            "regions": {
                "interior": {
                    "base_link": "/Model/moving",
                    "shape": "box",
                    "center": [0.0, 0, 0.029],
                    "half_size": [0.092, 0.08, 0.021],
                }
            },
        },
    }
    write_json(folder / "metadata.json", meta)
    manifest = {
        "schema": "rbench.asset.v2",
        "asset_id": f"task_drawer_{name}",
        "version": 1,
        "category": "cabinet",
        "units": "m_kg_s",
        "usd": "asset.usd",
        "files": ["asset.usd", "visual.usd", "metadata.json", "parameters.yaml"],
        "provenance": {
            "source_native": record["usd"],
            "author": "scripts/build_assets/author_c_tr_03_assets.py",
            "license": "Apache-2.0; inherited texture provenance under shared/provenance",
        },
        "acceptance": {"physics": "not_run", "human": "pending", "robot_task": "not_run"},
    }
    write_json(folder / "asset.json", manifest)
    print("AUTHORED", name, flush=True)


def small_assets():
    records = {
        "buffer": "models/furniture/cuboid/variants/buffer_0009/v1/asset.usd",
        "box_a": "models/containers/open_box/variants/box_a_0007/v1/asset.usd",
        "box_b": "models/containers/open_box/variants/box_b_0008/v1/asset.usd",
        "red": "models/objects/cube/variants/red_0011/v1/asset.usd",
    }
    styles = dict(
        industrial="charcoal",
        scandinavian="oak",
        traditional="walnut",
        farmhouse="cream",
        workshop="sage",
    )
    native = json.loads((ASSETS / "catalog/native.json").read_text())["assets"]
    for role, relative in records.items():
        record = next(r for r in native if r["usd"] == relative)
        for style, finish in styles.items():
            folder = ASSETS / f"models/containers/task_props/variants/{role}_{style}/v1"
            folder.mkdir(parents=True, exist_ok=True)
            bpy.ops.wm.read_factory_settings(use_empty=True)
            bpy.ops.wm.usd_import(filepath=str(ASSETS / relative))
            mat = material(
                "Surface", (0.8, 0.025, 0.018) if role == "red" else COLORS[finish], roughness=0.45
            )
            for obj in list(bpy.data.objects):
                if obj.type != "MESH":
                    continue
                obj.data.materials.clear()
                obj.data.materials.append(mat)
                bpy.context.view_layer.objects.active = obj
                obj.select_set(True)
                bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
                mod = obj.modifiers.new("EdgeRadius", "BEVEL")
                mod.width, mod.segments = 0.0007, 3
                bpy.ops.object.modifier_apply(modifier=mod.name)
                obj.select_set(False)
            bpy.ops.wm.usd_export(
                filepath=str(folder / "visual.usd"), root_prim_path="/Visual", export_textures=False
            )
            stage = Usd.Stage.Open(str(ASSETS / relative))
            stage.GetRootLayer().Export(str(folder / "asset.usd"), args={"format": "usdc"})
            stage = Usd.Stage.Open(str(folder / "asset.usd"))
            for prim in stage.Traverse():
                if prim.IsA(UsdGeom.Gprim):
                    UsdGeom.Imageable(prim).CreateVisibilityAttr("invisible")
            visual = UsdGeom.Xform.Define(stage, "/Model/Visual")
            visual.GetPrim().GetReferences().AddReference("visual.usd", "/Visual")
            # Blender exports only visual geometry; never duplicate imported dynamics.
            for prim in Usd.PrimRange(visual.GetPrim()):
                if prim.HasAPI(UsdPhysics.CollisionAPI):
                    UsdPhysics.CollisionAPI(prim).CreateCollisionEnabledAttr(False)
                if prim.HasAPI(UsdPhysics.RigidBodyAPI):
                    UsdPhysics.RigidBodyAPI(prim).CreateRigidBodyEnabledAttr(False)
            stage.GetRootLayer().Save()
            params = copy.deepcopy(record["recipe"]["parameters"])
            params["usd_path"] = "asset.usd"
            aid = (
                "template/open_box"
                if role.startswith("box")
                else ("template/cube" if role == "red" else "template/cuboid")
            )
            (folder / "parameters.yaml").write_text(
                yaml.safe_dump(
                    dict(asset_id=aid, parameters=params),
                    sort_keys=False,
                )
            )
            metadata = dict(
                physics={
                    "kind": record["recipe"]["kind"],
                    "role": record["recipe"]["role"],
                    "parameters_source": "parameters.yaml",
                },
                visual={
                    "usd": "asset.usd",
                    "style": style,
                    "semantic_color_preserved": role == "red",
                },
                geometry={"units": "m"},
                active={},
                passive={},
            )
            if role.startswith("box"):
                metadata["passive"] = {
                    "regions": {
                        "interior": {
                            "base_link": "/Model",
                            "shape": "box",
                            "center": [0, 0, 0.03],
                            "half_size": [0.06, 0.06, 0.02],
                        }
                    }
                }
            write_json(folder / "metadata.json", metadata)
            write_json(
                folder / "asset.json",
                dict(
                    schema="rbench.asset.v2",
                    asset_id=f"task_{role}_{style}",
                    version=1,
                    category="container" if role.startswith("box") else "object",
                    units="m_kg_s",
                    usd="asset.usd",
                    files=["asset.usd", "visual.usd", "metadata.json", "parameters.yaml"],
                    provenance={"source_native": relative},
                    acceptance={"human": "pending", "physics": "not_run"},
                ),
            )
            print("AUTHORED", role, style, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--finish", choices=FINISHES)
    parser.add_argument("--small", action="store_true")
    args = parser.parse_args()
    if args.small:
        small_assets()
        return
    template = yaml.safe_load(
        (ASSETS / "scenes/warehouse/configs/warehouse_drawer.yaml").read_text()
    )
    p = next(
        e["parameters"] for e in template["instance"]["entities"] if e["entity_id"] == "drawer"
    )
    record = native_record("slider", "mechanism", p)
    # Fill the closed cabinet aperture with a physical front, leaving 3 mm clearance.
    p = copy.deepcopy(p)
    next(part for part in p["fixed_parts"] if part["name"] == "back")["position"][0] = 0.115
    front = next(part for part in p["moving_parts"] if part["name"] == "front")
    front["half_size"][2], front["position"][2] = 0.06, 0.055
    for panel, handle, finish in itertools.product(
        PANELS, HANDLES, [args.finish] if args.finish else FINISHES
    ):
        drawer(panel, handle, finish, p, record)


if __name__ == "__main__":
    main()
