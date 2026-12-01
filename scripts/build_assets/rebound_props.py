"""Author the single-ball rebound apparatus with open sight lines."""

import argparse
import json
import math
from pathlib import Path


def visuals(repo, library):
    import bpy

    from scripts.build_assets.household import bevel, box, export, material, mesh

    bpy.context.scene.world = None
    steel = material("Brushed stainless steel", (0.48, 0.51, 0.54), metallic=0.85, roughness=0.32)
    blue = material("Molded rebound face", (0.06, 0.27, 0.37), roughness=0.48)
    rubber = material("Rubber feet", (0.025, 0.035, 0.04), roughness=0.8)

    def clear():
        bpy.ops.object.select_all(action="SELECT")
        bpy.ops.object.delete(use_global=False)

    def tube(name, points, radius, finish):
        curve = bpy.data.curves.new(name, "CURVE")
        curve.dimensions = "3D"
        curve.bevel_depth = radius
        curve.bevel_resolution = 3
        curve.use_fill_caps = True
        spline = curve.splines.new("POLY")
        spline.points.add(len(points) - 1)
        for dest, point in zip(spline.points, points):
            dest.co = (*point, 1)
        obj = bpy.data.objects.new(name, curve)
        bpy.context.collection.objects.link(obj)
        curve.materials.append(finish)
        bpy.ops.object.select_all(action="DESELECT")
        obj.select_set(True)
        bpy.context.view_layer.objects.active = obj
        bpy.ops.object.convert(target="MESH")
        return bpy.context.object

    clear()
    outline = [
        (-0.070, 0.012),
        (0.070, 0.012),
        (0.085, 0.027),
        (0.085, 0.106),
        (0.075, 0.120),
        (-0.075, 0.120),
        (-0.085, 0.106),
        (-0.085, 0.027),
    ]
    points = [(x, y, z) for x in (-0.006, 0.006) for y, z in outline]
    faces = [tuple(reversed(range(8))), tuple(range(8, 16))]
    faces += [(i, (i + 1) % 8, (i + 1) % 8 + 8, i + 8) for i in range(8)]
    panel = mesh("Panel", points, faces, blue)
    bevel(panel, 0.003)
    objects = [panel]
    for label, y in (("LeftFoot", -0.062), ("RightFoot", 0.062)):
        path = [
            (-0.056, 0),
            (0.013, 0),
            (0.013, 0.004),
            (-0.005, 0.006),
            (-0.014, 0.027),
            (-0.022, 0.027),
            (-0.013, 0.005),
            (-0.056, 0.004),
        ]
        points = [(x, y + side, z) for side in (-0.008, 0.008) for x, z in path]
        faces = [tuple(reversed(range(8))), tuple(range(8, 16))]
        faces += [(i, (i + 1) % 8, (i + 1) % 8 + 8, i + 8) for i in range(8)]
        foot = mesh(label, points, faces, rubber)
        bevel(foot, 0.001)
        objects.append(foot)
    objects.append(
        tube(
            "HandleLoop",
            [(0, -0.022, 0.125), (0, -0.022, 0.150), (0, 0.022, 0.150), (0, 0.022, 0.125)],
            0.0055,
            steel,
        )
    )
    export(objects, library / "rebound_board_refined", "visual.usdc")

    clear()
    objects = [box("Floor", (0.105, 0.105, 0.002), (0, 0, 0.002), blue, 0.0015)]
    for z in (0.012, 0.046):
        objects.append(
            tube(
                "BasketRail",
                [
                    (-0.099, -0.101, z),
                    (-0.099, 0.090, z),
                    (-0.090, 0.099, z),
                    (0.090, 0.099, z),
                    (0.099, 0.090, z),
                    (0.099, -0.101, z),
                ],
                0.0015,
                steel,
            )
        )
    for i in range(12):
        value = -0.095 + i * 0.0173
        for x in (-0.099, 0.099):
            objects.append(
                tube("BasketWire", [(x, value, 0.004), (x, value, 0.046)], 0.0012, steel)
            )
        objects.append(
            tube("BasketWire", [(value, 0.099, 0.004), (value, 0.099, 0.046)], 0.0012, steel)
        )
    objects.append(box("EntryLip", (0.105, 0.002, 0.003), (0, -0.103, 0.003), blue, 0.001))
    export(objects, library / "rebound_collector_wire", "visual.usdc")

    clear()
    plate = box(
        "RollingSurface", (0.175, 0.040, 0.008), (0.075, 0, -math.tan(0.24) * 0.075), steel, 0.002
    )
    plate.rotation_euler[1] = 0.24
    objects = [plate]
    for y in (-0.044, 0.044):
        rail = box(
            "SideGuide",
            (0.175, 0.004, 0.012),
            (0.075 + math.sin(0.24) * 0.012, y, -math.tan(0.24) * 0.075 + math.cos(0.24) * 0.012),
            blue,
            0.003,
        )
        rail.rotation_euler[1] = 0.24
        objects.append(rail)
    for x in (-0.065, 0.17):
        top = -math.tan(0.24) * x - 0.008
        for y in (-0.033, 0.033):
            objects.append(tube("SupportLeg", [(x, y, -0.113), (x, y, top)], 0.006, steel))
        objects.append(box("RubberFoot", (0.018, 0.052, 0.003), (x, 0, -0.110), rubber, 0.002))
    export(objects, library / "rebound_ramp_single", "visual.usdc")


def assemble(repo, library):
    import copy

    import yaml
    from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade

    for name, original, dynamic in [
        ("rebound_board_refined", "rebound_board_mesh", True),
        ("rebound_collector_wire", "rebound_collector_mesh", False),
        ("rebound_ramp_single", "rebound_ramp_mesh", False),
    ]:
        folder = library / name
        data = copy.deepcopy(yaml.safe_load((library / original / "parameters.yaml").read_text()))
        parameters = data["parameters"]
        source = Usd.Stage.Open(str(library / original / "asset.usd"))
        source.GetRootLayer().Export(str(folder / "asset.usd"))
        stage = Usd.Stage.Open(str(folder / "asset.usd"))
        for prim in stage.Traverse():
            if prim.HasAPI(UsdPhysics.CollisionAPI):
                UsdPhysics.CollisionAPI(prim).CreateCollisionEnabledAttr(False)
            if prim.IsA(UsdGeom.Boundable):
                UsdGeom.Imageable(prim).MakeInvisible()
        stage.RemovePrim("/Model/Visual")
        visual = UsdGeom.Xform.Define(stage, "/Model/Visual").GetPrim()
        visual.GetReferences().AddReference("visual.usdc")

        def collision(prim, material=None):
            UsdPhysics.CollisionAPI.Apply(prim).CreateCollisionEnabledAttr(True)
            if prim.IsA(UsdGeom.Mesh):
                UsdPhysics.MeshCollisionAPI.Apply(prim).CreateApproximationAttr(
                    "convexHull" if dynamic else "none"
                )
            prim.CreateAttribute("physxCollision:contactOffset", Sdf.ValueTypeNames.Float).Set(
                0.001
            )
            prim.CreateAttribute("physxCollision:restOffset", Sdf.ValueTypeNames.Float).Set(0)
            if material:
                UsdShade.MaterialBindingAPI.Apply(prim).Bind(
                    UsdShade.Material(stage.GetPrimAtPath(material)), materialPurpose="physics"
                )

        for prim in Usd.PrimRange(visual):
            if not prim.IsA(UsdGeom.Mesh):
                continue
            label = prim.GetParent().GetName()
            if dynamic:
                if label == "Panel":
                    collision(prim, "/Model/face/Material")
                elif label in {"LeftFoot", "RightFoot"}:
                    collision(prim, "/Model/foot/Material")
            else:
                collision(
                    prim,
                    "/Model/slope/Material"
                    if original == "rebound_ramp_mesh"
                    and label.startswith(("RollingSurface", "SideGuide"))
                    else None,
                )
        if dynamic:
            for label, y, z, axis, height in [
                ("Bar", 0, 0.15, "Y", 0.044),
                ("LeftPost", -0.022, 0.1375, "Z", 0.025),
                ("RightPost", 0.022, 0.1375, "Z", 0.025),
            ]:
                geom = UsdGeom.Cylinder.Define(stage, "/Model/HandleCollision/" + label)
                geom.CreateAxisAttr(axis)
                geom.CreateRadiusAttr(0.0055)
                geom.CreateHeightAttr(height)
                xform = UsdGeom.Xformable(geom)
                xform.ClearXformOpOrder()
                xform.AddTranslateOp().Set(Gf.Vec3d(0, y, z))
                UsdGeom.Imageable(geom).MakeInvisible()
                collision(geom.GetPrim(), "/Model/handle/Material")
            parameters["half_size"] = [0.056, 0.085, 0.078]
            parameters["parts"][0].update(
                half_size=[0.035, 0.070, 0.014], position=[-0.0215, 0, 0.014]
            )
        elif name == "rebound_collector_wire":
            parameters["interior_half_size"] = [0.0975, 0.0975, 0.046]
            parameters["half_size"] = [0.105, 0.105, 0.025]
            parameters["support_height_m"] = 0.004
        if not dynamic:
            xform = UsdGeom.Xformable(visual)
            xform.AddOrientOp().Set(Gf.Quatf(math.sqrt(0.5), Gf.Vec3f(0, 0, -math.sqrt(0.5))))
        parameters["usd_path"] = "asset.usd"
        (folder / "parameters.yaml").write_text(yaml.safe_dump(data, sort_keys=False))
        (folder / "SOURCE.json").write_text(
            json.dumps(
                {
                    "authoring": "scripts/build_assets/rebound_props.py",
                    "source": "Original fitted meshes",
                    "units": "m_kg_s",
                    "license": "Project source license",
                    "collision": "Matched visible meshes; separate handle cylinders preserve the opening",
                },
                indent=2,
            )
            + "\n"
        )
        for prim in list(stage.Traverse()):
            if prim.GetTypeName() == "DomeLight":
                prim.SetActive(False)
        stage.GetRootLayer().Save()

    import shutil

    folder = library / "rebound_gate_single"
    shutil.copytree(library / "rebound_gate_mesh", folder, dirs_exist_ok=True)
    stage = Usd.Stage.Open(str(folder / "asset.usd"))
    for root in ("/Model/fixed/Visual", "/Model/moving/Visual"):
        UsdGeom.Xformable(stage.GetPrimAtPath(root)).AddOrientOp().Set(
            Gf.Quatf(math.sqrt(0.5), Gf.Vec3f(0, 0, math.sqrt(0.5)))
        )
    for prim in list(stage.Traverse()):
        if prim.GetTypeName() == "DomeLight":
            prim.SetActive(False)
    stage.GetRootLayer().Save()
    data = yaml.safe_load((folder / "parameters.yaml").read_text())
    for group in ("fixed_parts", "moving_parts"):
        for part in data["parameters"][group]:
            x, y, z = part["position"]
            part["position"] = [-y, x, z]
            x, y, z = part["half_size"]
            part["half_size"] = [y, x, z]
    data["parameters"]["half_size"].reverse()
    (folder / "parameters.yaml").write_text(yaml.safe_dump(data, sort_keys=False))
    (folder / "SOURCE.json").write_text(
        json.dumps(
            {
                "authoring": "scripts/build_assets/rebound_props.py",
                "source": "Task-local rotation of rebound_gate_mesh; shared source unchanged",
                "units": "m_kg_s",
            },
            indent=2,
        )
        + "\n"
    )


def main():
    import sys

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["visuals", "assemble"])
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument(
        "--library",
        type=Path,
        required=True,
        help="Offline workspace for candidate geometry and inputs",
    )
    args = parser.parse_args(sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else None)
    sys.path.insert(0, str(args.repo.resolve()))
    if args.library.resolve().is_relative_to(args.repo.resolve() / "assets"):
        parser.error("--library must be an offline workspace outside production assets")
    (visuals if args.stage == "visuals" else assemble)(args.repo.resolve(), args.library.resolve())


if __name__ == "__main__":
    main()
