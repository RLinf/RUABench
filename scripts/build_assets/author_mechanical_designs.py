"""Offline engineered-interface assets; task.yaml owns runtime selection.

Original v1 and prior grip-only v2 assets are retained. These are explicit
structural revisions with changed fit/contact behavior, not accepted variants.
"""

import argparse
import copy
import json
import math
from pathlib import Path

import yaml
from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade

from rbench.env.scene.scene_types import EntitySpec
from scripts.build_assets.geometry import author
from scripts.build_assets.package import refresh_dependencies, write_json

ROOT = Path(__file__).resolve().parents[2]
PLAN = ROOT / "assets/catalog/mechanical_design_candidates.json"

CONTACTS = {
    "coupon_bridge": [
        ("carrier_grip", "parallel_jaw_grasp", "acquire"),
        ("coupon_sheet", "align_place_press_release", "bond"),
    ],
    "weight_bridge": [
        ("bridge_top", "parallel_jaw_grasp", "clear"),
        ("load_plate", "supported_placement", "park"),
    ],
    "close_half_lap": [("grip", "parallel_jaw_grasp", "acquire")],
    "gate_capture": [
        ("grip", "parallel_jaw_grasp", "install"),
        ("rail0", "panel_support", "slide"),
        ("capture_lip_neg1", "retain_open_panel", "open"),
    ],
    "support_guide": [
        ("floor", "rod_end_support", "seat"),
        ("front", "lateral_guide", "seat"),
        ("stop", "axial_stop", "seat"),
    ],
    "bridge_gasket": [
        ("handling_crossbar", "parallel_jaw_grasp", "acquire"),
        ("edge_0", "rigid_seal_support", "seat"),
    ],
    "diverter_bearing": [
        ("diverter_handle", "push_handle", "route"),
        ("diverter_blade", "ball_deflection", "route"),
        ("spindle", "bearing_rotation", "route"),
    ],
    "cup_bridge": [
        ("handle_grip", "parallel_jaw_grasp", "acquire"),
        ("cup_base", "supported_batch_catch", "catch"),
    ],
    "latch_guide": [("lid_latch_pin", "guided_translation", "latch")],
    "retaining_hook": [
        ("slot_hook_1", "mug_handle_support", "hang"),
        ("hook_round_tip", "retain_mug_handle", "release"),
    ],
    "stamp_backer": [
        ("palm_grip", "parallel_jaw_grasp", "acquire"),
        ("stamp_pad", "press_card_then_lift", "stamp"),
    ],
    "keyed_leadin": [
        ("body_insert0", "guide_keyed_piece", "insert"),
        ("body_floor", "released_support", "seat"),
    ],
}


def contact_records(entry, p):
    result = []
    for name, action, phase in CONTACTS[entry["design"]]:
        owner = "/Model/moving" if "moving_parts" in p else "/Model"
        relative = (
            "slot_hook_2/hook_round_tip"
            if entry["design"] == "retaining_hook" and name == "hook_round_tip"
            else name
        )
        result.append(
            dict(
                owner=owner,
                parts=[owner + "/" + relative + "/geometry"],
                frame="current owner local; metres; WXYZ",
                contact_surface="named primitive functional faces; not a measured point",
                action=action,
                stage=phase,
                position_m=None,
                orientation_wxyz=None,
                approach_axis=None,
                tolerance={"position_m": None, "angle_rad": None},
                consumer=None,
            )
        )
    return result


def cad_bounds(stage):
    bounds = (
        UsdGeom.BBoxCache(0, ["default", "render"], False, True)
        .ComputeWorldBound(stage.GetDefaultPrim())
        .ComputeAlignedRange()
    )
    return dict(
        bounds_min_m=list(bounds.GetMin()),
        bounds_max_m=list(bounds.GetMax()),
        dimensions_m=list(bounds.GetSize()),
    )


def material_finish(stage, component_context=""):
    """Actual PBR intent, not a metadata-only material name or friction change."""
    for prim in stage.Traverse():
        if prim.IsA(UsdShade.Shader):
            shader = UsdShade.Shader(prim)
            if shader.GetIdAttr().Get() != "UsdPreviewSurface":
                continue
            name = (component_context + "/" + str(prim.GetPath())).lower()
            if any(k in name for k in ("stamp_pad", "coupon_sheet", "edge_", "body_ring")):
                metallic, rough = 0.0, 0.75 if "coupon_sheet" not in name else 0.55
            elif any(
                k in name
                for k in ("handle", "palm_grip", "knob", "cartridge", "plug/", "socket/", "cup_")
            ):
                metallic, rough = 0.0, 0.42
            else:
                metallic, rough = 0.72, 0.28
            shader.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(metallic)
            shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(rough)
        if prim.IsA(UsdGeom.Mesh):
            mesh = UsdGeom.Mesh(prim)
            points = mesh.GetPointsAttr().Get()
            counts = mesh.GetFaceVertexCountsAttr().Get()
            indices = mesh.GetFaceVertexIndicesAttr().Get()
            uvs = []
            offset = 0
            for count in counts:
                face = [points[i] for i in indices[offset : offset + count]]
                offset += count
                normal = Gf.Cross(face[1] - face[0], face[2] - face[0])
                axes = [i for i in range(3) if i != max(range(3), key=lambda i: abs(normal[i]))]
                uvs.extend(Gf.Vec2f(p[axes[0]] / 0.005, p[axes[1]] / 0.005) for p in face)
            UsdGeom.PrimvarsAPI(mesh).CreatePrimvar(
                "st", Sdf.ValueTypeNames.TexCoord2fArray, "faceVarying"
            ).Set(uvs)


def box(name, size, center, *, color=(0.45, 0.50, 0.55), **extra):
    return dict(
        name=name,
        half_size=[s / 2 for s in size],
        position=list(center),
        color=list(color),
        **extra,
    )


def cylinder(name, radius, length, center, **extra):
    return dict(
        name=name,
        shape="cylinder",
        half_size=[radius, radius, length / 2],
        position=list(center),
        color=[0.55, 0.60, 0.65],
        **extra,
    )


def read_source(entry, root=ROOT):
    source = Path(root) / entry["source"]
    manifest = json.loads((source / "asset.json").read_text())
    if (source / "parameters.yaml").exists():
        values = yaml.safe_load((source / "parameters.yaml").read_text())
        return values["asset_id"], copy.deepcopy(values["parameters"]), manifest
    return manifest["source_asset_id"], copy.deepcopy(manifest["recipe"]["parameters"]), manifest


def engineered(entry, root=ROOT):
    asset_id, p, manifest = read_source(entry, root)
    mode = entry["design"]
    group = "moving_parts" if "moving_parts" in p else "parts"
    items = p[group]
    by_name = {x["name"]: x for x in items}
    if mode == "close_half_lap":
        # Outer 240mm panel remains unchanged; each inner face moves 9mm.
        names = ("left", "right") if "left" in by_name else ("front", "back")
        axis = 0 if names[0] == "left" else 1
        for name, sign in zip(names, (-1, 1), strict=True):
            by_name[name]["half_size"][axis] = 0.0545
            by_name[name]["position"][axis] = sign * 0.0655
    elif mode == "gate_capture":
        # Center remains vertically installable; only the opened position is captured.
        for sign in (-1, 1):
            items.append(
                box(f"capture_lip_{sign}", [0.018, 0.035, 0.006], [sign * 0.080, -0.0725, 0.046])
            )
            items.append(
                box(
                    f"capture_support_{sign}",
                    [0.006, 0.035, 0.015],
                    [sign * 0.086, -0.0725, 0.0355],
                )
            )
    elif mode == "support_guide":
        # Keep 54mm outside width and 12mm bearing height; reduce bore to 30mm.
        for name, sign in (("front", -1), ("back", 1)):
            by_name[name]["half_size"][1] = 0.006
            by_name[name]["position"][1] = sign * 0.021
    elif mode == "bridge_gasket":
        old = by_name["handling_insert"]
        items.remove(old)
        for sign in (-1, 1):
            items.append(
                box(
                    f"handling_leg_{sign}",
                    [0.004, 0.024, 0.040],
                    [sign * 0.010, 0, 0.020],
                    color=old["color"],
                )
            )
        items.append(
            box("handling_crossbar", [0.024, 0.024, 0.010], [0, 0, 0.045], color=old["color"])
        )
    elif mode == "diverter_bearing":
        axis = p["axis"]
        q = by_name["diverter_link"]["orientation_wxyz"]
        # A real spindle connects the previously separate high lever to the blade.
        items.append(
            cylinder("spindle", 0.016, 0.132, [a * 0.074 for a in axis], orientation_wxyz=q)
        )
        fixed = p.setdefault("fixed_parts", [])
        rotation = Gf.Rotation(Gf.Quatd(q[0], Gf.Vec3d(*q[1:])))
        for name, size, position in (
            ("bearing_pedestal", [0.010, 0.012, 0.124], [0.035, 0, 0.070]),
            ("bearing_bracket", [0.018, 0.012, 0.012], [0.029, 0, 0.132]),
        ):
            fixed.append(
                box(name, size, rotation.TransformDir(Gf.Vec3d(*position)), orientation_wxyz=q)
            )
        for i in range(24):
            angle = math.tau * i / 24
            r = 0.020
            # Rotate the bearing ring with the actual tilted spindle axis.
            local = Gf.Vec3d(r * math.cos(angle), r * math.sin(angle), 0.132)
            rot = Gf.Rotation(Gf.Quatd(q[0], Gf.Vec3d(*q[1:])))
            center = rot.TransformDir(local)
            orient = rot * Gf.Rotation(Gf.Vec3d(0, 0, 1), math.degrees(angle))
            qq = orient.GetQuat()
            fixed.append(
                box(
                    f"bearing_{i}",
                    [0.006, 0.0055, 0.012],
                    center,
                    orientation_wxyz=[qq.GetReal(), *qq.GetImaginary()],
                )
            )
    elif mode == "cup_bridge":
        items.remove(by_name["handle"])
        for name, size, pos in [
            ("handle_top", [0.180, 0.024, 0.008], [0.120, 0, 0.066]),
            ("handle_bottom", [0.180, 0.024, 0.008], [0.120, 0, 0.024]),
            ("handle_root", [0.012, 0.024, 0.034], [0.036, 0, 0.045]),
            ("handle_grip", [0.012, 0.024, 0.034], [0.204, 0, 0.045]),
        ]:
            items.append(box(name, size, pos, color=[0.55, 0.28, 0.12]))
        p["grasp_local_offset_m"] = [0.204, 0, 0.045]
    elif mode == "latch_guide":
        fixed = p.setdefault("fixed_parts", [])
        for sign in (-1, 1):
            fixed.append(box(f"guide_side_{sign}", [0.040, 0.008, 0.026], [0, sign * 0.020, 0]))
            fixed.append(box(f"guide_cap_{sign}", [0.040, 0.032, 0.008], [0, 0, sign * 0.009]))
        items.append(
            cylinder(
                "actuator_stem",
                0.003,
                0.072,
                [-0.054, 0, 0],
                orientation_wxyz=[math.sqrt(0.5), 0, math.sqrt(0.5), 0],
            )
        )
    elif mode == "retaining_hook":
        for name in ("slot_hook_0", "slot_hook_1", "slot_hook_2"):
            items.remove(by_name[name])
        items += [
            cylinder("slot_hook_0", 0.004, 0.130, [0.043, 0.050, 0.065]),
            cylinder(
                "slot_hook_1",
                0.003,
                0.070,
                [0.043, 0.022, 0.115],
                orientation_wxyz=[math.sqrt(0.5), math.sqrt(0.5), 0, 0],
            ),
            cylinder("slot_hook_2", 0.003, 0.015, [0.043, -0.013, 0.1195]),
            dict(
                name="hook_round_tip",
                shape="sphere",
                half_size=[0.003] * 3,
                position=[0.043, -0.013, 0.127],
                color=[0.55, 0.60, 0.65],
            ),
        ]
    elif mode == "stamp_backer":
        items.clear()
        items += [
            box(
                "stamp_pad",
                [0.064, 0.064, 0.006],
                [0, 0, -0.005],
                color=[0.12, 0.14, 0.16],
                physics_material={"static_friction": 1, "dynamic_friction": 1},
            ),
            box("backing_plate", [0.064, 0.064, 0.010], [0, 0, 0.003]),
            cylinder("neck", 0.008, 0.028, [0, 0, 0.022]),
            box(
                "palm_grip",
                [0.032, 0.032, 0.034],
                [0, 0, 0.053],
                color=[0.55, 0.28, 0.12],
                physics_material={"static_friction": 1.5, "dynamic_friction": 1.5},
            ),
        ]
    elif mode == "coupon_bridge":
        items.clear()
        items += [
            box("coupon_sheet", [0.040, 0.040, 0.004], [0, 0, -0.018], color=[0.76, 0.79, 0.73])
        ]
        for sign in (-1, 1):
            items.append(
                box(f"carrier_leg_{sign}", [0.004, 0.020, 0.028], [sign * 0.011, 0, -0.002])
            )
        items.append(box("carrier_grip", [0.030, 0.020, 0.008], [0, 0, 0.016]))
        for item in items:
            item["physics_material"] = {"static_friction": 0.5, "dynamic_friction": 0.5}
        # Deliberate candidate mass: 1400 kg/m3 sheet + 7800 kg/m3 metal carrier.
        p["mass_kg"] = (0.040 * 0.040 * 0.004) * 1400 + (
            0.004 * 0.020 * 0.028 * 2 + 0.030 * 0.020 * 0.008
        ) * 7800
    elif mode == "weight_bridge":
        items.remove(by_name["grip"])
        for sign in (-1, 1):
            items.append(box(f"bridge_leg_{sign}", [0.004, 0.028, 0.020], [sign * 0.010, 0, 0.002]))
        items.append(box("bridge_top", [0.024, 0.028, 0.008], [0, 0, 0.016]))
        p["mass_kg"] = (
            0.040 * 0.040 * 0.012 + 0.004 * 0.028 * 0.020 * 2 + 0.024 * 0.028 * 0.008
        ) * 2700
    elif mode == "keyed_leadin":
        pass  # Tapered mesh patches below; lower keyed profile is preserved.
    else:
        raise ValueError(mode)
    for key in ("parts", "moving_parts", "fixed_parts"):
        for item in p.get(key, []):
            item["name"] = item["name"].replace("-", "neg")
    p["usd_path"] = "asset.usd"
    # Geometry changes invalidate inherited box inertia estimates. The native
    # backend derives it from the explicit new mass and actual collider shapes.
    p.pop("inertia_diagonal_kg_m2", None)
    p.pop("principal_axes_wxyz", None)
    p.pop("center_of_mass_m", None)
    return asset_id, p, manifest


def leadin(stage, path, half):
    """2mm top mouth relief only; lower 42mm and support plane unchanged."""
    prim = stage.GetPrimAtPath(path)
    if not prim.IsA(UsdGeom.Cube):
        raise ValueError(path)
    h = half
    points = [
        Gf.Vec3f(sx * (h[0] - inset), sy * (h[1] - inset), z)
        for z, inset in ((-h[2], 0), (h[2] - 0.002, 0), (h[2], 0.002))
        for sx, sy in ((-1, -1), (1, -1), (1, 1), (-1, 1))
    ]
    faces = [[3, 2, 1, 0], [8, 9, 10, 11]] + [
        [layer + i, layer + (i + 1) % 4, layer + (i + 1) % 4 + 4, layer + i + 4]
        for layer in (0, 4)
        for i in range(4)
    ]
    mesh = UsdGeom.Mesh.Define(stage, path)
    mesh.ClearXformOpOrder()
    mesh.CreatePointsAttr(points)
    mesh.CreateFaceVertexCountsAttr([len(f) for f in faces])
    mesh.CreateFaceVertexIndicesAttr([i for f in faces for i in f])
    mesh.CreateSubdivisionSchemeAttr("none")
    mesh.CreateExtentAttr([Gf.Vec3f(*[-x for x in h]), Gf.Vec3f(*h)])
    UsdPhysics.MeshCollisionAPI.Apply(prim).CreateApproximationAttr("convexHull")


def build(entry, root=ROOT):
    root = Path(root)
    folder = root / entry["output"]
    if folder.exists():
        raise FileExistsError(folder)
    asset_id, p, old = engineered(entry, root)
    kind = old.get("recipe", {}).get("kind", asset_id.split("/")[-1])
    folder.mkdir(parents=True)
    author(
        folder / "asset.usd", EntitySpec(entry["id"], entry["role"], asset_id, (0, 0, 0), p), kind
    )
    stage = Usd.Stage.Open(str(folder / "asset.usd"))
    if entry["design"] == "retaining_hook":
        # Retain identical analytic shapes/world transforms, but put the cap
        # under the legacy contact scope too. No scorer or geometry change.
        source = "/Model/moving/hook_round_tip"
        parent = "/Model/moving/slot_hook_2"
        target = parent + "/hook_round_tip"
        cache = UsdGeom.XformCache()
        local = (
            cache.GetLocalToWorldTransform(stage.GetPrimAtPath(source))
            * cache.GetLocalToWorldTransform(stage.GetPrimAtPath(parent)).GetInverse()
        )
        if not Sdf.CopySpec(stage.GetRootLayer(), source, stage.GetRootLayer(), target):
            raise RuntimeError("cannot preserve rounded hook contact scope")
        shape = UsdGeom.Xformable(stage.GetPrimAtPath(target))
        shape.ClearXformOpOrder()
        shape.AddTransformOp(opSuffix="contact_scope").Set(local)
        stage.RemovePrim(source)
    if entry["design"] == "keyed_leadin":
        for part in p["moving_parts"]:
            if part["name"].startswith("body_insert"):
                leadin(stage, "/Model/moving/" + part["name"] + "/geometry", part["half_size"])
    material_finish(stage)
    stage.GetRootLayer().Save()
    measured_bounds = cad_bounds(stage)
    if "half_size" in p:
        # Native half_size is an origin-centred conservative envelope, not
        # half of an offset object's total span. Preserve its 2D/3D convention.
        p["half_size"] = [
            round(
                max(
                    abs(measured_bounds["bounds_min_m"][i]), abs(measured_bounds["bounds_max_m"][i])
                ),
                9,
            )
            for i in range(len(p["half_size"]))
        ]
    (folder / "parameters.yaml").write_text(
        yaml.safe_dump(dict(asset_id=asset_id, parameters=p), sort_keys=False)
    )
    acceptance = dict.fromkeys(("collision_overlay", "functions", "robot_video"), "not_checked")
    write_json(
        folder / "metadata.json",
        {
            "geometry": {
                **measured_bounds,
                "frame": "asset local; metres; +Z up; WXYZ",
                "design": entry["design"],
                "source": entry["source"],
                "change": entry["change"],
                **(
                    {
                        "logical_part_paths": {
                            "hook_round_tip": "/Model/moving/slot_hook_2/hook_round_tip"
                        }
                    }
                    if entry["design"] == "retaining_hook"
                    else {}
                ),
                "mesh_patch": "2mm top-only insert lead-in"
                if entry["design"] == "keyed_leadin"
                else None,
            },
            "physics": {
                "mass_kg": p.get("mass_kg"),
                "inertia": "native cooking from current shapes/mass, unverified",
                "collision": "explicit separate parts; visual shapes are collision shapes unless marked noncolliding",
            },
            "visual": {
                "attributes": {
                    "design": entry["design"],
                    "texture": "inherited solid material intents",
                    "color": "inherited/component-specific",
                },
                "finish_status": "geometry preview only; RTX appearance pending",
            },
            "active": {
                "contact_records": contact_records(entry, p),
                "contact_proposal": {
                    "owner": "/Model/moving" if "moving_parts" in p else "/Model",
                    "position_m": None,
                    "orientation_wxyz": None,
                    "tolerance_m": None,
                    "consumer": None,
                },
                "configured_grasp_heuristics": {
                    k: v for k, v in p.items() if k.startswith("grasp_")
                },
            },
            "passive": {"functions": entry["functions"], "limits": entry["limits"]},
            "acceptance": acceptance,
            "source": "Original RBench procedural revision",
            "license": "Apache-2.0",
            "author_script": "scripts/build_assets/author_mechanical_designs.py",
        },
    )
    write_json(
        folder / "asset.json",
        {
            "schema": "rbench.asset.v2",
            "asset_id": entry["id"],
            "category": Path(entry["output"]).parts[2],
            "version": int(folder.name.removeprefix("v")),
            "units": "m_kg_s",
            "usd": "asset.usd",
            "parameters": "parameters.yaml",
            "metadata": "metadata.json",
            "files": ["asset.usd", "parameters.yaml", "metadata.json"],
            "author_script": "scripts/build_assets/author_mechanical_designs.py",
            "provenance": {"source": entry["source"], "license": "Apache-2.0"},
            "acceptance": acceptance,
        },
    )
    refresh_dependencies(folder / "asset.json")
    return folder


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, default=PLAN)
    args = parser.parse_args()
    entries = json.loads(args.plan.read_text())["assets"]
    if any((ROOT / e["output"]).exists() for e in entries):
        parser.error("existing candidate; use a new explicit version plan, never overwrite")
    for entry in entries:
        print(build(entry))


if __name__ == "__main__":
    main()
