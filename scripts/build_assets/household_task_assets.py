"""Author only the USD packages owned by the nine new single-arm tasks."""

import argparse
import json
from pathlib import Path

from scripts.build_assets import author_candidate_assets as candidate_assets
from scripts.build_assets.author_candidate_assets import box
from scripts.build_assets.author_candidate_assets import write as write_candidate


def write(name, role, params, kind="compound"):
    write_candidate(name, role, params, kind)
    path = candidate_assets.LIBRARY / name / "metadata.json"
    metadata = json.loads(path.read_text())
    metadata["author_script"] = "scripts/build_assets/household_task_assets.py"
    path.write_text(json.dumps(metadata, indent=2) + "\n")


def contact_iterations(prim):
    from pxr import Sdf

    for name, count in (("solverPositionIterationCount", 32), ("solverVelocityIterationCount", 8)):
        prim.CreateAttribute("physxRigidBody:" + name, Sdf.ValueTypeNames.Int, custom=False).Set(
            count
        )


def anchor_fixed(name):
    """Use an explicit kinematic base rather than an implicit world joint frame."""
    from pxr import Sdf, Usd, UsdPhysics

    path = candidate_assets.LIBRARY / name / "asset.usd"
    stage = Usd.Stage.Open(str(path))
    UsdPhysics.RigidBodyAPI.Apply(stage.GetPrimAtPath("/Model/fixed")).CreateKinematicEnabledAttr(
        True
    )
    prim = stage.GetPrimAtPath("/Model/hinge") or stage.GetPrimAtPath("/Model/slide")
    joint = UsdPhysics.Joint(prim)
    joint.CreateBody0Rel().SetTargets([Sdf.Path("/Model/fixed")])
    stage.GetRootLayer().Save()


def flat_cylinders(name):
    """Author flat convex colliders for thin disks, retaining cylinder visuals."""
    from pxr import Sdf, Usd, UsdGeom, UsdPhysics, UsdShade

    from scripts.build_assets.geometry import cylinder_collider, physx

    path = candidate_assets.LIBRARY / name / "asset.usd"
    stage = Usd.Stage.Open(str(path))
    for prim in list(Usd.PrimRange(stage.GetDefaultPrim())):
        if not prim.IsA(UsdGeom.Cylinder) or not prim.HasAPI(UsdPhysics.CollisionAPI):
            continue
        cylinder = UsdGeom.Cylinder(prim)
        prim.RemoveAPI(UsdPhysics.CollisionAPI)
        collider = cylinder_collider(
            stage,
            str(prim.GetParent().GetPath()) + "/flat_collider",
            cylinder.GetRadiusAttr().Get(),
            cylinder.GetHeightAttr().Get() / 2,
        )
        UsdPhysics.CollisionAPI.Apply(collider)
        physx(
            collider,
            "PhysxCollisionAPI",
            {
                "physxCollision:contactOffset": (Sdf.ValueTypeNames.Float, 0.001),
                "physxCollision:restOffset": (Sdf.ValueTypeNames.Float, 0.0),
            },
        )
        material, _ = UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial("physics")
        if material:
            UsdShade.MaterialBindingAPI.Apply(collider).Bind(material, materialPurpose="physics")
    stage.GetRootLayer().Save()


def wind_assets():
    write(
        "wind_shield",
        "movable",
        dict(
            half_size=[0.05, 0.15, 0.115],
            mass_kg=0.25,
            grasp_local_offset_m=[0, 0, 0.248],
            parts=[
                box("foot", [0.05, 0.15, 0.006], [0, 0, 0.006], [0.18, 0.23, 0.29]),
                box("panel", [0.008, 0.145, 0.09], [0, 0, 0.10], [0.22, 0.45, 0.65]),
                box("handle", [0.012, 0.025, 0.018], [0, 0, 0.213], [0.75, 0.55, 0.15]),
            ],
        ),
    )
    for i in range(2):
        write(
            f"wind_light{i}",
            "movable",
            dict(
                half_size=[0.018, 0.018, 0.018],
                mass_kg=0.018,
                parts=[
                    box(
                        "block",
                        [0.018, 0.018, 0.018],
                        [0, 0, 0],
                        [0.8, 0.35 + 0.2 * i, 0.15],
                        physics_material={"static_friction": 0.08, "dynamic_friction": 0.04},
                    )
                ],
            ),
        )
    write(
        "wind_fan",
        "static",
        dict(
            half_size=[0.04, 0.10, 0.12],
            contact_target=True,
            parts=[
                box("stand", [0.04, 0.06, 0.012], [0, 0, 0.012], [0.2, 0.25, 0.3]),
                box("housing", [0.025, 0.09, 0.09], [0, 0, 0.13], [0.3, 0.35, 0.4]),
            ],
        ),
    )
    write(
        "wind_shield_pad",
        "static",
        dict(
            half_size=[0.065, 0.16, 0.002],
            support_height_m=0.004,
            contact_target=True,
            parts=[box("pad", [0.065, 0.16, 0.002], [0, 0, 0.002], [0.3, 0.38, 0.3])],
        ),
    )


def turntable_asset():
    write(
        "search_turntable",
        "mechanism",
        dict(
            axis=[0, 0, 1],
            angle_limits_rad=[-0.5, 0.5],
            initial_angle_rad=0,
            joint_stiffness=0,
            joint_damping=0.002,
            effort_limit_nm=0.1,
            mass_kg=1,
            half_size=[0.17, 0.17],
            support_height_m=0.012,
            fixed_parts=[
                box(
                    "base",
                    [0.17, 0.17, 0.006],
                    [0, 0, -0.015],
                    [0.22, 0.26, 0.3],
                    shape="cylinder",
                    collision=False,
                )
            ],
            moving_parts=[box("platform", [0.17, 0.17, 0.012], [0, 0, 0], [0.58, 0.6, 0.63])],
        ),
        "hinge",
    )
    anchor_fixed("search_turntable")
    from pxr import Usd

    path = candidate_assets.LIBRARY / "search_turntable/asset.usd"
    stage = Usd.Stage.Open(str(path))
    contact_iterations(stage.GetPrimAtPath("/Model/moving"))
    stage.GetRootLayer().Save()


def cup_assets():
    turntable_asset()
    for i in range(2):
        color = [0.18, 0.45, 0.7] if i == 0 else [0.7, 0.35, 0.18]
        write(
            f"search_cup{i}",
            "movable",
            dict(
                half_size=[0.055, 0.055, 0.065],
                mass_kg=0.10,
                grasp_local_offset_m=[0, 0, 0.152],
                parts=[
                    box("roof", [0.05, 0.05, 0.005], [0, 0, 0.095], color),
                    box("front", [0.005, 0.05, 0.045], [-0.05, 0, 0.045], color),
                    box("back", [0.005, 0.05, 0.045], [0.05, 0, 0.045], color),
                    box("left", [0.045, 0.005, 0.045], [0, -0.05, 0.045], color),
                    box("right", [0.045, 0.005, 0.045], [0, 0.05, 0.045], color),
                    box("handle", [0.012, 0.018, 0.019], [0, 0, 0.117], [0.8, 0.8, 0.78]),
                ],
            ),
        )
    write(
        "search_ball",
        "movable",
        dict(
            half_size=[0.018] * 3,
            mass_kg=0.035,
            parts=[box("ball", [0.018] * 3, [0, 0, 0], [0.95, 0.75, 0.12], shape="sphere")],
        ),
    )
    write(
        "search_bowl",
        "static",
        dict(
            half_size=[0.06, 0.06, 0.025],
            support_height_m=0.008,
            contact_target=True,
            parts=[
                box("floor", [0.06, 0.06, 0.004], [0, 0, 0.004], [0.35, 0.6, 0.4]),
                box("left", [0.005, 0.065, 0.022], [-0.065, 0, 0.022], [0.35, 0.6, 0.4]),
                box("right", [0.005, 0.065, 0.022], [0.065, 0, 0.022], [0.35, 0.6, 0.4]),
                box("front", [0.06, 0.005, 0.022], [0, -0.065, 0.022], [0.35, 0.6, 0.4]),
                box("back", [0.06, 0.005, 0.022], [0, 0.065, 0.022], [0.35, 0.6, 0.4]),
            ],
        ),
    )
    write(
        "search_pad",
        "static",
        dict(
            half_size=[0.065, 0.065, 0.002],
            support_height_m=0.004,
            contact_target=True,
            parts=[box("pad", [0.065, 0.065, 0.002], [0, 0, 0.002], [0.28, 0.3, 0.33])],
        ),
    )


GLYPHS = {
    "R": ["11110", "10001", "10001", "11110", "10100", "10010", "10001"],
    "B": ["11110", "10001", "10001", "11110", "10001", "10001", "11110"],
    "E": ["11111", "10000", "10000", "11110", "10000", "10000", "11111"],
    "N": ["10001", "11001", "11001", "10101", "10011", "10011", "10001"],
    "C": ["01111", "10000", "10000", "10000", "10000", "10000", "01111"],
    "H": ["10001", "10001", "10001", "11111", "10001", "10001", "10001"],
    "A": ["01110", "10001", "10001", "11111", "10001", "10001", "10001"],
    "X": ["10001", "10001", "01010", "00100", "01010", "10001", "10001"],
    "1": ["00100", "01100", "00100", "00100", "00100", "00100", "01110"],
    "2": ["01110", "10001", "00001", "00010", "00100", "01000", "11111"],
    "3": ["11110", "00001", "00001", "01110", "00001", "00001", "11110"],
}


def marking(symbol, height, scale=0.005):
    return [
        box(
            f"ink_{row}_{column}",
            [scale * 0.44, scale * 0.44, 0.0003],
            [(column - 2) * scale, (3 - row) * scale, height],
            [0.02, 0.02, 0.02],
            collision=False,
        )
        for row, line in enumerate(GLYPHS[symbol])
        for column, pixel in enumerate(line)
        if pixel == "1"
    ]


def feed_assets():
    for symbol in GLYPHS:
        card = symbol.isdigit()
        half = [0.026, 0.036, 0.007] if card else [0.022, 0.022, 0.022]
        write(
            "feed_" + symbol,
            "movable",
            dict(
                half_size=half,
                mass_kg=0.045 if card else 0.06,
                parts=[box("body", half, [0, 0, 0], [0.78, 0.76, 0.62])]
                + marking(symbol, half[2] + 0.0004),
            ),
        )
    write(
        "feed_slot",
        "static",
        dict(
            half_size=[0.034, 0.04, 0.005],
            support_height_m=0.006,
            contact_target=True,
            parts=[
                box("floor", [0.034, 0.04, 0.003], [0, 0, 0.003], [0.4, 0.45, 0.5]),
                box("left", [0.004, 0.04, 0.006], [-0.038, 0, 0.006], [0.3, 0.32, 0.35]),
                box("right", [0.004, 0.04, 0.006], [0.038, 0, 0.006], [0.3, 0.32, 0.35]),
            ],
        ),
    )
    clip_asset()


def clip_asset():
    write(
        "document_clip",
        "mechanism",
        dict(
            axis=[0, 1, 0],
            angle_limits_rad=[0, 1.3],
            initial_angle_rad=1.2,
            mass_kg=0.03,
            half_size=[0.165, 0.22],
            joint_stiffness=0,
            joint_damping=0.004,
            effort_limit_nm=0.1,
            handle_offset_m=[-0.15, 0, 0.04],
            excluded_collision_pairs=[["fixed/base", "moving/bar"]],
            fixed_parts=[box("base", [0.008, 0.22, 0.01], [0, 0, -0.01], [0.2, 0.22, 0.25])],
            moving_parts=[
                box("bar", [0.075, 0.22, 0.005], [-0.075, 0, 0], [0.3, 0.4, 0.65]),
                box("post", [0.008, 0.014, 0.018], [-0.15, 0, 0.022], [0.3, 0.4, 0.65]),
                box("handle", [0.012, 0.018, 0.012], [-0.15, 0, 0.04], [0.7, 0.6, 0.25]),
            ],
        ),
        "hinge",
    )
    anchor_fixed("document_clip")
    from pxr import Usd

    path = candidate_assets.LIBRARY / "document_clip/asset.usd"
    stage = Usd.Stage.Open(str(path))
    contact_iterations(stage.GetPrimAtPath("/Model/moving"))
    stage.GetRootLayer().Save()


def magnet_assets():
    floor = []
    for name, half, pos in (
        ("left", [0.08, 0.20, 0.02], [-0.12, 0, 0.02]),
        ("right", [0.12, 0.20, 0.02], [0.12, 0, 0.02]),
        ("above", [0.02, 0.105, 0.02], [-0.02, 0.095, 0.02]),
        ("below", [0.02, 0.065, 0.02], [-0.02, -0.135, 0.02]),
    ):
        floor.append(box(name, half, pos, [0.62, 0.58, 0.45]))
    walls = [
        box("wall0", [0.005, 0.065, 0.028], [-0.07, -0.135, 0.068], [0.3, 0.36, 0.42]),
        box("wall1", [0.005, 0.055, 0.028], [-0.07, 0.005, 0.068], [0.3, 0.36, 0.42]),
        box("wall2", [0.005, 0.13, 0.028], [0.09, -0.07, 0.068], [0.3, 0.36, 0.42]),
    ]
    for x in (-0.205, 0.245):
        walls.append(
            box("edge_x" + str(len(walls)), [0.005, 0.205, 0.028], [x, 0, 0.068], [0.3, 0.36, 0.42])
        )
    for y in (-0.205, 0.205):
        walls.append(
            box(
                "edge_y" + str(len(walls)),
                [0.22, 0.005, 0.028],
                [0.02, y, 0.068],
                [0.3, 0.36, 0.42],
            )
        )
    write(
        "magnet_maze",
        "static",
        dict(
            half_size=[0.23, 0.21, 0.05],
            support_height_m=0.04,
            contact_target=True,
            parts=floor
            + walls
            + [
                box(
                    "cover",
                    [0.22, 0.20, 0.002],
                    [0.02, 0, 0.102],
                    [0.7, 0.9, 0.96],
                    opacity=0,
                    visible=False,
                ),
                box(
                    "lid_left",
                    [0.003, 0.20, 0.003],
                    [-0.20, 0, 0.102],
                    [0.45, 0.55, 0.6],
                    collision=False,
                ),
                box(
                    "lid_right",
                    [0.003, 0.20, 0.003],
                    [0.24, 0, 0.102],
                    [0.45, 0.55, 0.6],
                    collision=False,
                ),
                box(
                    "lid_front",
                    [0.22, 0.003, 0.003],
                    [0.02, -0.20, 0.102],
                    [0.45, 0.55, 0.6],
                    collision=False,
                ),
                box(
                    "lid_back",
                    [0.22, 0.003, 0.003],
                    [0.02, 0.20, 0.102],
                    [0.45, 0.55, 0.6],
                    collision=False,
                ),
                box("goal_back", [0.035, 0.005, 0.008], [0.17, -0.16, 0.048], [0.2, 0.65, 0.3]),
                box("goal_side", [0.005, 0.03, 0.008], [0.21, -0.13, 0.048], [0.2, 0.65, 0.3]),
            ],
        ),
    )
    write(
        "magnet_ball",
        "movable",
        dict(
            half_size=[0.012] * 3,
            mass_kg=0.02,
            rigid_properties=dict(linear_damping=0.25, angular_damping=0.05),
            parts=[
                box(
                    "ball",
                    [0.012] * 3,
                    [0, 0, 0],
                    [0.5, 0.53, 0.57],
                    shape="sphere",
                    physics_material=dict(
                        static_friction=0.015, dynamic_friction=0.01, restitution=0.05
                    ),
                )
            ],
        ),
    )
    write(
        "magnet_wand",
        "movable",
        dict(
            half_size=[0.018, 0.018, 0.07],
            mass_kg=0.09,
            grasp_local_offset_m=[0, 0, 0.085],
            parts=[
                box(
                    "magnet",
                    [0.018, 0.018, 0.012],
                    [0, 0, -0.013],
                    [0.65, 0.15, 0.16],
                    shape="cylinder",
                ),
                box("handle", [0.012, 0.012, 0.04], [0, 0, 0.035], [0.2, 0.3, 0.65]),
            ],
        ),
    )


def rebound_assets():
    from math import cos, sin

    write(
        "rebound_collector",
        "static",
        dict(
            half_size=[0.10, 0.10, 0.035],
            support_height_m=0.004,
            contact_target=True,
            parts=[
                box("floor", [0.10, 0.10, 0.002], [0, 0, 0.002], [0.25, 0.6, 0.35]),
                box("left", [0.005, 0.10, 0.03], [-0.10, 0, 0.03], [0.25, 0.6, 0.35]),
                box("right", [0.005, 0.10, 0.03], [0.10, 0, 0.03], [0.25, 0.6, 0.35]),
                box("back", [0.10, 0.005, 0.03], [0, 0.10, 0.03], [0.25, 0.6, 0.35]),
            ],
        ),
    )

    write(
        "rebound_wall",
        "static",
        dict(
            half_size=[0.10, 0.008, 0.04],
            contact_target=True,
            parts=[box("wall", [0.10, 0.008, 0.04], [0, 0, 0.04], [0.35, 0.4, 0.45])],
        ),
    )

    write(
        "rebound_ramp",
        "static",
        dict(
            half_size=[0.23, 0.05, 0.025],
            contact_target=True,
            parts=[
                box(
                    "slope",
                    [0.23, 0.04, 0.008],
                    [0, 0, 0],
                    [0.45, 0.5, 0.55],
                    orientation_wxyz=[cos(0.12), 0, sin(0.12), 0],
                    physics_material=dict(
                        static_friction=0.03, dynamic_friction=0.02, restitution=0.1
                    ),
                )
            ],
        ),
    )
    for i in range(3):
        write(
            f"release_gate{i}",
            "mechanism",
            dict(
                axis=[0, 0, 1],
                travel_m=0.12,
                initial_position_m=0,
                half_size=[0.008, 0.06],
                mass_kg=0.04,
                joint_stiffness=500,
                joint_damping=30,
                effort_limit_n=8,
                fixed_parts=[
                    box(
                        "mast",
                        [0.006, 0.008, 0.08],
                        [0, 0.065, 0.06],
                        [0.3, 0.32, 0.35],
                        collision=False,
                    )
                ],
                moving_parts=[box("bar", [0.005, 0.045, 0.025], [0, 0, 0.02], [0.7, 0.5, 0.2])],
            ),
            "slider",
        )
        anchor_fixed(f"release_gate{i}")
    write(
        "rebound_ball",
        "movable",
        dict(
            half_size=[0.018] * 3,
            mass_kg=0.035,
            parts=[
                box(
                    "ball",
                    [0.018] * 3,
                    [0, 0, 0],
                    [0.9, 0.35, 0.2],
                    shape="sphere",
                    physics_material=dict(
                        static_friction=0.02, dynamic_friction=0.015, restitution=0.75
                    ),
                )
            ],
        ),
    )
    write(
        "rebound_board",
        "movable",
        dict(
            half_size=[0.04, 0.085, 0.075],
            mass_kg=0.22,
            grasp_local_offset_m=[0, 0, 0.16],
            parts=[
                box("foot", [0.04, 0.085, 0.005], [0, 0, 0.005], [0.25, 0.3, 0.35]),
                box(
                    "face",
                    [0.006, 0.085, 0.055],
                    [0, 0, 0.065],
                    [0.25, 0.5, 0.7],
                    physics_material=dict(
                        static_friction=0.04, dynamic_friction=0.03, restitution=0.8
                    ),
                ),
                box("handle", [0.012, 0.022, 0.018], [0, 0, 0.125], [0.7, 0.6, 0.2]),
            ],
        ),
    )


def track_assets():
    from math import cos, pi, sin

    from scripts.build_assets.author_candidate_assets import linked_asset

    parts = [box("floor", [0.29, 0.29, 0.01], [0, 0, 0.01], [0.4, 0.43, 0.46], shape="cylinder")]
    for ring, radius in enumerate((0.125, 0.275)):
        for index in range(40):
            angle = 2 * pi * index / 40
            parts.append(
                box(
                    f"rail_{ring}_{index}",
                    [0.006, 0.024, 0.015],
                    [radius * cos(angle), radius * sin(angle), 0.035],
                    [0.3, 0.34, 0.38],
                    orientation_wxyz=[cos(angle / 2), 0, 0, sin(angle / 2)],
                )
            )
    write(
        "patrol_track",
        "static",
        dict(
            half_size=[0.29, 0.29, 0.025], support_height_m=0.02, contact_target=True, parts=parts
        ),
    )
    write(
        "patrol_recovery",
        "static",
        dict(
            half_size=[0.10, 0.08, 0.025],
            support_height_m=0.008,
            contact_target=True,
            parts=[
                box("floor", [0.10, 0.08, 0.004], [0, 0, 0.004], [0.35, 0.6, 0.4]),
                box("left", [0.005, 0.085, 0.022], [-0.105, 0, 0.022], [0.35, 0.6, 0.4]),
                box("right", [0.005, 0.085, 0.022], [0.105, 0, 0.022], [0.35, 0.6, 0.4]),
                box("front", [0.10, 0.005, 0.022], [0, -0.085, 0.022], [0.35, 0.6, 0.4]),
                box("back", [0.10, 0.005, 0.022], [0, 0.085, 0.022], [0.35, 0.6, 0.4]),
            ],
        ),
    )
    bodies = [
        dict(
            name="cart",
            position=[0.2, 0, 0.855],
            parameters=dict(
                half_size=[0.06, 0.04, 0.012],
                mass_kg=0.12,
                parts=[box("body", [0.06, 0.04, 0.012], [0, 0, 0], [0.8, 0.55, 0.15])],
            ),
        )
    ]
    joints = []
    for i, (x, y) in enumerate(((-0.04, -0.045), (-0.04, 0.045), (0.04, -0.045), (0.04, 0.045))):
        p = dict(
            half_size=[0.018, 0.018, 0.018],
            mass_kg=0.012,
            parts=[
                box(
                    "tire",
                    [0.018, 0.018, 0.018],
                    [0, 0, 0],
                    [0.12, 0.15, 0.18],
                    shape="sphere",
                    physics_material=dict(static_friction=0.25, dynamic_friction=0.18),
                )
            ],
        )
        bodies.append(dict(name=f"wheel{i}", position=[0.2 + x, y, 0.84], parameters=p))
        joints.append(
            dict(
                name=f"axle{i}",
                parent="cart",
                child=f"wheel{i}",
                pivot=[x, y, -0.015],
                axis="Y",
                damping_nm_s=0.00005,
            )
        )
    linked_asset("patrol_cart", bodies, joints)
    from pxr import Gf, Usd, UsdGeom, UsdPhysics

    path = candidate_assets.LIBRARY / "patrol_cart/asset.usd"
    stage = Usd.Stage.Open(str(path))
    # Passive ball-caster bearings permit steering without four fixed axles scrubbing.
    for index in range(4):
        joint_path = f"/Model/axle{index}"
        old = UsdPhysics.Joint(stage.GetPrimAtPath(joint_path))
        parent, child = old.GetBody0Rel().GetTargets(), old.GetBody1Rel().GetTargets()
        pivot = old.GetLocalPos0Attr().Get()
        stage.RemovePrim(joint_path)
        joint = UsdPhysics.SphericalJoint.Define(stage, joint_path)
        joint.CreateBody0Rel().SetTargets(parent)
        joint.CreateBody1Rel().SetTargets(child)
        joint.CreateLocalPos0Attr(pivot)
        joint.CreateLocalPos1Attr(Gf.Vec3f(0))
        joint.CreateCollisionEnabledAttr(False)
    for body in bodies:
        prim = stage.GetPrimAtPath("/Model/" + body["name"])
        for op in UsdGeom.Xformable(prim).GetOrderedXformOps():
            if op.GetOpType() == UsdGeom.XformOp.TypeOrient:
                op.Set(Gf.Quatf(cos(pi / 4), Gf.Vec3f(0, 0, sin(pi / 4))))
            if op.GetOpType() == UsdGeom.XformOp.TypeTranslate and body["name"] != "cart":
                x, y, z = body["position"]
                op.Set(Gf.Vec3d(0.2 - y, x - 0.2, z))
    stage.GetRootLayer().Save()
    metadata_path = path.with_name("metadata.json")
    metadata = json.loads(metadata_path.read_text())
    metadata["author_script"] = "scripts/build_assets/household_task_assets.py"
    metadata["physics"] = "four passive ball casters with spherical bearings"
    metadata_path.write_text(json.dumps(metadata, indent=2) + "\n")
    write(
        "patrol_obstacle",
        "movable",
        dict(
            half_size=[0.025, 0.025, 0.025],
            mass_kg=0.16,
            parts=[box("body", [0.025] * 3, [0, 0, 0], [0.75, 0.25, 0.2])],
        ),
    )


def helmet_assets():
    from math import cos, pi, sin

    write(
        "nodding_head",
        "mechanism",
        dict(
            axis=[0, 1, 0],
            angle_limits_rad=[-0.15, 0.15],
            initial_angle_rad=0,
            half_size=[0.05, 0.05],
            mass_kg=0.12,
            joint_stiffness=2,
            joint_damping=0.15,
            effort_limit_nm=0.15,
            fixed_parts=[
                box(
                    "body",
                    [0.045, 0.055, 0.035],
                    [0, 0, -0.035],
                    [0.35, 0.55, 0.65],
                    collision=False,
                )
            ],
            moving_parts=[
                box("neck", [0.015, 0.015, 0.035], [0, 0, 0.035], [0.65, 0.6, 0.5]),
                box("head", [0.045] * 3, [0, 0, 0.08], [0.76, 0.63, 0.46], shape="sphere"),
            ],
        ),
        "hinge",
    )
    anchor_fixed("nodding_head")
    parts = [
        box("crown", [0.047, 0.047, 0.006], [0, 0, 0.075], [0.8, 0.25, 0.15]),
        box("handle", [0.012, 0.02, 0.014], [0, 0, 0.10], [0.6, 0.6, 0.25]),
    ]
    for i in range(16):
        angle = 2 * pi * i / 16
        parts.append(
            box(
                "rim" + str(i),
                [0.005, 0.012, 0.021],
                [0.055 * cos(angle), 0.055 * sin(angle), 0.043],
                [0.8, 0.25, 0.15],
                orientation_wxyz=[cos(angle / 2), 0, 0, sin(angle / 2)],
            )
        )
    write(
        "nodding_helmet",
        "movable",
        dict(
            half_size=[0.062, 0.062, 0.06],
            mass_kg=0.055,
            grasp_local_offset_m=[0, 0, 0.135],
            parts=parts,
        ),
    )


def pancake_assets():
    from math import cos, pi, sin

    from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade

    from scripts.build_assets.geometry import physx

    write(
        "pancake_hotplate",
        "static",
        dict(
            half_size=[0.10, 0.10, 0.008],
            support_height_m=0.016,
            contact_target=True,
            parts=[
                box(
                    "plate",
                    [0.1, 0.1, 0.008],
                    [0, 0, 0.008],
                    [0.13, 0.14, 0.16],
                    shape="cylinder",
                    physics_material=dict(static_friction=0.3, dynamic_friction=0.2),
                ),
                box("back_rim", [0.006, 0.07, 0.014], [0.10, 0, 0.014], [0.13, 0.14, 0.16]),
            ],
        ),
    )
    write(
        "pancake",
        "movable",
        dict(
            half_size=[0.045, 0.045, 0.012],
            mass_kg=0.06,
            parts=[
                box(
                    "body",
                    [0.045, 0.045, 0.012],
                    [0, 0, 0],
                    [0.8, 0.65, 0.38],
                    shape="cylinder",
                    physics_material=dict(static_friction=0.35, dynamic_friction=0.25),
                ),
                box(
                    "face0",
                    [0.011, 0.011, 0.0004],
                    [0, 0, -0.0124],
                    [0.9, 0.73, 0.38],
                    shape="cylinder",
                    collision=False,
                ),
                box(
                    "face1",
                    [0.011, 0.011, 0.0004],
                    [0, 0, 0.0124],
                    [0.9, 0.73, 0.38],
                    shape="cylinder",
                    collision=False,
                ),
            ],
        ),
    )
    path = candidate_assets.LIBRARY / "pancake/asset.usd"
    stage = Usd.Stage.Open(str(path))
    stage.RemovePrim("/Model/body/geometry")
    contact_iterations(stage.GetDefaultPrim())
    mesh = UsdGeom.Mesh.Define(stage, "/Model/body/geometry")
    sides = 48
    mesh.CreatePointsAttr(
        [
            Gf.Vec3f(radius * cos(2 * pi * i / sides), radius * sin(2 * pi * i / sides), z)
            for radius, z in (
                (0.012, -0.012),
                (0.045, -0.008),
                (0.045, 0.008),
                (0.012, 0.012),
            )
            for i in range(sides)
        ]
    )
    faces = [list(reversed(range(sides))), list(range(3 * sides, 4 * sides))]
    for ring in range(3):
        for i in range(sides):
            j = (i + 1) % sides
            faces.append(
                [ring * sides + i, ring * sides + j, (ring + 1) * sides + j, (ring + 1) * sides + i]
            )
    mesh.CreateFaceVertexCountsAttr([len(face) for face in faces])
    mesh.CreateFaceVertexIndicesAttr([index for face in faces for index in face])
    mesh.CreateSubdivisionSchemeAttr("none")
    UsdPhysics.CollisionAPI.Apply(mesh.GetPrim())
    UsdPhysics.MeshCollisionAPI.Apply(mesh.GetPrim()).CreateApproximationAttr("convexHull")
    material = UsdShade.Material.Get(stage, "/Model/body/Material")
    UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(material)
    UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(material, materialPurpose="physics")
    physx(
        mesh.GetPrim(),
        "PhysxCollisionAPI",
        {
            "physxCollision:contactOffset": (Sdf.ValueTypeNames.Float, 0.001),
            "physxCollision:restOffset": (Sdf.ValueTypeNames.Float, 0.0),
        },
    )
    stage.GetRootLayer().Save()
    write(
        "pancake_spatula",
        "movable",
        dict(
            half_size=[0.14, 0.056, 0.035],
            mass_kg=0.12,
            grasp_local_offset_m=[-0.08, 0, 0.07],
            parts=[
                box("handle", [0.075, 0.012, 0.012], [-0.065, 0, 0.02], [0.25, 0.3, 0.35]),
                box("grip", [0.012, 0.018, 0.022], [-0.08, 0, 0.035], [0.7, 0.55, 0.2]),
                box("blade", [0.055, 0.05, 0.003], [0.065, 0, 0.003], [0.6, 0.63, 0.67]),
                box("side_lip", [0.055, 0.003, 0.007], [0.065, -0.053, 0.010], [0.6, 0.63, 0.67]),
            ],
        ),
    )
    path = candidate_assets.LIBRARY / "pancake_spatula/asset.usd"
    stage = Usd.Stage.Open(str(path))
    stage.RemovePrim("/Model/blade/geometry")
    contact_iterations(stage.GetDefaultPrim())
    mesh = UsdGeom.Mesh.Define(stage, "/Model/blade/geometry")
    mesh.CreatePointsAttr(
        [
            Gf.Vec3f(x, y, z)
            for x, zs in ((-0.055, (0, 0.006)), (0.055, (0, 0.0006)))
            for y in (-0.05, 0.05)
            for z in zs
        ]
    )
    mesh.CreateFaceVertexCountsAttr([4] * 6)
    mesh.CreateFaceVertexIndicesAttr(
        [0, 4, 6, 2, 1, 3, 7, 5, 0, 1, 5, 4, 2, 6, 7, 3, 0, 2, 3, 1, 4, 5, 7, 6]
    )
    mesh.CreateSubdivisionSchemeAttr("none")
    UsdPhysics.CollisionAPI.Apply(mesh.GetPrim())
    UsdPhysics.MeshCollisionAPI.Apply(mesh.GetPrim()).CreateApproximationAttr("convexHull")
    material = UsdShade.Material.Get(stage, "/Model/blade/Material")
    UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(material)
    UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(material, materialPurpose="physics")
    physx(
        mesh.GetPrim(),
        "PhysxCollisionAPI",
        {
            "physxCollision:contactOffset": (Sdf.ValueTypeNames.Float, 0.001),
            "physxCollision:restOffset": (Sdf.ValueTypeNames.Float, 0.0),
        },
    )
    stage.GetRootLayer().Save()
    flat_cylinders("pancake_hotplate")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    authors = {
        "wind": wind_assets,
        "cups": cup_assets,
        "turntable": turntable_asset,
        "feed": feed_assets,
        "clip": clip_asset,
        "magnet": magnet_assets,
        "rebound": rebound_assets,
        "track": track_assets,
        "helmet": helmet_assets,
        "pancake": pancake_assets,
    }
    parser.add_argument("group", choices=[*authors, "all"])
    parser.add_argument("--library", type=Path, required=True, help="Offline authoring workspace")
    args = parser.parse_args()
    candidate_assets.LIBRARY = args.library.resolve()
    if candidate_assets.LIBRARY.is_relative_to(Path(__file__).resolve().parents[2] / "assets"):
        parser.error("--library must be outside production assets")
    for name, author in authors.items():
        if args.group == name or (args.group == "all" and name not in {"turntable", "clip"}):
            author()
