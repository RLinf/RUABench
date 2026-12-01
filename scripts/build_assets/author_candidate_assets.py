"""Author candidate-task USD assets offline. Existing shared assets are never rewritten."""

import json
from pathlib import Path

import yaml

from rbench.env.scene.scene_types import EntitySpec
from scripts.build_assets.geometry import author

ROOT = Path(__file__).resolve().parents[2]
LIBRARY = ROOT.parent / "RBench-asset-authoring"
DIGITS = ("abcdef", "bc", "abdeg", "abcdg", "bcfg", "acdfg", "acdefg", "abc", "abcdefg", "abcdfg")


def box(name, half, pos, color, **extra):
    return dict(name=name, half_size=list(half), position=list(pos), color=list(color), **extra)


def write(name, role, params, kind="compound"):
    folder = LIBRARY / name
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "asset.usd"
    # Author geometry in a separate workspace; publish reviewed bundles separately.
    assert path.resolve().is_relative_to(LIBRARY.resolve())
    author(path, EntitySpec(name, role, "template/" + kind, (0, 0, 0), params), kind)
    (folder / "parameters.yaml").write_text(
        yaml.safe_dump(
            dict(asset_id="template/" + kind, parameters={**params, "usd_path": "asset.usd"}),
            sort_keys=False,
        )
    )
    (folder / "metadata.json").write_text(
        json.dumps(
            dict(
                author_script="scripts/build_assets/author_candidate_assets.py",
                license="Apache-2.0",
                units="m_kg_s",
                physics_role=role,
                geometry="rigid compound colliders",
                annotations={
                    k: v
                    for k, v in params.items()
                    if k in ("grasp_local_offset_m", "support_height_m", "interior_half_size")
                },
            ),
            indent=2,
        )
        + "\n"
    )


def weighing_assets():
    colors = ([0.8, 0.2, 0.12], [0.12, 0.4, 0.8], [0.85, 0.65, 0.12], [0.2, 0.65, 0.35])
    for i, color in enumerate(colors):
        half = [0.022, 0.022, 0.032 + 0.003 * i]
        parts = [box("body", half, [0, 0, 0], color, shape="cylinder" if i == 1 else "box")]
        if i in (2, 3):
            parts += [
                box(
                    "band",
                    [0.0224, 0.008, 0.004],
                    [0, 0, half[2] - 0.008],
                    [0.9] * 3,
                    collision=False,
                )
            ]
        write(
            "weight_item_" + str(i),
            "movable",
            dict(
                half_size=half,
                mass_kg=0.25,
                parts=parts,
                grasp_local_offset_m=[0, 0, half[2] + 0.03],
                grasp_offset_m=half[2] + 0.03,
                place_offset_m=2 * half[2] + 0.03,
                thin_attachment_radius_m=0.016,
            ),
        )
    write(
        "staging_pad",
        "static",
        dict(
            half_size=[0.035, 0.035, 0.002],
            support_height_m=0.004,
            contact_target=True,
            parts=[box("pad", [0.035, 0.035, 0.002], [0, 0, 0.002], [0.25, 0.28, 0.3])],
        ),
    )
    parts = [box("plate", [0.07, 0.065, 0.01], [0, 0, 0.01], [0.65, 0.68, 0.7])]
    # A top-facing seven-segment display is visible in the agent camera.
    parts += [box("display", [0.04, 0.055, 0.006], [0.105, 0, 0.006], [0.025, 0.035, 0.04])]
    coords = dict(
        a=(0, 1), b=(0.5, 0.5), c=(0.5, -0.5), d=(0, -1), e=(-0.5, -0.5), f=(-0.5, 0.5), g=(0, 0)
    )
    for digit in range(3):
        for segment, (u, v) in coords.items():
            horizontal = segment in "adg"
            parts.append(
                box(
                    f"digit_{digit}_{segment}",
                    [0.006 if horizontal else 0.0012, 0.0012 if horizontal else 0.0055, 0.0004],
                    [0.105 + u * 0.015, (1 - digit) * 0.031 + v * 0.014, 0.0126],
                    [0.2, 0.95, 0.5],
                    collision=False,
                    opacity=0,
                )
            )
    write(
        "scale",
        "static",
        dict(
            half_size=[0.15, 0.065, 0.014], support_height_m=0.02, contact_target=True, parts=parts
        ),
    )
    parts = [box("floor", [0.085, 0.115, 0.004], [0, 0, 0.004], [0.38, 0.28, 0.16])]
    parts += [
        box("end" + str(i), [0.004, 0.115, 0.025], [s * 0.089, 0, 0.029], [0.5, 0.35, 0.18])
        for i, s in enumerate((-1, 1))
    ]
    parts += [
        box("side" + str(i), [0.093, 0.004, 0.025], [0, s * 0.119, 0.029], [0.5, 0.35, 0.18])
        for i, s in enumerate((-1, 1))
    ]
    write(
        "packing_bin",
        "static",
        dict(
            half_size=[0.093, 0.123, 0.054],
            interior_half_size=[0.085, 0.115, 0.046],
            support_height_m=0.008,
            contact_target=True,
            parts=parts,
        ),
    )


def balance_weight_assets():
    """Author knob weights with a continuous turned profile at one steel density."""
    from math import cos, pi, sin, sqrt

    from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade

    density, sides = 7800.0, 128
    profile = [
        (0, 0),
        (0.0175, 0),
        (0.0185, 0.001),
        (0.0185, 0.023),
        (0.018, 0.024),
        (0.016, 0.026),
        (0.009, 0.027),
        (0.008, 0.028),
        (0.008, 0.031),
        (0.011, 0.032),
        (0.012, 0.033),
        (0.012, 0.038),
        (0.011, 0.039),
        (0.002, 0.0395),
        (0, 0.0395),
    ]
    raw_volume = (
        sum(
            pi * (b[1] - a[1]) * (a[0] ** 2 + a[0] * b[0] + b[0] ** 2) / 3
            for a, b in zip(profile, profile[1:])
        )
        * sin(2 * pi / sides)
        / (2 * pi / sides)
    )

    def lathe(stage, path, rings):
        points, normals, indices, counts, loops = [], [], [], [], []
        for i, (radius, z) in enumerate(rings):
            previous, following = rings[max(0, i - 1)], rings[min(len(rings) - 1, i + 1)]
            dr, dz = following[0] - previous[0], following[1] - previous[1]
            length = sqrt(dr * dr + dz * dz) or 1
            loop = []
            for j in range(sides if radius else 1):
                angle = 2 * pi * j / sides
                loop.append(len(points))
                points.append(Gf.Vec3f(radius * cos(angle), radius * sin(angle), z))
                normals.append(
                    Gf.Vec3f(cos(angle) * dz / length, sin(angle) * dz / length, -dr / length)
                    if radius
                    else Gf.Vec3f(0, 0, -1 if i == 0 else 1)
                )
            loops.append(loop)
        for a, b in zip(loops, loops[1:]):
            for j in range(sides):
                k = (j + 1) % sides
                face = (
                    [a[0], b[k], b[j]]
                    if len(a) == 1
                    else [a[j], a[k], b[0]]
                    if len(b) == 1
                    else [a[j], a[k], b[k], b[j]]
                )
                counts.append(len(face))
                indices.extend(face)
        mesh = UsdGeom.Mesh.Define(stage, path)
        mesh.CreatePointsAttr(points)
        mesh.CreateFaceVertexCountsAttr(counts)
        mesh.CreateFaceVertexIndicesAttr(indices)
        mesh.CreateSubdivisionSchemeAttr("none")
        mesh.CreateNormalsAttr(normals)
        mesh.SetNormalsInterpolation("vertex")
        return mesh

    for i, mass in enumerate((0.2, 0.3, 0.5)):
        scale = (mass / (density * raw_volume)) ** (1 / 3)
        rings = [(r * scale, z * scale) for r, z in profile]
        half_height = rings[-1][1] / 2
        pieces = [rings[:8], rings[7:9], rings[8:]]
        records = []
        for name, section in zip(("body", "neck", "knob"), pieces):
            radius = max(r for r, _ in section)
            low, high = section[0][1], section[-1][1]
            records.append(
                box(
                    name,
                    [radius, radius, (high - low) / 2],
                    [0, 0, (low + high) / 2 - half_height],
                    [0.48, 0.5, 0.52],
                    shape="cylinder",
                    visible=False,
                )
            )
        name = f"balance_weight_{i}"
        write(
            name,
            "movable",
            dict(
                half_size=[max(r for r, _ in rings)] * 2 + [half_height],
                mass_kg=mass,
                parts=records,
                grasp_local_offset_m=[0, 0, half_height + 0.016],
                grasp_offset_m=half_height + 0.016,
                place_offset_m=2 * half_height + 0.016,
                thin_attachment_radius_m=0.010 * scale,
            ),
        )
        stage = Usd.Stage.Open((LIBRARY / name / "asset.usd").resolve().as_posix())
        visual = lathe(stage, "/Model/Visual", [(r, z - half_height) for r, z in rings])
        material = UsdShade.Material(stage.GetPrimAtPath("/Model/body/Material"))
        UsdShade.MaterialBindingAPI.Apply(visual.GetPrim()).Bind(material)
        shader = UsdShade.Shader(stage.GetPrimAtPath("/Model/body/Material/Shader"))
        shader.GetInput("roughness").Set(0.38)
        shader.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(1)
        for record, section in zip(records, pieces):
            path = "/Model/" + record["name"]
            stage.GetPrimAtPath(path + "/geometry").RemoveAPI(UsdPhysics.CollisionAPI)
            center = record["position"][2] + half_height
            closed = [(0, section[0][1]), *[(r, z) for r, z in section if r], (0, section[-1][1])]
            collider = lathe(stage, path + "/collider", [(r, z - center) for r, z in closed])
            UsdPhysics.CollisionAPI.Apply(collider.GetPrim())
            UsdPhysics.MeshCollisionAPI.Apply(collider.GetPrim()).CreateApproximationAttr(
                "convexHull"
            )
            UsdShade.MaterialBindingAPI.Apply(collider.GetPrim()).Bind(
                material, materialPurpose="physics"
            )
        stage.GetRootLayer().Save()
        metadata_path = LIBRARY / name / "metadata.json"
        metadata = json.loads(metadata_path.read_text())
        metadata.update(
            geometry="Continuous bevelled body, narrow neck and knob; three hidden convex collision sections",
            density_kg_m3=density,
            geometric_volume_m3=mass / density,
        )
        metadata_path.write_text(json.dumps(metadata, indent=2) + "\n")


def book_assets():
    for i, color in enumerate(
        ([0.75, 0.2, 0.14], [0.2, 0.4, 0.7], [0.85, 0.6, 0.15], [0.2, 0.6, 0.35], [0.55, 0.25, 0.6])
    ):
        half = [0.028, 0.018, 0.075]
        ps = [
            box("cover", half, [0, 0, 0], color),
            box(
                "pages", [0.026, 0.0183, 0.069], [0.001, 0, 0], [0.87, 0.84, 0.74], collision=False
            ),
        ]
        write(
            "book_" + str(i),
            "movable",
            dict(
                half_size=half,
                mass_kg=0.12,
                parts=ps,
                grasp_local_offset_m=[0, 0, 0.105],
                grasp_offset_m=0.105,
                place_offset_m=0.18,
                thin_attachment_radius_m=0.012,
            ),
        )
    write(
        "bookend",
        "static",
        dict(
            half_size=[0.035, 0.005, 0.055],
            contact_target=True,
            parts=[box("side", [0.035, 0.005, 0.055], [0, 0, 0.055], [0.3, 0.32, 0.35])],
        ),
    )


def leaning_book_assets():
    colors = (
        [0.75, 0.2, 0.14],
        [0.2, 0.4, 0.7],
        [0.85, 0.6, 0.15],
        [0.2, 0.6, 0.35],
        [0.55, 0.25, 0.6],
        [0.25, 0.6, 0.65],
    )
    for i, color in enumerate(colors):
        write(
            "lean_book_" + str(i),
            "movable",
            dict(
                half_size=[0.065, 0.018, 0.075],
                mass_kg=0.12,
                parts=[
                    box("cover", [0.065, 0.018, 0.075], [0, 0, 0], color),
                    box(
                        "pages",
                        [0.062, 0.0183, 0.069],
                        [0, 0, 0],
                        [0.87, 0.84, 0.74],
                        collision=False,
                    ),
                ],
                grasp_local_offset_m=[-0.06, 0, 0.02],
                grasp_offset_m=0.02,
                thin_attachment_radius_m=0.01,
            ),
        )
    write(
        "movable_bookend",
        "movable",
        dict(
            half_size=[0.1, 0.06, 0.12],
            mass_kg=0.35,
            contact_target=True,
            parts=[
                box("wall", [0.07, 0.004, 0.06], [0, 0, 0.06], [0.3, 0.32, 0.35]),
                box("base", [0.07, 0.035, 0.004], [0, 0.035, 0.004], [0.3, 0.32, 0.35]),
                box("handle_stem", [0.06, 0.008, 0.008], [-0.11, 0.035, 0.06], [0.65, 0.68, 0.7]),
                box("handle", [0.022, 0.015, 0.015], [-0.18, 0.035, 0.06], [0.65, 0.68, 0.7]),
            ],
            grasp_local_offset_m=[-0.18, 0.035, 0.085],
            grasp_offset_m=0.085,
            thin_attachment_radius_m=0.01,
        ),
    )


def imitation_assets():
    colors = ([0.8, 0.12, 0.1], [0.1, 0.65, 0.25], [0.12, 0.3, 0.85])
    for i, color in enumerate(colors):
        fixed = [box("foot", [0.05, 0.05, 0.004], [0, 0, -0.036], [0.2, 0.22, 0.24])]
        for side in (-1, 1):
            fixed.append(
                box(
                    "rail" + str(side).replace("-", "n"),
                    [0.004, 0.05, 0.012],
                    [side * 0.046, 0, -0.02],
                    [0.25, 0.27, 0.3],
                )
            )
        write(
            "tap_button_" + str(i),
            "mechanism",
            dict(
                half_size=[0.039, 0.034],
                axis=[0, 0, -1],
                travel_m=0.014,
                mass_kg=0.015,
                joint_stiffness=120,
                joint_damping=2,
                effort_limit_n=25,
                fixed_parts=fixed,
                moving_parts=[box("button", [0.039, 0.034, 0.008], [0, 0, 0], color)],
            ),
            kind="slider",
        )
    ps = [
        box("frame", [0.012, 0.14, 0.085], [0, 0, 0.085], [0.08, 0.09, 0.1]),
        box("stand", [0.04, 0.04, 0.08], [-0.02, 0, -0.08], [0.2, 0.22, 0.24]),
    ]
    for i in range(3):
        ps.append(
            box(
                "lamp" + str(i),
                [0.001, 0.029, 0.032],
                [0.0128, (1 - i) * 0.085, 0.085],
                [0.06, 0.06, 0.06],
                collision=False,
            )
        )
    write("demo_screen", "static", dict(half_size=[0.06, 0.14, 0.17], parts=ps))


def mallet_assets():
    write(
        "tap_mallet",
        "movable",
        dict(
            half_size=[0.145, 0.027, 0.025],
            mass_kg=0.08,
            parts=[
                box("handle", [0.115, 0.012, 0.01], [-0.015, 0, 0], [0.58, 0.37, 0.16]),
                box("head", [0.025, 0.027, 0.025], [0.1, 0, 0], [0.24, 0.28, 0.32]),
            ],
            grasp_local_offset_m=[-0.1, 0, 0.032],
            grasp_offset_m=0.032,
            thin_attachment_radius_m=0.01,
            attachment_spheres_limit=256,
        ),
    )
    parts = [
        box("frame", [0.012, 0.14, 0.105], [0, 0, 0.105], [0.08, 0.09, 0.1]),
        box("stand", [0.04, 0.04, 0.07], [-0.02, 0, -0.07], [0.2, 0.22, 0.24]),
    ]
    for i, color in enumerate(([0.9, 0.1, 0.08], [0.08, 0.8, 0.2], [0.1, 0.3, 0.95])):
        parts.append(
            box(
                "lamp" + str(i),
                [0.001, 0.029, 0.019],
                [0.0128, (1 - i) * 0.085, 0.065],
                color,
                collision=False,
            )
        )
    parts += [
        box(
            "demo_head",
            [0.002, 0.017, 0.009],
            [0.017, 0, 0.12],
            [0.72, 0.75, 0.78],
            collision=False,
        ),
        box(
            "demo_handle",
            [0.002, 0.003, 0.025],
            [0.017, 0, 0.15],
            [0.75, 0.5, 0.22],
            collision=False,
        ),
    ]
    write("mallet_demo_screen", "static", dict(half_size=[0.06, 0.14, 0.21], parts=parts))
    write(
        "mallet_rest",
        "static",
        dict(
            half_size=[0.14, 0.04, 0.06],
            contact_target=True,
            parts=[
                box("head_support", [0.035, 0.035, 0.0225], [0.1, 0, 0.0225], [0.36, 0.39, 0.42]),
                box("handle_support", [0.035, 0.035, 0.03], [-0.08, 0, 0.03], [0.36, 0.39, 0.42]),
            ],
        ),
    )


def balance_suspension_assets():
    """Connect the generated pan's existing three mounting pads to its hanger."""
    import math

    import numpy as np
    from pxr import Gf, Usd, UsdGeom

    folder = LIBRARY / "balance_generated"
    stage = Usd.Stage.Open(str(folder / "asset.usd"))
    mounts = (
        (0.1093, 0.1946, -0.135),
        (0.2072, 0.2486, -0.135),
        (0.2179, 0.1341, -0.135),
    )
    for pan, y in enumerate((-0.19, 0.19)):
        for index, mount in enumerate(mounts):
            start = np.array([0, y, -0.007])
            end = np.array(mount) + [0, y - 0.19, 0]
            end[2] -= 0.0003  # Seat the rod into the existing metal mounting pad.
            direction = end - start
            direction /= np.linalg.norm(direction)
            normal = np.cross(direction, [0, 0, 1])
            normal /= np.linalg.norm(normal)
            other = np.cross(direction, normal)
            radial = [
                normal * math.cos(2 * math.pi * k / 16) + other * math.sin(2 * math.pi * k / 16)
                for k in range(16)
            ]
            points = [p + 0.0018 * n for p in (start, end) for n in radial]
            points += [start, end]
            faces, normals = [], []
            for k in range(16):
                next_k = (k + 1) % 16
                faces.append((k, next_k, next_k + 16, k + 16))
                normals.extend((radial[k], radial[next_k], radial[next_k], radial[k]))
            for k in range(16):
                next_k = (k + 1) % 16
                faces.extend(((32, next_k, k), (33, k + 16, next_k + 16)))
                normals.extend((-direction,) * 3 + (direction,) * 3)
            mesh = UsdGeom.Mesh(stage.GetPrimAtPath(f"/Model/moving/Suspension{pan}_{index}"))
            mesh.GetPointsAttr().Set([Gf.Vec3f(*p) for p in points])
            mesh.GetFaceVertexCountsAttr().Set([len(f) for f in faces])
            mesh.GetFaceVertexIndicesAttr().Set([i for f in faces for i in f])
            mesh.GetNormalsAttr().Set([Gf.Vec3f(*n) for n in normals])
            mesh.SetNormalsInterpolation(UsdGeom.Tokens.faceVarying)
            mesh.CreateExtentAttr(
                [Gf.Vec3f(*np.min(points, axis=0)), Gf.Vec3f(*np.max(points, axis=0))]
            )
    stage.GetRootLayer().Save()
    source_path = folder / "SOURCE.json"
    source = json.loads(source_path.read_text(encoding="utf-8"))
    source["suspension_mounts"] = {
        "authoring": "scripts/build_assets/author_candidate_assets.py balance_suspension",
        "pan1_mount_centres_m": mounts,
        "pan0_translation_m": [0, -0.38, 0],
        "rod_radius_m": 0.0018,
        "pad_insertion_m": 0.0003,
        "method": "Measured existing mounting-pad centres, not equally spaced rim samples",
        "physics": "Existing solid rod colliders use the updated visible mesh; pan colliders, mass and joints unchanged",
    }
    source_path.write_text(json.dumps(source, indent=2) + "\n", encoding="utf-8")


def balance_assets():
    metal = [0.45, 0.48, 0.52]
    fixed = [
        box("base", [0.065, 0.07, 0.01], [0, 0, -0.22], metal),
        box("column", [0.023, 0.025, 0.1], [0, 0, -0.11], metal),
    ]
    moving = [box("beam", [0.012, 0.195, 0.006], [0, 0, 0], [0.65, 0.5, 0.2])]
    for i, sign in enumerate((-1, 1)):
        y = sign * 0.19
        moving += [
            box(f"arm{i}", [0.04, 0.008, 0.006], [0.04, y, 0], metal),
            box(f"hanger{i}", [0.008, 0.008, 0.08], [0.08, y, -0.08], metal),
            box(f"pan{i}_floor", [0.1, 0.065, 0.004], [0.2, y, -0.16], metal),
        ]
        for side in (-1, 1):
            moving += [
                box(
                    f"pan{i}_x{side}".replace("-", "n"),
                    [0.004, 0.069, 0.02],
                    [0.2 + side * 0.104, y, -0.136],
                    metal,
                ),
                box(
                    f"pan{i}_y{side}".replace("-", "n"),
                    [0.1, 0.004, 0.02],
                    [0.2, y + side * 0.069, -0.136],
                    metal,
                ),
            ]
    write(
        "balance",
        "mechanism",
        dict(
            half_size=[0.31, 0.27],
            axis=[1, 0, 0],
            angle_limits_rad=[-0.14, 0.14],
            initial_angle_rad=0,
            mass_kg=0.22,
            center_of_mass_m=[0.12, 0, -0.08],
            inertia_diagonal_kg_m2=[0.008, 0.004, 0.008],
            joint_stiffness=0,
            joint_damping=0.18,
            effort_limit_nm=2,
            fixed_parts=fixed,
            moving_parts=moving,
        ),
        kind="hinge",
    )


def recovery_assets():
    wood = [0.55, 0.34, 0.17]
    ps = [box("floor", [0.12, 0.10, 0.004], [0, 0, 0.004], wood)]
    ps += [
        box(f"wall_x{i}", [0.004, 0.10, 0.07], [s * 0.116, 0, 0.078], wood)
        for i, s in enumerate((-1, 1))
    ]
    ps += [
        box(f"wall_y{i}", [0.112, 0.004, 0.07], [0, s * 0.096, 0.078], wood)
        for i, s in enumerate((-1, 1))
    ]
    ps += [
        box("grip", [0.035, 0.02, 0.035], [-0.16, 0, 0.105], [0.25, 0.35, 0.42]),
        box("grip_mount", [0.025, 0.02, 0.012], [-0.137, 0, 0.078], wood),
    ]
    write(
        "recovery_basket",
        "movable",
        dict(
            half_size=[0.20, 0.10, 0.15],
            parts=ps,
            mass_kg=0.18,
            interior_half_size=[0.112, 0.092, 0.14],
            support_height_m=0.008,
            grasp_local_offset_m=[-0.185, 0, 0.13],
            grasp_offset_m=0.13,
            place_offset_m=0.13,
            thin_attachment_radius_m=0.02,
            contact_target=True,
        ),
    )
    write(
        "wood_bead",
        "movable",
        dict(
            half_size=[0.025] * 3,
            mass_kg=0.045,
            parts=[box("body", [0.025] * 3, [0, 0, 0], wood, shape="sphere")],
            grasp_offset_m=0.05,
            place_offset_m=0.075,
            rigid_properties=dict(linear_damping=0, angular_damping=0),
            thin_attachment_radius_m=0.012,
        ),
    )
    for i in range(2):
        ps = [
            box(
                "body",
                [0.023, 0.022, 0.027],
                [0, 0, 0],
                [0.55 + i * 0.12, 0.32 + i * 0.09, 0.12 + i * 0.06],
            ),
            box("label", [0.0234, 0.012, 0.009], [0, 0, 0.015], [0.85, 0.8, 0.67], collision=False),
        ]
        write(
            f"small_wood_box_{i}",
            "movable",
            dict(
                half_size=[0.023, 0.022, 0.027],
                parts=ps,
                mass_kg=0.06,
                grasp_local_offset_m=[0, 0, 0.057],
                grasp_offset_m=0.057,
                place_offset_m=0.084,
                thin_attachment_radius_m=0.012,
            ),
        )
    ps = [box("floor", [0.025, 0.025, 0.003], [0, 0, -0.032], [0.7, 0.74, 0.78], shape="cylinder")]
    from math import cos, pi, sin

    for i in range(8):
        angle = i * pi / 4
        ps.append(
            box(
                f"wall{i}",
                [0.003, 0.011, 0.032],
                [0.022 * cos(angle), 0.022 * sin(angle), 0],
                [0.7, 0.74, 0.78],
                orientation_wxyz=[cos(angle / 2), 0, 0, sin(angle / 2)],
            )
        )
    write(
        "protected_cup",
        "movable",
        dict(
            half_size=[0.025, 0.025, 0.035],
            mass_kg=0.065,
            parts=ps,
            grasp_offset_m=0.065,
            place_offset_m=0.1,
        ),
    )
    write(
        "recovery_pad",
        "static",
        dict(
            half_size=[0.18, 0.14, 0.002],
            support_height_m=0.004,
            contact_target=True,
            parts=[box("pad", [0.18, 0.14, 0.002], [0, 0, 0.002], [0.22, 0.35, 0.26])],
        ),
    )


def tool_assets():
    blue = [0.12, 0.32, 0.55]
    for name, hook in (("retrieval_rod", False), ("retrieval_hook", True)):
        parts = [
            box("shaft", [0.25, 0.007, 0.008], [0, -0.045, 0], blue),
            box("grip", [0.025, 0.018, 0.025], [-0.20, -0.045, 0.02], [0.2, 0.23, 0.25]),
        ]
        if hook:
            parts += [
                box("cross", [0.008, 0.052, 0.008], [0.25, 0, 0], blue),
                box("return", [0.05, 0.007, 0.008], [0.20, 0.045, 0], blue),
            ]
        write(
            name,
            "movable",
            dict(
                half_size=[0.258, 0.052, 0.05],
                parts=parts,
                mass_kg=0.09,
                grasp_local_offset_m=[-0.20, -0.045, 0.075],
                grasp_offset_m=0.075,
                place_offset_m=0.083,
                thin_attachment_radius_m=0.012,
            ),
        )
    parts = [
        box(
            "body",
            [0.06, 0.045, 0.02],
            [0, 0, 0],
            [0.6, 0.32, 0.12],
            physics_material={"static_friction": 0.4, "dynamic_friction": 0.3},
        ),
        box("leg0", [0.005, 0.004, 0.03], [0, -0.028, 0.05], [0.7, 0.7, 0.72]),
        box("leg1", [0.005, 0.004, 0.03], [0, 0.028, 0.05], [0.7, 0.7, 0.72]),
        box("handle", [0.005, 0.032, 0.005], [0, 0, 0.08], [0.7, 0.7, 0.72]),
    ]
    write(
        "handled_target",
        "movable",
        dict(
            half_size=[0.06, 0.045, 0.085],
            parts=parts,
            mass_kg=0.10,
            grasp_local_offset_m=[0, 0, 0.115],
            grasp_offset_m=0.115,
            place_offset_m=0.135,
            thin_attachment_radius_m=0.012,
        ),
    )
    write(
        "retrieval_platform",
        "static",
        dict(
            half_size=[0.28, 0.10, 0.025],
            support_height_m=0.05,
            contact_target=True,
            parts=[box("slab", [0.28, 0.10, 0.025], [0, 0, 0.025], [0.45, 0.48, 0.5])],
        ),
    )
    write(
        "tool_parking",
        "static",
        dict(
            half_size=[0.28, 0.075, 0.002],
            support_height_m=0.004,
            contact_target=True,
            parts=[box("pad", [0.28, 0.075, 0.002], [0, 0, 0.002], [0.22, 0.28, 0.32])],
        ),
    )


def storage_assets():
    wood = [0.44, 0.30, 0.18]
    grey = [0.32, 0.36, 0.4]
    fixed = [
        box("back", [0.008, 0.108, 0.075], [0.118, 0, 0.075], grey),
        box("roof", [0.126, 0.108, 0.008], [0, 0, 0.158], grey),
    ]
    for side in (-1, 1):
        fixed.append(
            box(
                "side_" + str(side).replace("-", "n"),
                [0.126, 0.008, 0.075],
                [0, side * 0.10, 0.075],
                grey,
            )
        )
    moving = [
        box("floor", [0.105, 0.09, 0.005], [0, 0, 0.005], wood),
        box("front", [0.008, 0.09, 0.04], [-0.113, 0, 0.04], wood),
        box("rear", [0.008, 0.09, 0.04], [0.097, 0, 0.04], wood),
        box("handle", [0.014, 0.03, 0.015], [-0.19, 0, 0.10], [0.65, 0.68, 0.7]),
        box("handle_mount", [0.04, 0.008, 0.025], [-0.155, 0, 0.07], [0.65, 0.68, 0.7]),
    ]
    for side in (-1, 1):
        moving.append(
            box(
                "rail_" + str(side).replace("-", "n"),
                [0.105, 0.005, 0.035],
                [0, side * 0.085, 0.04],
                wood,
            )
        )
    write(
        "tool_drawer",
        "mechanism",
        dict(
            half_size=[0.13, 0.108],
            axis=[-1, 0, 0],
            travel_m=0.23,
            initial_position_m=0,
            mass_kg=0.18,
            joint_stiffness=0,
            joint_damping=1,
            effort_limit_n=25,
            handle_offset_m=[-0.19, 0, 0.10],
            support_height_m=0.01,
            fixed_parts=fixed,
            moving_parts=moving,
        ),
        "slider",
    )
    colors = {"wrench": [0.65, 0.69, 0.73], "brush": [0.13, 0.38, 0.7], "clip": [0.7, 0.24, 0.16]}
    for name, color in colors.items():
        ps = [box("handle", [0.034, 0.012, 0.009], [0, 0, 0], color)]
        if name == "wrench":
            ps.extend(
                box("jaw" + str(i), [0.012, 0.006, 0.009], [0.035, sign * 0.014, 0], color)
                for i, sign in enumerate((-1, 1))
            )
        elif name == "brush":
            ps += [box("head", [0.012, 0.023, 0.009], [0.033, 0, 0], color)]
            ps.extend(
                box(
                    "bristle" + str(i),
                    [0.011, 0.003, 0.013],
                    [0.033, -0.018 + i * 0.009, -0.012],
                    [0.18, 0.14, 0.10],
                )
                for i in range(5)
            )
        else:
            ps.extend(
                box("jaw" + str(i), [0.017, 0.006, 0.009], [0.03, sign * 0.014, 0], color)
                for i, sign in enumerate((-1, 1))
            )
        write(
            "storage_" + name,
            "movable",
            dict(
                half_size=[0.048, 0.027, 0.025],
                parts=ps,
                mass_kg=0.065,
                grasp_local_offset_m=[-0.012, 0, 0.039],
                grasp_offset_m=0.039,
                place_offset_m=0.064,
                thin_attachment_radius_m=0.01,
            ),
        )
    ps = [box("background", [0.10, 0.065, 0.006], [0, 0, 0], [0.035, 0.045, 0.055])]
    ps += [
        box("wrench_icon", [0.065, 0.012, 0.002], [0, 0, 0.007], colors["wrench"], collision=False),
        box(
            "wrench_jaw0",
            [0.015, 0.007, 0.002],
            [0.065, -0.014, 0.007],
            colors["wrench"],
            collision=False,
        ),
        box(
            "wrench_jaw1",
            [0.015, 0.007, 0.002],
            [0.065, 0.014, 0.007],
            colors["wrench"],
            collision=False,
        ),
        box(
            "brush_icon",
            [0.065, 0.012, 0.002],
            [0, 0, 0.008],
            colors["brush"],
            collision=False,
            opacity=0,
        ),
        box(
            "brush_head",
            [0.017, 0.03, 0.002],
            [0.05, 0, 0.008],
            [0.18, 0.14, 0.10],
            collision=False,
            opacity=0,
        ),
    ]
    write("request_panel", "static", dict(half_size=[0.10, 0.065, 0.008], parts=ps))


def linked_asset(name, bodies, joints):
    from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics

    from scripts.build_assets.geometry import drive, parts, rigid, transform

    folder = LIBRARY / name
    folder.mkdir(parents=True, exist_ok=True)
    stage = Usd.Stage.Open(Sdf.Layer.CreateNew(str(folder / "asset.usd"), args={"format": "usdc"}))
    UsdGeom.SetStageUpAxis(stage, "Z")
    UsdGeom.SetStageMetersPerUnit(stage, 1)
    root = UsdGeom.Xform.Define(stage, "/Model").GetPrim()
    transform(root)
    stage.SetDefaultPrim(root)
    for body in bodies:
        path = "/Model/" + body["name"]
        prim = UsdGeom.Xform.Define(stage, path).GetPrim()
        transform(prim, body.get("position", [0, 0, 0]))
        p = body["parameters"]
        rigid(prim, p)
        parts(stage, path, p["parts"], bottle_colliders=True)
        (folder / (body["name"] + ".yaml")).write_text(
            yaml.safe_dump(
                dict(
                    asset_id="candidate/" + name + "_" + body["name"],
                    parameters={**p, "usd_path": "asset.usd", "reuse_prim": True},
                ),
                sort_keys=False,
            )
        )
    for j in joints:
        joint = UsdPhysics.RevoluteJoint.Define(stage, "/Model/" + j["name"])
        joint.CreateBody0Rel().SetTargets(["/Model/" + j["parent"]])
        joint.CreateBody1Rel().SetTargets(["/Model/" + j["child"]])
        joint.CreateLocalPos0Attr(Gf.Vec3f(*j["pivot"]))
        joint.CreateLocalPos1Attr(Gf.Vec3f(0))
        joint.CreateAxisAttr(j["axis"])
        joint.CreateCollisionEnabledAttr(False)
        if "limits_degrees" in j:
            joint.CreateLowerLimitAttr(j["limits_degrees"][0])
            joint.CreateUpperLimitAttr(j["limits_degrees"][1])
        drive(joint, True, damping=j.get("damping_nm_s", 0.001), effort=2)
    stage.GetRootLayer().Save()
    (folder / "metadata.json").write_text(
        json.dumps(
            dict(
                license="Apache-2.0",
                units="m_kg_s",
                author_script="scripts/build_assets/author_candidate_assets.py",
                physics="free rigid links with physical joints",
            ),
            indent=2,
        )
    )


def carton_assets():
    color = [0.61, 0.44, 0.25]
    base_parts = [
        box("floor", [0.085, 0.085, 0.004], [0, 0, 0], color),
        box("carry_collar", [0.020, 0.015, 0.015], [-0.11, -0.11, 0.04], color),
        box("carry_stem", [0.006, 0.006, 0.045], [-0.11, -0.11, 0.055], color),
        box("carry_grip", [0.012, 0.015, 0.02], [-0.11, -0.11, 0.09], color),
        box(
            "carry_bridge",
            [0.032, 0.007, 0.006],
            [-0.09, -0.09, 0.08],
            color,
            orientation_wxyz=[0.9238795325112867, 0, 0, 0.3826834323650898],
        ),
        box("carry_support", [0.006, 0.006, 0.042], [-0.07, -0.07, 0.038], color),
    ]
    bodies = [
        dict(
            name="base",
            parameters=dict(
                half_size=[0.135, 0.13, 0.11],
                mass_kg=0.09,
                parts=base_parts,
                grasp_local_offset_m=[-0.11, -0.11, 0.12],
                grasp_offset_m=0.12,
                carry_jointed_links=True,
                thin_attachment_radius_m=0.01,
            ),
        )
    ]
    joints = []
    for name, index, sign, axis, fold_axis in (
        ("east", 0, 1, "Y", [0, -1, 0]),
        ("west", 0, -1, "Y", [0, 1, 0]),
        ("north", 1, 1, "X", [1, 0, 0]),
        ("south", 1, -1, "X", [-1, 0, 0]),
    ):
        pivot = [0, 0, 0]
        pivot[index] = sign * 0.088
        center = [0, 0, 0]
        center[index] = sign * 0.045
        half = [0.065, 0.065, 0.003]
        half[index] = 0.045
        handle = [0, 0, 0.015]
        handle[index] = sign * 0.09
        grasp = [0, 0, 0.042]
        grasp[index] = sign * 0.09
        parts = [
            box("panel", half, center, color),
            box("grip_tab", [0.012, 0.015, 0.012], handle, [0.46, 0.31, 0.16]),
        ]
        bodies.append(
            dict(
                name=name,
                position=pivot,
                parameters=dict(
                    half_size=[0.105, 0.105, 0.03],
                    mass_kg=0.012,
                    parts=parts,
                    grasp_local_offset_m=grasp,
                    grasp_offset_m=0.042,
                    hinge_axis_local=fold_axis,
                    thin_attachment_radius_m=0.01,
                ),
            )
        )
        negative = fold_axis[0] + fold_axis[1] < 0
        joints.append(
            dict(
                name="fold_" + name,
                parent="base",
                child=name,
                axis=axis,
                pivot=pivot,
                limits_degrees=[-93, 0] if negative else [0, 93],
                damping_nm_s=0.02,
            )
        )
    linked_asset("folding_carton", bodies, joints)
    write(
        "carton_stage",
        "static",
        dict(
            half_size=[0.16, 0.19, 0.05],
            support_height_m=0.05,
            contact_target=True,
            parts=[box("stage", [0.16, 0.19, 0.05], [0, 0, 0], [0.38, 0.4, 0.42])],
        ),
    )
    fixed = [
        box("fixed_pad", [0.017, 0.008, 0.02], [-0.11, -0.086, 0.04], [0.3, 0.34, 0.38]),
        box("backstop0", [0.005, 0.022, 0.02], [-0.136, -0.11, 0.04], [0.3, 0.34, 0.38]),
        box("backstop1", [0.005, 0.022, 0.02], [-0.084, -0.11, 0.04], [0.3, 0.34, 0.38]),
    ]
    moving = [
        box("jaw", [0.017, 0.008, 0.02], [-0.11, -0.134, 0.04], [0.3, 0.34, 0.38]),
        box("fork0", [0.003, 0.026, 0.004], [-0.126, -0.115, 0.066], [0.3, 0.34, 0.38]),
        box("fork1", [0.003, 0.026, 0.004], [-0.094, -0.115, 0.066], [0.3, 0.34, 0.38]),
        box("handle", [0.017, 0.025, 0.015], [-0.05, -0.22, 0.10], [0.7, 0.72, 0.74]),
        box("stem", [0.006, 0.043, 0.006], [-0.11, -0.177, 0.04], [0.7, 0.72, 0.74]),
        box("crossbar", [0.036, 0.006, 0.006], [-0.08, -0.22, 0.04], [0.3, 0.34, 0.38]),
        box("handle_post", [0.006, 0.006, 0.03], [-0.05, -0.22, 0.07], [0.7, 0.72, 0.74]),
    ]
    write(
        "carton_fixture",
        "mechanism",
        dict(
            half_size=[0.16, 0.25],
            axis=[0, -1, 0],
            travel_m=0.11,
            initial_position_m=0,
            mass_kg=0.10,
            joint_stiffness=120,
            joint_damping=2,
            effort_limit_n=25,
            handle_offset_m=[-0.05, -0.22, 0.10],
            fixed_parts=fixed,
            moving_parts=moving,
        ),
        "slider",
    )
    (LIBRARY / "carton_fixture/fixed.yaml").write_text(
        yaml.safe_dump(
            dict(
                asset_id="candidate/carton_fixture_fixed",
                parameters=dict(
                    usd_path="asset.usd", reuse_prim=True, half_size=[0.142, 0.142, 0.06]
                ),
            ),
            sort_keys=False,
        )
    )
    parts = [box("floor", [0.137, 0.15, 0.005], [0, 0, 0], [0.3, 0.48, 0.57])]
    for i in range(2):
        for sign in (-1, 1):
            half = [0.137, 0.15, 0.025]
            half[i] = 0.004
            center = [0, 0, 0.03]
            center[i] = sign * ([0.137, 0.15][i] + 0.004)
            parts.append(
                box("wall" + str(i) + ("p" if sign > 0 else "n"), half, center, [0.3, 0.48, 0.57])
            )
    write(
        "carton_tray",
        "movable_container",
        dict(
            half_size=[0.145, 0.158, 0.055],
            mass_kg=0.23,
            support_height_m=0.005,
            interior_half_size=[0.133, 0.146, 0.13],
            parts=parts,
        ),
    )


def tower_assets():
    for name, half, color in (
        ("tower_x", [0.065, 0.02, 0.0125], [0.60, 0.42, 0.24]),
        ("tower_y", [0.02, 0.065, 0.0125], [0.65, 0.47, 0.28]),
        ("tower_target", [0.065, 0.02, 0.0125], [0.75, 0.18, 0.12]),
    ):
        write(
            name,
            "movable",
            dict(
                half_size=half,
                mass_kg=0.05,
                parts=[
                    box(
                        "block",
                        half,
                        [0, 0, 0],
                        color,
                        physics_material={"static_friction": 0.04, "dynamic_friction": 0.025},
                    )
                ],
                grasp_local_offset_m=[-0.06, 0, 0],
                grasp_offset_m=0,
                thin_attachment_radius_m=0.009,
            ),
        )


def lid_assets():
    blue = [0.16, 0.36, 0.54]
    parts = [
        box("floor", [0.13, 0.11, 0.004], [0, 0, 0.004], blue),
        box("back", [0.008, 0.118, 0.055], [0.138, 0, 0.059], blue),
        box("front", [0.008, 0.065, 0.055], [-0.138, -0.045, 0.059], blue),
    ]
    parts += [
        box("side" + str(i), [0.13, 0.008, 0.055], [0, s * 0.118, 0.059], blue)
        for i, s in enumerate((-1, 1))
    ]
    write(
        "toolbox_shell",
        "static",
        dict(
            half_size=[0.146, 0.126, 0.114],
            support_height_m=0.008,
            contact_target=True,
            parts=parts,
        ),
    )
    write(
        "toolbox_insert",
        "static",
        dict(
            half_size=[0.045, 0.025, 0.08],
            support_height_m=0.08,
            contact_target=True,
            parts=[box("tray", [0.045, 0.025, 0.04], [0, 0, 0.04], [0.42, 0.44, 0.46])],
        ),
    )
    write(
        "toolbox_lid",
        "mechanism",
        dict(
            half_size=[0.28, 0.13],
            axis=[0, 1, 0],
            angle_limits_rad=[0, 1.45],
            initial_angle_rad=0,
            mass_kg=0.05,
            center_of_mass_m=[-0.138, 0, 0],
            joint_stiffness=0,
            joint_damping=400,
            effort_limit_nm=30,
            handle_offset_m=[-0.25, 0, 0.03],
            fixed_parts=[],
            moving_parts=[
                box("panel", [0.138, 0.126, 0.008], [-0.138, 0, 0], blue),
                box("handle", [0.014, 0.025, 0.015], [-0.25, 0, 0.03], [0.67, 0.69, 0.72]),
            ],
        ),
        "hinge",
    )
    for name, h in (("long_prop", 0.17), ("short_prop", 0.09)):
        lever = 0.14 if h > 0.1 else 0.09
        parts = [
            box("rod", [0.012, 0.012, h - 0.006], [0, 0, 0], [0.75, 0.62, 0.22]),
            box(
                "foot",
                [0.03, 0.055 if h > 0.1 else 0.03, 0.004],
                [0, 0, -h + 0.004],
                [0.35, 0.38, 0.4],
            ),
            box("cap", [0.018, 0.018, 0.006], [0, 0, h - 0.006], [0.35, 0.38, 0.4]),
            box(
                "handle",
                [0.022, 0.015, 0.018],
                [-lever, 0, 0.10 if h > 0.1 else 0.04],
                [0.7, 0.72, 0.75],
            ),
            box(
                "stem",
                [lever / 2 - 0.005, 0.006, 0.006],
                [-lever / 2, 0, 0.10 if h > 0.1 else 0.04],
                [0.7, 0.72, 0.75],
            ),
        ]
        grip = 0.10 if h > 0.1 else 0.04
        if name == "long_prop":
            next(p for p in parts if p["name"] == "handle")["physics_material"] = {
                "static_friction": 2.0,
                "dynamic_friction": 1.5,
            }
        mass_properties = {}
        if name == "long_prop":
            import numpy as np
            from scipy.spatial.transform import Rotation

            masses = {"rod": 0.020, "foot": 0.170, "cap": 0.005, "handle": 0.003, "stem": 0.002}
            center = sum(masses[p["name"]] * np.asarray(p["position"]) for p in parts) / sum(
                masses.values()
            )
            inertia = np.zeros((3, 3))
            for part in parts:
                m = masses[part["name"]]
                x, y, z = part["half_size"]
                offset = np.asarray(part["position"]) - center
                inertia += np.diag(
                    [m * (y * y + z * z) / 3, m * (x * x + z * z) / 3, m * (x * x + y * y) / 3]
                )
                inertia += m * (np.dot(offset, offset) * np.eye(3) - np.outer(offset, offset))
            values, axes = np.linalg.eigh(inertia)
            if np.linalg.det(axes) < 0:
                axes[:, 0] *= -1
            mass_properties = dict(
                center_of_mass_m=center.tolist(),
                inertia_diagonal_kg_m2=values.tolist(),
                principal_axes_wxyz=Rotation.from_matrix(axes).as_quat(scalar_first=True).tolist(),
            )
        write(
            name,
            "movable",
            dict(
                half_size=[lever + 0.025, 0.055 if h > 0.1 else 0.03, h],
                mass_kg=0.20 if h > 0.1 else 0.10,
                **mass_properties,
                parts=parts,
                grasp_local_offset_m=[-lever, 0, grip],
                grasp_offset_m=grip,
                thin_attachment_radius_m=0.01,
            ),
        )


def drawing_assets():
    write(
        "contact_pen",
        "movable",
        dict(
            half_size=[0.012, 0.012, 0.062],
            mass_kg=0.035,
            tip_local_m=[0, 0, -0.06],
            tip_radius_m=0.006,
            parts=[
                box(
                    "shaft",
                    [0.012, 0.012, 0.055],
                    [0, 0, 0.004],
                    [0.2, 0.35, 0.65],
                    physics_material={"static_friction": 1.2, "dynamic_friction": 0.9},
                ),
                box(
                    "tip",
                    [0.006] * 3,
                    [0, 0, -0.06],
                    [0.03, 0.07, 0.18],
                    shape="sphere",
                    physics_material={"static_friction": 0.04, "dynamic_friction": 0.025},
                ),
            ],
            grasp_local_offset_m=[0, 0, 0.085],
            grasp_offset_m=0.085,
            thin_attachment_radius_m=0.008,
        ),
    )
    write(
        "pen_holder",
        "static",
        dict(
            half_size=[0.045, 0.045, 0.035],
            contact_target=True,
            parts=[box("base", [0.045, 0.045, 0.004], [0, 0, 0.004], [0.35, 0.38, 0.42])]
            + [
                box("guide" + str(i), [0.006, 0.006, 0.016], [x, y, 0.024], [0.5, 0.52, 0.55])
                for i, (x, y) in enumerate(((-0.023, 0), (0.023, 0), (0, -0.023), (0, 0.023)))
            ],
        ),
    )
    parts = [
        box(
            "surface",
            [0.22, 0.24, 0.004],
            [0, 0, 0.004],
            [0.87, 0.88, 0.83],
            physics_material={"static_friction": 0.04, "dynamic_friction": 0.025},
        )
    ]
    protected = [[-0.04, -0.08, 0.05, 0.05], [0.06, 0.08, 0.05, 0.05]]
    for i, (x, y, hx, hy) in enumerate(protected):
        parts.append(
            box(
                "protected" + str(i),
                [hx, hy, 0.0003],
                [x, y, 0.0082],
                [0.78, 0.18, 0.16],
                collision=False,
            )
        )
    for name, x, y, color in (
        ("start", -0.14, -0.18, [0.15, 0.4, 0.8]),
        ("end", 0.20, 0.18, [0.1, 0.65, 0.3]),
    ):
        parts.append(box(name, [0.014, 0.014, 0.0003], [x, y, 0.0083], color, collision=False))
    for i in range(256):
        parts.append(
            box(
                "ink" + str(i),
                [0.006, 0.006, 0.00025],
                [0, 0, 0.009],
                [0.05, 0.1, 0.35],
                shape="cylinder",
                collision=False,
                opacity=0,
            )
        )
    write(
        "drawing_board",
        "static",
        dict(
            half_size=[0.22, 0.24, 0.008],
            support_height_m=0.008,
            contact_target=True,
            parts=parts,
            start_xy_m=[-0.14, -0.18],
            end_xy_m=[0.20, 0.18],
            protected_regions=protected,
        ),
    )


def support_assets():
    from math import atan2, cos, sin, sqrt

    blue, wood = [0.18, 0.42, 0.68], [0.55, 0.37, 0.19]
    sliding = {"static_friction": 0.04, "dynamic_friction": 0.025}
    ramp_angle = atan2(0.005, 0.025)
    write(
        "support_board",
        "movable",
        dict(
            half_size=[0.08, 0.20, 0.012],
            mass_kg=0.15,
            parts=[box("board", [0.08, 0.20, 0.012], [0, 0, 0], wood)],
            thin_attachment_radius_m=0.015,
        ),
    )
    write(
        "support_load",
        "movable",
        dict(
            half_size=[0.04, 0.06, 0.025],
            mass_kg=0.12,
            parts=[box("load", [0.04, 0.06, 0.025], [0, 0, 0], [0.75, 0.23, 0.15])],
        ),
    )
    for name, height, role in (
        ("old_post", 0.075, "movable"),
        ("short_post", 0.070, "movable"),
        ("fixed_post", 0.075, "static"),
    ):
        post = box("post", [0.035, 0.035, height - 0.004], [0, 0, -0.004], blue)
        parts = [post]
        if name == "short_post":
            post["physics_material"] = sliding
            parts += [
                box(
                    "cap" + str(i),
                    [0.006] * 3,
                    [s * 0.03, 0, 0.0645],
                    blue,
                    shape="sphere",
                    physics_material=sliding,
                )
                for i, s in enumerate((-1, 1))
            ]
            top = 0.0705
        else:
            parts += [box("top", [0.035, 0.035, 0.004], [0, 0, height - 0.004], blue)]
            top = height
        if role == "movable":
            parts += [
                box("handle", [0.025, 0.018, 0.022], [-0.18, 0, 0], [0.72, 0.74, 0.76]),
                box("stem", [0.073, 0.008, 0.008], [-0.108, 0, 0], [0.72, 0.74, 0.76]),
            ]
        write(
            name,
            role,
            dict(
                half_size=[0.205 if role == "movable" else 0.035, 0.035, top],
                mass_kg=0.12,
                parts=parts,
                contact_target=True,
                grasp_local_offset_m=[-0.18, 0, 0.055],
                grasp_offset_m=0.055,
                thin_attachment_radius_m=0.014,
                attachment_spheres_limit=256,
            ),
        )
    write(
        "support_shim",
        "movable",
        dict(
            half_size=[0.065, 0.05, 0.005],
            mass_kg=0.06,
            support_height_m=0.01,
            parts=[
                box("shim", [0.065, 0.05, 0.005], [0, 0, 0.005], [0.8, 0.65, 0.17]),
                box(
                    "entry_ramp",
                    [sqrt(0.025**2 + 0.005**2), 0.05, 0.0001],
                    [-0.09, 0, 0.005],
                    [0.8, 0.65, 0.17],
                    orientation_wxyz=[cos(ramp_angle / 2), 0, -sin(ramp_angle / 2), 0],
                ),
                box("tab", [0.08, 0.017, 0.005], [-0.14, -0.1, 0.005], [0.8, 0.65, 0.17]),
                box("neck", [0.01, 0.05, 0.005], [-0.055, -0.05, 0.005], [0.8, 0.65, 0.17]),
                box("grip", [0.022, 0.017, 0.025], [-0.18, -0.1, 0.035], [0.8, 0.65, 0.17]),
            ],
            grasp_local_offset_m=[-0.18, -0.1, 0.09],
            grasp_offset_m=0.09,
            thin_attachment_radius_m=0.01,
        ),
    )


def bottle_assets():
    green = [0.16, 0.43, 0.25]
    write(
        "drink_bottle",
        "movable",
        dict(
            half_size=[0.034, 0.034, 0.18],
            mass_kg=0.25,
            parts=[
                box("body", [0.033, 0.033, 0.07], [0, 0, 0.07], green),
                box("shoulder", [0.026, 0.026, 0.015], [0, 0, 0.145], green),
                box("neck", [0.017, 0.017, 0.016], [0, 0, 0.164], green, shape="cylinder"),
            ],
            mouth_local_m=[0, 0, 0.18],
            grasp_local_offset_m=[0, 0, 0.15],
            grasp_offset_m=0.15,
            thin_attachment_radius_m=0.012,
            rigid_properties={"linear_damping": 0.1, "angular_damping": 0.1},
        ),
    )
    from math import cos, pi, sin

    cap = [box("top", [0.024, 0.024, 0.004], [0, 0, 0], [0.72, 0.2, 0.13], shape="cylinder")]
    for i in range(12):
        a = 2 * pi * i / 12
        cap.append(
            box(
                "ring" + str(i),
                [0.003, 0.0055, 0.01],
                [0.022 * cos(a), 0.022 * sin(a), -0.01],
                [0.72, 0.2, 0.13],
                orientation_wxyz=[cos(a / 2), 0, 0, sin(a / 2)],
            )
        )
    write(
        "drink_cap",
        "movable",
        dict(
            half_size=[0.027, 0.027, 0.02],
            mass_kg=0.035,
            parts=cap,
            grasp_local_offset_m=[0, 0, 0.028],
            grasp_offset_m=0.028,
            thin_attachment_radius_m=0.008,
        ),
    )
    write(
        "bottle_clamp",
        "mechanism",
        dict(
            half_size=[0.20, 0.06],
            axis=[-1, 0, 0],
            travel_m=0.11,
            initial_position_m=0,
            mass_kg=0.25,
            joint_stiffness=180,
            joint_damping=4,
            effort_limit_n=30,
            handle_offset_m=[-0.18, 0, 0.10],
            fixed_parts=[
                box("right_jaw", [0.008, 0.04, 0.04], [0.041, 0, 0.07], [0.3, 0.32, 0.34]),
                box("base", [0.075, 0.055, 0.004], [0, 0, -0.004], [0.3, 0.32, 0.34]),
            ],
            moving_parts=[
                box("left_jaw", [0.008, 0.04, 0.04], [-0.040, 0, 0.07], [0.3, 0.32, 0.34]),
                box("stem", [0.07, 0.008, 0.008], [-0.11, 0, 0.07], [0.5, 0.52, 0.54]),
                box("handle", [0.023, 0.016, 0.02], [-0.18, 0, 0.10], [0.7, 0.72, 0.74]),
            ],
        ),
        "slider",
    )
    (LIBRARY / "bottle_clamp/fixed.yaml").write_text(
        yaml.safe_dump(
            dict(
                asset_id="candidate/bottle_clamp_fixed",
                parameters=dict(
                    usd_path="asset.usd", reuse_prim=True, half_size=[0.075, 0.055, 0.11]
                ),
            ),
            sort_keys=False,
        )
    )
    cup = [box("floor", [0.05, 0.05, 0.004], [0, 0, 0.004], [0.85, 0.85, 0.8])]
    for i, (h, p) in enumerate(
        (
            ([0.004, 0.054, 0.055], [-0.054, 0, 0.055]),
            ([0.004, 0.054, 0.055], [0.054, 0, 0.055]),
            ([0.05, 0.004, 0.055], [0, -0.054, 0.055]),
            ([0.05, 0.004, 0.055], [0, 0.054, 0.055]),
        )
    ):
        cup.append(box("wall" + str(i), h, p, [0.85, 0.85, 0.8]))
    cup.append(
        box(
            "liquid",
            [0.048, 0.048, 0.0005],
            [0, 0, 0.009],
            [0.65, 0.08, 0.12],
            collision=False,
            opacity=0,
        )
    )
    write(
        "drink_cup",
        "container",
        dict(
            half_size=[0.058, 0.058, 0.11],
            support_height_m=0.008,
            interior_half_size=[0.05, 0.05, 0.055],
            parts=cup,
            contact_target=True,
        ),
    )


def cold_assets():
    white = [0.72, 0.79, 0.83]
    parts = [
        box("floor", [0.14, 0.20, 0.006], [0, 0, 0.006], white),
        box("back", [0.008, 0.20, 0.16], [0.148, 0, 0.16], white),
        box("roof", [0.148, 0.20, 0.008], [0, 0, 0.332], white),
    ]
    for i, sign in enumerate((-1, 1)):
        parts.append(box("side" + str(i), [0.148, 0.008, 0.16], [0, sign * 0.208, 0.16], white))
    write(
        "cold_cabinet",
        "static",
        dict(
            half_size=[0.156, 0.216, 0.34], support_height_m=0.012, contact_target=True, parts=parts
        ),
    )
    moving = [
        box("panel", [0.006, 0.20, 0.16], [-0.166, 0, 0.16], [0.38, 0.61, 0.75]),
        box("handle", [0.015, 0.027, 0.016], [-0.34, 0.13, 0.14], [0.75, 0.78, 0.8]),
        box("handle_mount", [0.085, 0.008, 0.008], [-0.25, 0.13, 0.115], [0.75, 0.78, 0.8]),
    ]
    write(
        "cold_door",
        "mechanism",
        dict(
            half_size=[0.26, 0.21],
            axis=[0, -1, 0],
            travel_m=0.43,
            initial_position_m=0,
            mass_kg=0.18,
            joint_stiffness=0,
            joint_damping=1,
            effort_limit_n=25,
            handle_offset_m=[-0.34, 0.13, 0.14],
            fixed_parts=[],
            moving_parts=moving,
        ),
        "slider",
    )
    for i, color in enumerate(([0.82, 0.22, 0.16], [0.18, 0.5, 0.75], [0.72, 0.57, 0.14])):
        ps = [
            box("body", [0.035, 0.035, 0.025], [0, 0, 0], color),
            box("lid", [0.036, 0.036, 0.004], [0, 0, 0.029], [0.82, 0.84, 0.86]),
            box(
                "temperature_tag",
                [0.018, 0.018, 0.0006],
                [0, 0, 0.0338],
                [0.12, 0.8, 0.24],
                collision=False,
            ),
        ]
        if i == 0:
            ps += [
                box("handle_bar", [0.009, 0.03, 0.01], [-0.047, 0, 0.09], [0.65, 0.68, 0.7]),
                box(
                    "handle_stem0",
                    [0.006, 0.006, 0.035],
                    [-0.035, -0.022, 0.055],
                    [0.65, 0.68, 0.7],
                ),
                box(
                    "handle_stem1", [0.006, 0.006, 0.035], [-0.035, 0.022, 0.055], [0.65, 0.68, 0.7]
                ),
            ]
        write(
            "cold_food_" + str(i),
            "movable",
            dict(
                half_size=[0.056, 0.036, 0.1] if i == 0 else [0.036, 0.036, 0.034],
                mass_kg=0.08,
                parts=ps,
                grasp_local_offset_m=[-0.0735, 0, 0.09] if i == 0 else [0, 0, 0.061],
                grasp_offset_m=0.09 if i == 0 else 0.061,
                place_offset_m=0.086,
                thin_attachment_radius_m=0.012,
            ),
        )


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "group",
        choices=(
            "weighing",
            "balance_weights",
            "balance_suspension",
            "books",
            "leaning_books",
            "imitation",
            "balance",
            "recovery",
            "tools",
            "storage",
            "cold",
            "support",
            "mallet",
            "drawing",
            "lid",
            "tower",
            "carton",
            "bottle",
        ),
    )
    parser.add_argument("--library", type=Path, required=True, help="Offline authoring workspace")
    args = parser.parse_args()
    LIBRARY = args.library.resolve()
    if LIBRARY.is_relative_to(ROOT / "assets"):
        parser.error("--library must be outside production assets")
    {
        "weighing": weighing_assets,
        "balance_weights": balance_weight_assets,
        "balance_suspension": balance_suspension_assets,
        "books": book_assets,
        "leaning_books": leaning_book_assets,
        "imitation": imitation_assets,
        "balance": balance_assets,
        "recovery": recovery_assets,
        "tools": tool_assets,
        "storage": storage_assets,
        "cold": cold_assets,
        "support": support_assets,
        "drawing": drawing_assets,
        "lid": lid_assets,
        "tower": tower_assets,
        "carton": carton_assets,
        "bottle": bottle_assets,
        "mallet": mallet_assets,
    }[args.group]()
