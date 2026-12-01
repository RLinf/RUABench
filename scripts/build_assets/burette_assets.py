"""Author the contact-operated fixed burette apparatus for task 55.

The tube/support is fixed; only the separate passive stopcock key rotates.
This authors apparatus, not task chemistry or a direct valve command channel.
"""

import json
import math
import os
import shutil
from pathlib import Path

import yaml
from pxr import Gf, Sdf, Usd, UsdGeom, UsdShade

from rbench.env.scene.assets import AssetLibrary
from rbench.env.scene.mechanisms import HingeDefinition
from rbench.env.scene.scene_types import EntitySpec
from scripts.build_assets.electrorecovery_assets import metal
from scripts.build_assets.electrorecovery_finish import beveled_box
from scripts.build_assets.electrorecovery_series_common import COLORS, apply_surface
from scripts.build_assets.electrorecovery_series_common import TEXTURES as TEXTURES
from scripts.build_assets.geometry import author
from scripts.build_assets.mixing_assets import optical as process_optical
from scripts.build_assets.mixing_assets import part
from scripts.build_assets.package import refresh_dependencies

ROOT = Path(__file__).resolve().parents[2]
LIBRARY = ROOT / "assets"
REFERENCE = LIBRARY / "shared/burette_reference/v1"
WHITE = (0.78, 0.80, 0.79)
NAVY = (0.045, 0.105, 0.20)
STEEL = (0.52, 0.55, 0.56)
BLACK = (0.035, 0.042, 0.047)
CLEAR = (0.97, 0.99, 1.0)
QY = (math.sqrt(0.5), math.sqrt(0.5), 0, 0)
COLUMN_BOTTOM = 0.245
COLUMN_HEIGHT = 0.260
INNER_RADIUS = 0.009
VALVE_HEIGHT = 0.200
OUTLET_TIP = 0.125
INITIAL_TITRANT_ML = 40.0
FIXTURE_DESIGNS = ("slab_foot", "rounded_foot", "stepped_foot", "twin_rail", "braced_foot")
VALVE_DESIGNS = ("round_body", "flat_body", "octagonal_body", "collared_body", "flanged_body")
RECEIVER_DESIGNS = ("low_spout", "low_plain", "tall_spout", "tall_plain", "heavy_wall")
RECEIVER_COLORS = ("white", "graphite", "blue", "green", "orange")


def cylinder(name, radius, length, position, color, **kwargs):
    return part(name, (radius, radius, length / 2), position, color, shape="cylinder", **kwargs)


def fixture_parameters(design="slab_foot"):
    """Positions are relative to the tabletop; bore is not a filled convex cylinder."""
    parts = [
        part("foot", (0.070, 0.056, 0.008), (-0.035, -0.110, 0.008), WHITE),
        cylinder("rod", 0.006, 0.530, (-0.015, -0.110, 0.281), STEEL),
        cylinder("rod_socket", 0.012, 0.020, (-0.015, -0.110, 0.026), STEEL),
        cylinder("glass", 0.013, COLUMN_HEIGHT, (0, 0, 0.375), CLEAR, collision=False),
        cylinder("outlet", 0.004, 0.060, (0, 0, 0.155), CLEAR, collision=False),
        cylinder(
            "liquid",
            INNER_RADIUS - 0.00015,
            0.002,
            (0, 0, COLUMN_BOTTOM + 0.001),
            CLEAR,
            collision=False,
            opacity=0.035,
        ),
        cylinder(
            "droplet",
            0.0025,
            0.006,
            (0, 0, OUTLET_TIP - 0.012),
            CLEAR,
            collision=False,
            visible=False,
        ),
        part(
            "stream",
            (0.0008, 0.0008, 0.010),
            (0, 0, OUTLET_TIP - 0.010),
            CLEAR,
            collision=False,
            visible=False,
        ),
    ]
    for suffix, z in (("lower", 0.273), ("upper", 0.473)):
        parts.extend(
            [
                cylinder("collar_" + suffix, 0.011, 0.026, (-0.015, -0.110, z), STEEL),
                part("arm_" + suffix, (0.008, 0.048, 0.006), (-0.008, -0.060, z), STEEL),
                part("pad_front_" + suffix, (0.018, 0.005, 0.011), (0, -0.018, z), NAVY),
                part("pad_rear_" + suffix, (0.018, 0.005, 0.011), (0, 0.018, z), NAVY),
                cylinder(
                    "screw_" + suffix, 0.009, 0.014, (-0.015, -0.132, z), BLACK, orientation_wxyz=QY
                ),
            ]
        )
    for i in range(32):
        theta = i * 2 * math.pi / 32
        parts.append(
            part(
                f"wall_{i:02d}",
                (0.0020, 0.00118, COLUMN_HEIGHT / 2),
                (0.011 * math.cos(theta), 0.011 * math.sin(theta), 0.375),
                CLEAR,
                orientation_wxyz=(math.cos(theta / 2), 0, 0, math.sin(theta / 2)),
                visible=False,
            )
        )
    if design not in FIXTURE_DESIGNS:
        raise ValueError(f"Unknown fixture design: {design}")
    if design == "stepped_foot":
        parts = [p for p in parts if p["name"] != "foot"]
        parts += [
            part("foot_lower", (0.075, 0.060, 0.005), (-0.035, -0.110, 0.005), WHITE),
            part("foot_upper", (0.062, 0.047, 0.003), (-0.035, -0.110, 0.013), WHITE),
        ]
    elif design == "twin_rail":
        parts = [p for p in parts if p["name"] != "foot"]
        parts += [
            part("foot_rail_left", (0.075, 0.013, 0.008), (-0.035, -0.150, 0.008), WHITE),
            part("foot_rail_right", (0.075, 0.013, 0.008), (-0.035, -0.070, 0.008), WHITE),
            part("foot_bridge", (0.020, 0.048, 0.005), (-0.015, -0.110, 0.011), WHITE),
        ]
    elif design == "braced_foot":
        for side, sign in (("left", -1), ("right", 1)):
            parts.append(
                part(
                    "foot_brace_" + side,
                    (0.030, 0.009, 0.007),
                    (-0.015 + sign * 0.024, -0.110, 0.035),
                    WHITE,
                    orientation_wxyz=(math.cos(math.pi / 8), 0, -sign * math.sin(math.pi / 8), 0),
                )
            )
    # Real graduation marks follow the main camera-facing (+X) tube surface.
    for i in range(21):
        z = COLUMN_BOTTOM + 0.010 + i * 0.0115
        length = 0.012 if i % 5 == 0 else 0.007 if i % 2 == 0 else 0.004
        parts.append(
            part(
                f"tick_{i:02d}",
                (0.00022, length / 2, 0.00032),
                (0.0132, 0.003 - length / 2, z),
                (0.23, 0.27, 0.29),
                collision=False,
            )
        )
    return {"parts": parts, "half_size": [0.110, 0.180, 0.540]}


def valve_parameters(design="round_body"):
    parameters = dict(
        axis=[0, 1, 0],
        angle_limits_rad=[0, math.pi / 2],
        initial_angle_rad=0,
        mass_kg=0.04,
        center_of_mass_m=[0, 0.060, 0],
        inertia_diagonal_kg_m2=[0.000031, 0.0000036, 0.000031],
        joint_stiffness=0,
        joint_damping=0.010,
        effort_limit_nm=2,
        half_size=[0.022, 0.120],
        handle_offset_m=[0, 0.095, 0],
        fixed_parts=[
            cylinder("body", 0.020, 0.036, (0, 0, 0), WHITE, orientation_wxyz=QY),
            cylinder("upper_socket", 0.007, 0.018, (0, 0, 0.023), WHITE),
            cylinder("lower_socket", 0.006, 0.018, (0, 0, -0.023), WHITE),
            cylinder("back_cap", 0.011, 0.012, (0, -0.026, 0), NAVY, orientation_wxyz=QY),
        ],
        moving_parts=[
            cylinder(
                "spindle", 0.0065, 0.058, (0, 0.022, 0), NAVY, orientation_wxyz=QY, collision=False
            ),
            part(
                "key",
                (0.013, 0.034, 0.010),
                (0, 0.081, 0),
                NAVY,
                physics_material=dict(static_friction=1.0, dynamic_friction=0.8, restitution=0.0),
                torsional_patch_radius_m=0.008,
                min_torsional_patch_radius_m=0.003,
            ),
        ],
    )

    if design not in VALVE_DESIGNS:
        raise ValueError(f"Unknown valve design: {design}")
    if design == "flat_body":
        parameters["fixed_parts"][0] = part("body", (0.019, 0.018, 0.019), (0, 0, 0), WHITE)
    elif design == "octagonal_body":
        parameters["fixed_parts"][0]["half_size"] = [0.022, 0.022, 0.020]
    elif design == "collared_body":
        parameters["fixed_parts"] += [
            cylinder("collar_front", 0.024, 0.008, (0, 0.016, 0), WHITE, orientation_wxyz=QY),
            cylinder("collar_back", 0.024, 0.008, (0, -0.016, 0), WHITE, orientation_wxyz=QY),
        ]
    elif design == "flanged_body":
        parameters["fixed_parts"].append(
            part("flange", (0.026, 0.003, 0.026), (0, -0.022, 0), WHITE)
        )
        for i, (x, z) in enumerate(
            [(-0.018, -0.018), (-0.018, 0.018), (0.018, -0.018), (0.018, 0.018)]
        ):
            parameters["fixed_parts"].append(
                cylinder(
                    "flange_screw_" + str(i),
                    0.0025,
                    0.002,
                    (x, -0.026, z),
                    STEEL,
                    orientation_wxyz=QY,
                    collision=False,
                )
            )
    return parameters


def lathe(stage, base, profile, segments=96):
    """Replace only the visual mesh, retaining the declared native wall colliders."""
    stage.RemovePrim(base + "/geometry")
    mesh = UsdGeom.Mesh.Define(stage, base + "/geometry")
    points = [
        (r * math.cos(i * 2 * math.pi / segments), r * math.sin(i * 2 * math.pi / segments), z)
        for r, z in profile
        for i in range(segments)
    ]
    faces = [
        [
            j * segments + i,
            j * segments + (i + 1) % segments,
            ((j + 1) % len(profile)) * segments + (i + 1) % segments,
            ((j + 1) % len(profile)) * segments + i,
        ]
        for j in range(len(profile))
        for i in range(segments)
    ]
    mesh.CreatePointsAttr([Gf.Vec3f(*p) for p in points])
    mesh.CreateFaceVertexCountsAttr([4] * len(faces))
    mesh.CreateFaceVertexIndicesAttr([i for face in faces for i in face])
    mesh.CreateSubdivisionSchemeAttr("none")
    mesh.CreateDoubleSidedAttr(True)
    normals = []
    for j, (rad, z) in enumerate(profile):
        a, b = profile[(j - 1) % len(profile)], profile[(j + 1) % len(profile)]
        dr, dz = b[0] - a[0], b[1] - a[1]
        for i in range(segments):
            theta = i * 2 * math.pi / segments
            normals.append(
                Gf.Vec3f(dz * math.cos(theta), dz * math.sin(theta), -dr).GetNormalized()
            )
    mesh.CreateNormalsAttr(normals)
    mesh.SetNormalsInterpolation(UsdGeom.Tokens.vertex)
    mat = UsdShade.Material.Get(stage, base + "/Material")
    UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(mat)


def preserve_collision(stage, base):
    """Retain the original conservative collider beside a replacement visual mesh."""
    source = base + "/geometry"
    target = base + "/collision_geometry"
    if not stage.GetPrimAtPath(target):
        if not Sdf.CopySpec(stage.Flatten(), source, stage.GetRootLayer(), target):
            raise RuntimeError("Could not preserve collider")
        UsdGeom.Imageable(stage.GetPrimAtPath(target)).MakeInvisible()


def rounded_plate(stage, base, half, radius):
    """Rounded XY outline with the original conservative native box collider."""
    preserve_collision(stage, base)
    old = stage.GetPrimAtPath(base + "/geometry")
    material = UsdShade.MaterialBindingAPI(old).ComputeBoundMaterial()[0]
    stage.RemovePrim(base + "/geometry")
    hx, hy, hz = half
    outline = []
    for cx, cy, start in [
        (hx - radius, hy - radius, 0),
        (-hx + radius, hy - radius, 90),
        (-hx + radius, -hy + radius, 180),
        (hx - radius, -hy + radius, 270),
    ]:
        for i in range(9):
            a = math.radians(start + i * 90 / 8)
            outline.append((cx + radius * math.cos(a), cy + radius * math.sin(a)))
    points = [(x, y, z) for z in [-hz, hz] for x, y in outline]
    n = len(outline)
    faces = [list(reversed(range(n))), list(range(n, 2 * n))] + [
        [i, (i + 1) % n, (i + 1) % n + n, i + n] for i in range(n)
    ]
    mesh = UsdGeom.Mesh.Define(stage, base + "/geometry")
    mesh.CreatePointsAttr([Gf.Vec3f(*p) for p in points])
    mesh.CreateFaceVertexCountsAttr([len(f) for f in faces])
    mesh.CreateFaceVertexIndicesAttr([v for f in faces for v in f])
    mesh.CreateSubdivisionSchemeAttr("none")
    if material:
        UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(material)


def optical(stage, base, folder, name):
    mat = UsdShade.Material.Define(stage, base + "/Optical")
    shader = UsdShade.Shader.Define(stage, base + "/Optical/Shader")
    shader.CreateImplementationSourceAttr(UsdShade.Tokens.sourceAsset)
    shader.SetSourceAsset(
        Sdf.AssetPath(
            os.path.relpath(LIBRARY / "shared/materials/electrorecovery_optics.mdl", folder)
        ),
        "mdl",
    )
    shader.SetSourceAssetSubIdentifier(name, "mdl")
    shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*CLEAR))
    shader.CreateInput("opacity", Sdf.ValueTypeNames.Float).Set(0.025)
    shader.CreateOutput("out", Sdf.ValueTypeNames.Token)
    mat.CreateSurfaceOutput("mdl").ConnectToSource(shader.ConnectableAPI(), "out")
    mesh = stage.GetPrimAtPath(base + "/geometry")
    UsdShade.MaterialBindingAPI.Apply(mesh).Bind(mat)
    mesh.CreateAttribute("primvars:doNotCastShadows", Sdf.ValueTypeNames.Bool).Set(True)


def make_bundle(family, design, texture, color, *, overwrite=False):
    fixture = family == "burette_fixture"
    category = "containers" if fixture else "mechanisms"
    folder = (
        LIBRARY / "models" / category / family / "variants" / f"{design}_{texture}_{color}" / "v1"
    )
    if folder.exists() and not overwrite:
        raise FileExistsError(f"Refusing to replace existing version: {folder}")
    folder.mkdir(parents=True, exist_ok=True)
    parameters = fixture_parameters(design) if fixture else valve_parameters(design)
    appearance_name = "foot" if fixture else "key"
    appearance_parts = parameters["parts"] if fixture else parameters["moving_parts"]
    for item in appearance_parts:
        if item["name"].startswith(appearance_name):
            item["color"] = list(COLORS[color])
    if not fixture:
        HingeDefinition(parameters)
    stage = author(
        folder / "asset.usd",
        EntitySpec(
            "burette" if fixture else "valve",
            "static" if fixture else "mechanism",
            "template/compound" if fixture else "template/hinge",
            (0, 0, 0),
            parameters,
        ),
        "compound" if fixture else "hinge",
    )
    if fixture:
        lathe(
            stage,
            "/Model/glass",
            [
                (0.0040, -0.158),
                (0.0060, -0.148),
                (0.0130, -0.130),
                (0.0130, 0.127),
                (0.0145, 0.130),
                (0.0130, 0.132),
                (0.0090, 0.128),
                (0.0090, -0.129),
                (0.0035, -0.149),
                (0.0025, -0.158),
            ],
        )
        lathe(
            stage,
            "/Model/outlet",
            [
                (0.0040, 0.030),
                (0.0040, -0.017),
                (0.0015, -0.030),
                (0.0008, -0.030),
                (0.0031, -0.017),
                (0.0031, 0.030),
            ],
        )
        for name in ["glass", "outlet", "liquid", "droplet", "stream"]:
            optical(
                stage,
                "/Model/" + name,
                folder,
                "bench_water" if name in {"liquid", "droplet", "stream"} else "bench_glass",
            )
        for p in parameters["parts"]:
            if p["name"] in {"rod", "rod_socket"} or p["name"].startswith(("collar_", "arm_")):
                metal(stage, "/Model/" + p["name"], STEEL, 0.24)
            if p.get("shape", "box") == "box" and (
                p["name"].startswith("foot")
                or p["name"]
                in {
                    "foot",
                    "arm_lower",
                    "arm_upper",
                    "pad_front_lower",
                    "pad_rear_lower",
                    "pad_front_upper",
                    "pad_rear_upper",
                }
            ):
                beveled_box(
                    stage,
                    "/Model/" + p["name"],
                    p["half_size"],
                    bevel=min(0.002, min(p["half_size"]) * 0.4),
                )
        if design == "rounded_foot":
            rounded_plate(stage, "/Model/foot", (0.070, 0.056, 0.008), 0.016)
    else:
        beveled_box(stage, "/Model/moving/key", (0.013, 0.034, 0.010), bevel=0.0015)
        if design == "flat_body":
            beveled_box(stage, "/Model/fixed/body", (0.019, 0.018, 0.019), bevel=0.004)
        elif design == "octagonal_body":
            preserve_collision(stage, "/Model/fixed/body")
            lathe(
                stage,
                "/Model/fixed/body",
                [(0, -0.020), (0.022, -0.020), (0.022, 0.020), (0, 0.020)],
                segments=8,
            )
        elif design == "flanged_body":
            beveled_box(stage, "/Model/fixed/flange", (0.026, 0.003, 0.026), bevel=0.002)

    apply_surface(
        stage,
        ["/Model/" + p["name"] for p in parameters["parts"] if p["name"].startswith("foot")]
        if fixture
        else ["/Model/moving/key"],
        texture,
        color,
    )
    stage.GetRootLayer().Save()
    (folder / "parameters.yaml").write_text(
        yaml.safe_dump(
            {
                "asset_id": "template/compound" if fixture else "template/hinge",
                "parameters": {**parameters, "usd_path": "asset.usd"},
            },
            sort_keys=False,
        )
    )
    metadata = {
        "physics": {"role": "fixed_fixture" if fixture else "passive_contact_hinge"},
        "visual": {
            "attributes": {"design": design, "texture": texture, "color": color},
            "scope": "Dry support/handle finishes; glass and process color are fixed by function.",
        },
        "geometry": {"units": "m"},
        "active": {},
        "passive": {
            "functions": ["fixed tube and open receiving path", "volume-linked titrant level"]
            if fixture
            else ["physical rotary opening and closing by a parallel gripper"],
            "functional": {
                "grasp": {
                    "owner": "/Model/moving",
                    "position_m": [0, 0.095, 0],
                    "orientation_wxyz": [0.5, 0.5, 0.5, 0.5],
                    "consumer": "HingeSkill measured handle_position and task expert settings",
                }
            }
            if not fixture
            else {},
        },
        "limitations": [
            "Baseline pending native calibration; no fluid CFD, free-body fixture support or real chemical-material compatibility test."
        ]
        if fixture
        else [
            "Flow is coupled to measured joint angle by the task; no direct software valve actuation.",
            "Physical gripping/turning pending calibration; no motor target drive or permanent latch claim.",
        ],
        "acceptance": {
            "geometry": "not_checked",
            "functions": "not_checked",
            "robot": "not_checked",
        },
    }
    if fixture:
        metadata["geometry"]["hydraulic"] = {
            "column_inner_radius_m": INNER_RADIUS,
            "column_bottom_m": COLUMN_BOTTOM,
            "column_height_m": COLUMN_HEIGHT,
            "column_capacity_ml": math.pi * INNER_RADIUS**2 * COLUMN_HEIGHT * 1e6,
            "initial_titrant_ml": INITIAL_TITRANT_ML,
            "valve_center_m": [0, 0, VALVE_HEIGHT],
            "outlet_tip_m": [0, 0, OUTLET_TIP],
            "scope": "Graduated cylindrical active region; neck volume is a fixed engineering dead-volume approximation.",
        }
    (folder / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    manifest = {
        "asset_id": f"{family}_{design}_{texture}_{color}",
        "version": 1,
        "category": category,
        "family": family,
        "variant": f"{design}_{texture}_{color}",
        "usd": "asset.usd",
        "parameters": "parameters.yaml",
        "metadata": "metadata.json",
        "units": "m_kg_s",
        "files": ["asset.usd", "parameters.yaml", "metadata.json"],
        "license": "Apache-2.0",
        "license_file": os.path.relpath(ROOT / "LICENSE", folder),
        "source": "Original parametric laboratory apparatus. Shared repository optical material reused.",
        "author_script": "scripts/build_assets/burette_assets.py",
    }
    (folder / "asset.json").write_text(json.dumps(manifest, indent=2) + "\n")
    refresh_dependencies(folder / "asset.json")
    AssetLibrary.verify_bundle(folder)
    return folder


def make_receiver(design="low_spout", color="white"):
    """Retain the source glass/colliders and version only its process material."""
    base = LIBRARY / "models/containers/pipetting_beaker/variants" / f"200ml_{design}_clear_{color}"
    source, folder = base / "v1", base / "v2"
    if folder.exists():
        raise FileExistsError(f"Refusing to overwrite receiver version: {folder}")
    shutil.copytree(source, folder)
    stage = Usd.Stage.Open(str(folder / "asset.usd"))
    process_optical(stage, "/Model/liquid", folder, "titration_solution", (0, 0, 0), 0.65)
    stage.GetRootLayer().Save()
    payload = yaml.safe_load((folder / "parameters.yaml").read_text())
    payload["parameters"]["liquid_vessel"]["indicator"] = "engineered_btb"
    (folder / "parameters.yaml").write_text(yaml.safe_dump(payload, sort_keys=False))
    metadata = json.loads((folder / "metadata.json").read_text())
    metadata["geometry"]["liquid_vessel"]["indicator"] = "engineered_btb"
    metadata["visual"]["process_display"] = (
        "Normalized acid/base-equivalent engineering indicator, explicitly broadened endpoint. Not quantitative pH."
    )
    metadata["limitations"].append(
        "Version 2 preserves geometry/collision and changes only the receiver indicator MDL and its semantics."
    )
    metadata["acceptance"] = dict(
        geometry="not_checked", functions="not_checked", robot="not_checked"
    )
    (folder / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    manifest = json.loads((folder / "asset.json").read_text())
    manifest["version"] = 2
    manifest["author_script"] = "scripts/build_assets/burette_assets.py"
    manifest["modification"] = (
        "Rebind receiver liquid to titration_solution, preserve original glass/collisions and source attribution."
    )
    (folder / "asset.json").write_text(json.dumps(manifest, indent=2) + "\n")
    refresh_dependencies(folder / "asset.json")
    AssetLibrary.verify_bundle(folder)
    return folder


def layout():
    return {
        "schema": "rbench.burette.layout.v1",
        "units": "m",
        "burette": {"position": [0.025, -0.08, 0.8]},
        "valve": {
            "position": [0.025, -0.08, 1.0],
            "axis": [0, 1, 0],
            "handle_offset_m": [0, 0.095, 0],
        },
        "receiver": {
            "position": [0.025, -0.08, 0.801],
            "asset": "models/containers/pipetting_beaker/variants/200ml_low_spout_clear_white/v2/parameters.yaml",
        },
        "hydraulic": {
            "column_inner_radius_m": INNER_RADIUS,
            "column_bottom_local_m": COLUMN_BOTTOM,
            "column_height_m": COLUMN_HEIGHT,
            "initial_titrant_ml": INITIAL_TITRANT_ML,
            "outlet_tip_world_m": [0.025, -0.08, 0.925],
        },
        "expert_settings": {
            "approach_height_m": 1.18,
            "grasp_height_offset_m": 0.000001,
            "grasp_offset_xy_m": [-0.035, 0],
            "gripper_open_width_m": 0.08,
            "grasp_orientation_wxyz": [0.5, 0.5, 0.5, 0.5],
            "close_duration_s": 0.7,
            "release_duration_s": 0.6,
            "retreat_height_m": 1.22,
            "retreat_xy_m": [-0.20, 0.14],
        },
        "camera": {
            "position_m": [1.05, 0, 1.35],
            "target_m": [0, -0.03, 1.07],
            "vertical_fov_degrees": 38,
        },
        "limits": [
            "A proposed calibration layout; native reach/contact verification still required."
        ],
    }
