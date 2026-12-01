"""Author rigid assembly and drainage fixtures used by task 20/21/33/36."""

from copy import deepcopy

import yaml

from scripts.build_assets.author_packaging_assets import ROOT, part, write


def asset(name, parts, half, role="static", **params):
    write(
        name,
        dict(parts=parts, half_size=half, **params),
        role,
        author_script="scripts/build_assets/author_workflow_assets.py",
    )


def build():
    metal, blue, orange = [0.55, 0.60, 0.64], [0.12, 0.4, 0.65], [0.9, 0.48, 0.08]
    asset(
        "sample_pad",
        [part("pad", [0.105, 0.065, 0.005], [0, 0, 0.005], blue)],
        [0.105, 0.065, 0.01],
        support_height_m=0.01,
        contact_target=True,
    )
    # A removable rigid cap: skirts retain it during upright transport.
    cup = yaml.safe_load(
        (ROOT / "assets/models/objects/compound/parameters/compound_work0_8.yaml").read_text()
    )["parameters"]
    cup = deepcopy(cup)
    cup.pop("inertia_diagonal_kg_m2", None)
    cup.pop("support_contacts", None)  # Task instance IDs belong in task.yaml.
    cup["parts"] += [
        part("handle_foot", [0.012, 0.02, 0.003], [-0.069, 0, -0.017], blue),
        part("handle", [0.012, 0.018, 0.025], [-0.069, 0, 0.035], blue),
        part("handle_mount", [0.022, 0.012, 0.005], [-0.047, 0, 0.016], blue),
    ]
    cup.update(
        half_size=[0.081, 0.028, 0.06],
        grasp_offset_m=0.077,
        grasp_local_offset_m=[-0.069, 0, 0.077],
        support_height_m=0.028,
        carry_supported_objects=True,
        thin_attachment_radius_m=0.012,
    )
    write(
        "sample_cup", cup, "movable", author_script="scripts/build_assets/author_workflow_assets.py"
    )
    ps = [
        part("plate", [0.043, 0.043, 0.004], [0, 0, 0.004], orange),
        part("handle", [0.012, 0.014, 0.024], [0, 0, 0.032], orange),
    ]
    for i, sign in enumerate((-1, 1)):
        ps += [
            part(f"skirt_x{i}", [0.003, 0.043, 0.006], [sign * 0.04, 0, -0.006], orange),
            part(f"skirt_y{i}", [0.037, 0.003, 0.006], [0, sign * 0.04, -0.006], orange),
        ]
    asset(
        "sample_cap",
        ps,
        [0.043, 0.043, 0.056],
        "movable",
        mass_kg=0.025,
        grasp_offset_m=0.073,
        grasp_local_offset_m=[0, 0, 0.073],
        thin_attachment_radius_m=0.012,
    )
    # Pan bottom consists of four plates around an actual 40 mm drain aperture.
    ps = [
        part("floor_l", [0.07, 0.14, 0.005], [-0.09, 0, 0.005], metal),
        part("floor_r", [0.07, 0.14, 0.005], [0.09, 0, 0.005], metal),
        part("floor_front", [0.02, 0.06, 0.005], [0, -0.08, 0.005], metal),
        part("floor_back", [0.02, 0.06, 0.005], [0, 0.08, 0.005], metal),
    ]
    for i, sign in enumerate((-1, 1)):
        ps += [
            part(f"wall_x{i}", [0.005, 0.15, 0.045], [sign * 0.165, 0, 0.045], metal),
            part(f"wall_y{i}", [0.16, 0.005, 0.045], [0, sign * 0.145, 0.045], metal),
        ]
    ps += [
        dict(
            part("water", [0.159, 0.139, 0.001], [0, 0, 0.011], [0.1, 0.5, 0.85]),
            collision=False,
            opacity=0.65,
        ),
        dict(
            part("safe_mark", [0.15, 0.001, 0.001], [0, 0.139, 0.03], [0.1, 0.9, 0.2]),
            collision=False,
        ),
    ]
    asset("drain_pan", ps, [0.17, 0.15, 0.09], support_height_m=0.01, contact_target=True)
    ps = [
        part("debris", [0.04, 0.04, 0.003], [0, 0, 0.003], orange),
        part("grip", [0.012, 0.015, 0.025], [0, 0, 0.031], orange),
    ]
    asset(
        "drain_blocker",
        ps,
        [0.04, 0.04, 0.056],
        "movable",
        mass_kg=0.06,
        grasp_offset_m=0.073,
        grasp_local_offset_m=[0, 0, 0.073],
        thin_attachment_radius_m=0.012,
    )
    ps = [
        part("inlet_vertical", [0.009, 0.009, 0.14], [0.17, 0.10, 0.14], metal),
        part("inlet_horizontal", [0.07, 0.009, 0.009], [0.11, 0.10, 0.28], metal),
        dict(
            part("inflow", [0.003, 0.003, 0.12], [0.04, 0.10, 0.15], [0.1, 0.5, 0.9]),
            collision=False,
        ),
        part("outlet", [0.008, 0.008, 0.035], [0, 0, -0.035], metal),
    ]
    asset("drain_pipes", ps, [0.18, 0.02, 0.3])
    # Half-lap divider: one panel has an upper slot, the other a lower slot.
    # Geometry, rather than a success flag, prevents assembly without alignment.
    ps = [part("base", [0.14, 0.12, 0.005], [0, 0, 0.005], metal)]
    for i, sign in enumerate((-1, 1)):
        ps += [
            part(f"guide{i}_{j}", [0.02, 0.006, 0.025], [x, sign * 0.030, 0.035], metal)
            for j, x in enumerate((-0.10, 0.10))
        ]
    asset("divider_fixture", ps, [0.14, 0.12, 0.06], support_height_m=0.01, contact_target=True)
    ps = [
        part("lower", [0.12, 0.009, 0.025], [0, 0, 0.025], blue),
        part("left", [0.05, 0.009, 0.025], [-0.07, 0, 0.075], blue),
        part("right", [0.05, 0.009, 0.025], [0.07, 0, 0.075], blue),
        part("grip", [0.012, 0.014, 0.025], [-0.07, 0, 0.125], blue),
    ]
    asset(
        "divider_upper_slot",
        ps,
        [0.12, 0.014, 0.15],
        "movable",
        mass_kg=0.12,
        grasp_local_offset_m=[-0.07, 0, 0.167],
        grasp_offset_m=0.167,
        thin_attachment_radius_m=0.012,
    )
    ps = [
        part("upper", [0.009, 0.12, 0.025], [0, 0, 0.075], orange),
        part("front", [0.009, 0.05, 0.025], [0, -0.07, 0.025], orange),
        part("back", [0.009, 0.05, 0.025], [0, 0.07, 0.025], orange),
        part("grip", [0.012, 0.014, 0.025], [0, 0, 0.125], orange),
    ]
    asset(
        "divider_lower_slot",
        ps,
        [0.014, 0.12, 0.15],
        "movable",
        mass_kg=0.12,
        grasp_local_offset_m=[0, 0, 0.167],
        grasp_offset_m=0.167,
        thin_attachment_radius_m=0.012,
    )
    # Guide rail assembly: install the rail bridge, then a sliding gate.
    ps = [part("base", [0.14, 0.14, 0.005], [0, 0, 0.005], metal)]
    for i, sign in enumerate((-1, 1)):
        ps += [part(f"locator{i}", [0.012, 0.12, 0.014], [sign * 0.117, 0, 0.024], metal)]
    asset("gate_fixture", ps, [0.14, 0.14, 0.038], support_height_m=0.01, contact_target=True)
    ps = [
        part("back", [0.1, 0.008, 0.03], [0, 0.105, 0.03], blue),
        part("front", [0.1, 0.008, 0.03], [0, -0.105, 0.03], blue),
        part("grip", [0.012, 0.014, 0.025], [0.075, 0.105, 0.085], blue),
    ]
    for i, sign in enumerate((-1, 1)):
        ps += [part(f"rail{i}", [0.008, 0.105, 0.014], [sign * 0.078, 0, 0.014], blue)]
    asset(
        "gate_rails",
        ps,
        [0.1, 0.113, 0.11],
        "movable",
        mass_kg=0.14,
        grasp_offset_m=0.127,
        grasp_local_offset_m=[0.075, 0.105, 0.127],
        thin_attachment_radius_m=0.012,
        support_height_m=0.028,
        contact_target=True,
    )
    ps = [
        part("panel", [0.08, 0.05, 0.006], [0, 0, 0.006], orange),
        part("handle", [0.012, 0.014, 0.025], [0, 0, 0.037], orange),
    ]
    asset(
        "gate_panel",
        ps,
        [0.08, 0.05, 0.062],
        "movable",
        mass_kg=0.09,
        grasp_offset_m=0.079,
        grasp_local_offset_m=[0, 0, 0.079],
        thin_attachment_radius_m=0.012,
    )


if __name__ == "__main__":
    build()
