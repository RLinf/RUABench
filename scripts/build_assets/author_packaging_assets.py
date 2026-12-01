"""Rebuild reusable rigid packaging assets: python -m scripts.build_assets.author_packaging_assets."""

import json
from pathlib import Path

import yaml

from rbench.env.scene.scene_types import EntitySpec
from scripts.build_assets.geometry import author

ROOT = Path(__file__).resolve().parents[2]


def part(name, half, pos, color):
    return dict(name=name, half_size=half, position=pos, color=color)


def write(name, params, role, *, author_script="scripts/build_assets/author_packaging_assets.py"):
    if name.startswith(("kit_tray_", "inspection_lid")):
        params = {**params, "thin_attachment_radius_m": 0.02}
    elif name.startswith(("box_", "housing_", "gasket_", "lid_")):
        params = {**params, "thin_attachment_radius_m": 0.012}
    folder = ROOT / "assets/models/containers/packing_station/variants" / name / "v1"
    folder.mkdir(parents=True, exist_ok=True)
    author(
        folder / "asset.usd",
        EntitySpec(name, role, "template/compound", (0, 0, 0), params),
        "compound",
    )
    (folder / "parameters.yaml").write_text(
        yaml.safe_dump(
            dict(asset_id="template/compound", parameters={**params, "usd_path": "asset.usd"}),
            sort_keys=False,
        )
    )
    (folder / "asset.json").write_text(
        json.dumps(
            dict(
                schema="rbench.asset.v2",
                asset_id="packing_station_" + name,
                category="containers",
                units="m_kg_s",
                version=1,
                files=["asset.usd", "parameters.yaml", "metadata.json"],
                parameters="parameters.yaml",
                metadata="metadata.json",
                usd="asset.usd",
                author_script=author_script,
                license="Apache-2.0",
            ),
            indent=2,
        )
        + "\n"
    )
    (folder / "metadata.json").write_text(
        json.dumps(
            dict(
                physics={"role": role, "collision": "compound boxes"},
                geometry={"frame": "asset root, meters, Z up", "half_size": params["half_size"]},
                visual={"design": name},
                active={
                    "grasp": {
                        "position_m": params.get("grasp_local_offset_m", [0, 0, 0.04]),
                        "frame": "root",
                    }
                }
                if role == "movable"
                else {},
                passive={
                    "interior": {"half_size": params["interior_half_size"], "floor_z_m": 0.008}
                }
                if "interior_half_size" in params
                else {},
            ),
            indent=2,
        )
        + "\n"
    )


def build():
    brown = [0.55, 0.32, 0.14]
    blue = [0.15, 0.35, 0.55]
    for i, hx in enumerate((0.07, 0.10, 0.13)):
        h = 0.085
        parts = [part("floor", [hx, h, 0.004], [0, 0, 0.004], brown)]
        parts += [
            part("wall_x_" + str(k), [0.004, h, 0.04], [sign * (hx - 0.004), 0, 0.048], brown)
            for k, sign in enumerate((-1, 1))
        ]
        parts += [
            part("wall_y_" + str(k), [hx, 0.004, 0.04], [0, sign * (h - 0.004), 0.048], brown)
            for k, sign in enumerate((-1, 1))
        ]
        # Raised rigid side grip: finger space outside and inside the wall.
        parts += [
            dict(
                **part("grip", [0.012, 0.018, 0.025], [-hx - 0.045, 0, 0.065], blue),
                physics_material={"static_friction": 1.5, "dynamic_friction": 1.2},
            ),
            part("grip_mount", [0.025, 0.018, 0.008], [-hx - 0.02, 0, 0.048], blue),
        ]
        write(
            "box_" + str(i),
            dict(
                half_size=[hx + 0.06, h, 0.09],
                mass_kg=0.07,
                parts=parts,
                interior_half_size=[hx - 0.008, h - 0.008, 0.04],
                support_height_m=0.008,
                grasp_local_offset_m=[-hx - 0.045, 0, 0.107],
                grasp_offset_m=0.107,
                place_offset_m=0.107,
                contact_target=True,
            ),
            "movable",
        )
    for i, hx in enumerate((0.05, 0.08, 0.11)):
        write(
            "parcel_" + str(i),
            dict(
                half_size=[hx, 0.021, 0.05],
                mass_kg=0.07,
                grasp_offset_m=0.075,
                place_offset_m=0.075,
                parts=[
                    part("carton", [hx, 0.021, 0.05], [0, 0, 0], brown),
                    dict(
                        **part("tape", [hx, 0.007, 0.0004], [0, 0, 0.0504], [0.78, 0.65, 0.41]),
                        collision=False,
                    ),
                ],
            ),
            "movable",
        )
    write(
        "delivery_pad",
        dict(
            half_size=[0.16, 0.09, 0.005],
            support_height_m=0.01,
            contact_target=True,
            parts=[part("pad", [0.16, 0.09, 0.005], [0, 0, 0.005], [0.1, 0.55, 0.3])],
        ),
        "static",
    )


def build_kits():
    for model, color in enumerate(([0.12, 0.4, 0.75], [0.85, 0.4, 0.08])):
        parts = [part("floor", [0.065, 0.21, 0.004], [0, 0, 0.004], [0.45, 0.48, 0.5])]
        parts += [
            part("end_" + str(k), [0.065, 0.004, 0.025], [0, sign * 0.206, 0.033], color)
            for k, sign in enumerate((-1, 1))
        ]
        parts += [
            part("side_" + str(k), [0.004, 0.21, 0.025], [sign * 0.061, 0, 0.033], color)
            for k, sign in enumerate((-1, 1))
        ]
        parts += [
            part("partition_" + str(k), [0.065, 0.003, 0.025], [0, sign * 0.065, 0.033], color)
            for k, sign in enumerate((-1, 1))
        ]
        parts += [part("grip", [0.008, 0.025, 0.02], [-0.065, 0, 0.082], color)]
        write(
            "kit_tray_" + str(model),
            dict(
                half_size=[0.073, 0.21, 0.102],
                mass_kg=0.3,
                parts=parts,
                support_height_m=0.008,
                contact_target=True,
                grasp_local_offset_m=[-0.065, 0, 0.119],
                grasp_offset_m=0.119,
                place_offset_m=0.119,
            ),
            "movable",
        )
        h = 0.022 + model * 0.004
        for kind in ("housing", "gasket", "lid"):
            if kind == "housing":
                ps = [part("floor", [h, h, 0.004], [0, 0, 0.004], color)]
                ps += [
                    part("edge_" + str(k), [0.003, h, 0.012], [sign * (h - 0.003), 0, 0.02], color)
                    for k, sign in enumerate((-1, 1))
                ]
                ps += [
                    part(
                        "end_" + str(k),
                        [h - 0.006, 0.003, 0.012],
                        [0, sign * (h - 0.003), 0.02],
                        color,
                    )
                    for k, sign in enumerate((-1, 1))
                ]
                ps += [part("grip", [0.018, 0.018, 0.0275], [0, 0, 0.0325], color)]
            elif kind == "gasket":
                ps = [
                    part(
                        "edge_" + str(k),
                        [0.004, h, 0.006],
                        [sign * (h - 0.004), 0, 0.006],
                        [0.12, 0.13, 0.14],
                    )
                    for k, sign in enumerate((-1, 1))
                ]
                ps += [
                    part(
                        "end_" + str(k),
                        [h - 0.008, 0.004, 0.006],
                        [0, sign * (h - 0.004), 0.006],
                        [0.12, 0.13, 0.14],
                    )
                    for k, sign in enumerate((-1, 1))
                ]
                ps += [part("grip", [0.009, 0.018, 0.0275], [h + 0.009, 0, 0.0325], color)]
            else:
                ps = [
                    part("plate", [h, h, 0.004], [0, 0, 0.004], color),
                    part("grip", [0.018, 0.018, 0.0275], [0, 0, 0.0325], color),
                ]
            grasp = [h + 0.009, 0, 0.077] if kind == "gasket" else [0, 0, 0.077]
            write(
                kind + "_" + str(model),
                dict(
                    half_size=[h + (0.018 if kind == "gasket" else 0), h, 0.06],
                    mass_kg=0.05,
                    parts=ps,
                    grasp_local_offset_m=grasp,
                    grasp_offset_m=grasp[2],
                    place_offset_m=grasp[2],
                ),
                "movable",
            )
    for name, color in [("release_pad", [0.1, 0.55, 0.3]), ("shortage_pad", [0.85, 0.35, 0.05])]:
        write(
            name,
            dict(
                half_size=[0.09, 0.21, 0.005],
                support_height_m=0.01,
                contact_target=True,
                parts=[part("pad", [0.09, 0.21, 0.005], [0, 0, 0.005], color)],
            ),
            "static",
        )
    write(
        "slot_reference",
        dict(
            half_size=[0.06, 0.05, 0.001],
            support_height_m=0.008,
            parts=[
                dict(
                    **part("reference", [0.001, 0.001, 0.001], [0, 0, 0], [0.3, 0.3, 0.3]),
                    collision=False,
                    visible=False,
                )
            ],
        ),
        "static",
    )


if __name__ == "__main__":
    build()
    build_kits()
