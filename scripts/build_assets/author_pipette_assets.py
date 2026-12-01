"""Author the shared, graspable electronic pipette and its passive parking stand."""

import json
from pathlib import Path

import yaml

from rbench.env.scene.scene_types import EntitySpec
from scripts.build_assets.geometry import author

ROOT = Path(__file__).resolve().parents[2]


def part(name, half, position, color, **kwargs):
    return dict(name=name, half_size=half, position=position, color=color, **kwargs)


def build():
    white, blue, dark = [0.88, 0.91, 0.94], [0.03, 0.25, 0.55], [0.08, 0.10, 0.13]
    parts = [
        part("housing", [0.017, 0.022, 0.04], [0, 0, -0.015], white),
        part("grip_left", [0.002, 0.0225, 0.022], [-0.018, 0, 0], dark),
        part("grip_right", [0.002, 0.0225, 0.022], [0.018, 0, 0], dark),
        part("top_cap", [0.018, 0.023, 0.006], [0, 0, 0.03], blue),
        part("display", [0.012, 0.001, 0.009], [0, -0.023, -0.025], dark, collision=False),
        part("button", [0.005, 0.002, 0.004], [0, -0.024, -0.006], blue),
        part("parking_flange", [0.034, 0.028, 0.005], [0, 0, -0.055], blue),
        part("barrel", [0.010, 0.010, 0.030], [0, 0, -0.09], white, shape="cylinder", opacity=0.22),
        part(
            "liquid",
            [0.0075, 0.0075, 0.0005],
            [0, 0, -0.118],
            [0.08, 0.5, 0.85],
            shape="cylinder",
            opacity=0,
            collision=False,
        ),
        part("tip_collar", [0.0105, 0.0105, 0.006], [0, 0, -0.122], blue, shape="cylinder"),
        part(
            "tip_upper",
            [0.004, 0.004, 0.016],
            [0, 0, -0.143],
            white,
            shape="cylinder",
            opacity=0.65,
        ),
        part(
            "tip_lower",
            [0.0018, 0.0018, 0.008],
            [0, 0, -0.167],
            white,
            shape="cylinder",
            opacity=0.65,
        ),
    ]
    for i in range(7):
        parts.append(
            part(
                f"graduation_{i}",
                [0.004 if i % 2 == 0 else 0.0025, 0.0003, 0.0004],
                [0, -0.0101, -0.115 + i * 0.008],
                dark,
                collision=False,
            )
        )
    pump = dict(
        capacity_ml=6.0,
        stroke_m=0.02,
        max_speed_m_s=0.004,
        tip_local_m=[0, 0, -0.175],
        liquid_bottom_m=-0.118,
        liquid_height_m=0.055,
    )
    pipette = dict(
        parts=parts,
        half_size=[0.034, 0.028, 0.175],
        mass_kg=0.12,
        grasp_local_offset_m=[0, 0, 0.065],
        grasp_offset_m=0,
        center_of_mass_m=[0, 0, -0.045],
        electric_pump=pump,
    )
    stand_parts = [part("base", [0.070, 0.065, 0.008], [0, 0, 0.008], dark)]
    for x in (-0.053, 0.053):
        stand_parts.append(
            part("post_left" if x < 0 else "post_right", [0.007, 0.04, 0.096], [x, 0, 0.112], white)
        )
        stand_parts.append(
            part(
                "fork_left" if x < 0 else "fork_right",
                [0.012, 0.04, 0.004],
                [-0.031 if x < 0 else 0.031, 0, 0.210],
                blue,
            )
        )
    stand = dict(
        parts=stand_parts,
        half_size=[0.070, 0.065, 0.214],
        support_height_m=0.214,
        contact_target=True,
        mass_kg=1.0,
    )
    for name, params, role in [
        ("electronic_pipette", pipette, "movable"),
        ("pipette_stand", stand, "static"),
    ]:
        folder = ROOT / "assets/models/tools" / name / "variants/standard/v1"
        folder.mkdir(parents=True, exist_ok=True)
        spec = EntitySpec(name, role, "template/compound", (0, 0, 0), params)
        author(folder / "asset.usd", spec, "compound")
        (folder / "parameters.yaml").write_text(
            yaml.safe_dump(
                dict(asset_id="template/compound", parameters=dict(params, usd_path="asset.usd")),
                sort_keys=False,
            )
        )
        metadata = dict(
            physics={
                "mass_kg": params.get("mass_kg", 0),
                "attachment": "free rigid body; no robot joint"
                if role == "movable"
                else "static support",
            },
            visual={
                "design": name,
                "colors": "white housing, blue trim, dark grip",
                "materials": "polymer housing, transparent barrel",
            },
            geometry={"frame": "asset root; meters; +Z up", "half_size": params["half_size"]},
            active={
                "grasp": {"position_m": [0, 0, 0.065]},
                "tip": {"position_m": pump["tip_local_m"]},
                "pump": pump,
            }
            if role == "movable"
            else {},
            passive={"parking": {"position_m": [0, 0, 0.274]}} if role == "static" else {},
            limitations=[
                "Internal electric pump is a rate-limited stroke model, not a simulated piston joint. Liquid is a mass-conserving process visualization, not CFD."
            ],
            author_script="scripts/build_assets/author_pipette_assets.py",
        )
        (folder / "metadata.json").write_text(json.dumps(metadata, indent=2))
        (folder / "asset.json").write_text(
            json.dumps(
                dict(
                    asset_id=name,
                    version=1,
                    metadata="metadata.json",
                    parameters="parameters.yaml",
                    usd="asset.usd",
                    author_script="scripts/build_assets/author_pipette_assets.py",
                    license="Apache-2.0",
                ),
                indent=2,
            )
        )


if __name__ == "__main__":
    build()
