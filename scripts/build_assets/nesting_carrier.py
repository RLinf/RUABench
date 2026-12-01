"""Keep task46's approved tray, replacing its world slider with a free rigid body."""

import json
from pathlib import Path

import yaml
from pxr import Sdf, Usd, UsdGeom, UsdPhysics


def main():
    root = Path(__file__).resolve().parents[2]
    source = (
        root
        / "assets/selected_user_work/assembly/assets/models/open_assets_task45_46/nest_carrier/v2"
    )
    dest = source.parent.parent / "nest_carrier_belt/v2"
    dest.mkdir(parents=True, exist_ok=True)
    old = Usd.Stage.Open(str(source / "asset.usd"))
    stage = Usd.Stage.CreateNew(str(dest / "asset.usd"))
    Sdf.CopySpec(old.Flatten(), "/Model/moving", stage.GetRootLayer(), "/Model")
    # The source slider's decorative carriage projects below the tray and has
    # no collider. A free belt-supported tray must not carry that rail mount.
    assert stage.GetPrimAtPath("/Model/SliderMount")
    stage.RemovePrim("/Model/SliderMount")
    stage.SetDefaultPrim(stage.GetPrimAtPath("/Model"))
    UsdGeom.SetStageMetersPerUnit(stage, 1)
    UsdGeom.SetStageUpAxis(stage, "Z")
    assert not any(p.IsA(UsdPhysics.Joint) for p in stage.Traverse())
    stage.GetRootLayer().Save()
    src = yaml.safe_load((source / "parameters.yaml").read_text())["parameters"]
    p = {
        k: src[k]
        for k in [
            "mass_kg",
            "inertia_diagonal_kg_m2",
            "center_of_mass_m",
            "principal_axes_wxyz",
            "support_height_m",
            "collider_contacts",
        ]
    }
    p.update(
        usd_path="asset.usd",
        half_size=[0.117, 0.078, 0.027],
        support_contacts=["conveyor"],
        physics_material=dict(static_friction=0.8, dynamic_friction=0.65, restitution=0),
    )
    (dest / "parameters.yaml").write_text(
        yaml.safe_dump({"asset_id": "template/cube", "parameters": p}, sort_keys=False)
    )
    metadata = {
        "physics": {
            "kind": "free rigid body",
            "mass_kg": p["mass_kg"],
            "drive": "physical conveyor contact velocity; no tray joint or scripted pose/velocity",
        },
        "visual": {"source": "../../nest_carrier/v2/asset.usd moving subtree, SliderMount removed"},
        "passive": {
            "support_surface": {
                "frame": "Model",
                "z_m": p["support_height_m"],
                "consumer": "assembly nesting contact predicates",
            },
            "belt_support": {"consumer": "support_contact_n.conveyor"},
        },
        "provenance": {
            "source": "../../nest_carrier/v2",
            "author_script": "scripts/build_assets/nesting_carrier.py",
            "changes": "Extracted original moving subtree; world-fixed prismatic joint and non-colliding SliderMount omitted for belt transport. Tray visual, collider geometry, mass and inertia preserved.",
        },
    }
    (dest / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    (dest / "asset.json").write_text(
        json.dumps(
            {
                "asset_id": "nest_carrier_belt",
                "version": 2,
                "units": "m_kg_s",
                "usd": "asset.usd",
                "parameters": "parameters.yaml",
                "metadata": "metadata.json",
                "provenance": metadata["provenance"],
            },
            indent=2,
        )
        + "\n"
    )
    (dest / "SOURCE.md").write_text(
        "# Free belt-supported nesting carrier\n\nDerived from ../../nest_carrier/v2; see its source attribution. The world slider joint and decorative SliderMount are omitted: the latter extends 19 mm below the tray and intersected the conveyor without physical contact. The tray's own mesh, colliders, mass and inertia are unchanged. The original slider source remains unchanged. Reproduce: `python -m scripts.build_assets.nesting_carrier`.\n"
    )


if __name__ == "__main__":
    main()
