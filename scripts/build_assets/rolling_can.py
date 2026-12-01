"""Author an additive analytic rolling collider; run from repository root."""

import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "assets/models/objects/spray_can/variants"
SOURCE = BASE / "robodojo_00000_sidefall/v1"
DEST = BASE / "robodojo_00000_smooth_roll/v1"
RADIUS = 0.024687664583325386
LENGTH = 0.13798745424719528


def main():
    DEST.mkdir(parents=True, exist_ok=True)
    height = LENGTH - 2 * RADIUS
    (DEST / "asset.usd").write_text(f"""#usda 1.0
(
    defaultPrim = "Model"
    metersPerUnit = 1
    upAxis = "Z"
)
def Xform "Model" (
    prepend references = @../../robodojo_00000_sidefall/v1/asset.usd@
)
{{
    def Capsule "SmoothRollingSurface" (
        prepend apiSchemas = ["PhysicsCollisionAPI"]
    )
    {{
        double radius = {RADIUS!r}
        double height = {height!r}
        uniform token axis = "Y"
        token visibility = "invisible"
        bool physics:collisionEnabled = true
        float3[] extent = [({-RADIUS}, {-LENGTH / 2}, {-RADIUS}), ({RADIUS}, {LENGTH / 2}, {RADIUS})]
    }}
}}
""")
    (DEST / "parameters.yaml").write_text(
        (SOURCE / "parameters.yaml").read_text().rstrip()
        + f"\n  containment_geometry:\n    type: cylinder\n    axis: 1\n    radius_m: {RADIUS!r}\n    half_length_m: {LENGTH / 2!r}\n"
    )
    metadata = json.loads((SOURCE / "metadata.json").read_text())
    metadata["source"] = "../../robodojo_00000_sidefall/v1"
    metadata["provenance"]["script"] = "scripts/build_assets/rolling_can.py"
    metadata["provenance"]["adaptation"] = (
        "Add analytic Y capsule inside ideal cylinder envelope; retain all original colliders, visuals, explicit mass and inertia."
    )
    metadata["physics"]["collision"] = (
        "Original four convex sectors plus additive analytic capsule, Y axis"
    )
    metadata["physics"]["capsule_height_m"] = height
    metadata["physics"]["maximum_polygon_chord_gap_m"] = RADIUS * (1 - math.cos(math.pi / 192))
    metadata["acceptance"] = "Candidate: low-slope physical test required; not task acceptance."
    (DEST / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    asset = json.loads((SOURCE / "asset.json").read_text())
    asset["asset_id"] = "spray_can_robodojo_00000_smooth_roll"
    (DEST / "asset.json").write_text(json.dumps(asset, indent=2) + "\n")
    (DEST / "SOURCE.md").write_text("""# Additive analytic rolling collision candidate

Source appearance, attribution and license: `../../robodojo_00000_sidefall/v1/SOURCE.md` and its metadata provenance chain. No source mesh or texture is replaced.

Reproduce: `python3 -m scripts.build_assets.rolling_can` from repository root.

The Y-axis capsule has radius equal to the source cylinder, with straight height `length - 2 * radius`. Its hemispherical ends stay inside the original ideal cylinder envelope. All four source convex sectors remain enabled. The capsule fills their approximately 3.30 micrometer radial chord error; it does not shrink or remove source collision. Explicit source mass, center of mass and diagonal inertia are inherited without changes. Compound child overlap is deliberate; the children belong to one rigid body.

This is a collision candidate, not a complete task success or human asset acceptance. No velocity or motion script is introduced.
""")
    print(DEST)


if __name__ == "__main__":
    main()
