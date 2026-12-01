"""Author grasp-access cartons with original ArtVIP visuals and matching colliders."""

import json

from scripts.build_assets.inspection_cartons import OUTPUT, build


def main():
    results = []
    for suffix, angle in (("open", 130), ("half_open", 70)):
        name = "task1_access_" + suffix
        result = build(
            name,
            angle,
            scale=(2.8, 5.0, 1.2),
            mass_kg=0.448,
            flap_angles={"east": 270, "west": 270},
        )
        path = OUTPUT / name / "v1/asset.json"
        data = json.loads(path.read_text())
        data.setdefault("provenance", {})["author_script"] = (
            "scripts/build_assets/task1_access_cartons.py"
        )
        data["adaptations"] = [
            "24.4 percent longer along conveyor than compact carton; all source UVs/materials retained.",
            "End flaps fold outside against end walls; side flaps retain full/half-open preset and visual occlusion.",
            "All nine collider panels regenerated from the same transformed source visual geometry.",
        ]
        path.write_text(json.dumps(data, indent=2) + "\n")
        results.append(result)
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
