"""Measure wire/v2 retention capsules without changing the asset or task config.

Example: python -m scripts.build_assets.measure_wire_basket \
    --asset-usd /path/to/wire/v2/asset.usd --output basket-capsules.json
Requires usd-core and numpy; output must not already exist.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def _distance(points, start, end):
    start, end = np.asarray(start), np.asarray(end)
    delta = end - start
    length2 = delta @ delta
    if length2 <= 1e-12:
        raise ValueError("Degenerate measured capsule segment")
    fraction = np.clip((points - start) @ delta / length2, 0, 1)
    return np.linalg.norm(points - start - fraction[:, None] * delta, axis=1)


def measure(asset_usd):
    from pxr import Usd, UsdGeom, UsdPhysics

    source = Path(asset_usd)
    stage = Usd.Stage.Open(str(source))
    if (
        not stage
        or UsdGeom.GetStageUpAxis(stage) != "Z"
        or UsdGeom.GetStageMetersPerUnit(stage) != 1
    ):
        raise ValueError("Expected a metre-scale Z-up wire/v2 asset")
    capsules, fit = [], []
    wires = rails = 0
    for prim in stage.Traverse():
        path = str(prim.GetPath())
        if not prim.HasAPI(UsdPhysics.CollisionAPI):
            continue
        if UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Get() is False:
            continue
        if "/Floor/" in path or "/EntryLip/" in path:
            continue  # Floor and the low entry lip have separate scoring checks.
        if not prim.IsA(UsdGeom.Mesh) or not any(
            name in path for name in ("BasketWire", "BasketRail")
        ):
            raise ValueError(f"Unexpected enabled collider in wire/v2: {path}")
        mesh = UsdGeom.Mesh(prim)
        matrix = np.asarray(UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(0))
        vertices = np.asarray(mesh.GetPointsAttr().Get(), dtype=float)
        if vertices.ndim != 2 or vertices.shape[1] != 3 or not np.isfinite(vertices).all():
            raise ValueError(f"Invalid mesh vertices: {path}")
        vertices = vertices @ matrix[:3, :3] + matrix[3, :3]
        if not np.isfinite(vertices).all():
            raise ValueError(f"Nonfinite transformed mesh vertices: {path}")
        if "BasketWire" in path:
            if len(vertices) != 40:
                raise ValueError(f"Expected a 40-vertex vertical wire: {path}")
            center = (vertices[:, :2].min(0) + vertices[:, :2].max(0)) / 2
            start, end = [*center, vertices[:, 2].min()], [*center, vertices[:, 2].max()]
            local = [(np.round(start, 8).tolist(), np.round(end, 8).tolist(), 0.00120002)]
            wires += 1
        else:
            if len(vertices) != 80:
                raise ValueError(f"Expected two caps and six ten-vertex rail rings: {path}")
            rings = vertices.reshape(8, 10, 3).mean(axis=1)
            if not np.allclose(rings[:2], rings[[7, 2]], rtol=0, atol=1e-8):
                raise ValueError(f"Unexpected rail end-cap/ring ordering: {path}")
            local = [
                (np.round(a, 8).tolist(), np.round(b, 8).tolist(), 0.00150002)
                for a, b in zip(rings[2:-1], rings[3:])
            ]
            rails += 1
        indices = np.asarray(mesh.GetFaceVertexIndicesAttr().Get(), dtype=int)
        counts = np.asarray(mesh.GetFaceVertexCountsAttr().Get(), dtype=int)
        if (
            not len(counts)
            or np.any(counts < 3)
            or counts.sum() != len(indices)
            or np.any(indices < 0)
            or np.any(indices >= len(vertices))
        ):
            raise ValueError(f"Invalid face topology: {path}")
        offset, worst = 0, -float("inf")
        for count in counts:
            face = vertices[indices[offset : offset + count]]
            offset += count
            # Every face's vertices must fit inside the SAME convex capsule.
            # Its entire polygon/triangulation then fits, not just sampled points.
            error = min(float(np.max(_distance(face, a, b)) - radius) for a, b, radius in local)
            worst = max(worst, error)
        if worst > 1e-12:
            raise ValueError(f"Capsules do not enclose {path}; outside by {worst:.9g} m")
        fit.append({"prim": path, "max_face_vertex_outside_capsule_m": worst})
        capsules.extend([*a, *b, radius] for a, b, radius in local)
    if (wires, rails, len(capsules)) != (36, 2, 46):
        raise ValueError(f"Expected 36 wires and two rails; found {wires} wires, {rails} rails")
    return {
        "source_asset": str(source),
        "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "coordinate_frame": "basket root, metres",
        "interior_wire_capsules_m": capsules,
        "face_enclosure": fit,
        "maximum_uncovered_distance_m": max(
            row["max_face_vertex_outside_capsule_m"] for row in fit
        ),
        "conservatism": {
            "radius_padding_m": 2e-8,
            "straight_wire_radial_excess_bound_m": 0.0012 * (1 - np.cos(np.pi / 10)) + 2e-8,
            "straight_rail_radial_excess_bound_m": 0.0015 * (1 - np.cos(np.pi / 10)) + 2e-8,
            "flat_end_spherical_cap_excess_bound_m": 0.00150002,
            "note": "Radial bounds apply to straight decagonal sections, not rail elbows or flat ends. Keep independent interior-side, low-entry and floor checks.",
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--asset-usd", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        if args.output.exists() or args.output.is_symlink():
            raise FileExistsError(f"Refusing to overwrite output: {args.output}")
        result = measure(args.asset_usd)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("x") as stream:
            json.dump(result, stream, indent=2)
            stream.write("\n")
    except (OSError, ValueError, RuntimeError, ImportError) as error:
        parser.exit(1, f"Wire basket measurement failed: {error}\n")
    print(f"Measured 46 capsules; all wire/rail faces enclosed. Output: {args.output}")


if __name__ == "__main__":
    main()
