"""Register the W-U14 carton's visible flap hinges to its wall tops.

The source OpenSource meshes have slanted hinge edges relative to their link
frames. Opening the links around those nominal frames separates the flaps from
the walls. Rigidly register each real visible edge; preserve every mesh, UV,
material and the nine existing collision panels. Move each flap collider by the
same rigid transform to retain visual/contact alignment. Write a private copy.
"""

import argparse
import hashlib
import json
import re
import shutil
from pathlib import Path

import yaml
from pxr import Gf, Usd, UsdGeom


def visible_points(stage, path):
    points = []
    for prim in Usd.PrimRange(stage.GetPrimAtPath(path)):
        if not prim.IsA(UsdGeom.Mesh):
            continue
        mesh = UsdGeom.Mesh(prim)
        if mesh.ComputeVisibility() == UsdGeom.Tokens.invisible:
            continue
        transform = mesh.ComputeLocalToWorldTransform(0)
        points.extend(transform.Transform(Gf.Vec3d(v)) for v in mesh.GetPointsAttr().Get())
    return points


def update_index(asset_root, output):
    """Add this standalone package without rebuilding or changing unrelated entries."""
    manifest = json.loads((output / "asset.json").read_text())
    relative = "assets/" + output.relative_to(asset_root).as_posix()
    row = {
        "id": f"containers:{manifest['asset_id']}:{output.parent.name}:v{manifest['version']}",
        "representation": "versioned_asset",
        "source": relative + "/asset.json",
        "source_key": [],
        "parameters": relative + "/" + manifest["parameters"],
        "usd": relative + "/" + manifest["usd"],
    }
    catalogue = asset_root / "catalog/containers.yaml"
    index = asset_root / "catalog/index.yaml"
    document = yaml.safe_load(catalogue.read_text())
    summary = yaml.safe_load(index.read_text())
    existing = [entry for entry in document["entries"] if entry["id"] == row["id"]]
    if existing and existing != [row]:
        raise ValueError("asset identity already has a different browsing entry")
    if not existing:
        document["entries"].append(row)
        document["entries"].sort(key=lambda entry: entry["id"])
    summary["categories"]["containers"]["entries"] = len(document["entries"])
    for name in (row["source"], row["parameters"]):
        record = {"path": name}
        if name in summary["sources"] and summary["sources"][name] != record:
            raise ValueError("source path already has a different browsing record")
        summary["sources"][name] = record
    catalogue.write_text(yaml.safe_dump(document, sort_keys=False, allow_unicode=False))
    index.write_text(yaml.safe_dump(summary, sort_keys=False, allow_unicode=False))


def build(asset_root, output, *, source=None):
    asset_root, output = asset_root.resolve(), output.resolve()
    source = (
        source
        or asset_root / "models/containers/inspection_carton/variants/artvip_order_380_open/v1"
    ).resolve()
    if not source.is_relative_to(asset_root) or not source.is_dir():
        raise ValueError("source must be an existing package inside the private asset root")
    if output.exists():
        raise FileExistsError(output)
    if output.parent != source.parent:
        raise ValueError("output must be a new sibling of the source package")
    if not re.fullmatch(r"v[1-9][0-9]*", output.name):
        raise ValueError("output must use a version directory such as v2")
    shutil.copytree(source, output)
    stage = Usd.Stage.Open(str(output / "asset.usda"))
    wall = visible_points(stage, "/Model/Visual/base")
    top = max(p[2] for p in wall)
    changes = []
    flaps = [("east", 0, 1, 5), ("west", 0, -1, 6), ("north", 1, 1, 7), ("south", 1, -1, 8)]
    for name, axis, sign, panel in flaps:
        path = "/Model/Visual/" + name
        points = visible_points(stage, path)
        span_axis = 1 - axis
        # The source hinge is the inward edge joining the two span ends. Ignore
        # hidden reconstructed meshes; they are not what the renderer displays.
        anchors = [
            min((p for p in points if side * p[span_axis] > 0), key=lambda p: sign * p[axis])
            for side in (-1, 1)
        ]
        midpoint = (anchors[0] + anchors[1]) / 2
        direction = (anchors[1] - anchors[0]).GetNormalized()
        span_direction = Gf.Vec3d(0)
        span_direction[span_axis] = 1
        rotation = Gf.Rotation(direction, span_direction)
        target = Gf.Vec3d(0, 0, top)
        target[axis] = sign * max(sign * p[axis] for p in wall)
        delta = (
            Gf.Matrix4d().SetTranslate(-midpoint)
            * Gf.Matrix4d().SetRotate(rotation)
            * Gf.Matrix4d().SetTranslate(target)
        )
        prim = stage.GetPrimAtPath(path)
        xform = UsdGeom.Xformable(prim)
        parent = UsdGeom.Xformable(prim.GetParent()).ComputeLocalToWorldTransform(0)
        local = xform.ComputeLocalToWorldTransform(0) * delta * parent.GetInverse()
        xform.MakeMatrixXform().Set(local)
        collider = stage.GetPrimAtPath(f"/Model/Collisions/panel_{panel}")
        collider_xform = UsdGeom.Xformable(collider)
        parent = UsdGeom.Xformable(collider.GetParent()).ComputeLocalToWorldTransform(0)
        local = collider_xform.ComputeLocalToWorldTransform(0) * delta * parent.GetInverse()
        collider_xform.MakeMatrixXform().Set(local)
        changes.append(
            {
                "flap": name,
                "matching_collision_panel": str(collider.GetPath()),
                "before_hinge_endpoints_m": [list(p) for p in anchors],
                "after_hinge_endpoints_m": [list(delta.Transform(p)) for p in anchors],
                "target_hinge_midpoint_m": list(target),
                "rotation_deg": rotation.GetAngle(),
                "midpoint_translation_m": list(target - midpoint),
            }
        )
    stage.GetRootLayer().Save()
    manifest = json.loads((output / "asset.json").read_text())
    manifest["version"] = int(output.name[1:])
    manifest["provenance"]["author_script"] = "scripts/build_assets/order_carton_seams.py"
    manifest["provenance"]["changes"] = (
        "Rigidly register four visible flap hinges and matching colliders to wall tops; preserve mesh topology, UVs, materials, all nine collision panels and task parameters."
    )
    (output / "asset.json").write_text(json.dumps(manifest, indent=2) + "\n")
    metadata = json.loads((output / "metadata.json").read_text())
    metadata["seam_correction"] = changes
    metadata["source_sha256"] = hashlib.sha256((source / "asset.usda").read_bytes()).hexdigest()
    metadata["source_variant"] = source.parent.name
    metadata["source_version"] = source.name
    metadata["candidate_sha256"] = hashlib.sha256((output / "asset.usda").read_bytes()).hexdigest()
    metadata["acceptance"] = {
        "collision_overlay": "pending",
        "functions": "pending",
        "robot_video": "pending",
    }
    (output / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(json.dumps(changes, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--asset-root", type=Path, required=True)
    parser.add_argument(
        "--source", type=Path, help="Source v1 package; defaults to the legacy open box"
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--update-index", action="store_true", help="Update this private library's browsing index"
    )
    args = parser.parse_args()
    build(args.asset_root, args.output, source=args.source)
    if args.update_index:
        update_index(args.asset_root.resolve(), args.output.resolve())
