"""Create a separate receiving-insert variant with matching visual and collision clearance."""

import argparse
import json
import os
from collections import defaultdict
from pathlib import Path


def convex_cells(mesh):
    import numpy as np
    from scipy.spatial import ConvexHull

    points = np.asarray(mesh.GetPointsAttr().Get(), dtype=float)
    zlo, zhi = points[:, 2].min(), points[:, 2].max()
    counts = mesh.GetFaceVertexCountsAttr().Get()
    indices = mesh.GetFaceVertexIndicesAttr().Get()
    polygons = []
    at = 0
    for count in counts:
        ids = list(indices[at : at + count])
        at += count
        if np.all(np.abs(points[ids, 2] - zhi) < 1e-7):
            hull = ConvexHull(points[ids, :2])
            polygons.append((set(ids), hull.volume))
    area = sum(x[1] for x in polygons)
    while True:
        edges = defaultdict(list)
        for i, (ids, a) in enumerate(polygons):
            ids = list(ids)
            hull = ConvexHull(points[ids, :2])
            ring = [ids[j] for j in hull.vertices]
            for j in range(len(ring)):
                edges[tuple(sorted((ring[j - 1], ring[j])))].append(i)
        merged = False
        for owners in edges.values():
            if len(owners) != 2:
                continue
            i, j = owners
            a, aa = polygons[i]
            b, ab = polygons[j]
            ids = a | b
            if len(ids) > 64:
                continue
            hull = ConvexHull(points[list(ids), :2])
            if abs(hull.volume - aa - ab) < 1e-12:
                polygons[i] = (ids, aa + ab)
                polygons.pop(j)
                merged = True
                break
        if not merged:
            break
    cells = []
    for ids, a in polygons:
        ids = list(ids)
        hull = ConvexHull(points[ids, :2])
        cells.append(points[[ids[i] for i in hull.vertices], :2])
    return cells, zlo, zhi, area


def author(source, output, clearance_m):
    import mapbox_earcut
    import numpy as np
    import yaml
    from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics
    from shapely.geometry import Polygon

    from rbench.task.tasks.w_u03 import _mesh as _mesh
    from rbench.task.tasks.w_u03 import _opening as _opening

    source, output = Path(source).resolve(), Path(output).resolve()
    library = (Path(__file__).resolve().parents[2] / "assets").resolve()
    if output.is_relative_to(library):
        raise ValueError(
            "Author outside the production assets directory; promote a checked candidate separately"
        )
    if output.exists() or source == output or not 0 < clearance_m <= 0.01:
        raise ValueError("Use a new variant and a positive clearance of at most 10 mm")
    stage = Usd.Stage.Open(str(source / "asset.usd"))
    insert = next(p for p in stage.Traverse() if p.GetName() in ("MatchedInsert", "insert_visual"))
    points, faces = _mesh(insert, Gf.Matrix4d(1))
    hole, _ = _opening(points, faces)
    low, high = points[:, 2].min(), points[:, 2].max()
    from scipy.spatial import ConvexHull

    outer = Polygon(points[ConvexHull(points[:, :2]).vertices, :2])
    original = Polygon(hole)
    expanded = original.buffer(clearance_m, quad_segs=4, join_style="round")
    if expanded.geom_type != "Polygon" or len(expanded.interiors) or not outer.contains(expanded):
        raise ValueError(
            "Clearance would remove the outer insert wall or create an invalid opening"
        )
    rings = [np.asarray(outer.exterior.coords)[:-1], np.asarray(expanded.exterior.coords)[:-1]]
    xy = np.concatenate(rings)
    ends = np.cumsum([len(r) for r in rings], dtype=np.uint32)
    top_faces = mapbox_earcut.triangulate_float64(xy, ends).reshape(-1, 3)
    n = len(xy)
    vertices = np.concatenate([np.c_[xy, np.full(n, z)] for z in (low, high)])
    faces = [list(reversed(f)) for f in top_faces] + [(f + n).tolist() for f in top_faces]
    at = 0
    for ring in rings:
        for k in range(len(ring)):
            a, b = at + k, at + (k + 1) % len(ring)
            faces.append([a, b, b + n, a + n])
        at += len(ring)
    output.mkdir(parents=True)
    result = Usd.Stage.CreateNew(str(output / "asset.usd"))
    root = UsdGeom.Xform.Define(result, "/Model").GetPrim()
    result.SetDefaultPrim(root)
    UsdGeom.SetStageUpAxis(result, "Z")
    UsdGeom.SetStageMetersPerUnit(result, 1)
    root.GetReferences().AddReference(os.path.relpath(source / "asset.usd", output))
    target = UsdGeom.Mesh(result.GetPrimAtPath(insert.GetPath()))
    for child in list(target.GetPrim().GetChildren()):
        child.SetActive(False)
    target.CreatePointsAttr([Gf.Vec3f(*map(float, v)) for v in vertices])
    target.CreateFaceVertexCountsAttr([len(f) for f in faces])
    target.CreateFaceVertexIndicesAttr([int(i) for f in faces for i in f])
    target.CreateSubdivisionSchemeAttr("none")
    target.CreateExtentAttr(
        [Gf.Vec3f(*map(float, vertices.min(0))), Gf.Vec3f(*map(float, vertices.max(0)))]
    )
    target.GetNormalsAttr().Block()
    for attr in target.GetPrim().GetAttributes():
        if attr.GetName().startswith("primvars:"):
            attr.Block()
    UsdPhysics.CollisionAPI.Apply(target.GetPrim()).CreateCollisionEnabledAttr(False)
    UsdPhysics.MeshCollisionAPI.Apply(target.GetPrim()).CreateApproximationAttr("convexHull")
    cells, _, _, area = convex_cells(target)
    for i, cell in enumerate(cells):
        count = len(cell)
        v = [Gf.Vec3f(float(x), float(y), float(z)) for z in (low, high) for x, y in cell]
        f = [list(reversed(range(count))), list(range(count, 2 * count))]
        f += [[k, (k + 1) % count, (k + 1) % count + count, k + count] for k in range(count)]
        collider = UsdGeom.Mesh.Define(result, insert.GetPath().AppendChild(f"ClearanceCell{i:03}"))
        collider.CreatePointsAttr(v)
        collider.CreateFaceVertexCountsAttr([len(x) for x in f])
        collider.CreateFaceVertexIndicesAttr([j for x in f for j in x])
        collider.CreateSubdivisionSchemeAttr("none")
        collider.CreateVisibilityAttr("invisible")
        UsdPhysics.CollisionAPI.Apply(collider.GetPrim()).CreateCollisionEnabledAttr(True)
        UsdPhysics.MeshCollisionAPI.Apply(collider.GetPrim()).CreateApproximationAttr("convexHull")
        collider.GetPrim().CreateAttribute(
            "physxCollision:contactOffset", Sdf.ValueTypeNames.Float
        ).Set(0.00025)
        collider.GetPrim().CreateAttribute(
            "physxCollision:restOffset", Sdf.ValueTypeNames.Float
        ).Set(0.0)
    result.GetRootLayer().Save()
    params = yaml.safe_load((source / "parameters.yaml").read_text())
    params["parameters"]["usd_path"] = "asset.usd"
    (output / "parameters.yaml").write_text(yaml.safe_dump(params, sort_keys=False))
    meta_path = source / "metadata.json"
    metadata = json.loads(meta_path.read_text()) if meta_path.exists() else {}
    metadata.pop("collision_cells", None)
    metadata["dynamic_mesh_approximations"] = [
        "Exact convex cells of the widened visible insert; original tray, floor, joint and mass retained."
    ]
    metadata.update(
        source=os.path.relpath(source / "parameters.yaml", output),
        clearance_change_m=clearance_m,
        geometry=dict(
            opening_offset_m=clearance_m,
            insert_z_m=[float(low), float(high)],
            collision_cells=len(cells),
            visual_ring_area_m2=float(area),
            opening_area_m2=float(expanded.area),
            original_opening_area_m2=float(original.area),
        ),
        limitations=["Only W-U03 selects this variant; native evidence is recorded separately."],
    )
    (output / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    old_path = source / "asset.json"
    manifest = json.loads(old_path.read_text()) if old_path.exists() else {}
    manifest.update(
        asset_id=f"{source.parents[2].name}_{output.parent.name}",
        category=source.parents[3].name,
        family=source.parents[2].name,
        variant=output.parent.name,
        version=1,
        units="m_kg_s",
        usd="asset.usd",
        parameters="parameters.yaml",
        metadata="metadata.json",
        files=["asset.usd", "parameters.yaml", "metadata.json", "asset.json"],
        dependencies=[os.path.relpath(source / "asset.usd", output)],
        provenance=dict(
            source=os.path.relpath(source / "asset.json", output)
            if old_path.exists()
            else os.path.relpath(source / "parameters.yaml", output),
            license="Original source notices retained through referenced asset",
            authoring="Offline planar offset of the real insert, with exact convex collision cells",
        ),
        acceptance=dict(software="not_checked", native="not_checked"),
    )
    (output / "asset.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return dict(
        source=str(source),
        output=str(output),
        extra_clearance_m=clearance_m,
        collision_cells=len(cells),
        original_opening_xy_m=hole.tolist(),
        opening_xy_m=np.asarray(expanded.exterior.coords)[:-1].tolist(),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--clearance-m", type=float, default=0.004)
    args = parser.parse_args()
    print(json.dumps(author(args.source, args.output, args.clearance_m)))


if __name__ == "__main__":
    main()
