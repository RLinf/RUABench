"""CPU-only smooth visual geometry for the electrorecovery apparatus.

All dimensions and path points are in the local frame of ``base``. Parent
transforms are untouched. Existing colliders are retained as hidden siblings;
new visual meshes never acquire collision APIs. No Isaac/GPU import is needed.
"""

import math

from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade


def _add(a, b):
    return tuple(x + y for x, y in zip(a, b))


def _sub(a, b):
    return tuple(x - y for x, y in zip(a, b))


def _mul(a, s):
    return tuple(x * s for x in a)


def _dot(a, b):
    return sum(x * y for x, y in zip(a, b))


def _cross(a, b):
    return (a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0])


def _unit(a):
    length = math.sqrt(_dot(a, a))
    if length < 1e-12:
        raise ValueError("degenerate direction in visual geometry")
    return _mul(a, 1 / length)


def _xyz(value, name):
    if len(value) != 3 or any(not math.isfinite(float(v)) for v in value):
        raise ValueError(f"{name} requires three finite coordinates")
    return tuple(float(v) for v in value)


def _replace_geometry(stage, base, materialpath):
    base = str(base).rstrip("/")
    if not Sdf.Path(base).IsAbsolutePath() or not Sdf.Path(base).IsPrimPath() or base == "/":
        raise ValueError("base must be an absolute USD prim path")
    parent = stage.GetPrimAtPath(base)
    if not parent:
        parent = UsdGeom.Xform.Define(stage, base).GetPrim()
    path = base + "/geometry"
    previous = stage.GetPrimAtPath(path)
    material = None
    if materialpath is not None:
        material = UsdShade.Material.Get(stage, str(materialpath))
        if not material:
            raise ValueError(f"material prim does not exist: {materialpath}")
    elif previous:
        material = UsdShade.MaterialBindingAPI(previous).ComputeBoundMaterial()[0]
    if previous:
        colliding = any(p.HasAPI(UsdPhysics.CollisionAPI) for p in Usd.PrimRange(previous))
        if colliding:
            collision_path = base + "/collision_geometry"
            if stage.GetPrimAtPath(collision_path):
                raise ValueError(f"refusing to replace existing collider: {collision_path}")
            # Flatten only into memory: copy the composed original geometry,
            # including local scale, collision properties and physics binding.
            layer = stage.GetEditTarget().GetLayer()
            if not Sdf.CopySpec(stage.Flatten(), path, layer, collision_path):
                raise RuntimeError("unable to preserve original collider")
            UsdGeom.Imageable(stage.GetPrimAtPath(collision_path)).MakeInvisible()
        stage.RemovePrim(path)
        if stage.GetPrimAtPath(path):
            raise ValueError(
                "replace geometry in its authored asset stage, not a reference-only overlay"
            )
    mesh = UsdGeom.Mesh.Define(stage, path)
    mesh.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
    if material:
        UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(material)
    return mesh


def _set_mesh(mesh, points, faces, normals):
    if any(not math.isfinite(v) for p in (*points, *normals) for v in p):
        raise ValueError("non-finite mesh coordinates or normals")
    mesh.CreatePointsAttr([Gf.Vec3f(*p) for p in points])
    mesh.CreateFaceVertexCountsAttr([len(f) for f in faces])
    mesh.CreateFaceVertexIndicesAttr([i for f in faces for i in f])
    mesh.CreateNormalsAttr([Gf.Vec3f(*n) for n in normals])
    mesh.SetNormalsInterpolation(UsdGeom.Tokens.faceVarying)
    mesh.CreateExtentAttr(UsdGeom.PointBased.ComputeExtent(mesh.GetPointsAttr().Get()))
    return mesh


def _catmull_rom(points, samples_per_segment):
    """Centripetal Catmull–Rom through all guides, with reflected end guides."""
    pts = [_xyz(p, "path point") for p in points]
    clean = []
    for point in pts:
        if not clean or math.dist(point, clean[-1]) > 1e-9:
            clean.append(point)
    if len(clean) < 2:
        raise ValueError("tube needs at least two distinct guide points")
    if len(clean) == 2:
        return [
            _add(clean[0], _mul(_sub(clean[1], clean[0]), i / samples_per_segment))
            for i in range(samples_per_segment + 1)
        ]
    padded = [_sub(_mul(clean[0], 2), clean[1]), *clean, _sub(_mul(clean[-1], 2), clean[-2])]
    samples = []
    for i in range(len(clean) - 1):
        p = padded[i : i + 4]
        t = [0.0]
        for a, b in zip(p, p[1:]):
            t.append(t[-1] + math.sqrt(math.dist(a, b)))

        def lerp(a, b, ta, tb, value):
            return _add(_mul(a, (tb - value) / (tb - ta)), _mul(b, (value - ta) / (tb - ta)))

        for j in range(samples_per_segment):
            value = t[1] + (t[2] - t[1]) * j / samples_per_segment
            a = [lerp(p[k], p[k + 1], t[k], t[k + 1], value) for k in range(3)]
            b = [lerp(a[k], a[k + 1], t[k], t[k + 2], value) for k in range(2)]
            samples.append(lerp(b[0], b[1], t[1], t[2], value))
    return [*samples, clean[-1]]


def smooth_tube(
    stage, base, points, radius, materialpath=None, *, samples_per_segment=16, radial_segments=20
):
    """Create a capped smooth cable through guide points, returning UsdGeom.Mesh.

    Catmull–Rom can leave the control polygon: route guides with clearance from
    fixtures. This is visual geometry, not a deformable cable simulation.
    """
    if not math.isfinite(radius) or radius <= 0:
        raise ValueError("tube radius must be positive and finite")
    if samples_per_segment < 2 or radial_segments < 8:
        raise ValueError("tube requires >=2 path samples and >=8 radial segments")
    centers = _catmull_rom(points, samples_per_segment)
    tangents = [
        _unit(_sub(centers[min(i + 1, len(centers) - 1)], centers[max(i - 1, 0)]))
        for i in range(len(centers))
    ]
    tangent = tangents[0]
    reference = min(((1, 0, 0), (0, 1, 0), (0, 0, 1)), key=lambda a: abs(_dot(a, tangent)))
    normal = _unit(_cross(tangent, reference))
    vertices, vertex_normals = [], []
    for center, tangent in zip(centers, tangents):
        projected = _sub(normal, _mul(tangent, _dot(normal, tangent)))
        if _dot(projected, projected) < 1e-12:
            reference = min(((1, 0, 0), (0, 1, 0), (0, 0, 1)), key=lambda a: abs(_dot(a, tangent)))
            projected = _cross(tangent, reference)
        normal = _unit(projected)
        binormal = _unit(_cross(tangent, normal))
        for k in range(radial_segments):
            angle = 2 * math.pi * k / radial_segments
            radial = _add(_mul(normal, math.cos(angle)), _mul(binormal, math.sin(angle)))
            vertices.append(_add(center, _mul(radial, radius)))
            vertex_normals.append(radial)
    faces, normals = [], []
    for i in range(len(centers) - 1):
        for j in range(radial_segments):
            face = [
                i * radial_segments + j,
                i * radial_segments + (j + 1) % radial_segments,
                (i + 1) * radial_segments + (j + 1) % radial_segments,
                (i + 1) * radial_segments + j,
            ]
            faces.append(face)
            normals.extend(vertex_normals[v] for v in face)
    for end, sign in ((0, -1), (len(centers) - 1, 1)):
        center_index = len(vertices)
        vertices.append(centers[end])
        for j in range(radial_segments):
            face = [
                center_index,
                end * radial_segments + j,
                end * radial_segments + (j + 1) % radial_segments,
            ]
            if sign < 0:
                face.reverse()
            faces.append(face)
            normals.extend([_mul(tangents[end], sign)] * 3)
    return _set_mesh(_replace_geometry(stage, base, materialpath), vertices, faces, normals)


def beveled_box(stage, base, half_size, bevel=0.002, materialpath=None, *, bevel_segments=5):
    """Replace a box visual with a rounded cuboid; retain its original collider.

    The analytic surface is the Minkowski sum of a smaller box and a sphere.
    Six face grids share welded seam vertices and carry analytic outward normals.
    """
    half = _xyz(half_size, "half_size")
    if min(half) <= 0 or not math.isfinite(bevel) or not 0 < bevel < min(half):
        raise ValueError("bevel must be positive and smaller than every half size")
    if bevel_segments < 2:
        raise ValueError("bevel needs at least two segments")
    core = [h - bevel for h in half]
    coordinates = [
        sorted(
            set(
                [-h + bevel * i / bevel_segments for i in range(bevel_segments + 1)]
                + [0.0]
                + [h - bevel + bevel * i / bevel_segments for i in range(bevel_segments + 1)]
            )
        )
        for h in half
    ]
    vertices, faces, normals, lookup = [], [], [], {}
    for axis in range(3):
        u, v = (axis + 1) % 3, (axis + 2) % 3
        for sign in (-1, 1):
            grid, directions = {}, {}
            for i, x in enumerate(coordinates[u]):
                for j, y in enumerate(coordinates[v]):
                    p = [0.0, 0.0, 0.0]
                    p[axis], p[u], p[v] = sign * half[axis], x, y
                    q = [max(-core[k], min(core[k], p[k])) for k in range(3)]
                    normal = _unit(_sub(p, q))
                    point = _add(q, _mul(normal, bevel))
                    key = tuple(round(value, 12) for value in point)
                    if key not in lookup:
                        lookup[key] = len(vertices)
                        vertices.append(point)
                    grid[i, j], directions[i, j] = lookup[key], normal
            for i in range(len(coordinates[u]) - 1):
                for j in range(len(coordinates[v]) - 1):
                    keys = [(i, j), (i + 1, j), (i + 1, j + 1), (i, j + 1)]
                    if sign < 0:
                        keys.reverse()
                    faces.append([grid[key] for key in keys])
                    normals.extend(directions[key] for key in keys)
    return _set_mesh(_replace_geometry(stage, base, materialpath), vertices, faces, normals)


def cpu_smoke_check():
    """Exercise USD topology, bounds, normals and collider preservation in memory."""
    stage = Usd.Stage.CreateInMemory()
    parent = UsdGeom.Xform.Define(stage, "/Box")
    parent.AddTranslateOp().Set(Gf.Vec3d(0.1, 0.2, 0.3))
    original = UsdGeom.Cube.Define(stage, "/Box/geometry")
    original.CreateSizeAttr(2)
    original.AddScaleOp().Set(Gf.Vec3f(0.1, 0.05, 0.02))
    UsdPhysics.CollisionAPI.Apply(original.GetPrim())
    material = UsdShade.Material.Define(stage, "/Material")
    UsdShade.MaterialBindingAPI.Apply(original.GetPrim()).Bind(material)
    meshes = [
        beveled_box(stage, "/Box", (0.1, 0.05, 0.02)),
        smooth_tube(
            stage,
            "/Cable",
            [(0, 0, 0), (0.1, 0, 0.02), (0.16, 0.08, 0.06), (0.2, 0.2, 0.06)],
            0.003,
            materialpath="/Material",
        ),
    ]
    assert stage.GetPrimAtPath("/Box/collision_geometry").HasAPI(UsdPhysics.CollisionAPI)
    assert (
        UsdGeom.Imageable(stage.GetPrimAtPath("/Box/collision_geometry")).ComputeVisibility()
        == "invisible"
    )
    assert parent.GetOrderedXformOps()[0].Get() == Gf.Vec3d(0.1, 0.2, 0.3)
    report = {}
    for mesh in meshes:
        pts = mesh.GetPointsAttr().Get()
        indices = mesh.GetFaceVertexIndicesAttr().Get()
        counts = mesh.GetFaceVertexCountsAttr().Get()
        ok, reason = UsdGeom.Mesh.ValidateTopology(indices, counts, len(pts))
        assert ok, reason
        assert all(math.isfinite(v) for p in pts for v in p)
        ns = mesh.GetNormalsAttr().Get()
        assert len(ns) == len(indices)
        assert all(abs(math.sqrt(sum(v * v for v in n)) - 1) < 1e-5 for n in ns)
        assert not mesh.GetPrim().HasAPI(UsdPhysics.CollisionAPI)
        edges = {}
        offset = 0
        for count in counts:
            face = list(indices[offset : offset + count])
            offset += count
            assert len(set(face)) == count
            a, b, c = (tuple(pts[i]) for i in face[:3])
            assert (
                math.sqrt(_dot(_cross(_sub(b, a), _sub(c, a)), _cross(_sub(b, a), _sub(c, a))))
                > 1e-12
            )
            for a, b in zip(face, face[1:] + face[:1]):
                key = tuple(sorted((a, b)))
                edges[key] = edges.get(key, 0) + 1
        assert set(edges.values()) == {2}, "surface must be a closed two-manifold"
        assert (
            UsdShade.MaterialBindingAPI(mesh.GetPrim()).ComputeBoundMaterial()[0].GetPath()
            == "/Material"
        )
        report[str(mesh.GetPath())] = {
            "vertices": len(pts),
            "faces": len(counts),
            "topology": "valid",
        }
    for axis, half in enumerate((0.1, 0.05, 0.02)):
        values = [p[axis] for p in meshes[0].GetPointsAttr().Get()]
        assert abs(min(values) + half) < 1e-7 and abs(max(values) - half) < 1e-7
    return report


if __name__ == "__main__":
    import json

    print(json.dumps(cpu_smoke_check(), indent=2))
