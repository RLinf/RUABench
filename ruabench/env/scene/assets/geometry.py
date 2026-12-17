"""Point sampling and hull geometry for simplified USD colliders."""

from math import isfinite


def _fibonacci_sphere_directions(count=160):
    from math import pi, sqrt

    import numpy as np

    golden = pi * (3.0 - sqrt(5.0))
    idx = np.arange(count, dtype=np.float64)
    y = 1.0 - (idx / max(count - 1, 1)) * 2.0
    radius = np.sqrt(np.maximum(0.0, 1.0 - y * y))
    theta = golden * idx
    return np.column_stack((np.cos(theta) * radius, y, np.sin(theta) * radius))


_HULL_DIRECTIONS = {}


def _hull_directions(count):
    dirs = _HULL_DIRECTIONS.get(count)
    if dirs is None:
        dirs = _fibonacci_sphere_directions(count)
        _HULL_DIRECTIONS[count] = dirs
    return dirs


def _define_guide_hull_mesh(
    stage,
    mesh_path,
    points_np,
    *,
    physics_material=None,
    max_directions=48,
    contact_offset=None,
    rest_offset=None,
):
    import numpy as np

    pts = np.asarray(points_np, dtype=np.float64)
    if max_directions and len(pts) > max_directions:
        dirs = _hull_directions(int(max_directions))
        proj_idx = np.argmax(pts @ dirs.T, axis=0)
        ext_idx = np.concatenate((proj_idx, np.argmin(pts, axis=0), np.argmax(pts, axis=0)))
        pts = pts[np.unique(ext_idx)]
    if len(pts) < 4 or float(np.min(pts.max(axis=0) - pts.min(axis=0))) < 1e-4:
        return None
    from pxr import Sdf, UsdGeom, UsdPhysics, UsdShade, Vt

    faces = None
    if len(pts) >= 4:
        try:
            from scipy.spatial import ConvexHull

            hull = ConvexHull(pts, qhull_options="QJ")
            used = hull.vertices
            remap = np.empty(len(pts), dtype=np.int32)
            remap[used] = np.arange(len(used), dtype=np.int32)
            pts = pts[used]
            faces = remap[hull.simplices]
        except Exception:
            faces = None
    if faces is None:
        if len(pts) < 3:
            return None
        faces = np.column_stack(
            (
                np.zeros(len(pts) - 2, dtype=np.int32),
                np.arange(1, len(pts) - 1, dtype=np.int32),
                np.arange(2, len(pts), dtype=np.int32),
            )
        )
    pts_f32 = np.ascontiguousarray(pts, dtype=np.float32)
    mesh = UsdGeom.Mesh.Define(stage, mesh_path)
    UsdGeom.Imageable(mesh).CreatePurposeAttr(UsdGeom.Tokens.guide)
    vt_pts = Vt.Vec3fArray.FromNumpy(pts_f32)
    mesh.CreatePointsAttr(vt_pts)
    mesh.CreateFaceVertexCountsAttr(Vt.IntArray([3] * len(faces)))
    mesh.CreateFaceVertexIndicesAttr(Vt.IntArray(faces.ravel().tolist()))
    mesh.CreateExtentAttr(UsdGeom.PointBased.ComputeExtent(vt_pts))
    prim = mesh.GetPrim()
    UsdPhysics.CollisionAPI.Apply(prim).CreateCollisionEnabledAttr(True)
    UsdPhysics.MeshCollisionAPI.Apply(prim).CreateApproximationAttr("convexHull")
    if contact_offset is not None or rest_offset is not None:
        prim.AddAppliedSchema("PhysxCollisionAPI")
        if contact_offset is not None:
            prim.CreateAttribute("physxCollision:contactOffset", Sdf.ValueTypeNames.Float).Set(
                float(contact_offset)
            )
        if rest_offset is not None:
            prim.CreateAttribute("physxCollision:restOffset", Sdf.ValueTypeNames.Float).Set(
                float(rest_offset)
            )
    if physics_material:
        UsdShade.MaterialBindingAPI.Apply(prim).Bind(physics_material, materialPurpose="physics")
    return prim


def _extract_collider_points(c, xc, parent_inv, *, include_edges=False):
    from math import pi

    import numpy as np
    from pxr import Usd, UsdGeom

    m = UsdGeom.Mesh(c)
    if m:
        raw_pts = m.GetPointsAttr().Get()
        if raw_pts is None or len(raw_pts) == 0:
            return (None, None) if include_edges else None
        arr = np.asarray(raw_pts, dtype=np.float64)
        xform = np.asarray(xc.GetLocalToWorldTransform(c) * parent_inv, dtype=np.float64)
        local_pts = arr @ xform[:3, :3] + xform[3, :3]
        if not include_edges:
            return local_pts
        counts = m.GetFaceVertexCountsAttr().Get()
        indices = m.GetFaceVertexIndicesAttr().Get()
        edges = None
        if counts is not None and indices is not None and len(counts) > 0:
            counts_arr = np.asarray(counts, dtype=np.int64)
            idx_arr = np.asarray(indices, dtype=np.int64)
            if np.all(counts_arr == 3) and len(idx_arr) == 3 * len(counts_arr):
                tris = idx_arr.reshape(-1, 3)
                edges = np.vstack((tris[:, [0, 1]], tris[:, [1, 2]], tris[:, [2, 0]]))
            else:
                edge_pairs = []
                cursor = 0
                for cnt in counts_arr:
                    cnt_i = int(cnt)
                    if cnt_i >= 2 and cursor + cnt_i <= len(idx_arr):
                        face = idx_arr[cursor : cursor + cnt_i]
                        for k in range(cnt_i):
                            edge_pairs.append((int(face[k]), int(face[(k + 1) % cnt_i])))
                    cursor += cnt_i
                if edge_pairs:
                    edges = np.asarray(edge_pairs, dtype=np.int64)
        return local_pts, edges

    local_pts = None
    edges = None
    if UsdGeom.Cube(c):
        half = 0.5 * float(UsdGeom.Cube(c).GetSizeAttr().Get() or 2.0)
        local_pts = np.array(
            [[x, y, z] for x in (-half, half) for y in (-half, half) for z in (-half, half)],
            dtype=np.float64,
        )
        if include_edges:
            edges = np.array(
                [
                    (0, 1),
                    (2, 3),
                    (4, 5),
                    (6, 7),
                    (0, 2),
                    (1, 3),
                    (4, 6),
                    (5, 7),
                    (0, 4),
                    (1, 5),
                    (2, 6),
                    (3, 7),
                ],
                dtype=np.int64,
            )
    elif UsdGeom.Sphere(c):
        rad = float(UsdGeom.Sphere(c).GetRadiusAttr().Get() or 1.0)
        local_pts = _fibonacci_sphere_directions(32) * rad
    elif UsdGeom.Cylinder(c) or UsdGeom.Capsule(c):
        geom = UsdGeom.Cylinder(c) if UsdGeom.Cylinder(c) else UsdGeom.Capsule(c)
        rad = float(geom.GetRadiusAttr().Get() or 1.0)
        half_h = 0.5 * float(geom.GetHeightAttr().Get() or 2.0) + (
            rad if UsdGeom.Capsule(c) else 0.0
        )
        axis = str(geom.GetAxisAttr().Get() or "Z").upper()
        n_ring = 16
        angles = np.linspace(0.0, 2.0 * pi, n_ring, endpoint=False)
        ring_a, ring_b = rad * np.cos(angles), rad * np.sin(angles)
        pts_ring = []
        for sgn in (-half_h, half_h):
            hs = np.full_like(angles, sgn)
            if axis == "X":
                pts_ring.append(np.column_stack((hs, ring_a, ring_b)))
            elif axis == "Y":
                pts_ring.append(np.column_stack((ring_a, hs, ring_b)))
            else:
                pts_ring.append(np.column_stack((ring_a, ring_b, hs)))
        local_pts = np.vstack(pts_ring)
        if include_edges:
            edges = np.column_stack((np.arange(n_ring), np.arange(n_ring) + n_ring))
    else:
        boundable = UsdGeom.Boundable(c)
        ext = (
            UsdGeom.Boundable.ComputeExtentFromPlugins(boundable, Usd.TimeCode.Default())
            if boundable
            else None
        )
        if ext is None and boundable and boundable.GetExtentAttr().HasAuthoredValue():
            ext = boundable.GetExtentAttr().Get()
        if ext is not None and len(ext) == 2:
            lo, hi = ext[0], ext[1]
            local_pts = np.array(
                [[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])],
                dtype=np.float64,
            )
    if local_pts is not None:
        xform = np.asarray(xc.GetLocalToWorldTransform(c) * parent_inv, dtype=np.float64)
        local_pts = local_pts @ xform[:3, :3] + xform[3, :3]
    return (local_pts, edges) if include_edges else local_pts


def _plane_split_points(chunks_with_edges, split_z):
    import numpy as np

    lower_list = []
    upper_list = []
    cross_list = []
    for pts, edges in chunks_with_edges:
        lo_mask = pts[:, 2] <= split_z
        hi_mask = pts[:, 2] >= split_z
        if np.any(lo_mask):
            lower_list.append(pts[lo_mask])
        if np.any(hi_mask):
            upper_list.append(pts[hi_mask])
        if edges is not None and len(edges) > 0:
            p0 = pts[edges[:, 0]]
            p1 = pts[edges[:, 1]]
            dz0 = p0[:, 2] - split_z
            dz1 = p1[:, 2] - split_z
            crossing = (dz0 * dz1) < 0.0
            if np.any(crossing):
                p0_c = p0[crossing]
                p1_c = p1[crossing]
                t = (split_z - p0_c[:, 2]) / (p1_c[:, 2] - p0_c[:, 2])
                cross_list.append(p0_c + t[:, None] * (p1_c - p0_c))
    if cross_list:
        cross_pts = np.vstack(cross_list)
        lower_list.append(cross_pts)
        upper_list.append(cross_pts)
    elif upper_list:
        upper_all = np.vstack(upper_list)
        if float(upper_all[:, 2].min()) > split_z + 0.005:
            min_u = float(upper_all[:, 2].min())
            ring = upper_all[upper_all[:, 2] <= min_u + 0.015].copy()
            ring[:, 2] = split_z
            upper_list.append(ring)
    base_pts = np.vstack(lower_list) if lower_list else None
    trunk_pts = np.vstack(upper_list) if upper_list else None
    return base_pts, trunk_pts


def _clip_chunks_z_band(chunks_with_edges, z_lo, z_hi):
    """Collect exact vertices and edge-plane intersections inside [z_lo, z_hi]."""
    import numpy as np

    lo_finite = isfinite(z_lo)
    hi_finite = isfinite(z_hi)
    out = []
    for pts, edges in chunks_with_edges:
        z = pts[:, 2]
        mask = np.ones(len(pts), dtype=bool)
        if lo_finite:
            mask &= z >= z_lo
        if hi_finite:
            mask &= z <= z_hi
        if np.any(mask):
            out.append(pts[mask])
        if edges is not None and len(edges) > 0:
            p0 = pts[edges[:, 0]]
            p1 = pts[edges[:, 1]]
            z0 = p0[:, 2]
            z1 = p1[:, 2]
            for plane_z in (z_lo, z_hi):
                if not isfinite(plane_z):
                    continue
                crossing = ((z0 - plane_z) * (z1 - plane_z)) < 0.0
                if np.any(crossing):
                    p0_c = p0[crossing]
                    p1_c = p1[crossing]
                    t = (plane_z - p0_c[:, 2]) / (p1_c[:, 2] - p0_c[:, 2])
                    out.append(p0_c + t[:, None] * (p1_c - p0_c))
    return np.vstack(out) if out else None


def _detect_plate_top_z(all_pts):
    """Detect the flat cover-plate top Z where XY cross-section drops sharply to the narrow handle neck."""
    import numpy as np

    z_min = float(all_pts[:, 2].min())
    z_max = float(all_pts[:, 2].max())
    height = z_max - z_min
    if height < 1e-3:
        return None

    full_dx = max(float(all_pts[:, 0].max() - all_pts[:, 0].min()), 1e-6)
    full_dy = max(float(all_pts[:, 1].max() - all_pts[:, 1].min()), 1e-6)
    full_area = full_dx * full_dy

    z_grip_ref = z_min + 0.72 * height

    order = np.argsort(-all_pts[:, 2])
    sz = all_pts[order, 2]
    sx = all_pts[order, 0]
    sy = all_pts[order, 1]
    cum_xmin = np.minimum.accumulate(sx)
    cum_xmax = np.maximum.accumulate(sx)
    cum_ymin = np.minimum.accumulate(sy)
    cum_ymax = np.maximum.accumulate(sy)

    def _upper_spans(z_cut):
        k = int(np.searchsorted(-sz, -z_cut, side="right")) - 1
        if k < 0:
            return 0.0, 0.0
        return float(cum_xmax[k] - cum_xmin[k]), float(cum_ymax[k] - cum_ymin[k])

    zs = np.linspace(z_min + 0.04 * height, z_grip_ref, 120)
    for z_k in zs:
        dx_k, dy_k = _upper_spans(float(z_k))
        if dx_k * dy_k <= 0.35 * full_area and min(dx_k / full_dx, dy_k / full_dy) <= 0.65:
            return float(z_k)
    return None


def _compute_z_profile_bands(chunks_with_edges):
    """Split a plate-plus-handle mesh into 2..4 exact plane-clipped Z-bands.

    Automatically detects the cover-plate top and narrow handle neck from the
    cross-sectional XY profile so wide plate vertices never bridge into the
    grasped handle while preserving exact z_min, z_max, plate footprint, and
    handle grip thickness.
    """
    import numpy as np

    all_pts = np.vstack([pts for pts, _ in chunks_with_edges])
    z_min = float(all_pts[:, 2].min())
    z_max = float(all_pts[:, 2].max())
    height = z_max - z_min
    if height < 1e-3:
        return [("band_0", all_pts)]

    full_dx = max(float(all_pts[:, 0].max() - all_pts[:, 0].min()), 1e-6)
    full_dy = max(float(all_pts[:, 1].max() - all_pts[:, 1].min()), 1e-6)
    full_area = full_dx * full_dy

    z_grip_ref = z_min + 0.72 * height
    grip_pts = _clip_chunks_z_band(chunks_with_edges, z_grip_ref, float("inf"))
    if grip_pts is not None and len(grip_pts) >= 4:
        hx_ref = float(grip_pts[:, 0].max() - grip_pts[:, 0].min())
        hy_ref = float(grip_pts[:, 1].max() - grip_pts[:, 1].min())
    else:
        hx_ref, hy_ref = full_dx, full_dy

    order = np.argsort(-all_pts[:, 2])
    sz = all_pts[order, 2]
    sx = all_pts[order, 0]
    sy = all_pts[order, 1]
    cum_xmin = np.minimum.accumulate(sx)
    cum_xmax = np.maximum.accumulate(sx)
    cum_ymin = np.minimum.accumulate(sy)
    cum_ymax = np.maximum.accumulate(sy)

    def _upper_spans(z_cut):
        k = int(np.searchsorted(-sz, -z_cut, side="right")) - 1
        if k < 0:
            return 0.0, 0.0
        return float(cum_xmax[k] - cum_xmin[k]), float(cum_ymax[k] - cum_ymin[k])

    zs = np.linspace(z_min + 0.04 * height, z_grip_ref, 120)
    z_plate = None
    for z_k in zs:
        dx_k, dy_k = _upper_spans(float(z_k))
        if dx_k * dy_k <= 0.35 * full_area and min(dx_k / full_dx, dy_k / full_dy) <= 0.65:
            z_plate = float(z_k)
            break
    if z_plate is None:
        return [("band_0", all_pts)]

    z_neck = z_grip_ref
    for z_k in zs:
        zk = float(z_k)
        if zk < z_plate:
            continue
        dx_k, dy_k = _upper_spans(zk)
        if dx_k <= hx_ref + 0.010 and dy_k <= hy_ref + 0.004:
            z_neck = zk
            break

    # Verify with exact edge-clipped intersections so sloped fillets never widen the handle band.
    while z_neck < z_grip_ref - 1e-4:
        clipped = _clip_chunks_z_band(chunks_with_edges, z_neck, float("inf"))
        if clipped is None or len(clipped) < 4:
            break
        cdx = float(clipped[:, 0].max() - clipped[:, 0].min())
        cdy = float(clipped[:, 1].max() - clipped[:, 1].min())
        if cdx <= hx_ref + 0.010 and cdy <= hy_ref + 0.004:
            break
        z_neck = min(z_grip_ref, z_neck + 0.001)

    splits = [z_plate]
    if z_neck - z_plate >= 0.003:
        splits.append(z_neck)
    handle_start = splits[-1]
    if z_max - handle_start > 0.022:
        splits.append(0.5 * (handle_start + z_max))

    bounds = [float("-inf"), *splits, float("inf")]
    bands = []
    for idx in range(len(bounds) - 1):
        band_pts = _clip_chunks_z_band(chunks_with_edges, bounds[idx], bounds[idx + 1])
        if band_pts is not None and len(band_pts) >= 4:
            bands.append((f"band_{idx}", band_pts))
    return bands if bands else [("band_0", all_pts)]


def _group_recessed_tray_hulls(floor_arrays, wall_arrays, *, floor_top=None):
    """Collapse an outer tray/basket shell into 1 flat floor + 4 cardinal rim walls.

    Leaves any preserved inner recess insert (MatchedInsert / insert_visual) and
    Lining completely untouched while collapsing hundreds of outer shell sub-hulls.
    """
    from math import atan2, pi

    import numpy as np

    combined = [*floor_arrays, *wall_arrays]
    if not combined:
        return None, {}
    all_pts = np.vstack(combined)
    x_min, x_max = float(all_pts[:, 0].min()), float(all_pts[:, 0].max())
    y_min, y_max = float(all_pts[:, 1].min()), float(all_pts[:, 1].max())
    z_min, z_max = float(all_pts[:, 2].min()), float(all_pts[:, 2].max())
    height = max(z_max - z_min, 1e-6)
    center_x = 0.5 * (x_min + x_max)
    center_y = 0.5 * (y_min + y_max)
    hx = max(0.5 * (x_max - x_min), 1e-6)
    hy = max(0.5 * (y_max - y_min), 1e-6)

    if floor_top is not None:
        resolved_floor_top = float(floor_top)
    elif floor_arrays:
        floor_all = np.vstack(floor_arrays)
        central_mask = (np.abs(floor_all[:, 0] - center_x) <= 0.45 * hx) & (
            np.abs(floor_all[:, 1] - center_y) <= 0.45 * hy
        )
        if np.any(central_mask):
            resolved_floor_top = float(floor_all[central_mask, 2].max())
        else:
            resolved_floor_top = min(float(a[:, 2].max()) for a in floor_arrays)
    else:
        resolved_floor_top = z_min + max(0.0035, 0.14 * height)

    rim_min_z = max(resolved_floor_top + 0.0005, z_min + 0.006)
    if z_max - z_min > 0.002:
        rim_min_z = min(rim_min_z, z_max - 0.001)

    floor_chunks = []
    effective_walls = list(wall_arrays)
    for arr in floor_arrays:
        if float(arr[:, 2].max()) <= resolved_floor_top + 1e-4:
            floor_chunks.append(arr)
        else:
            # Perimeter floor tiles curving upward into walls must not raise the flat floor plane.
            foot_slice = arr.copy()
            foot_slice[:, 2] = np.minimum(foot_slice[:, 2], resolved_floor_top)
            floor_chunks.append(foot_slice)
            effective_walls.append(arr)
    rim_groups = {}

    def _cardinal_sector(px, py):
        nx = (px - center_x) / hx
        ny = (py - center_y) / hy
        return int(((atan2(ny, nx) + 1.25 * pi) % (2.0 * pi)) / (0.5 * pi)) % 4

    for arr in effective_walls:
        if floor_top is not None and float(arr[:, 2].min()) < resolved_floor_top - 1e-4:
            foot_slice = arr.copy()
            foot_slice[:, 2] = np.minimum(foot_slice[:, 2], resolved_floor_top)
            floor_chunks.append(foot_slice)
        if float(arr[:, 2].max()) <= rim_min_z + 1e-3:
            continue
        span_x = float(arr[:, 0].max() - arr[:, 0].min())
        span_y = float(arr[:, 1].max() - arr[:, 1].min())
        if len(effective_walls) == 1 or (span_x > 1.2 * hx and span_y > 1.2 * hy):
            wall_pts = arr[arr[:, 2] > resolved_floor_top]
            if len(wall_pts) == 0:
                wall_pts = arr
            wall_pts = wall_pts.copy()
            wall_pts[:, 2] = np.maximum(wall_pts[:, 2], rim_min_z)
            nx = (wall_pts[:, 0] - center_x) / hx
            ny = (wall_pts[:, 1] - center_y) / hy
            abs_nx = np.abs(nx)
            abs_ny = np.abs(ny)
            masks = (
                -nx >= abs_ny - 1e-4,
                -ny >= abs_nx - 1e-4,
                nx >= abs_ny - 1e-4,
                ny >= abs_nx - 1e-4,
            )
            for s_idx, mask in enumerate(masks):
                sel = wall_pts[mask]
                if len(sel) >= 3 and float(sel[:, 2].max()) > rim_min_z + 1e-3:
                    if float(sel[:, 2].min()) > rim_min_z + 0.002:
                        bot = sel.copy()
                        bot[:, 2] = rim_min_z
                        sel = np.vstack((sel, bot))
                    rim_groups.setdefault(s_idx, []).append(sel)
        else:
            rim_arr = arr.copy()
            rim_arr[:, 2] = np.maximum(rim_arr[:, 2], rim_min_z)
            cx, cy = float(rim_arr[:, 0].mean()), float(rim_arr[:, 1].mean())
            rim_groups.setdefault(_cardinal_sector(cx, cy), []).append(rim_arr)

    floor_pts = np.vstack(floor_chunks) if floor_chunks else None
    rim_out = {idx: np.vstack(chunks) for idx, chunks in sorted(rim_groups.items()) if chunks}
    return floor_pts, rim_out


fibonacci_sphere_directions = _fibonacci_sphere_directions
hull_directions = _hull_directions
define_guide_hull_mesh = _define_guide_hull_mesh
extract_collider_points = _extract_collider_points
plane_split_points = _plane_split_points
clip_chunks_z_band = _clip_chunks_z_band
detect_plate_top_z = _detect_plate_top_z
compute_z_profile_bands = _compute_z_profile_bands
group_recessed_tray_hulls = _group_recessed_tray_hulls
HULL_DIRECTIONS = _HULL_DIRECTIONS
