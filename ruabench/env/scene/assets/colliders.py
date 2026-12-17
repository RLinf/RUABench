"""Instance collider simplification and USD authoring."""

import re


def simplify_instance_colliders(
    stage,
    root,
    bodies,
    parameters,
    *,
    compute_z_profile_bands,
    define_guide_hull_mesh,
    detect_plate_top_z,
    extract_collider_points,
    group_recessed_tray_hulls,
    plane_split_points,
):
    from math import atan2, pi

    import numpy as np
    from pxr import Usd, UsdGeom, UsdPhysics, UsdShade

    convex_mode = bool(parameters.get("simplify_convex_collider", False))
    convex_parts_param = parameters.get("simplify_convex_parts", False)
    convex_parts_mode = bool(convex_parts_param)
    z_profile_parts = convex_parts_param == "z_profile"
    plate_keep_handle_parts = convex_parts_param == "plate_keep_handle"
    long_axis_3_parts = convex_parts_param == "long_axis_3"
    concave_param = parameters.get("simplify_concave_collider", False)
    concave_mode = bool(concave_param)
    single_band_concave = concave_param == "single_band"
    flat_foot_concave = concave_param == "flat_foot"
    flat_foot_shallow = concave_param == "flat_foot_shallow"
    recessed_tray_concave = concave_param == "recessed_tray"
    mug_body_mode = bool(parameters.get("simplify_mug_body_collider", False))
    if not (convex_mode or convex_parts_mode or concave_mode or mug_body_mode):
        return
    if len(bodies) == 1:
        target_parent = bodies[0]
    elif len(bodies) > 1:
        dynamic_bodies = [
            b for b in bodies if not UsdPhysics.RigidBodyAPI(b).GetKinematicEnabledAttr().Get()
        ]
        target_parent = dynamic_bodies[0] if len(dynamic_bodies) == 1 else root
    else:
        target_parent = root
    if stage.GetPrimAtPath(f"{target_parent.GetPath()}/SimplifiedColliders").IsValid():
        return
    preserved = frozenset(parameters.get("preserve_collider_names", ()))
    traverse_root = target_parent if recessed_tray_concave else root
    root_path_str = str(traverse_root.GetPath()) + "/"
    colliders = [
        p
        for p in Usd.PrimRange(traverse_root)
        if p.HasAPI(UsdPhysics.CollisionAPI)
        and UsdPhysics.CollisionAPI(p).GetCollisionEnabledAttr().Get() is not False
        and not (
            preserved
            and any(
                seg in preserved for seg in str(p.GetPath()).removeprefix(root_path_str).split("/")
            )
        )
    ]
    if not colliders:
        return
    xc = UsdGeom.XformCache()
    parent_inv = xc.GetLocalToWorldTransform(target_parent).GetInverse()

    def _read_contact_offsets(prims):
        c_off, r_off = None, None
        for p in prims:
            if c_off is None:
                attr = p.GetAttribute("physxCollision:contactOffset")
                if attr and attr.HasAuthoredValueOpinion():
                    c_off = float(attr.Get())
            if r_off is None:
                attr = p.GetAttribute("physxCollision:restOffset")
                if attr and attr.HasAuthoredValueOpinion():
                    r_off = float(attr.Get())
            if c_off is not None and r_off is not None:
                break
        return c_off, r_off

    if plate_keep_handle_parts:
        if len(colliders) <= 4:
            return
        col_pts = []
        for c in colliders:
            pts = extract_collider_points(c, xc, parent_inv)
            if pts is not None and len(pts) > 0:
                col_pts.append((c, pts))
        if not col_pts:
            return
        all_pts = np.vstack([pts for _, pts in col_pts])
        plate_top = detect_plate_top_z(all_pts)
        if plate_top is None:
            return
        plate_cols = [(c, pts) for c, pts in col_pts if float(pts[:, 2].max()) <= plate_top + 1e-3]
        if len(plate_cols) <= 1:
            return
        plate_prims = [c for c, _ in plate_cols]
        plate_mat = None
        for c in plate_prims:
            mat, _ = UsdShade.MaterialBindingAPI(c).ComputeBoundMaterial("physics")
            if mat:
                plate_mat = mat
                break
        if plate_mat is None:
            for c in colliders:
                mat, _ = UsdShade.MaterialBindingAPI(c).ComputeBoundMaterial("physics")
                if mat:
                    plate_mat = mat
                    break
        c_off, r_off = _read_contact_offsets(plate_prims)
        if c_off is None or r_off is None:
            fb_c, fb_r = _read_contact_offsets(colliders)
            c_off = fb_c if c_off is None else c_off
            r_off = fb_r if r_off is None else r_off
        UsdGeom.Scope.Define(stage, f"{target_parent.GetPath()}/SimplifiedColliders")
        created = define_guide_hull_mesh(
            stage,
            f"{target_parent.GetPath()}/SimplifiedColliders/plate_0",
            np.vstack([pts for _, pts in plate_cols]),
            physics_material=plate_mat,
            max_directions=64,
            contact_offset=c_off,
            rest_offset=r_off,
        )
        if created is not None:
            for c in plate_prims:
                UsdPhysics.CollisionAPI(c).CreateCollisionEnabledAttr().Set(False)
        return

    if long_axis_3_parts:
        all_pts_list = []
        first_mat = None
        for c in colliders:
            if first_mat is None:
                mat, _ = UsdShade.MaterialBindingAPI(c).ComputeBoundMaterial("physics")
                if mat:
                    first_mat = mat
            pts = extract_collider_points(c, xc, parent_inv)
            if pts is not None and len(pts) > 0:
                all_pts_list.append(pts)
        if not all_pts_list:
            return
        all_pts = np.vstack(all_pts_list)
        mins = all_pts.min(axis=0)
        maxs = all_pts.max(axis=0)
        extents = maxs - mins
        axis = int(np.argmax(extents))
        span = float(extents[axis])
        if span <= 1e-4:
            return
        lo = float(mins[axis])
        cuts = (lo, lo + 0.28 * span, lo + 0.72 * span, float(maxs[axis]) + 1e-6)
        c_off, r_off = _read_contact_offsets(colliders)
        UsdGeom.Scope.Define(stage, f"{target_parent.GetPath()}/SimplifiedColliders")
        created_any = False
        for idx in range(3):
            mask = (all_pts[:, axis] >= cuts[idx] - 1e-4) & (
                all_pts[:, axis] <= cuts[idx + 1] + 1e-4
            )
            band_pts = all_pts[mask]
            if len(band_pts) < 4:
                continue
            created = define_guide_hull_mesh(
                stage,
                f"{target_parent.GetPath()}/SimplifiedColliders/part_{idx}",
                band_pts,
                physics_material=first_mat,
                max_directions=64,
                contact_offset=c_off,
                rest_offset=r_off,
            )
            if created is not None:
                created_any = True
        if created_any:
            for c in colliders:
                UsdPhysics.CollisionAPI(c).CreateCollisionEnabledAttr().Set(False)
        return

    if z_profile_parts:
        if len(colliders) <= 4:
            return
        chunks_with_edges = []
        first_mat = None
        for c in colliders:
            if first_mat is None:
                mat, _ = UsdShade.MaterialBindingAPI(c).ComputeBoundMaterial("physics")
                if mat:
                    first_mat = mat
            pts, edges = extract_collider_points(c, xc, parent_inv, include_edges=True)
            if pts is not None and len(pts) > 0:
                chunks_with_edges.append((pts, edges))
        if not chunks_with_edges:
            return
        c_off, r_off = _read_contact_offsets(colliders)
        bands = compute_z_profile_bands(chunks_with_edges)
        UsdGeom.Scope.Define(stage, f"{target_parent.GetPath()}/SimplifiedColliders")
        built = 0
        for name, b_pts in bands:
            if (
                define_guide_hull_mesh(
                    stage,
                    f"{target_parent.GetPath()}/SimplifiedColliders/{name}",
                    b_pts,
                    physics_material=first_mat,
                    max_directions=64,
                    contact_offset=c_off,
                    rest_offset=r_off,
                )
                is not None
            ):
                built += 1
        if built > 0:
            for c in colliders:
                UsdPhysics.CollisionAPI(c).CreateCollisionEnabledAttr().Set(False)
        return

    if recessed_tray_concave:
        if len(colliders) <= 8:
            return
        body_floor_prim = target_parent.GetChild("body_floor")
        lining_prim = body_floor_prim.GetChild("Lining") if body_floor_prim else None
        lining_top = None
        if lining_prim and lining_prim.IsValid():
            lining_pts = [
                pts
                for p in Usd.PrimRange(lining_prim)
                if p.HasAPI(UsdPhysics.CollisionAPI)
                and UsdPhysics.CollisionAPI(p).GetCollisionEnabledAttr().Get() is not False
                and (pts := extract_collider_points(p, xc, parent_inv)) is not None
                and len(pts) > 0
            ]
            if lining_pts:
                lining_top = float(np.vstack(lining_pts)[:, 2].max())

        floor_cols = []
        wall_cols = []
        floor_arrays = []
        wall_arrays = []
        first_mat = None
        for c in colliders:
            if first_mat is None:
                mat, _ = UsdShade.MaterialBindingAPI(c).ComputeBoundMaterial("physics")
                if mat:
                    first_mat = mat
            arr = extract_collider_points(c, xc, parent_inv)
            if arr is None or len(arr) == 0:
                continue
            rel = str(c.GetPath()).removeprefix(root_path_str)
            if lining_top is not None:
                if float(arr[:, 2].max()) <= lining_top + 1e-4:
                    floor_cols.append(c)
                    floor_arrays.append(arr)
                else:
                    wall_cols.append(c)
                    wall_arrays.append(arr)
            elif rel == "body_floor" or rel.startswith("body_floor/"):
                floor_cols.append(c)
                floor_arrays.append(arr)
            else:
                wall_cols.append(c)
                wall_arrays.append(arr)

        if not floor_arrays and not wall_arrays:
            return
        floor_pts, rim_map = group_recessed_tray_hulls(
            floor_arrays, wall_arrays, floor_top=lining_top
        )
        floor_mat = None
        for c in floor_cols:
            mat, _ = UsdShade.MaterialBindingAPI(c).ComputeBoundMaterial("physics")
            if mat:
                floor_mat = mat
                break
        if floor_mat is None:
            floor_mat = first_mat
        wall_mat = None
        for c in wall_cols:
            mat, _ = UsdShade.MaterialBindingAPI(c).ComputeBoundMaterial("physics")
            if mat:
                wall_mat = mat
                break
        if wall_mat is None:
            wall_mat = first_mat
        floor_c_off, floor_r_off = _read_contact_offsets(floor_cols or colliders)
        wall_c_off, wall_r_off = _read_contact_offsets(wall_cols or colliders)

        UsdGeom.Scope.Define(stage, f"{target_parent.GetPath()}/SimplifiedColliders")
        built_floor = False
        if floor_pts is not None and len(floor_pts) >= 4:
            if lining_top is None and body_floor_prim and body_floor_prim.IsValid():
                # Keep the simplified floor under body_floor so contact path prefix
                # checks against <slot>/body_floor continue matching seamlessly.
                bf_rel = np.asarray(
                    xc.GetLocalToWorldTransform(target_parent)
                    * xc.GetLocalToWorldTransform(body_floor_prim).GetInverse(),
                    dtype=np.float64,
                )
                bf_pts = floor_pts @ bf_rel[:3, :3] + bf_rel[3, :3]
                floor_path = f"{body_floor_prim.GetPath()}/SimplifiedFloor"
                built_floor = (
                    define_guide_hull_mesh(
                        stage,
                        floor_path,
                        bf_pts,
                        physics_material=floor_mat,
                        max_directions=32,
                        contact_offset=floor_c_off,
                        rest_offset=floor_r_off,
                    )
                    is not None
                )
            else:
                floor_path = f"{target_parent.GetPath()}/SimplifiedColliders/tray_floor"
                built_floor = (
                    define_guide_hull_mesh(
                        stage,
                        floor_path,
                        floor_pts,
                        physics_material=floor_mat,
                        max_directions=32,
                        contact_offset=floor_c_off,
                        rest_offset=floor_r_off,
                    )
                    is not None
                )
        built_walls = 0
        for s_idx, w_pts in sorted(rim_map.items()):
            if (
                define_guide_hull_mesh(
                    stage,
                    f"{target_parent.GetPath()}/SimplifiedColliders/rim_{s_idx}",
                    w_pts,
                    physics_material=wall_mat,
                    max_directions=32,
                    contact_offset=wall_c_off,
                    rest_offset=wall_r_off,
                )
                is not None
            ):
                built_walls += 1
        if built_floor:
            for c in floor_cols:
                UsdPhysics.CollisionAPI(c).CreateCollisionEnabledAttr().Set(False)
        if built_walls > 0:
            for c in wall_cols:
                UsdPhysics.CollisionAPI(c).CreateCollisionEnabledAttr().Set(False)
        return

    if convex_parts_mode:
        generic_containers = {
            "Asset",
            "Body",
            "Collision",
            "Colliders",
            "Collisions",
            "Geometry",
            "Mesh",
            "Model",
            "Object",
            "Root",
            "Visual",
            "body",
            "mesh",
        }
        grouped = {}
        for c in colliders:
            rel = str(c.GetPath()).removeprefix(root_path_str)
            segs = [seg for seg in rel.split("/") if seg]
            key = None
            for seg in segs:
                match = re.match(r"^(rack_component_\d+)", seg)
                if match:
                    key = match.group(1)
                    break
            if key is None:
                parent_prim = c.GetParent()
                if (
                    parent_prim
                    and parent_prim not in (root, target_parent)
                    and parent_prim.GetName() not in generic_containers
                ):
                    key = str(parent_prim.GetPath()).removeprefix(root_path_str)
                else:
                    key = rel
            grouped.setdefault(key, []).append(c)

        scope_defined = False
        fallback_mat = None
        for c in colliders:
            mat, _ = UsdShade.MaterialBindingAPI(c).ComputeBoundMaterial("physics")
            if mat:
                fallback_mat = mat
                break

        has_named_components = any(k.startswith("rack_component_") for k in grouped)
        if len(grouped) > 12 or (not has_named_components and len(colliders) > 12):
            # High-count multi-hull body (e.g. h03_rack 440 hulls / h04_rack 323 hulls):
            # emit 1 flat base hull, 1 central trunk hull, and 1 tight convex hull per
            # 3D connected outer branch component so disconnected pegs are never bridged
            # across empty air (preserving cuRobo clearance around preserved pegs).
            chunks = []
            for c in colliders:
                pts = extract_collider_points(c, xc, parent_inv)
                if pts is not None and len(pts) > 0:
                    chunks.append(pts)
            if not chunks:
                return
            preserved_aabbs = []
            if preserved:
                for p in Usd.PrimRange(root):
                    if (
                        p.HasAPI(UsdPhysics.CollisionAPI)
                        and UsdPhysics.CollisionAPI(p).GetCollisionEnabledAttr().Get() is not False
                        and any(
                            seg in preserved
                            for seg in str(p.GetPath()).removeprefix(root_path_str).split("/")
                        )
                    ):
                        p_pts = extract_collider_points(p, xc, parent_inv)
                        if p_pts is not None and len(p_pts) > 0:
                            preserved_aabbs.append(
                                (p_pts.min(axis=0) - 0.025, p_pts.max(axis=0) + 0.025)
                            )
            pts_all = np.vstack(chunks)
            z_min = float(pts_all[:, 2].min())
            base_z = z_min + 0.025
            base_mask = pts_all[:, 2] <= base_z
            base_pts = pts_all[base_mask]
            ref_pts = base_pts if len(base_pts) >= 3 else pts_all
            cx = float(ref_pts[:, 0].mean())
            cy = float(ref_pts[:, 1].mean())
            upper_pts = pts_all[~base_mask]

            hull_specs = []
            if len(base_pts) >= 4:
                hull_specs.append(("rack_base", base_pts))
            if len(upper_pts) > 0:
                r_xy = np.hypot(upper_pts[:, 0] - cx, upper_pts[:, 1] - cy)
                trunk_mask = r_xy <= 0.025
                trunk_pts = upper_pts[trunk_mask]
                if len(trunk_pts) >= 4:
                    hull_specs.append(("rack_trunk", trunk_pts))
                # Cluster per-collider outer pieces by 3D AABB connectivity.
                outer_items = []
                for c_pts in chunks:
                    c_r = np.hypot(c_pts[:, 0] - cx, c_pts[:, 1] - cy)
                    sel = c_pts[(c_pts[:, 2] > base_z) & (c_r > 0.025)]
                    if len(sel) > 0:
                        outer_items.append((sel, sel.min(axis=0), sel.max(axis=0)))
                n_outer = len(outer_items)
                if n_outer > 0:
                    gap = 0.006
                    parent_uf = list(range(n_outer))

                    def _uf_find(x):
                        while parent_uf[x] != x:
                            parent_uf[x] = parent_uf[parent_uf[x]]
                            x = parent_uf[x]
                        return x

                    los = np.array([it[1] for it in outer_items], dtype=np.float64)
                    his = np.array([it[2] for it in outer_items], dtype=np.float64)
                    for i in range(n_outer):
                        lo_i = los[i] - gap
                        hi_i = his[i] + gap
                        if i + 1 < n_outer:
                            hits = np.where(
                                np.all(lo_i <= his[i + 1 :], axis=1)
                                & np.all(los[i + 1 :] <= hi_i, axis=1)
                            )[0]
                            ri = _uf_find(i)
                            for off in hits:
                                rj = _uf_find(i + 1 + int(off))
                                if ri != rj:
                                    parent_uf[rj] = ri
                    comp_map = {}
                    for i in range(n_outer):
                        comp_map.setdefault(_uf_find(i), []).append(outer_items[i][0])
                    comps = []
                    for pts_list in comp_map.values():
                        merged = np.vstack(pts_list)
                        if len(merged) >= 4:
                            comps.append([merged, merged.min(axis=0), merged.max(axis=0)])
                    # If many tiny fragments remain, greedily merge only close pairs
                    # whose merged AABB stays clear of preserved colliders.
                    while len(comps) > 10:
                        best_pair = None
                        best_dist = 0.03
                        for i in range(len(comps)):
                            for j in range(i + 1, len(comps)):
                                d_vec = np.maximum(
                                    0.0,
                                    np.maximum(
                                        comps[i][1] - comps[j][2], comps[j][1] - comps[i][2]
                                    ),
                                )
                                d = float(np.linalg.norm(d_vec))
                                if d >= best_dist:
                                    continue
                                m_lo = np.minimum(comps[i][1], comps[j][1])
                                m_hi = np.maximum(comps[i][2], comps[j][2])
                                if any(
                                    np.all(m_lo <= p_hi) and np.all(p_lo <= m_hi)
                                    for p_lo, p_hi in preserved_aabbs
                                ):
                                    continue
                                best_dist = d
                                best_pair = (i, j)
                        if best_pair is None:
                            break
                        i, j = best_pair
                        merged = np.vstack((comps[i][0], comps[j][0]))
                        comps[i] = [merged, merged.min(axis=0), merged.max(axis=0)]
                        comps.pop(j)
                    comps.sort(key=lambda it: (float(it[1][2]), float(it[1][0]), float(it[1][1])))
                    for b_idx, (b_pts, _, _) in enumerate(comps):
                        hull_specs.append((f"rack_branch_{b_idx:02d}", b_pts))
            if not hull_specs:
                hull_specs.append(("rack_body", pts_all))

            UsdGeom.Scope.Define(stage, f"{target_parent.GetPath()}/SimplifiedColliders")
            built = 0
            for name, h_pts in hull_specs:
                if (
                    define_guide_hull_mesh(
                        stage,
                        f"{target_parent.GetPath()}/SimplifiedColliders/{name}",
                        h_pts,
                        physics_material=fallback_mat,
                        max_directions=24,
                    )
                    is not None
                ):
                    built += 1
            if built > 0:
                for c in colliders:
                    UsdPhysics.CollisionAPI(c).CreateCollisionEnabledAttr().Set(False)
            return

        used_names = set()
        for idx, (group_key, group_cols) in enumerate(sorted(grouped.items())):
            needs_simplify = group_key == "rack_component_00" or len(group_cols) > 1
            if not needs_simplify:
                c0 = group_cols[0]
                m = UsdGeom.Mesh(c0)
                if m:
                    approx = (
                        UsdPhysics.MeshCollisionAPI(c0).GetApproximationAttr().Get()
                        if c0.HasAPI(UsdPhysics.MeshCollisionAPI)
                        else None
                    )
                    raw_pts = m.GetPointsAttr().Get()
                    n_pts = len(raw_pts) if raw_pts is not None else 0
                    if (
                        approx in (None, "none", "convexDecomposition", "meshSimplification", "sdf")
                        or n_pts > 32
                    ):
                        needs_simplify = True
            if not needs_simplify:
                continue

            chunks_with_edges = []
            group_mat = None
            for c in group_cols:
                if group_mat is None:
                    mat, _ = UsdShade.MaterialBindingAPI(c).ComputeBoundMaterial("physics")
                    if mat:
                        group_mat = mat
                pts, edges = extract_collider_points(c, xc, parent_inv, include_edges=True)
                if pts is not None and len(pts) > 0:
                    chunks_with_edges.append((pts, edges))
            if not chunks_with_edges:
                continue
            if group_mat is None:
                group_mat = fallback_mat

            if not scope_defined:
                UsdGeom.Scope.Define(stage, f"{target_parent.GetPath()}/SimplifiedColliders")
                scope_defined = True

            safe_name = re.sub(r"[^A-Za-z0-9_]", "_", group_key).strip("_") or f"part_{idx:02d}"
            if safe_name[0].isdigit():
                safe_name = f"p_{safe_name}"
            if safe_name in used_names:
                safe_name = f"{safe_name}_{idx:02d}"
            used_names.add(safe_name)
            all_pts = np.vstack([pts for pts, _ in chunks_with_edges])
            built = 0
            if group_key == "rack_component_00":
                z_min = float(all_pts[:, 2].min())
                z_max = float(all_pts[:, 2].max())
                split_z = z_min + 0.025
                if z_max > split_z + 0.005:
                    base_pts, trunk_pts = plane_split_points(chunks_with_edges, split_z)
                    if base_pts is not None and len(base_pts) >= 4:
                        if (
                            define_guide_hull_mesh(
                                stage,
                                f"{target_parent.GetPath()}/SimplifiedColliders/{safe_name}_base",
                                base_pts,
                                physics_material=group_mat,
                                max_directions=32,
                            )
                            is not None
                        ):
                            built += 1
                    if trunk_pts is not None and len(trunk_pts) >= 4:
                        if (
                            define_guide_hull_mesh(
                                stage,
                                f"{target_parent.GetPath()}/SimplifiedColliders/{safe_name}_trunk",
                                trunk_pts,
                                physics_material=group_mat,
                                max_directions=32,
                            )
                            is not None
                        ):
                            built += 1
            if built == 0:
                if (
                    define_guide_hull_mesh(
                        stage,
                        f"{target_parent.GetPath()}/SimplifiedColliders/{safe_name}",
                        all_pts,
                        physics_material=group_mat,
                        max_directions=32,
                    )
                    is not None
                ):
                    built += 1
            if built > 0:
                for c in group_cols:
                    UsdPhysics.CollisionAPI(c).CreateCollisionEnabledAttr().Set(False)
        return

    if convex_mode:
        z_splits = tuple(float(z) for z in parameters.get("simplify_z_splits_m", ()))
        needs_simplify = len(colliders) > 4
        if not needs_simplify:
            for c in colliders:
                m = UsdGeom.Mesh(c)
                if not m:
                    continue
                approx = (
                    UsdPhysics.MeshCollisionAPI(c).GetApproximationAttr().Get()
                    if c.HasAPI(UsdPhysics.MeshCollisionAPI)
                    else None
                )
                raw_pts = m.GetPointsAttr().Get()
                n_pts = len(raw_pts) if raw_pts is not None else 0
                if (
                    approx in (None, "none", "convexDecomposition", "meshSimplification")
                    or n_pts > 64
                ):
                    needs_simplify = True
                    break
        if not needs_simplify:
            return
        chunks = []
        first_mat = None
        for c in colliders:
            if first_mat is None:
                mat, _ = UsdShade.MaterialBindingAPI(c).ComputeBoundMaterial("physics")
                if mat:
                    first_mat = mat
            local_pts = extract_collider_points(c, xc, parent_inv)
            if local_pts is not None:
                chunks.append(local_pts)
        if not chunks:
            return
        c_off, r_off = _read_contact_offsets(colliders)
        max_dirs = int(parameters.get("simplify_convex_max_directions", 48))
        UsdGeom.Scope.Define(stage, f"{target_parent.GetPath()}/SimplifiedColliders")
        if z_splits:
            from bisect import bisect_right

            bands = {}
            for chunk in chunks:
                band_idx = bisect_right(z_splits, float(chunk[:, 2].mean()))
                bands.setdefault(band_idx, []).append(chunk)
            built = 0
            for band_idx in sorted(bands):
                created = define_guide_hull_mesh(
                    stage,
                    f"{target_parent.GetPath()}/SimplifiedColliders/hull_{band_idx}",
                    np.vstack(bands[band_idx]),
                    physics_material=first_mat,
                    max_directions=max_dirs,
                    contact_offset=c_off,
                    rest_offset=r_off,
                )
                if created is not None:
                    built += 1
            if built > 0:
                for c in colliders:
                    UsdPhysics.CollisionAPI(c).CreateCollisionEnabledAttr().Set(False)
            return
        all_pts = np.vstack(chunks)
        created = define_guide_hull_mesh(
            stage,
            f"{target_parent.GetPath()}/SimplifiedColliders/hull_0",
            all_pts,
            physics_material=first_mat,
            max_directions=max_dirs,
            contact_offset=c_off,
            rest_offset=r_off,
        )
        if created is not None:
            for c in colliders:
                UsdPhysics.CollisionAPI(c).CreateCollisionEnabledAttr().Set(False)
        return

    if concave_mode and (flat_foot_shallow or len(colliders) > 8):
        part_arrays = []
        first_mat = None
        for c in colliders:
            if first_mat is None:
                mat, _ = UsdShade.MaterialBindingAPI(c).ComputeBoundMaterial("physics")
                if mat:
                    first_mat = mat
            if flat_foot_shallow:
                arr = extract_collider_points(c, xc, parent_inv)
                if arr is None or len(arr) == 0:
                    continue
                part_arrays.append(arr)
            else:
                m = UsdGeom.Mesh(c)
                if not m:
                    return
                raw_pts = m.GetPointsAttr().Get()
                if raw_pts is None or len(raw_pts) == 0:
                    continue
                arr = np.asarray(raw_pts, dtype=np.float64)
                xform = np.asarray(xc.GetLocalToWorldTransform(c) * parent_inv, dtype=np.float64)
                part_arrays.append(arr @ xform[:3, :3] + xform[3, :3])
        if not part_arrays:
            return
        all_pts = np.vstack(part_arrays)
        z_min = float(all_pts[:, 2].min())
        z_max = float(all_pts[:, 2].max())
        height = max(z_max - z_min, 1e-6)
        floor_z = z_min + max(0.0035, 0.14 * height)
        groups = {}
        num_sectors = 12
        hull_dirs = 48
        if flat_foot_shallow:
            # Shallow tray mode: 1 flat floor hull + 4 cardinal single-band walls = 5 hulls total,
            # lifting walls above 2mm + 2mm contactOffset so upright trays emit 1 support manifold.
            hull_dirs = 32
            rim_min_z = max(floor_z, z_min + 0.006)
            if z_max - z_min > 0.002:
                rim_min_z = min(rim_min_z, z_max - 0.001)
            dedicated_floor = [a for a in part_arrays if float(a[:, 2].max()) <= floor_z]
            foot_top = min(floor_z, z_min + 0.0062)
            if dedicated_floor:
                foot_top = max(
                    z_min + 0.003,
                    min(foot_top, max(float(a[:, 2].max()) for a in dedicated_floor)),
                )
            x_min, x_max = float(all_pts[:, 0].min()), float(all_pts[:, 0].max())
            y_min, y_max = float(all_pts[:, 1].min()), float(all_pts[:, 1].max())
            center_x = 0.5 * (x_min + x_max)
            center_y = 0.5 * (y_min + y_max)
            hx = max(0.5 * (x_max - x_min), 1e-6)
            hy = max(0.5 * (y_max - y_min), 1e-6)

            def _cardinal_sector(px, py):
                nx = (px - center_x) / hx
                ny = (py - center_y) / hy
                return int(((atan2(ny, nx) + 1.25 * pi) % (2.0 * pi)) / (0.5 * pi)) % 4

            for arr in part_arrays:
                if float(arr[:, 2].max()) <= floor_z:
                    groups.setdefault(("floor", 0), []).append(arr)
                else:
                    if float(arr[:, 2].min()) <= rim_min_z:
                        foot_slice = arr.copy()
                        foot_slice[:, 2] = np.minimum(foot_slice[:, 2], foot_top)
                        groups.setdefault(("floor", 0), []).append(foot_slice)
                    span_x = float(arr[:, 0].max() - arr[:, 0].min())
                    span_y = float(arr[:, 1].max() - arr[:, 1].min())
                    if len(part_arrays) == 1 or (span_x > 1.2 * hx and span_y > 1.2 * hy):
                        wall_pts = arr[arr[:, 2] > floor_z]
                        if len(wall_pts) == 0:
                            wall_pts = arr
                        wall_pts = wall_pts.copy()
                        wall_pts[:, 2] = np.maximum(wall_pts[:, 2], rim_min_z)
                        nx = (wall_pts[:, 0] - center_x) / hx
                        ny = (wall_pts[:, 1] - center_y) / hy
                        abs_nx = np.abs(nx)
                        abs_ny = np.abs(ny)
                        masks = (
                            nx >= abs_ny - 1e-4,
                            ny >= abs_nx - 1e-4,
                            -nx >= abs_ny - 1e-4,
                            -ny >= abs_nx - 1e-4,
                        )
                        for s_idx, mask in enumerate(masks):
                            sel = wall_pts[mask]
                            if len(sel) >= 3 and float(sel[:, 2].max()) > rim_min_z + 1e-3:
                                if float(sel[:, 2].min()) > rim_min_z + 0.002:
                                    bot = sel.copy()
                                    bot[:, 2] = rim_min_z
                                    sel = np.vstack((sel, bot))
                                groups.setdefault(("rim", s_idx), []).append(sel)
                    elif float(arr[:, 2].max()) > rim_min_z + 1e-3:
                        rim_arr = arr.copy()
                        rim_arr[:, 2] = np.maximum(rim_arr[:, 2], rim_min_z)
                        cx, cy = float(rim_arr[:, 0].mean()), float(rim_arr[:, 1].mean())
                        groups.setdefault(("rim", _cardinal_sector(cx, cy)), []).append(rim_arr)
        elif flat_foot_concave:
            # Keep one unified flat bottom foot hull below the inner cavity while
            # lifting rim sectors above the default contact offset so upright vessels
            # emit a single support manifold instead of 12+ coplanar rim contacts.
            foot_top = z_min + min(0.0062, 0.12 * height)
            rim_min_z = z_min + min(0.0045, 0.09 * height)
            rim_sectors = 8
            for arr in part_arrays:
                if float(arr[:, 2].max()) <= floor_z:
                    groups.setdefault(("floor", 0), []).append(arr)
                else:
                    if float(arr[:, 2].min()) <= rim_min_z:
                        foot_slice = arr.copy()
                        foot_slice[:, 2] = np.minimum(foot_slice[:, 2], foot_top)
                        groups.setdefault(("floor", 0), []).append(foot_slice)
                    if float(arr[:, 2].max()) > rim_min_z + 1e-3:
                        rim_arr = arr.copy()
                        rim_arr[:, 2] = np.maximum(rim_arr[:, 2], rim_min_z)
                        cx, cy, cz = rim_arr.mean(axis=0)
                        sector = (
                            int(((atan2(float(cy), float(cx)) + pi) / (2.0 * pi)) * rim_sectors)
                            % rim_sectors
                        )
                        band = 0 if (height <= 0.025 or float(cz) <= z_min + 0.52 * height) else 1
                        groups.setdefault((f"rim_{band}", sector), []).append(rim_arr)
            if len(colliders) <= 32 and len(groups) >= len(colliders):
                return
        else:
            for arr in part_arrays:
                if float(arr[:, 2].max()) <= floor_z:
                    groups.setdefault(("floor", 0), []).append(arr)
                else:
                    cx, cy, cz = arr.mean(axis=0)
                    sector = (
                        int(((atan2(float(cy), float(cx)) + pi) / (2.0 * pi)) * num_sectors)
                        % num_sectors
                    )
                    band = (
                        0
                        if (
                            single_band_concave
                            or height <= 0.025
                            or float(cz) <= z_min + 0.52 * height
                        )
                        else 1
                    )
                    groups.setdefault((f"rim_{band}", sector), []).append(arr)
            if len(colliders) <= 32 and len(groups) >= len(colliders):
                return
        UsdGeom.Scope.Define(stage, f"{target_parent.GetPath()}/SimplifiedColliders")
        built = 0
        for idx, key in enumerate(sorted(groups)):
            merged = np.vstack(groups[key])
            prim = define_guide_hull_mesh(
                stage,
                f"{target_parent.GetPath()}/SimplifiedColliders/part_{idx:02d}",
                merged,
                physics_material=first_mat,
                max_directions=hull_dirs,
            )
            if prim is not None:
                built += 1
        if built > 0:
            for c in colliders:
                UsdPhysics.CollisionAPI(c).CreateCollisionEnabledAttr().Set(False)
        return

    if mug_body_mode:
        # Merge only body_* voxel cubes into 1 flat bottom hull + 8 rim sector hulls,
        # leaving all handle_* colliders untouched so peg threading & contacts are preserved.
        body_cols = [
            c for c in colliders if "/body_" in str(c.GetPath()) or c.GetName().startswith("body_")
        ]
        if len(body_cols) <= 24:
            return
        part_arrays = []
        first_mat = None
        for c in body_cols:
            if first_mat is None:
                mat, _ = UsdShade.MaterialBindingAPI(c).ComputeBoundMaterial("physics")
                if mat:
                    first_mat = mat
            local_pts = None
            if UsdGeom.Cube(c):
                half = 0.5 * float(UsdGeom.Cube(c).GetSizeAttr().Get() or 2.0)
                local_pts = np.array(
                    [
                        [x, y, z]
                        for x in (-half, half)
                        for y in (-half, half)
                        for z in (-half, half)
                    ],
                    dtype=np.float64,
                )
            elif UsdGeom.Mesh(c):
                raw_pts = UsdGeom.Mesh(c).GetPointsAttr().Get()
                if raw_pts is not None and len(raw_pts) > 0:
                    local_pts = np.asarray(raw_pts, dtype=np.float64)
            if local_pts is None:
                return
            xform = np.asarray(xc.GetLocalToWorldTransform(c) * parent_inv, dtype=np.float64)
            part_arrays.append(local_pts @ xform[:3, :3] + xform[3, :3])
        if not part_arrays:
            return
        all_pts = np.vstack(part_arrays)
        center_x = float(0.5 * (all_pts[:, 0].min() + all_pts[:, 0].max()))
        center_y = float(0.5 * (all_pts[:, 1].min() + all_pts[:, 1].max()))
        z_min = float(all_pts[:, 2].min())
        z_max = float(all_pts[:, 2].max())
        floor_z = z_min + max(0.0135, 0.18 * (z_max - z_min))
        rim_min_z = z_min + 0.006
        groups = {}
        num_sectors = 8
        for arr in part_arrays:
            if float(arr[:, 2].max()) <= floor_z:
                groups.setdefault(("floor", 0), []).append(arr)
            else:
                if float(arr[:, 2].min()) <= rim_min_z:
                    foot_slice = arr.copy()
                    foot_slice[:, 2] = np.minimum(foot_slice[:, 2], floor_z)
                    groups.setdefault(("floor", 0), []).append(foot_slice)
                rim_arr = arr.copy()
                rim_arr[:, 2] = np.maximum(rim_arr[:, 2], rim_min_z)
                cx = float(rim_arr[:, 0].mean()) - center_x
                cy = float(rim_arr[:, 1].mean()) - center_y
                sector = int(((atan2(cy, cx) + pi) / (2.0 * pi)) * num_sectors) % num_sectors
                groups.setdefault(("rim", sector), []).append(rim_arr)
        UsdGeom.Scope.Define(stage, f"{target_parent.GetPath()}/SimplifiedColliders")
        built = 0
        for idx, key in enumerate(sorted(groups)):
            merged = np.vstack(groups[key])
            prim = define_guide_hull_mesh(
                stage,
                f"{target_parent.GetPath()}/SimplifiedColliders/body_part_{idx:02d}",
                merged,
                physics_material=first_mat,
                max_directions=32,
            )
            if prim is not None:
                built += 1
        if built > 0:
            for c in body_cols:
                UsdPhysics.CollisionAPI(c).CreateCollisionEnabledAttr().Set(False)
