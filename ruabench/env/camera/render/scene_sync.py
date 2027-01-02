"""Collect physics state for rendering and apply it to an independent USD stage."""

from dataclasses import dataclass, field

import numpy as np


def collect_paths(scene, stage):
    """Match USD rigid body paths to physics rows, retaining the first occurrence."""
    from pxr import Usd, UsdPhysics

    paths = []
    for articulation in scene.articulations.values():
        for root in articulation.root_physx_view.prim_paths:
            bodies = {
                prim.GetName(): str(prim.GetPath())
                for prim in Usd.PrimRange(stage.GetPrimAtPath(root))
                if prim.HasAPI(UsdPhysics.RigidBodyAPI)
            }
            paths.extend(bodies[name] for name in articulation.body_names)
    for body in scene.rigid_objects.values():
        paths.extend(body.root_physx_view.prim_paths)
    first = {}
    for index, path in enumerate(paths):
        first.setdefault(path, index)
    return list(first), list(first.values()) if len(first) != len(paths) else None


def collect_poses(scene, indices):
    """Read world poses in the same order as the exported render paths."""
    poses = []
    for articulation in scene.articulations.values():
        cached_xyzw = getattr(articulation, "_ruabench_link_transforms", None)
        if cached_xyzw is not None:
            poses.extend(cached_xyzw[:, :, (0, 1, 2, 6, 3, 4, 5)].cpu().reshape(-1, 7).tolist())
        else:
            poses.extend(articulation.data.body_link_pose_w.cpu().reshape(-1, 7).tolist())
    batch = getattr(scene, "_ruabench_rigid_state", None)
    if batch is not None:
        rows = (
            batch.render_poses_list()
            if hasattr(batch, "render_poses_list")
            else batch.data.root_link_pose_w.cpu().tolist()
        )
        for group in batch.indices:
            poses.extend(rows[index] for index in group)
    else:
        for body in scene.rigid_objects.values():
            poses.extend(body.data.root_link_pose_w.cpu().tolist())
    return [poses[index] for index in indices] if indices is not None else poses


def _emit_visual_entries(visuals, prim_path, part, payload):
    material_keys = ("material_mode", "texture_path", "material_filters")
    if "material_mode" in payload and any(k not in (*material_keys, "color") for k in payload):
        mat_payload = {k: payload[k] for k in (*material_keys, "color") if k in payload}
        rest_payload = {k: v for k, v in payload.items() if k not in material_keys}
        visuals.append((prim_path, part, mat_payload))
        if rest_payload:
            visuals.append((prim_path, part, rest_payload))
    elif payload:
        visuals.append((prim_path, part, payload))


@dataclass(slots=True)
class VisualRevisions:
    """Object and part versions submitted to one render replica."""

    objects: dict = field(default_factory=dict)
    parts: dict = field(default_factory=dict)

    def update(self, pending):
        self.objects.update(pending.objects)
        self.parts.update(pending.parts)

    def forget(self, paths):
        for path in paths:
            self.objects.pop(path, None)
        for key in tuple(self.parts):
            if key[0] in paths:
                del self.parts[key]

    def remember(self, objects):
        """Record the state after a full frame was accepted."""
        for obj in objects:
            token = _object_version(obj)
            self.objects[obj.prim_path] = token
            parts = getattr(obj, "_part_visual_revisions", {})
            for part in obj.visual_state:
                self.parts[obj.prim_path, part] = parts.get(part, token[1])


def _object_version(obj):
    return id(obj._visual_stage), getattr(obj, "_visual_revision", 0)


def _part_payload(obj, part, values, previous):
    fields = getattr(obj, "_part_field_revisions", {}).get(part) if previous is not None else None
    if fields:
        payload = {
            k: values[k]
            for k, rev in fields.items()
            if rev > previous and k != "mesh_colors" and k in values
        }
    else:
        payload = {k: v for k, v in values.items() if k != "mesh_color_count"}
    if previous is None or (fields and fields.get("mesh_colors", 0) > previous):
        colors = getattr(obj, "visual_inputs", {}).get((part, "mesh_colors"))
        if colors is not None:
            payload["mesh_colors"] = colors
    return payload


def collect_visuals(objects, since=None):
    """Build the visual update and defer version changes until submission succeeds."""
    visuals = []
    pending = VisualRevisions() if since is not None else None
    for obj in objects:
        path = obj.prim_path
        if since is not None:
            token = _object_version(obj)
            if since.objects.get(path) == token:
                continue
            pending.objects[path] = token
            parts = getattr(obj, "_part_visual_revisions", {})
        for part, values in obj.visual_state.items():
            previous = None
            if since is not None:
                key = (path, part)
                rev = parts.get(part, token[1])
                previous = since.parts.get(key)
                if previous == rev:
                    continue
                pending.parts[key] = rev
            _emit_visual_entries(visuals, path, part, _part_payload(obj, part, values, previous))
    return visuals, pending


def bind_transforms(stage, body_paths):
    """Cache world transform operations for one render replica, preserving scale."""
    from pxr import Gf, UsdGeom

    cache = UsdGeom.XformCache()
    values = []
    for path in body_paths:
        prim = stage.GetPrimAtPath(path)
        if not prim.IsValid():
            raise ValueError(f"render body missing from exported scene: {path}")
        scale = Gf.Transform(cache.GetLocalToWorldTransform(prim)).GetScale()
        xform = UsdGeom.Xformable(prim)
        op = next(
            (
                item
                for item in xform.GetOrderedXformOps()
                if item.GetOpName() == "xformOp:transform:renderSnapshot"
            ),
            None,
        )
        if op is None:
            op = xform.AddTransformOp(opSuffix="renderSnapshot")
        xform.SetXformOpOrder([op], resetXformStack=True)
        transform = Gf.Transform()
        transform.SetScale(scale)
        values.append((op, transform))
    return values


def _uses_scale_hide(path, part):
    """Match only subparts whose opaque PreviewSurface visibility ghosts under FSD=false."""
    if not part:
        return False
    if path == "cathode" or path.endswith("/cathode"):
        return True
    return (
        (path == "order_screen" or path.endswith("/order_screen") or path.endswith("/Order/laptop"))
        and part.startswith("order_")
        and part != "order_page"
    )


def apply_visuals(
    stage, visuals, visual_inputs, visual_state, *, batch_notices=False, affine_mesh_xform=False
):
    """Apply initialized scalar changes together; author structural changes individually."""
    from pxr import Gf, Sdf, UsdGeom

    from ruabench.env.scene.objects import SceneObject
    from ruabench.env.scene.scene_types import VisualCommand

    scalar_fields = (
        "color",
        "scale",
        "translation",
        "opacity",
        "orientation_wxyz",
        "emissive_color",
        "roughness",
    )
    structural_fields = ("material_mode", "mesh_points", "mesh_uvs", "mesh_colors")
    material_keys = ("material_mode", "texture_path", "material_filters")
    expanded = []
    for path, part, values in visuals:
        if affine_mesh_xform and part and "digit" in part and values.get("opacity") is not None:
            full_path = path + "/" + part
            prim = stage.GetPrimAtPath(full_path)
            if prim:
                v_in = visual_inputs.setdefault(path, {})
                d_key = (part, "_digit_base_tr")
                base_tr = v_in.get(d_key)
                if base_tr is None:
                    xf = UsdGeom.Xformable(prim)
                    existing_ops = list(xf.GetOrderedXformOps())
                    t_op = next(
                        (
                            op
                            for op in existing_ops
                            if op.GetOpType() == UsdGeom.XformOp.TypeTranslate
                        ),
                        None,
                    )
                    raw_tr = t_op.Get() if t_op is not None else None
                    if t_op is not None:
                        SceneObject._remember_visual_property(
                            stage, v_in, prim, t_op.GetAttr().GetName()
                        )
                        base_tr = (
                            (0.0, 0.0, 0.0)
                            if (raw_tr is None or float(raw_tr[2]) < -10.0)
                            else (float(raw_tr[0]), float(raw_tr[1]), float(raw_tr[2]))
                        )
                    else:
                        SceneObject._remember_visual_property(stage, v_in, prim, "xformOpOrder")
                        SceneObject._remember_visual_property(
                            stage, v_in, prim, "xformOp:translate"
                        )
                        t_op = xf.AddTranslateOp()
                        t_vec = (
                            Gf.Vec3d
                            if t_op.GetPrecision() == UsdGeom.XformOp.PrecisionDouble
                            else Gf.Vec3f
                        )
                        xf.SetXformOpOrder([t_op, *existing_ops])
                        t_op.Set(t_vec(0.0, 0.0, -50.0))
                        if (
                            xf.GetLocalTransformation().Transform(Gf.Vec3d(0.0, 0.0, 0.0))[2]
                            > -10.0
                        ):
                            xf.SetXformOpOrder([*existing_ops, t_op])
                        t_op.Set(t_vec(0.0, 0.0, 0.0))
                        v_in.get(("xform_ops", ""), {}).pop(part, None)
                        v_in.pop((part, "_fast_pose_w"), None)
                        base_tr = (0.0, 0.0, 0.0)
                    v_in[d_key] = base_tr
                init_key = (part, "_digit_init")
                first_digit = not v_in.get(init_key, False)
                v_in[init_key] = True
                on_seg = float(values["opacity"]) > 0.5
                values = {
                    **values,
                    "opacity": 1.0 if first_digit else None,
                    "translation": base_tr if on_seg else (0.0, 0.0, -50.0),
                }
        elif (
            affine_mesh_xform
            and _uses_scale_hide(path, part)
            and (values.get("opacity") is not None or values.get("scale") is not None)
        ):
            full_path = path + "/" + part
            prim = stage.GetPrimAtPath(full_path)
            if prim and prim.IsA(UsdGeom.Xformable):
                v_in = visual_inputs.setdefault(path, {})
                s_key = (part, "_scale_hide_state")
                state = v_in.get(s_key)
                if state is None:
                    s_op = next(
                        (
                            op
                            for op in UsdGeom.Xformable(prim).GetOrderedXformOps()
                            if op.GetOpType() == UsdGeom.XformOp.TypeScale
                        ),
                        None,
                    )
                    raw_sc = s_op.Get() if s_op is not None else None
                    if raw_sc is not None and len(raw_sc) == 3:
                        cur_sc = (float(raw_sc[0]), float(raw_sc[1]), float(raw_sc[2]))
                        if 0.0 < max(abs(c) for c in cur_sc) <= 1e-4:
                            base_sc = tuple(round(c * 1e5, 6) for c in cur_sc)
                            was_hidden = True
                        else:
                            base_sc = cur_sc
                            was_hidden = False
                    else:
                        base_sc = (1.0, 1.0, 1.0)
                        was_hidden = False
                    state = [base_sc, was_hidden, was_hidden]
                    v_in[s_key] = state
                req_scale = values.get("scale")
                if req_scale is not None:
                    state[0] = (float(req_scale[0]), float(req_scale[1]), float(req_scale[2]))
                req_opacity = values.get("opacity")
                if req_opacity is not None:
                    hidden = float(req_opacity) == 0.0
                    state[1] = hidden
                    prev_op = visual_state.get((path, part), {}).get("opacity")
                    init_key = (part, "_opacity_init")
                    first_opacity = prev_op is None and not v_in.get(init_key, False)
                    v_in[init_key] = True
                    if hidden:
                        # Avoid authoring visibility=invisible or shader opacity=0.0 in
                        # render replicas where temporal/DLSS history retains ghost geometry.
                        values = {**values, "opacity": 1.0 if first_opacity else None}
                if state[1]:
                    state[2] = True
                    bx, by, bz = state[0]
                    values = {**values, "scale": (bx * 1e-5, by * 1e-5, bz * 1e-5)}
                elif req_scale is not None or state[2]:
                    values = {**values, "scale": state[0]}
        mp = values.get("mesh_points")
        if affine_mesh_xform and mp is not None:
            tr_chk = values.get("translation")
            if tr_chk is not None and len(tr_chk) == 3 and tr_chk[2] < -10.0:
                values = {**values, "mesh_points": None}
                mp = None
        if affine_mesh_xform and mp is not None and len(mp) >= 3:
            v_in = visual_inputs.setdefault(path, {})
            non_aff_key = (part, "_non_affine")
            prim = (
                None
                if v_in.get(non_aff_key)
                else stage.GetPrimAtPath(path + ("/" + part if part else ""))
            )
            if prim and prim.IsA(UsdGeom.Mesh):
                src_key = (part, "_affine_src_pts")
                src_pts = v_in.get(src_key)
                if src_pts is None:
                    raw_src = UsdGeom.Mesh(prim).GetPointsAttr().Get()
                    if raw_src and len(raw_src) == len(mp):
                        src_pts = np.asarray(raw_src, dtype=np.float64)
                        v_in[src_key] = src_pts
                if src_pts is not None and len(src_pts) == len(mp):
                    new_pts = np.asarray(mp, dtype=np.float64)
                    src_span = np.ptp(src_pts, axis=0)
                    new_span = np.ptp(new_pts, axis=0)
                    sc = np.where(src_span > 1e-9, new_span / src_span, 1.0)
                    tr = new_pts[0] - sc * src_pts[0]
                    aff_err = float(np.max(np.abs(new_pts - (src_pts * sc + tr))))
                    if aff_err > 5e-3:
                        v_in[non_aff_key] = True
                    if aff_err < 1e-4:
                        ord_key = (part, "_affine_order_ready")
                        if not v_in.get(ord_key):
                            SceneObject._remember_visual_property(stage, v_in, prim, "xformOpOrder")
                            xf = UsdGeom.Xformable(prim)
                            ops_map = {}
                            for op in xf.GetOrderedXformOps():
                                ops_map.setdefault(op.GetOpType(), op)
                            s_op = ops_map.get(UsdGeom.XformOp.TypeScale) or xf.AddScaleOp()
                            t_op = ops_map.get(UsdGeom.XformOp.TypeTranslate) or xf.AddTranslateOp()
                            s_vec = (
                                Gf.Vec3d
                                if s_op.GetPrecision() == UsdGeom.XformOp.PrecisionDouble
                                else Gf.Vec3f
                            )
                            t_vec = (
                                Gf.Vec3d
                                if t_op.GetPrecision() == UsdGeom.XformOp.PrecisionDouble
                                else Gf.Vec3f
                            )
                            reset_stack = xf.GetResetXformStack()
                            SceneObject._remember_visual_property(
                                stage, v_in, prim, s_op.GetAttr().GetName()
                            )
                            SceneObject._remember_visual_property(
                                stage, v_in, prim, t_op.GetAttr().GetName()
                            )
                            xf.SetXformOpOrder([t_op, s_op], reset_stack)
                            s_op.Set(s_vec(1.0, 1.0, 0.5))
                            t_op.Set(t_vec(0.0, 0.0, 0.1))
                            test_z = xf.GetLocalTransformation().Transform(Gf.Vec3d(0.0, 0.0, 0.2))[
                                2
                            ]
                            if abs(test_z - 0.2) > 1e-5:
                                xf.SetXformOpOrder([s_op, t_op], reset_stack)
                            v_in.get(("xform_ops", ""), {}).pop(part, None)
                            v_in.pop((part, "_fast_pose_w"), None)
                            v_in[ord_key] = True
                        if float(np.max(sc)) < 1e-3:
                            eff_sc = (0.05, 0.05, 0.05)
                            eff_tr = (0.0, 0.0, -50.0)
                        else:
                            sc_safe = np.maximum(sc, 0.02)
                            tr_safe = new_pts[0] - sc_safe * src_pts[0]
                            eff_sc = (float(sc_safe[0]), float(sc_safe[1]), float(sc_safe[2]))
                            eff_tr = (float(tr_safe[0]), float(tr_safe[1]), float(tr_safe[2]))
                        values = {
                            **values,
                            "scale": eff_sc,
                            "translation": eff_tr,
                            "mesh_points": None,
                        }
        if values.get("material_mode") is not None and any(
            k not in (*material_keys, "color") and v is not None for k, v in values.items()
        ):
            expanded.append(
                (path, part, {k: values[k] for k in (*material_keys, "color") if k in values})
            )
            rest = {k: v for k, v in values.items() if k not in material_keys}
            if rest:
                expanded.append((path, part, rest))
        else:
            expanded.append((path, part, values))
    block = None
    try:
        for path, part, values in expanded:
            key = (path, part)
            previous = visual_state.get(key, {})
            prepared = (
                batch_notices
                and bool(previous)
                and all(values.get(name) is None for name in structural_fields)
                and all(values.get(name) is None or name in previous for name in scalar_fields)
            )
            if not prepared and block is not None:
                block.__exit__(None, None, None)
                block = None
            if prepared and block is None:
                block = Sdf.ChangeBlock()
                block.__enter__()
            visual_state[key] = SceneObject.update_visual(
                stage,
                path,
                VisualCommand(path, part, **values),
                visual_inputs.setdefault(path, {}),
                previous,
            )
    finally:
        if block is not None:
            block.__exit__(None, None, None)


def apply_poses(transforms, poses, previous):
    """Write captured poses using the bindings owned by this renderer stage."""
    from pxr import Gf, Sdf

    with Sdf.ChangeBlock():
        for index, ((op, transform), pose) in enumerate(zip(transforms, poses)):
            pose = tuple(pose)
            if previous[index] == pose:
                continue
            transform.SetRotation(Gf.Rotation(Gf.Quatd(pose[3], Gf.Vec3d(*pose[4:7]))))
            transform.SetTranslation(Gf.Vec3d(*pose[:3]))
            op.Set(transform.GetMatrix())
            previous[index] = pose
