"""Camera configuration validation and SDK sensor settings."""

import cv2
import numpy as np

from ruabench.env.camera.mounts import CameraMounts


class CameraConfig(CameraMounts):
    """Validate capture settings and decide whether views can share an RGBD product."""


class CameraUtils(CameraConfig):
    """Camera configuration, orientation, and render-side image and pose helpers."""

    @staticmethod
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
                        if t_op is not None and t_op.Get() is not None:
                            raw_tr = t_op.Get()
                            base_tr = (float(raw_tr[0]), float(raw_tr[1]), float(raw_tr[2]))
                        else:
                            if t_op is None:
                                SceneObject._remember_visual_property(
                                    stage, v_in, prim, "xformOpOrder"
                                )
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
                                    xf.GetLocalTransformation().Transform(Gf.Vec3d(0.0, 0.0, 0.0))[
                                        2
                                    ]
                                    > -10.0
                                ):
                                    xf.SetXformOpOrder([*existing_ops, t_op])
                                t_op.Set(t_vec(0.0, 0.0, 0.0))
                                v_in.get(("xform_ops", ""), {}).pop(part, None)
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
                                SceneObject._remember_visual_property(
                                    stage, v_in, prim, "xformOpOrder"
                                )
                                xf = UsdGeom.Xformable(prim)
                                ops_map = {op.GetOpType(): op for op in xf.GetOrderedXformOps()}
                                s_op = ops_map.get(UsdGeom.XformOp.TypeScale) or xf.AddScaleOp()
                                t_op = (
                                    ops_map.get(UsdGeom.XformOp.TypeTranslate)
                                    or xf.AddTranslateOp()
                                )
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
                                xf.SetXformOpOrder([t_op, s_op])
                                s_op.Set(s_vec(1.0, 1.0, 0.5))
                                t_op.Set(t_vec(0.0, 0.0, 0.1))
                                test_z = xf.GetLocalTransformation().Transform(
                                    Gf.Vec3d(0.0, 0.0, 0.2)
                                )[2]
                                if abs(test_z - 0.2) > 1e-5:
                                    xf.SetXformOpOrder([s_op, t_op])
                                v_in.get(("xform_ops", ""), {}).pop(part, None)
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

    @staticmethod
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

    @staticmethod
    def observation(rgba, depth=None):
        rgb = cv2.cvtColor(rgba.reshape(1, -1, 4), cv2.COLOR_RGBA2RGB)
        image = {"rgb": rgb.reshape(*rgba.shape[:-1], 3)}
        if depth is not None:
            depth = depth.copy()[..., None]
            if depth.dtype == np.float32:
                u = depth.view(np.uint32)
                valid = (u > 0) & (u < 0x7F800000)
            else:
                valid = np.isfinite(depth) & (depth > 0)
            if not valid.all():
                depth[~valid] = 0
            image.update(depth=depth, depth_valid=valid)
        return image
