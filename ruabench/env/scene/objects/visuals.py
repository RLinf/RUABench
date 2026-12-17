"""Object appearance validation, revision tracking and USD authoring."""

from dataclasses import replace
from math import isfinite
from pathlib import Path
from weakref import ref

import numpy as np


def _texture_color(prim, name):
    value = prim.GetAttribute(f"ruabench:{name}").Get()
    if value is None:
        return prim.GetAttribute(f"rbench:{name}").Get()
    return value


def _finite_visual_rows(values, width):
    if (
        isinstance(values, np.ndarray)
        and values.ndim == 2
        and values.dtype.kind in "bifu"
        and (values.dtype.itemsize <= 8 or values.dtype.kind == "f")
    ):
        return values.shape[0] >= 3 and values.shape[1] == width and bool(np.isfinite(values).all())
    if len(values) < 3:
        return False
    previous = None
    for row in values:
        if row is previous and previous is not None:
            continue
        if len(row) != width or not all(isfinite(value) for value in row):
            return False
        previous = row
    return True


def _visual_value_equal(value, previous):
    if isinstance(value, np.ndarray) or isinstance(previous, np.ndarray):
        return np.array_equal(value, previous)
    return value == previous


_VISUAL_FIELDS = (
    "color",
    "scale",
    "translation",
    "opacity",
    "orientation_wxyz",
    "emissive_color",
    "mesh_points",
    "mesh_uvs",
    "mesh_colors",
    "roughness",
)
_TRANSFORM_FIELDS = frozenset(
    ("scale", "translation", "orientation_wxyz", "mesh_points", "mesh_uvs", "mesh_colors")
)


def _visual_fields(command):
    return {name: value for name in _VISUAL_FIELDS if (value := getattr(command, name)) is not None}


def _normalize_visual(command, parts):
    fields = _visual_fields(command)
    mode = command.material_mode
    part = command.part_id
    if mode is not None:
        if fields.keys() - {"color"}:
            raise ValueError(
                "material style and geometric visual changes require separate commands"
            )
        if mode not in {"original", "source", "solid", "texture"}:
            raise ValueError("unknown material mode")
        if mode != "original" and command.color is None:
            raise ValueError("material style requires a color")
        if mode == "texture" and (
            not command.texture_path or not Path(command.texture_path).is_file()
        ):
            raise FileNotFoundError(command.texture_path)
    if part and part not in parts:
        raise ValueError("visual part must be declared")
    if _TRANSFORM_FIELDS.intersection(fields) and (not part or parts[part].get("collision", True)):
        raise ValueError("visual transforms require a noncolliding part")

    for name, value in fields.items():
        if name in ("color", "scale", "translation", "emissive_color"):
            if len(value) != 3 or not all(isfinite(v) for v in value):
                raise ValueError("visual values require finite triples")
            if name == "color" and (min(value) < 0 or max(value) > 1):
                raise ValueError("visual RGB requires [0,1]")
            if name == "emissive_color" and min(value) < 0:
                raise ValueError("visual emission must be nonnegative")
            if name == "scale" and min(value) <= 0:
                raise ValueError("visual scale must be positive")
            fields[name] = tuple(value)
        elif name == "orientation_wxyz":
            if (
                len(value) != 4
                or not all(isfinite(v) for v in value)
                or sum(v * v for v in value) < 1e-12
            ):
                raise ValueError("visual orientation requires a finite nonzero wxyz quaternion")
            fields[name] = tuple(value)
        elif name in ("opacity", "roughness"):
            if not isfinite(value) or not 0 <= value <= 1:
                raise ValueError(f"visual {name} requires [0,1]")
        elif name == "mesh_points":
            if not _finite_visual_rows(value, 3):
                raise ValueError("visual mesh points require at least three finite xyz vertices")
        elif name == "mesh_uvs":
            if not _finite_visual_rows(value, 2):
                raise ValueError("visual UVs require finite pairs")
        elif name == "mesh_colors":
            if isinstance(value, np.ndarray):
                valid = (
                    value.ndim == 2
                    and value.shape[0] >= 3
                    and value.shape[1] == 3
                    and value.dtype.kind in "bfiu"
                    and np.all((value >= 0) & (value <= 1))
                )
            else:
                valid = len(value) >= 3 and all(
                    len(row) == 3 and all(0 <= v <= 1 for v in row) for row in value
                )
            if not valid:
                raise ValueError("visual mesh colors require finite RGB triples in [0,1]")
    if mode is not None:
        return {
            "material_mode": mode,
            "texture_path": command.texture_path,
            "material_filters": command.material_filters,
            "color": fields.get("color"),
        }
    return fields


class ObjectVisuals:
    """Appearance and mutable collider operations for scene objects."""

    def _index_parts(self):
        # Hierarchy is fixed for an object's lifetime. Keep the original mappings
        # so changes to a part's safety metadata still reach validation.
        self._flat_parts = {p["name"]: p for p in self.spec.parameters.get("parts", [])}
        self._visual_parts = dict(self._flat_parts)
        for group in ("fixed", "moving"):
            self._visual_parts.update(
                {group + "/" + p["name"]: p for p in self.spec.parameters.get(group + "_parts", [])}
            )

    @staticmethod
    def _remember_visual_property(stage, visual_inputs, prim, name):
        """Preserve the edit-layer opinion, including an absent authored property."""
        fast = visual_inputs.get(("remembered_fast", ""))
        item = (prim, name)
        if fast is not None and item in fast:
            return
        target = stage.GetEditTarget()
        index = visual_inputs.get(("original_property_index", ""))
        if index is None or index[0] != target:
            index = visual_inputs[("original_property_index", "")] = (target, set())
            fast = visual_inputs[("remembered_fast", "")] = index[1]
        elif fast is None:
            fast = visual_inputs[("remembered_fast", "")] = index[1]
        if item in index[1]:
            return
        path = target.MapToSpecPath(prim.GetPath().AppendProperty(name))
        layer = target.GetLayer()
        records = visual_inputs.setdefault(("original_properties", ""), {})
        key = (layer.identifier, str(path))
        if key in records:
            index[1].add(item)
            return
        backup = None
        if layer.GetPropertyAtPath(path):
            from pxr import Sdf

            backup = Sdf.Layer.CreateAnonymous("visual-property")
            Sdf.CreatePrimInLayer(backup, path.GetPrimPath())
            if not Sdf.CopySpec(layer, path, backup, path):
                raise RuntimeError("could not preserve visual property: " + str(path))
        records[key] = (layer, path, backup)
        index[1].add(item)

    @staticmethod
    def _remember_visual_prim(stage, visual_inputs, path):
        """Preserve a material instance root before defining or editing it."""
        from pxr import Sdf

        target = stage.GetEditTarget()
        path = target.MapToSpecPath(Sdf.Path(path))
        layer = target.GetLayer()
        records = visual_inputs.setdefault(("original_prims", ""), {})
        key = (layer.identifier, str(path))
        if key in records:
            return
        backup = None
        if layer.GetPrimAtPath(path):
            backup = Sdf.Layer.CreateAnonymous("visual-prim")
            Sdf.CreatePrimInLayer(backup, path.GetParentPath())
            if not Sdf.CopySpec(layer, path, backup, path):
                raise RuntimeError("could not preserve visual prim: " + str(path))
        ancestors = []
        parent = path.GetParentPath()
        while parent != Sdf.Path.absoluteRootPath and not stage.GetPrimAtPath(parent):
            ancestors.append(parent)
            parent = parent.GetParentPath()
        records[key] = (layer, path, backup, ancestors)

    @staticmethod
    def _remember_visual_metadata(stage, visual_inputs, prim, name):
        target = stage.GetEditTarget()
        path = target.MapToSpecPath(prim.GetPath())
        layer = target.GetLayer()
        records = visual_inputs.setdefault(("original_metadata", ""), {})
        key = (layer.identifier, str(path), name)
        if key not in records:
            spec = layer.GetPrimAtPath(path)
            value = spec.GetInfo(name) if spec and spec.HasInfo(name) else None
            records[key] = (layer, path, name, value)

    @staticmethod
    def restore_visual_inputs(visual_inputs):
        """Restore only opinions changed by visual commands in this replica."""
        from pxr import Sdf

        with Sdf.ChangeBlock():
            for layer, path, name, value in visual_inputs.get(
                ("original_metadata", ""), {}
            ).values():
                spec = layer.GetPrimAtPath(path)
                if spec:
                    if value is None:
                        spec.ClearInfo(name)
                    else:
                        spec.SetInfo(name, value)
            for layer, path, backup in visual_inputs.get(("original_properties", ""), {}).values():
                prop = layer.GetPropertyAtPath(path)
                if prop:
                    prop.owner.RemoveProperty(prop)
                if backup is not None and not Sdf.CopySpec(backup, path, layer, path):
                    raise RuntimeError("could not restore visual property: " + str(path))
            for layer, path, backup, ancestors in visual_inputs.get(
                ("original_prims", ""), {}
            ).values():
                if layer.GetPrimAtPath(path):
                    edits = Sdf.BatchNamespaceEdit()
                    edits.Add(path, Sdf.Path.emptyPath)
                    if not layer.Apply(edits):
                        raise RuntimeError(
                            "could not remove visual material instance: " + str(path)
                        )
                if backup is not None and not Sdf.CopySpec(backup, path, layer, path):
                    raise RuntimeError("could not restore visual material instance: " + str(path))
                for parent in ancestors:
                    spec = layer.GetPrimAtPath(parent)
                    if spec and not spec.nameChildren and not spec.properties:
                        edits = Sdf.BatchNamespaceEdit()
                        edits.Add(parent, Sdf.Path.emptyPath)
                        if not layer.Apply(edits):
                            raise RuntimeError(
                                "could not remove empty visual scope: " + str(parent)
                            )
        visual_inputs.clear()

    def _clear_visual_cache(self):
        if not self.defer_visual_usd and self._visual_stage is getattr(self.sim, "stage", None):
            self.restore_visual_inputs(self.visual_inputs)
        self._visual_stage = None
        self._visual_prims.clear()
        self._visual_xform_ops.clear()
        self._part_visual_meta.clear()
        self.visual_inputs.clear()
        self.visual_state.clear()
        self.part_collision_state.clear()
        self._visual_revision = 0
        self._part_visual_revisions.clear()
        self._part_field_revisions.clear()
        self._cached_state_pair = None
        self._cached_dyn_pair = None
        self._cached_rc_pair = None

    def _ensure_visual_stage(self):
        if self._visual_stage is not self.sim.stage:
            self._clear_visual_cache()
            self._visual_stage = self.sim.stage

    def validate_part_collision(self, command):
        parts = self._flat_parts
        allowed = self.spec.parameters.get("mutable_collision_parts", ())
        if (
            command.entity_id != self.spec.entity_id
            or not command.part_id
            or command.part_id not in allowed
            or command.part_id not in parts
            or not parts[command.part_id].get("collision", True)
            or not isinstance(command.enabled, (bool, np.bool_))
        ):
            raise ValueError("collision changes require an explicitly mutable collider part")

    def apply_part_collision(self, command):
        from pxr import Usd, UsdPhysics

        self.validate_part_collision(command)
        self._ensure_visual_stage()
        if self.part_collision_state.get(command.part_id) == command.enabled:
            return
        prim = self.sim.stage.GetPrimAtPath(self.prim_path + "/" + command.part_id)
        colliders = [p for p in Usd.PrimRange(prim) if p.HasAPI(UsdPhysics.CollisionAPI)]
        if not colliders:
            raise ValueError("mutable collider part has no authored collision geometry")
        for collider in colliders:
            UsdPhysics.CollisionAPI(collider).GetCollisionEnabledAttr().Set(command.enabled)
        self.part_collision_state[command.part_id] = command.enabled

    def validate_visual(self, command):
        """Preflight one command before the scene manager applies its command batch."""
        fields = _normalize_visual(command, self._visual_parts)
        prepared = getattr(self, "_prepared_visuals", None)
        if prepared is not None:
            key = id(command)
            # The scene manager's preflight/apply API passes the original command both times.
            # Use identity, not hashing or equality (mesh commands may contain ndarrays).
            # Discard abandoned preflights, including commands from a rejected batch.
            prepared[key] = (ref(command, lambda _: prepared.pop(key, None)), fields)

    def apply_visual(self, command):
        self._apply_visual_fields(command, _normalize_visual(command, self._visual_parts))

    def _apply_validated_visual(self, command):
        pending = self._prepared_visuals.pop(id(command), None)
        fields = (
            pending[1]
            if pending is not None and pending[0]() is command
            else _normalize_visual(command, self._visual_parts)
        )
        self._apply_visual_fields(command, fields)

    def _deferred_visual_meta(self, part_id):
        """Cache the stage's shader and geometry capabilities per part."""
        meta = self._part_visual_meta.get(part_id)
        if meta is None:
            from pxr import Usd, UsdGeom, UsdShade

            stage = self.sim.stage
            path = self.prim_path + ("/" + part_id if part_id else "")
            prim = stage.GetPrimAtPath(path)
            shader_inputs = set()
            for item in Usd.PrimRange(prim):
                if item.IsA(UsdShade.Shader):
                    sh = UsdShade.Shader(item)
                    for attr in ("diffuseColor", "opacity", "emissiveColor", "roughness"):
                        if sh.GetInput(attr):
                            shader_inputs.add(attr)
            geom_prim = stage.GetPrimAtPath(path + "/geometry")
            geom_mesh = (
                UsdGeom.Mesh(geom_prim) if geom_prim and geom_prim.IsA(UsdGeom.Mesh) else None
            )
            pts_mesh = UsdGeom.Mesh(prim) if prim and prim.IsA(UsdGeom.Mesh) else geom_mesh
            pts_count = len(pts_mesh.GetPointsAttr().Get() or ()) if pts_mesh else None
            geom_count = len(geom_mesh.GetPointsAttr().Get() or ()) if geom_mesh else None
            has_vertex_color = False
            if geom_mesh:
                disp_col = UsdGeom.PrimvarsAPI(geom_mesh).GetPrimvar("displayColor")
                has_vertex_color = bool(
                    disp_col and disp_col.GetInterpolation() == UsdGeom.Tokens.vertex
                )
            meta = {
                "shader_inputs": frozenset(shader_inputs),
                "pts_count": pts_count,
                "geom_count": geom_count,
                "has_vertex_color": has_vertex_color,
                "material_styles": {},
            }
            self._part_visual_meta[part_id] = meta
        return meta

    def _validate_deferred_visual_meta(self, command):
        # SceneManager also calls this with an empty command to prewarm stage metadata.
        self._check_deferred_visual(command, _visual_fields(command))

    def _check_deferred_visual(self, command, fields):
        part_id = command.part_id
        meta = self._deferred_visual_meta(part_id)
        if command.material_mode is not None:
            if command.material_mode == "original":
                return
            flt_key = tuple(command.material_filters or ())
            style_info = meta["material_styles"].get(flt_key)
            if style_info is None:
                from pxr import Usd, UsdGeom, UsdShade

                stage = self.sim.stage
                path = self.prim_path + ("/" + part_id if part_id else "")
                root = stage.GetPrimAtPath(path)
                has_opaque = False
                all_have_mesh = True
                for prim in Usd.PrimRange(root):
                    if not (prim.IsA(UsdGeom.Mesh) or prim.IsA(UsdGeom.Subset)):
                        continue
                    prim_path = str(prim.GetPath())
                    if flt_key and not any(tok in prim_path for tok in flt_key):
                        continue
                    if (
                        prim.IsA(UsdGeom.Mesh)
                        and UsdGeom.Imageable(prim).ComputeVisibility() == "invisible"
                    ):
                        continue
                    material, _ = UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial()
                    if not material:
                        continue
                    shader = material.ComputeSurfaceSource()[0]
                    if not shader or shader.GetIdAttr().Get() != "UsdPreviewSurface":
                        continue
                    opacity = shader.GetInput("opacity")
                    if opacity and opacity.Get() is not None and opacity.Get() < 0.95:
                        continue
                    has_opaque = True
                    mesh = prim if prim.IsA(UsdGeom.Mesh) else prim.GetParent()
                    while mesh and not mesh.IsA(UsdGeom.Mesh):
                        mesh = mesh.GetParent()
                    if not mesh:
                        all_have_mesh = False
                style_info = (has_opaque, all_have_mesh)
                meta["material_styles"][flt_key] = style_info
            if not style_info[0]:
                raise ValueError(
                    "No opaque PreviewSurface material selected for " + command.entity_id
                )
            if command.material_mode == "texture" and not style_info[1]:
                raise ValueError("Pattern requires mesh UVs")
            return

        for field, shader_input in (
            ("color", "diffuseColor"),
            ("opacity", "opacity"),
            ("emissive_color", "emissiveColor"),
            ("roughness", "roughness"),
        ):
            if field in fields and shader_input not in meta["shader_inputs"]:
                if field == "roughness":
                    raise ValueError("visual roughness requires an authored material input")
                raise ValueError("visual color requires an authored PreviewSurface material")
        for field, count, message in (
            (
                "mesh_points",
                "pts_count",
                "visual mesh update must preserve the declared vertex count",
            ),
            ("mesh_uvs", "geom_count", "visual UV update must match the declared vertices"),
            (
                "mesh_colors",
                "geom_count",
                "visual mesh colors must match the declared vertex count",
            ),
        ):
            if field in fields and len(fields[field]) != meta[count]:
                raise ValueError(message)
        if "mesh_colors" in fields and not meta["has_vertex_color"]:
            raise ValueError("visual mesh colors require authored vertex displayColor")

    def _apply_visual_fields(self, command, fields):
        self._ensure_visual_stage()
        part_id = command.part_id
        previous = self.visual_state.get(part_id, {})
        colors = fields.get("mesh_colors")
        prev_colors = self.visual_inputs.get((part_id, "mesh_colors"))
        colors_changed = colors is not None and (
            prev_colors is None or not np.array_equal(colors, prev_colors)
        )
        if command.material_mode is not None:
            changed = tuple(fields)
        else:
            changed = tuple(
                field
                for field, value in fields.items()
                if (
                    colors_changed
                    if field == "mesh_colors"
                    else not _visual_value_equal(value, previous.get(field))
                )
            )
            if not changed and part_id in self.visual_state:
                return
        if self.defer_visual_usd:
            self._check_deferred_visual(command, fields)
            updated = {**previous, **fields}
        else:
            updated = None

        if colors is not None:
            if colors_changed:
                # The asynchronous renderer can borrow this immutable color payload.
                colors = np.array(colors, dtype=np.float32, order="C", copy=True)
                colors.flags.writeable = False
            else:
                colors = prev_colors
        if self.defer_visual_usd:
            if colors is not None:
                if colors_changed:
                    self.visual_inputs[(part_id, "mesh_colors")] = colors
                del updated["mesh_colors"]
                updated["mesh_color_count"] = len(colors)
        else:
            # Only replace the raw fields that were normalized for USD authoring.
            replacements = {
                field: value
                for field, value in fields.items()
                if value is not getattr(command, field)
            }
            if colors is not None:
                replacements["mesh_colors"] = colors
            if replacements:
                command = replace(command, **replacements)
            updated = self.update_visual(
                self.sim.stage,
                self.prim_path,
                command,
                self.visual_inputs,
                previous,
                xform_ops=self._visual_xform_ops,
            )
        self.visual_state[part_id] = updated
        self._cached_state_pair = None
        self._cached_dyn_pair = None
        if changed:
            self._visual_revision += 1
            rev = self._visual_revision
            self._part_visual_revisions[part_id] = rev
            self._part_field_revisions.setdefault(part_id, {}).update(dict.fromkeys(changed, rev))

    @staticmethod
    def update_visual(stage, root_path, command, visual_inputs, previous, *, xform_ops=None):
        """Apply a validated appearance command to physics or its visual replica."""
        from pxr import Gf, Usd, UsdGeom, UsdShade

        if command.material_mode is not None:
            ObjectVisuals.apply_material_style(
                stage,
                root_path + ("/" + command.part_id if command.part_id else ""),
                command,
                visual_inputs,
            )
            return {
                **previous,
                "material_mode": command.material_mode,
                "texture_path": command.texture_path,
                "material_filters": command.material_filters,
                "color": command.color,
            }

        if (
            xform_ops is None
            and command.mesh_points is None
            and command.color is None
            and command.scale is None
            and command.opacity is None
            and command.emissive_color is None
            and command.mesh_uvs is None
            and command.mesh_colors is None
            and command.roughness is None
        ):
            fpw = visual_inputs.get((command.part_id, "_fast_pose_w"))
            if fpw is not None:
                wt_t, wt_o = fpw
                tr = command.translation
                ow = command.orientation_wxyz
                if (tr is None or wt_t is not None) and (ow is None or wt_o is not None):
                    out_st = dict(previous)
                    if tr is not None and tr != previous.get("translation"):
                        wt_t[1](wt_t[2](*tr))
                        out_st["translation"] = tr
                    if ow is not None and ow != previous.get("orientation_wxyz"):
                        wt_o[1](wt_o[3](ow[0], wt_o[2](ow[1], ow[2], ow[3])))
                        out_st["orientation_wxyz"] = ow
                    return out_st

        updates = {
            key: getattr(command, key)
            for key in (
                "color",
                "scale",
                "translation",
                "opacity",
                "orientation_wxyz",
                "emissive_color",
                "mesh_points",
                "mesh_uvs",
                "roughness",
            )
            if getattr(command, key) is not None
        }
        colors_unchanged = command.mesh_colors is None or np.array_equal(
            command.mesh_colors, visual_inputs.get((command.part_id, "mesh_colors"))
        )
        if (
            updates
            and colors_unchanged
            and all(_visual_value_equal(value, previous.get(key)) for key, value in updates.items())
        ):
            return {**previous, **updates}
        path = root_path + ("/" + command.part_id if command.part_id else "")
        prim_cache = visual_inputs.setdefault(("part_prims", ""), {})
        prim = prim_cache.get(command.part_id)
        if prim is None:
            prim = stage.GetPrimAtPath(path)
            prim_cache[command.part_id] = prim
        for attribute, field, authored in (
            ("diffuseColor", "color", command.color),
            ("opacity", "opacity", command.opacity),
            ("emissiveColor", "emissive_color", command.emissive_color),
        ):
            if authored is None or authored == previous.get(field):
                continue
            key = (command.part_id, attribute)
            if key not in visual_inputs:
                inputs = [
                    UsdShade.Shader(p).GetInput(attribute)
                    for p in Usd.PrimRange(prim)
                    if p.IsA(UsdShade.Shader)
                ]
                inputs = [i for i in inputs if i]
                if not inputs:
                    raise ValueError("visual color requires an authored PreviewSurface material")
                visual_inputs[key] = inputs
            for value in visual_inputs[key]:
                remember_property = ObjectVisuals._remember_visual_property
                connection = value.GetConnectedSource() if attribute == "diffuseColor" else None
                if connection:
                    texture = UsdShade.Shader(connection[0].GetPrim())
                    base = _texture_color(texture.GetPrim(), "colorBase")
                    if base is not None:
                        darkening = tuple(
                            -min(0.7 * authored[i], max(0, base[i] - authored[i])) for i in range(3)
                        )
                        remember_property(stage, visual_inputs, texture.GetPrim(), "inputs:scale")
                        remember_property(stage, visual_inputs, texture.GetPrim(), "inputs:bias")
                        texture.GetInput("scale").Set(Gf.Vec4f(*darkening, 1))
                        texture.GetInput("bias").Set(Gf.Vec4f(*authored, 0))
                        continue
                    reference = _texture_color(texture.GetPrim(), "colorReference")
                    if reference is not None:
                        remember_property(stage, visual_inputs, texture.GetPrim(), "inputs:scale")
                        texture.GetInput("scale").Set(
                            Gf.Vec4f(*(authored[i] / reference[i] for i in range(3)), 1)
                        )
                        continue
                remember_property(stage, visual_inputs, value.GetPrim(), value.GetAttr().GetName())
                value.Set(float(authored) if attribute == "opacity" else Gf.Vec3f(*authored))
            if attribute == "opacity":
                # RTX can retain reflections from a zero-opacity material.
                # Hide its imageable prim as well so stopped streams disappear.
                prev_opacity = previous.get("opacity")
                if prev_opacity is None or (authored == 0) != (prev_opacity == 0):
                    ObjectVisuals._remember_visual_property(
                        stage, visual_inputs, prim, "visibility"
                    )
                    UsdGeom.Imageable(prim).CreateVisibilityAttr().Set(
                        UsdGeom.Tokens.invisible if authored == 0 else UsdGeom.Tokens.inherited
                    )
        if any(
            value is not None
            for value in (
                command.scale,
                command.translation,
                command.orientation_wxyz,
                command.mesh_points,
                command.mesh_uvs,
            )
        ):
            cache = (
                visual_inputs.setdefault(("xform_ops", ""), {}) if xform_ops is None else xform_ops
            )
            if command.part_id not in cache:
                ops = {}
                for op in UsdGeom.Xformable(prim).GetOrderedXformOps():
                    ops.setdefault(op.GetOpType(), op)
                cache[command.part_id] = ops
            ops = cache[command.part_id]
            for kind, name, values in (
                (UsdGeom.XformOp.TypeScale, "scale", command.scale),
                (UsdGeom.XformOp.TypeTranslate, "translation", command.translation),
                (UsdGeom.XformOp.TypeOrient, "orientation_wxyz", command.orientation_wxyz),
            ):
                if values is None:
                    continue
                if values == previous.get(name):
                    continue
                op = ops.get(kind)
                if op is None:
                    ObjectVisuals._remember_visual_property(
                        stage, visual_inputs, prim, "xformOpOrder"
                    )
                    attr_name = {
                        "scale": "xformOp:scale",
                        "translation": "xformOp:translate",
                        "orientation_wxyz": "xformOp:orient",
                    }[name]
                    ObjectVisuals._remember_visual_property(stage, visual_inputs, prim, attr_name)
                    xform = UsdGeom.Xformable(prim)
                    op = {
                        "scale": xform.AddScaleOp,
                        "translation": xform.AddTranslateOp,
                        "orientation_wxyz": xform.AddOrientOp,
                    }[name]()
                    ops[kind] = op
                # Bound writers and precision remain valid until this object's cache is reset.
                writer_key = (kind, "value_writer")
                writer = ops.get(writer_key)
                if writer is None:
                    double = op.GetPrecision() == UsdGeom.XformOp.PrecisionDouble
                    writer = (
                        op.GetAttr().GetName(),
                        op.Set,
                        Gf.Vec3d if double else Gf.Vec3f,
                        Gf.Quatd if double else Gf.Quatf,
                    )
                    ops[writer_key] = writer
                attribute_name, write, vector, quaternion = writer
                ObjectVisuals._remember_visual_property(stage, visual_inputs, prim, attribute_name)
                if name == "orientation_wxyz":
                    write(quaternion(values[0], vector(*values[1:])))
                else:
                    write(vector(*values))
            if xform_ops is None:
                wt_t = ops.get((UsdGeom.XformOp.TypeTranslate, "value_writer"))
                wt_o = ops.get((UsdGeom.XformOp.TypeOrient, "value_writer"))
                if wt_t is not None or wt_o is not None:
                    visual_inputs[(command.part_id, "_fast_pose_w")] = (wt_t, wt_o)
        if command.mesh_points is not None and not _visual_value_equal(
            command.mesh_points, previous.get("mesh_points")
        ):
            # Imported parts can themselves be Mesh prims; compound parts use
            # their original /geometry child. Preserve both asset interfaces.
            from pxr import Vt

            mp_key = (command.part_id, "mesh_points_info")
            mp_info = visual_inputs.get(mp_key)
            if mp_info is None:
                mesh = UsdGeom.Mesh(
                    prim if prim.IsA(UsdGeom.Mesh) else stage.GetPrimAtPath(path + "/geometry")
                )
                declared_pts = len(mesh.GetPointsAttr().Get()) if mesh else -1
                if not mesh or declared_pts != len(command.mesh_points):
                    raise ValueError("visual mesh update must preserve the declared vertex count")
                ObjectVisuals._remember_visual_property(
                    stage, visual_inputs, mesh.GetPrim(), "points"
                )
                ObjectVisuals._remember_visual_property(
                    stage, visual_inputs, mesh.GetPrim(), "extent"
                )
                existing_n = mesh.GetNormalsAttr().Get()
                if not existing_n or len(existing_n) == 0:
                    # Author explicit vertex normals on normal-less deformable meshes so omni.hydra
                    # never enters its smooth-normal fallback buffer allocator on repeated point updates.
                    ObjectVisuals._remember_visual_property(
                        stage, visual_inputs, mesh.GetPrim(), "normals"
                    )
                    mesh.SetNormalsInterpolation(UsdGeom.Tokens.vertex)
                    src_pts = np.asarray(mesh.GetPointsAttr().Get(), dtype=np.float32)
                    rad = np.linalg.norm(src_pts[:, :2], axis=1, keepdims=True)
                    n_arr = np.zeros_like(src_pts)
                    mask = rad[:, 0] > 1e-6
                    n_arr[mask, :2] = src_pts[mask, :2] / rad[mask]
                    n_arr[~mask, 2] = 1.0
                    cached_normals = Vt.Vec3fArray.FromNumpy(n_arr)
                    mesh.GetNormalsAttr().Set(cached_normals)
                else:
                    cached_normals = existing_n
                mp_info = (mesh, declared_pts, cached_normals)
                visual_inputs[mp_key] = mp_info
            else:
                mesh, declared_pts, cached_normals = mp_info
                if declared_pts != len(command.mesh_points):
                    raise ValueError("visual mesh update must preserve the declared vertex count")

            points = Vt.Vec3fArray.FromNumpy(np.asarray(command.mesh_points, dtype=np.float32))
            mesh.GetPointsAttr().Set(points)
            mesh.GetExtentAttr().Set(UsdGeom.PointBased.ComputeExtent(points))
        if command.mesh_uvs is not None and not _visual_value_equal(
            command.mesh_uvs, previous.get("mesh_uvs")
        ):
            from pxr import Sdf

            mesh = UsdGeom.Mesh(stage.GetPrimAtPath(path + "/geometry"))
            if not mesh or len(mesh.GetPointsAttr().Get()) != len(command.mesh_uvs):
                raise ValueError("visual UV update must match the declared vertices")
            ObjectVisuals._remember_visual_property(
                stage, visual_inputs, mesh.GetPrim(), "primvars:st"
            )
            uv = UsdGeom.PrimvarsAPI(mesh).GetPrimvar("st")
            if not uv:
                uv = UsdGeom.PrimvarsAPI(mesh).CreatePrimvar(
                    "st", Sdf.ValueTypeNames.TexCoord2fArray, "vertex"
                )
            uv.SetInterpolation("vertex")
            uv.Set([Gf.Vec2f(*p) for p in command.mesh_uvs])
        if command.mesh_colors is not None:
            key = (command.part_id, "mesh_colors")
            mc_key = (command.part_id, "mesh_colors_info")
            mc_info = visual_inputs.get(mc_key)
            if mc_info is None:
                mesh = UsdGeom.Mesh(stage.GetPrimAtPath(path + "/geometry"))
                declared_cnt = len(mesh.GetPointsAttr().Get()) if mesh else -1
                if not mesh or declared_cnt != len(command.mesh_colors):
                    raise ValueError("visual mesh colors must match the declared vertex count")
                colors = UsdGeom.PrimvarsAPI(mesh).GetPrimvar("displayColor")
                if not colors or colors.GetInterpolation() != UsdGeom.Tokens.vertex:
                    raise ValueError("visual mesh colors require authored vertex displayColor")
                ObjectVisuals._remember_visual_property(
                    stage, visual_inputs, mesh.GetPrim(), "primvars:displayColor"
                )
                mc_info = (colors, declared_cnt)
                visual_inputs[mc_key] = mc_info
            else:
                colors, declared_cnt = mc_info
                if declared_cnt != len(command.mesh_colors):
                    raise ValueError("visual mesh colors must match the declared vertex count")
            if not colors_unchanged:
                from pxr import Vt

                colors.Set(
                    Vt.Vec3fArray.FromNumpy(np.asarray(command.mesh_colors, dtype=np.float32))
                )
                visual_inputs[key] = command.mesh_colors
            # Keep recorded physical state compact; full colors remain in the USD.
            previous = {**previous, "mesh_color_count": len(command.mesh_colors)}
        if command.roughness is not None and command.roughness != previous.get("roughness"):
            found = False
            for item in Usd.PrimRange(prim):
                if item.IsA(UsdShade.Shader):
                    value = UsdShade.Shader(item).GetInput("roughness")
                    if value:
                        ObjectVisuals._remember_visual_property(
                            stage, visual_inputs, item, value.GetAttr().GetName()
                        )
                        value.Set(float(command.roughness))
                        found = True
            if not found:
                raise ValueError("visual roughness requires an authored material input")
        return {**previous, **updates}

    @staticmethod
    def apply_material_style(stage, root_path, command, visual_inputs):
        from pxr import Gf, Sdf, Usd, UsdGeom, UsdShade

        cache_key = ("material_bindings", command.part_id)
        records = visual_inputs.get(cache_key)
        if command.material_mode == "original":
            for prim, original, *_ in records or ():
                UsdShade.MaterialBindingAPI.Apply(prim).Bind(original)
            return
        if records is None:
            records = []
            root = stage.GetPrimAtPath(root_path)
            for prim in Usd.PrimRange(root):
                if not (prim.IsA(UsdGeom.Mesh) or prim.IsA(UsdGeom.Subset)):
                    continue
                path = str(prim.GetPath())
                if command.material_filters and not any(
                    token in path for token in command.material_filters
                ):
                    continue
                if (
                    prim.IsA(UsdGeom.Mesh)
                    and UsdGeom.Imageable(prim).ComputeVisibility() == "invisible"
                ):
                    continue
                material, _ = UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial()
                if not material:
                    continue
                source = material.GetPath()
                target = Sdf.Path(
                    root_path.rsplit("/", 1)[0]
                    + "/InstanceAppearance/"
                    + root_path.rsplit("/", 1)[-1]
                    + "/m"
                    + str(len(records))
                )
                ObjectVisuals._remember_visual_prim(stage, visual_inputs, target.GetParentPath())
                clone = UsdShade.Material.Define(stage, target)
                clone.GetPrim().GetReferences().AddInternalReference(source)
                shader = clone.ComputeSurfaceSource()[0]
                if not shader or shader.GetIdAttr().Get() != "UsdPreviewSurface":
                    continue
                opacity = shader.GetInput("opacity")
                if opacity and opacity.Get() is not None and opacity.Get() < 0.95:
                    continue
                diffuse = shader.GetInput("diffuseColor")
                ObjectVisuals._remember_visual_metadata(stage, visual_inputs, prim, "apiSchemas")
                ObjectVisuals._remember_visual_property(
                    stage, visual_inputs, prim, "material:binding"
                )
                records.append((prim, material, clone, shader, diffuse.GetConnectedSource()))
            if not records:
                raise ValueError(
                    "No opaque PreviewSurface material selected for " + command.entity_id
                )
            visual_inputs[cache_key] = records

        color = command.color
        style = command.material_mode
        for prim, original, clone, shader, source in records:
            UsdShade.MaterialBindingAPI.Apply(prim).Bind(
                clone, UsdShade.Tokens.strongerThanDescendants
            )
            diffuse = shader.GetInput("diffuseColor")
            diffuse.DisconnectSource()
            if style == "source":
                if source:
                    diffuse.ConnectToSource(source[0], source[1])
                    texture = UsdShade.Shader(source[0].GetPrim())
                    if texture.GetIdAttr().Get() == "UsdUVTexture":
                        ObjectVisuals._remember_visual_property(
                            stage, visual_inputs, texture.GetPrim(), "inputs:scale"
                        )
                        texture.CreateInput("scale", Sdf.ValueTypeNames.Float4).Set(
                            Gf.Vec4f(*color, 1)
                        )
                else:
                    diffuse.Set(Gf.Vec3f(*color))
                continue
            if style == "solid":
                diffuse.Set(Gf.Vec3f(*color))
                continue
            mesh = prim if prim.IsA(UsdGeom.Mesh) else prim.GetParent()
            while mesh and not mesh.IsA(UsdGeom.Mesh):
                mesh = mesh.GetParent()
            if not mesh:
                raise ValueError("Pattern requires mesh UVs")
            api = UsdGeom.PrimvarsAPI(mesh)
            uv = api.GetPrimvar("st")
            if not uv or not uv.HasAuthoredValue():
                ObjectVisuals._remember_visual_property(stage, visual_inputs, mesh, "primvars:st")
                points = UsdGeom.Mesh(mesh).GetPointsAttr().Get()
                lower = [min(p[i] for p in points) for i in (0, 2)]
                extent = [max(p[i] for p in points) - lower[k] for k, i in enumerate((0, 2))]
                uv = api.CreatePrimvar(
                    "st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.vertex
                )
                uv.Set(
                    [
                        Gf.Vec2f(
                            (p[0] - lower[0]) / max(extent[0], 1e-6),
                            (p[2] - lower[1]) / max(extent[1], 1e-6),
                        )
                        for p in points
                    ]
                )
            reader = UsdShade.Shader.Define(stage, clone.GetPath().AppendChild("VariationUV"))
            reader.CreateIdAttr("UsdPrimvarReader_float2")
            reader.CreateInput("varname", Sdf.ValueTypeNames.Token).Set("st")
            reader.CreateOutput("result", Sdf.ValueTypeNames.Float2)
            texture = UsdShade.Shader.Define(stage, clone.GetPath().AppendChild("VariationTexture"))
            texture.CreateIdAttr("UsdUVTexture")
            texture.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(
                Sdf.AssetPath(command.texture_path)
            )
            texture.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(
                reader.ConnectableAPI(), "result"
            )
            for name in ("wrapS", "wrapT"):
                texture.CreateInput(name, Sdf.ValueTypeNames.Token).Set("repeat")
            texture.CreateInput("sourceColorSpace", Sdf.ValueTypeNames.Token).Set("sRGB")
            texture.CreateOutput("rgb", Sdf.ValueTypeNames.Float3)
            diffuse.ConnectToSource(texture.ConnectableAPI(), "rgb")
