"""Scene lighting, background selection, and reversible surface appearance edits."""

import json
import math
from functools import lru_cache
from pathlib import Path
from random import Random

from omegaconf import OmegaConf


def sample_background(rendering, *, rng=None):
    """Choose an HDR from the background directory, with a fixed configured intensity."""
    settings = rendering.get("background") or {}
    texture = Path(rendering["hdr"])
    if settings.get("texture"):
        texture = Path(settings["texture"])
    elif settings.get("random", False):
        directory = Path(settings["directory"])
        choices = sorted(
            path
            for path in directory.rglob("*")
            if path.is_file() and path.suffix.lower() == ".hdr"
        )
        if choices:
            texture = rng.choice(choices)
    intensity = float(settings.get("intensity", 1000))
    if not math.isfinite(intensity) or intensity < 0:
        raise ValueError("background intensity must be finite and nonnegative")
    return {"texture": str(texture.resolve()), "intensity": intensity}


def background_report(stage):
    from pxr import UsdLux

    light = UsdLux.DomeLight.Get(stage, "/World/EnvironmentLight")
    return {
        "mode": "hdr",
        "type": "UsdLux.DomeLight",
        "scope": "shared",
        "prim_path": "/World/EnvironmentLight",
        "texture": light.GetTextureFileAttr().Get().path,
        "intensity": light.GetIntensityAttr().Get(),
    }


def configure_background(stage, rendering):
    """Apply one shared DomeLight; surface randomization never changes this light."""
    from pxr import Gf, Sdf, UsdGeom, UsdLux

    settings = sample_background(rendering)
    light = UsdLux.DomeLight.Define(stage, "/World/EnvironmentLight")
    light.GetPrim().SetActive(True)
    light.CreateTextureFileAttr(Sdf.AssetPath(settings["texture"]))
    light.CreateIntensityAttr(settings["intensity"])
    UsdGeom.Xformable(light).MakeMatrixXform().Set(Gf.Matrix4d(1))
    links = UsdLux.LightAPI(light.GetPrim()).GetLightLinkCollectionAPI()
    links.CreateIncludeRootAttr(True)
    links.CreateIncludesRel().ClearTargets(True)
    links.CreateExcludesRel().ClearTargets(True)
    return background_report(stage)


def configure_lighting(
    stage,
    *,
    hdr_path,
    intensity_scale=1.0,
    fill_lights=(),
    light_scales=None,
    namespace=None,
    background=None,
):
    """Set the shared HDR and each environment's own fill lights."""
    from pxr import Gf, Sdf, UsdGeom, UsdLux

    if not math.isfinite(intensity_scale) or intensity_scale <= 0:
        raise ValueError("intensity_scale must be positive and finite")
    fill_scales = [1.0] * len(fill_lights)
    if light_scales is not None:
        fill_scales = list(light_scales["fill"])
        if len(fill_scales) != len(fill_lights) or any(
            not math.isfinite(v) or v <= 0 for v in fill_scales
        ):
            raise ValueError("per-light scales require positive finite values for all lights")
    for prim in list(stage.Traverse()):
        if (
            str(prim.GetPath()) != "/World/EnvironmentLight"
            and UsdLux.LightAPI(prim)
            and (namespace is None or prim.GetPath().HasPrefix(namespace))
        ):
            prim.SetActive(False)
    if namespace is None or not UsdLux.DomeLight.Get(stage, "/World/EnvironmentLight"):
        configure_background(stage, {"hdr": hdr_path, "background": background or {}})
    report = background_report(stage)
    root = namespace or "/World"
    lights = []
    if fill_lights:
        report["fill_lights"] = []
    for index, fill_light in enumerate(fill_lights):
        rect = UsdLux.RectLight.Define(stage, f"{root}/FillLight{index}")
        rect.GetPrim().SetActive(True)
        lights.append(rect.GetPrim())
        rect.GetIntensityAttr().Set(fill_light["intensity"] * intensity_scale * fill_scales[index])
        rect.GetExposureAttr().Set(fill_light["exposure"])
        rect.GetWidthAttr().Set(fill_light["width_m"])
        rect.GetHeightAttr().Set(fill_light["height_m"])
        q = fill_light["orientation_wxyz"]
        pose = Gf.Matrix4d().SetRotate(Gf.Quatd(q[0], Gf.Vec3d(*q[1:])))
        position = list(fill_light["position_m"])
        pose.SetTranslateOnly(Gf.Vec3d(*position))
        UsdGeom.Xformable(rect).MakeMatrixXform().Set(pose)
        report["fill_lights"].append(
            {
                "type": "UsdLux.RectLight",
                "intensity": rect.GetIntensityAttr().Get(),
                "exposure": rect.GetExposureAttr().Get(),
                "width_m": rect.GetWidthAttr().Get(),
                "height_m": rect.GetHeightAttr().Get(),
                "position_m": position,
                "orientation_wxyz": list(q),
            }
        )
    if namespace is not None:
        for prim in lights:
            links = UsdLux.LightAPI(prim).GetLightLinkCollectionAPI()
            links.CreateIncludeRootAttr(False)
            links.CreateIncludesRel().SetTargets([Sdf.Path(namespace)])
    return report


@lru_cache(maxsize=8)
def _read_material_candidates(path, modified_ns, size):
    """Reuse material candidates until their file timestamp or size changes."""
    catalog = json.loads(path.read_text(encoding="utf-8"))
    return (path.parent / catalog["resource_root"]).resolve(), catalog


def load_material_candidates(settings):
    """Read candidate pools and MDL bindings without scanning their resource files."""
    path = Path(settings["candidates"]).absolute()
    stat = path.stat()
    return _read_material_candidates(path, stat.st_mtime_ns, stat.st_size)


def sample_appearance(settings, seed, *, rng):
    """Sample surfaces in order, optionally using an independent seeded generator."""
    if not settings or not settings.get("enabled"):
        return {"enabled": False}
    if settings.get("independent_rng", False):
        rng = Random(f"{seed}:appearance")
    root, catalog = load_material_candidates(settings)
    selected = {
        role: rng.choice(catalog["pools"][role])
        for role in settings.get("surfaces", ("table", "wall", "floor"))
    }
    # Separate seeded draws keep unrelated surface choices stable when a pool is restricted.
    for role, candidates in (settings.get("pools") or {}).items():
        if role not in selected:
            continue
        if not candidates or any(item not in catalog["pools"][role] for item in candidates):
            raise ValueError(f"Invalid appearance pool for surface: {role}")
        selected[role] = Random(f"{seed}:{role}").choice(list(candidates))
    # keep_native still consumes the shared draw, then leaves that surface untouched.
    for role in list(settings.get("keep_native") or []):
        selected.pop(role, None)
    result = {"enabled": True, "seed": seed, "surfaces": selected}
    return result


class _AppearanceEdits:
    """Restore the edit target's opinions without authoring over inherited values."""

    def __init__(self, stage):
        from pxr import Sdf

        self._sdf = Sdf
        self.stage = stage
        self.edit_target = stage.GetEditTarget()
        self.layer = self.edit_target.GetLayer()
        self.saved = self._sdf.Layer.CreateAnonymous("original-appearance.usda")
        self.properties = {}
        self.prim_fields = {}
        self.prims = {}
        self.new_ancestors = set()

    def _path(self, path):
        return self.edit_target.MapToSpecPath(self._sdf.Path(path))

    def _remember_parents(self, path):
        for parent in path.GetPrimPath().GetPrefixes():
            if parent != self._sdf.Path.absoluteRootPath and not self.layer.GetPrimAtPath(parent):
                self.new_ancestors.add(parent)

    def capture_properties(self, prim, names):
        for name in names:
            path = self._path(prim.GetPath().AppendProperty(name))
            if path in self.properties:
                continue
            self._remember_parents(path)
            present = self.layer.GetPropertyAtPath(path) is not None
            self.properties[path] = present
            if present:
                self._sdf.CreatePrimInLayer(self.saved, path.GetPrimPath())
                if not self._sdf.CopySpec(self.layer, path, self.saved, path):
                    raise RuntimeError(f"Could not copy appearance opinion: {path}")

    def capture_fields(self, prim, names=("apiSchemas",)):
        path = self._path(prim.GetPath())
        self._remember_parents(path)
        spec = self.layer.GetPrimAtPath(path)
        for name in names:
            key = (path, name)
            if key not in self.prim_fields:
                present = bool(spec and spec.HasInfo(name))
                self.prim_fields[key] = (present, spec.GetInfo(name) if present else None)

    def capture_prim(self, path):
        path = self._path(path)
        if path in self.prims:
            return
        self._remember_parents(path)
        present = self.layer.GetPrimAtPath(path) is not None
        self.prims[path] = present
        if present:
            self._sdf.CreatePrimInLayer(self.saved, path.GetParentPath())
            if not self._sdf.CopySpec(self.layer, path, self.saved, path):
                raise RuntimeError(f"Could not copy appearance opinion: {path}")

    def _remove(self, path):
        if self.layer.GetObjectAtPath(path):
            edit = self._sdf.BatchNamespaceEdit()
            edit.Add(path, self._sdf.Path.emptyPath)
            if not self.layer.Apply(edit):
                raise RuntimeError(f"Could not remove appearance opinion: {path}")

    def restore(self):
        with self._sdf.ChangeBlock():
            for path, present in self.properties.items():
                self._remove(path)
                if present:
                    self._sdf.CreatePrimInLayer(self.layer, path.GetPrimPath())
                    if not self._sdf.CopySpec(self.saved, path, self.layer, path):
                        raise RuntimeError(f"Could not copy appearance opinion: {path}")
            for (path, name), (present, value) in self.prim_fields.items():
                spec = self.layer.GetPrimAtPath(path)
                if present:
                    if spec is None:
                        spec = self._sdf.CreatePrimInLayer(self.layer, path)
                    spec.SetInfo(name, value)
                elif spec and spec.HasInfo(name):
                    spec.ClearInfo(name)
            for path, present in sorted(
                self.prims.items(), key=lambda item: -item[0].pathElementCount
            ):
                self._remove(path)
                if present:
                    self._sdf.CreatePrimInLayer(self.layer, path.GetParentPath())
                    if not self._sdf.CopySpec(self.saved, path, self.layer, path):
                        raise RuntimeError(f"Could not copy appearance opinion: {path}")
            for path in sorted(self.new_ancestors, key=lambda p: -p.pathElementCount):
                spec = self.layer.GetPrimAtPath(path)
                if spec:
                    self.layer.ScheduleRemoveIfInert(spec)


def _metric_box_uv(prim, *, repeat_m=1.0):
    """Return face-varying UVs with one repeat per repeat_m for a box-like mesh.

    Projection follows the mesh's local axes and honours inherited axis scale.
    It does not modify geometry or stage state. Adjacent principal faces use
    separate box-projection charts; curved bevels can retain chart seams.
    """
    import numpy as np
    from pxr import Gf, UsdGeom, Vt

    if not np.isfinite(repeat_m) or repeat_m <= 0:
        raise ValueError("Texture repeat must be a finite positive length")
    mesh = UsdGeom.Mesh(prim)
    points = np.asarray(mesh.GetPointsAttr().Get(), dtype=np.float64)
    counts = np.asarray(mesh.GetFaceVertexCountsAttr().Get(), dtype=np.int64)
    indices = np.asarray(mesh.GetFaceVertexIndicesAttr().Get(), dtype=np.int64)
    if np.any(counts < 3):
        raise ValueError("Box UV projection requires polygon faces")
    transform = UsdGeom.XformCache().GetLocalToWorldTransform(prim)
    scale = np.abs(np.asarray(Gf.Transform(transform).GetScale()))
    metric = points * scale
    corners = metric[indices]
    starts = np.r_[0, np.cumsum(counts)[:-1]]
    normals = np.cross(corners[starts + 1] - corners[starts], corners[starts + 2] - corners[starts])
    axes = np.argmax(np.abs(normals), axis=1)
    uv = np.empty((len(indices), 2), dtype=np.float64)
    # Project X-normal faces to Y/Z, Y-normal faces to X/Z, Z-normal to X/Y.
    for normal_axis, texture_axes in enumerate(((1, 2), (0, 2), (0, 1))):
        selected = np.repeat(axes == normal_axis, counts)
        uv[selected] = corners[selected][:, texture_axes]
    uv /= repeat_m
    return Vt.Vec2fArray.FromNumpy(uv.astype(np.float32))


def _use_surface_uv(shader):
    """Use prepared surface UVs for MDL materials exposing OmniUber's UV mode."""
    from pxr import Sdf

    node = shader.GetShaderNodeForSourceType("mdl")
    if not node:
        return ()
    changed = []
    # Isaac Sim's OmniSdr retains the legacy input-name API.
    names = getattr(node, "GetInputNames", None) or node.GetShaderInputNames
    for name in names():
        if name.startswith("uvs_mode_") and name[len("uvs_mode_") :].isdigit():
            parameter = node.GetShaderInput(name)
            sdf_type = parameter.GetTypeAsSdfType()
            value_type = sdf_type.GetSdfType() if hasattr(sdf_type, "GetSdfType") else sdf_type[0]
            if value_type != Sdf.ValueTypeNames.Int:
                raise TypeError(f"Unsupported MDL UV selector: {name}")
            # OmniUber_Automotive.uvs_mode.texture_coord_0.
            shader.CreateInput(name, Sdf.ValueTypeNames.Int).Set(0)
            changed.append(name)
    return tuple(changed)


class SceneAppearance:
    def __init__(self, stage, settings, *, namespace=None, output_dir):
        self.stage, self.settings = stage, settings
        self.namespace = namespace or "/World"
        self.output_dir = Path(output_dir)
        self.targets = None
        self.originals = {}
        self.edits = None
        self.projected_roles = set()
        self.prepared_roles = set()
        self.materials = {}
        self.report = None
        self.selection = None

    def _find_targets(self, catalog):
        from pxr import Sdf, UsdGeom

        bindings = {**catalog["targets"], **self.settings.get("targets", {})}
        targets = {role: [] for role in bindings}
        self.edits = _AppearanceEdits(self.stage)
        self.projected_roles = set()
        for prim in self.stage.Traverse():
            path = str(prim.GetPath())
            if not prim.GetPath().HasPrefix(Sdf.Path(self.namespace)) or not prim.IsA(
                UsdGeom.Gprim
            ):
                continue
            for role, suffixes in bindings.items():
                if any(path.endswith(suffix) for suffix in suffixes):
                    targets[role].append(prim)

        return targets

    def _prepare_targets(self, role):
        from pxr import Sdf, UsdGeom, UsdShade

        from ruabench.env.scene.backgrounds import prepare_wall_surfaces

        if role in self.prepared_roles:
            return
        uv_properties = ("primvars:st", "primvars:st:indices")
        projection = self.settings.get(role + "_projection")
        if role == "table" and projection:
            for prim in self.targets[role]:
                self.edits.capture_properties(prim, uv_properties)
                coordinates = _metric_box_uv(prim, repeat_m=float(projection["texture_repeat_m"]))
                uv = UsdGeom.PrimvarsAPI(prim).CreatePrimvar(
                    "st", Sdf.ValueTypeNames.TexCoord2fArray, "faceVarying"
                )
                uv.Set(coordinates)
                uv.BlockIndices()
            self.projected_roles.add(role)
        elif role == "wall" and projection:
            for prim in self.targets[role]:
                self.edits.capture_properties(
                    prim, (*uv_properties, "subsetFamily:materialBind:familyType")
                )
                self.edits.capture_fields(prim)
                self.edits.capture_prim(prim.GetPath().AppendChild("WallFinish"))
            rows = prepare_wall_surfaces(self.stage, self.targets[role], projection)
            self.targets[role] = [self.stage.GetPrimAtPath(row["subset"]) for row in rows]
            self.projected_roles.add(role)
        for target in self.targets[role]:
            self.edits.capture_properties(target, ("material:binding", "material:binding:physics"))
            self.edits.capture_fields(target)
            api = UsdShade.MaterialBindingAPI(target)
            self.originals[str(target.GetPath())] = api.ComputeBoundMaterial("physics")[0]
        self.prepared_roles.add(role)

    def _material(self, name, root, catalog, *, projected=False):
        from pxr import Sdf, UsdShade

        key = (name, projected)
        if key not in self.materials:
            row = catalog["materials"][name]
            suffix = "_projected" if projected else ""
            path = f"{self.namespace}/Appearance/Materials/{name}{suffix}"
            material = UsdShade.Material.Define(self.stage, path)
            shader = UsdShade.Shader.Define(self.stage, path + "/Shader")
            shader.CreateImplementationSourceAttr().Set("sourceAsset")
            shader.SetSourceAsset(Sdf.AssetPath(str((root / row["mdl"]).resolve())), "mdl")
            shader.SetSourceAssetSubIdentifier(row["name"], "mdl")
            if projected:
                _use_surface_uv(shader)
            shader.CreateOutput("out", Sdf.ValueTypeNames.Token)
            material.CreateSurfaceOutput("mdl").ConnectToSource(shader.ConnectableAPI(), "out")
            self.materials[key] = material
        return self.materials[key]

    def _render_roots(self):
        """Authored appearance opinions needed by the independent visual stage."""
        paths = {f"{self.namespace}/Appearance"} if self.materials else set()
        for targets in (self.targets or {}).values():
            paths.update(str(prim.GetPath()) for prim in targets)
        if self.edits is not None:
            paths.update(str(path.GetPrimPath()) for path in self.edits.properties)
            paths.update(str(path) for path, _ in self.edits.prim_fields)
            paths.update(str(path) for path in self.edits.prims)
        return paths

    def restore_surfaces(self):
        if self.edits is not None:
            self.edits.restore()
        self.edits = None
        self.targets = None
        self.originals = {}
        self.projected_roles = set()
        self.prepared_roles = set()

    def apply(self, selection):
        from pxr import UsdShade

        report = (
            OmegaConf.to_container(selection, resolve=True)
            if OmegaConf.is_config(selection)
            else selection
        )
        if report == self.selection:
            return self.report
        selection = report
        if report["enabled"]:
            root, catalog = load_material_candidates(self.settings)
            if self.targets is None:
                self.targets = self._find_targets(catalog)
            surfaces = {}
            for role, name in report["surfaces"].items():
                self._prepare_targets(role)
                material = self._material(
                    name, root, catalog, projected=role in self.projected_roles
                )
                for prim in self.targets[role]:
                    api = UsdShade.MaterialBindingAPI.Apply(prim)
                    physics = self.originals[str(prim.GetPath())]
                    # RTX uses allPurpose. Pin its original physics fallback before replacing it.
                    if physics:
                        api.Bind(physics, UsdShade.Tokens.weakerThanDescendants, "physics")
                    api.Bind(material, UsdShade.Tokens.strongerThanDescendants)
                row = catalog["materials"][name]
                surfaces[role] = {
                    "id": name,
                    "name": row["name"],
                    "mdl": str((root / row["mdl"]).resolve()),
                    "prims": [str(prim.GetPath()) for prim in self.targets[role]],
                }
            report = {**report, "surfaces": surfaces, "source": catalog["source"]}
        else:
            self.restore_surfaces()
        self.report = report
        self.selection = selection
        self.output_dir.mkdir(parents=True, exist_ok=True)
        (self.output_dir / "appearance.json").write_text(
            json.dumps(report, indent=2), encoding="utf-8"
        )
        return report


AppearanceEdits = _AppearanceEdits
metric_box_uv = _metric_box_uv
read_material_candidates = _read_material_candidates
use_surface_uv = _use_surface_uv
