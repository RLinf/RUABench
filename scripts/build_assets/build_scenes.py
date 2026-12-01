"""Build offline USD scene assets from scene declarations."""

import argparse
import copy
from pathlib import Path

import yaml
from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux, UsdPhysics, UsdShade

from rbench.env.scene.assets import AssetLibrary, bind_reference, name, transform
from scripts.build_assets.package import refresh_dependencies, write_json

BELT_ROLES = frozenset({"conveyor", "infeed", "chute"})


class SceneWriter:
    def __init__(self, stage, *, root_path="/World/Workcell"):
        self.stage, self.root_path = stage, root_path
        self.roles = {}

    def add(self, library, role, key, position):
        bundle, meta = library.load(key)
        base = self.root_path + "/" + name(role)
        bind_reference(self.stage, base, bundle / meta["usd"], position=position)

        def rebase(value):
            if isinstance(value, dict):
                return {k: rebase(v) for k, v in value.items()}
            if isinstance(value, list):
                return [rebase(v) for v in value]
            if isinstance(value, str) and value.startswith("/Model"):
                return base + value[len("/Model") :]
            return value

        report = rebase(copy.deepcopy(meta["usd_bindings"]))
        if role == "conveyor":
            candidates = [p for p in report["colliders"] if p.endswith("/transport_surface")]
            if len(candidates) != 1:
                raise ValueError("Conveyor requires a transport surface")
            report["transport_surface"] = candidates[0]
            UsdPhysics.RigidBodyAPI.Apply(
                self.stage.GetPrimAtPath(candidates[0])
            ).CreateKinematicEnabledAttr(True)
        self.roles[role] = report
        return report


def table_support(stage, library, slab_binding, *, root_path="/World/Workcell"):
    """Create the collision support declared by a workbench slab asset."""
    support = UsdGeom.Cube.Define(stage, root_path + "/TableSupport")
    support.CreateSizeAttr(2)
    _, slab_meta = library.load(slab_binding["asset"])
    slab_support = slab_meta["geometry"].get(
        "support", {"local_center_m": [0, 0, 0.025], "half_size_m": [0.4, 0.6, 0.025]}
    )
    support_center = [
        a + b for a, b in zip(slab_binding["position_m"], slab_support["local_center_m"])
    ]
    transform(support.GetPrim(), support_center, scale=slab_support["half_size_m"])
    UsdPhysics.CollisionAPI.Apply(support.GetPrim())
    UsdGeom.Imageable(support).CreateVisibilityAttr("invisible")


def assemble(stage, profile, *, conveyor=False):
    """Author common fixtures directly on a stage; retain native task mechanisms."""
    library = AssetLibrary(profile["asset_library"])
    writer = SceneWriter(stage)
    UsdGeom.Xform.Define(stage, writer.root_path)
    for role, binding in profile["fixtures"].items():
        if role in BELT_ROLES and not conveyor:
            continue
        writer.add(library, role, binding["asset"], binding["position_m"])
    closed_ports = close_feed_ports(stage, library, profile, writer.roles) if not conveyor else []
    table_support(stage, library, profile["fixtures"]["table_slab"], root_path=writer.root_path)
    for prim in list(stage.Traverse()):
        if prim.HasAPI(UsdLux.LightAPI):
            prim.SetActive(False)
    result = {
        "kind": "warehouse",
        "closed_feed_ports": closed_ports,
        "roles": writer.roles,
    }
    return result


def close_feed_ports(stage, library, profile, roles):
    """Close unused wall openings with the wall asset's own material and dimensions."""
    binding = profile["fixtures"]["feed_wall"]
    _, metadata = library.load(binding["asset"])
    geometry = metadata["geometry"]
    role = roles["feed_wall"]
    source = stage.GetPrimAtPath(role["colliders"][0])
    material, _ = UsdShade.MaterialBindingAPI(source).ComputeBoundMaterial()
    half = [
        geometry["opening_half_width_m"],
        geometry["thickness_m"] / 2,
        (geometry["opening_top_m"] - geometry["opening_bottom_m"]) / 2,
    ]
    midpoint = (geometry["opening_top_m"] + geometry["opening_bottom_m"]) / 2
    cache = UsdGeom.XformCache()
    paths = []
    UsdGeom.Xform.Define(stage, "/World/Workcell/ClosedPorts")
    for port in ("passage", "exit_passage"):
        site = role["sites"][port]["path"]
        matrix = cache.GetLocalToWorldTransform(stage.GetPrimAtPath(site))
        center = matrix.Transform(Gf.Vec3d(0, 0, midpoint))
        path = "/World/Workcell/ClosedPorts/" + port
        cube = UsdGeom.Cube.Define(stage, path)
        cube.CreateSizeAttr(2)
        transform(cube.GetPrim(), center, scale=half)
        UsdPhysics.CollisionAPI.Apply(cube.GetPrim())
        UsdShade.MaterialBindingAPI.Apply(cube.GetPrim()).Bind(material)
        paths.append(path)
    return paths


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replace", action="store_true")
    parser.add_argument(
        "--profile", type=Path, help="Workcell YAML with an explicit usd_scene destination"
    )
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[2]
    library = AssetLibrary(root / "assets")
    profile_path = args.profile or root / "assets/scenes/warehouse/configs/warehouse_workcell.yaml"
    profile = yaml.safe_load(profile_path.read_text(encoding="utf-8"))
    profile["asset_library"] = str(library.root)
    if args.profile:
        folder = (library.root / profile["usd_scene"]).resolve()
        if not folder.is_relative_to((library.root / "scenes").resolve()):
            raise ValueError("Scene destination must remain inside assets/scenes")
        exports = [("conveyor" in profile["fixtures"], folder)]
    else:
        exports = [
            (belt, root / "assets/scenes/warehouse" / ("conveyor" if belt else "closed"))
            for belt in (False, True)
        ]
    for conveyor, folder in exports:
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / "asset.usd"
        if path.exists():
            if not args.replace:
                raise FileExistsError(path)
            layer = Sdf.Layer.FindOrOpen(str(path))
            layer.Clear()
            layer.Save()
            del layer
        stage = Usd.Stage.Open(Sdf.Layer.CreateNew(str(path), args={"format": "usdc"}))
        UsdGeom.SetStageUpAxis(stage, "Z")
        UsdGeom.SetStageMetersPerUnit(stage, 1)
        result = assemble(stage, profile, conveyor=conveyor)
        # Default prim is a root prim, so use World and reference Workcell explicitly.
        stage.SetDefaultPrim(stage.GetPrimAtPath("/World"))
        stage.GetRootLayer().Save()
        write_json(folder / "layout.json", result)
        selected = {
            k: {"asset": v["asset"], "position_m": v["position_m"]}
            for k, v in profile["fixtures"].items()
            if conveyor or k not in {"conveyor", "infeed", "chute"}
        }
        write_json(
            folder / "asset.json",
            {
                "schema": "rbench.asset.v2",
                "asset_id": folder.name + "_workcell",
                "category": "environment",
                "version": 1,
                "units": "m_kg_s",
                "files": ["asset.usd", "layout.json"],
                "provenance": {
                    "source": "RBench shared warehouse workcell composition",
                    "license": "Per referenced asset; see dependency manifests",
                },
                "usd": "asset.usd",
                "source_prim": "/World/Workcell",
                "fixtures": selected,
                "bindings": result,
            },
        )
        refresh_dependencies(folder / "asset.json")
        print(f"Exported {folder.name} scene")


if __name__ == "__main__":
    main()
