"""Check selected free rigid assets against the workcell support, without cameras."""

import argparse
import json
from pathlib import Path


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--assets",
        nargs="+",
        help="Asset IDs from catalog/native.json; default: all free rigid assets",
    )
    parser.add_argument("--output", type=Path, default=Path("outputs/usd-drop.json"))
    args = parser.parse_args(argv)

    from rbench.env.scene.assets import AssetLibrary, asset_root

    root = asset_root()
    records = json.loads((root / "catalog/native.json").read_text(encoding="utf-8"))["assets"]
    records = [r for r in records if r["recipe"]["role"] in {"movable", "movable_container"}]
    if args.assets:
        unknown = set(args.assets) - {r["asset_id"] for r in records}
        if unknown:
            parser.error(f"Unknown or non-rigid asset IDs: {', '.join(sorted(unknown))}")
        records = [r for r in records if r["asset_id"] in args.assets]
    if not records:
        parser.error("No free rigid assets to check")

    from rbench.env.session import configure_warp_cache, texture_cache_kit_args

    configure_warp_cache()
    from isaaclab.app import AppLauncher

    app = AppLauncher(headless=True, enable_cameras=False, kit_args=texture_cache_kit_args()).app
    from isaaclab.assets import RigidObject, RigidObjectCfg
    from isaaclab.sim import SimulationCfg, SimulationContext
    from isaacsim.core.utils.stage import create_new_stage
    from pxr import UsdGeom

    from rbench.env.scene.assets import bind_reference
    from scripts.build_assets.package import write_json

    library = AssetLibrary(root)
    key = next(k for k in library.index()["assets"] if library.load(k)[1]["category"] == "slab")
    floor, meta = library.load(key)
    rows = []
    try:
        for record in records:
            sim, body = None, None
            row = {"asset": record["usd"]}
            try:
                create_new_stage()
                sim = SimulationContext(SimulationCfg(device="cpu", dt=0.002, use_fabric=False))
                support = bind_reference(
                    sim.stage, "/World/Support", floor / meta["usd"], "/TableSupport"
                )
                bounds = (
                    UsdGeom.BBoxCache(0, ["default"], False, True)
                    .ComputeWorldBound(support)
                    .ComputeAlignedRange()
                )
                top = float(bounds.GetMax()[2])
                initial = top + 0.4
                bind_reference(
                    sim.stage,
                    "/World/Object",
                    root / record["usd"],
                    position=(0, 0, initial),
                )
                body = RigidObject(
                    RigidObjectCfg(
                        prim_path="/World/Object",
                        spawn=None,
                        init_state=RigidObjectCfg.InitialStateCfg(pos=(0, 0, initial)),
                    )
                )
                sim.reset()
                for _ in range(1000):
                    sim.step(render=False)
                    body.update(0.002)
                z = float(body.data.root_pos_w[0, 2])
                speed = float(body.data.root_vel_w[0, :3].norm())
                if not top - 0.08 < z < initial - 0.15 or speed > 0.15:
                    raise ValueError(
                        f"Drop/support failure: support_top={top}, final_z={z}, speed={speed}"
                    )
                row.update(passed=True, support_top=top, final_z=z, speed=speed)
            except Exception as error:
                row.update(passed=False, error=str(error))
            finally:
                body = None
                if sim is not None:
                    sim.clear_instance()
            rows.append(row)
            write_json(args.output, rows)
            print(f"DROP {record['asset_id']}: {row['passed']}", flush=True)
    finally:
        app.close()
    return 0 if all(row["passed"] for row in rows) else 1


if __name__ == "__main__":
    raise SystemExit(main())
