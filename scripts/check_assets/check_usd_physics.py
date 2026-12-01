"""Check selected slider/hinge/chain assets in isolation, without rendering or task experts."""

import argparse
import json
import math
from pathlib import Path


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--assets",
        nargs="+",
        help="Asset IDs from catalog/native.json; default: all sliders, hinges and joint chains",
    )
    parser.add_argument("--output", type=Path, default=Path("outputs/usd-physics.json"))
    args = parser.parse_args(argv)

    from rbench.env.scene.assets import asset_root

    root = asset_root()
    records = json.loads((root / "catalog/native.json").read_text(encoding="utf-8"))["assets"]
    records = [r for r in records if r["recipe"]["kind"] in {"slider", "hinge", "joint_chain"}]
    if args.assets:
        unknown = set(args.assets) - {r["asset_id"] for r in records}
        if unknown:
            parser.error(f"Unknown or unsupported mechanism IDs: {', '.join(sorted(unknown))}")
        records = [r for r in records if r["asset_id"] in args.assets]
    if not records:
        parser.error("No mechanism assets to check")

    from rbench.env.session import configure_warp_cache, texture_cache_kit_args

    configure_warp_cache()
    from isaaclab.app import AppLauncher

    app = AppLauncher(headless=True, enable_cameras=False, kit_args=texture_cache_kit_args()).app
    from isaaclab.sim import SimulationCfg, SimulationContext
    from isaacsim.core.utils.stage import create_new_stage

    from rbench.env.scene.objects import ObjectFactory
    from rbench.env.scene.scene_types import EntitySpec
    from scripts.build_assets.package import write_json

    rows = []
    try:
        for record in records:
            recipe = record["recipe"]
            sim, obj = None, None
            row = {"asset": record["usd"], "kind": recipe["kind"]}
            try:
                create_new_stage()
                sim = SimulationContext(
                    SimulationCfg(device="cpu", dt=0.002, gravity=(0.0, 0.0, 0.0), use_fabric=False)
                )
                meta = json.loads(
                    (root / record["usd"]).with_name("asset.json").read_text(encoding="utf-8")
                )
                spec = EntitySpec(
                    "probe",
                    recipe["role"],
                    meta["source_asset_id"],
                    (0, 0, 0),
                    recipe["parameters"],
                )
                obj = ObjectFactory(sim).load(spec)
                sim.reset()
                obj.update(0.002)
                obj.set_pose((0, 0, 0))
                chain = recipe["kind"] == "joint_chain"
                rotational = recipe["kind"] == "hinge"
                definitions = obj.definition.joints if chain else None
                limits = (
                    [
                        j["limits_rad" if j["kind"] == "revolute" else "limits_m"]
                        for j in definitions
                    ]
                    if chain
                    else [(obj.definition.lower, obj.definition.upper)]
                )
                drives = obj.drives if chain else [obj.drive]
                # Apply diagnostic actuation to passive mechanisms as well. Only the test stage is modified.
                for drive in drives:
                    drive.GetStiffnessAttr().Set(10000)
                    drive.GetDampingAttr().Set(100)
                    drive.GetMaxForceAttr().Set(1000)
                observed = []
                for fraction in (0.15, 0.85):
                    targets = [lo + fraction * (hi - lo) for lo, hi in limits]
                    for i, (target, drive) in enumerate(zip(targets, drives)):
                        rotary = definitions[i]["kind"] == "revolute" if chain else rotational
                        drive.GetTargetPositionAttr().Set(
                            math.degrees(target) if rotary else target
                        )
                    for _ in range(1000):
                        obj.write_data()
                        sim.step(render=False)
                        obj.update(0.002)
                    state = obj.get_state({"finger_gap": 0, "finger_mid_position": [100, 100, 100]})
                    values = (
                        state["joint_positions"]
                        if chain
                        else [state["angle_rad" if rotational else "displacement_m"]]
                    )
                    for value, target, (lo, hi) in zip(values, targets, limits):
                        tolerance = max(0.005, 0.08 * (hi - lo))
                        if not math.isfinite(value) or abs(value - target) > tolerance:
                            raise ValueError(
                                f"Joint target {target:.5f}, observed {value:.5f}, tolerance {tolerance:.5f}"
                            )
                    observed.append(values)
                row.update(passed=True, targets_fraction=[0.15, 0.85], observed=observed)
            except Exception as error:
                row.update(passed=False, error=str(error))
            finally:
                if obj is not None:
                    obj.close()
                if sim is not None:
                    sim.clear_instance()
            rows.append(row)
            write_json(
                args.output,
                {"gravity": 0, "diagnostic_drives": True, "assets": rows},
            )
            print(f"PHYSICS {record['asset_id']}: {row['passed']}", flush=True)
    finally:
        app.close()
    return 0 if all(row["passed"] for row in rows) else 1


if __name__ == "__main__":
    raise SystemExit(main())
