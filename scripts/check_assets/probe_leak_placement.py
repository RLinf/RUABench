"""Isolated native leak-placement checks, not complete robot task rollouts.

Two real parcel USDs fall onto the two real pad USDs in every case. PhysX poses,
velocities and named support vectors feed production FaucetLeakTask.sample and
FaucetLeakTask.evaluate. The faucet is an explicit model input, not a simulated
lever; water remains the production reduced model. The damage case seeds one
prior modeled water-contact event. No robot exists, so robot_n=0 is known by
scene construction. Free release is not an embodied grasp-and-release rollout.
"""

import argparse
import json
from math import cos, pi, sin
from pathlib import Path


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--gpu", type=int, default=1)
    parser.add_argument("--seconds", type=float, default=3.0)
    args = parser.parse_args(argv)
    args.output.mkdir(parents=True, exist_ok=True)

    from rbench.env.session import configure_warp_cache, portable_kit_args, texture_cache_kit_args

    configure_warp_cache()
    from isaaclab.app import AppLauncher

    class ProbeLauncher(AppLauncher):
        def _create_app(self):
            self._sim_app_config["active_gpu"] = args.gpu
            self._sim_app_config["limit_cpu_threads"] = 4
            super()._create_app()

    launcher = ProbeLauncher(
        headless=True,
        enable_cameras=False,
        device="cpu",
        multi_gpu=False,
        fast_shutdown=True,
        kit_args=texture_cache_kit_args()
        + portable_kit_args()
        + f" --/renderer/activeGpu={args.gpu} --/renderer/multiGpu/enabled=false"
        + " --/plugins/carb.tasking.plugin/threadCount=4 --/plugins/omni.tbb.globalcontrol/maxThreadCount=4",
    )
    app = launcher.app
    import isaaclab.sim as sim_utils
    from isaaclab.assets import RigidObject, RigidObjectCfg
    from isaaclab.sensors import ContactSensor, ContactSensorCfg
    from isaaclab.sim import SimulationCfg, SimulationContext
    from isaacsim.core.utils.stage import create_new_stage
    from omegaconf import OmegaConf
    from pxr import UsdPhysics

    from rbench.env.scene.assets import asset_root, bind_reference
    from rbench.task.registry import task_config_path
    from rbench.task.shared.placement import rotation
    from rbench.task.shared.process import ProcessTask
    from rbench.task.tasks.d_leak_02 import FaucetLeakModel, FaucetLeakTask

    assets = asset_root()
    templates = [
        ("carton", "sealed_carton_corrugated_paper_kraft", "ribbed_pad_fine_rubber_ivory"),
        ("mailer", "padded_mailer_corrugated_paper_ivory", "ribbed_pad_fine_rubber_blue"),
    ]
    variants = [
        ("center", "success"),
        ("inside_corner", "success"),
        ("small_overhang", "success"),
        ("free_release", "success"),
        ("yaw45", "success"),
        ("outside_pad_on_table", "running"),
        ("wrong_assigned_pad", "running"),
        ("valve_open", "running"),
        ("prior_water_damage", "failure"),
    ]
    dt, table_top, pad_z, pad_floor = 0.005, 0.8, 0.805, 0.810
    records, sim, exit_code = [], None, 1
    try:
        create_new_stage()
        sim = SimulationContext(SimulationCfg(device="cpu", dt=dt, use_fabric=False))
        for index, (case, expected) in enumerate(variants):
            origin_x = index * 0.9
            table_path = f"/World/Case{index}/Table"
            table_cfg = sim_utils.CuboidCfg(
                size=(0.72, 0.36, 0.05),
                collision_props=sim_utils.CollisionPropertiesCfg(collision_enabled=True),
                rigid_props=sim_utils.RigidBodyPropertiesCfg(
                    kinematic_enabled=True, disable_gravity=True
                ),
            )
            table_cfg.func(table_path, table_cfg, translation=(origin_x + 0.15, 0, 0.775))
            pad_paths = [f"/World/Case{index}/Pad{i}" for i in range(2)]
            centers = [(origin_x + i * 0.28, 0, pad_z) for i in range(2)]
            for item_index, (_, _, pad_variant) in enumerate(templates):
                pad_dir = (
                    assets / "models/furniture/contact_support_mat/variants" / pad_variant / "v1"
                )
                pad = bind_reference(
                    sim.stage,
                    pad_paths[item_index],
                    pad_dir / "asset.usd",
                    position=centers[item_index],
                )
                UsdPhysics.RigidBodyAPI(pad).CreateKinematicEnabledAttr(True)
            physical = []
            for item_index, (label, parcel_variant, pad_variant) in enumerate(templates):
                parcel_dir = assets / "models/objects/wet_parcel/variants" / parcel_variant / "v1"
                parameters = OmegaConf.to_container(
                    OmegaConf.load(parcel_dir / "parameters.yaml").parameters
                )
                half = parameters["half_size"]
                dx, dy, yaw, clearance = 0.0, 0.0, 0.0, 0.025
                if case == "inside_corner":
                    dx, dy = ((0.029, 0.030), (0.024, 0.028))[item_index]
                elif case == "small_overhang":
                    dx = 0.075 - half[0] + 0.002
                elif case == "free_release":
                    clearance = 0.15
                elif case == "yaw45":
                    dx, dy, yaw = 0.015, 0.005, pi / 4
                elif case == "outside_pad_on_table" and item_index == 0:
                    dx = -0.15
                center = (
                    centers[1 - item_index] if case == "wrong_assigned_pad" else centers[item_index]
                )
                initial = (center[0] + dx, center[1] + dy, pad_floor + half[2] + clearance)
                q = (cos(yaw / 2), 0.0, 0.0, sin(yaw / 2))
                body_path = f"/World/Case{index}/Parcel{item_index}"
                bind_reference(
                    sim.stage, body_path, parcel_dir / "asset.usd", position=initial, orientation=q
                )
                # Mirror production SceneBuilder._create_object: sleeping bodies
                # stop reporting support forces, invalidating continuous dwell.
                sim_utils.modify_rigid_body_properties(
                    body_path, sim_utils.RigidBodyPropertiesCfg(sleep_threshold=0.0)
                )
                sim_utils.activate_contact_sensors(body_path)
                body = RigidObject(
                    RigidObjectCfg(
                        prim_path=body_path,
                        spawn=None,
                        init_state=RigidObjectCfg.InitialStateCfg(pos=initial, rot=q),
                    )
                )
                sensor = ContactSensor(
                    ContactSensorCfg(
                        prim_path=body_path,
                        update_period=0.0,
                        filter_prim_paths_expr=[*pad_paths, table_path],
                    )
                )
                physical.append(
                    dict(
                        label=label,
                        body=body,
                        sensor=sensor,
                        half=half,
                        initial=initial,
                        parcel_asset=str(parcel_dir / "asset.usd"),
                    )
                )
            config = OmegaConf.load(task_config_path("D-LEAK-02")).parameters
            config.entities = []
            # Keep modeled water away from the physically tested dry delivery
            # pads. Valve and prior damage are separate, explicitly modeled cases.
            config.flow_origin_m = [origin_x + 0.15, 0.8, 1.2]
            scorer = object.__new__(FaucetLeakTask)
            scorer.config = config
            scorer._sample_config = config
            scorer._declared_vessels = {"work0": {}, "work1": {}}
            scorer.model = FaucetLeakModel(require_catch=False)
            scorer.since = None
            if case == "prior_water_damage":
                scorer.model.record_water_contacts([(True, False), (False, False)])
            records.append(
                dict(
                    case=case,
                    expected_status=expected,
                    physical=physical,
                    centers=centers,
                    scorer=scorer,
                    success_seen=False,
                    old_since=None,
                    old_success=False,
                    snapshots=[],
                )
            )
        sim.reset()
        for step in range(int(args.seconds / dt)):
            sim.step(render=False)
            now = (step + 1) * dt
            for row in records:
                entities = {
                    "valve": {"angle_rad": 0.0 if row["case"] == "valve_open" else -pi / 2},
                    "catchsite": {"floor_z": table_top},
                }
                for item_index, physical in enumerate(row["physical"]):
                    body, sensor = physical["body"], physical["sensor"]
                    body.update(dt)
                    sensor.update(dt, force_recompute=True)
                    position = body.data.root_pos_w[0].tolist()
                    matrix = rotation(body.data.root_quat_w[0].tolist())
                    velocity = body.data.root_vel_w[0].tolist()
                    forces = sensor.data.force_matrix_w[0, 0].tolist()
                    names = ["dest0", "dest1", "catchsite"]
                    item = dict(
                        position=position,
                        rotation=matrix.tolist(),
                        half_size=physical["half"],
                        extents=(abs(matrix) @ physical["half"]).tolist(),
                        velocity=velocity[:3],
                        angular_velocity=velocity[3:],
                        grasped=False,
                        support_contact_n={
                            name: sum(v * v for v in vector) ** 0.5
                            for name, vector in zip(names, forces, strict=True)
                        },
                        support_contact_force_w=dict(zip(names, forces, strict=True)),
                        contact_force_n={
                            "robot_n": 0.0,
                            "left_finger_n": 0.0,
                            "right_finger_n": 0.0,
                        },
                    )
                    entities[f"work{item_index}"] = item
                    entities[f"dest{item_index}"] = dict(
                        position=row["centers"][item_index],
                        rotation=[[1, 0, 0], [0, 1, 0], [0, 0, 1]],
                        half_size=[0.075, 0.065, 0.005],
                        floor_z=pad_floor,
                        velocity=[0, 0, 0],
                    )
                state = dict(
                    sim_time_s=now,
                    robot={},
                    entities=entities,
                    rays={
                        "supply": {
                            "position": [0.18, -0.2, table_top],
                            "entity_id": None,
                            "part_id": None,
                        }
                    },
                )
                scorer = row["scorer"]
                sample = scorer.sample(state)
                scorer.model.advance(dt, sample)
                result = scorer.evaluate(state)
                row["success_seen"] |= result.status.value == "success"
                row["final_status"] = result.status.value
                row["final_reason"] = result.reason
                old = all(item["delivered"] for item in ProcessTask.sample(scorer, state)["items"])
                row["old_since"] = (
                    (now if row["old_since"] is None else row["old_since"]) if old else None
                )
                row["old_success"] |= row["old_since"] is not None and now - row["old_since"] >= 0.6
                if step % 20 == 0 or step == int(args.seconds / dt) - 1:
                    row["snapshots"].append(
                        dict(
                            time_s=now,
                            state=state,
                            status=result.status.value,
                            reason=result.reason,
                            metrics=dict(result.metrics),
                            process=scorer.model.observe(),
                        )
                    )
            if step % 200 == 0:
                print("PHYSICS", round(now, 3), "s", flush=True)
        rows = []
        for row in records:
            passed = row["final_status"] == row["expected_status"] and (
                row["expected_status"] == "success" or not row["success_seen"]
            )
            row["expectation_passed"] = passed
            result = {k: v for k, v in row.items() if k not in {"physical", "scorer"}}
            result["physical"] = [
                {k: v for k, v in body.items() if k not in {"body", "sensor"}}
                for body in row["physical"]
            ]
            rows.append(result)
            print(
                "NATIVE",
                row["case"],
                row["final_status"],
                "expected",
                row["expected_status"],
                "PASS" if passed else "FAIL",
                flush=True,
            )
        exit_code = 0 if all(row["expectation_passed"] for row in rows) else 1
        report = dict(
            scope=__doc__,
            physics_device="cpu",
            render_gpu=args.gpu,
            dt_s=dt,
            sleep_threshold=0.0,
            robot_contact_evidence="zero by scene construction: no robot",
            water_evidence="production reduced model; valve angle and prior water event are declared fixture inputs; no fluid simulation",
            all_expectations_passed=exit_code == 0,
            cases=rows,
        )
        (args.output / "results.json").write_text(json.dumps(report, indent=2) + "\n")
        summary_rows = []
        for row in rows:
            last = row["snapshots"][-1]
            metrics = last["metrics"]
            summary_rows.append(
                dict(
                    case=row["case"],
                    expected_status=row["expected_status"],
                    observed_status=row["final_status"],
                    reason=row["final_reason"],
                    passed=row["expectation_passed"],
                    historical_placement_passed=row["old_success"],
                    parcels=[
                        dict(
                            item=f"work{i}",
                            support_n=metrics[f"work{i}_support_n"],
                            upward_support_n=metrics[f"work{i}_upward_support_n"],
                            bottom_error_m=metrics[f"work{i}_bottom_error_m"],
                            speed_m_s=metrics[f"work{i}_speed_m_s"],
                            angular_speed_rad_s=metrics[f"work{i}_angular_speed_rad_s"],
                            inside=bool(metrics[f"work{i}_inside"]),
                        )
                        for i in range(2)
                    ],
                )
            )
        (args.output / "summary.json").write_text(
            json.dumps(
                dict(
                    task_id="D-LEAK-02",
                    experiment="native_two_parcel_placement",
                    scope="Real parcel/pad USDs and PhysX support observations, production sampler/evaluator. Isolated fixture; no robot rollout. Valve angles and prior damage are modeled fixture inputs, not fluid simulation.",
                    case_count=len(rows),
                    passed_count=sum(row["expectation_passed"] for row in rows),
                    all_expectations_passed=exit_code == 0,
                    physics_device="cpu",
                    physics_hz=1 / dt,
                    duration_s=args.seconds,
                    sleep_threshold=0.0,
                    sleep_setting_matches_production=True,
                    evidence="results.json",
                    cases=summary_rows,
                ),
                indent=2,
            )
            + "\n"
        )
        return exit_code
    finally:
        if sim is not None:
            # IsaacLab's STOP callback otherwise enters an application-control
            # loop during this headless standalone shutdown.
            sim.clear_all_callbacks()
            type(sim).clear_instance()
        app.app.post_quit(exit_code)
        app.close(wait_for_replicator=False, skip_cleanup=True)


if __name__ == "__main__":
    raise SystemExit(main())
