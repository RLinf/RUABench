"""Native isolated cup/tray placement diagnostic, not a complete F-DEV-01 episode.

Uses the task's real USD collision assets and runtime contact/state extraction.
The liquid model is initialized to a valid stopped fill; no manipulation policy
or liquid-process performance is measured. Run with ``python -m``.
"""

import argparse
import json
from dataclasses import replace
from math import cos, radians, sin
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--gpu", type=int, default=3)
    parser.add_argument("--seconds", type=float, default=3.0)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)

    from rbench.env.session import configure_warp_cache, texture_cache_kit_args

    configure_warp_cache()
    from isaaclab.app import AppLauncher

    kit_args = (
        texture_cache_kit_args()
        + f" --/renderer/activeGpu={args.gpu} --/renderer/multiGpu/enabled=false"
    )

    class ProbeLauncher(AppLauncher):
        def _create_app(self):
            self._sim_app_config["active_gpu"] = args.gpu
            self._sim_app_config["limit_cpu_threads"] = 4
            super()._create_app()

    app = ProbeLauncher(headless=True, enable_cameras=False, device="cpu", kit_args=kit_args).app
    import isaaclab.sim as sim_utils
    from isaaclab.sim import SimulationCfg, SimulationContext
    from isaacsim.core.utils.stage import create_new_stage

    from rbench.env.scene.objects import ObjectFactory
    from scripts.check_assets.stress_fill_scoring import build_task, make_state

    dt = 0.005
    sim = None
    objects = []
    rows = []
    try:
        create_new_stage()
        sim = SimulationContext(SimulationCfg(device="cpu", dt=dt, use_fabric=False))
        # Measured zero-contact filters use physical rigid probes far from the
        # fixtures. They are not a real robot and cannot certify manipulation.
        finger_paths = ["/World/ContactProbeLeft", "/World/ContactProbeRight"]
        for index, path in enumerate(finger_paths):
            cfg = sim_utils.CuboidCfg(
                size=(0.01, 0.01, 0.01),
                rigid_props=sim_utils.RigidBodyPropertiesCfg(kinematic_enabled=True),
                collision_props=sim_utils.CollisionPropertiesCfg(),
            )
            cfg.func(path, cfg, translation=(10.0 + index, 10.0, 10.0))
        cases = [
            dict(name="center", x=0.0, y=0.0, yaw=0.0),
            dict(name="edge_yaw0", x=0.060, y=0.0, yaw=0.0),
            dict(name="edge_yaw45", x=0.060, y=0.0, yaw=45.0),
            dict(name="corner_yaw45", x=0.060, y=-0.060, yaw=45.0),
            dict(name="outside", x=0.20, y=0.0, yaw=0.0),
        ]
        for index, (x, y) in enumerate(
            [
                (-0.060, 0),
                (0, -0.060),
                (0, 0.060),
                (-0.060, -0.060),
                (-0.060, 0.060),
                (0.060, 0.060),
            ]
        ):
            for yaw in (0.0, 45.0, 90.0):
                cases.append(dict(name=f"boundary_{index}_yaw{yaw:g}", x=x, y=y, yaw=yaw))
        for index, (x, y) in enumerate([(-0.20, 0), (0, -0.20), (0, 0.20)]):
            cases.append(dict(name=f"outside_{index}", x=x, y=y, yaw=45.0))
        fixtures = []
        for index, case in enumerate(cases):
            task = build_task()
            specs = {e.entity_id: e for e in task.definitions}
            base = (index * 0.6, 0.0, 0.801)
            cup_parameters = dict(specs["work0"].parameters)
            cup_parameters["support_contacts"] = ["dest0"]
            cup_parameters["robot_contact"] = False
            a = radians(case["yaw"]) / 2
            cup_parameters["initial_orientation_wxyz"] = [cos(a), 0, 0, sin(a)]
            tray = replace(specs["dest0"], position=base, prim_path=f"/World/Case{index}/Tray")
            cup = replace(
                specs["work0"],
                position=(
                    base[0] + case["x"],
                    case["y"],
                    base[2] + 0.008 + cup_parameters["half_size"][2] + 0.002,
                ),
                prim_path=f"/World/Case{index}/Cup",
                parameters=cup_parameters,
            )
            factory = ObjectFactory(
                sim, contact_paths=finger_paths, support_paths={"dest0": tray.prim_path}
            )
            tray_object = factory.load(tray)
            cup_object = factory.load(cup)
            factory.finalize_support_contacts([cup_object])
            objects.extend([cup_object, tray_object])
            # Preserve physical process accounting; this is still a deliberately
            # seeded valid liquid outcome, not a physical filling experiment.
            process_sample = dict(
                items=[dict(delivered=False, p=[0, 0, 0.9], upright=1.0, capacity_ml=240.0)],
                receiver=0,
                presses=[0],
            )
            task.model.advance(20.0, process_sample)
            process_sample["presses"] = [1]
            task.model.advance(0.5, process_sample)
            fixtures.append((case, task, cup_object, tray_object, []))
        sim.reset()
        for step in range(round(args.seconds / dt)):
            for obj in objects:
                obj.write_data()
            sim.step(render=False)
            for obj in objects:
                obj.update(dt)
            for case, task, cup, tray, history in fixtures:
                robot = dict(finger_gap=0.08, finger_mid_position=[10.0, 10.0, 10.0])
                cup_state = cup.get_state(robot)
                # This isolated fixture contains no robot. Zero whole-robot
                # contact is known by construction, not a missing measurement
                # being treated as zero in a manipulation episode.
                cup_state["contact_force_n"]["robot_n"] = 0.0
                tray_state = tray.get_state(robot)
                state = make_state(task, 0, 0, 0)
                state.update(sim_time_s=(step + 1) * dt, robot=robot)
                state["entities"].update(work0=cup_state, dest0=tray_state)
                result = task.evaluate(state)
                if step % 5 == 0:
                    history.append(
                        dict(
                            time_s=state["sim_time_s"],
                            status=result.status,
                            reason=result.reason,
                            position=cup_state["position"],
                            velocity=list(cup_state["velocity"]),
                            angular_velocity=list(cup_state["angular_velocity"]),
                            support_contact_n=cup_state.get("support_contact_n"),
                            support_contact_force_w=cup_state.get("support_contact_force_w"),
                            metrics=dict(result.metrics),
                        )
                    )
        for case, task, cup, tray, history in fixtures:
            row = dict(
                case=case,
                liquid_volume_ml=task.model.items[0]["volume"],
                history=history,
                ever_success=any(r["status"] == "success" for r in history),
                expected_success=not case["name"].startswith("outside"),
                final=history[-1],
            )
            rows.append(row)
        sim.stage.Export(str(args.output / "fixture.usda"))
        output = dict(
            kind="native_isolated_placement_diagnostic",
            complete_task_episode=False,
            liquid_outcome_seeded=True,
            robot_manipulation=False,
            robot_contact_zero_by_construction=True,
            physics_device="cpu",
            physics_hz=200,
            render_gpu_requested=args.gpu,
            cases=rows,
        )
        (args.output / "native-fill-placement.json").write_text(json.dumps(output, indent=2))
        print(json.dumps({r["case"]["name"]: r["ever_success"] for r in rows}), flush=True)
        mismatches = [
            row["case"]["name"] for row in rows if row["ever_success"] != row["expected_success"]
        ]
        if mismatches:
            raise AssertionError(f"Unexpected native placement results: {mismatches}")
    finally:
        for obj in objects:
            obj.close()
        if sim is not None:
            sim.clear_instance()
        app.close()


if __name__ == "__main__":
    main()
