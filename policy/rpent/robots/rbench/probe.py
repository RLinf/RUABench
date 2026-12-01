"""Exercise official RPent tools without an LLM: observe, wait five seconds, observe."""

import argparse
import json
import time
from pathlib import Path

import imageio.v3 as iio
import numpy as np
from robots.rbench.environment.env_client import RBenchEnvClient
from robots.rbench.tools.toolkit import RBenchToolkit
from rpent.dashboard.events import NullDashboardEventSink
from rpent.memory import MemoryManager
from rpent.utils.logging import init_output_dir
from rpent.utils.rpc import make_rpc_client, wait_for_ready


def probe(
    endpoint,
    output,
    exercise_motion=False,
    require_depth=False,
    exercise_all=False,
    exercise_recovery=False,
):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    init_output_dir(output)
    rpc = make_rpc_client(endpoint)
    wait_for_ready(rpc, timeout_s=900)
    meta = rpc.call("env.get_env_meta", timeout_s=900)
    env = RBenchEnvClient(rpc, meta)
    toolkit = RBenchToolkit(
        env=env,
        dashboard_events=NullDashboardEventSink(),
        memory=MemoryManager(output / "memory"),
        output_dir=output,
    )
    offline = meta.get("mode") == "offline"
    time_scale = 1.0 if offline else float((meta.get("difficulty") or {}).get("time_scale") or 1.0)
    report = {"metadata": meta, "llm_used": False, "task_success_test": False}
    try:
        first = toolkit.execute_tool("observe", {})
        if first.is_error or not first.images:
            raise RuntimeError(first.to_text())
        start = time.monotonic()
        # Deliberately issue no RPC during this interval. Physics must progress independently.
        time.sleep(5)
        second = toolkit.execute_tool("observe", {})
        elapsed = time.monotonic() - start
        if second.is_error or not second.images:
            raise RuntimeError(second.to_text())
        for label, result in (("before", first), ("after", second)):
            for camera, image in zip(result.data["image_order"], result.images):
                (output / f"{label}-{camera}.png").write_bytes(image)
            (output / f"{label}.json").write_text(json.dumps(result.data, indent=2))
        delta = second.data["captured_sim_time_s"] - first.data["captured_sim_time_s"]
        difference = float(
            np.abs(
                iio.imread(first.images[0]).astype(float)
                - iio.imread(second.images[0]).astype(float)
            ).mean()
        )
        expected_sim = elapsed * time_scale
        sim_tol = max(0.25, 0.1 * expected_sim)
        report.update(
            wall_elapsed_s=elapsed,
            expected_sim_elapsed_s=0.0 if offline else expected_sim,
            image_sim_elapsed_s=delta,
            mean_pixel_difference=difference,
            before_frame_id=first.data["frame_id"],
            after_frame_id=second.data["frame_id"],
            timing_pass=(
                expected_sim - sim_tol <= delta <= expected_sim + 0.25
                and abs(delta - expected_sim) < sim_tol
            ),
            images_changed=difference > 0.1,
            native_valid=second.data["environment_status"]["valid"],
            physical_motion_review="Inspect continuous native video; image difference alone is not proof of object motion.",
        )
        if offline:
            report["timing_pass"] = abs(delta) < 1e-9
            report["images_stable_while_paused"] = difference == 0
            advanced = toolkit.execute_tool("wait", {"seconds": 5})
            report["explicit_wait"] = advanced.data
            report["explicit_wait_pass"] = (
                not advanced.is_error
                and abs(advanced.data["sim_time_s"] - second.data["sim_time_s"] - 5) < 0.01
                and advanced.data["captured_sim_time_s"] > second.data["captured_sim_time_s"]
            )
            second = advanced
        if require_depth:
            report["depth_queries"] = {}
            for name, key in (("main", "depth_frame"), ("wrist", "wrist_depth_frame")):
                depth = env.last_obs.get(key)
                if depth is None:
                    raise RuntimeError(f"{name} depth missing; start the server with --depth")
                pixels = np.argwhere(np.isfinite(depth) & (depth > 0))
                if not len(pixels):
                    raise RuntimeError(f"{name} depth has no valid pixels")
                # A sensor-contract probe, not object detection or a grasp policy.
                v, u = pixels[len(pixels) // 2]
                query = toolkit.execute_tool(
                    "point_at_pixel",
                    {
                        "camera": name,
                        "u": int(u),
                        "v": int(v),
                        "frame_id": second.data["frame_id"],
                    },
                )
                if query.is_error:
                    raise RuntimeError(query.to_text())
                report["depth_queries"][name] = query.data
                world_query = toolkit.execute_tool(
                    "back_project",
                    {
                        "camera": "agentview" if name == "main" else name,
                        "row": int(v),
                        "col": int(u),
                        "step": second.data["step"],
                    },
                )
                if world_query.is_error:
                    raise RuntimeError(world_query.to_text())
                report.setdefault("world_depth_queries", {})[name] = world_query.data
        if exercise_motion:
            robot = second.data["robot_state"]
            target = (np.asarray(robot["hand_position"]) + [0, 0, 0.01]).tolist()
            move = toolkit.execute_tool("move_to", {"xyz": target, "tol": 0.002, "substeps": 25})
            report["move_result"] = move.data
            grip = toolkit.execute_tool("set_gripper", {"gripper": 0.0, "steps": 12})
            report["gripper_result"] = grip.data
            report["motion_tools_returned"] = (
                not move.is_error and not grip.is_error and move.data.get("converged", False)
            )
            if exercise_all and report["motion_tools_returned"]:
                operations = [
                    ("rotate_wrist", {"delta_yaw": 0.1, "gripper": 0.0}),
                    ("rotate_pitch", {"delta_pitch": 0.1, "gripper": 0.0}),
                    (
                        "move_pose",
                        {
                            "xyz": robot["hand_position"],
                            "target_quaternion": robot["hand_quaternion"],
                            "gripper": 0.0,
                            "tol": 0.002,
                            "ori_tol": 0.02,
                            "substeps": 25,
                        },
                    ),
                    ("release", {"max_steps": 20}),
                ]
                report["additional_motion"] = {}
                for name, arguments in operations:
                    result = toolkit.execute_tool(name, arguments)
                    report["additional_motion"][name] = result.data
                    okay = not result.is_error and (
                        name == "release" or result.data.get("converged", False)
                    )
                    report["motion_tools_returned"] &= okay
                    if not okay:
                        break
        if exercise_recovery:
            before = toolkit.execute_tool("observe", {})
            start_xyz = np.asarray(before.data["robot_state"]["hand_position"])
            rejected = toolkit.execute_tool(
                "move_to",
                {
                    "xyz": (start_xyz + [3, 0, 0]).tolist(),
                    "substeps": 1,
                },
            )
            time.sleep(5)
            after = toolkit.execute_tool("observe", {})
            held = np.asarray(after.data["robot_state"]["hand_position"])
            retry = toolkit.execute_tool(
                "move_to",
                {
                    "xyz": (held + [0, 0, 0.01]).tolist(),
                    "tol": 0.002,
                    "substeps": 25,
                },
            )
            report["recovery"] = {
                "rejected": rejected.data,
                "observe_after": after.data,
                "retry": retry.data,
                "hold_displacement_m": float(np.linalg.norm(held - start_xyz)),
                "passed": bool(
                    rejected.data.get("recoverable")
                    and rejected.data.get("stop_reason") == "plan_failed"
                    and after.data["environment_status"]["active"]
                    and after.data["environment_status"]["valid"]
                    and (
                        abs(after.data["sim_time_s"] - rejected.data["sim_time_s"]) < 1e-9
                        if offline
                        else after.data["captured_sim_time_s"]
                        - rejected.data["captured_sim_time_s"]
                        >= 4.5 * time_scale
                    )
                    and np.linalg.norm(held - start_xyz) < 0.005
                    and not retry.is_error
                    and retry.data.get("converged")
                ),
            }
        report["passed"] = (
            report["timing_pass"]
            and report["native_valid"]
            and (
                report["images_stable_while_paused"] and report["explicit_wait_pass"]
                if offline
                else report["images_changed"]
            )
        )
        if exercise_motion:
            report["passed"] &= report["motion_tools_returned"]
        if exercise_recovery:
            report["passed"] &= report["recovery"]["passed"]
        report["final_native_status"] = env.last_obs["status"]
        report["passed"] &= report["final_native_status"]["valid"]
        return report
    finally:
        try:
            toolkit.close()
        finally:
            (output / "probe.json").write_text(json.dumps(report, indent=2))
            rpc.call("shutdown", timeout_s=10)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--env-endpoint", default="http://127.0.0.1:8785")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--exercise-motion", action="store_true")
    parser.add_argument("--require-depth", action="store_true")
    parser.add_argument(
        "--exercise-all", action="store_true", help="also check rotations, move_pose and release"
    )
    parser.add_argument("--exercise-recovery", action="store_true")
    args = parser.parse_args()
    report = probe(
        args.env_endpoint,
        args.output,
        args.exercise_motion or args.exercise_all,
        args.require_depth,
        args.exercise_all,
        args.exercise_recovery,
    )
    print(json.dumps(report, indent=2))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
