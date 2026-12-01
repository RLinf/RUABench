"""Run registered tasks over a fixed set of seeds and save their results."""

import argparse
import json
import subprocess
import sys
from datetime import datetime
from pathlib import Path

from rbench.runner import resolve_episode


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--configs", nargs="+", type=Path, required=True)
    parser.add_argument("--panda-usd", type=Path, required=True)
    parser.add_argument(
        "--hdr", type=Path, help="Optional override for configurations using external HDR lighting"
    )
    parser.add_argument("--planner-python", type=Path, required=True)
    parser.add_argument("--planner-cache", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--count", type=int, default=3, help="Seeds per task; default 3 for iteration"
    )
    parser.add_argument(
        "--device", default="cpu", help="Physics/tensor device; video uses the configured RTX GPU"
    )
    parser.add_argument("--video", choices=("none", "first", "all"), default="none")
    args = parser.parse_args()
    if args.count < 1:
        parser.error("count must be positive")
    args.output.mkdir(parents=True, exist_ok=True)
    summary_path = args.output / "summary.json"
    if summary_path.exists():
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        summary.pop("code_fingerprint", None)
        if summary.get("device", args.device) != args.device:
            parser.error("resume requires the same physics device; use a new output directory")
        if summary.get("video", "first") != args.video:
            parser.error("resume requires the same video policy")
        if summary["count"] != args.count:
            summary.setdefault("count_changes", []).append(
                {
                    "local_time": datetime.now().isoformat(),
                    "previous": summary["count"],
                    "requested": args.count,
                }
            )
            summary["count"] = args.count
    else:
        summary = {
            "started_local": datetime.now().isoformat(),
            "count": args.count,
            "device": args.device,
            "video": args.video,
            "tasks": {},
            "acceptance": f"offline {args.count}-seed contact regression; video uses shared camera defaults and configured lighting; realtime reported separately",
        }
    summary["acceptance"] = (
        f"offline {args.count}-seed iteration; completed extra seeds retained; "
        f"video policy: {args.video}; realtime reported separately"
    )

    for source in args.configs:
        overrides = {
            "config": source,
            "panda_usd": args.panda_usd,
            "device": args.device,
            "planner_python": args.planner_python,
            "planner_cache": args.planner_cache,
        }
        if args.hdr is not None:
            overrides["hdr"] = args.hdr
        config = resolve_episode(overrides)
        task_id = config.task_id
        task_dir = args.output / task_id
        task_dir.mkdir(exist_ok=True)
        row = summary["tasks"].setdefault(task_id, {"episodes": [], "status": "未验证"})
        for seed in range(args.count):
            record_video = args.video == "all" or (args.video == "first" and seed == 0)
            episode_dir = task_dir / f"seed-{seed:02d}"
            report_path = episode_dir / "result.json"
            if report_path.exists():
                report = json.loads(report_path.read_text(encoding="utf-8"))
                saved = report.get("resolved_config", {})
                environment = saved.get("environment", {})
                robot = environment.get("robot", {})
                camera = environment.get("camera", {})
                simulation = environment.get("simulation", {})
                expected = {
                    "task_id": task_id,
                    "seed": seed,
                    "mode": "offline",
                    "device": args.device,
                    "contact_sensor": True,
                    "joint_control_hz": config.environment.robot.joint_control_hz,
                    "camera": record_video,
                }
                actual = {
                    "task_id": saved.get("task", {}).get("id"),
                    "seed": saved.get("run", {}).get("seed"),
                    "mode": saved.get("run", {}).get("mode"),
                    "device": simulation.get("device"),
                    "contact_sensor": simulation.get("contact_sensor"),
                    "joint_control_hz": robot.get("joint_control_hz"),
                    "camera": camera.get("enabled"),
                }
                if report.get("seed") != seed or report.get("task_id") != task_id:
                    parser.error(f"result task/seed does not match: {episode_dir}")
                if record_video:
                    expected.update(
                        width=config.environment.camera.width,
                        height=config.environment.camera.height,
                    )
                    actual.update(width=camera.get("width"), height=camera.get("height"))
                paths = {
                    "panda_usd": (robot.get("panda_usd"), args.panda_usd),
                    "planner_python": (robot.get("motion", {}).get("python"), args.planner_python),
                    "planner_cache": (robot.get("motion", {}).get("cache_dir"), args.planner_cache),
                }
                if args.hdr is not None:
                    paths["hdr"] = (environment.get("rendering", {}).get("hdr"), args.hdr)
                for name, (previous, requested) in paths.items():
                    actual[name] = Path(previous).resolve() if previous else None
                    expected[name] = requested.resolve()
                differences = [name for name in expected if actual[name] != expected[name]]
                if differences:
                    parser.error(f"resume options differ ({', '.join(differences)}): {episode_dir}")
                previous = next((item for item in row["episodes"] if item["seed"] == seed), {})
                exit_code = previous.get("exit_code", 0 if report.get("valid") else 1)
            else:
                if episode_dir.exists():
                    parser.error(
                        f"unfinished output exists; inspect it and use a new attempt directory: {episode_dir}"
                    )
                command = [
                    sys.executable,
                    "-m",
                    "rbench",
                    "run",
                    "--config",
                    str(source.resolve()),
                    "--panda-usd",
                    str(args.panda_usd),
                    "--output",
                    str(episode_dir),
                    "--seed",
                    str(seed),
                    "--mode",
                    "offline",
                    "--device",
                    args.device,
                    "--contact-sensor",
                ]
                command += [
                    "--planner-python",
                    str(args.planner_python),
                    "--planner-cache",
                    str(args.planner_cache),
                ]
                if args.hdr is not None:
                    command += ["--hdr", str(args.hdr)]
                command += ["--camera"] if record_video else ["--no-camera"]
                with (task_dir / f"seed-{seed:02d}.log").open("w", encoding="utf-8") as log:
                    completed = subprocess.run(
                        command, stdout=log, stderr=subprocess.STDOUT, check=False
                    )
                exit_code = completed.returncode
                report = (
                    json.loads(report_path.read_text(encoding="utf-8"))
                    if report_path.exists()
                    else {}
                )
            episode = {
                "seed": seed,
                "exit_code": exit_code,
                "outcome": report.get("outcome", "missing_result"),
                "valid": report.get("valid", False),
                "sim_time_s": report.get("sim_time_s"),
                "wall_time_s": report.get("wall_time_s"),
                "simulation_device": report.get("simulation_device"),
                "robot_tensor_device": report.get("robot_tensor_device"),
                "render_gpu_requested": report.get("render_gpu_requested"),
                "render_gpu_effective": report.get("render_gpu_effective"),
                "result": str(report_path),
                "video": str(episode_dir / report["video"]) if report.get("video") else None,
            }
            episode["success"] = (
                exit_code == 0
                and episode["valid"]
                and episode["outcome"] == "success"
                and episode["simulation_device"] == args.device
                and episode["robot_tensor_device"] == args.device
                and (
                    not record_video
                    or (
                        episode["render_gpu_effective"] is not None
                        and episode["render_gpu_effective"] == report.get("render_gpu_requested")
                    )
                )
            )
            row["episodes"] = [e for e in row["episodes"] if e["seed"] != seed] + [episode]
            row["successes"] = sum(e["success"] for e in row["episodes"])
            row["status"] = (
                "已验证（离线接触批次）"
                if len(row["episodes"]) >= args.count
                and row["successes"] >= (9 * len(row["episodes"]) + 9) // 10
                else "未验证"
            )
            summary_path.write_text(
                json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
            )
            if seed == 0 and (episode_dir / "task_description.md").exists():
                (task_dir / "DESCRIPTION.md").write_text(
                    (episode_dir / "task_description.md").read_text(encoding="utf-8"),
                    encoding="utf-8",
                )
            print(
                f"{task_id}: seed {seed} {episode['outcome']} valid={episode['valid']} | {row['successes']}/{len(row['episodes'])}",
                flush=True,
            )

    lines = [
        "# 任务批次验收汇总",
        "",
        "仅验收离线接触任务；实时独立推进须另行验证。",
        "续跑保留各回合自己的配置；参数可能不同，请逐项查看 result.json 中的 resolved_config。",
        f"本次每任务目标 {args.count} 个种子；已完成的额外种子保留并计入实际结果。",
        "",
        "| 任务 | 状态 | 有效成功 |",
        "| --- | --- | ---: |",
    ]
    for task_id, row in summary["tasks"].items():
        lines.append(f"| {task_id} | {row['status']} | {row['successes']}/{len(row['episodes'])} |")
    lines += [
        "",
        f"录像策略：{args.video}。所有种子保存状态、动作、结果和日志。",
    ]
    (args.output / "SUMMARY.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return 0 if all(r["status"].startswith("已验证") for r in summary["tasks"].values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
