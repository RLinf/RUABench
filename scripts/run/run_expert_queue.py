"""Run current tasks through the public runner on two independent GPU lanes."""

import argparse
import csv
import fcntl
import json
import os
import subprocess
import sys
import time
from pathlib import Path

from rbench.task.registry import TASK_CATALOGUE, public_task_id, resolve_task_id
from scripts.reports.package_videos import video_index
from scripts.run.processes import (
    ROOT,
    cpu_budget,
    environment,
    idle_gpu,
    normalize_uuid,
    physical_assignment,
    require_no_graphics_process,
    stop_job,
)

NAMES = {row["task_id"]: row["name"] for row in TASK_CATALOGUE}
LIMIT = "one configured seed; video review and multi-seed acceptance remain separate"


def dump(path, value):
    path.write_text(json.dumps(value, indent=2) + "\n")


def episode_command(args, task, gpu, folder):
    command = [
        str(args.isaac_python),
        "-m",
        "rbench",
        "run",
        "--task",
        task,
        "--seed",
        str(args.seed),
        "--output",
        str(folder / "run" / task / "expert"),
        "--gpu-id",
        str(gpu),
        "--device",
        "cpu",
        "--mode",
        "offline",
        "--expert",
        "--contact-sensor",
        "--camera",
        "--camera-view",
        "agent",
    ]
    if args.planner_python is not None:
        command += ["--planner-python", str(args.planner_python)]
    command += ["--planner-cache", str(folder / "cache/planner")]
    return command


def assess_job(folder, task, assigned):
    native = folder / "run" / task / "expert"
    report = json.loads((native / "result.json").read_text())
    if report.get("schema") == "rbench.parallel.v2":
        slots = report["environments"]
        if len(slots) != 1 or slots[0]["env_id"] != 0:
            raise RuntimeError("expert queue expects one unified environment")
        episode = slots[0]
        receipt = native / "renderer" / "gpu-runtime.json"
        events = native / "env_0" / "events.jsonl"
        planner = episode["expert"]["motion"]["planner"]["gpu_identity"]
        gpu = json.loads(receipt.read_text())
        renderer_index = gpu["renderer_active_setting"]
    else:
        episode = report
        receipt = native / "gpu-runtime.json"
        events = native / "events.jsonl"
        planner = report["motion_statistics"]["planner"]["gpu_identity"]
        gpu = json.loads(receipt.read_text())
        renderer_index = report["render_gpu_effective"]
    identity = normalize_uuid(assigned["physical_uuid"])
    if (
        not gpu["verified"]
        or normalize_uuid(gpu["cuda"]["uuid"]) != identity
        or gpu["cuda"]["device"] != "cuda:0"
        or normalize_uuid(planner["uuid"]) != identity
        or planner["device"] != "cuda:0"
        or renderer_index != assigned["vulkan_index"]
        or {int(k): normalize_uuid(v) for k, v in gpu["kit_active"].items()}
        != {assigned["vulkan_index"]: identity}
    ):
        raise RuntimeError("native/planner/renderer identity not verified")
    states = [json.loads(line) for line in events.read_text().splitlines()]
    monotonic = [s["monotonic_s"] for s in states if s["type"] == "state"]
    return {
        "valid": report["valid"],
        "outcome": episode["outcome"],
        "reason": (episode.get("task_result") or {}).get("reason", ""),
        "sim_time_s": episode["sim_time_s"],
        "gpu_verified": True,
        "gpu_runtime": str(receipt),
        "native_cuda": gpu["cuda"],
        "renderer_gpu": gpu["kit_active"],
        "planner_gpu": planner,
        "state_wall_interval": [min(monotonic), max(monotonic)] if monotonic else None,
        "human_review": "pending; not full asset acceptance",
    }


def save(output, report):
    dump(output / "summary.json", report)
    rows = report["tasks"]
    dump(output / "video-index.json", rows)
    lines = [
        "# Expert coverage (not complete asset acceptance)",
        "",
        "| Task | success/failure/not_run | Reason | Videos | Acceptance limits |",
        "| --- | --- | --- | --- | --- |",
    ]
    feishu = [["编号与名称", "图片/视频", "任务描述", "完成条件"]]
    for row in rows:
        task = row["task"]
        media = "; ".join(v["video"] for v in row.get("videos", [])) or "未运行/无录像"
        reason = row.get("reason", row.get("error", "not run"))
        limit = row.get("limitations", LIMIT)
        status = row["status"]
        lines.append(f"| {task} | {status} | {reason} | {media} | {limit} |")
        desc = report["descriptions"][task]
        feishu.append(
            [
                f"{public_task_id(task)} / {task}：{NAMES[task]}",
                f"[{status}] {media}",
                desc["description"],
                f"{desc['completion']} 【本次：{status}；{reason}。{limit}】",
            ]
        )
    if report.get("stopped"):
        lines += ["", "Dispatch stopped: " + report["stopped"]]
    (output / "REVIEW.md").write_text("\n".join(lines) + "\n")
    with (output / "FEISHU.csv").open("w", newline="", encoding="utf-8-sig") as handle:
        csv.writer(handle).writerows(feishu)
    (output / "FEISHU.md").write_text(
        "# 飞书交付（成功/失败录像分开标记；不代表完整资产验收）\n\n"
        + "\n".join(
            "| " + " | ".join(c.replace("|", "/").replace("\n", " ") for c in row) + " |"
            for row in [feishu[0], ["---"] * 4, *feishu[1:]]
        )
        + "\n"
    )


def finish(row, process):
    """Return False only for foundation faults; ordinary task failures continue."""
    row.update(
        exit_code=124 if row.get("timed_out") else process.returncode,
        ended_wall_s=time.time(),
        status="failure",
    )
    folder = Path(row["folder"])
    native = folder / "run" / row["task"] / "expert"
    row["result"] = str(native / "result.json")
    row["videos"] = video_index(folder)
    try:
        row.update(assess_job(folder, row["task"], row["assignment"]))
    except Exception as error:
        row["error"] = f"GPU/result evidence incomplete: {type(error).__name__}: {error}"
        # Missing UUID proof fails closed, even when an error looks task-specific.
        return False
    row["status"] = (
        "success"
        if row["exit_code"] == 0 and row["valid"] and row["outcome"] == "success"
        else "failure"
    )
    row["limitations"] = LIMIT
    return True


def drive(queues, start, complete, persist, *, pause=time.sleep, timeout_s=None):
    """One live process per lane; never retry a task or migrate a stopped lane."""
    active = {}
    while any(queues) or active:
        for lane, queue in enumerate(queues):
            if lane in active:
                row, process, started = active[lane]
                if (
                    timeout_s is not None
                    and process.poll() is None
                    and time.monotonic() - started >= timeout_s
                ):
                    row["timed_out"] = True
                    stop_job(process)
                if process.poll() is not None:
                    del active[lane]
                    if not complete(row, process):
                        for pending in queue:
                            pending["reason"] = "queue stopped: device/runtime identity unavailable"
                        queue.clear()
                    persist()
            if lane not in active and queue:
                row = queue.pop(0)
                try:
                    active[lane] = (row, start(lane, row), time.monotonic())
                except Exception as error:
                    row.update(error=f"dispatch stopped: {type(error).__name__}: {error}")
                    for pending in queue:
                        pending["reason"] = row["error"]
                    queue.clear()
                persist()
        if active:
            pause(1)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tasks", nargs="+", required=True)
    parser.add_argument("--gpu-ids", type=int, nargs=2, required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--isaac-python", type=Path, default=Path(sys.executable))
    parser.add_argument("--planner-python", type=Path)
    parser.add_argument(
        "--graphics-root", type=Path, help="Optional external graphics-library installation"
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cpu-budget", type=int)
    parser.add_argument("--job-timeout-s", type=float, default=3600)
    parser.add_argument("--plan-only", action="store_true")
    args = parser.parse_args(argv)
    tasks = [resolve_task_id(task) for task in args.tasks]
    if len(set(args.gpu_ids)) != 2 or min(args.gpu_ids) < 0:
        parser.error("exactly two distinct physical cards required")
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    cpu = cpu_budget(args.cpu_budget)
    report = {
        "tasks": [],
        "cpu": cpu,
        "source": str(ROOT),
        "plan_only": args.plan_only,
        "acceptance": "pending; expert outcomes only",
        "descriptions": {
            task: {
                "description": NAMES[task],
                "completion": "See the task result and scoring implementation",
            }
            for task in tasks
        },
    }
    for i, task in enumerate(tasks):
        folder = output / task
        folder.mkdir()
        report["tasks"].append(
            {
                "task": task,
                "seed": args.seed,
                "condition": "expert-only",
                "status": "not_run",
                "lane": i % 2,
                "physical_index": args.gpu_ids[i % 2],
                "folder": str(folder),
                "command": episode_command(args, task, args.gpu_ids[i % 2], folder),
            }
        )
    save(output, report)
    if args.plan_only:
        print(f"CPU-only plan ready: {output / 'REVIEW.md'}")
        return 0
    leases, running, logs = {}, [], []

    def start(lane, row):
        gpu, folder = row["physical_index"], Path(row["folder"])
        (folder / "idle-dispatch.txt").write_text(
            idle_gpu(gpu, 512) + require_no_graphics_process(gpu)
        )
        inventory = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=index,uuid,name", "--format=csv,noheader"],
            text=True,
            timeout=20,
        )
        jobenv = environment(folder, args.graphics_root, gpu, cpu["threads_per_pool"])
        jobenv.update(CUDA_DEVICE_ORDER="PCI_BUS_ID", RBENCH_GPU_LOG=str(folder / "supervisor.log"))
        vk_command = (
            str(args.graphics_root / ".cache/system-libs/root/usr/bin/vulkaninfo")
            if args.graphics_root
            else "vulkaninfo"
        )
        vk = subprocess.run(
            [vk_command, "--summary"],
            env=jobenv,
            capture_output=True,
            text=True,
            check=True,
            timeout=90,
        )
        (folder / "vulkan.log").write_text(vk.stdout + vk.stderr)
        assigned = physical_assignment(gpu, inventory, vk.stdout)
        assigned["source_root"] = str(ROOT)
        if lane not in leases:
            lockroot = Path(os.environ.get("TMPDIR", "/tmp")) / "rbench-gpu-leases"
            lockroot.mkdir(parents=True, exist_ok=True)
            lease = (lockroot / (normalize_uuid(assigned["physical_uuid"]) + ".lock")).open("a+")
            try:
                fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BaseException:
                lease.close()
                raise
            leases[lane] = (lease, assigned["physical_uuid"])
        elif leases[lane][1] != assigned["physical_uuid"]:
            raise RuntimeError("physical GPU UUID changed within queue")
        dump(folder / "gpu-assignment.json", assigned)
        jobenv["RBENCH_GPU_ASSIGNMENT"] = str(folder / "gpu-assignment.json")
        log = (folder / "supervisor.log").open("x")
        logs.append(log)
        process = subprocess.Popen(
            ["taskset", "--cpu-list", ",".join(map(str, cpu["affinities"][lane])), *row["command"]],
            cwd=ROOT,
            env=jobenv,
            stdout=log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        running.append(process)
        row.update(
            status="running",
            assignment=assigned,
            started_wall_s=time.time(),
            supervisor_pid=process.pid,
        )
        return process

    def complete(row, process):
        stop_job(process)
        return finish(row, process)

    try:
        drive(
            [[r for r in report["tasks"] if r["lane"] == lane] for lane in range(2)],
            start,
            complete,
            lambda: save(output, report),
            timeout_s=args.job_timeout_s,
        )
    except BaseException as error:
        report["stopped"] = f"{type(error).__name__}: {error}"
    finally:
        for process in running:
            stop_job(process)
        for log in logs:
            log.close()
        for lease, _ in leases.values():
            lease.close()
        for row in report["tasks"]:
            if row["status"] == "running":
                row.update(status="failure", error="interrupted; inspect retained partial evidence")
                row["videos"] = video_index(Path(row["folder"]))
        save(output, report)
    return (
        0
        if all(row["status"] == "success" for row in report["tasks"]) and "stopped" not in report
        else 1
    )


if __name__ == "__main__":
    raise SystemExit(main())
