"""Package only primary expert videos, results and portable review tables."""

import argparse
import csv
import hashlib
import io
import json
import zipfile
from pathlib import Path

from rbench.task.registry import TASK_CATALOGUE, public_task_id
from rbench.task.registry import TASK_NUMBERS as TASK_NUMBERS

NAMES = {row["task_id"]: row["name"] for row in TASK_CATALOGUE}


def video_index(folder):
    """Retain failures and partial media; never infer success from a video filename."""
    videos = []
    for path in sorted(Path(folder).rglob("review.mp4")):
        timeline = path.with_name("frames.jsonl")
        frames = []
        errors = []
        if timeline.exists():
            for line in timeline.read_text().splitlines():
                try:
                    frames.append(json.loads(line))
                except json.JSONDecodeError:
                    errors.append("partial timeline line")
        if not frames or not path.stat().st_size:
            errors.append("empty video/timeline")
        try:
            import imageio.v2 as imageio

            reader = imageio.get_reader(path)
            try:
                count = reader.count_frames()
                if count != len(frames):
                    errors.append(f"encoded/timeline frame mismatch: {count}/{len(frames)}")
                for index in {0, count - 1}:
                    if index >= 0:
                        reader.get_data(index)
            finally:
                reader.close()
        except Exception as error:
            errors.append(f"video decode failed: {type(error).__name__}: {error}")
        videos.append(
            {
                "video": str(path),
                "timeline": str(timeline),
                "case_result": str(path.with_name("result.json"))
                if path.with_name("result.json").exists()
                else None,
                "events": str(path.with_name("events.jsonl"))
                if path.with_name("events.jsonl").exists()
                else None,
                "frames": len(frames),
                "start_sim_time_s": frames[0]["sim_time_s"] if frames else None,
                "end_sim_time_s": frames[-1]["sim_time_s"] if frames else None,
                "errors": errors,
                "human_review": "pending; inspect whole action, contacts and final state",
            }
        )
    return videos


def package(batch, target):
    report = json.loads((batch / "summary.json").read_text())
    rows = report["tasks"]
    entries, manifest, table = {}, [], [["编号与名称", "图片/视频", "任务描述", "完成条件"]]
    summary = [
        "# 首轮专家覆盖：主录像审阅包",
        "",
        "任务成功不等于完整资产验收；物理反例、全行程、多 seed 与人工接触审核不在本包中。",
        "",
        "| 任务 | 状态 | 实际结果/原因 | 主录像 | 验收限制 |",
        "| --- | --- | --- | --- | --- |",
    ]
    for row in rows:
        task, status = row["task"], row["status"]
        reason = row.get("reason") or row.get("error") or row.get("outcome") or "未运行"
        media = "未运行：派发时 GPU 繁忙" if status == "not_run" else ""
        if status != "not_run":
            videos = [v for v in row.get("videos", []) if Path(v["video"]).parent.name == "expert"]
            if len(videos) != 1 or videos[0].get("errors"):
                raise ValueError(f"missing/invalid primary video: {task}")
            source = Path(videos[0]["video"])
            result_path = source.with_name("result.json")
            result = json.loads(result_path.read_text())
            actual = (
                "success"
                if result["valid"] is True and result["outcome"] == "success"
                else "failure"
            )
            if actual != status:
                raise ValueError(f"result/label mismatch: {task}")
            reason = result["task_result"]["reason"] or result["outcome"]
            media = f"videos/{actual}/task-{TASK_NUMBERS[task]:02d}_{task}.mp4"
            entries[media] = source
            entries[f"results/{task}/result.json"] = result_path
            manifest.append(
                {
                    "task": task,
                    "status": actual,
                    "valid": result["valid"],
                    "outcome": result["outcome"],
                    "reason": reason,
                    "sim_time_s": result["sim_time_s"],
                    "video": media,
                    "source_video": str(source),
                    "source_result": str(result_path),
                    "sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
                }
            )
        limit = row.get(
            "limitations", "seed 0 only; video review pending; not full asset acceptance"
        )
        desc = report["descriptions"][task]
        table.append(
            [
                f"{public_task_id(task)} / {task}：{NAMES[task]}",
                f"[{status}] {media}",
                desc["description"],
                f"{desc['completion']} 【实际：{status}；{reason}。{limit}】",
            ]
        )
        safe_reason = reason.replace("\n", " ").replace("|", "/")
        summary.append(f"| {task} | {status} | {safe_reason} | [{media}]({media}) | {limit} |")
    buffer = io.StringIO(newline="")
    csv.writer(buffer).writerows(table)
    text_entries = {
        "FEISHU.csv": "\ufeff" + buffer.getvalue(),
        "FEISHU.md": "\n".join(
            "| " + " | ".join(c.replace("|", "/").replace("\n", " ") for c in row) + " |"
            for row in [table[0], ["---"] * 4, *table[1:]]
        )
        + "\n",
        "REVIEW.md": "\n".join(summary) + "\n",
        "manifest.json": json.dumps(
            {"source_batch": str(batch), "videos": manifest}, ensure_ascii=False, indent=2
        ),
        "README.txt": "解压后查看 FEISHU.csv（飞书四列）、FEISHU.md 或 REVIEW.md。\n主录像在 videos/success 和 videos/failure；失败录像不是成功示范。\n按本次报告保留任务主录像及其原始result.json，未运行任务单独标记。\n不含postroll、缓存、frozen、planner缓存、诊断请求原包或事件/状态大日志。需要接触细节时回查服务器原证据。\n单seed任务成功不等于完整物理资产验收；人工复核及未验收项仍需跟进。\n",
    }
    with zipfile.ZipFile(target, "x", compression=zipfile.ZIP_STORED, allowZip64=True) as archive:
        for name, source in entries.items():
            archive.write(source, name)
        for name, content in text_entries.items():
            archive.writestr(name, content.encode("utf-8"))
    with zipfile.ZipFile(target) as archive:
        if archive.testzip() is not None:
            raise ValueError("archive CRC verification failed")
        for row in manifest:
            with archive.open(row["video"]) as handle:
                if hashlib.file_digest(handle, "sha256").hexdigest() != row["sha256"]:
                    raise ValueError("archive video hash mismatch")
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = package(args.batch.resolve(), args.output.resolve())
    print(f"{len(result)} primary videos; SHA256/CRC verified: {args.output.resolve()}")


if __name__ == "__main__":
    main()
