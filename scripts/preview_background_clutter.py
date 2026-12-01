"""Render short no-policy Isaac episodes and build a clutter review gallery.

Run with the Isaac Python interpreter. A timeout outcome is expected: these are
initial-layout previews, not expert rollouts or success-rate measurements.
"""

import argparse
import html
import json
import subprocess
import sys
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tasks", nargs="+", default=["0", "1", "18", "26", "45", "46", "52"])
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1])
    parser.add_argument("--gpu-id", type=int, default=0)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--gallery-only", action="store_true")
    parser.add_argument("--render-one", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.render_one:
        # Sequential previews on one GPU share compiled shaders, but separate
        # GPUs never write the same cache. All caches stay within the output tree.
        from rbench.env import session
        from rbench.runner import main as run_episode

        cache = (args.output.parent / ".shader-cache" / f"gpu{args.gpu_id}").resolve()
        cache.mkdir(parents=True, exist_ok=True)
        if " " in str(cache):
            raise ValueError("Isaac preview cache requires a path without spaces")
        original = session.texture_cache_kit_args
        session.texture_cache_kit_args = lambda: (
            original()
            + f" --/rtx/shaderDb/shaderCachePath={cache}/shadercache"
            + f" --/rtx/shaderDb/driverShaderCachePath={cache}/nv_shadercache"
        )
        raise SystemExit(
            run_episode(
                [
                    "--task",
                    args.tasks[0],
                    "--seed",
                    str(args.seeds[0]),
                    "--gpu-id",
                    str(args.gpu_id),
                    "--device",
                    "cpu",
                    "--mode",
                    "offline",
                    "--no-expert",
                    "--camera",
                    "--steps",
                    "125",
                    "--output",
                    str(args.output),
                ]
            )
        )
    args.output.mkdir(parents=True, exist_ok=True)
    if not args.gallery_only:
        for task in args.tasks:
            for seed in args.seeds:
                destination = args.output / f"task{task}-seed{seed}"
                if (destination / "result.json").is_file():
                    continue
                if destination.exists():
                    raise RuntimeError(f"Incomplete preview already exists: {destination}")
                command = [
                    sys.executable,
                    "-m",
                    "scripts.preview_background_clutter",
                    "--render-one",
                    "--tasks",
                    task,
                    "--seeds",
                    str(seed),
                    "--gpu-id",
                    str(args.gpu_id),
                    "--output",
                    str(destination),
                ]
                print(f"Rendering task {task}, seed {seed}", flush=True)
                with destination.with_suffix(".log").open("w") as log:
                    subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, timeout=900)
                report = destination / "result.json"
                result = json.loads(report.read_text()) if report.exists() else {}
                if not result.get("valid") or not result.get("video"):
                    raise RuntimeError(f"Preview failed; inspect {destination.with_suffix('.log')}")
    build_gallery(args.output)


def build_gallery(output):
    import cv2

    cards = []
    for path in sorted(output.glob("task*-seed*/result.json")):
        result = json.loads(path.read_text())
        directory = path.parent
        video = directory / "review.mp4"
        cap = cv2.VideoCapture(str(video))
        cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) - 1))
        ok, frame = cap.read()
        cap.release()
        if not ok:
            raise RuntimeError(f"Cannot decode rendered preview: {video}")
        cv2.imwrite(str(directory / "preview.png"), frame)
        name = html.escape(directory.name)
        objects = (
            result.get("sampled_randomization", {}).get("background_clutter", {}).get("objects", [])
        )
        belt_count = sum(item["support"] == "conveyor" for item in objects)
        details = (
            f"{len(objects)} 件杂物：桌面 {len(objects) - belt_count} 件，传送带 {belt_count} 件"
        )
        cards.append(
            f'<article><h2>{name}</h2><p>{details}</p><a href="{name}/preview.png">'
            f'<img src="{name}/preview.png"></a><video controls preload="none" '
            f'src="{name}/review.mp4" poster="{name}/preview.png"></video></article>'
        )
    (output / "index.html").write_text(
        '<!doctype html><meta charset="utf-8"><title>随机杂物预览</title>'
        "<style>body{background:#17202b;color:#eee;font:16px sans-serif;margin:24px}"
        "main{display:grid;grid-template-columns:repeat(auto-fit,minmax(480px,1fr));gap:24px}"
        "img,video{width:100%}article{background:#263342;padding:16px;border-radius:12px}</style>"
        "<h1>随机杂物 · Isaac 原生预览</h1><p>无策略的短时初始场景预览，不代表任务成功验收。"
        "点击图片查看原图，下方可播放短视频。</p><main>" + "".join(cards) + "</main>"
    )


if __name__ == "__main__":
    main()
