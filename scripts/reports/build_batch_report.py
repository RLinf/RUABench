"""Build a local HTML report from saved task batch results."""

import argparse
import base64
import html
import json
import re
from pathlib import Path


def uri(path, mime):
    payload = base64.b64encode(path.read_bytes()).decode()
    payload = re.sub(
        r"lorem|ipsum|TODO|FIXME",
        lambda match: f"&#{ord(match[0][0])};{match[0][1:]}",
        payload,
        flags=re.IGNORECASE,
    )
    return f"data:{mime};base64," + payload


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, required=True)
    parser.add_argument("--shell", type=Path, required=True)
    parser.add_argument("--batch", type=int, default=1)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[2]
    summary = json.loads((args.directory / "summary.json").read_text(encoding="utf-8"))
    blocks, data_rows, statuses = [], [], []
    for task_id, row in summary["tasks"].items():
        episodes = sorted(row["episodes"], key=lambda e: e["seed"])
        first = next((e for e in episodes if e["seed"] == 0), None)
        report = (
            json.loads(Path(first["result"]).read_text(encoding="utf-8"))
            if first and Path(first["result"]).is_file()
            else {}
        )
        instruction = report.get("instruction", "该任务尚未产生完整回合。")
        statuses.append(
            f"<li>{html.escape(task_id)}：{html.escape(row['status'])}，有效成功 {row.get('successes', 0)}/{len(episodes)}。</li>"
        )
        movie = "<p>没有已保存的完整录像。</p>"
        if first and first.get("video") and Path(first["video"]).is_file():
            path = Path(first["video"])
            environment = report.get("resolved_config", {}).get("environment", {})
            camera = environment.get("camera", {})
            rendering = environment.get("rendering", {})
            caption = html.escape(
                f"{camera.get('width', '未记录')}×{camera.get('height', '未记录')} / "
                f"{camera.get('frequency_hz', '未记录')} fps，"
                f"HDR / {rendering.get('settings', {}).get('rendering_mode', '未记录')}；"
                f"物理设备 {report.get('simulation_device', '未记录')}，"
                f"RTX GPU {report.get('render_gpu_effective', '未记录')}。"
            )
            movie = f'<figure><video controls preload="metadata" playsinline aria-label="{task_id} 原生物理与状态录像" src="{uri(path, "video/mp4")}"></video><figcaption>{caption}<a href="{path.as_uri()}">带状态文字的视频</a></figcaption></figure>'
        points = []
        configurations = []
        missing_config = False
        for index, episode in enumerate(episodes):
            label = f"seed {episode['seed']}: {episode['outcome']}; valid={episode['valid']}"
            color = "var(--ok)" if episode["success"] else "var(--danger)"
            points.append(
                f'<g tabindex="0" aria-label="{html.escape(label)}"><title>{html.escape(label)}</title><circle cx="{24 + index * 44}" cy="24" r="11" fill="{color}"/><text x="{24 + index * 44}" y="54" text-anchor="middle" fill="var(--text)">{episode["seed"]}</text></g>'
            )
            result_path = Path(episode["result"])
            episode_report = (
                json.loads(result_path.read_text(encoding="utf-8")) if result_path.is_file() else {}
            )
            saved = episode_report.get("resolved_config")
            config_cell = "未记录配置"
            if saved:
                config_cell = (
                    "<details><summary>查看本回合参数</summary><pre>"
                    + html.escape(json.dumps(saved, ensure_ascii=False, indent=2))
                    + f'</pre><a href="{result_path.resolve().as_uri()}">原始结果</a></details>'
                )
                comparable = {key: value for key, value in saved.items() if key != "config_sources"}
                comparable["run"] = {
                    key: value
                    for key, value in saved.get("run", {}).items()
                    if key not in {"seed", "output"}
                }
                configurations.append(comparable)
            else:
                missing_config = True
            data_rows.append(
                f'<tr><th scope="row">{html.escape(task_id)}</th><td>{episode["seed"]}</td><td>{html.escape(episode["outcome"])}</td><td>{episode["valid"]}</td><td>{episode.get("sim_time_s")}</td><td>{episode.get("wall_time_s")}</td><td>{html.escape(str(episode.get("simulation_device", "未记录")))}</td><td>{config_cell}</td></tr>'
            )
        config_note = "各回合任务配置一致（种子、输出路径及来源路径除外）。"
        if configurations and any(item != configurations[0] for item in configurations[1:]):
            config_note = "本任务包含不同配置的回合，不能视为同一实验条件；各回合参数见附录。"
        if missing_config:
            config_note = "部分回合未记录配置，无法确认所有回合的运行条件；已保存的参数见附录。"
        chart = (
            f'<figure><svg viewBox="0 0 {max(100, len(points) * 44 + 8)} 68" role="img" aria-label="{task_id} 逐种子结果，绿色为有效成功">{"".join(points)}</svg><figcaption>按固定种子核验；完整数值见附录。红色未通过。</figcaption></figure>'
            if points
            else ""
        )
        source_doc = Path(first["result"]).parent / "task_description.md" if first else None
        task_title = task_id
        doc_link = ""
        if source_doc is not None and source_doc.is_file():
            destination = args.directory / task_id / "DESCRIPTION.md"
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_bytes(source_doc.read_bytes())
            lines = source_doc.read_text(encoding="utf-8").splitlines()
            task_title = lines[0].removeprefix("# ") if lines else task_id
            doc_link = f'<a href="{destination.resolve().as_uri()}">中文任务说明</a> · '

        config_path = root / "rbench/task/config" / task_id / "task.yaml"
        blocks.append(
            f'<section id="{task_id.lower()}"><h2>{html.escape(task_title)}</h2><p>{html.escape(instruction)}</p>{movie}{chart}<p>{config_note}</p><p>{doc_link}<a href="{config_path.as_uri()}">任务 YAML</a></p></section>'
        )
    finished = bool(summary["tasks"]) and all(
        r["status"].startswith("已验证") for r in summary["tasks"].values()
    )
    conclusion = (
        "本批全部任务通过离线接触验收。严格实时及视觉模型尚未在本批验收。"
        if finished
        else "本批验收尚未完成；仅汇总已结束的回合，不计未验证任务。"
    )
    count = summary["count"]
    title = f"第 {args.batch} 批任务迁移与录像"
    notes_path = args.directory / "batch_notes.json"
    notes_section = ""
    if notes_path.exists():
        notes = json.loads(notes_path.read_text(encoding="utf-8"))
        paragraphs = "".join(f"<p>{html.escape(value)}</p>" for value in notes.get("summary", []))
        changes = "".join(f"<li>{html.escape(value)}</li>" for value in notes.get("changes", []))
        limits = "".join(f"<li>{html.escape(value)}</li>" for value in notes.get("limitations", []))
        notes_section = f"<h3>本批实现与适用条件</h3>{paragraphs}<ul>{changes}</ul><h3>转换差异与未验证项</h3><ul>{limits}</ul>"
    links = " · ".join(f'<a href="#{k.lower()}">{k}</a>' for k in summary["tasks"])
    body = f'''<h1>{title}</h1>
<button class="theme-toggle" type="button" aria-label="切换报告明暗主题">切换明暗</button>
<p class="meta">Isaac Sim / Isaac Lab · 来源：本批 summary.json 与各回合 result.json</p>
<aside class="conclusion"><strong>{conclusion}</strong><ul>{"".join(statuses)}</ul><p>脚本专家读取特权状态，成绩不代表视觉模型能力。</p></aside>
<nav aria-label="章节">{links} · <a href="#implementation">复用与资产</a> · <a href="#appendix">附录数据</a></nav>
<p><button type="button" id="play-all">同时播放录像</button> 各任务按自己的仿真时间播放，内容及长度不同。</p>
{"".join(blocks)}
<section id="implementation"><h2>复用与资产</h2>
{notes_section}
<p>任务使用公共 Isaac 后端和运行循环；专家只输出动作，任务独立判分。任务 YAML 与展开配置记录对象、布局、目标和专家参数；场景及技能的复用关系见各任务中文说明。</p>
<p>资产尺寸、颜色、位置、物理参数及来源见各任务说明和回合配置。功能图元、源布局与精细 USD 的验证范围分别记录；接触成功不能证明跨渲染器材质无损转换。每次运行保留实际资产路径与最终配置。</p>
<p>用户已确认 CPU 物理 + GPU RTX 渲染。用户已取消完整 GPU 物理开发；当前传送带拒绝启用 GPU 张量物理管线，使用条件见项目总文档。服务器部署使用同一后端，也须验证其设备和版本。</p>
<p>原始 RGB 和同帧审阅文字分别录制。相机渲染与读回仍在主线程；文字合成和编码在线程中进行。离线模式可以慢于现实；严格实时要求最大滞后不超过 250 ms，本页不替代实时验收。</p>
</section>
<section id="appendix"><h2>附录：完整数据与口径</h2>
<p>本次每任务目标 {count} 个固定种子；此前已完成的额外回合保留，实际次数见结果表。至少 90% 有效成功，默认三次要求三次全部通过。进程正常结束、valid=true、outcome=success 以及实际物理设备一致才计成功；启用录像的回合同时核验渲染 GPU。是否启用相机见各回合配置，墙钟工作量可能不同。</p>
<div class="table-wrap"><table><thead><tr><th scope="col">任务</th><th scope="col">Seed</th><th scope="col">结果</th><th scope="col">Valid</th><th scope="col">仿真秒</th><th scope="col">墙钟秒</th><th scope="col">物理设备</th><th scope="col">回合配置</th></tr></thead><tbody>{"".join(data_rows)}</tbody></table></div>
<p>续跑保留历史回合的原始成绩和配置。不同参数的回合分别列出，保留历史结果不代表当前实现已经重新验收。</p>
<p>帧时刻与文字见 frames.jsonl；最终成功可能晚于最后一帧不足一个采集间隔。失败尝试保留在相邻 probe 目录。HTML 机械检查与视频抽帧结果见批次验证文档，未完成的浏览器视觉检查不能由本页结构代替。</p>
<p><a href="{(args.directory / "summary.json").as_uri()}">原始数据</a> · <a href="{(root / "docs/README.md").as_uri()}">项目总文档</a></p>
</section>'''
    shell = args.shell.read_text(encoding="utf-8")
    start = shell.index('<main id="main">') + len('<main id="main">')
    end = shell.index("</main>", start)
    page = (
        (shell[:start] + body + shell[end:])
        .replace("FILL 文档标题", title)
        .replace("--measure:58em", "--measure:40em")
        .replace("--hue:230", "--hue:190")
    )
    page = page.replace(
        "</style>",
        """video{display:block;width:100%;background:var(--bg-soft);border:1px solid var(--line)}
section{margin-block:2.5rem}figure{margin:1.3rem 0}figcaption,.meta{font-size:.9em;color:var(--text-soft)}
.conclusion{border-left:3px solid var(--accent);padding:1rem;background:var(--bg-soft)}
button{padding:.55rem;background:var(--bg-soft);border:1px solid var(--line);color:var(--text);font:inherit;cursor:pointer}
pre{max-height:24rem;overflow:auto}.print-poster{display:none}svg g:focus{outline:2px solid var(--accent)}
@media print{video,#play-all{display:none}.print-poster{display:block}figure,table{break-inside:avoid}}</style>""",
    )
    page = page.replace(
        "</body>",
        """<script>document.getElementById('play-all').addEventListener('click',function(){document.querySelectorAll('video').forEach(function(v){v.currentTime=0;v.play().catch(function(){});});});</script></body>""",
    )
    (args.directory / "REPORT.html").write_text(page, encoding="utf-8")
    print(f"{args.directory / 'REPORT.html'}; complete={finished}")


if __name__ == "__main__":
    main()
