"""Build a local review gallery from actual native task preview exports."""

import argparse
import html
import json
from pathlib import Path


def build(root):
    cards = []
    for manifest in sorted(root.glob("*/asset_bindings.json")):
        row = json.loads(manifest.read_text(encoding="utf-8"))
        task_id = html.escape(row["task_id"])
        folder = html.escape(manifest.parent.name, quote=True)
        omissions = "; ".join(f"{item['entity']}: {item['reason']}" for item in row["omissions"])
        image = (
            f'<img loading="lazy" src="{folder}/agent.png" alt="{task_id} agent view">'
            if (manifest.parent / "agent.png").is_file()
            else "<p>Render pending</p>"
        )
        cards.append(
            f'<article><h2>{task_id}</h2>{image}<p>{html.escape(omissions)}</p><a href="{folder}/asset_bindings.json">Scene evidence</a> · <a href="{folder}/resolved_config.json">Resolved configuration</a></article>'
        )
    (root / "index.html").write_text(
        """<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width"><title>RBench warehouse task review</title>
<style>body{font:16px system-ui;margin:24px;background:#f2f3f5;color:#20242b}main{display:grid;grid-template-columns:repeat(auto-fit,minmax(360px,1fr));gap:20px}article{padding:16px;background:white;border-radius:8px}img{width:100%;height:auto}input{padding:10px;margin:12px 0 24px;width:300px}h2{margin:0 0 12px}a{color:#245dac}</style>
<h1>RBench warehouse task review</h1><p>Static task previews from the supplied directory. The gallery does not determine which renderer produced each image. Task mechanisms are shown at declared initial poses; omitted components are listed per task. These previews do not establish physics or task success.</p><input id="filter" placeholder="Filter by task ID" aria-label="Filter tasks"><main>"""
        + "\n".join(cards)
        + """</main><script>document.querySelector('#filter').addEventListener('input',e=>{for(const card of document.querySelectorAll('article'))card.hidden=!card.querySelector('h2').textContent.toLowerCase().includes(e.target.value.toLowerCase())})</script></html>""",
        encoding="utf-8",
    )
    return len(cards)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    print(f"Wrote {build(args.root)} task cards to {args.root / 'index.html'}")


if __name__ == "__main__":
    main()
