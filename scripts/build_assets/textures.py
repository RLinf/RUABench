"""Share named warehouse textures; direct byte comparisons avoid merging different sources."""

import json
import os
import re
import shutil
from pathlib import Path

from pxr import Sdf, Usd

from scripts.build_assets.package import refresh_dependencies, write_json


def share_resources(root):
    root = Path(root).resolve()
    shared = root / "shared/textures"
    moved, saved = 0, 0
    for manifest in sorted(root.rglob("asset.json")):
        folder = manifest.parent
        meta = json.loads(manifest.read_text(encoding="utf-8"))
        replacements = {}
        originals = []
        for source in sorted((folder / "resources").glob("*")):
            if source.suffix.lower() not in {".png", ".jpg", ".jpeg", ".hdr", ".exr"}:
                continue
            readable = re.sub(r"^v\d+_", "", source.name)
            readable = re.sub(r"_x([0-9a-f]{2})_", lambda m: chr(int(m[1], 16)), readable)
            readable = Path(readable).name
            suffix = source.suffix
            if readable.endswith(suffix + suffix):
                readable = readable[: -len(suffix)]
            target = shared / readable
            if target.exists() and target.read_bytes() != source.read_bytes():
                target = shared / f"{meta['asset_id']}_v{meta['version']}_{readable}"
            if target.exists():
                if target.read_bytes() != source.read_bytes():
                    raise ValueError(f"Distinct named resources conflict: {target}")
                saved += source.stat().st_size
            else:
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(source, target)
            replacements[source.relative_to(folder).as_posix()] = os.path.relpath(
                target, folder
            ).replace("\\", "/")
            originals.append(source)
        if not replacements:
            continue
        stage = Usd.Stage.Open((folder / meta["usd"]).as_posix())
        for prim in stage.Traverse():
            for attr in prim.GetAttributes():
                value = attr.Get()
                if isinstance(value, Sdf.AssetPath) and value.path in replacements:
                    attr.Set(Sdf.AssetPath(replacements[value.path]))
        stage.GetRootLayer().Save()

        def rewrite(value):
            if isinstance(value, dict):
                return {k: rewrite(v) for k, v in value.items()}
            if isinstance(value, list):
                return [rewrite(v) for v in value]
            return replacements.get(value, value) if isinstance(value, str) else value

        for key in ("render_materials", "lighting"):
            if key in meta:
                meta[key] = rewrite(meta[key])
        # Only newly generated resource copies are removed, after their shared copies are durable.
        for source in originals:
            source.unlink()
        meta["files"] = sorted(
            p.relative_to(folder).as_posix()
            for p in folder.rglob("*")
            if p.is_file() and p.name != "asset.json"
        )
        write_json(manifest, meta)
        refresh_dependencies(manifest)
        moved += len(originals)
    return {"resource_copies_replaced": moved, "bytes_saved": saved}


if __name__ == "__main__":
    from rbench.env.scene.assets import asset_root

    print(share_resources(asset_root()))
