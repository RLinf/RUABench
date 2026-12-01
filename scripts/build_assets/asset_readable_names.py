"""Use readable bundle paths; preserve payloads and validate path-only edits."""

import concurrent.futures
import hashlib
import json
import os
import re
import shutil
import time
import traceback
from pathlib import Path

import yaml
from pxr import Ar, Sdf, Usd, UsdUtils

from rbench.env.scene.assets import AssetLibrary
from scripts.build_assets import asset_bulk as bulk
from scripts.build_assets.asset_intake_mvp import _layer_assets, _rewrite_layer_paths
from scripts.build_assets.asset_paths import configure_paths, validate_manifest

ROOT = OUTPUT = None


def configure(root, output):
    global ROOT, OUTPUT
    ROOT, OUTPUT = configure_paths(root, output)


PAT = re.compile(r"(?i)(?<![0-9a-f])[0-9a-f]{12,}(?![0-9a-f])")


def dump(p, v):
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(v, ensure_ascii=False, indent=2) + "\n")


def names(root):
    result = {root: Path(".")}
    for directory, dirs, files in os.walk(root):
        base = Path(directory)
        used = {n.casefold() for n in dirs + files if not PAT.search(n)}
        for n in sorted(dirs + files):
            p = base / n
            new = n
            if PAT.search(n):
                ext = p.suffix if p.is_file() else ""
                stem = n[: -len(ext)] if ext else n
                stem = PAT.sub("", stem).strip("._- ")
                if stem == "package":
                    stem = "source_package"
                if not stem:
                    stem = {
                        ".png": "texture",
                        ".jpg": "texture",
                        ".jpeg": "texture",
                        ".mdl": "material",
                        ".usd": "model",
                        ".usdc": "model",
                        ".usdz": "model",
                        ".json": "source",
                        ".txt": "license",
                    }.get(ext.lower(), "resource")
                new = stem + ext
                i = 2
                while new.casefold() in used:
                    new = f"{stem}_{i:02d}{ext}"
                    i += 1
            used.add(new.casefold())
            result[p] = result[base] / new
    return result


def one(item):
    key = item["key"]
    target = ROOT / item["target"]
    start = time.time()
    result = {"key": key, "target": str(target)}
    try:
        mapping0 = names(target)
        changed = {
            str(p.relative_to(target)): str(v)
            for p, v in mapping0.items()
            if p.is_file() and p.relative_to(target) != v
        }
        if not changed:
            return dict(result, status="unchanged", files_renamed=0, total_s=time.time() - start)
        backup = OUTPUT / "attempts/naming-before" / key
        if backup.exists():
            raise FileExistsError(backup)
        backup.parent.mkdir(parents=True, exist_ok=True)
        target.rename(backup)
        mapping = {
            backup / p.relative_to(target): target / v
            for p, v in mapping0.items()
            if (backup / p.relative_to(target)).is_file()
        }
        target.mkdir(parents=True)
        mdl_alias = {}
        layers = []
        runtime_paths = []

        def resolve_path(layer, p):
            return str(Ar.GetResolver().Resolve(Sdf.ComputeAssetPathRelativeToLayer(layer, p)))

        def mapped(path):
            if Ar.IsPackageRelativePath(path):
                outer, inner = Ar.SplitPackageRelativePathOuter(path)
                return str(mapping[Path(outer)]) + "[" + inner + "]"
            return str(mapping[Path(path)])

        # Copy resources first so all targets resolve when validating layers.
        for old, new in mapping.items():
            new.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(old, new)
        for old, new in mapping.items():
            if old.suffix.lower() in {".usd", ".usda", ".usdc"}:
                layer = Sdf.Layer.FindOrOpen(str(old))
                rewrites = {}
                for p in _layer_assets(layer):
                    resolved = resolve_path(layer, p)
                    if not resolved and p in bulk.RUNTIME:
                        continue
                    if not resolved:
                        raise ValueError(("unresolved", str(old), p))
                    dest = mapped(resolved)
                    if Ar.IsPackageRelativePath(dest):
                        outer, inner = Ar.SplitPackageRelativePathOuter(dest)
                        value = os.path.relpath(outer, new.parent) + "[" + inner + "]"
                    else:
                        value = os.path.relpath(dest, new.parent)
                    rewrites[p] = value
                if any(p != v for p, v in rewrites.items()):
                    clone = Sdf.Layer.CreateAnonymous(".usda")
                    clone.TransferContent(layer)
                    _rewrite_layer_paths(clone, lambda p: rewrites.get(p, p))
                    assert clone.Export(str(new), args={"format": "usda"})
                layers.append((old, new))
                runtime_paths.append(str(new.relative_to(target)))
            elif old.suffix.lower() == ".mdl":
                text = old.read_text()
                changes = {}
                for authored, dep in bulk.mdl_dependencies(str(old), old.read_bytes()):
                    changes[authored] = os.path.relpath(mapping[Path(dep)], new.parent)
                newtext = re.sub(
                    r'"([^"\n]+)"', lambda m: '"' + changes.get(m.group(1), m.group(1)) + '"', text
                )
                if newtext != text:
                    # Reversing these exact resource strings must reproduce every original byte.
                    reverse = {v: k for k, v in changes.items()}
                    assert (
                        re.sub(
                            r'"([^"\n]+)"',
                            lambda m: '"' + reverse.get(m.group(1), m.group(1)) + '"',
                            newtext,
                        )
                        == text
                    )
                    new.write_text(newtext)
                    mdl_alias[str(new)] = hashlib.sha256(old.read_bytes()).hexdigest()
                runtime_paths.append(str(new.relative_to(target)))

        def rebase(v):
            if isinstance(v, dict):
                return {k: rebase(x) for k, x in v.items()}
            if isinstance(v, list):
                return [rebase(x) for x in v]
            if isinstance(v, str) and v and not v.startswith(("http:", "https:")):
                try:
                    p = (backup / v).resolve() if not Path(v).is_absolute() else Path(v)
                    if p.is_relative_to(target):
                        p = backup / p.relative_to(target)
                    if p in mapping:
                        return os.path.relpath(mapping[p], target)
                except (OSError, ValueError):
                    pass
            return v

        metadata_changes = []
        for name in ("asset.json", "metadata.json", "parameters.yaml"):
            old = backup / name
            new = target / name
            if not old.exists():
                continue
            v = (
                yaml.safe_load(old.read_text())
                if name.endswith(".yaml")
                else json.loads(old.read_text())
            )
            w = rebase(v)
            if name == "asset.json":
                w["files"] = sorted(
                    str(p.relative_to(target)) for p in target.rglob("*") if p.is_file()
                )
            if w != v:
                new.write_text(
                    yaml.safe_dump(w, sort_keys=False)
                    if name.endswith(".yaml")
                    else json.dumps(w, ensure_ascii=False, indent=2) + "\n"
                )
                metadata_changes.append(name)
        # Normalize file addresses only; preserve every authored USD value.
        tokens = {}
        for i, (old, new) in enumerate(mapping.items()):
            tokens[str(old)] = tokens[str(new)] = f"resource_{i}"

        def canonical(layer):
            clone = Sdf.Layer.CreateAnonymous(".usda")
            clone.TransferContent(layer)

            def norm(p):
                resolved = resolve_path(layer, p)
                if not resolved and p in bulk.RUNTIME:
                    return "runtime_" + p
                if Ar.IsPackageRelativePath(resolved):
                    outer, inner = Ar.SplitPackageRelativePathOuter(resolved)
                    return tokens[outer] + "[" + inner + "]"
                return tokens[resolved]

            _rewrite_layer_paths(clone, norm)
            return clone.ExportToString()

        for old, new in layers:
            if canonical(Sdf.Layer.FindOrOpen(str(old))) != canonical(
                Sdf.Layer.FindOrOpen(str(new))
            ):
                raise AssertionError(("authored change", str(old)))
        # MDL aliases apply only to source bytes proven to differ solely in resource addresses.
        differences = bulk.audit.diff(
            bulk.snapshot(Usd.Stage.Open(str(backup / "asset.usd"))),
            bulk.snapshot(Usd.Stage.Open(str(target / "asset.usd")), sha_aliases=mdl_alias),
        )
        if differences:
            raise AssertionError(("semantic differences", differences[:5]))
        ls, files, missing = UsdUtils.ComputeAllDependencies(str(target / "asset.usd"))
        bad = [p for p in missing if p not in bulk.RUNTIME]
        deps = [Path(layer.realPath) for layer in ls] + [Path(p) for p in files]
        assert not bad and all(p.is_relative_to(target) for p in deps), ("nonportable", bad)
        AssetLibrary.verify_bundle(target)
        for old, new in mapping.items():
            if old.suffix.lower() not in {".usd", ".usda", ".usdc", ".mdl"} and old.name not in {
                "asset.json",
                "metadata.json",
                "parameters.yaml",
            }:
                assert old.read_bytes() == new.read_bytes()
        portable = OUTPUT / "readable-portable" / key
        shutil.copytree(target, portable)
        stage = Usd.Stage.Open(str(portable / "asset.usd"))
        assert stage and stage.GetDefaultPrim()
        AssetLibrary.verify_bundle(portable)
        assert not any(PAT.search(str(p.relative_to(target))) for p in target.rglob("*"))
        result.update(
            status="passed",
            files_renamed=len(changed),
            mapping=changed,
            runtime_paths_changed=any(a.split("/")[0] != "designs" for a in changed),
            metadata_changes=metadata_changes,
            authored_layers=len(layers),
            semantic_differences=[],
            portable=str(portable),
            backup=str(backup),
            mdl_path_edits=len(mdl_alias),
        )
    except Exception as exc:
        result.update(status="failed", error=str(exc), traceback=traceback.format_exc())
    result["total_s"] = time.time() - start
    dump(OUTPUT / "naming-checks" / f"{key}.json", result)
    return result


def main(argv=None):
    import argparse

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--scope", type=Path)
    p.add_argument("--workers", type=int, default=12)
    args = p.parse_args(argv)
    if args.workers < 1:
        p.error("--workers must be positive")
    configure(args.root, args.output)
    start = time.time()
    items = json.loads(args.manifest.read_text())
    if args.scope:
        items += json.loads(args.scope.read_text()).get("reused", [])
    if len({x["target"] for x in items}) != len(items):
        raise ValueError("Duplicate targets in manifest")
    validate_manifest(items, ROOT, existing_targets=True)
    with concurrent.futures.ProcessPoolExecutor(
        max_workers=args.workers, initializer=configure, initargs=(ROOT, OUTPUT)
    ) as pool:
        results = list(pool.map(one, items))
    dump(OUTPUT / "readable-names.json", {"wall_s": time.time() - start, "results": results})
    return int(any(v["status"] == "failed" for v in results))


if __name__ == "__main__":
    raise SystemExit(main())
