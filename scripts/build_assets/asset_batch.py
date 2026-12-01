"""Parallel offline packaging and equivalence checks using existing USD loaders."""

import argparse
import concurrent.futures
import hashlib
import json
import os
import shutil
import time
import traceback
from pathlib import Path

from pxr import Ar, Sdf, Usd, UsdGeom, UsdPhysics, UsdUtils

from rbench.env.scene.assets import AssetLibrary, AssetResolver, bind_reference, expand_entity
from rbench.env.scene.scene_types import EntitySpec
from rbench.utils.config import read_document
from scripts.build_assets.asset_intake_mvp import _layer_assets, _rewrite_layer_paths, copy_records
from scripts.build_assets.asset_paths import unique_path
from scripts.check_assets.asset_package_audit import canonical_layer, content, diff, snapshot


def digest(data):
    return hashlib.sha256(data).hexdigest()


def dump(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False))


def copy_graph(source, target):
    source = Path(source).resolve()
    target = Path(target).resolve()
    nodes = {}
    edges = {}
    layers = {}

    def visit(key):
        if key in nodes:
            return
        data = content(key)
        nodes[key] = data
        inner = Ar.SplitPackageRelativePathInner(key)[1] if Ar.IsPackageRelativePath(key) else key
        if Path(inner).suffix.lower() in {".usd", ".usda", ".usdc"}:
            layer = Sdf.Layer.FindOrOpen(key)
            if not layer:
                raise ValueError("Unreadable layer " + key)
            layers[key] = layer
            edges[key] = {}
            for authored in _layer_assets(layer):
                resolved = str(
                    Ar.GetResolver().Resolve(Sdf.ComputeAssetPathRelativeToLayer(layer, authored))
                )
                if not resolved:
                    raise FileNotFoundError((key, authored))
                edges[key][authored] = resolved
                visit(resolved)
        elif Path(inner).suffix.lower() == ".mdl":
            import re

            text = data.decode()
            imports = re.findall(r"import\s+([^;]+);", text)
            if (
                any(i not in ("::df::*", "::state::*", "::math::*") for i in imports)
                or "texture_2d(" in text
            ):
                raise ValueError("Unverified MDL dependency " + key)

    visit(str(source / "asset.usd"))
    mapping = {}
    used = set()
    for key in sorted(
        nodes, key=lambda k: (Ar.IsPackageRelativePath(k) or not Path(k).is_relative_to(source), k)
    ):
        if not Ar.IsPackageRelativePath(key) and Path(key).is_relative_to(source):
            rel = Path(key).relative_to(source)
        else:
            inner = (
                Ar.SplitPackageRelativePathInner(key)[1] if Ar.IsPackageRelativePath(key) else key
            )
            rel = (
                Path(
                    "parts"
                    if key in layers
                    else ("materials" if inner.endswith(".mdl") else "textures")
                )
                / Path(inner).name
            )
        rel = unique_path(rel, used)
        used.add(str(rel))
        mapping[key] = target / rel
    if target.exists():
        raise FileExistsError(target)
    target.mkdir(parents=True)
    records = []
    for key, data in nodes.items():
        dest = mapping[key]
        dest.parent.mkdir(parents=True, exist_ok=True)
        rewrites = {
            a: os.path.relpath(mapping[d], dest.parent) for a, d in edges.get(key, {}).items()
        }
        if any(a != b for a, b in rewrites.items()):
            layer = Sdf.Layer.CreateAnonymous()
            layer.TransferContent(layers[key])
            _rewrite_layer_paths(layer, lambda v: rewrites.get(v, v))
            layer.Export(
                str(dest), args={"format": "usda" if data.startswith(b"#usda") else "usdc"}
            )
        else:
            dest.write_bytes(data)
        records.append(
            {
                "source": key,
                "target": str(dest),
                "source_sha256": digest(data),
                "target_sha256": digest(dest.read_bytes()),
                "layer": key in layers,
                "rewrites": rewrites,
            }
        )
    return records, mapping


def process(item, root, out):
    start = time.perf_counter()
    source = root / item["source"]
    target = root / item["target"]
    result = dict(item)
    try:
        records, mapping = copy_graph(source, target)
        copy_records(
            source,
            target,
            item["asset_id"],
            item["category"],
            item["family"],
            item["variant"],
            item["version"],
            {Path(k): v for k, v in mapping.items()},
        )
        result["packaging_s"] = time.perf_counter() - start
        canonical = {}
        for i, r in enumerate(records):
            token = f"layer_{i}.usd" if r["layer"] else "blob_" + r["source_sha256"]
            canonical[r["source"]] = canonical[r["target"]] = token
        authored = []
        for r in records:
            if r["layer"] and canonical_layer(
                Sdf.Layer.FindOrOpen(r["source"]), canonical
            ) != canonical_layer(Sdf.Layer.FindOrOpen(r["target"]), canonical):
                authored.append(r["source"])
        if authored:
            raise AssertionError(("authored layer differences", authored))
        portable = out / "portable-library" / item["key"]
        shutil.copytree(target, portable)
        a = Usd.Stage.Open(str(source / "asset.usd"))
        b = Usd.Stage.Open(str(portable / "asset.usd"))
        sa, sb = snapshot(a), snapshot(b)
        changes = diff(sa, sb)
        if changes:
            raise AssertionError(("semantic differences", changes[:10]))
        ls, files, missing = UsdUtils.ComputeAllDependencies(str(portable / "asset.usd"))
        deps = [Path(layer.realPath).resolve() for layer in ls] + [Path(f).resolve() for f in files]
        if missing or not all(p.is_relative_to(portable) for p in deps):
            raise AssertionError(("nonportable", missing, [str(p) for p in deps]))
        assert (source / "parameters.yaml").read_bytes() == (
            target / "parameters.yaml"
        ).read_bytes()
        if (source / "metadata.json").exists():
            assert (source / "metadata.json").read_bytes() == (
                target / "metadata.json"
            ).read_bytes()
        AssetLibrary.verify_bundle(portable)
        entity = expand_entity(
            {
                "entity_id": "sample",
                "role": "static",
                "position": [0, 0, 0.8],
                "asset": str(portable / "parameters.yaml"),
            },
            str(out / "fixture.yaml"),
            read_document,
        )
        resolved = AssetResolver().resolve(
            EntitySpec(
                entity["entity_id"],
                entity["role"],
                entity["asset_id"],
                tuple(entity["position"]),
                entity["parameters"],
            ),
            files=True,
        )
        test = Usd.Stage.CreateInMemory()
        bind_reference(test, "/Sample", resolved.usd_path, position=(0, 0, 0.8))
        assert test.GetPrimAtPath("/Sample")
        box = (
            UsdGeom.BBoxCache(
                Usd.TimeCode.Default(),
                [UsdGeom.Tokens.default_, UsdGeom.Tokens.render],
                useExtentsHint=False,
            )
            .ComputeWorldBound(a.GetDefaultPrim())
            .ComputeAlignedRange()
        )
        result.update(
            status="passed",
            semantic_differences=changes,
            authored_layer_differences=authored,
            recipe_byte_identical=True,
            metadata_byte_identical=True,
            portable=str(portable),
            layers=len(ls),
            colliders=sum(p.HasAPI(UsdPhysics.CollisionAPI) for p in b.Traverse()),
            prims=len(sb["prims"]),
            bounds=[list(box.GetMin()), list(box.GetMax())],
            loader_kind=resolved.kind,
            dependencies=records,
        )
    except Exception as exc:
        result.update(status="failed", error=str(exc), traceback=traceback.format_exc())
    result["total_s"] = time.perf_counter() - start
    result["static_s"] = result["total_s"] - result.get("packaging_s", 0)
    dump(out / "checks" / f"{item['key']}.json", result)
    return result


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--workers", type=int, default=12)
    a = p.parse_args()
    a.root = a.root.resolve()
    a.output = a.output.resolve()
    a.output.mkdir(parents=True, exist_ok=True)
    items = json.loads(a.manifest.read_text())
    start = time.perf_counter()
    results = []
    with concurrent.futures.ProcessPoolExecutor(max_workers=a.workers) as pool:
        jobs = [pool.submit(process, item, a.root, a.output) for item in items]
        for f in concurrent.futures.as_completed(jobs):
            v = f.result()
            results.append(v)
            print(v["key"], v["status"], round(v["total_s"], 3), v.get("error", ""), flush=True)
    dump(
        a.output / "batch.json",
        {"wall_s": time.perf_counter() - start, "workers": a.workers, "results": results},
    )


if __name__ == "__main__":
    main()
