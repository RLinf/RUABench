"""Offline bulk USD dependency localization, preserving composition and recipes."""

import json
import os
import posixpath
import re
import shutil
import time
import traceback
from pathlib import Path

import yaml
from pxr import Ar, Sdf, Usd, UsdGeom, UsdPhysics, UsdUtils

from rbench.env.scene.assets import AssetLibrary, AssetResolver, bind_reference, expand_entity
from rbench.env.scene.scene_types import EntitySpec
from rbench.utils.config import read_document
from scripts.build_assets.asset_batch import digest, dump
from scripts.build_assets.asset_intake_mvp import _layer_assets, _rewrite_layer_paths
from scripts.build_assets.asset_paths import RuntimeMaterials, mdl_root, unique_path
from scripts.check_assets import asset_package_audit as audit

RUNTIME = RuntimeMaterials()


def snapshot(stage, *, sha_aliases=None):
    return audit.snapshot(stage, runtime_paths=RUNTIME, sha_aliases=sha_aliases)


def rebase(v, source, target, mapping):
    if isinstance(v, dict):
        return {k: rebase(x, source, target, mapping) for k, x in v.items()}
    if isinstance(v, list):
        return [rebase(x, source, target, mapping) for x in v]
    if isinstance(v, str) and v and not Path(v).is_absolute():
        try:
            p = (source / v).resolve()
            if p.is_file():
                return os.path.relpath(mapping.get(str(p), p), target)
        except (OSError, ValueError):
            pass
    return v


def mdl_dependencies(key, data):
    text = re.sub(r"/\*.*?\*/|//[^\n]*", "", data.decode(), flags=re.S)
    for imp in re.findall(r"import\s+([^;]+);", text):
        bits = imp.strip(":").split("::")
        top = bits[0]
        if top not in {
            "anno",
            "base",
            "df",
            "math",
            "state",
            "tex",
            "OmniPBR",
            "OmniGlass",
            "nvidia",
        }:
            raise ValueError("Unverified MDL import " + imp)
        if top == "nvidia" and not (mdl_root() / "mdl" / ("/".join(bits[:-1]) + ".mdl")).is_file():
            raise FileNotFoundError("SDK MDL " + imp)
    refs = re.findall(
        r'\b(?:texture_2d|texture_3d|texture_cube|light_profile|bsdf_measurement)\s*\(\s*"([^"\n]+)"',
        text,
    )
    out = []
    for path in refs:
        if Ar.IsPackageRelativePath(key):
            outer, inner = Ar.SplitPackageRelativePathOuter(key)
            resolved = (
                outer
                + "["
                + posixpath.normpath(posixpath.join(posixpath.dirname(inner), path))
                + "]"
            )
        else:
            resolved = str((Path(key).parent / path).resolve())
        out.append((path, resolved))
    return out


def copy_graph(source, target, entry):
    nodes = {}
    edges = {}
    layers = {}
    runtime = set()
    mdls = {}

    def visit(key):
        if key in nodes:
            return
        data = audit.content(key)
        nodes[key] = data
        inner = Ar.SplitPackageRelativePathInner(key)[1] if Ar.IsPackageRelativePath(key) else key
        if Path(inner).suffix.lower() in {".usd", ".usda", ".usdc"}:
            layer = Sdf.Layer.FindOrOpen(key)
            if not layer:
                raise ValueError("Unreadable USD " + key)
            layers[key] = layer
            edges[key] = {}
            for authored in _layer_assets(layer):
                resolved = str(
                    Ar.GetResolver().Resolve(Sdf.ComputeAssetPathRelativeToLayer(layer, authored))
                )
                if not resolved and authored in RUNTIME:
                    runtime.add(authored)
                    continue
                if not resolved:
                    raise FileNotFoundError((key, authored))
                edges[key][authored] = resolved
                visit(resolved)
        elif Path(inner).suffix.lower() == ".mdl":
            mdls[key] = mdl_dependencies(key, data)
            for _, dep in mdls[key]:
                visit(dep)

    visit(str(source / entry))
    mapping = {}
    external = [
        str(Path(k).parent)
        for k in nodes
        if not Ar.IsPackageRelativePath(k) and not Path(k).is_relative_to(source)
    ]
    common = Path(os.path.commonpath(external)) if external else source
    package_names = {}
    for key in sorted(nodes):
        if key == str(source / entry):
            rel = Path("asset.usd")
        elif Ar.IsPackageRelativePath(key):
            outer, inner = Ar.SplitPackageRelativePathOuter(key)
            if outer not in package_names:
                package_names[outer] = unique_path(Path(Path(outer).stem), package_names.values())
            rel = Path("parts") / package_names[outer] / inner
        elif Path(key).is_relative_to(source):
            rel = Path(key).relative_to(source)
        else:
            rel = Path("parts/external") / Path(key).relative_to(common)
        mapping[key] = target / rel
    assert len(set(mapping.values())) == len(mapping)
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
            clone = Sdf.Layer.CreateAnonymous()
            clone.TransferContent(layers[key])
            _rewrite_layer_paths(clone, lambda p: rewrites.get(p, p))
            # Text serialization avoids USDC quaternion compression changing signed zeros.
            if not clone.Export(str(dest), args={"format": "usda"}):
                raise RuntimeError("Export failed")
        else:
            dest.write_bytes(data)
        if key in mdls:
            for authored, dependency in mdls[key]:
                if (dest.parent / authored).resolve() != mapping[dependency].resolve():
                    raise AssertionError("MDL resource layout changed")
        records.append(
            {
                "source": key,
                "target": str(dest),
                "source_sha256": digest(data),
                "target_sha256": digest(dest.read_bytes()),
                "layer": key in layers,
                "rewrites": rewrites,
                "mdl_resources": mdls.get(key, []),
            }
        )
    return records, mapping, runtime


def canonical(layer, mapping):
    clone = Sdf.Layer.CreateAnonymous(".usda")
    clone.TransferContent(layer)

    def normalize(p):
        if not p:
            return p
        resolved = str(Ar.GetResolver().Resolve(Sdf.ComputeAssetPathRelativeToLayer(layer, p)))
        if not resolved and p in RUNTIME:
            return "runtime_" + p
        key = resolved if Ar.IsPackageRelativePath(resolved) else str(Path(resolved).resolve())
        if key not in mapping:
            raise AssertionError(("unmapped path", layer.realPath, p, key))
        return mapping[key]

    _rewrite_layer_paths(clone, normalize)
    return clone.ExportToString()


def process(item, root, out):
    start = time.perf_counter()
    source = (root / item["source"]).resolve()
    target = (root / item["target"]).resolve()
    result = dict(item)
    try:
        original = json.loads((source / "asset.json").read_text())
        entry = original.get("usd") or "asset.usd"
        records, mapping, runtime = copy_graph(source, target, entry)
        for name in ("parameters.yaml", "metadata.json"):
            if (source / name).is_file():
                shutil.copy2(source / name, target / name)
        recipe_equal = True
        recipe_changes = []
        if (source / "parameters.yaml").is_file():
            d = yaml.safe_load((source / "parameters.yaml").read_text())
            for field in ("usd_path", "visual_usd_path"):
                if field in d.get("parameters", {}):
                    old = d["parameters"][field]
                    resolved = str((source / old).resolve())
                    if resolved not in mapping:
                        raise ValueError("Recipe dependency absent from USD graph " + resolved)
                    new = os.path.relpath(mapping[resolved], target)
                    if old != new:
                        d["parameters"][field] = new
                        recipe_changes.append({"field": field, "before": old, "after": new})
            if recipe_changes:
                (target / "parameters.yaml").write_text(yaml.safe_dump(d, sort_keys=False))
                recipe_equal = False
        meta = rebase(original, source, target, mapping)
        meta.update(
            asset_id=item["asset_id"],
            version=item["version"],
            category=item["category"],
            usd="asset.usd",
        )
        if "units" not in meta:
            source_stage = Usd.Stage.Open(str(source / entry))
            assert UsdGeom.GetStageMetersPerUnit(source_stage) == 1.0
            meta["units"] = "m_kg_s"
            result["registration_units_added_from_source_stage"] = True
        if (target / "parameters.yaml").exists():
            meta["parameters"] = "parameters.yaml"
        else:
            meta.pop("parameters", None)
        meta["files"] = sorted(
            ["asset.json"] + [str(p.relative_to(target)) for p in target.rglob("*") if p.is_file()]
        )
        meta["dependencies"] = sorted(
            str(p.relative_to(target)) for p in mapping.values() if p != target / "asset.usd"
        )
        # Preserve source acceptance as source evidence; candidate acceptance lives in the external report.
        dump(target / "asset.json", meta)
        result["packaging_s"] = time.perf_counter() - start
        cm = {}
        for i, r in enumerate(records):
            token = f"layer_{i}.usd" if r["layer"] else "blob_" + r["source_sha256"]
            cm[r["source"]] = cm[r["target"]] = token
        authored = [
            r["source"]
            for r in records
            if r["layer"]
            and canonical(Sdf.Layer.FindOrOpen(r["source"]), cm)
            != canonical(Sdf.Layer.FindOrOpen(r["target"]), cm)
        ]
        if authored:
            raise AssertionError(("authored layer differences", authored))
        portable = out / "portable-library" / item["key"]
        shutil.copytree(target, portable)
        a = Usd.Stage.Open(str(source / entry))
        b = Usd.Stage.Open(str(portable / "asset.usd"))
        sa, sb = snapshot(a), snapshot(b)
        changes = audit.diff(sa, sb)
        if changes:
            raise AssertionError(("semantic differences", changes[:10]))
        ls, files, missing = UsdUtils.ComputeAllDependencies(str(portable / "asset.usd"))
        unresolved = [p for p in missing if p not in RUNTIME]
        deps = [Path(layer.realPath).resolve() for layer in ls] + [Path(p).resolve() for p in files]
        if unresolved or not all(p.is_relative_to(portable) for p in deps):
            raise AssertionError(
                (
                    "nonportable",
                    unresolved,
                    [str(p) for p in deps if not p.is_relative_to(portable)],
                )
            )
        for r in records:
            local = portable / Path(r["target"]).relative_to(target)
            if digest(local.read_bytes()) != r["target_sha256"]:
                raise AssertionError("Relocation changed bytes")
            for authored, dep in r.get("mdl_resources", []):
                if digest((local.parent / authored).read_bytes()) != digest(audit.content(dep)):
                    raise AssertionError("MDL texture mismatch")
        AssetLibrary.verify_bundle(portable)
        if (portable / "parameters.yaml").exists():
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
            kind = resolved.kind
            usd = resolved.usd_path
        else:
            kind = "visual_only"
            usd = portable / "asset.usd"
        test = Usd.Stage.CreateInMemory()
        bind_reference(test, "/Sample", usd, position=(0, 0, 0.8))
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
            recipe_byte_identical=recipe_equal,
            recipe_path_changes=recipe_changes,
            metadata_byte_identical=not (source / "metadata.json").exists()
            or (source / "metadata.json").read_bytes() == (target / "metadata.json").read_bytes(),
            portable=str(portable),
            layers=len(ls),
            colliders=sum(p.HasAPI(UsdPhysics.CollisionAPI) for p in b.Traverse()),
            prims=len(sb["prims"]),
            bounds=[list(box.GetMin()), list(box.GetMax())],
            loader_kind=kind,
            dependencies=records,
            runtime_mdl={
                k: {"path": str(RUNTIME[k]), "sha256": audit.sha(RUNTIME[k])}
                for k in set(missing) | runtime
                if k in RUNTIME
            },
            entry_before=entry,
        )
    except Exception as exc:
        result.update(status="failed", error=str(exc), traceback=traceback.format_exc())
    result["total_s"] = time.perf_counter() - start
    result["static_s"] = result["total_s"] - result.get("packaging_s", 0)
    dump(out / "checks" / f"{item['key']}.json", result)
    return result


def main(argv=None):
    import argparse
    from concurrent.futures import ProcessPoolExecutor
    from functools import partial

    from scripts.build_assets.asset_paths import configure_paths, validate_manifest

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=12)
    args = parser.parse_args(argv)
    if args.workers < 1:
        parser.error("--workers must be positive")
    root, output = configure_paths(args.root, args.output)
    items = validate_manifest(json.loads(args.manifest.read_text()), root)
    start = time.perf_counter()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        results = list(pool.map(partial(process, root=root, out=output), items))
    dump(
        output / "batch.json",
        {"results": results, "workers": args.workers, "wall_s": time.perf_counter() - start},
    )
    return int(any(row["status"] != "passed" for row in results))


if __name__ == "__main__":
    raise SystemExit(main())
