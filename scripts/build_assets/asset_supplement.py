"""Complete omitted asset packages without changing runtime loaders or source bundles."""

import concurrent.futures
import hashlib
import json
import os
import re
import shutil
import time
import traceback
from functools import lru_cache
from pathlib import Path

import yaml
from pxr import Sdf, Usd, UsdGeom, UsdPhysics, UsdUtils

from rbench.env.scene.assets import AssetLibrary, AssetResolver, bind_reference, expand_entity
from rbench.env.scene.scene_types import EntitySpec
from rbench.utils.config import read_document
from scripts.build_assets import asset_bulk as bulk
from scripts.build_assets.asset_batch import dump
from scripts.build_assets.asset_paths import configure_paths, validate_manifest

ROOT = OUTPUT = AUDIT = None


def configure(root, output, audit):
    global ROOT, OUTPUT, AUDIT
    ROOT, OUTPUT = configure_paths(root, output)
    AUDIT = Path(audit).resolve() if audit else None


PAT = re.compile(r"(?i)(?<![0-9a-f])[0-9a-f]{12,}(?![0-9a-f])")


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def clean(s):
    return re.sub(r"[^a-z0-9_]+", "_", s.lower()).strip("_")


def new_location(p):
    parts = Path(p).parts
    version = next((x for x in parts if re.fullmatch(r"v\d+(?:-before-static-fit)?", x)), "v1")
    revision = clean(version)
    if "/supported_loop/" in p:
        tail = parts[-1]
        kind = tail if tail in ("carrier", "corner", "lowered_probe") else "loop"
        category, family = {
            "carrier": ("containers", "tray_carrier"),
            "corner": ("mechanisms", "rotary_transfer"),
            "lowered_probe": ("mechanisms", "loop_conveyor"),
            "loop": ("mechanisms", "loop_conveyor"),
        }[kind]
        variant = f"{kind}_{revision}"
    elif "/free_loop/" in p:
        category, family, variant = "mechanisms", "loop_conveyor", "free_" + clean(parts[-1])
    elif "/distractor_can/" in p:
        category, family, variant = "objects", "can", "legacy_distractor_" + revision
    elif "/open_task29/" in p:
        name = parts[-2]
        family = (
            "dispenser_gate"
            if "_gate_" in name
            else ("target_marker" if name == "tabletop_target" else "ball_dispenser")
        )
        category = "objects" if family == "target_marker" else "mechanisms"
        variant = (
            clean(name.removeprefix("side_dropper_").removeprefix("side_gate_")) + "_" + revision
        )
    elif "/task51_flat_tray" in p:
        category, family, variant = (
            "containers",
            "tray",
            "flat_contact_" + parts[-2].split("tray")[-1],
        )
    elif "/task51_golf_dispenser_rotor/" in p:
        category, family, variant = "mechanisms", "dispenser_rotor", "golf_" + revision
    else:
        raise ValueError(p)
    return category, family, variant


def prepare():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    if (OUTPUT / "manifest.json").exists():
        return json.load(open(OUTPUT / "manifest.json"))
    classified = json.load(open(AUDIT / "final-manifest-classification.json"))
    unregistered = json.load(open(AUDIT / "our-unregistered-entries.json"))
    selected = [
        x
        for x in classified
        if x["classification"]
        in ("external_model", "authored_external_surface", "authored_external_font")
        and not x["scene_excluded"]
    ]
    if not selected and not unregistered:
        raise ValueError("Coverage audit selects no packages")
    items = []
    reserved = set()
    for x in selected:
        source = str(Path(x["manifest"]).parent)
        meta = json.load(open(ROOT / x["manifest"]))
        parent = (ROOT / source).parent
        version = (
            max(
                [
                    int(p.name[1:])
                    for p in parent.iterdir()
                    if p.is_dir() and re.fullmatch(r"v\d+", p.name)
                ]
                + [int(meta.get("version", 1))]
            )
            + 1
        )
        while str(parent / f"v{version}") in reserved or (parent / f"v{version}").exists():
            version += 1
        target = parent / f"v{version}"
        reserved.add(str(target))
        items.append(
            dict(
                source=source,
                target=str(target.relative_to(ROOT)),
                asset_id=meta["asset_id"],
                category=meta.get("category", "object"),
                family=meta.get("family"),
                variant=meta.get("variant"),
                version=version,
                group=x["classification"],
                original_manifest=True,
                task_yaml_users=x["task_yaml_users"],
            )
        )
    for x in unregistered:
        source = str(Path(x.get("recipe", x.get("entry"))).parent)
        category, family, variant = new_location(source)
        parent = ROOT / "assets/models" / category / family / "variants" / variant
        version = 1
        while (parent / f"v{version}").exists() or str(parent / f"v{version}") in reserved:
            version += 1
        target = parent / f"v{version}"
        reserved.add(str(target))
        items.append(
            dict(
                source=source,
                target=str(target.relative_to(ROOT)),
                asset_id=family + "_" + variant,
                category=category.rstrip("s"),
                family=family,
                variant=variant,
                version=version,
                group="unregistered",
                original_manifest=False,
                task_yaml_users=x["direct_task_users"],
            )
        )
    for n, x in enumerate(items):
        x["key"] = f"s{n:03d}"
    if len({x["target"] for x in items}) != len(items):
        raise ValueError("Duplicate candidate targets")
    source_files = []
    for x in items:
        for p in (ROOT / x["source"]).glob("*"):
            if p.is_file():
                source_files.append({"path": str(p.relative_to(ROOT)), "sha256": sha(p)})
    protected = []
    import subprocess

    for p in subprocess.check_output(
        ["git", "ls-tree", "-r", "--name-only", "HEAD"], text=True
    ).splitlines():
        if p.startswith("rbench/") and (p.endswith(".py") or "/task/config/" in p):
            protected.append({"path": p, "sha256": sha(ROOT / p)})
    dump(
        OUTPUT / "preservation-before.json",
        {
            "source_files": source_files,
            "runtime_and_task_files": protected,
            "head": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        },
    )
    dump(OUTPUT / "manifest.json", items)
    return items


def source_records(source, target, meta, dependencies):
    """Copy source notices and font originals; retain historical records verbatim."""
    copied = {}
    scanned = set()
    queue = []

    def resolve(v, owner):
        if not isinstance(v, str) or not v or v.startswith(("http:", "https:")) or len(v) > 1500:
            return None
        for q in (owner / v, ROOT / v, ROOT / "assets" / v, target / v):
            try:
                q = q.resolve()
                if q.exists() and q.is_relative_to(ROOT):
                    return q
            except (OSError, ValueError):
                pass
        return None

    def visit(v, owner, depth=0):
        if isinstance(v, dict):
            for k, w in v.items():
                if k not in ("files", "dependencies", "recipe", "acceptance", "validation"):
                    visit(w, owner, depth)
        elif isinstance(v, list):
            for w in v:
                visit(w, owner, depth)
        elif isinstance(v, str):
            p = resolve(v, owner)
            if (
                p
                and p.is_file()
                and (
                    p.suffix.lower() in (".json", ".md", ".txt", ".ttf", ".otf", ".license")
                    or "license" in p.name.lower()
                )
                and p.stat().st_size < 16 * 1024 * 1024
            ):
                queue.append((p, depth))
            elif p and p.is_dir() and depth < 6:
                for q in p.iterdir():
                    if q.is_file() and (
                        q.name == "asset.json"
                        or re.search(
                            r"source|provenance|license|attribution|adaptation", q.name, re.I
                        )
                    ):
                        queue.append((q, depth + 1))

    visit(meta, source)
    for folder in [source, *list(source.parents)[:3]]:
        for p in folder.glob("*"):
            if (
                p.is_file()
                and p.suffix.lower() in (".json", ".md", ".txt", ".license")
                and re.search(r"source|provenance|license|attribution|adaptation", p.name, re.I)
            ):
                queue.append((p, 0))
    for d in dependencies:
        p = Path(d["source"].split("[", 1)[0])
        for folder in list(p.parents)[:4]:
            if (folder / "asset.json").exists():
                visit(json.load(open(folder / "asset.json")), folder)
                break
    while queue:
        p, depth = queue.pop()
        if p in scanned or depth > 6:
            continue
        scanned.add(p)
        dest = (
            target
            / "designs"
            / "records"
            / p.relative_to(ROOT / "assets" if p.is_relative_to(ROOT / "assets") else ROOT)
        )
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(p, dest)
        copied[str(p)] = str(dest)
        if p.suffix.lower() == ".json":
            try:
                visit(json.load(open(p)), p.parent, depth + 1)
            except (ValueError, TypeError):
                pass
        for q in p.parent.glob("*"):
            if q.is_file() and ("license" in q.name.lower() or "attribution" in q.name.lower()):
                queue.append((q, depth + 1))

    def local(v):
        if isinstance(v, dict):
            return {k: local(w) for k, w in v.items()}
        if isinstance(v, list):
            return [local(w) for w in v]
        p = resolve(v, source)
        return os.path.relpath(copied[str(p)], target) if p and str(p) in copied else v

    meta = local(meta)
    if copied:
        meta["source_records"] = sorted(os.path.relpath(p, target) for p in copied.values())
    return meta, [{"source": s, "target": t, "sha256": sha(t)} for s, t in copied.items()]


@lru_cache(None)
def resolver():
    return AssetResolver()


def resolve_recipe(folder):
    if not (folder / "parameters.yaml").exists():
        return None
    e = expand_entity(
        {
            "entity_id": "sample",
            "role": "static",
            "position": [0, 0, 0.8],
            "asset": str(folder / "parameters.yaml"),
        },
        str(OUTPUT / "fixture.yaml"),
        read_document,
    )
    return resolver().resolve(
        EntitySpec(e["entity_id"], e["role"], e["asset_id"], tuple(e["position"]), e["parameters"]),
        files=True,
    )


def process(item):
    source = ROOT / item["source"]
    target = ROOT / item["target"]
    start = time.time()
    result = dict(item)
    try:
        original = (
            json.load(open(source / "asset.json"))
            if item["original_manifest"]
            else {
                "asset_id": item["asset_id"],
                "version": item["version"],
                "category": item["category"],
                "family": item["family"],
                "variant": item["variant"],
                "usd": "asset.usd",
                "provenance": {
                    "repository_source": item["source"],
                    "revision": item.get("source_revision")
                    or __import__("subprocess")
                    .check_output(["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True)
                    .strip(),
                    "registration": "Existing source model and recipe; registration added without changing authored geometry or physics",
                },
            }
        )
        entry = original.get("usd") or "asset.usd"
        records, mapping, runtime = bulk.copy_graph(source, target, entry)
        for name in ("parameters.yaml", "metadata.json"):
            if (source / name).is_file():
                shutil.copy2(source / name, target / name)
        recipe_changes = []
        if (source / "parameters.yaml").exists():
            recipe = yaml.safe_load((source / "parameters.yaml").read_text())
            for k in ("usd_path", "visual_usd_path"):
                if k in recipe.get("parameters", {}):
                    old = recipe["parameters"][k]
                    path = str((source / old).resolve())
                    assert path in mapping, ("recipe dependency", path)
                    new = os.path.relpath(mapping[path], target)
                    if old != new:
                        recipe["parameters"][k] = new
                        recipe_changes.append({"field": k, "before": old, "after": new})
            if recipe_changes:
                (target / "parameters.yaml").write_text(yaml.safe_dump(recipe, sort_keys=False))
        meta = bulk.rebase(original, source, target, mapping)
        meta.update(
            asset_id=item["asset_id"],
            category=item["category"],
            version=item["version"],
            usd="asset.usd",
        )
        stage = Usd.Stage.Open(str(source / entry))
        assert stage
        if not list(stage.GetPseudoRoot().GetChildren()):
            archive = OUTPUT / "historical-empty-source" / item["key"]
            archive.parent.mkdir(parents=True, exist_ok=True)
            target.rename(archive)
            assert sha(archive / "asset.usd") == sha(source / entry)
            result.update(
                status="archived_empty_source",
                candidate_created=False,
                archive=str(archive),
                reason="Original USD has no root prim or model geometry; retained byte-for-byte, not registered as a usable model",
                source_sha256=sha(source / entry),
                total_s=time.time() - start,
            )
            dump(OUTPUT / "checks" / f"{item['key']}.json", result)
            return result
        assert stage.GetDefaultPrim()
        # USD references preserve authored coordinates; the existing loader does not
        # rescale a referenced model based on a missing metersPerUnit declaration.
        result["source_stage_units"] = {
            "meters_per_unit": UsdGeom.GetStageMetersPerUnit(stage),
            "authored": stage.HasAuthoredMetadata("metersPerUnit"),
        }
        if not stage.HasAuthoredMetadata("metersPerUnit"):
            meta["usd_stage_metadata"] = {
                "metersPerUnit": "unauthored; preserved",
                "loader_convention": "Existing meter-based scene reference; no coordinate rescaling",
            }
        meta["units"] = "m_kg_s"
        if (target / "parameters.yaml").exists():
            meta["parameters"] = "parameters.yaml"
        meta, notices = source_records(source, target, meta, records)
        meta["files"] = sorted(
            ["asset.json"] + [str(p.relative_to(target)) for p in target.rglob("*") if p.is_file()]
        )
        meta["dependencies"] = sorted(
            str(p.relative_to(target)) for p in mapping.values() if p != target / "asset.usd"
        )
        dump(target / "asset.json", meta)
        canonical = {}
        for i, r in enumerate(records):
            canonical[r["source"]] = canonical[r["target"]] = f"resource_{i}"
        changes = [
            r["source"]
            for r in records
            if r["layer"]
            and bulk.canonical(Sdf.Layer.FindOrOpen(r["source"]), canonical)
            != bulk.canonical(Sdf.Layer.FindOrOpen(r["target"]), canonical)
        ]
        assert not changes, ("authored layers", changes)
        portable = OUTPUT / "portable-library" / item["key"]
        shutil.copytree(target, portable)
        after = Usd.Stage.Open(str(portable / "asset.usd"))
        diff = bulk.audit.diff(bulk.snapshot(stage), bulk.snapshot(after))
        assert not diff, ("semantic differences", diff[:5])
        ls, files, missing = UsdUtils.ComputeAllDependencies(str(portable / "asset.usd"))
        bad = [p for p in missing if p not in bulk.RUNTIME]
        assert not bad, bad
        deps = [Path(layer.realPath).resolve() for layer in ls] + [Path(p).resolve() for p in files]
        assert all(p.is_relative_to(portable) for p in deps)
        for r in records:
            f = portable / Path(r["target"]).relative_to(target)
            assert sha(f) == r["target_sha256"]
        AssetLibrary.verify_bundle(portable)
        errors = {}
        res = {}
        for name, folder in [("source", source), ("candidate", portable)]:
            try:
                res[name] = resolve_recipe(folder)
            except Exception as exc:
                errors[name] = str(exc)
        if errors:
            assert len(errors) == 2 and errors["source"] == errors["candidate"], (
                "loader regression",
                errors,
            )
        kind = res["candidate"].kind if res.get("candidate") else "visual_only"
        path = res["candidate"].usd_path if res.get("candidate") else portable / "asset.usd"
        test = Usd.Stage.CreateInMemory()
        bind_reference(test, "/Sample", path, position=(0, 0, 0.8))
        assert test.GetPrimAtPath("/Sample")
        box = (
            UsdGeom.BBoxCache(
                Usd.TimeCode.Default(),
                [UsdGeom.Tokens.default_, UsdGeom.Tokens.render],
                useExtentsHint=False,
            )
            .ComputeWorldBound(stage.GetDefaultPrim())
            .ComputeAlignedRange()
        )
        result.update(
            status="passed",
            semantic_differences=[],
            authored_layer_differences=[],
            recipe_path_changes=recipe_changes,
            recipe_byte_identical=not recipe_changes,
            metadata_byte_identical=not (source / "metadata.json").exists()
            or (source / "metadata.json").read_bytes() == (target / "metadata.json").read_bytes(),
            dependencies=records,
            source_notices=notices,
            portable=str(portable),
            bounds=[list(box.GetMin()), list(box.GetMax())],
            layers=len(ls),
            colliders=sum(p.HasAPI(UsdPhysics.CollisionAPI) for p in after.Traverse()),
            loader_kind=kind,
            loader_status="baseline_recipe_pending"
            if errors
            else ("passed" if res.get("candidate") else "USD_layer_only"),
            baseline_recipe_errors=errors,
            entry_before=entry,
            runtime_mdl=sorted(runtime),
        )
    except Exception as exc:
        result.update(status="failed", error=str(exc), traceback=traceback.format_exc())
    result["total_s"] = time.time() - start
    dump(OUTPUT / "checks" / f"{item['key']}.json", result)
    return result


def main(argv=None):
    import argparse

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--audit", type=Path)
    p.add_argument("--manifest", type=Path)
    p.add_argument("--workers", type=int, default=12)
    args = p.parse_args(argv)
    if args.workers < 1:
        p.error("--workers must be positive")
    if not args.manifest and not args.audit:
        p.error("provide --manifest or --audit")
    configure(args.root, args.output, args.audit)
    items = json.loads(args.manifest.read_text()) if args.manifest else prepare()
    validate_manifest(items, ROOT)
    start = time.time()
    results = []
    with concurrent.futures.ProcessPoolExecutor(
        max_workers=args.workers, initializer=configure, initargs=(ROOT, OUTPUT, AUDIT)
    ) as pool:
        for v in pool.map(process, items):
            results.append(v)
            if v["status"] != "passed" or len(results) % 25 == 0:
                print(len(results), v["key"], v["status"], v.get("error", "")[:250], flush=True)
            dump(
                OUTPUT / "progress.json",
                {
                    "total": len(items),
                    "completed": len(results),
                    "passed": sum(x["status"] == "passed" for x in results),
                    "failed": sum(x["status"] == "failed" for x in results),
                    "wall_s": time.time() - start,
                },
            )
    dump(
        OUTPUT / "batch.json",
        {"results": results, "wall_s": time.time() - start, "workers": args.workers},
    )
    return int(any(v["status"] == "failed" for v in results))


if __name__ == "__main__":
    raise SystemExit(main())
