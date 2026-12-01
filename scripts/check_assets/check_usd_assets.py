"""Validate current asset bytes and finite recipe coverage; never reuse cached results."""

import argparse
import itertools
import json
import math
from pathlib import Path
from random import Random

from pxr import UsdGeom, UsdPhysics, UsdUtils

from rbench.env.scene.assets import AssetLibrary, AssetResolver, asset_root
from rbench.runner import resolve_episode
from rbench.task.registry import create_task as create_task
from rbench.task.registry import tasks as tasks
from rbench.task.shared.rules import RuleInstance
from scripts.build_assets.package import write_json
from scripts.check_assets.inspect import check_usd


def rule_instances():
    for values in itertools.permutations(range(1, 10), 4):
        d = RuleInstance.sample("number", 0, rng=Random(0))
        d["labels"] = list(map(str, values))
        yield d
    for lengths in itertools.permutations([0.16, 0.11, 0.065]):
        for channels in itertools.permutations([0.16, 0.11, 0.065]):
            d = RuleInstance.sample("length", 0, rng=Random(0))
            d.update(lengths=list(lengths), channel_lengths=list(channels))
            yield d


def rule_scenes():
    from rbench.runner import resolve_episode
    from rbench.task.registry import tasks as tasks
    from rbench.task.shared.rules import RuleScene as RuleScene
    from rbench.task.shared.rules import RuleTask as RuleTask

    layouts = {}
    for task_id, task_type in sorted(tasks().items()):
        if issubclass(task_type, RuleTask) and task_type.sample_episode is RuleTask.sample_episode:
            config = resolve_episode(task_id).task
            packaged = [
                e for e in config.entities if e["entity_id"].startswith(("part", "carrier"))
            ]
            if packaged and all(e.get("parameters", {}).get("usd_path") for e in packaged):
                continue
            layouts.setdefault(config.rule_kind, []).append(config.layout)
    if not layouts:
        return
    for instance in rule_instances():
        for layout in layouts.get(instance["kind"], ()):
            yield RuleScene(instance, layout)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("outputs/usd-validation.json"))
    args = parser.parse_args()
    root = asset_root().resolve()
    rows = []
    for manifest in sorted(root.rglob("asset.json")):
        row = {"manifest": manifest.relative_to(root).as_posix()}
        try:
            meta = json.loads(manifest.read_text(encoding="utf-8"))
            if meta.get("schema") == "rbench.asset.v2":
                AssetLibrary.verify_bundle(manifest.parent)
            path = manifest.parent / meta["usd"]
            stage = check_usd(path, dependencies=False)
            layers, textures, missing = UsdUtils.ComputeAllDependencies(path.as_posix())
            unexpected = [p for p in missing if p not in meta.get("runtime_dependencies", ())]
            if unexpected:
                raise FileNotFoundError(f"Unresolved USD dependencies in {path}: {unexpected}")
            outside = [
                p
                for p in [*(layer.realPath for layer in layers), *textures]
                if p and not Path(p).resolve().is_relative_to(root)
            ]
            if outside:
                raise ValueError(f"Dependencies outside USD library: {outside}")
            bounds = (
                UsdGeom.BBoxCache(0, ["default", "render"], False, True)
                .ComputeWorldBound(stage.GetDefaultPrim())
                .ComputeAlignedRange()
            )
            if bounds.IsEmpty() or not all(
                math.isfinite(v) for v in (*bounds.GetMin(), *bounds.GetMax())
            ):
                raise ValueError("Missing or nonfinite geometry bounds")
            prims = list(stage.Traverse())
            row.update(
                passed=True,
                prims=len(prims),
                joints=sum(p.IsA(UsdPhysics.Joint) for p in prims),
                dependencies=len(layers) + len(textures),
                runtime_modules=missing,
            )
        except Exception as error:
            row.update(passed=False, error=str(error))
        rows.append(row)
    resolver = AssetResolver()
    coverage = []

    def check_entities(entities):
        for entity in entities:
            if entity.role != "robot" and not entity.parameters.get("reuse_prim"):
                resolver.resolve(entity, files=True).usd_path

    for name in sorted(tasks()):
        try:
            cfg = resolve_episode(name)
            for seed in range(64):
                task = create_task(name, cfg.task)
                task.sample_episode(seed)
                check_entities(task.scene_spec().entities)
            coverage.append({"task": name, "seeds": 64, "passed": True})
        except Exception as error:
            coverage.append({"task": name, "passed": False, "error": str(error)})
    rule_count = 0
    for scene in rule_scenes():
        check_entities(scene.entities())
        rule_count += 1
    passed = all(r["passed"] for r in [*rows, *coverage])
    write_json(
        args.output,
        {
            "passed": passed,
            "assets": rows,
            "task_variant_coverage": coverage,
            "exhaustive_rule_instances": rule_count,
            "physics_and_visual_acceptance": "separate Isaac checks required",
        },
    )
    print(
        f"{sum(r['passed'] for r in rows)}/{len(rows)} assets; {sum(r['passed'] for r in coverage)}/{len(coverage)} task variant checks; {rule_count} rule instances"
    )
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
