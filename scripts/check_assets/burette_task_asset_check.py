"""Instantiate the actual Task55 adapter for every selected asset and five pairings."""

import argparse
import copy
import hashlib
import json
from pathlib import Path

import yaml
from omegaconf import OmegaConf

from rbench.task.tasks.l_titrate_01 import Task as Task
from scripts.build_assets.burette_assets import LIBRARY, ROOT


def instantiate(config, chosen):
    config = copy.deepcopy(config)
    for record in chosen:
        entity = next(e for e in config["entities"] if e["entity_id"] == record["entity"])
        folder = LIBRARY / record["bundle"]
        payload = yaml.safe_load((folder / "parameters.yaml").read_text())
        entity["asset_id"] = payload["asset_id"]
        entity["parameters"] = payload["parameters"]
        entity["parameters"]["usd_path"] = str(folder / "asset.usd")
    task = Task(OmegaConf.create(config))
    task.sample_episode(0)
    scene = task.scene_spec()
    assert len(scene.entities) == 4
    # Constructor validates the whole maximum125+40mL transfer and world pose,
    # not just this seed's sampled initial volume or the reference expert dose.
    return dict(
        assets=[r["asset"] for r in chosen],
        task_class=type(task).__module__ + "." + type(task).__name__,
        entity_count=len(scene.entities),
        sampled=task.sampled,
        result="instantiated",
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--series", type=Path, required=True)
    parser.add_argument("--resolved", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    records = json.loads(args.series.read_text())["records"]
    base = json.loads(args.resolved.read_text())["task"]
    individual = [instantiate(base, [r]) for r in records]
    assert len(individual) == 275
    pairings = []
    design_axes = {}
    for entity in ("burette", "valve", "receiver"):
        subset = [r for r in records if r["entity"] == entity]
        design_axes[entity] = list(dict.fromkeys(r["design"] for r in subset))
    for index in range(5):
        chosen = []
        for entity, designs in design_axes.items():
            # Keep baseline finishes: ivory support, navy grip, white marks.
            color = dict(burette="ivory", valve="navy", receiver="white")[entity]
            chosen.append(
                next(
                    r
                    for r in records
                    if r["entity"] == entity
                    and r["design"] == designs[index]
                    and r["color"] == color
                    and r["texture"] in {"smooth_satin", "clear"}
                )
            )
        pairings.append(instantiate(base, chosen))
    report = dict(
        status="actual_Task55_adapter_all275_and5pairings_pass",
        individual=individual,
        pairings=pairings,
        scope="CPU constructor/sample/scene-spec validation; no native physics or execution claim.",
        source_hashes={
            str(p.relative_to(ROOT)) if p.is_relative_to(ROOT) else str(p): hashlib.sha256(
                p.read_bytes()
            ).hexdigest()
            for p in [
                ROOT / "rbench/task/tasks/l_titrate_01.py",
                Path(__file__),
                args.series,
                args.resolved,
            ]
        },
        GPU_launched=False,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(report["status"], flush=True)


if __name__ == "__main__":
    main()
