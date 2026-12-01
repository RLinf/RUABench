"""Audit compatible plates, shelf contents and physical clutter across scenes."""

import argparse
import json
from collections import Counter
from copy import deepcopy
from itertools import combinations
from pathlib import Path

from rbench.runner import resolve_episode
from rbench.task.shared.background_clutter import entity_bounds
from rbench.task.shared.clutter import bounds_after
from rbench.task.tasks.steak_service import (
    SteakServiceTask,
    inside_table,
    overlaps,
    rotated_box,
    shift_box,
)


def audit(seeds):
    rows = []
    for scene in ("warehouse", "laboratory", "home"):
        for combination in ("square_porcelain", "round_smooth"):
            config = resolve_episode(
                {
                    "task": "C-STEAK-SERVICE",
                    "scene": scene,
                    "seed": 0,
                    "asset_combination": combination,
                    "expert": False,
                }
            )
            task = SteakServiceTask(config.runtime_task)
            categories = Counter()
            assets = set()
            fingerprints = set()
            reference = None
            retained_combinations = set()
            for seed in [*range(seeds), 0]:
                task.sample_episode(seed)
                spec = task.scene_spec()
                sampled = deepcopy(task.sampled)
                props = sampled["background_clutter"]["objects"]
                actors = {e.entity_id: e for e in task.definitions}
                tray, door = actors["prep_tray"], actors["cold_door"]
                half_x, half_y = tray.parameters["half_size"]
                steak_low, _ = entity_bounds(actors["steak"])
                assert (
                    steak_low[1] - (tray.position[1] - half_y)
                    >= task.config.tray_grasp_clearance_m - 1e-8
                )
                pull = (
                    (tray.position[0] - half_x, door.position[1] - 2 * half_y - 0.01),
                    (tray.position[0] + half_x, tray.position[1] + half_y),
                )
                opening = task.config.tray_access_angle_rad - 0.03
                for box in task.config.tabletop.footprints_xy_m.cold_door:
                    panel = shift_box(
                        rotated_box(box, door.parameters["axis"][2] * opening), door.position
                    )
                    assert not overlaps(panel, pull, 0.0199)
                retained_combinations.add(
                    tuple(sorted(item["asset_id"] for item in sampled["retained_food"].values()))
                )
                expected_plate = (
                    "white_porcelain_square"
                    if combination == "square_porcelain"
                    else "round_smooth_contact"
                )
                assert expected_plate in sampled["core_assets"]["plate"]["usd_path"]
                assert 4 <= len(props) <= 6
                assert len({p["category"] for p in props}) >= 3
                assert 2 <= sum(p["near"] for p in props) <= 3
                assert len({p["asset"] for p in props}) == len(props)
                reserved = [
                    box for boxes in sampled["reserved_workspaces_xy_m"].values() for box in boxes
                ]
                by_id = {e.entity_id: e for e in spec.entities}
                for prop in props:
                    box = prop["bounds_xy_m"]
                    assert inside_table(box, task.config.tabletop.support_xy_m, 0.02)
                    assert not any(overlaps(box, keepout, 0.0199) for keepout in reserved)
                    entity = by_id[prop["entity_id"]]
                    assert entity.role == "movable" and entity.parameters["mass_kg"] > 0
                    assert entity.parameters["robot_contact"]
                    # Upstream keeps physical colliders but omits sensors on
                    # passive background bodies so they can sleep normally.
                    assert entity.parameters["passive_contacts"]
                    assert not entity.parameters["collider_contacts"]
                    assert entity.parameters["support_contacts"] == []
                    assert prop["support"] == "table_support"
                    # Fixture envelopes must be clear at the prop's actual height.
                    a, b = bounds_after(
                        entity.parameters["clutter_bounds_m"],
                        entity.parameters["initial_orientation_wxyz"],
                    )
                    a, b = a + entity.position, b + entity.position
                    for other in spec.entities:
                        if (
                            other.entity_id == entity.entity_id
                            or other.entity_id == "table_support"
                        ):
                            continue
                        if other.role == "robot" or other.entity_id.startswith(
                            "background_clutter_"
                        ):
                            continue
                        lo, hi = entity_bounds(other)
                        assert not (
                            a[2] < hi[2] + 0.0199
                            and b[2] > lo[2] - 0.0199
                            and overlaps((a[:2], b[:2]), (lo[:2], hi[:2]), 0.0199)
                        ), (
                            scene,
                            combination,
                            seed,
                            prop["asset"],
                            other.entity_id,
                            a.tolist(),
                            b.tolist(),
                            lo.tolist(),
                            hi.tolist(),
                        )
                for a, b in combinations(props, 2):
                    assert not overlaps(a["bounds_xy_m"], b["bounds_xy_m"], 0.0199)
                if reference is None:
                    reference = sampled
                elif seed == 0:
                    assert sampled == reference
                    continue
                fingerprints.add(json.dumps(sampled, sort_keys=True))
                categories.update(p["category"] for p in props)
                assets.update(p["asset"] for p in props)
            assert len(fingerprints) == seeds
            rows.append(
                {
                    "scene": scene,
                    "combination": combination,
                    "seeds": seeds,
                    "reproducible_reset": True,
                    "clutter_categories": dict(categories),
                    "unique_clutter_assets": len(assets),
                    "unique_retained_food_combinations": len(retained_combinations),
                    "plate_source": task.sampled["core_assets"]["plate"]["usd_path"],
                    "plate_outline_vertices": len(task.serving_outlines[1]),
                }
            )
            print(json.dumps(rows[-1]), flush=True)
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, default=32)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = audit(args.seeds)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
