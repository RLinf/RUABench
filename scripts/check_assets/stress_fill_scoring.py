"""Scan real F-DEV-01 asset collision geometry against its actual task scorer.

This generates synthetic states with explicit contact evidence. It is a scorer
stress test and geometry check, never a physical success-rate measurement.
"""

import argparse
import json
from itertools import product
from math import cos, pi, radians, sin
from pathlib import Path

import numpy as np
from omegaconf import OmegaConf

from rbench.env.scene.assets import expand_entity
from rbench.task.registry import task_config_path
from rbench.task.tasks.f_dev_01 import Task
from rbench.utils.config import read_document

ROOT = Path(__file__).resolve().parents[2]


def build_task():
    owner = task_config_path("F-DEV-01")
    definition = read_document(owner)
    entities = [
        expand_entity(e, owner, read_document)
        for e in definition["entities"]
        if e["entity_id"] in {"work0", "dest0"}
    ]
    entities += [
        dict(
            entity_id=n,
            role="static",
            asset_id="template/cuboid",
            position=[0, 0, 0.8],
            parameters={},
        )
        for n in ("home", "station")
    ]
    entities += [
        dict(
            entity_id=f"button{i}",
            role="mechanism",
            asset_id="template/slider",
            position=[0, 0, 1],
            parameters={},
        )
        for i in range(2)
    ]
    config = OmegaConf.create(
        {
            **definition["parameters"],
            "pickup_jitter_m": [0, 0],
            "timeout_s": 90,
            "entities": entities,
        }
    )
    return Task(config)


def quaternion_matrix(q):
    w, x, y, z = q
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )


def collision_surface(parameters):
    """Independent vertex/ring sampling; no production placement helper imports."""
    points = []
    for part in parameters["parts"]:
        if part.get("collision", True) is False:
            continue
        half = part["half_size"]
        if part.get("shape") == "cylinder":
            local = [
                [half[0] * cos(a), half[1] * sin(a), z]
                for a in np.linspace(0, 2 * pi, 1441)
                for z in (-half[2], half[2])
            ]
        else:
            local = list(product(*[(-h, h) for h in half]))
        matrix = quaternion_matrix(part.get("orientation_wxyz", (1, 0, 0, 0)))
        points.extend((np.asarray(local) @ matrix.T + part.get("position", (0, 0, 0))).tolist())
    return np.asarray(points)


def yaw_matrix(degrees):
    a = radians(degrees)
    return np.array([[cos(a), -sin(a), 0], [sin(a), cos(a), 0], [0, 0, 1]])


def make_state(task, x, y, yaw):
    specs = {e.entity_id: e for e in task.definitions}
    cup, tray = specs["work0"], specs["dest0"]
    half = np.asarray(cup.parameters["half_size"])
    position = np.asarray(tray.position)
    floor = position[2] + tray.parameters.get("support_height_m", 0.008)
    r = yaw_matrix(yaw)
    return dict(
        sim_time_s=0,
        robot={},
        entities={
            "work0": dict(
                position=[position[0] + x, position[1] + y, floor + half[2]],
                rotation=r.tolist(),
                half_size=half.tolist(),
                extents=(abs(r) @ half).tolist(),
                velocity=[0, 0, 0],
                angular_velocity=[0, 0, 0],
                grasped=False,
                support_contact_n={"dest0": 3.3},
                support_contact_force_w={"dest0": [0, 0, 3.3]},
                contact_force_n=dict(robot_n=0, left_finger_n=0, right_finger_n=0),
            ),
            "dest0": dict(
                position=position.tolist(),
                rotation=np.eye(3).tolist(),
                velocity=[0, 0, 0],
                half_size=list(tray.parameters["half_size"]),
                floor_z=floor,
            ),
            "home": dict(position=[0, 0, 0.8]),
        },
        rays={"supply": dict(position=[0, 0, 0.8], entity_id=None, part_id=None)},
    )


def scan(task, step_mm=5):
    cup = next(e for e in task.definitions if e.entity_id == "work0")
    surface = collision_surface(cup.parameters)
    results = []
    # Geometry is taken from the actual USD wall/rim bounds, not the metadata's
    # deliberately conservative 88 mm diagnostic region or 107.2 mm outer box.
    inner = 0.0952
    for yaw in range(0, 360, 15):
        points = surface @ yaw_matrix(yaw).T
        low, high = points.min(axis=0), points.max(axis=0)
        for x, y in product(np.arange(-80, 81, step_mm) / 1000, repeat=2):
            margin = min(
                *(np.array([x, y]) + low[:2] + inner), *(inner - np.array([x, y]) - high[:2])
            )
            predicted = bool(
                task.sample(make_state(task, float(x), float(y), yaw))["items"][0]["delivered"]
            )
            expected = True if margin > 0.001 else False if margin < -0.002 else None
            results.append(
                dict(
                    x_m=float(x),
                    y_m=float(y),
                    yaw_deg=yaw,
                    margin_m=float(margin),
                    expected=expected,
                    delivered=predicted,
                    mismatch=expected is not None and expected != predicted,
                )
            )
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--step-mm", type=int, default=10)
    args = parser.parse_args()
    if args.step_mm <= 0:
        parser.error("--step-mm must be positive")
    task = build_task()
    results = scan(task, args.step_mm)
    summary = dict(
        kind="synthetic_scorer_geometry_scan",
        physical_rollout=False,
        cases=len(results),
        safely_inside=sum(r["expected"] is True for r in results),
        clearly_outside=sum(r["expected"] is False for r in results),
        boundary_unspecified=sum(r["expected"] is None for r in results),
        mismatches=sum(r["mismatch"] for r in results),
    )
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "geometry-scan.json").write_text(
        json.dumps(dict(summary=summary, cases=results), indent=2)
    )
    print(json.dumps(summary, indent=2))
    raise SystemExit(bool(summary["mismatches"]))


if __name__ == "__main__":
    main()
