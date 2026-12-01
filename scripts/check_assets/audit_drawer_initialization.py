"""Audit DRAWER-DISPATCH initial bounding proxies without starting Isaac or a GPU."""

import argparse
import hashlib
import itertools
import json
import subprocess
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from rbench.runner import resolve_episode
from rbench.task.registry import create_task, task_config_path

TASK_ID = "DRAWER-DISPATCH-01"


def rotation(entity):
    q = entity.parameters.get("initial_orientation_wxyz", [1, 0, 0, 0])
    return Rotation.from_quat([q[1], q[2], q[3], q[0]]).as_matrix()


def corners(entity):
    half = np.asarray(entity.parameters["half_size"], dtype=float)
    local = np.asarray(list(itertools.product(*[[-x, x] for x in half])))
    return local @ rotation(entity).T + np.asarray(entity.position)


def bounding_boxes_overlap(first, second):
    """Separating-axis test for the two oriented bounding-box proxies."""
    a, b = rotation(first), rotation(second)
    axes = [*a.T, *b.T, *[np.cross(x, y) for x in a.T for y in b.T]]
    av, bv = corners(first), corners(second)
    for axis in axes:
        length = np.linalg.norm(axis)
        if length < 1e-10:
            continue
        ap, bp = av @ (axis / length), bv @ (axis / length)
        if ap.max() < bp.min() - 1e-9 or bp.max() < ap.min() - 1e-9:
            return False
    return True


def snapshot(task):
    specs = {e.entity_id: e for e in task.definitions}
    return {
        name: {
            "drawer": task.drawer_for[name],
            "position_m": list(specs[name].position),
            "orientation_wxyz": list(
                specs[name].parameters.get("initial_orientation_wxyz", [1, 0, 0, 0])
            ),
        }
        for name in sorted(task.stock)
    }


def interior_metadata(drawer):
    folder = Path(drawer.parameters["usd_path"]).parent
    candidates = [folder / "metadata.json", folder.parent / "v2/metadata.json"]
    for path in candidates:
        if not path.is_file():
            continue
        metadata = json.loads(path.read_text())
        name = drawer.entity_id.removeprefix("drawer_")
        dimensions = metadata.get("drawers", {}).get(name, {}).get("local_interior_half_size_m")
        if dimensions:
            return path, np.asarray(dimensions, dtype=float)
    raise ValueError(f"No documented interior proxy for {drawer.entity_id}: {candidates}")


def audit(seeds):
    records, violations, signatures, metadata_sources = [], [], set(), {}
    minimum_xy_clearance = float("inf")
    maximum_support_error = 0.0
    for seed in seeds:
        # Resolve this checkout's actual task and asset declarations for each seed.
        # This only builds config/geometry metadata; no simulator session is created.
        config = resolve_episode(TASK_ID, seed=seed)
        task = create_task(TASK_ID, config.task)
        task.sample_episode(seed)
        first = snapshot(task)
        task.sample_episode(seed)
        reproducible = first == snapshot(task)
        fresh = create_task(TASK_ID, config.task)
        fresh.sample_episode(seed)
        reproducible = reproducible and first == snapshot(fresh)
        problems = []
        if not reproducible:
            problems.append("same_seed_not_reproducible")
        if len(first) != 6:
            problems.append(f"expected_six_stock_entities_got_{len(first)}")
        specs = {e.entity_id: e for e in task.definitions}
        margins = {}
        for name, pose in first.items():
            item, drawer = specs[name], specs[pose["drawer"]]
            metadata_path, interior_half = interior_metadata(drawer)
            metadata_sources[str(metadata_path)] = hashlib.sha256(
                metadata_path.read_bytes()
            ).hexdigest()
            local = (corners(item) - np.asarray(drawer.position)) @ rotation(drawer)
            clearance = interior_half - np.abs(local[:, :2]).max(axis=0)
            floor_error = abs(float(local[:, 2].min()) - 0.003)
            minimum_xy_clearance = min(minimum_xy_clearance, float(clearance.min()))
            maximum_support_error = max(maximum_support_error, floor_error)
            margins[name] = {
                "xy_clearance_m": clearance.tolist(),
                "bottom_clearance_m": float(local[:, 2].min()),
            }
            if np.any(clearance < -1e-9):
                problems.append(f"{name}:outside_documented_interior_proxy")
            if floor_error > 1e-7:
                problems.append(f"{name}:incorrect_floor_clearance")
        for a, b in itertools.combinations(first, 2):
            if task.drawer_for[a] == task.drawer_for[b] and bounding_boxes_overlap(
                specs[a], specs[b]
            ):
                problems.append(f"{a}/{b}:overlapping_oriented_bounding_proxies")
        signatures.add(json.dumps(first, sort_keys=True))
        record = {
            "seed": seed,
            "reproducible": reproducible,
            "stock": first,
            "margins": margins,
            "violations": problems,
        }
        records.append(record)
        violations.extend({"seed": seed, "reason": problem} for problem in problems)
    return {
        "task": TASK_ID,
        "seeds": seeds,
        "seed_count": len(seeds),
        "distinct_layout_count": len(signatures),
        "minimum_xy_proxy_clearance_m": minimum_xy_clearance,
        "maximum_floor_clearance_error_m": maximum_support_error,
        "metadata_sha256": metadata_sources,
        "violations": violations,
        "passed": not violations and len(signatures) == len(seeds),
        "scope": "Actual resolved candidate configs; documented drawer interior rectangle; oriented parcel bounding boxes; seed reproducibility and six-item identity checks.",
        "limitations": [
            "Static bounding proxies do not prove triangle-mesh collision clearance or robot reachability.",
            "No simulation, GPU execution, drawer opening, image visibility or task success is assessed.",
            "The documented interior floor proxy is tested at 3 mm initial bottom clearance; upper drawer geometry is not mesh-audited.",
        ],
        "records": records,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--count", type=int, default=100)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.start < 0 or args.count < 1:
        parser.error("start must be nonnegative and count must be positive")
    report = audit(list(range(args.start, args.start + args.count)))
    source = task_config_path(TASK_ID)
    root = Path(__file__).resolve().parents[2]
    report["task_config_sha256"] = hashlib.sha256(source.read_bytes()).hexdigest()
    report["code_head"] = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=root, text=True
    ).strip()
    report["working_tree_status"] = subprocess.check_output(
        ["git", "status", "--short"], cwd=root, text=True
    ).splitlines()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: value for key, value in report.items() if key != "records"}, indent=2))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
