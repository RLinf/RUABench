"""GPU-free comparison of preserved expert episodes; never changes old verdicts."""

import argparse
import hashlib
import itertools
import json
import math
from copy import deepcopy
from pathlib import Path

import numpy as np
from pxr import Usd, UsdGeom, UsdPhysics, UsdShade

from rbench.task.registry import TASK_IDS
from scripts.check_assets.engineered_asset_evidence import dump
from scripts.run.processes import fingerprint


def canonical_selection(records):
    records = deepcopy(records)
    for row in records:
        source = Path(row["absolute_usd"]).resolve(strict=True)
        alias = Path(row["collision"]["usd"]).resolve(strict=True)
        if alias != source or hashlib.sha256(source.read_bytes()).hexdigest() != row["sha256"]:
            raise ValueError("collision alias/source/hash mismatch")
        row["collision"]["usd"] = str(source)
    return records


def boxes(path):
    stage = Usd.Stage.Open(str(path))
    cache = UsdGeom.XformCache()
    result = []
    for prim in stage.Traverse():
        if not prim.HasAPI(UsdPhysics.CollisionAPI):
            continue
        if not UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Get():
            continue
        if not prim.IsA(UsdGeom.Cube):
            raise ValueError(f"only actual box colliders supported: {prim.GetPath()}")
        matrix = np.array(cache.GetLocalToWorldTransform(prim)).T
        scales = np.linalg.norm(matrix[:3, :3], axis=0)
        half = scales * UsdGeom.Cube(prim).GetSizeAttr().Get() / 2
        material, _ = UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial("physics")
        physics = UsdPhysics.MaterialAPI(material.GetPrim())
        friction = physics.GetStaticFrictionAttr().Get()
        offset = prim.GetAttribute("physxCollision:contactOffset")
        rest_offset = prim.GetAttribute("physxCollision:restOffset")
        result.append(
            dict(
                path=str(prim.GetPath()),
                center=matrix[:3, 3].tolist(),
                axes=(matrix[:3, :3] / scales).tolist(),
                half=half.tolist(),
                static_friction=friction,
                dynamic_friction=physics.GetDynamicFrictionAttr().Get(),
                restitution=physics.GetRestitutionAttr().Get(),
                authored_contact_offset_m=offset.Get() if offset else None,
                authored_rest_offset_m=rest_offset.Get() if rest_offset else None,
            )
        )
    return result


def transformed(box, entity):
    rotation = np.array(entity["rotation"])
    return (
        rotation @ box["center"] + entity["position"],
        rotation @ box["axes"],
        np.array(box["half"]),
    )


def sat_gap(a, b):
    """Largest separating-axis gap; negative means box overlap, not PhysX depth."""
    ca, aa, ha = a
    cb, ab, hb = b
    axes = [*aa.T, *ab.T, *(np.cross(u, v) for u in aa.T for v in ab.T)]
    gaps = []
    for axis in axes:
        length = np.linalg.norm(axis)
        if length < 1e-10:
            continue
        axis = axis / length
        radius = abs(aa.T @ axis) @ ha + abs(ab.T @ axis) @ hb
        gaps.append(float(abs((cb - ca) @ axis) - radius))
    return max(gaps)


def closest_pairs(geometry, entities):
    pairs = []
    for a, b in itertools.product(geometry["part0"], geometry["part1"]):
        pairs.append(
            dict(
                part0=a["path"],
                part1=b["path"],
                signed_sat_gap_m=sat_gap(
                    transformed(a, entities["part0"]), transformed(b, entities["part1"])
                ),
            )
        )
    return sorted(pairs, key=lambda p: p["signed_sat_gap_m"])[:3]


def tilt(entity):
    return math.degrees(math.acos(max(-1, min(1, entity["rotation"][2][2]))))


class PandaUsdFK:
    """Offline joint-frame FK; validate against recorded hand poses before use."""

    def __init__(self, path, base):
        from pxr import Usd, UsdPhysics

        self.stage = Usd.Stage.Open(str(path))
        self.base = np.eye(4)
        self.base[:3, 3] = base
        self.chain = []
        joints = {p.GetName(): p for p in self.stage.Traverse() if p.IsA(UsdPhysics.Joint)}
        for name in [*[f"panda_joint{i}" for i in range(1, 8)], "panda_hand_joint"]:
            prim = joints[name]
            joint = UsdPhysics.Joint(prim)
            self.chain.append(
                (
                    self.frame(joint.GetLocalPos0Attr().Get(), joint.GetLocalRot0Attr().Get()),
                    np.linalg.inv(
                        self.frame(joint.GetLocalPos1Attr().Get(), joint.GetLocalRot1Attr().Get())
                    ),
                    prim.GetAttribute("physics:axis").Get() if name != "panda_hand_joint" else None,
                )
            )

    @staticmethod
    def frame(position, quaternion):
        w, x, y, z = np.array([quaternion.GetReal(), *quaternion.GetImaginary()]) / np.linalg.norm(
            [quaternion.GetReal(), *quaternion.GetImaginary()]
        )
        m = np.eye(4)
        m[:3, :3] = [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
        m[:3, 3] = position
        return m

    def transform(self, q):
        world = self.base.copy()
        for i, (parent, child_inverse, axis) in enumerate(self.chain):
            motion = np.eye(4)
            if axis:
                v = np.eye(3)["XYZ".index(axis)]
                cross = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
                motion[:3, :3] = (
                    np.eye(3) + np.sin(q[i]) * cross + (1 - np.cos(q[i])) * (cross @ cross)
                )
            world = world @ parent @ motion @ child_inverse
        return world

    def hand(self, q):
        return self.transform(q)[:3, 3]


def differences(a, b, path=""):
    if isinstance(a, dict) and isinstance(b, dict):
        result = []
        for k in sorted(a.keys() | b.keys()):
            if k not in a or k not in b:
                result.append(
                    {
                        "field": f"{path}/{k}",
                        "old": a.get(k),
                        "new": b.get(k),
                        "old_present": k in a,
                        "new_present": k in b,
                    }
                )
            else:
                result.extend(differences(a[k], b[k], f"{path}/{k}"))
        return result
    if isinstance(a, list) and isinstance(b, list) and len(a) == len(b):
        return sum((differences(x, y, f"{path}/{i}") for i, (x, y) in enumerate(zip(a, b))), [])
    return [] if a == b else [{"field": path, "old": a, "new": b}]


def normalize(value, batch):
    if isinstance(value, str):
        return value.replace(str(batch.resolve()), "<BATCH>")
    if isinstance(value, dict):
        return {k: normalize(v, batch) for k, v in value.items()}
    if isinstance(value, list):
        return [normalize(v, batch) for v in value]
    return value


def round_data(batch, task, command_id):
    ep = batch / task / "run" / task / "expert"

    def read(name):
        return json.loads((ep / name).read_text())

    result = read("result.json")
    events = [json.loads(s) for s in (ep / "events.jsonl").read_text().splitlines()]
    states = [e for e in events if e["type"] == "state"]
    submitted = next(
        e for e in events if e["type"] == "motion_submitted" and e["command_id"] == command_id
    )
    planned = next(
        (e for e in events if e["type"] == "motion_planned" and e["command_id"] == command_id), None
    )
    failed = next((e for e in events if e["type"] == "motion_failed"), None)
    start = submitted["sim_time_s"]
    samples = [e for e in states if e["sim_time_s"] >= start]
    end = (
        failed["sim_time_s"]
        if failed
        else next(
            e["sim_time_s"]
            for e in events
            if e["type"] == "motion_completed" and e["command_id"] == command_id
        )
    )
    samples = [e for e in samples if e["sim_time_s"] <= end]
    parent = json.loads((ep.parent.parent / "summary.json").read_text())
    job = parent["tasks"][0]["jobs"][0]
    selected = read("selection.json")["selected"]
    expected = json.loads((ep.parent / "selection.json").read_text())["selected"]
    metrics = {
        "result": {
            k: result[k] for k in ("valid", "outcome", "task_result", "sim_time_s", "expert_phase")
        },
        "parent_gate": {
            k: job.get(k) for k in ("error", "criteria_satisfied", "exit_code", "status")
        },
        "raw_selection_equal": selected == expected,
        "selected": canonical_selection(selected),
        "config": normalize(result["resolved_config"], batch),
        "initial_sample": states[0],
        "command": submitted,
        "planned_sim_time_s": planned["sim_time_s"] if planned else None,
        "planned_verification": planned["verification"] if planned else None,
        "planning_wait_sim_s": (planned["sim_time_s"] if planned else end) - start,
        "execution_until_end_sim_s": end - planned["sim_time_s"] if planned else 0,
        "failure": failed,
        "gpu_runtime": read("gpu-runtime.json"),
    }
    if planned:
        trajectory = planned["trajectory"]
        metrics["trajectory_duration_s"] = trajectory["times_s"][-1]
        assert trajectory["joint_names"] == [f"panda_joint{i}" for i in range(1, 8)]
        q = samples[-1]["truth"]["robot"]["joint_pos"][:7]
        metrics["last_sample_max_joint_error_rad"] = max(
            abs(x - y) for x, y in zip(q, trajectory["positions_rad"][-1])
        )
        config = result["resolved_config"]["environment"]["robot"]
        fk = PandaUsdFK(config["panda_usd"], config["position_m"])
        validation = [states[0], samples[0], samples[-1]]
        error = max(
            float(
                np.linalg.norm(
                    fk.hand(s["truth"]["robot"]["joint_pos"][:7])
                    - s["truth"]["robot"]["hand_position"]
                )
            )
            for s in validation
        )
        metrics["usd_fk_validation_max_error_m"] = error
        if error > 0.001:
            raise ValueError(f"recorded hand and offline USD FK disagree: {error}")
        poses = [fk.hand(q).tolist() for q in trajectory["positions_rad"]]
        metrics["planned_hand_world_m"] = poses
        target = submitted["goal"]["pose"]["position_m"]
        metrics["planned_hand_xy_max_goal_error_m"] = max(
            float(np.linalg.norm(np.array(p[:2]) - target[:2])) for p in poses
        )
        metrics["planned_hand_end_goal_error_m"] = float(
            np.linalg.norm(np.array(poses[-1]) - target)
        )
        metrics["tracking"] = []
        for sample in samples:
            if sample["sim_time_s"] < planned["sim_time_s"]:
                continue
            elapsed = sample["sim_time_s"] - planned["sim_time_s"]
            q_expected = [
                np.interp(elapsed, trajectory["times_s"], values)
                for values in np.array(trajectory["positions_rad"]).T
            ]
            actual = sample["truth"]["robot"]
            expected_hand = fk.hand(q_expected)
            metrics["tracking"].append(
                {
                    "sim_time_s": sample["sim_time_s"],
                    "planned_hand_m": expected_hand.tolist(),
                    "actual_hand_m": actual["hand_position"],
                    "hand_tracking_error_m": float(
                        np.linalg.norm(expected_hand - actual["hand_position"])
                    ),
                    "max_joint_tracking_error_rad": float(
                        max(abs(np.array(q_expected) - actual["joint_pos"][:7]))
                    ),
                }
            )
    if task == "W-U15" and planned:
        geometry = {s["entity_id"]: boxes(s["absolute_usd"]) for s in selected}
        held = np.array(object_in_hand(samples[0]["truth"], "part1"))
        predicted = []
        for time, q in zip(trajectory["times_s"], trajectory["positions_rad"]):
            world_object = fk.transform(q) @ held
            entities = deepcopy(samples[0]["truth"]["entities"])
            entities["part1"]["position"] = world_object[:3, 3].tolist()
            entities["part1"]["rotation"] = world_object[:3, :3].tolist()
            predicted.append(
                {
                    "trajectory_time_s": time,
                    "part1_position_m": entities["part1"]["position"],
                    "box_pairs": closest_pairs(geometry, entities),
                }
            )
        metrics["ideal_rigid_hold_path"] = predicted
        metrics["ideal_rigid_hold_scope"] = (
            "first recorded grasp transform held fixed; waypoint SAT only, not dynamics or continuous collision certification"
        )
        contact = next(
            (
                s
                for s in samples
                if s["truth"]["entities"]["part1"]["support_contact_n"]["part0"] > 0.01
            ),
            None,
        )
        metrics["first_contact"] = contact
        metrics["first_contact_box_pairs"] = (
            closest_pairs(geometry, contact["truth"]["entities"]) if contact else []
        )
        metrics["max_blue_tilt_deg"] = max(tilt(s["truth"]["entities"]["part0"]) for s in samples)
        metrics["first_blue_tilt_over_5deg_s"] = next(
            (s["sim_time_s"] for s in samples if tilt(s["truth"]["entities"]["part0"]) > 5), None
        )
        metrics["path"] = [
            dict(
                sim_time_s=s["sim_time_s"],
                hand=s["truth"]["robot"]["hand_position"],
                finger_mid=s["truth"]["robot"]["finger_mid_position"],
                entities={n: s["truth"]["entities"][n] for n in ("part0", "part1")},
                relative_xy_m=[
                    s["truth"]["entities"]["part1"]["position"][i]
                    - s["truth"]["entities"]["part0"]["position"][i]
                    for i in (0, 1)
                ],
                object_in_hand=object_in_hand(s["truth"], "part1"),
            )
            for s in samples
        ]
    else:
        metrics["grasp_samples"] = samples
    return metrics


def object_in_hand(state, name):
    from pxr import Gf

    robot, entity = state["robot"], state["entities"][name]
    q = robot["hand_quaternion"]
    world_hand = PandaUsdFK.frame(robot["hand_position"], Gf.Quatd(q[0], Gf.Vec3d(*q[1:])))
    world_object = np.eye(4)
    world_object[:3, :3] = entity["rotation"]
    world_object[:3, 3] = entity["position"]
    return (np.linalg.inv(world_hand) @ world_object).tolist()


def keyframes(old, new, task, output, times):
    import imageio.v2 as imageio
    from PIL import Image, ImageDraw

    sheet = Image.new("RGB", (960, 390 * len(times[0])), "white")
    index = []
    for column, batch in enumerate((old, new)):
        ep = batch / task / "run" / task / "expert"
        timeline = [json.loads(s) for s in (ep / "frames.jsonl").read_text().splitlines()]
        reader = imageio.get_reader(ep / "review.mp4")
        try:
            for row, t in enumerate(times[column]):
                i = min(range(len(timeline)), key=lambda i: abs(timeline[i]["sim_time_s"] - t))
                frame = Image.fromarray(reader.get_data(i))
                name = f"{task}-{'old' if column == 0 else 'new'}-{i:04d}.png"
                frame.save(output / name)
                index.append(
                    {
                        "file": name,
                        "episode": str(ep),
                        "frame": i,
                        "sim_time_s": timeline[i]["sim_time_s"],
                    }
                )
                frame.thumbnail((480, 360))
                sheet.paste(frame, (column * 480, row * 390 + 30))
                ImageDraw.Draw(sheet).text(
                    (column * 480 + 5, row * 390 + 7),
                    f"{'OLD' if column == 0 else 'NEW'} | {task} | frame {i} | {timeline[i]['sim_time_s']:.3f}s",
                    fill="black",
                )
        finally:
            reader.close()
    sheet.save(output / f"{task}-comparison.jpg")
    return index


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--old", type=Path, required=True)
    parser.add_argument("--new", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--command-id",
        type=int,
        required=True,
        help="Recorded motion command to compare; frames use its recorded timing and episode end",
    )
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    manifests = [json.loads((b / "summary.json").read_text()) for b in (args.old, args.new)]
    dump(
        args.output / "source-diff.json",
        {
            "changed": differences(manifests[0]["source_hashes"], manifests[1]["source_hashes"]),
            "frozen_intact": [
                fingerprint(b / "frozen") == m["source_hashes"]
                for b, m in zip((args.old, args.new), manifests)
            ],
        },
    )
    common_tasks = (
        {row["task"] for row in manifests[0]["tasks"]}
        & {row["task"] for row in manifests[1]["tasks"]}
        & set(TASK_IDS)
    )
    for task in sorted(common_tasks):
        a, b = (round_data(root, task, args.command_id) for root in (args.old, args.new))
        dump(
            args.output / f"{task}.json",
            {
                "old": a,
                "new": b,
                "config_diff": differences(a["config"], b["config"]),
                "selected_diff": differences(a["selected"], b["selected"]),
                "initial_pose_diff": differences(
                    a["initial_sample"]["truth"], b["initial_sample"]["truth"]
                ),
            },
        )
        times = [
            [
                result["command"]["sim_time_s"],
                result["planned_sim_time_s"]
                if result["planned_sim_time_s"] is not None
                else result["command"]["sim_time_s"],
                result["result"]["sim_time_s"],
            ]
            for result in (a, b)
        ]
        dump(
            args.output / f"{task}-frames.json",
            keyframes(args.old, args.new, task, args.output, times),
        )


if __name__ == "__main__":
    main()
