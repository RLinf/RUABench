"""Select existing parcel variants; never author or modify source asset geometry."""

import argparse
import copy
import hashlib
import itertools
import json
import os
from pathlib import Path

import yaml
from pxr import Usd, UsdGeom, UsdPhysics, UsdUtils

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs/task0-shared-example"
CONFIG = ROOT / "rbench/task/config/C-TR-01"
LABELS = {
    "sealed_carton": "封口纸箱",
    "tuck_carton": "插舌纸箱",
    "strapped_carton": "捆扎纸箱",
    "padded_mailer": "缓冲邮袋（刚体）",
    "wrapped_parcel": "包覆包裹（刚体）",
    "kraft_fiber": "牛皮纸纤维",
    "corrugated_paper": "瓦楞纸",
    "coated_paper": "涂层纸",
    "woven_wrap": "编织包覆",
    "polymer_wrap": "聚合物薄膜",
    "kraft": "牛皮纸棕",
    "ivory": "象牙白",
    "red": "红色",
    "blue": "蓝色",
    "olive": "橄榄绿",
}
CALIBRATION = {
    "grasp_offset_m": 0.08,
    "grasp_local_offset_m": [0, 0, 0.08],
    "place_offset_m": 0.136,
}


def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n")


def config_for(record, output):
    task = yaml.safe_load((CONFIG / "task.yaml").read_text())
    parcel = next(e for e in task["entities"] if e["entity_id"] == "target_cube")
    parcel["asset"] = os.path.relpath(ROOT / record["parameters"], CONFIG)
    # Same physical dimensions as the calibrated shared large carton. These are
    # runtime finger-mid goals, not surface contact points. Source assets untouched.
    parcel["parameters"] = copy.deepcopy(CALIBRATION)
    output.write_text(yaml.safe_dump(task, sort_keys=False))
    return output.relative_to(ROOT).as_posix()


def physics_signature(folder):
    stage = Usd.Stage.Open(str(folder / "asset.usd"))
    records = []
    cache = UsdGeom.XformCache()
    for prim in stage.Traverse():
        attrs = {
            a.GetName(): str(a.Get())
            for a in prim.GetAttributes()
            if a.GetName().startswith(("physics:", "physx"))
        }
        if prim.HasAPI(UsdPhysics.CollisionAPI):
            if prim.IsA(UsdGeom.Mesh):
                mesh = UsdGeom.Mesh(prim)
                attrs["points"] = [list(p) for p in mesh.GetPointsAttr().Get()]
                attrs["faceVertexIndices"] = list(mesh.GetFaceVertexIndicesAttr().Get())
                attrs["faceVertexCounts"] = list(mesh.GetFaceVertexCountsAttr().Get())
            attrs["world_transform"] = str(cache.GetLocalToWorldTransform(prim))
        if attrs:
            records.append([str(prim.GetPath()), prim.GetTypeName(), attrs])
    params = yaml.safe_load((folder / "parameters.yaml").read_text())["parameters"]
    params = {k: v for k, v in params.items() if k not in ["color", "usd_path"]}
    # Task overrides are part of the effective physics/interaction contract.
    params.update(CALIBRATION)
    payload = {
        "records": records,
        "parameters": params,
        "meters_per_unit": UsdGeom.GetStageMetersPerUnit(stage),
    }
    encoded = json.dumps(payload, sort_keys=True).encode()
    return hashlib.sha256(encoded).hexdigest(), stage, params


def prepare():
    OUT.mkdir(parents=True, exist_ok=True)
    cat = yaml.safe_load((ROOT / "assets/catalog/warehouse/manufactured_designs.yaml").read_text())
    f = cat["families"]["parcel"]
    registry = json.loads((ROOT / "assets/catalog/warehouse/registry.json").read_text())["assets"]
    selected = f["size_classes"]["large"]["assets"]
    combos, group_hashes, dependencies, source_hashes = [], {}, set(), {}
    for design, texture, color in itertools.product(f["designs"], f["textures"], f["colors"]):
        key = "_".join([design, texture, color])
        identity = selected[key]["asset"]
        folder = ROOT / "assets" / registry[identity]["bundle"]
        manifest = json.loads((folder / "asset.json").read_text())
        sig, stage, params = physics_signature(folder)
        group_hashes.setdefault(design, set()).add(sig)
        layers, assets, missing = UsdUtils.ComputeAllDependencies(str(folder / "asset.usd"))
        if missing:
            raise FileNotFoundError((key, missing))
        for path in [
            folder / "asset.json",
            folder / "parameters.yaml",
            folder / "metadata.json",
            *[Path(layer.realPath) for layer in layers],
            *[Path(a) for a in assets],
        ]:
            p = path.resolve()
            rel = p.relative_to(ROOT).as_posix()
            dependencies.add(rel)
            source_hashes[rel] = hashlib.sha256(p.read_bytes()).hexdigest()
        assert params["half_size"] == [0.07, 0.032, 0.05]
        assert params["mass_kg"] == 0.35
        assert 2 * params["half_size"][1] < 0.08
        bounds = (
            UsdGeom.BBoxCache(0, ["default", "render"])
            .ComputeWorldBound(stage.GetDefaultPrim())
            .ComputeAlignedRange()
        )
        assert abs(bounds.GetSize()[1] - 0.064) < 1e-5, (key, list(bounds.GetSize()))
        combos.append(
            {
                "design": design,
                "texture": texture,
                "color": color,
                "asset_id": identity,
                "bundle": folder.relative_to(ROOT).as_posix(),
                "parameters": (folder / "parameters.yaml").relative_to(ROOT).as_posix(),
                "physics_signature": sig,
                "dimensions_m": list(bounds.GetSize()),
                "provenance": manifest["provenance"],
            }
        )
    assert len(combos) == 125
    assert all(len(s) == 1 for s in group_hashes.values()), group_hashes
    representatives = []
    # One sample of every axis, in five configurations; all 125 remain selectable.
    for i, design in enumerate(f["designs"]):
        r = next(
            r
            for r in combos
            if (r["design"], r["texture"], r["color"]) == (design, f["textures"][i], f["colors"][i])
        )
        record = copy.deepcopy(r)
        record["config"] = config_for(record, CONFIG / f"task_shared_example_{design}.yaml")
        representatives.append(record)
    config_for(combos[0], CONFIG / "task_shared_example.yaml")
    report = {
        "schema": "rbench.task0.shared-example.v1",
        "status": "design_candidate_pending_human_review",
        "task": "C-TR-01",
        "designs": f["designs"],
        "textures": f["textures"],
        "colors": {k: cat["colors"][k] for k in f["colors"]},
        "labels": LABELS,
        "size_class": "large",
        "dimensions_m": [0.14, 0.064, 0.10],
        "runtime_parameters": CALIBRATION,
        "combinations": combos,
        "representatives": representatives,
        "source_files": sorted(dependencies),
        "source_sha256": source_hashes,
        "static_checks": {
            "combinations": 125,
            "missing_dependencies": 0,
            "gripper_opening_m": 0.08,
            "object_width_m": 0.064,
            "physics_signatures_per_design": {k: len(v) for k, v in group_hashes.items()},
        },
        "acceptance": {
            "collision_overlay": "not_checked",
            "functions": "not_checked",
            "robot_task": "not_checked",
        },
        "reuse_evidence": "Original shared-baseline proof covers sealed_carton/kraft_fiber/kraft only. "
        "Other geometries require their own native robot result. "
        "25 appearance variants within each design have identical checked physics and effective interaction parameters.",
        "discarded_designs": "Old task0_* geometry and custom surfaces remain archived; excluded from this selection and package.",
        "notes": [
            "All assets already exist in the shared library. No source USD, material, mass or collision was modified.",
            "Paper bags and mailers use existing rigid approximations; no soft-body simulation.",
            "Runtime finger-mid target is overridden explicitly in the task YAML using calibrated shared-large-carton values.",
            "Source metadata grasp coordinates may differ; this task consumes the explicit parameters override.",
            "Grasping proof is limited to seed0 and tested configurations; no blanket multi-seed claim.",
        ],
    }
    save(OUT / "catalog.json", report)
    print(
        json.dumps(
            {
                "combinations": 125,
                "representatives": [r["config"] for r in representatives],
                "source_files": len(dependencies),
                "physics_equivalence_groups": 5,
            }
        )
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--design")
    p.add_argument("--texture")
    p.add_argument("--color")
    p.add_argument("--output", type=Path)
    a = p.parse_args()
    if not a.design:
        prepare()
        return
    data = json.loads((OUT / "catalog.json").read_text())
    record = next(
        r
        for r in data["combinations"]
        if (r["design"], r["texture"], r["color"]) == (a.design, a.texture, a.color)
    )
    output = a.output.resolve()
    if output.parent != CONFIG or output.name == "task.yaml" or output.exists():
        raise ValueError("Choose a new task_*.yaml beside C-TR-01/task.yaml")
    print(config_for(record, output))


if __name__ == "__main__":
    main()
