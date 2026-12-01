"""Static asset inventory for the assigned 19 tasks; never imports Isaac.

The report separates authored/reused geometry, structural checks and physical
acceptance. USD bounds are measured from files, not task half_size hints.
"""

import argparse
import json
from math import isfinite
from pathlib import Path

from pxr import Usd, UsdGeom, UsdPhysics, UsdUtils

from rbench.env.scene.assets import AssetResolver
from rbench.runner import resolve_episode
from rbench.task.registry import ACTIVE_TASK_IDS as ACTIVE_TASK_IDS
from rbench.task.registry import TASK_NUMBERS as TASK_NUMBERS
from rbench.task.registry import create_task as create_task
from rbench.task.registry import public_task_id

ROOT = Path(__file__).resolve().parents[2]
PLAN = ROOT / "assets/catalog/parts_mechanisms_candidates.json"


def load_plan():
    plan = json.loads(PLAN.read_text())
    retained = []
    for item in plan["tasks"]:
        if item["id"] in ACTIVE_TASK_IDS:
            retained.append(
                {**item, "historical_number": item["number"], "number": TASK_NUMBERS[item["id"]]}
            )
    plan["tasks"] = retained
    return plan


def inspect_usd(path):
    stage = Usd.Stage.Open(str(path))
    if not stage or not stage.GetDefaultPrim():
        raise ValueError(f"USD has no default prim: {path}")
    bounds = (
        UsdGeom.BBoxCache(0, ["default", "render"], False, True)
        .ComputeWorldBound(stage.GetDefaultPrim())
        .ComputeAlignedRange()
    )
    if bounds.IsEmpty():
        raise ValueError(f"USD has empty bounds: {path}")
    if not all(isfinite(v) for v in (*bounds.GetMin(), *bounds.GetMax())):
        raise ValueError(f"USD has nonfinite bounds: {path}")
    layers, textures, missing = UsdUtils.ComputeAllDependencies(str(path))
    manifest = path.with_name("asset.json")
    meta = json.loads(manifest.read_text()) if manifest.exists() else {}
    unexpected = set(missing) - set(meta.get("runtime_dependencies", ()))
    if unexpected:
        raise ValueError(f"missing dependencies in {path}: {unexpected}")
    dependency_licenses = []
    for layer in layers:
        declaration = Path(layer.realPath).with_name("asset.json") if layer.realPath else None
        if declaration and declaration.is_file() and declaration != manifest:
            dependency = json.loads(declaration.read_text())
            license_name = dependency.get(
                "license", dependency.get("provenance", {}).get("license")
            )
            if license_name:
                dependency_licenses.append(
                    {"manifest": declaration.relative_to(ROOT).as_posix(), "license": license_name}
                )
    return dict(
        usd=path.relative_to(ROOT).as_posix(),
        bounds_min_m=list(bounds.GetMin()),
        bounds_max_m=list(bounds.GetMax()),
        dimensions_m=list(bounds.GetSize()),
        colliders=[str(p.GetPath()) for p in stage.Traverse() if p.HasAPI(UsdPhysics.CollisionAPI)],
        joints=[str(p.GetPath()) for p in stage.Traverse() if p.IsA(UsdPhysics.Joint)],
        dependencies=len(layers) + len(textures),
        dependency_licenses=dependency_licenses,
        license=meta.get(
            "license", meta.get("provenance", {}).get("license", "see source manifest")
        ),
        source_manifest=manifest.relative_to(ROOT).as_posix() if manifest.exists() else None,
    )


def current_contact_interfaces(entity_id, usd_path, interfaces):
    """Resolve stale proposal part names from the selected asset, never invent poses."""
    applicable = [i for i in interfaces if i["object"] == entity_id]
    stage = Usd.Stage.Open(str(usd_path))
    missing = [p for i in applicable for p in i["parts"] if not stage.GetPrimAtPath(p)]
    if not missing:
        return interfaces
    metadata = usd_path.with_name("metadata.json")
    data = json.loads(metadata.read_text())
    records = data.get("active", {}).get("contact_records", [])
    if not records and data.get("target_peg"):
        records = [
            {
                "parts": ["/Model/moving/" + data["target_peg"]["collider"]],
                "contact_surface": "selected source peg",
                "action": "support_mug",
                "stage": "released_stable",
                "failures": ["slip_off", "external_support"],
            }
        ]
    if not records and data.get("handle_colliders"):
        records = [
            {
                "parts": ["/Model/" + name for name in data["handle_colliders"]],
                "contact_surface": "source handle inner surface",
                "action": "thread_release",
                "stage": "hook",
                "failures": ["missed_hook", "robot_support"],
            }
        ]
    if not records:
        raise ValueError(f"stale contact parts without replacement metadata: {usd_path}: {missing}")
    updated = []
    for record in records:
        if not record["parts"] or any(not stage.GetPrimAtPath(p) for p in record["parts"]):
            raise ValueError(f"selected metadata contact part does not exist: {metadata}: {record}")
        updated.append(
            {
                **record,
                "object": entity_id,
                "source": metadata.relative_to(ROOT).as_posix(),
            }
        )
    return [i for i in interfaces if i["object"] != entity_id] + updated


def audit(group="all"):
    plan = load_plan()
    resolver = AssetResolver()
    cached, rows = {}, []
    for item in plan["tasks"]:
        if group != "all" and item["group"] != group:
            continue
        assert TASK_NUMBERS[item["id"]] == item["number"]
        row = {**item, "entities": [], "seed_coverage": [], "static_status": "pending"}
        try:
            for seed in (0, 1, 2, 5):
                cfg = resolve_episode({"task": item["id"], "seed": seed})
                task = create_task(item["id"], cfg.task)
                task.sample_episode(seed)
                for spec in task.scene_spec().entities:
                    if spec.role == "robot" or spec.parameters.get("reuse_prim"):
                        continue
                    path = resolver.resolve(spec, files=True).usd_path.resolve()
                    if path not in cached:
                        cached[path] = inspect_usd(path)
                    if seed == 0:
                        try:
                            row["contact_interfaces"] = current_contact_interfaces(
                                spec.entity_id, path, row["contact_interfaces"]
                            )
                        except ValueError as error:
                            if "stale contact parts without replacement metadata" not in str(error):
                                raise
                            stale = [
                                i
                                for i in row["contact_interfaces"]
                                if i["object"] == spec.entity_id
                            ]
                            row.setdefault("superseded_proposal_interfaces", []).extend(stale)
                            row["contact_interfaces"] = [
                                i
                                for i in row["contact_interfaces"]
                                if i["object"] != spec.entity_id
                            ]
                            row["contact_interfaces"].append(
                                {
                                    "object": spec.entity_id,
                                    "parts": cached[path]["colliders"],
                                    "position_m": None,
                                    "orientation_wxyz": None,
                                    "consumer": None,
                                    "action": None,
                                    "source": cached[path]["usd"],
                                    "status": "authored_collision_inventory_only; functional_contact_not_verified",
                                }
                            )
                        row["entities"].append(
                            dict(
                                entity_id=spec.entity_id,
                                role=spec.role,
                                position_m=list(spec.position),
                                asset_id=spec.asset_id,
                                **cached[path],
                                configured_manipulation={
                                    k: spec.parameters[k]
                                    for k in (
                                        "grasp_offset_m",
                                        "grasp_local_offset_m",
                                        "place_offset_m",
                                        "support_contacts",
                                        "travel_m",
                                        "angle_limits_rad",
                                        "axis",
                                        "initial_subtree_poses",
                                    )
                                    if k in spec.parameters
                                },
                            )
                        )
                row["seed_coverage"].append(seed)
            row["static_status"] = (
                "USD selection/dependencies/bounds verified; seeds 0,1,2,5; no physics"
            )
        except Exception as error:
            row["static_status"] = "failed"
            row["error"] = f"{type(error).__name__}: {error}"
        current_ids = {entity["entity_id"] for entity in row["entities"]}
        absent = [i for i in row.get("contact_interfaces", []) if i["object"] not in current_ids]
        row.setdefault("superseded_proposal_interfaces", []).extend(absent)
        row["contact_interfaces"] = [
            i for i in row.get("contact_interfaces", []) if i["object"] in current_ids
        ]
        rows.append(row)
    return dict(
        schema="rbench.parts_mechanisms.audit.v1",
        base=plan["base"],
        tasks=rows,
        passed=all(r["static_status"] != "failed" for r in rows),
        physics="pending; no Isaac launched",
    )


def progress_markdown(report):
    lines = [
        "# Parts and mechanisms: 19-task foundation progress",
        "",
        "Review date: 2026-10-19. Source plan: `assets/catalog/parts_mechanisms_candidates.json`. Static evidence is produced by `python -m scripts.check_assets.audit_parts_mechanisms --output <new report.json>`. Each task's `ASSETS.md` links its actual source and baked USD inventory. New contact poses/tolerances are null. Randomization candidates are not implemented as a runtime system.",
        "",
        "| Task | Intent and time mechanism | Current issue / decision | Families and size source | Implementation | Static | Physical | Human/design question |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for row in report["tasks"]:
        implementation = (
            "Design blocked"
            if row["blocker"]
            else "Base inventoried; refinement incomplete; not accepted"
        )
        lines.append(
            f"| {row['number']} / {row['id']} | {row['intent']}; {row['time']} | {row['issues']} | {', '.join(row['families'])}; measured USD dimensions in `{row['id']}/ASSETS.md` | {implementation} | {row['static_status']} | Pending this batch | {row['blocker'] or row['contacts']} |"
        )
    lines += [
        "",
        "## Evidence boundaries",
        "",
        "",
        "Eight separate randomization concerns are kept explicit: appearance, physical shape, grasp, pairing, dimensions, friction/mass, task timing and scoring. Five designs, textures and colors per family describe theoretical candidates only; 125 combinations have not been baked or accepted. Existing bases are retained when they already provide functional structure, rather than receiving unnecessary decorative edits.",
    ]
    return "\n".join(lines) + "\n"


def task_markdown(row):
    lines = [
        f"# {row['id']} / {public_task_id(row['id'])}: base asset and acceptance record",
        "",
        f"Implementation: **{'design blocked' if row['blocker'] else 'base inventoried; refinement incomplete; not accepted'}**. Static: {row['static_status']}. Physical: **pending this batch**.",
        "",
        f"Intent: {row['intent']}. Time: {row['time']}.",
        "",
        f"Current finding: {row['issues']}.",
        "",
        "Scoring / operation sources: "
        + ", ".join(f"`{path}`" for path in row["implementation"])
        + ".",
        "",
        f"Source: `{row['source']}`; task class is resolved through `pyproject.toml`. Current task pages and scorer take priority over superseded design prose. Candidate families: "
        + ", ".join(f"`{f}`" for f in row["families"])
        + " in `assets/catalog/parts_mechanisms_candidates.json` (five design / texture / color each). Size tiers exist only for the three semantic support-rod lengths; other bases retain measured dimensions below.",
        "",
        "| Object | Asset / USD (repository relative) | Actual local XYZ bounds size (m) | Colliders / joints | Use and provenance |",
        "| --- | --- | --- | --- | --- |",
    ]
    for entity in row["entities"]:
        size = " × ".join(f"{v:.5g}" for v in entity["dimensions_m"])
        attribution = "; ".join(
            f"{d['license']} (`{d['manifest']}`)" for d in entity["dependency_licenses"]
        )
        lines.append(
            f"| {entity['entity_id']} ({entity['role']}) | `{entity['usd']}` | {size} | {len(entity['colliders'])} / {len(entity['joints'])} | `{entity['source_manifest']}`; {entity['license']}; {attribution} |"
        )
    lines += [
        "",
        "## Contact proposal and acceptance",
        "",
        f"Contact interfaces to inspect: {row['contacts']}. See `CONTACTS.proposal.json`. All pose/tolerance entries are null; configured offsets are heuristics used by current skills, not measured contact poses. The proposal is not consumed by runtime.",
        "",
        "Run `scripts.run.processes` from the coordinator using the documented input paths in `docs/source/development/parts-mechanisms-batch-acceptance.md`. A task-score expert run and isolated physical counterexample are distinct evidence. Require a valid control before accepting a negative trial. Check actual contact events, support, identity and result together with camera frames. Collision overlays and declared full motion still require human review; isolated placements do not demonstrate robot acquisition/release.",
    ]
    if row["blocker"]:
        lines += [
            "",
            "## Concrete design blocker",
            "",
            row["blocker"],
            "",
            "Legacy geometry above is inventoried for diagnosis only. It is not the target design's base. No replacement USD or GPU trial is claimed for the unimplemented mechanism; the batch records this task as design blocked and continues.",
        ]
    else:
        lines += [
            "",
            "Before accepting: inspect multi-angle collider fit and clearances, true two-finger contact, stable released support, mechanism travel, and the named wrong-operation counterexample. Observe from the policy camera; a readable close-up does not prove policy-camera visibility. Missing/ambiguous images or contact traces remain unverified.",
        ]
    return "\n".join(lines) + "\n"


def contact_proposal(row):
    return dict(
        schema="rbench.expert_contacts.proposal.v1",
        task=row["id"],
        consumed_by_runtime=False,
        units="m",
        quaternion_order="wxyz",
        interfaces=row["contacts"],
        contacts=[
            dict(
                interface,
                id=f"{interface['object']}_{interface['stage']}_{index}",
                owner="/Model/moving"
                if any(p.startswith("/Model/moving") for p in interface["parts"])
                else "/Model",
                frame="current owner local",
                position_m=None,
                orientation_wxyz=None,
                approach_axis=None,
                tolerance={"position_m": None, "angle_rad": None},
            )
            for index, interface in enumerate(row["contact_interfaces"])
        ],
        configured_heuristics={
            e["entity_id"]: e["configured_manipulation"]
            for e in row["entities"]
            if e["configured_manipulation"]
        },
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--group", choices=("all", "bonding", "fixtures", "routing", "operations"), default="all"
    )
    args = parser.parse_args()
    if args.output.exists():
        parser.error("refusing to overwrite a report; choose a new path")
    report = audit(args.group)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(
        f"{sum(r['static_status'] != 'failed' for r in report['tasks'])}/{len(report['tasks'])} task inventories selected; physics pending"
    )
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
