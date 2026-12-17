"""Portable initial conditions for single-environment evaluation."""

from __future__ import annotations

import hashlib
import json
import logging
import math
import os
from dataclasses import asdict
from pathlib import Path

import numpy as np
from omegaconf import OmegaConf

from ruabench.core.config import get_task_registry
from ruabench.core.language import episode_instruction, task_language
from ruabench.env.scene.assets import asset_root, inside

SCHEMA = "eval_layout.v2"
# Published layouts include the schema and asset IDs in their content hash.
SUPPORTED_SCHEMAS = (SCHEMA, "ruabench.eval_layout.v2", "rbench.eval_layout.v2")
LAYOUT_TABLE_SCHEMA = "layout-table.v1"
LAYOUT_TABLE_SCHEMAS = (LAYOUT_TABLE_SCHEMA, "ruabench.layout-table.v1", "rbench.layout-table.v1")
FILENAME = "eval_layout.json"
PACKAGE = Path(__file__).resolve().parents[2]
DUAL_ARX5 = "dual_arx5_gripper"


class LayoutMismatch(ValueError):
    def __init__(self, differences, *, layout_id=None):
        self.differences = differences
        self.layout_id = layout_id
        super().__init__("evaluation layout mismatch: " + "; ".join(differences))


def write_differences(directory, differences):
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "differences.json").write_text(
        _json({"passed": not differences, "differences": differences}) + "\n", encoding="utf-8"
    )


def _json(data):
    return json.dumps(data, ensure_ascii=False, allow_nan=False, sort_keys=True)


def _asset_path(root, relative):
    path = Path(relative)
    if path.is_absolute() or ".." in path.parts:
        raise ValueError(f"invalid layout asset path: {relative}")
    return root / path


_ASSET_SYMLINK_CACHE: dict[Path, tuple[tuple[Path, Path], ...]] = {}


def clear_asset_symlink_cache() -> None:
    """Clear the cached symlink index used to map resolved paths back into asset roots."""
    _ASSET_SYMLINK_CACHE.clear()


def _scan_asset_symlinks(root: Path) -> tuple[tuple[Path, Path], ...]:
    resolved_root = root.resolve()
    cached = _ASSET_SYMLINK_CACHE.get(resolved_root)
    if cached is not None:
        return cached
    links = []
    for directory, dirs, files in os.walk(resolved_root):
        for name in (*dirs, *files):
            entry = Path(directory) / name
            if entry.is_symlink():
                links.append((entry.resolve(), entry.relative_to(resolved_root)))
    links.sort(key=lambda pair: (-len(pair[0].parts), pair[1]))
    result = tuple(links)
    _ASSET_SYMLINK_CACHE[resolved_root] = result
    return result


def _asset_relatives(root):
    """Map resolved files back to their configured bundle, including linked subtrees."""
    resolved_root = Path(root).resolve()
    links = None

    def relative(path):
        nonlocal links
        if path.is_relative_to(resolved_root):
            return path.relative_to(resolved_root)
        if not path.exists():
            return None
        for parent in path.parents:
            if parent.name == "assets":
                candidate = path.relative_to(parent)
                if (resolved_root / candidate).resolve() == path:
                    return candidate
        if links is None:
            links = _scan_asset_symlinks(resolved_root)
        for target, alias in links:
            if path.is_relative_to(target):
                return alias / path.relative_to(target)
        return None

    return relative


def _paths(data, *, decode=False):
    assets = asset_root().resolve()
    asset_relative = _asset_relatives(assets)
    checkout = PACKAGE.parent

    def convert(value):
        if isinstance(value, dict):
            return {key: convert(item) for key, item in value.items()}
        if isinstance(value, (list, tuple)):
            return [convert(item) for item in value]
        if not isinstance(value, str):
            return value
        if decode:
            if value.startswith("asset://"):
                return str(_asset_path(assets, value.removeprefix("asset://")).resolve())
            if value.startswith("repo://"):
                relative = value.removeprefix("repo://")
                if relative.startswith("rbench/"):
                    relative = "ruabench/" + relative.removeprefix("rbench/")
                return str(inside(checkout, relative))
            return value
        if Path(value).is_absolute() and not value.startswith("/World"):
            path = Path(value).resolve()
            if path.is_relative_to(assets):
                return "asset://" + path.relative_to(assets).as_posix()
            if path.is_relative_to(checkout) and not path.is_relative_to(checkout / "assets"):
                return "repo://" + path.relative_to(checkout).as_posix()
            relative = asset_relative(path)
            if relative is not None:
                return "asset://" + relative.as_posix()
            if path.is_relative_to(checkout):
                return "repo://" + path.relative_to(checkout).as_posix()
        return value

    return convert(data)


def check_layout_identity(obj, data, row, expected_embodiment):
    """Verify the original file bytes and frozen source, before applying any overlay."""
    if (
        not isinstance(obj, dict)
        or obj.get("schema") not in SUPPORTED_SCHEMAS
        or hashlib.sha256(data).hexdigest() != row["sha256"]
        or obj["task_id"] != row["task"]
        or obj["layout_id"] != row["layout_id"]
        or obj["source_seed"] != row["seed"]
        or obj["scene"] != row["scene"]
    ):
        raise ValueError(f"layout identity mismatch: {row['path']}")
    actual_emb = obj.get("embodiment")
    if expected_embodiment is not None and actual_emb != expected_embodiment:
        raise ValueError(
            f"{row['path']}: manifest selects {expected_embodiment}, but the layout freezes "
            f"{actual_emb}. Select a layout frozen with {expected_embodiment}."
        )


def layout_trials(table):
    """Validate the trial records used by both single-layout and suite evaluation."""
    trials = table.get("trials")
    if not isinstance(trials, list) or not all(isinstance(row, dict) for row in trials):
        raise ValueError("manifest trials must be a list of objects")
    return trials


def layout_source(version, table):
    """The release declares which robot was used when the layout was captured."""
    target = table["embodiment"]
    entries = version.get("embodiments", {}) if isinstance(version, dict) else None
    entry = entries.get(target, {}) if isinstance(entries, dict) else None
    if not isinstance(entry, dict):
        raise ValueError(f"invalid embodiment metadata for {target} in version.json")
    mirror = entry.get("mirrors_embodiment")
    if mirror is not None and (not isinstance(mirror, str) or not mirror):
        raise ValueError(f"invalid mirrors_embodiment for {target} in version.json")
    if table.get("mirrors_embodiment") and table["mirrors_embodiment"] != mirror:
        raise ValueError(f"conflicting mirror declarations for {target}")
    return mirror or target


def layout_target(path, layout, data, requested=None):
    """Identify a mirrored track before following HF snapshot symlinks to blob storage."""
    path = Path(os.path.abspath(path))
    source = layout.get("embodiment") if isinstance(layout, dict) else None
    if not isinstance(source, str) or not source:
        raise ValueError(f"portable layout missing embodiment: {path}")
    track = next((p.name for p in path.parents if p.parent.name == "embodiments"), None)
    for parent in path.parents:
        manifest = parent / "manifest.json"
        if not manifest.is_file():
            continue
        table = json.loads(manifest.read_bytes())
        if not isinstance(table, dict) or table.get("schema") not in LAYOUT_TABLE_SCHEMAS:
            continue
        target = table.get("embodiment")
        if not isinstance(target, str) or not target:
            raise ValueError(f"invalid manifest embodiment in {manifest}")
        rel = path.relative_to(parent).as_posix()
        row = next((r for r in layout_trials(table) if r.get("path") == rel), None)
        if row is None:
            raise ValueError(f"{path} is not listed in {manifest}")
        version = parent.parent.parent / "version.json"
        if parent.parent.name == "embodiments" and version.is_file():
            expected = layout_source(json.loads(version.read_bytes()), table)
        else:
            expected = table.get("mirrors_embodiment") or target
        check_layout_identity(layout, data, row, expected)
        if requested and requested != target:
            raise ValueError(
                f"layout belongs to {target} manifest, which conflicts with requested robot {requested}"
            )
        break
    else:
        target = requested or source
        if (
            not requested
            and track in {"panda_gripper", "fr3_sharpa", DUAL_ARX5, "dual_arx5_sharpa"}
            and track != source
        ):
            raise ValueError(
                f"{path} is under embodiments/{track} without manifest.json; "
                f"pass --embodiment {track} for eval or supply the matching robot config for run"
            )
    if target != source and (source, target) != ("panda_gripper", "fr3_sharpa"):
        raise ValueError(f"layout embodiment {source} differs from {target}")
    return target


def trial_task_id(config):
    """Use the manifest identity for replay receipts, the entry ID for native runs."""
    layout = getattr(config, "layout", None)
    return layout["task_id"] if layout is not None else config.task_id


def layout_id_for(data):
    digest = hashlib.sha256(_json(data).encode()).hexdigest()[:20]
    return f"{data['task_id']}-{digest}"


_layout_id = layout_id_for


def robot_embodiment(robot) -> str:
    """Classify the canonical evaluation embodiment from a resolved robot config."""
    if OmegaConf.is_config(robot):
        robot = OmegaConf.to_container(robot, resolve=True)
    if not isinstance(robot, dict):
        raise ValueError("invalid robot inventory: expected mapping")
    arms_map = robot.get("arms")
    if not isinstance(arms_map, dict) or not arms_map:
        raise ValueError("invalid robot inventory: expected non-empty 'arms' mapping")
    arms = list(arms_map.values())
    if not all(isinstance(arm, dict) for arm in arms):
        raise ValueError("invalid robot inventory")
    names = []
    hands = []
    for arm in arms:
        name = str(arm.get("name") or "").lower()
        names.append(name)
        hands.append(
            "sharpa" in name
            or arm.get("end_effector_type") == "dexterous_hand"
            or arm.get("gripper_max_width_m") is None
        )
    if len(arms) == 1:
        if names[0].startswith("fr3") and hands[0]:
            return "fr3_sharpa"
        if names[0].startswith("arx5") and hands[0]:
            return "arx5_dexterous"
        if names[0].startswith(("panda", "fr3")) and not hands[0]:
            return "panda_gripper"
    if len(arms) == 2 and all(name.startswith("arx5") for name in names):
        if all(hands):
            return "dual_arx5_sharpa"
        if not any(hands):
            return DUAL_ARX5
    raise ValueError(f"unknown layout embodiment for {names}")


def summarize_entity(entity) -> dict:
    """Keep only portable scene-level entity identity, asset path, and spawn pose."""
    item = entity if isinstance(entity, dict) else asdict(entity)
    params = item.get("parameters") or {}
    entry = {
        "entity_id": item["entity_id"],
        "role": item["role"],
        "asset_id": canonical_asset_id(item["asset_id"]),
        "kind": item.get("kind", "usd"),
        "position": [float(x) for x in item["position"]],
    }
    ori = params.get("initial_orientation_wxyz", item.get("orientation_wxyz"))
    if ori is not None:
        entry["orientation_wxyz"] = [float(x) for x in ori]
    for path_key in ("usd_path", "visual_usd_path"):
        value = params.get(path_key, item.get(path_key))
        if value is not None:
            entry[path_key] = value
    scale = params.get("scale", item.get("scale"))
    if scale is not None:
        entry["scale"] = (
            [float(x) for x in scale] if isinstance(scale, (list, tuple)) else float(scale)
        )
    return entry


def layout_entities(layout: dict) -> list[dict]:
    return list(layout["entities"])


def _quaternion_angle_deg(left, right) -> float:
    q0 = np.asarray(left, dtype=float)
    q1 = np.asarray(right, dtype=float)
    if q0.shape != (4,) or q1.shape != (4,):
        return 180.0
    if not (np.all(np.isfinite(q0)) and np.all(np.isfinite(q1))):
        return 180.0
    n0 = float(np.linalg.norm(q0))
    n1 = float(np.linalg.norm(q1))
    if not (math.isfinite(n0) and math.isfinite(n1)) or n0 <= 0.0 or n1 <= 0.0:
        return 180.0
    dot = abs(float(np.dot(q0, q1)) / (n0 * n1))
    if not math.isfinite(dot):
        return 180.0
    return math.degrees(2.0 * math.acos(min(1.0, dot)))


def canonical_asset_id(asset_id):
    if isinstance(asset_id, str) and asset_id.startswith(("rbench/", "ruabench/")):
        _, name = asset_id.split("/", 1)
        if name and "/" not in name:
            return name
    return asset_id


def _entity_matches(saved: dict, actual: dict) -> bool:
    if canonical_asset_id(saved.get("asset_id")) != canonical_asset_id(actual.get("asset_id")):
        return False
    for field in ("role", "kind", "usd_path", "visual_usd_path"):
        if saved.get(field) != actual.get(field):
            return False
    saved_pos = np.asarray(saved["position"], dtype=float)
    actual_pos = np.asarray(actual["position"], dtype=float)
    if (
        saved_pos.shape != (3,)
        or actual_pos.shape != (3,)
        or not (np.all(np.isfinite(saved_pos)) and np.all(np.isfinite(actual_pos)))
    ):
        return False
    if float(np.linalg.norm(saved_pos - actual_pos)) > 1e-3:
        return False
    saved_ori = saved.get("orientation_wxyz")
    actual_ori = actual.get("orientation_wxyz")
    if saved_ori is not None or actual_ori is not None:
        s_q = saved_ori if saved_ori is not None else [1.0, 0.0, 0.0, 0.0]
        a_q = actual_ori if actual_ori is not None else [1.0, 0.0, 0.0, 0.0]
        if _quaternion_angle_deg(s_q, a_q) > 0.5:
            return False
    saved_scale = saved.get("scale")
    actual_scale = actual.get("scale")
    if (saved_scale is None) != (actual_scale is None):
        return False
    if saved_scale is not None:
        s_scale = np.asarray(saved_scale, dtype=float)
        a_scale = np.asarray(actual_scale, dtype=float)
        if s_scale.shape != a_scale.shape or s_scale.shape not in {(), (3,)}:
            return False
        if not (np.all(np.isfinite(s_scale)) and np.all(np.isfinite(a_scale))):
            return False
        if not np.allclose(s_scale, a_scale, atol=1e-4, rtol=0.0):
            return False
    return True


def verify_scene(layout, scene, output, *, cross_embodiment=False):
    """Compare portable entity identity, assets, and spawn poses before building USD assets."""
    expected_entities = _paths(layout["entities"])
    actual_entities = _paths([summarize_entity(e) for e in scene.entities])
    cross_embodiment = bool(cross_embodiment)
    differences = []
    if scene.label != get_task_registry().source_task_id(layout["task_id"]):
        differences.append("scene.label")

    saved = {entity["entity_id"]: entity for entity in expected_entities}
    sampled = {entity["entity_id"]: entity for entity in actual_entities}
    if set(saved) != set(sampled):
        differences.append("scene.entities IDs")
    for name in sorted(saved.keys() & sampled.keys()):
        if (
            cross_embodiment
            and saved[name].get("role") == "robot"
            and sampled[name].get("role") == "robot"
        ):
            continue
        if not _entity_matches(saved[name], sampled[name]):
            differences.append(f"scene.entities.{name}")
    if differences:
        write_differences(output, sorted(differences))
        raise LayoutMismatch(sorted(differences), layout_id=layout["layout_id"])


def _physics(world, offset):
    state = world.capture_physics()

    def record(value):
        result = {key: tensor.detach().cpu().tolist() for key, tensor in value.items()}
        for row in result["root"]:
            row[:3] = [position - origin for position, origin in zip(row[:3], offset)]
        return result

    def targets(arm):
        return {
            key: arm[key].detach().cpu().tolist() for key in ("position_target", "effort_target")
        } | {"gripper_force": arm["gripper_force"]}

    extras = {
        name: {"physics": record(arm["physics"]), **targets(arm)}
        for name, arm in state.get("extra_robots", {}).items()
    }
    return {
        "robot": record(state["robot"]),
        "objects": [
            {"entity_id": name, "body": field, **record(value)}
            for (name, field), value in state["objects"].items()
        ],
        **targets(state),
        **({"extra_robots": extras} if extras else {}),
    }


def initial_record(slot):
    return {
        "sim_time_s": slot.state["sim_time_s"],
        "physics": _physics(slot.world, slot.offset),
        "appearance": _paths(slot.world.scene.loader.data.get("appearance", {})),
        "instruction": episode_instruction(slot.task),
    }


def capture(slot, initial, *, settle_time_s=None):
    language = task_language(slot.task)
    config = slot.config
    resolved = config.as_dict()
    env = resolved["environment"]
    run = resolved["run"]
    sim = env.get("simulation") or {}
    camera = env.get("camera") or {}
    wrist = camera.get("wrist") or {}
    protocol = {
        "physics_hz": int(sim.get("physics_hz", 200)),
        "control_hz": run.get("control_hz", camera.get("frequency_hz", 20)),
        "camera_hz": camera.get("frequency_hz", run.get("control_hz", 20)),
        "camera_enabled": bool(camera.get("enabled", True)),
        "wrist_camera_enabled": bool(wrist.get("enabled", True)),
        "tactile_feedback": bool(sim.get("tactile_feedback", False)),
    }
    if run.get("max_env_steps") is not None:
        protocol["max_env_steps"] = int(run["max_env_steps"])
    if run.get("max_sim_time_s") is not None:
        protocol["max_sim_time_s"] = float(run["max_sim_time_s"])
    effective_settle = settle_time_s if settle_time_s is not None else sim.get("initial_settle_s")
    if effective_settle is not None:
        protocol["initial_settle_s"] = float(effective_settle)

    data = {
        "schema": SCHEMA,
        "task_id": config.task_id,
        "scene": str((env.get("scene") or {}).get("kind", "warehouse")),
        "source_seed": int(slot.seed),
        "embodiment": robot_embodiment(env["robot"]),
        "protocol": protocol,
        "language": {
            "index": language.instructions.index(initial["instruction"]),
            "instruction": initial["instruction"],
        },
        "appearance": _paths(initial["appearance"]),
        "entities": _paths([summarize_entity(e) for e in slot.original.entities]),
        "physics": initial["physics"],
    }
    return {"layout_id": _layout_id(data), **data}


def _physics_complete(physics):
    def rows(value, width=None):
        return (
            isinstance(value, list)
            and len(value) == 1
            and isinstance(value[0], list)
            and (width is None or len(value[0]) == width)
            and all(
                not isinstance(x, (bool, np.bool_))
                and isinstance(x, (int, float, np.integer, np.floating))
                and math.isfinite(x)
                for x in value[0]
            )
        )

    def body(state, *, articulated=False):
        if not rows(state["root"], 13) or not math.isclose(
            math.hypot(*state["root"][0][3:7]), 1.0, abs_tol=1e-4
        ):
            return False
        if articulated or "position" in state or "velocity" in state:
            return rows(state["position"]) and rows(state["velocity"], len(state["position"][0]))
        return True

    def targets(arm):
        return (
            rows(arm["position_target"])
            and rows(arm["effort_target"])
            and math.isfinite(arm["gripper_force"])
        )

    return (
        body(physics["robot"], articulated=True)
        and all(
            body(item) and item["entity_id"] and item["body"] in {"body", "moving", "chain"}
            for item in physics["objects"]
        )
        and len({(item["entity_id"], item["body"]) for item in physics["objects"]})
        == len(physics["objects"])
        and targets(physics)
        and all(
            name and body(arm["physics"], articulated=True) and targets(arm)
            for name, arm in physics.get("extra_robots", {}).items()
        )
    )


def read(path, *, include_source=False):
    layout_id = None
    try:
        source = Path(path).read_bytes()
        raw = json.loads(source)
        identifier = raw.pop("layout_id")
        if raw.get("schema") not in SUPPORTED_SCHEMAS:
            raise LayoutMismatch(
                [
                    f"unsupported layout schema {raw.get('schema')!r}; expected {SCHEMA!r} "
                    "(use portable v2 layouts or regenerate with --save-layout)"
                ],
                layout_id=identifier if isinstance(identifier, str) else None,
            )
        if identifier == _layout_id(raw):
            layout_id = identifier
        if layout_id is None:
            raise LayoutMismatch(["layout_id does not match the saved contents"])
        data = _paths(raw, decode=True)
        seed = data["source_seed"]
        language = data["language"]
        protocol = data["protocol"]
        entities = data["entities"]
        if (
            not isinstance(data.get("task_id"), str)
            or not data["task_id"]
            or not isinstance(data.get("scene"), str)
            or not data["scene"]
            or not isinstance(data.get("embodiment"), str)
            or not data["embodiment"]
            or isinstance(seed, (bool, np.bool_))
            or not isinstance(seed, (int, np.integer))
            or seed < 0
            or not isinstance(protocol, dict)
            or not isinstance(entities, list)
            or not entities
            or not all(
                isinstance(e, dict)
                and isinstance(e.get("entity_id"), str)
                and isinstance(e.get("role"), str)
                and isinstance(e.get("asset_id"), str)
                and isinstance(e.get("position"), list)
                and len(e["position"]) == 3
                for e in entities
            )
            or not _physics_complete(data["physics"])
            or not isinstance(language, dict)
            or isinstance(language.get("index"), (bool, np.bool_))
            or not isinstance(language.get("index"), (int, np.integer))
            or language["index"] < 0
            or not isinstance(language.get("instruction"), str)
            or not language["instruction"]
        ):
            raise ValueError("incomplete portable layout fields or physics state")
        layout = {"layout_id": layout_id, **data}
        return (layout, source) if include_source else layout
    except LayoutMismatch:
        raise
    except (OSError, ValueError, KeyError, IndexError, TypeError, AttributeError) as error:
        raise LayoutMismatch([f"invalid layout {path}: {error}"], layout_id=layout_id) from error


def publish(path, data, *, valid):
    if data is None or not valid:
        return False
    write(path, data)
    return True


def write(path, data):
    path.write_text(
        json.dumps(data, ensure_ascii=False, allow_nan=False, indent=2) + "\n", encoding="utf-8"
    )


def replay_differences(layout, evidence, *, cross_embodiment=False, strict=True):
    differences = []
    if _paths(layout["appearance"]) != evidence["appearance"]:
        differences.append("appearance")
    if layout["language"]["instruction"] != evidence["instruction"]:
        differences.append("instruction")
    if not math.isclose(evidence["sim_time_s"], 0.0, abs_tol=1e-8):
        differences.append("initial simulation time")

    expected, actual = layout["physics"], evidence["physics"]
    expected_extras = expected.get("extra_robots", {})
    actual_extras = actual.get("extra_robots", {}) if "extra_robots" in expected else {}

    def bodies(state, extras):
        return {
            **({} if cross_embodiment else {("robot", "articulation"): state["robot"]}),
            **{(row["entity_id"], row["body"]): row for row in state["objects"]},
            **{(name, "arm"): arm["physics"] for name, arm in extras.items()},
        }

    def close(left, right, *, atol=1e-4):
        left_arr = np.asarray(left, dtype=float)
        right_arr = np.asarray(right, dtype=float)
        return (
            left_arr.shape == right_arr.shape
            and bool(np.all(np.isfinite(left_arr)))
            and bool(np.all(np.isfinite(right_arr)))
            and bool(np.allclose(left_arr, right_arr, atol=atol, rtol=0))
        )

    actual_bodies = bodies(actual, actual_extras)
    expected_bodies = bodies(expected, expected_extras)
    differences.extend(
        f"{key} unexpected" for key in sorted(actual_bodies.keys() - expected_bodies.keys())
    )
    for key, saved in expected_bodies.items():
        restored = actual_bodies.get(key)
        if restored is None:
            differences.append(f"{key} missing")
            continue
        is_robot = key == ("robot", "articulation") or key[1] == "arm"
        left = np.asarray(saved["root"][0], dtype=float)
        right = np.asarray(restored["root"][0], dtype=float)
        if (
            left.shape != (13,)
            or right.shape != (13,)
            or not (np.all(np.isfinite(left)) and np.all(np.isfinite(right)))
        ):
            differences.append(f"{key} position")
            differences.append(f"{key} orientation")
            differences.append(f"{key} velocity")
            continue
        pos_tol = 0.001 if strict else (0.005 if is_robot else 0.04)
        if float(np.linalg.norm(left[:3] - right[:3])) > pos_tol:
            differences.append(f"{key} position")
        angle = _quaternion_angle_deg(left[3:7], right[3:7])
        if strict:
            angle_tol, vel_atol = 0.1, 1e-4
            if cross_embodiment:
                angle_tol, vel_atol = (3.0, 0.35) if key[0].startswith("clutter") else (0.5, 0.15)
            if angle > angle_tol:
                differences.append(f"{key} orientation")
            if not close(left[7:], right[7:], atol=vel_atol):
                differences.append(f"{key} velocity")
            for field in ("position", "velocity"):
                if not close(saved.get(field, []), restored.get(field, []), atol=1e-4):
                    differences.append(f"{key} joint {field}")
        else:
            angle_tol = 0.5 if is_robot else 30.0
            vel_atol = 0.05 if is_robot else (0.35 if key[0].startswith("clutter") else 0.15)
            if angle > angle_tol:
                differences.append(f"{key} orientation")
            if not close(left[7:], right[7:], atol=vel_atol):
                if is_robot:
                    differences.append(f"{key} velocity")
                else:
                    # A single post-settle velocity sample cannot establish object stability.
                    logging.getLogger(__name__).warning(
                        "Layout %s %s velocity differs from snapshot "
                        "(max component delta %.4g m/s, %.4g rad/s)",
                        layout.get("layout_id", "<unknown>"),
                        key,
                        np.max(np.abs(left[7:10] - right[7:10])),
                        np.max(np.abs(left[10:] - right[10:])),
                    )
            if "position" in saved or "position" in restored:
                joint_pos_tol = 0.005 if is_robot else 0.02
                if not close(
                    saved.get("position", []), restored.get("position", []), atol=joint_pos_tol
                ):
                    differences.append(f"{key} joint position")
            if "velocity" in saved or "velocity" in restored:
                joint_vel_tol = 0.1 if is_robot else 0.25
                if not close(
                    saved.get("velocity", []), restored.get("velocity", []), atol=joint_vel_tol
                ):
                    differences.append(f"{key} joint velocity")
    if strict:
        for field in ("position_target", "effort_target", "gripper_force"):
            if not cross_embodiment and not close(expected[field], actual[field]):
                differences.append(field)
            for name in expected_extras.keys() & actual_extras.keys():
                if not close(expected_extras[name][field], actual_extras[name][field]):
                    differences.append(f"{name} {field}")
    return differences
