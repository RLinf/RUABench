"""Load and identify frozen layout trials and their paired assets."""

from __future__ import annotations

import hashlib
import json
import os
import shlex
import subprocess
from pathlib import Path
from typing import Any

from ruabench.core.config import get_task_registry, read_document
from ruabench.env.robot.profile import ROBOT_CONFIGS, load_robot_profile
from ruabench.runner.evaluation.policy_spec import PolicySpec
from ruabench.runner.evaluation.report.trial import member as member
from ruabench.runner.evaluation.report.trial import read_json as read_json
from ruabench.runner.evaluation.report.trial import trial_id as trial_id
from ruabench.runner.recording.eval_layout import (
    LAYOUT_TABLE_SCHEMA,
    LAYOUT_TABLE_SCHEMAS,
    check_layout_identity,
    layout_target,
    layout_trials,
)
from ruabench.runner.recording.eval_layout import robot_embodiment as _robot_embodiment

HERE = Path(__file__).resolve().parents[4]
ASSET_REPO = "RLinf/RUABench"
DEFAULT_ASSET_REVISION = "main"
SUPPORTED_ASSET_REPOS = {
    ASSET_REPO: ("asset", DEFAULT_ASSET_REVISION),
}
ALL_SCENES = ("home", "laboratory", "warehouse")

LAYOUT_RUNTIME_DEFAULTS = {
    "physics_profile": "frozen",
    "parallel_physics_threads": None,
    "render_phase_s": None,
}

# Repo-level release tags and host-local binary paths should not invalidate
# byte-identical per-trial layouts when resuming or summarizing across machines.
NON_INVALIDATING_IDENTITY_KEYS = frozenset(
    {"layout_revision", "manifest_sha256", "release", "completed_utc", "controller_bin"}
)
_HOST_LOCAL_ARG_FLAGS = frozenset(
    {"--planner-python", "--planner-cache", "--kit-cache", "--env-python"}
)


def _strip_host_local_flags(tokens: list[str]) -> list[str]:
    result: list[str] = []
    index = 0
    while index < len(tokens):
        token = tokens[index]
        flag = token.split("=", 1)[0]
        if flag in _HOST_LOCAL_ARG_FLAGS:
            index += 1 if "=" in token else 2
            continue
        result.append(token)
        index += 1
    return result


def _normalize_extra_args(raw: Any) -> Any:
    if not isinstance(raw, (list, tuple)):
        return raw
    tokens = [str(item) for item in raw]
    result: list[str] = []
    index = 0
    while index < len(tokens):
        token = tokens[index]
        flag, has_eq, inline = token.partition("=")
        if flag in _HOST_LOCAL_ARG_FLAGS:
            index += 1 if has_eq else 2
            continue
        if flag == "--env-args":
            value = inline if has_eq else (tokens[index + 1] if index + 1 < len(tokens) else "")
            index += 1 if has_eq else 2
            cleaned = _strip_host_local_flags(shlex.split(value))
            if cleaned:
                result.extend(("--env-args", shlex.join(cleaned)))
            continue
        result.append(token)
        index += 1
    return result


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def asset_source(repository: str, revision: str | None) -> tuple[str, str]:
    """Resolve the dataset's directory and revision for a frozen layout suite."""
    if not isinstance(repository, str) or repository not in SUPPORTED_ASSET_REPOS:
        raise ValueError(f"unsupported paired asset repository: {repository!r}")
    subdir, default_revision = SUPPORTED_ASSET_REPOS[repository]
    if revision is None:
        return subdir, default_revision
    return subdir, asset_ref(revision)


def asset_ref(value: str) -> str:
    if not isinstance(value, str) or not value.strip() or value != value.strip():
        raise ValueError(f"expected a non-empty asset revision ref, got {value!r}")
    return value


def git_output(repo: Path, *args: str) -> str:
    return (
        subprocess.check_output(["git", "-C", str(repo), *args], stderr=subprocess.DEVNULL)
        .decode("utf-8")
        .strip()
    )


def task_track(tasks, requested=None):
    """Use a dedicated entry, an explicit track or the task's native robot."""
    registry = get_task_registry()
    entries = {registry.resolve_task_id(name) for name in tasks}
    tracks = {registry.task_embodiment(entry) for entry in entries}
    tracks.discard(None)
    if requested:
        tracks.add(requested)
    if not tracks:
        # Most catalogue entries specify the robot only in the task YAML.
        tracks = {detect_task_embodiment(entry) for entry in entries if entry in registry.TASK_IDS}
    if len(tracks) > 1:
        raise ValueError("task selection conflicts with --embodiment or spans multiple tracks")
    return next(iter(tracks), None)


def select_trials(
    table: dict[str, Any],
    *,
    embodiment: str = "panda_gripper",
    tasks: list[str] | tuple[str, ...] = (),
    scenes: list[str] | tuple[str, ...] = (),
    layout_indices: list[int] | tuple[int, ...] = (),
    shard: int = 0,
    shards: int = 1,
    limit: int | None = None,
) -> tuple[list[dict[str, Any]], list[str]]:
    """Select and deterministically shard trials from a supported layout manifest."""
    if (
        not isinstance(table, dict)
        or table.get("schema") not in LAYOUT_TABLE_SCHEMAS
        or table.get("embodiment") != embodiment
    ):
        raise ValueError(f"expected a {embodiment} {LAYOUT_TABLE_SCHEMA} manifest")
    if not 0 <= shard < shards:
        raise ValueError("require 0 <= shard < shards")
    if limit is not None and limit <= 0:
        raise ValueError("limit must be positive")
    registry = get_task_registry()
    task_track(tasks, embodiment)
    trials = layout_trials(table)
    available = {row["task"] for row in trials}
    task_filter = []
    for name in tasks:
        entry = registry.resolve_task_id(name)
        # Published mirrors keep their original task keys and file hashes.
        if entry not in available and registry.task_embodiment(entry) == embodiment:
            entry = registry.source_task_id(entry)
        if entry not in task_filter:
            task_filter.append(entry)
    task_set = set(task_filter)
    scene_set = set(scenes)
    index_set = set(layout_indices)

    seen_ids: set[str] = set()
    matched: list[dict[str, Any]] = []
    present_tasks: set[str] = set()
    for row in trials:
        task = row["task"]
        if task_set and task not in task_set:
            continue
        if scene_set and row["scene"] not in scene_set:
            continue
        if index_set and row.get("layout_index") not in index_set:
            continue
        tid = trial_id(row)
        if tid in seen_ids:
            raise ValueError(f"duplicate trial in manifest: {tid}")
        seen_ids.add(tid)
        present_tasks.add(task)
        matched.append(row)

    matched.sort(key=lambda r: (r["task"], r["scene"], r.get("layout_index", -1), r["seed"]))
    sharded = [row for idx, row in enumerate(matched) if idx % shards == shard]
    if limit is not None:
        sharded = sharded[:limit]
    missing_tasks = [t for t in task_filter if t not in present_tasks]
    return sharded, missing_tasks


def check_policy_arms(embodiment: str, contract_arms: list[dict]) -> None:
    """Validate the policy once against the target robot, including mirrored layouts."""
    arms = read_document(ROBOT_CONFIGS[embodiment])["arms"]
    if len(contract_arms) != len(arms) or {a["arm_id"] for a in contract_arms} != set(arms):
        raise ValueError(f"Policy arm IDs do not match {embodiment}")
    for arm in contract_arms:
        profile = load_robot_profile(arms[arm["arm_id"]])
        hand_joints = () if profile.supports_gripper_width else profile.hand_joint_names
        if (
            tuple(arm["joint_names"]) != profile.arm_joint_names
            or tuple(arm.get("hand_joint_names") or ()) != hand_joints
        ):
            raise ValueError(f"Policy joint order for {arm['arm_id']} does not match {embodiment}")


def check_layout(
    layout_path: Path,
    row: dict[str, Any],
    *,
    contract_metadata: dict | None = None,
    expected_embodiment: str | None = None,
) -> None:
    data = layout_path.read_bytes()
    obj = json.loads(data)
    check_layout_identity(obj, data, row, expected_embodiment)
    if contract_metadata is not None:
        contract = contract_metadata["contract"]
        protocol = obj.get("protocol") or {}
        expected_hz = contract["control_hz"]
        needs_wrist = any(arm.get("wrist_view") is not None for arm in contract["arms"])
        if not (
            protocol.get("camera_enabled", True)
            and (not needs_wrist or protocol.get("wrist_camera_enabled", True))
            and protocol.get("camera_hz", protocol.get("control_hz")) == expected_hz
            and protocol.get("physics_hz") == 200
        ):
            raise ValueError(
                f"policy evaluation requires 200 Hz physics and {expected_hz} Hz cameras: "
                f"{layout_path}"
            )


def build_identity(
    row: dict[str, Any],
    *,
    spec: PolicySpec,
    factory: str | None,
    tier: dict[str, Any],
    method: str,
    checkpoint: str,
    layout_revision: str | None,
    asset_revision: str,
    manifest_sha256: str,
    asset_repo: str = ASSET_REPO,
    release: str | None = None,
    contract_metadata: dict | None = None,
    extra_args: list[str] | tuple[str, ...] = (),
    controller_bin: str | None = None,
    layout_condition: dict | None = None,
) -> dict[str, Any]:
    return {
        "row": row,
        **LAYOUT_RUNTIME_DEFAULTS,
        "layout_sha256": row["sha256"],
        "layout_condition": layout_condition,
        "layout_id": row["layout_id"],
        "seed": row["seed"],
        "policy": spec.name,
        "factory": factory,
        "control_hz": spec.control_hz,
        "chunk_size": (
            contract_metadata["contract"]["execute_steps"]
            if contract_metadata is not None
            and contract_metadata["contract"].get("execute_steps") is not None
            else spec.chunk_size
        ),
        **({"contract": contract_metadata["contract"]} if contract_metadata is not None else {}),
        "difficulty": tier["difficulty"],
        "mode": tier["mode"],
        "time_scale": tier["time_scale"],
        "method": method,
        "method_kind": spec.kind,
        "checkpoint": checkpoint,
        "extra_args": list(extra_args),
        "controller_bin": controller_bin,
        "asset_repo": asset_repo,
        "asset_revision": asset_revision,
        "layout_revision": layout_revision,
        "manifest_sha256": manifest_sha256,
        "release": release,
    }


def identity_matches(recorded: Any, expected: dict[str, Any]) -> bool:
    if not isinstance(recorded, dict):
        return False
    for key, value in expected.items():
        if key in NON_INVALIDATING_IDENTITY_KEYS:
            continue
        # Receipts written before asset_repo was recorded only recorded asset_revision.
        if key == "asset_repo" and key not in recorded and value == ASSET_REPO:
            continue
        if key == "extra_args":
            actual = _normalize_extra_args(recorded.get(key, []))
            value = _normalize_extra_args(value)
        else:
            actual = recorded.get(key, LAYOUT_RUNTIME_DEFAULTS.get(key))
        if actual != value:
            return False
    return True


def load_layout_source(
    *, local_layouts: Path, embodiment: str
) -> tuple[dict[str, Any], Path, dict[str, Any], Any]:
    def local_file(rel_path: str) -> Path:
        path = member(local_layouts, rel_path)
        if not path.is_file():
            raise FileNotFoundError(f"missing layout file in local snapshot: {path}")
        return path

    version = read_json(local_file("version.json"))
    manifest = local_file(f"{embodiment}/manifest.json")
    return version, manifest, read_json(manifest), local_file


def resolve_assets(
    *,
    asset_root: Path | None,
    asset_revision: str | None = None,
    cache: Path | None,
    asset_repo: str = ASSET_REPO,
    use_env_asset_root: bool = True,
    use_local_checkout_assets: bool | None = None,
) -> Path:
    if asset_root is not None:
        resolved = asset_root.resolve()
        if not resolved.is_dir():
            raise FileNotFoundError(f"--asset-root does not exist: {resolved}")
        return resolved
    if use_env_asset_root:
        env_root = os.environ.get("RUABENCH_USD_ASSETS", "").strip()
        if env_root:
            resolved = Path(env_root).expanduser().resolve()
            if not resolved.is_dir():
                raise FileNotFoundError(f"RUABENCH_USD_ASSETS does not exist: {resolved}")
            return resolved
    subdir, ref = asset_source(asset_repo, asset_revision)
    if use_local_checkout_assets is None:
        use_local_checkout_assets = cache is None
    if use_local_checkout_assets:
        for directory in (Path.cwd(), HERE):
            local_assets = directory / "assets"
            if (local_assets / "ASSET_VERSION.json").is_file():
                return local_assets.resolve()
    if cache is None:
        raise ValueError(
            "specify --asset-root, RUABENCH_USD_ASSETS, a local ./assets bundle, "
            "or --cache to locate suite assets"
        )
    cache_subdir = asset_repo.replace("/", "--")
    local_dir = member(cache.resolve() / cache_subdir, ref)
    from huggingface_hub import snapshot_download

    downloaded = Path(
        snapshot_download(
            asset_repo,
            repo_type="dataset",
            revision=ref,
            local_dir=local_dir,
            allow_patterns=[f"{subdir}/**"],
        )
    )
    return downloaded / subdir


def detect_layout_embodiment(layout_path: Path) -> str:
    """Read the recorded embodiment without resolving any assets."""
    embodiment = read_json(layout_path).get("embodiment")
    if not isinstance(embodiment, str) or not embodiment:
        raise ValueError(f"portable layout missing embodiment: {layout_path}")
    return embodiment


def detect_task_embodiment(task: str) -> str:
    """Resolve the default evaluation embodiment of a native task YAML without loading assets."""
    from omegaconf import OmegaConf

    from ruabench.core.config import (
        config_default_path,
        group_default_path,
        merge,
        read_task_layers,
    )
    from ruabench.env.robot.profile import resolve_robot_config

    task_config_path = get_task_registry().task_config_path
    source = (
        Path(task).resolve() if str(task).endswith((".yaml", ".yml")) else task_config_path(task)
    )
    robot_selection = None
    overrides: dict[str, Any] = {}
    for owner, layer in read_task_layers(source):
        if "robot" in layer.get("defaults", {}):
            robot_selection = config_default_path("robot", layer["defaults"]["robot"], owner)
        overrides = merge(overrides, layer.get("overrides", {}))
    robot = read_document(robot_selection or group_default_path("robot"))
    robot = merge(robot, overrides.get("robot", {}))
    robot = OmegaConf.to_container(resolve_robot_config(robot), resolve=True)
    return _robot_embodiment(robot)


def resolve_single_layout_embodiment(
    layout_path: Path,
    requested: str | None,
    *,
    spec: PolicySpec,
) -> str:
    """Resolve the target embodiment for a single frozen layout file."""
    data = layout_path.read_bytes()
    obj = json.loads(data)
    target = layout_target(layout_path, obj, data, requested)
    if spec.kind == "agent" and target != obj["embodiment"]:
        if spec.controller_layout_sources.get(target) != obj["embodiment"]:
            raise ValueError(f"{spec.name} does not support this layout overlay")
    return target
