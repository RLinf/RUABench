"""YAML configuration I/O, path resolution, task layers, validation, and scalar schemas."""

from __future__ import annotations

import os
import re
from collections.abc import Mapping
from copy import deepcopy
from importlib import import_module
from math import isfinite
from pathlib import Path

import numpy as np
import yaml
from omegaconf import DictConfig, ListConfig, OmegaConf
from omegaconf.errors import OmegaConfBaseException

# --- Scalar & vector schema primitives ---

_BOOL = (bool, np.bool_)
_INT = (int, np.integer)
_REAL = (*_INT, float, np.floating)


def _is_strict_int(value) -> bool:
    return not isinstance(value, _BOOL) and isinstance(value, _INT)


def _is_finite_real(value) -> bool:
    return not isinstance(value, _BOOL) and isinstance(value, _REAL) and isfinite(float(value))


def _bounded(value, name, min_value, max_value, positive, non_negative):
    if positive and value <= 0:
        raise ValueError(f"{name} must be positive")
    if non_negative and value < 0:
        raise ValueError(f"{name} must be non-negative")
    if min_value is not None and value < min_value:
        raise ValueError(f"{name} must be at least {min_value}")
    if max_value is not None and value > max_value:
        raise ValueError(f"{name} must be at most {max_value}")
    return value


def as_float(
    value, name, *, min_value=None, max_value=None, positive=False, non_negative=False
) -> float:
    if isinstance(value, _BOOL) or not isinstance(value, _REAL):
        raise ValueError(f"{name} must be a finite number")
    try:
        result = float(value)
    except OverflowError:
        raise ValueError(f"{name} must be a finite number") from None
    if not isfinite(result):
        raise ValueError(f"{name} must be a finite number")
    return _bounded(result, name, min_value, max_value, positive, non_negative)


def as_int(
    value, name, *, min_value=None, max_value=None, positive=False, non_negative=False
) -> int:
    if not _is_strict_int(value):
        raise ValueError(f"{name} must be an integer")
    return _bounded(int(value), name, min_value, max_value, positive, non_negative)


def as_bool(value, name) -> bool:
    if not isinstance(value, _BOOL):
        raise ValueError(f"{name} must be boolean")
    return bool(value)


def as_vec(value, length, name, *, dtype=float) -> tuple[float, ...]:
    """Validate a flat numeric vector before conversion, preserving integer strictness."""
    valid_shape = (
        value.shape == (length,)
        if isinstance(value, np.ndarray)
        else isinstance(value, (list, tuple, ListConfig)) and len(value) == length
    )
    if not valid_shape:
        raise ValueError(f"{name} must be a vector of length {length}")
    target = np.dtype(dtype)
    if target.kind in "iu":
        limits = np.iinfo(target)
        return tuple(
            as_int(v, f"{name}[{i}]", min_value=limits.min, max_value=limits.max)
            for i, v in enumerate(value)
        )
    if target.kind != "f":
        raise ValueError(f"{name} requires a real numeric dtype")
    result = tuple(as_float(v, f"{name}[{i}]") for i, v in enumerate(value))
    if target == np.dtype(float):
        return result
    with np.errstate(over="ignore"):
        result = tuple(float(target.type(v)) for v in result)
    if not all(map(isfinite, result)):
        raise ValueError(f"{name} must remain finite after conversion to {target}")
    return result


def as_vec2(value, name) -> tuple[float, float]:
    return as_vec(value, 2, name)


def as_vec3(value, name) -> tuple[float, float, float]:
    return as_vec(value, 3, name)


def as_quat_wxyz(value, name) -> tuple[float, float, float, float]:
    """Validate components without normalizing or reordering them."""
    return as_vec(value, 4, name)


def as_range(value, name, *, allow_equal=True) -> tuple[float, float]:
    lo, hi = as_vec2(value, name)
    if lo > hi or (lo == hi and not allow_equal):
        order = "nondecreasing" if allow_equal else "strictly increasing"
        raise ValueError(f"{name} must be an {order} [min, max] range")
    return lo, hi


def reject_unknown_keys(mapping_obj, allowed, context):
    if not isinstance(mapping_obj, Mapping):
        raise ValueError(f"{context} must be a mapping")
    unknown = set(mapping_obj).difference(allowed)
    if unknown:
        raise ValueError(f"unknown {context} fields: {sorted(unknown, key=str)}")


# --- YAML I/O and path utilities ---


def resource_root_path() -> Path:
    asset_root = os.environ.get("RUABENCH_USD_ASSETS")
    if asset_root:
        assets_path = Path(os.path.abspath(Path(asset_root).expanduser()))
        if assets_path.name == "assets":
            return assets_path.parent
    package = Path(__file__).resolve().parents[1]
    checkout = package.parent
    return (
        checkout
        if (checkout / "assets/scenes/workcells/warehouse/configs").is_dir()
        else package / "resources"
    )


class StrictLoader(getattr(yaml, "CSafeLoader", yaml.SafeLoader)):
    pass


def _mapping(loader, node, deep=False):
    result = {}
    for k, v in node.value:
        key = loader.construct_object(k, deep=deep)
        if not isinstance(key, str) or key in result:
            raise ValueError(f"Duplicate or non-string YAML key: {key}")
        result[key] = loader.construct_object(v, deep=deep)
    return result


StrictLoader.add_constructor(yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG, _mapping)


def read_yaml(path):
    return yaml.load(Path(path).read_text(encoding="utf-8"), Loader=StrictLoader)


def keys(value, required, optional=(), context="configuration"):
    if (
        not isinstance(value, (dict, DictConfig))
        or not set(required) <= value.keys()
        or set(value) - set(required) - set(optional)
    ):
        raise ValueError(
            f"Invalid {context} keys; required={sorted(required)}, optional={sorted(optional)}"
        )


def mapping(value, location: str, allowed: set[str]) -> dict:
    if not isinstance(value, (dict, DictConfig)):
        raise ValueError(f"{location} must be a mapping")
    unknown = set(value) - allowed
    if unknown:
        raise ValueError(f"unknown {location} fields: {sorted(unknown)}")
    return (
        OmegaConf.to_container(value, resolve=False)
        if isinstance(value, DictConfig)
        else dict(value)
    )


def _atomic_base(base, override, atomic_keys):
    result = deepcopy(base)
    for key, value in override.items():
        if key in atomic_keys:
            result.pop(key, None)
        elif isinstance(result.get(key), dict) and isinstance(value, dict):
            result[key] = _atomic_base(result[key], value, atomic_keys)
    return result


def merge(base: dict, override: dict, *, atomic_keys=()) -> dict:
    if atomic_keys:
        base = _atomic_base(base, override, set(atomic_keys))
    try:
        return OmegaConf.to_container(OmegaConf.merge(base, override), resolve=False)
    except OmegaConfBaseException as error:
        raise ValueError(f"invalid configuration merge: {error}") from error


_DOCUMENT_CACHE: dict[tuple[str, int, int], dict] = {}


def read_document(path, sources=None):
    path = Path(path).resolve()
    st = path.stat()
    key = (str(path), st.st_mtime_ns, st.st_size)
    cached = _DOCUMENT_CACHE.get(key)
    if cached is None:
        cached = yaml.load(path.read_bytes().decode("utf-8"), Loader=StrictLoader)
        if not isinstance(cached, dict):
            raise ValueError(f"configuration must be a mapping: {path}")
        if len(_DOCUMENT_CACHE) >= 2048:
            _DOCUMENT_CACHE.clear()
        _DOCUMENT_CACHE[key] = cached
    if sources is not None:
        sources.append({"path": str(path)})
    return deepcopy(cached)


def resolve_path(value, base_dir, location):
    if value is None:
        return None
    if not isinstance(value, (str, Path)) or not str(value).strip():
        raise ValueError(f"{location} must be a nonempty path")
    value = str(value)
    if "${" in value:
        raise ValueError(f"{location} path interpolation is not supported")
    if value.startswith(("package://ruabench/", "package://rbench/")):
        root = Path(__file__).parents[1].resolve()
        resolved = (root / value.split("/", 3)[3]).resolve()
        if not resolved.is_relative_to(root):
            raise ValueError("Package resource path escapes ruabench")
        return str(resolved)
    path = Path(value).expanduser()
    if path.is_absolute():
        return str(path.resolve())
    asset_root = os.environ.get("RUABENCH_USD_ASSETS")
    if asset_root:
        # Shipped YAML configs reference release assets relative to checkout/assets.
        authored = Path(os.path.abspath(Path(base_dir).resolve() / path))
        checkout_assets = CONFIG_DIR.resolve().parents[1] / "assets"
        if authored.is_relative_to(checkout_assets):
            return str(
                (Path(asset_root).expanduser() / authored.relative_to(checkout_assets)).resolve()
            )
    return str((Path(base_dir) / path).resolve())


# --- Configuration paths and task layers ---

CONFIG_GROUPS = ("simulation", "robot", "camera", "scene", "rendering", "runtime")
CONFIG_DEFAULTS = (*CONFIG_GROUPS, "realtime_rendering")
CONFIG_DIR = Path(__file__).parent.parent / "configs"
DEFAULT_POLICY_CONFIG = {"kind": "none", "factory": None}
GROUP_DEFAULT_FILES = {
    "simulation": "simulation.yaml",
    "robot": "robots/panda_single.yaml",
    "camera": "cameras/standard.yaml",
    "scene": "scene.yaml",
    "rendering": "rendering/offline.yaml",
    "runtime": "runtime.yaml",
}
PATH_FIELDS = {
    "robot": ("usd_path", "planner_model"),
    "scene": ("workcell_path",),
    "rendering": ("hdr", "cache_snapshot"),
    "runtime": ("output",),
}


def group_default_path(name, *, config_dir=CONFIG_DIR) -> Path:
    return (config_dir / GROUP_DEFAULT_FILES.get(name, f"{name}.yaml")).resolve()


def config_default_path(name, value, owner, *, config_dir=CONFIG_DIR):
    if not isinstance(value, str) or not value:
        raise ValueError(f"defaults.{name} must name a YAML file")
    if not value.startswith((".", "/", "~")):
        candidate = (config_dir / value).resolve()
        if candidate.is_relative_to(Path(config_dir).resolve()) and (
            Path(value).name == value or candidate.is_file()
        ):
            return str(candidate)
    return resolve_path(value, owner.parent, f"defaults.{name}")


def _prepare_robot_paths(result: dict, base_dir: Path) -> None:
    if isinstance(result.get("arms"), Mapping):
        for arm_id, arm in list(result["arms"].items()):
            if not isinstance(arm, Mapping):
                continue
            arm_copy = dict(arm)
            model = arm_copy.get("model")
            if model is not None and ("/" in str(model) or str(model).endswith((".yaml", ".yml"))):
                candidate = (base_dir / str(model)).resolve()
                arm_copy["model"] = str(
                    candidate
                    if candidate.is_file()
                    else (CONFIG_DIR / "robots" / str(model)).resolve()
                )
            for field in ("usd_path", "wrist_camera"):
                if arm_copy.get(field) is not None:
                    arm_copy[field] = resolve_path(
                        arm_copy[field], base_dir, f"robot.arms.{arm_id}.{field}"
                    )
            planner = arm_copy.get("planner_model")
            if planner is not None and ("/" in str(planner) or Path(str(planner)).is_absolute()):
                arm_copy["planner_model"] = resolve_path(
                    planner, base_dir, f"robot.arms.{arm_id}.planner_model"
                )
            result["arms"][arm_id] = arm_copy
    motion = result.get("motion")
    if motion is None:
        return
    if "cache_dir" in motion:
        motion["cache_dir"] = resolve_path(motion["cache_dir"], base_dir, "robot.motion.cache_dir")
    if "python" in motion:
        value = motion["python"]
        motion["python"] = resolve_path(value, base_dir, "robot.motion.python")
        if value is not None:
            # Resolving a venv executable symlink selects the base interpreter instead.
            motion["python"] = os.path.abspath(base_dir / Path(value).expanduser())


def _prepare_rendering_paths(result: dict, base_dir: Path) -> None:
    if result.get("appearance", {}).get("candidates"):
        result["appearance"]["candidates"] = resolve_path(
            result["appearance"]["candidates"], base_dir, "rendering.appearance.candidates"
        )
    for field in ("directory", "texture"):
        if result.get("background", {}).get(field):
            result["background"][field] = resolve_path(
                result["background"][field], base_dir, f"rendering.background.{field}"
            )


def _prepare_scene_paths(result: dict, base_dir: Path) -> None:
    if result.get("sources"):
        result["sources"] = resolve_path(result["sources"], base_dir, "scene.sources")
    for declaration in result.get("imports", []):
        declaration["asset_path"] = resolve_path(
            declaration["asset_path"], base_dir, "import.asset_path"
        )


_GROUP_PATH_PREPARERS = {
    "robot": _prepare_robot_paths,
    "rendering": _prepare_rendering_paths,
    "scene": _prepare_scene_paths,
}


def prepare_paths(data, group, owner, *, resolve_references, path_fields=PATH_FIELDS):
    if group == "scene" and data.get("schema") in (
        "scene_template.v1",
        "ruabench.scene_template.v1",
        "rbench.scene_template.v1",
    ):
        keys(data, {"schema", "instance"}, context="scene template")
        data = data["instance"]
    result = deepcopy(data)
    base_dir = Path(owner).parent
    for field in path_fields.get(group, ()):
        if field in result:
            result[field] = resolve_path(result[field], base_dir, f"{group}.{field}")
    preparer = _GROUP_PATH_PREPARERS.get(group)
    if preparer is not None:
        preparer(result, base_dir)
    if "entities" in result:
        result["entities"] = resolve_references(result["entities"], base_dir)
    return result


def prepare_task_layer(
    values,
    owner,
    sources=None,
    *,
    prepare_paths,
    default_path=config_default_path,
    config_defaults=CONFIG_DEFAULTS,
    config_groups=CONFIG_GROUPS,
):
    """Resolve a task layer using the same paths for files and selected pool entries."""
    values = prepare_paths(values, "task", owner, sources)
    if "defaults" in values:
        choices = mapping(values["defaults"], "defaults", set(config_defaults))
        values["defaults"] = {
            name: default_path(name, value, owner) for name, value in choices.items()
        }
    if "overrides" in values:
        groups = mapping(values["overrides"], "overrides", set(config_groups) | {"policy"})
        values["overrides"] = {
            name: prepare_paths(mapping(value, name, set(value)), name, owner, sources)
            for name, value in groups.items()
        }
    return values


def prepare_asset_overrides(result, owner, sources, *, expand_entity):
    if "asset_overrides" not in result:
        return
    selections = result["asset_overrides"]
    if not isinstance(selections, list):
        raise ValueError("asset_overrides must be a list of entity_id/asset selections")
    for selection in selections:
        keys(selection, {"entity_id", "asset"}, context="asset override")
    result["asset_overrides"] = [
        expand_entity(selection, owner, read_document, sources) for selection in selections
    ]


# --- Task & group loaders ---

TASK_KEYS = {
    "task_id",
    "defaults",
    "parameters",
    "randomization",
    "entities",
    "asset_overrides",
    "asset_pool",
    "asset_adaptations",
    "asset_aliases",
    "layout",
    "appearance",
    "lighting",
    "distractors",
    "overrides",
}


def read_task_layers(path, sources=None, variant=None):
    path = Path(path)
    document = deepcopy(read_document(path, sources))
    variants = document.pop("variants", {})
    values = mapping(document, "task definition", TASK_KEYS)
    keys(values, {"task_id"}, TASK_KEYS, "task")
    layers = []
    inherit = True
    if variant is not None:
        if not re.fullmatch(r"[a-zA-Z0-9_]+", variant):
            raise ValueError("variant must be a simple name")
        if variant in variants:
            selected = deepcopy(variants[variant])
        else:
            overlay = path.with_name(f"{path.stem}_{variant}{path.suffix}")
            if not overlay.is_file():
                raise ValueError(f"unknown task variant: {variant}")
            selected = deepcopy(read_document(overlay, sources))
        seen = {variant}
        while True:
            inherit = selected.pop("inherit", True)
            selected = mapping(selected, "task variant", TASK_KEYS)
            if selected.get("task_id", document["task_id"]) != document["task_id"]:
                raise ValueError("variant cannot change task_id")
            layers.append(selected)
            if not isinstance(inherit, str):
                break
            if inherit not in variants or inherit in seen:
                raise ValueError(f"invalid task variant parent: {inherit}")
            seen.add(inherit)
            selected = deepcopy(variants[inherit])
    if inherit:
        yield path, values
    elif layers:
        keys(layers[-1], {"task_id"}, TASK_KEYS, "task profile")
    for layer in reversed(layers):
        yield path, layer


def load_task_definition(
    path: Path, sources: list | None = None, variant=None, *, prepare_layer, normalize=None
) -> dict:
    definition = {}
    for owner, values in read_task_layers(path, sources, variant):
        if "distractors" in values and "task_id" not in values:
            values = {**values, "task_id": definition["task_id"]}
        values = prepare_layer(values, owner, sources)
        if values.get("distractors", {}).get("enabled") is False:
            # An explicit off switch replaces the prepared pool, not just its flag.
            definition.pop("distractors", None)
        definition = merge(definition, values, atomic_keys={"asset"})
    return normalize(definition) if normalize is not None else definition


def group_loader():
    """Reuse YAML loads within one resolution while keeping path preparation per layer."""
    cache = {}

    def load(path):
        path = Path(path).resolve()
        if path not in cache:
            cache[path] = OmegaConf.load(path)
        return cache[path]

    return load


def group_paths(name, selected, args=None, *, config_dir, mode):
    defaults = group_default_path(name, config_dir=config_dir)
    chosen = Path(selected[name]).resolve() if name in selected else defaults
    if name == "robot":
        return (chosen,)
    realtime_rendering = selected.get("realtime_rendering")
    if name == "rendering" and mode == "realtime" and realtime_rendering:
        return defaults, Path(realtime_rendering), chosen
    return defaults, chosen


def load_group_layers(name, paths, sources, *, load, prepare_paths):
    layers = []
    for path in dict.fromkeys(paths):
        config = load(path)
        if not isinstance(config, DictConfig):
            raise ValueError(f"configuration must be a mapping: {path}")
        layers.append(prepare_paths(config, name, path))
        sources.append({"path": str(path)})
    return layers


# --- Device-role placements ---


def _unique_nonneg_ints(values, message: str, *, required: bool = True) -> list[int]:
    if (
        not isinstance(values, list)
        or (required and not values)
        or any(not _is_strict_int(v) or v < 0 for v in values)
        or len(set(values)) != len(values)
    ):
        raise ValueError(message)
    return values


def device_placements(path=None, *, sources=None):
    """Read role pools once and resolve each group's visible CUDA ordinals."""
    path = Path(path).resolve() if path is not None else CONFIG_DIR / "devices.yaml"
    config = read_document(path, sources)
    if not isinstance(config, dict) or set(config) - {"devices", "groups"}:
        raise ValueError("device config accepts devices and optional groups")
    devices = config.get("devices")
    if not isinstance(devices, dict) or set(devices) - {"env", "render", "model", "render_pool"}:
        raise ValueError("devices must contain env, render and optional model")

    def gpu_list(role, *, required=True):
        return _unique_nonneg_ints(
            devices.get(role, []),
            f"devices.{role} must be a list of unique nonnegative CUDA ordinals",
            required=required,
        )

    physics = devices.get("env")
    if physics != "cpu":
        physics = gpu_list("env")
    render = gpu_list("render")
    model = gpu_list("model", required=False)
    count = config.get("groups", len(render) if physics == "cpu" else len(physics))
    if not _is_strict_int(count) or count < 1:
        raise ValueError("groups must be a positive integer")
    placements = [
        {
            "physics_gpu": None if physics == "cpu" else physics[group % len(physics)],
            "render_gpu": render[group % len(render)],
            "model_gpu": model[group % len(model)] if model else None,
        }
        for group in range(count)
    ]
    roles = {"env": physics, "render": render, "model": model}
    if "render_pool" in devices:
        pool = devices["render_pool"]
        if count != 1 or not isinstance(pool, list) or len(pool) < 2:
            raise ValueError("devices.render_pool requires one group and at least two workers")
        gpu_ids = []
        cpu_owners = set()
        for worker in pool:
            if not isinstance(worker, dict) or set(worker) - {"gpu", "cpus"}:
                raise ValueError("render pool workers accept gpu and optional cpus")
            gpu, cpus = worker.get("gpu"), worker.get("cpus", [])
            if not _is_strict_int(gpu) or gpu < 0 or gpu in gpu_ids:
                raise ValueError("render pool GPU ordinals must be unique nonnegative integers")
            _unique_nonneg_ints(
                cpus,
                "render pool CPU sets must contain distinct nonnegative integers",
                required=False,
            )
            if cpu_owners.intersection(cpus):
                raise ValueError("render pool CPU sets must contain distinct nonnegative integers")
            gpu_ids.append(gpu)
            cpu_owners.update(cpus)
        reserved = {placements[0]["physics_gpu"], placements[0]["model_gpu"]}
        if gpu_ids[0] != render[0] or reserved.intersection(gpu_ids):
            raise ValueError("render pool starts with devices.render[0] and uses dedicated GPUs")
        roles["render_pool"] = pool
        placements[0]["render_pool"] = pool
    return roles, placements


# --- Merged configuration validation ---

_SCHEMA_FIELDS = {
    "simulation": {
        "device": str,
        "physics_hz": int,
        "eval_hz": int,
        "solver_batch_size": int,
        "contact_sensor": bool,
        "tactile_feedback": bool,
        "profile_timing": bool,
        "initial_settle_s": float,
        "physx": dict,
    },
    "robot": {
        "joint_control_hz": int,
        "arms": dict,
    },
    "camera": {
        "enabled": bool,
        "depth": bool,
        "wrist": dict,
        "view": str,
        "width": int,
        "height": int,
        "frequency_hz": int,
        "position_m": list,
        "target_m": list,
        "orientation_wxyz": list,
        "up_vector": list,
        "vertical_fov_degrees": float,
    },
    "scene": {
        "kind": str,
        "imports": list,
        "workcell_path": str,
        "workcell": dict,
        "conveyor_width_m": float,
        "bindings": dict,
        "entities": list,
    },
    "rendering": {
        "gpu_id": int,
        "hdr": str,
        "cache_snapshot": str,
        "submission_phase_s": float,
        "fill_lights": list,
        "settings": dict,
        "appearance": dict,
        "background": dict,
    },
    "runtime": {
        "evaluation_method": str,
        "evaluation_method_kind": str,
        "evaluation_checkpoint": str,
        "output": str,
        "seed": int,
        "num_envs": int,
        "seeds": list,
        "parallel_physics_threads": int,
        "control_hz": int,
        "max_lag_s": float,
        "realtime_overrun_grace_s": float,
        "max_image_age_s": float,
        "max_sim_time_s": float,
        "max_env_steps": int,
        "mode": str,
        "time_scale": float,
        "difficulty": str,
    },
    "policy": {"kind": str, "factory": str},
}

_NULLABLE_FIELDS = frozenset(
    {
        "runtime.evaluation_method",
        "runtime.evaluation_method_kind",
        "runtime.evaluation_checkpoint",
        "policy.factory",
        "simulation.physx",
        "simulation.solver_batch_size",
        "camera.position_m",
        "camera.target_m",
        "camera.orientation_wxyz",
        "camera.vertical_fov_degrees",
        "scene.workcell_path",
        "scene.workcell",
        "scene.conveyor_width_m",
        "rendering.hdr",
        "rendering.cache_snapshot",
        "rendering.submission_phase_s",
        "rendering.settings",
        "runtime.output",
        "runtime.max_image_age_s",
        "runtime.seeds",
        "runtime.difficulty",
    }
)

_ALLOWED_TYPES = {
    float: _REAL,
    int: _INT,
    bool: _BOOL,
    list: (list, ListConfig),
    dict: (dict, DictConfig),
}


def _check_finite_vec(value, length: int, location: str) -> None:
    if value is None or len(value) != length or any(not _is_finite_real(v) for v in value):
        raise ValueError(f"{location} requires {length} finite numbers")


def check_inputs(
    objects, *, resolve_method_kind, validate_render_phase, validate_time_scale, difficulty_metadata
):
    policy = objects.get("policy")
    if policy is None:
        policy = OmegaConf.create(DEFAULT_POLICY_CONFIG)
    for group, requirements in _SCHEMA_FIELDS.items():
        config = policy if group == "policy" else objects[group]
        if group == "runtime":
            keys(config, set(requirements), context="runtime")
        elif missing := requirements.keys() - config.keys():
            raise ValueError(f"missing {group} fields: {sorted(missing)}")
        for name, expected in requirements.items():
            value, location = config[name], f"{group}.{name}"
            if value is None and location in _NULLABLE_FIELDS:
                continue
            allowed = _ALLOWED_TYPES.get(expected, (expected,))
            if (expected in (int, float) and isinstance(value, _BOOL)) or not isinstance(
                value, allowed
            ):
                raise ValueError(
                    f"{location} must be {expected.__name__}, got {type(value).__name__}"
                )
            if expected in (int, float) and not _is_finite_real(value):
                raise ValueError(f"{location} must be finite")
    if "background_memory_monitor" in objects.rendering and not isinstance(
        objects.rendering.background_memory_monitor, _BOOL
    ):
        raise ValueError(
            "rendering.background_memory_monitor must be bool, got "
            f"{type(objects.rendering.background_memory_monitor).__name__}"
        )
    if policy.kind not in {"none", "vla"}:
        raise ValueError(f"policy.kind must be 'none' or 'vla', got {policy.kind!r}")
    resolve_method_kind(objects.runtime.evaluation_method_kind, factory=policy.factory)
    validate_render_phase(objects.rendering.submission_phase_s, objects.camera.frequency_hz)
    time_scale = validate_time_scale(objects.runtime.time_scale, mode=objects.runtime.mode)
    if objects.runtime.difficulty is not None:
        difficulty_metadata(
            mode=objects.runtime.mode,
            time_scale=time_scale,
            preset=objects.runtime.difficulty,
        )
    if (
        objects.rendering.submission_phase_s is not None
        and objects.runtime.mode == "realtime"
        and abs(time_scale - 1.0) > 1e-12
    ):
        raise ValueError("rendering.submission_phase_s requires runtime.time_scale == 1.0")
    if objects.runtime.realtime_overrun_grace_s < 0:
        raise ValueError("runtime.realtime_overrun_grace_s must be nonnegative")
    if objects.runtime.max_image_age_s is not None and objects.runtime.max_image_age_s <= 0:
        raise ValueError("runtime.max_image_age_s must be positive")
    eval_hz, physics_hz = objects.simulation.eval_hz, objects.simulation.physics_hz
    if eval_hz <= 0 or physics_hz % eval_hz != 0:
        raise ValueError(
            f"simulation.eval_hz ({eval_hz}) must positively divide simulation.physics_hz ({physics_hz})"
        )
    if objects.scene.kind not in {"warehouse", "laboratory", "home"}:
        raise ValueError("scene.kind must be warehouse, laboratory or home")
    if not objects.robot.arms:
        raise ValueError("robot.arms must contain at least one arm")
    for arm_id, arm in objects.robot.arms.items():
        _check_finite_vec(arm.get("position_m"), 3, f"robot.arms.{arm_id}.position_m")
        _check_finite_vec(arm.get("orientation_wxyz"), 4, f"robot.arms.{arm_id}.orientation_wxyz")
        for act_name, act in (arm.get("actuators") or {}).items():
            for param in ("stiffness", "damping"):
                val = act.get(param)
                if val is None:
                    continue
                location = f"robot.arms.{arm_id}.actuators.{act_name}.{param}"
                if not _is_finite_real(val):
                    raise ValueError(f"{location} must be finite")
                if val < 0:
                    raise ValueError(f"{location} must be nonnegative")
    for name, length in (
        ("position_m", 3),
        ("target_m", 3),
        ("up_vector", 3),
        ("orientation_wxyz", 4),
    ):
        if objects.camera[name] is not None:
            _check_finite_vec(objects.camera[name], length, f"camera.{name}")
    for index, light in enumerate(objects.rendering.fill_lights):
        keys(
            light,
            {"intensity", "exposure", "width_m", "height_m", "position_m", "orientation_wxyz"},
            context=f"rendering.fill_lights[{index}]",
        )


def validate_recording(camera):
    if camera.enabled and (camera.width % 2 or camera.height % 2):
        raise ValueError("H.264 recording requires even camera dimensions")


# --- Deferred task registry hooks ---

_registry = None
_declarations = None


def register_task_registry(registry, declarations):
    global _registry, _declarations
    _registry, _declarations = registry, declarations


def get_task_registry():
    if _registry is None:
        # Importing the registry installs both services, even when the session loads first.
        import_module("ruabench.task.registry")
    return _registry


def get_task_declarations():
    get_task_registry()
    return _declarations


# --- Deferred episode resolver hook ---

_episode_resolver = None


def register_episode_resolver(resolver):
    """Supply the runtime episode resolver without importing runtime/runner from lower layers."""
    global _episode_resolver
    _episode_resolver = resolver


def get_episode_resolver():
    if _episode_resolver is None:
        # Importing runner.config installs the resolver even when a composed task loads first.
        import_module("ruabench.runner.config")
    return _episode_resolver
