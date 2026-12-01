from __future__ import annotations

from copy import deepcopy
from pathlib import Path

import yaml
from omegaconf import DictConfig, OmegaConf
from omegaconf.errors import OmegaConfBaseException


def resource_root_path() -> Path:
    package = Path(__file__).resolve().parents[1]
    checkout = package.parent
    return (
        checkout
        if (checkout / "assets/scenes/warehouse/configs").is_dir()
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


def read_document(path, sources=None):
    path = Path(path).resolve()
    raw = path.read_bytes()
    data = yaml.load(raw.decode("utf-8"), Loader=StrictLoader)
    if not isinstance(data, dict):
        raise ValueError(f"configuration must be a mapping: {path}")
    if sources is not None:
        sources.append({"path": str(path)})
    return data


def resolve_path(value, base_dir, location):
    if value is None:
        return None
    if not isinstance(value, (str, Path)) or not str(value).strip():
        raise ValueError(f"{location} must be a nonempty path")
    value = str(value)
    if "${" in value:
        raise ValueError(f"{location} path interpolation is not supported")
    if value.startswith("package://rbench/"):
        root = Path(__file__).parents[1].resolve()
        path = (root / value.removeprefix("package://rbench/")).resolve()
        if not path.is_relative_to(root):
            raise ValueError("Package resource path escapes rbench")
        return str(path)
    path = Path(value).expanduser()
    return str((Path(base_dir) / path).resolve() if not path.is_absolute() else path.resolve())
