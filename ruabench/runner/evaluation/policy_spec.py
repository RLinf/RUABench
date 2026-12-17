"""Discover lightweight policy declarations without importing model runtimes."""

import os
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from importlib import import_module
from importlib.util import find_spec
from pathlib import Path
from pkgutil import iter_modules
from typing import Any

from ruabench.core.policy_endpoint import PolicyEndpoint

POLICY_KINDS = ("vla", "wam", "agent")


@dataclass(frozen=True)
class PolicySpec:
    kind: str
    name: str
    entries: Mapping[str, str] = field(default_factory=dict)
    controller_command: Callable[..., list[str]] | None = None
    endpoint_env: str | None = None
    default_endpoint: str | None = None
    probe_path: str | None = "/metadata"
    protocol: str | None = None
    contract_env: str | None = None
    default_contracts: Mapping[str, Path] = field(default_factory=dict)
    load_contract: Callable[[Path | None], dict[str, Any]] | None = None
    control_hz: int | None = 20
    chunk_size: int | None = None
    reports_model_timing: bool = False
    default_checkpoint: str | None = None
    default_model_repo: str | None = None
    default_model_revision: str | None = None
    default_model_subpath: str | None = None
    checkpoint_metadata_key: str | None = None
    auto_run_suite: bool = False
    controller_suite_options: Callable[..., tuple[str, list[str]]] | None = None
    controller_robots: Mapping[str, str] = field(default_factory=dict)
    controller_layout_protocols: Mapping[str, Mapping[str, Any]] = field(default_factory=dict)
    controller_layout_sources: Mapping[str, str] = field(default_factory=dict)

    def __post_init__(self):
        if self.kind not in POLICY_KINDS or not self.name:
            raise ValueError(f"Invalid policy kind or name: {self.kind!r}/{self.name!r}")
        if self.kind == "agent":
            if not callable(self.controller_command) or self.entries:
                raise ValueError(
                    "Agent policies require a controller command and no worker entries"
                )
        elif (
            not self.entries
            or self.controller_command is not None
            or any(
                not isinstance(factory, str)
                or factory.count(":") != 1
                or not all(factory.split(":"))
                for factory in self.entries.values()
            )
        ):
            raise ValueError("Worker policies require embodiment entries with module:factory paths")

    @property
    def default_port(self) -> int:
        """The server bind default is independent of client environment overrides."""
        if not self.default_endpoint:
            raise ValueError(f"{self.name} does not declare a default endpoint")
        return PolicyEndpoint.parse(self.default_endpoint).port

    def resolve_endpoint(
        self, endpoint: str | None = None, *, port: int | None = None
    ) -> str | None:
        """Use the explicit URL, the policy environment variable, or the declared default."""
        if endpoint is None:
            configured = os.getenv(self.endpoint_env, "").strip() if self.endpoint_env else ""
            endpoint = configured or self.default_endpoint
        if endpoint is None:
            if port is not None:
                raise ValueError("--port requires a configured policy endpoint")
            return None
        return PolicyEndpoint.parse(endpoint, port=port).url


def load_spec_from_module(module_path: str) -> PolicySpec:
    module = import_module(module_path)
    spec = getattr(module, "SPEC", None)
    if not isinstance(spec, PolicySpec):
        raise ValueError(f"{module_path} must define SPEC as a PolicySpec")
    return spec


def _discover(kind: str):
    if kind not in POLICY_KINDS:
        raise ValueError(f"Unknown policy kind {kind!r}")
    package = f"policy.{kind}"
    module = find_spec(package)
    if module is None or module.submodule_search_locations is None:
        return
    for item in iter_modules(module.submodule_search_locations):
        if item.ispkg and not item.name.startswith("_"):
            spec = load_spec_from_module(f"{package}.{item.name}")
            if spec.kind != kind:
                raise ValueError(f"{package}.{item.name} declares the wrong policy kind")
            yield spec


def discover_policy_names(kind: str) -> tuple[str, ...]:
    return tuple(sorted(spec.name for spec in _discover(kind)))


def load_policy_spec(kind: str, name: str) -> PolicySpec:
    if name in {"pi05-bimanual", "gr00t-bimanual"}:
        raise ValueError(
            f"{name} is obsolete; use vla {name.removesuffix('-bimanual')} "
            "with a dual-arm layout or --embodiment dual_arx5_gripper"
        )
    specs = {spec.name: spec for spec in _discover(kind)}
    try:
        return specs[name]
    except KeyError:
        available = ", ".join(sorted(specs)) or "(none installed)"
        raise ValueError(f"Unknown {kind} policy {name!r}. Available: {available}") from None


def resolve_entry(spec: PolicySpec, embodiment: str | None = None) -> str:
    embodiment = embodiment or "panda_gripper"
    entry = spec.entries.get(embodiment) or spec.entries.get("default")
    if entry is None:
        available = ", ".join(sorted(spec.entries)) or "(none)"
        raise ValueError(f"{spec.name} does not support {embodiment!r}. Entries: {available}")
    return entry


def default_contract_for(spec: PolicySpec, embodiment: str | None = None) -> Path | None:
    embodiment = embodiment or "panda_gripper"
    return spec.default_contracts.get(embodiment) or spec.default_contracts.get("default")
