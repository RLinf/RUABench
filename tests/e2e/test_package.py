"""Resolve packaged configuration and policy entry points without model weights."""

from importlib import import_module

import pytest

from ruabench.core.config import CONFIG_GROUPS, group_default_path, read_document
from ruabench.runner.evaluation.policy_spec import (
    POLICY_KINDS,
    discover_policy_names,
    load_policy_spec,
    resolve_entry,
)

# Keep this release inventory independent of the installed package. Discovery
# alone cannot detect an adapter that the build omitted entirely.
REQUIRED_POLICIES = {
    "vla": {"gr00t", "gr00t-wave01", "pi05", "pi05-wave01"},
    "wam": {"fastwam"},
    "agent": {"rpent"},
}


def test_packaged_configuration_defaults():
    for group in CONFIG_GROUPS:
        assert read_document(group_default_path(group)), group


def test_policy_kinds_match_inventory():
    assert set(POLICY_KINDS) == set(REQUIRED_POLICIES)


@pytest.mark.parametrize("kind", REQUIRED_POLICIES)
def test_packaged_policy_adapters(kind):
    names = discover_policy_names(kind)
    missing = REQUIRED_POLICIES[kind].difference(names)
    assert not missing, f"Missing packaged {kind} policies: {', '.join(sorted(missing))}"
    assert set(names) == REQUIRED_POLICIES[kind], f"Update the {kind} release inventory"
    assert len(names) == len(set(names)), f"Duplicate {kind} policy names: {names}"
    for name in names:
        spec = load_policy_spec(kind, name)
        if kind == "agent":
            assert callable(spec.controller_command)
            continue
        for robot in spec.entries:
            module, factory = resolve_entry(spec, robot).split(":")
            assert callable(getattr(import_module(module), factory))
        for robot, contract in spec.default_contracts.items():
            assert robot in spec.entries
            assert spec.load_contract(contract)["protocol"]
