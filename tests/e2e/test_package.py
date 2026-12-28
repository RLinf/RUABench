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


def test_packaged_configuration_defaults():
    for group in CONFIG_GROUPS:
        assert read_document(group_default_path(group)), group


@pytest.mark.parametrize("kind", POLICY_KINDS)
def test_packaged_policy_adapters(kind):
    names = discover_policy_names(kind)
    assert names and len(names) == len(set(names))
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
