"""Lightweight π0.5 evaluation registration."""

import os
from pathlib import Path

from ruabench.runner.evaluation.policy_spec import PolicySpec

SINGLE_ARM_PROTOCOL = "ruabench.pi05.v1"
BIMANUAL_PROTOCOL = "ruabench.pi05.bimanual.v1"
HORIZON = 50
DEFAULT_SINGLE_CONTRACT = Path(__file__).with_name("panda_8dof.yaml")
DEFAULT_CONTRACT = Path(__file__).with_name("arx5_dual_14dof.yaml")


def load_contract(path):
    """Read model metadata only when a suite needs the wire contract."""
    if path is None:
        path = Path(os.environ.get("RUABENCH_PI05_CONTRACT") or DEFAULT_CONTRACT)
    from .client import load_contract as load_pi05_contract
    from .client import protocol_for

    contract = load_pi05_contract(path)
    return contract.metadata(protocol_for(contract))


SPEC = PolicySpec(
    kind="vla",
    name="pi05",
    entries={
        "panda_gripper": "policy.vla.pi05.client:build_single_arm_policy",
        "dual_arx5_gripper": "policy.vla.pi05.client:build_bimanual_policy",
    },
    endpoint_env="RUABENCH_PI05_ENDPOINT",
    default_endpoint="http://127.0.0.1:8780",
    protocol=SINGLE_ARM_PROTOCOL,
    contract_env="RUABENCH_PI05_CONTRACT",
    default_contracts={
        "panda_gripper": DEFAULT_SINGLE_CONTRACT,
        "dual_arx5_gripper": DEFAULT_CONTRACT,
    },
    load_contract=load_contract,
    chunk_size=HORIZON,
    reports_model_timing=True,
)
