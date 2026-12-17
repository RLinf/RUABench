"""Lightweight FastWAM single-arm and dual-arm evaluation registration."""

import os
from pathlib import Path

from ruabench.runner.evaluation.policy_spec import PolicySpec

SINGLE_ARM_PROTOCOL = "ruabench.fastwam.panda.v1"
PROTOCOL = "ruabench.fastwam.bimanual.v1"
HORIZON = 32
ACTION_DIM = 14
DEFAULT_SINGLE_CONTRACT = Path(__file__).with_name("panda_8dof.yaml")
DEFAULT_CONTRACT = Path(__file__).with_name("arx5_dual_14dof.yaml")


def load_contract_metadata(path):
    """Read and validate the single-arm or dual-arm FastWAM contract without loading torch."""
    if path is None:
        path = Path(os.environ.get("RUABENCH_FASTWAM_CONTRACT") or DEFAULT_CONTRACT)
    from .client import load_contract, protocol_for

    contract = load_contract(path)
    return contract.metadata(protocol_for(contract))


SPEC = PolicySpec(
    kind="wam",
    name="fastwam",
    entries={
        "panda_gripper": "policy.wam.fastwam.client:build_single_arm_policy",
        "dual_arx5_gripper": "policy.wam.fastwam.client:build_bimanual_policy",
    },
    endpoint_env="RUABENCH_FASTWAM_ENDPOINT",
    default_endpoint="http://127.0.0.1:8781",
    protocol=SINGLE_ARM_PROTOCOL,
    contract_env="RUABENCH_FASTWAM_CONTRACT",
    default_contracts={
        "panda_gripper": DEFAULT_SINGLE_CONTRACT,
        "dual_arx5_gripper": DEFAULT_CONTRACT,
    },
    load_contract=load_contract_metadata,
    control_hz=20,
    chunk_size=HORIZON,
    reports_model_timing=True,
)
