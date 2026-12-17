"""Lightweight GR00T N1.7 single-arm and dual-arm evaluation registration."""

import os
from pathlib import Path

from ruabench.runner.evaluation.policy_spec import PolicySpec

SINGLE_ARM_PROTOCOL = "ruabench.gr00t.v1"
BIMANUAL_PROTOCOL = "ruabench.gr00t.bimanual.v1"
HORIZON = 16
DEFAULT_SINGLE_CONTRACT = Path(__file__).with_name("panda_8dof.yaml")
DEFAULT_BIMANUAL_CONTRACT = Path(__file__).with_name("arx5_dual_14dof.yaml")


def load_contract_metadata(path):
    """Read and validate the single-arm or dual-arm GR00T contract without loading torch."""
    if path is None:
        path = Path(os.environ.get("RUABENCH_GR00T_CONTRACT") or DEFAULT_BIMANUAL_CONTRACT)
    from .client import load_contract
    from .contract import expected_metadata_for

    contract = load_contract(path)
    return expected_metadata_for(contract)


SPEC = PolicySpec(
    kind="vla",
    name="gr00t",
    entries={
        "panda_gripper": "policy.vla.gr00t.client:build_single_arm_policy",
        "dual_arx5_gripper": "policy.vla.gr00t.client:build_bimanual_policy",
    },
    endpoint_env="RUABENCH_GR00T_ENDPOINT",
    default_endpoint="http://127.0.0.1:8779",
    protocol=SINGLE_ARM_PROTOCOL,
    contract_env="RUABENCH_GR00T_CONTRACT",
    default_contracts={
        "panda_gripper": DEFAULT_SINGLE_CONTRACT,
        "dual_arx5_gripper": DEFAULT_BIMANUAL_CONTRACT,
    },
    load_contract=load_contract_metadata,
    control_hz=20,
    chunk_size=HORIZON,
    reports_model_timing=True,
)
