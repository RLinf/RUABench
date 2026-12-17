"""Unified single-arm Panda and dual-arm ARX5 π0.5 policy client entries."""

import math
import os
from pathlib import Path

from policy.common.embodiment import BimanualContract, EmbodimentContract
from policy.common.transport import HttpPolicyClient
from policy.vla.base import make_http_vla_policy

from . import SPEC

SINGLE_ARM_PROTOCOL = "ruabench.pi05.v1"
BIMANUAL_PROTOCOL = "ruabench.pi05.bimanual.v1"
DEFAULT_SINGLE_CONTRACT = Path(__file__).with_name("panda_8dof.yaml")
DEFAULT_BIMANUAL_CONTRACT = Path(__file__).with_name("arx5_dual_14dof.yaml")


def load_contract(path):
    """Load and validate either a single-arm Panda or dual-arm ARX5 π0.5 contract."""
    contract = EmbodimentContract.load(path)
    if len(contract.arms) == 1:
        return contract
    if len(contract.arms) != 2:
        raise ValueError("pi05 requires a 1-arm Panda or 2-arm ARX5 contract")
    bimanual = BimanualContract.load(path)
    if [(arm.arm_id, arm.dimension) for arm in bimanual.arms] != [("left", 7), ("right", 7)]:
        raise ValueError("this fixed-layout policy requires two 7D ARX5 parallel-gripper arms")
    if any(arm.hand_joint_names for arm in bimanual.arms):
        raise ValueError("the ARX5 14D contract requires parallel grippers")
    return bimanual


def protocol_for(contract: EmbodimentContract) -> str:
    return SINGLE_ARM_PROTOCOL if len(contract.arms) == 1 else BIMANUAL_PROTOCOL


def make_pi05_policy(transport, contract, *, protocol=None):
    return make_http_vla_policy(transport, contract, protocol=protocol or protocol_for(contract))


def _build_policy(env_index, default_contract: Path):
    if isinstance(env_index, bool) or not isinstance(env_index, int) or env_index < 0:
        raise ValueError("pi05 requires a nonnegative environment index")
    contract_path = os.environ.get("RUABENCH_PI05_CONTRACT") or default_contract
    contract = load_contract(contract_path)
    endpoint = SPEC.resolve_endpoint()
    timeout = float(os.environ.get("RUABENCH_PI05_TIMEOUT_S") or "25")
    if not math.isfinite(timeout) or not 0 < timeout < 30:
        raise ValueError(
            "RUABENCH_PI05_TIMEOUT_S must be positive and below the 30s worker startup limit"
        )
    return make_pi05_policy(HttpPolicyClient(endpoint, timeout_s=timeout), contract)


def build_single_arm_policy(env_index):
    return _build_policy(env_index, DEFAULT_SINGLE_CONTRACT)


def build_bimanual_policy(env_index):
    return _build_policy(env_index, DEFAULT_BIMANUAL_CONTRACT)
