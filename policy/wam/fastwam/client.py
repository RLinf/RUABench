"""Unified single-arm Panda and dual-arm ARX5 FastWAM policy client entries."""

import os
from pathlib import Path

from policy.common.embodiment import BimanualContract, EmbodimentContract
from policy.common.transport import HttpPolicyClient
from policy.wam.base import make_http_wam_policy

from . import SPEC

SINGLE_ARM_PROTOCOL = "ruabench.fastwam.panda.v1"
BIMANUAL_PROTOCOL = "ruabench.fastwam.bimanual.v1"
HORIZON = 32
SINGLE_ARM_ACTION_DIM = 8
BIMANUAL_ACTION_DIM = 14
DEFAULT_SINGLE_CONTRACT = Path(__file__).with_name("panda_8dof.yaml")
DEFAULT_BIMANUAL_CONTRACT = Path(__file__).with_name("arx5_dual_14dof.yaml")


def load_contract(path):
    """Load and validate either the single-arm Panda or dual-arm ARX5 FastWAM contract."""
    contract = EmbodimentContract.load(path)
    if len(contract.arms) == 1:
        trained_arms = EmbodimentContract.load(DEFAULT_SINGLE_CONTRACT).arms
        if contract.arms != trained_arms or contract.execute_steps != HORIZON:
            raise ValueError("FastWAM requires the trained Panda joint order and 32-step chunk")
        return contract
    bimanual = BimanualContract.load(path)
    trained_arms = BimanualContract.load(DEFAULT_BIMANUAL_CONTRACT).arms
    if bimanual.arms != trained_arms or bimanual.execute_steps != HORIZON:
        raise ValueError("FastWAM requires the trained dual ARX5 joint order and 32-step chunk")
    return bimanual


def protocol_for(contract: EmbodimentContract) -> str:
    return SINGLE_ARM_PROTOCOL if len(contract.arms) == 1 else BIMANUAL_PROTOCOL


def make_fastwam_policy(client, contract, *, protocol=None):
    return make_http_wam_policy(client, contract, protocol=protocol or protocol_for(contract))


def _build_policy(env_index, default_contract: Path):
    if isinstance(env_index, bool) or not isinstance(env_index, int) or env_index < 0:
        raise ValueError("FastWAM requires a nonnegative environment index")
    contract = load_contract(os.environ.get("RUABENCH_FASTWAM_CONTRACT") or default_contract)
    endpoint = SPEC.resolve_endpoint()
    return make_fastwam_policy(HttpPolicyClient(endpoint, timeout_s=25), contract)


def build_single_arm_policy(env_index):
    return _build_policy(env_index, DEFAULT_SINGLE_CONTRACT)


def build_bimanual_policy(env_index):
    return _build_policy(env_index, DEFAULT_BIMANUAL_CONTRACT)
