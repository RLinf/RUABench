"""Unified single-arm Panda and dual-arm ARX5 GR00T N1.7 HTTP policy client."""

import json
import os
from pathlib import Path

import numpy as np

from policy.common.embodiment import BimanualContract, EmbodimentContract
from policy.common.transport import HttpPolicyClient
from policy.vla.base import make_http_vla_policy

from . import SPEC
from .contract import CONTROL_HZ, HORIZON, expected_metadata_for

DEFAULT_SINGLE_CONTRACT = Path(__file__).with_name("panda_8dof.yaml")
DEFAULT_BIMANUAL_CONTRACT = Path(__file__).with_name("arx5_dual_14dof.yaml")


def load_contract(path):
    """Load and validate either the single-arm Panda or dual-arm ARX5 GR00T contract."""
    contract = EmbodimentContract.load(path)
    if len(contract.arms) == 1:
        trained_arms = EmbodimentContract.load(DEFAULT_SINGLE_CONTRACT).arms
        if (
            contract.arms != trained_arms
            or contract.control_hz != CONTROL_HZ
            or contract.execute_steps != HORIZON
            or contract.action_kind != "joint_abs"
            or contract.state_fields != ("joint_positions_rad", "gripper_width_m")
        ):
            raise ValueError(
                "GR00T single-arm requires the trained 20 Hz Panda 8D joint_abs contract and 16-step chunk"
            )
        return contract
    bimanual = BimanualContract.load(path)
    trained_arms = BimanualContract.load(DEFAULT_BIMANUAL_CONTRACT).arms
    if (
        bimanual.arms != trained_arms
        or [(arm.arm_id, arm.dimension) for arm in bimanual.arms] != [("left", 7), ("right", 7)]
        or bimanual.control_hz != CONTROL_HZ
        or bimanual.execute_steps != HORIZON
        or bimanual.action_kind != "joint_abs"
    ):
        raise ValueError(
            "GR00T bimanual requires the trained 20 Hz dual ARX5 14D joint_abs contract and 16-step chunk"
        )
    return bimanual


def _log_gripper_saturation(response, contract, context):
    raw = response["actions"] if isinstance(response, dict) else response
    actions = np.asarray(raw, dtype=np.float64)
    width = contract.total_dimension
    steps = contract.execute_steps or HORIZON
    if actions.ndim != 2 or actions.shape != (steps, width) or not np.isfinite(actions).all():
        raise ValueError(f"GR00T must return a finite {steps} x {width} decoded chunk")

    offset = 0
    for arm, actual_id in zip(context.ordered_arms, context.arm_ids, strict=True):
        dim = arm.dimension
        grip_col = offset + dim - 1
        offset += dim
        if arm.hand_joint_names or actual_id not in context.gripper_limits:
            continue
        maximum = context.gripper_limits[actual_id]
        widths = actions[:, grip_col]
        saturated = (widths < 0) | (widths > maximum)
        if np.any(saturated):
            print(
                json.dumps(
                    {
                        "type": "gr00t_gripper_saturation",
                        "arm_id": actual_id,
                        "count": int(saturated.sum()),
                        "predicted_min_m": float(widths.min()),
                        "predicted_max_m": float(widths.max()),
                        "physical_max_m": maximum,
                        "max_correction_m": float(max(-widths.min(), widths.max() - maximum)),
                    }
                ),
                flush=True,
            )


def make_gr00t_policy(transport, contract, *, protocol=None):
    return make_http_vla_policy(
        transport,
        contract,
        expected_metadata=expected_metadata_for(contract, protocol=protocol),
        on_response=_log_gripper_saturation,
    )


def _build_policy(env_index, default_contract: Path, *, expected_arms: int):
    if (
        isinstance(env_index, (bool, np.bool_))
        or not isinstance(env_index, (int, np.integer))
        or env_index < 0
    ):
        raise ValueError("GR00T requires a nonnegative environment index")
    contract = load_contract(os.environ.get("RUABENCH_GR00T_CONTRACT") or default_contract)
    if len(contract.arms) != expected_arms:
        raise ValueError(
            f"GR00T contract defines {len(contract.arms)} arm(s), expected {expected_arms}"
        )
    # Requests carry env, episode, and request IDs. The service serializes model calls
    # and reconstructs each prediction from that request's observation.
    endpoint = SPEC.resolve_endpoint()
    return make_gr00t_policy(HttpPolicyClient(endpoint, timeout_s=25), contract)


def build_single_arm_policy(env_index):
    return _build_policy(env_index, DEFAULT_SINGLE_CONTRACT, expected_arms=1)


def build_bimanual_policy(env_index):
    return _build_policy(env_index, DEFAULT_BIMANUAL_CONTRACT, expected_arms=2)
