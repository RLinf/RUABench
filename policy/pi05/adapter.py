"""Explicit observation/action contract for an independently served RLinf pi05."""

import math
import os
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
from omegaconf import OmegaConf

from rbench.motion.actions import RobotAction

PROTOCOL = "rbench.pi05.v1"
PANDA_JOINTS = tuple(f"panda_joint{i}" for i in range(1, 8))
STATE_FIELDS = {
    "joint_positions_rad",
    "gripper_width_m",
    "gripper_open_fraction",
    "gripper_closed_fraction",
}


@dataclass(frozen=True)
class Pi05Contract:
    """Describe decoded RLinf joint actions and environment-side scaling.

    ``previous`` deltas are accumulated explicitly before submitting a chunk.
    No DROID, LIBERO, or ManiSkill action conventions are assumed.
    """

    action_kind: str
    control_hz: int
    state_fields: tuple[str, ...]
    gripper_encoding: str
    delta_reference: str | None = None
    execute_steps: int | None = None
    arm_scale: tuple[float, ...] = ()
    arm_offset: tuple[float, ...] = ()
    prompt_field: str = "instruction"
    require_wrist: bool = True
    clip_gripper_width: bool = False

    def __post_init__(self):
        if self.action_kind not in {"joint_abs", "joint_delta"}:
            raise ValueError("action_kind must be joint_abs or joint_delta")
        if type(self.control_hz) is not int or self.control_hz <= 0:
            raise ValueError("control_hz must be a positive integer matching training")
        if not self.state_fields or any(f not in STATE_FIELDS for f in self.state_fields):
            raise ValueError(f"state_fields must select ordered fields from {sorted(STATE_FIELDS)}")
        if len(set(self.state_fields)) != len(self.state_fields):
            raise ValueError("state_fields must not contain duplicates")
        if self.gripper_encoding not in {
            "width_m",
            "open_fraction",
            "closed_fraction",
            "signed_closed",
        }:
            raise ValueError("unsupported gripper_encoding")
        if self.action_kind.endswith("delta"):
            if self.delta_reference not in {"chunk_start", "previous"}:
                raise ValueError("delta actions require delta_reference=chunk_start or previous")
        elif self.delta_reference is not None:
            raise ValueError("absolute actions must not specify delta_reference")
        if self.execute_steps is not None and (
            type(self.execute_steps) is not int or not 1 <= self.execute_steps <= 256
        ):
            raise ValueError("execute_steps must be in [1, 256]")
        if self.prompt_field not in {"instruction", "task_description"}:
            raise ValueError("prompt_field must be instruction or task_description")
        if type(self.require_wrist) is not bool:
            raise ValueError("require_wrist must be boolean")
        if type(self.clip_gripper_width) is not bool:
            raise ValueError("clip_gripper_width must be boolean")
        object.__setattr__(self, "state_fields", tuple(self.state_fields))
        arm_dim = len(PANDA_JOINTS)
        for field in ("arm_scale", "arm_offset"):
            values = tuple(getattr(self, field))
            if values and (len(values) != arm_dim or not np.isfinite(values).all()):
                raise ValueError(f"{field} must have {arm_dim} finite entries")
            object.__setattr__(self, field, values)

    def metadata(self):
        return {"protocol": PROTOCOL, "contract": asdict(self)}

    @classmethod
    def load(cls, path):
        config = OmegaConf.load(Path(path))
        if not OmegaConf.is_dict(config):
            raise ValueError("pi05 configuration must be a mapping")
        contract = OmegaConf.select(config, "contract", default=config)
        if not OmegaConf.is_dict(contract):
            raise ValueError("pi05 contract must be a mapping")
        return cls(**OmegaConf.to_container(contract, resolve=True, throw_on_missing=True))


def _vector(value, size, name):
    values = np.asarray(value, dtype=np.float64)
    if values.shape != (size,) or not np.isfinite(values).all():
        raise ValueError(f"{name} must contain {size} finite values")
    return values


def observation_from_request(request, contract):
    """Send public feedback only; never forward object or task ground truth."""
    if tuple(request["joint_names"]) != PANDA_JOINTS:
        raise ValueError("pi05 integration requires Panda joint1..7 ordering")
    if request["control_hz"] != contract.control_hz:
        raise ValueError("Bench control_hz does not match the pi05 action contract")
    joints = _vector(request["positions"], len(PANDA_JOINTS), "joint positions")
    robot = request["robot_state"]
    gap = float(robot["finger_gap"])
    maximum = float(robot["gripper_max_width_m"])
    if not math.isfinite(maximum) or maximum <= 0 or not math.isfinite(gap):
        raise ValueError("invalid measured gripper width or maximum")
    # Measured finger travel can slightly exceed limits due to solver tolerance.
    fraction = np.clip(gap / maximum, 0, 1)
    fields = {
        "joint_positions_rad": joints,
        "gripper_width_m": [gap],
        "gripper_open_fraction": [fraction],
        "gripper_closed_fraction": [1 - fraction],
    }

    def image(key):
        if key not in request:
            return None
        value = np.asarray(request[key])
        if value.dtype != np.uint8 or value.ndim != 3 or value.shape[-1] not in (3, 4):
            raise ValueError(f"{key} must be HxWx3/4 uint8")
        return value[..., :3].copy()

    main, wrist = image("frame"), image("wrist_frame")
    if main is None or (contract.require_wrist and wrist is None):
        raise ValueError("pi05 requires the configured main/wrist camera observations")
    prompt = request.get(contract.prompt_field)
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError("pi05 requires a nonempty task prompt")
    return {
        "main_rgb": main,
        "wrist_rgb": wrist,
        "state": np.concatenate(
            [np.asarray(fields[name]) for name in contract.state_fields]
        ).tolist(),
        "prompt": prompt,
        "env_id": request["env_id"],
        "episode_id": request["episode_id"],
        "request_id": request["request_id"],
        "state_sim_time_s": request["sim_time_s"],
        "image_sim_time_s": request["captured_sim_time_s"],
    }


def actions_from_prediction(prediction, request, contract):
    """Validate the complete response before producing native RobotActions."""
    arm_dim = len(PANDA_JOINTS)
    values = np.asarray(prediction, dtype=np.float64)
    if (
        values.ndim != 2
        or values.shape[1] != arm_dim + 1
        or not 1 <= len(values) <= 256
        or not np.isfinite(values).all()
    ):
        raise ValueError(f"pi05 must return finite [H, {arm_dim + 1}], 1 <= H <= 256")
    if contract.execute_steps is not None:
        if len(values) < contract.execute_steps:
            raise ValueError("prediction is shorter than configured execute_steps")
        values = values[: contract.execute_steps]
    arm = values[:, :-1].copy()
    arm *= np.asarray(contract.arm_scale or (1,) * arm_dim)
    arm += np.asarray(contract.arm_offset or (0,) * arm_dim)
    maximum = float(request["robot_state"]["gripper_max_width_m"])
    grip = values[:, -1].copy()
    if contract.gripper_encoding == "signed_closed":
        if np.any((grip < -1) | (grip > 1)):
            raise ValueError("signed_closed gripper commands must be in [-1, 1]")
        grip = (1 - grip) * maximum / 2
    elif contract.gripper_encoding != "width_m":
        if np.any((grip < 0) | (grip > 1)):
            raise ValueError("fraction gripper commands must be in [0, 1]")
        grip = (1 - grip if contract.gripper_encoding == "closed_fraction" else grip) * maximum
    if not math.isfinite(maximum) or maximum <= 0:
        raise ValueError("invalid native gripper maximum")
    if contract.clip_gripper_width:
        grip = np.clip(grip, 0, maximum)
    elif np.any((grip < 0) | (grip > maximum)):
        raise ValueError("gripper width exceeds native limits")
    kind = contract.action_kind
    if contract.delta_reference == "previous":
        arm = arm.cumsum(axis=0)
    actions = [
        asdict(
            RobotAction(
                robot_id=request["robot_id"],
                kind=kind,
                values=tuple(float(v) for v in row),
                duration_s=1 / contract.control_hz,
                joint_names=PANDA_JOINTS,
                gripper_width_m=float(width),
            )
        )
        for row, width in zip(arm, grip)
    ]
    payload = {"actions": actions}
    if kind.endswith("delta"):
        payload["delta_reference"] = "chunk_start"
    return payload


class Pi05Policy:
    def __init__(self, client, contract):
        self.client, self.contract = client, contract
        metadata = client.metadata()
        if metadata.get("protocol") != PROTOCOL:
            raise ValueError("pi05 server uses an unsupported protocol")
        if Pi05Contract(**metadata["contract"]) != contract:
            raise ValueError("pi05 server/client action contracts do not match")

    def __call__(self, request):
        observation = observation_from_request(request, self.contract)
        result = self.client.infer(observation)
        # Reject mixed-up responses rather than executing an unrelated chunk.
        for name in ("env_id", "episode_id", "request_id"):
            if result.get(name) != observation[name]:
                raise ValueError(f"pi05 response {name} does not match the observation")
        return actions_from_prediction(result["actions"], request, self.contract)


def build_policy(env_index):
    """Existing --policy-factory entry; configuration is inherited by spawn."""
    from .transport import HttpPolicyClient

    del env_index
    path = os.environ.get("RBENCH_PI05_CONTRACT")
    endpoint = os.environ.get("RBENCH_PI05_ENDPOINT")
    if not path or not endpoint:
        raise ValueError("set RBENCH_PI05_CONTRACT and RBENCH_PI05_ENDPOINT")
    timeout = float(os.environ.get("RBENCH_PI05_TIMEOUT_S", "10"))
    if not math.isfinite(timeout) or not 0 < timeout < 30:
        raise ValueError(
            "RBENCH_PI05_TIMEOUT_S must be positive and below the 30s worker startup limit"
        )
    return Pi05Policy(HttpPolicyClient(endpoint, timeout_s=timeout), Pi05Contract.load(path))
