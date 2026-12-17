"""Shared single-arm, bimanual, and multi-arm observation and joint-action contracts."""

import math
from dataclasses import dataclass, replace

import numpy as np
from omegaconf import OmegaConf

from ruabench.env.robot.profile import load_robot_profile

_FR3_SHARPA = load_robot_profile("fr3_sharpa")
FR3_JOINTS = _FR3_SHARPA.arm_joint_names
SHARPA_HAND_JOINTS = _FR3_SHARPA.hand_joint_names
_ARX5_SHARPA_LEFT = load_robot_profile("arx5_sharpa_left")
_ARX5_SHARPA_RIGHT = load_robot_profile("arx5_sharpa_right")
ARX5_SHARPA_LEFT_HAND_JOINTS = _ARX5_SHARPA_LEFT.hand_joint_names
ARX5_SHARPA_RIGHT_HAND_JOINTS = _ARX5_SHARPA_RIGHT.hand_joint_names

PANDA_JOINTS = tuple(f"panda_joint{i}" for i in range(1, 8))
ARX5_JOINTS = tuple(f"joint{i}" for i in range(1, 7))
WAVE01_NATIVE_NAMES = FR3_JOINTS + SHARPA_HAND_JOINTS
WAVE01_PROFILES = frozenset({"fr3_sharpa", "fr3_sharpa_wave01"})
WAVE01_HORIZON = 25
WAVE01_EXECUTE = 8
STATE_FIELDS = {
    "joint_positions_rad",
    "gripper_width_m",
    "gripper_open_fraction",
    "gripper_closed_fraction",
}
GRIPPER_ENCODINGS = {"width_m", "open_fraction", "closed_fraction", "signed_closed"}


def _vector(value, size, name):
    values = np.asarray(value, dtype=np.float64)
    if values.shape != (size,) or not np.isfinite(values).all():
        raise ValueError(f"{name} must contain {size} finite values")
    return values


def _rgb_image(raw, name="camera frame"):
    image = np.asarray(raw)
    if image.dtype != np.uint8 or image.ndim != 3 or image.shape[-1] not in (3, 4):
        raise ValueError(f"{name} must be HxWx3 or HxWx4 uint8")
    return image[..., :3].copy()


@dataclass(frozen=True)
class ArmContract:
    """Joint, end-effector, and wrist-view contract for one robot arm."""

    arm_id: str
    joint_names: tuple[str, ...]
    hand_joint_names: tuple[str, ...] = ()
    wrist_view: str | None = None
    gripper_encoding: str = "width_m"
    arm_scale: tuple[float, ...] = ()
    arm_offset: tuple[float, ...] = ()

    def __post_init__(self):
        joint_names = tuple(self.joint_names)
        hand_joint_names = tuple(self.hand_joint_names)
        if not isinstance(self.arm_id, str) or not self.arm_id.isidentifier():
            raise ValueError("arm_id must be a valid identifier")
        if not joint_names:
            raise ValueError("arm contract requires nonempty joint_names")
        if len(set(joint_names + hand_joint_names)) != len(joint_names + hand_joint_names):
            raise ValueError("arm and hand joint_names must not contain duplicates")
        if self.gripper_encoding not in GRIPPER_ENCODINGS:
            raise ValueError("unsupported gripper_encoding")
        if hand_joint_names and self.gripper_encoding != "width_m":
            raise ValueError("dexterous hands require gripper_encoding=width_m")
        if self.wrist_view is not None and (
            not isinstance(self.wrist_view, str) or not self.wrist_view
        ):
            raise ValueError("wrist_view must be a nonempty string or None")
        object.__setattr__(self, "joint_names", joint_names)
        object.__setattr__(self, "hand_joint_names", hand_joint_names)
        arm_dim = len(joint_names)
        for field in ("arm_scale", "arm_offset"):
            values = tuple(getattr(self, field))
            if values and (len(values) != arm_dim or not np.isfinite(values).all()):
                raise ValueError(f"{field} must have {arm_dim} finite entries")
            object.__setattr__(self, field, values)

    @property
    def dimension(self):
        return len(self.joint_names) + (len(self.hand_joint_names) or 1)


EMBODIMENT_PRESETS: dict[str, tuple[ArmContract, ...]] = {
    "panda_gripper": (
        ArmContract(
            arm_id="panda",
            joint_names=PANDA_JOINTS,
            wrist_view="wrist",
            gripper_encoding="width_m",
        ),
    ),
    "dual_arx5_gripper": (
        ArmContract(
            arm_id="left",
            joint_names=ARX5_JOINTS,
            wrist_view="wrist_left",
            gripper_encoding="width_m",
        ),
        ArmContract(
            arm_id="right",
            joint_names=ARX5_JOINTS,
            wrist_view="wrist_right",
            gripper_encoding="width_m",
        ),
    ),
    "fr3_sharpa": (
        ArmContract(
            arm_id="fr3_sharpa",
            joint_names=FR3_JOINTS,
            hand_joint_names=SHARPA_HAND_JOINTS,
            wrist_view="wrist",
        ),
    ),
    "dual_arx5_sharpa": (
        ArmContract(
            arm_id="left",
            joint_names=ARX5_JOINTS,
            hand_joint_names=ARX5_SHARPA_LEFT_HAND_JOINTS,
            wrist_view="wrist_left",
        ),
        ArmContract(
            arm_id="right",
            joint_names=ARX5_JOINTS,
            hand_joint_names=ARX5_SHARPA_RIGHT_HAND_JOINTS,
            wrist_view="wrist_right",
        ),
    ),
}


@dataclass(frozen=True)
class EmbodimentContract:
    """Unified 1..N arm observation and action contract across single-arm and multi-arm robots."""

    arms: tuple[ArmContract, ...]
    control_hz: int = 20
    execute_steps: int | None = 10
    action_kind: str = "joint_abs"
    delta_reference: str | None = None
    clip_gripper_width: bool = False
    prompt_field: str = "instruction"
    state_fields: tuple[str, ...] = ("joint_positions_rad", "gripper_width_m")

    def __post_init__(self):
        arms = tuple(self.arms)
        if not arms:
            raise ValueError("EmbodimentContract requires at least one arm")
        if len({arm.arm_id for arm in arms}) != len(arms):
            raise ValueError("EmbodimentContract arm_ids must be distinct")
        wrist_views = [arm.wrist_view for arm in arms if arm.wrist_view is not None]
        if len(set(wrist_views)) != len(wrist_views):
            raise ValueError("EmbodimentContract wrist_views must be distinct")
        if self.action_kind not in {"joint_abs", "joint_delta"}:
            raise ValueError("action_kind must be joint_abs or joint_delta")
        if self.action_kind.endswith("delta"):
            if self.delta_reference not in {"chunk_start", "previous"}:
                raise ValueError("delta actions require delta_reference=chunk_start or previous")
        elif self.delta_reference is not None:
            raise ValueError("absolute actions must not specify delta_reference")
        if (
            isinstance(self.control_hz, (bool, np.bool_))
            or not isinstance(self.control_hz, (int, np.integer))
            or self.control_hz <= 0
        ):
            raise ValueError("control_hz must be a positive integer matching training")
        if self.execute_steps is not None and (
            isinstance(self.execute_steps, (bool, np.bool_))
            or not isinstance(self.execute_steps, (int, np.integer))
            or not 1 <= self.execute_steps <= 256
        ):
            raise ValueError("execute_steps must be in [1, 256]")
        if not isinstance(self.clip_gripper_width, (bool, np.bool_)):
            raise ValueError("clip_gripper_width must be boolean")
        if self.prompt_field not in {"instruction", "task_description"}:
            raise ValueError("prompt_field must be instruction or task_description")
        state_fields = tuple(self.state_fields)
        if not state_fields or any(f not in STATE_FIELDS for f in state_fields):
            raise ValueError(f"state_fields must select ordered fields from {sorted(STATE_FIELDS)}")
        if len(set(state_fields)) != len(state_fields):
            raise ValueError("state_fields must not contain duplicates")
        object.__setattr__(self, "arms", arms)
        object.__setattr__(self, "state_fields", state_fields)

    @property
    def total_dimension(self):
        return sum(arm.dimension for arm in self.arms)

    def arm_state_dimension(self, arm: ArmContract) -> int:
        if arm.hand_joint_names:
            return len(arm.joint_names) + len(arm.hand_joint_names)
        if len(self.arms) == 1:
            return sum(
                len(arm.joint_names) if field == "joint_positions_rad" else 1
                for field in self.state_fields
            )
        return len(arm.joint_names) + 1

    @property
    def state_dimension(self) -> int:
        return sum(self.arm_state_dimension(arm) for arm in self.arms)

    @classmethod
    def from_dict(cls, config):
        if not isinstance(config, dict):
            raise ValueError("contract configuration must be a mapping")
        if "embodiment" in config:
            if "arms" in config:
                raise ValueError("specify either embodiment preset or explicit arms, not both")
            values = dict(config)
            preset_name = values.pop("embodiment")
            if preset_name not in EMBODIMENT_PRESETS:
                available = ", ".join(sorted(EMBODIMENT_PRESETS))
                raise ValueError(
                    f"Unknown embodiment preset {preset_name!r}. Available: {available}"
                )
            gripper_encoding = values.pop("gripper_encoding", None)
            require_wrist = values.pop("require_wrist", None)
            arms = EMBODIMENT_PRESETS[preset_name]
            if gripper_encoding is not None:
                arms = tuple(replace(arm, gripper_encoding=gripper_encoding) for arm in arms)
            if require_wrist is not None:
                if not isinstance(require_wrist, (bool, np.bool_)):
                    raise ValueError("require_wrist must be boolean")
                if not require_wrist:
                    arms = tuple(replace(arm, wrist_view=None) for arm in arms)
            return cls(arms=arms, **values)
        if "arms" not in config:
            raise ValueError("contract configuration must specify embodiment or arms")
        values = dict(config)
        arms = tuple(
            ArmContract(
                arm_id=row["arm_id"],
                joint_names=tuple(row["joint_names"]),
                hand_joint_names=tuple(row.get("hand_joint_names", ())),
                wrist_view=row.get("wrist_view"),
                gripper_encoding=row.get("gripper_encoding", "width_m"),
                arm_scale=tuple(row.get("arm_scale", ())),
                arm_offset=tuple(row.get("arm_offset", ())),
            )
            for row in values.pop("arms")
        )
        return cls(arms=arms, **values)

    @classmethod
    def load(cls, path):
        raw = OmegaConf.load(path)
        if not OmegaConf.is_dict(raw):
            raise ValueError("contract configuration must be a mapping")
        config = OmegaConf.to_container(raw, resolve=True, throw_on_missing=True)
        body = config.get("contract", config)
        if not isinstance(body, dict):
            raise ValueError("contract must be a mapping")
        return cls.from_dict(body)

    def metadata(self, protocol="ruabench.policy.v1"):
        contract_dict = {
            "control_hz": self.control_hz,
            "execute_steps": self.execute_steps,
            "clip_gripper_width": self.clip_gripper_width,
            "arms": [
                dict(
                    arm_id=arm.arm_id,
                    joint_names=list(arm.joint_names),
                    hand_joint_names=list(arm.hand_joint_names),
                    wrist_view=arm.wrist_view,
                    gripper_encoding=arm.gripper_encoding,
                )
                for arm in self.arms
            ],
        }
        if self.action_kind != "joint_abs":
            contract_dict["action_kind"] = self.action_kind
            contract_dict["delta_reference"] = self.delta_reference
        return {"protocol": protocol, "contract": contract_dict}


@dataclass(frozen=True)
class BimanualContract(EmbodimentContract):
    """Two-arm physical left/right 20 Hz contract built on EmbodimentContract."""

    def __post_init__(self):
        super().__post_init__()
        if len(self.arms) != 2 or any(
            arm.wrist_view is None
            or not arm.wrist_view.startswith("wrist_")
            or arm.gripper_encoding not in {"width_m", "open_fraction", "closed_fraction"}
            for arm in self.arms
        ):
            raise ValueError("Bimanual contract requires two named arms with distinct wrist views")
        if (
            self.control_hz != 20
            or self.execute_steps is None
            or not 1 <= self.execute_steps <= 256
        ):
            raise ValueError("Bimanual position control requires 20 Hz and a bounded action chunk")

    def metadata(self, protocol="ruabench.pi05.bimanual.v1"):
        return super().metadata(protocol=protocol)


@dataclass(frozen=True)
class EncodedObservationContext:
    """Mapping between contract arm order and observed robot IDs for action decoding."""

    ordered_arms: tuple[ArmContract, ...]
    arm_ids: tuple[str, ...]
    gripper_limits: dict[str, float]
    control_hz: int


def _image_views(observation):
    if "images" in observation:
        return observation["images"]
    if "frames" in observation:
        return observation["frames"]
    raise ValueError("Policy observation requires an images or frames mapping")


def _wrist_rgb(image_views: dict, wrist_view: str | None, *, optional_default: str | None = None):
    if wrist_view is not None:
        if wrist_view not in image_views:
            raise ValueError(f"Policy requires wrist camera observation {wrist_view!r}")
        return _rgb_image(image_views[wrist_view], wrist_view)
    if optional_default is not None and optional_default in image_views:
        raw = image_views[optional_default]
        return _rgb_image(raw, optional_default) if raw is not None else None
    return None


def _resolve_arm_order(contract: EmbodimentContract, robots: dict):
    if len(contract.arms) == 1:
        arm = contract.arms[0]
        if len(robots) == 1:
            (actual_id,) = robots.keys()
            return (arm,), (actual_id,)
        if arm.arm_id in robots:
            return (arm,), (arm.arm_id,)
        raise ValueError(f"Expected one arm or configured arm_id {arm.arm_id!r}")
    if set(robots) != {arm.arm_id for arm in contract.arms}:
        raise ValueError("Policy arm IDs differ from the checkpoint contract")
    return contract.arms, tuple(arm.arm_id for arm in contract.arms)


def encode_observation(observation, contract: EmbodimentContract):
    """Encode a unified (1..N arm) observation into a wire payload."""
    if observation["control_hz"] != contract.control_hz:
        raise ValueError("Bench control_hz does not match the policy action contract")
    robots = observation["robots"]
    ordered_arms, arm_ids = _resolve_arm_order(contract, robots)
    single_arm = len(contract.arms) == 1

    state_parts = []
    gripper_limits = {}
    for arm, actual_id in zip(ordered_arms, arm_ids, strict=True):
        measured = robots[actual_id]
        hand_state = measured["state"]
        if tuple(measured["joint_names"]) != arm.joint_names:
            raise ValueError(f"Joint ordering for {actual_id} differs from the checkpoint")
        if tuple(hand_state.get("hand_joint_names", ())) != arm.hand_joint_names:
            raise ValueError(f"Hand joint ordering for {actual_id} differs from the checkpoint")
        joints = _vector(measured["positions"], len(arm.joint_names), f"{actual_id} positions")
        if arm.hand_joint_names:
            hand = _vector(
                hand_state["hand_joint_pos"], len(arm.hand_joint_names), f"{actual_id} hand"
            )
            state_parts.append(np.concatenate((joints, hand)))
            continue
        gap = float(hand_state["finger_gap"])
        if not math.isfinite(gap):
            raise ValueError(f"Invalid measured gripper width for {actual_id}")
        needs_limit = single_arm or contract.clip_gripper_width or arm.gripper_encoding != "width_m"
        maximum = None
        if needs_limit:
            maximum = float(hand_state["gripper_max_width_m"])
            if not math.isfinite(maximum) or maximum <= 0:
                raise ValueError(f"Invalid gripper width limit for {actual_id}")
            gripper_limits[actual_id] = maximum
        if single_arm:
            fraction = float(np.clip(gap / maximum, 0.0, 1.0))
            fields = {
                "joint_positions_rad": joints,
                "gripper_width_m": [gap],
                "gripper_open_fraction": [fraction],
                "gripper_closed_fraction": [1.0 - fraction],
            }
            state_parts.append(
                np.concatenate(
                    [np.asarray(fields[name], dtype=np.float64) for name in contract.state_fields]
                )
            )
        else:
            if arm.gripper_encoding != "width_m":
                fraction = float(np.clip(gap / maximum, 0.0, 1.0))
                hand_val = 1.0 - fraction if arm.gripper_encoding == "closed_fraction" else fraction
            else:
                hand_val = gap
            state_parts.append(np.concatenate((joints, np.asarray([hand_val], dtype=np.float64))))

    state_vec = np.concatenate(state_parts)
    if state_vec.shape != (contract.state_dimension,) or not np.isfinite(state_vec).all():
        raise ValueError("Invalid measured robot state")
    wire_state = state_vec.tolist() if single_arm else state_vec.astype(np.float32)

    image_views = _image_views(observation)
    raw_main = image_views.get("external")
    if raw_main is None:
        raise ValueError("Policy requires the configured main camera observation")
    main_rgb = _rgb_image(raw_main, "external")

    prompt = observation.get(contract.prompt_field)
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError("Policy requires a nonempty task prompt")

    inputs = {
        "env_id": observation["env_id"],
        "episode_id": observation["episode_id"],
        "request_id": observation["request_id"],
        "main_rgb": main_rgb,
        "state": wire_state,
        "prompt": prompt,
    }
    if single_arm:
        inputs["wrist_rgb"] = _wrist_rgb(
            image_views, ordered_arms[0].wrist_view, optional_default="wrist"
        )
        if "state_sim_time_s" in observation or "sim_time_s" in observation:
            inputs["state_sim_time_s"] = observation.get(
                "state_sim_time_s", observation.get("sim_time_s")
            )
        if "image_sim_time_s" in observation or "captured_sim_time_s" in observation:
            inputs["image_sim_time_s"] = observation.get(
                "image_sim_time_s", observation.get("captured_sim_time_s")
            )
    elif len(ordered_arms) == 2:
        left, right = ordered_arms
        inputs["left_wrist_rgb"] = _wrist_rgb(image_views, left.wrist_view)
        inputs["right_wrist_rgb"] = _wrist_rgb(image_views, right.wrist_view)
    else:
        inputs["wrist_rgbs"] = {
            arm.arm_id: _wrist_rgb(image_views, arm.wrist_view)
            for arm in ordered_arms
            if arm.wrist_view is not None
        }

    context = EncodedObservationContext(
        ordered_arms=ordered_arms,
        arm_ids=arm_ids,
        gripper_limits=gripper_limits,
        control_hz=contract.control_hz,
    )
    return inputs, context


def decode_actions(response, contract: EmbodimentContract, context: EncodedObservationContext):
    """Decode one [H, sum(D)] wire action chunk into per-arm physical action matrices."""
    raw = response["actions"] if isinstance(response, dict) else response
    actions = np.asarray(raw, dtype=np.float64)
    width = contract.total_dimension
    if (
        actions.ndim != 2
        or actions.shape[1] != width
        or not 1 <= len(actions) <= 256
        or not np.isfinite(actions).all()
    ):
        raise ValueError(f"Policy must return finite [H, {width}], 1 <= H <= 256")
    if contract.execute_steps is not None:
        if len(actions) < contract.execute_steps:
            raise ValueError("prediction is shorter than configured execute_steps")
        actions = actions[: contract.execute_steps]

    result = {}
    offset = 0
    for arm, actual_id in zip(context.ordered_arms, context.arm_ids, strict=True):
        dim = arm.dimension
        chunk = actions[:, offset : offset + dim].copy()
        offset += dim
        arm_dim = len(arm.joint_names)
        joints = chunk[:, :arm_dim]
        if arm.arm_scale:
            joints *= np.asarray(arm.arm_scale, dtype=np.float64)
        if arm.arm_offset:
            joints += np.asarray(arm.arm_offset, dtype=np.float64)
        if contract.delta_reference == "previous":
            joints[:] = joints.cumsum(axis=0)
        if not arm.hand_joint_names and actual_id in context.gripper_limits:
            maximum = context.gripper_limits[actual_id]
            grip = chunk[:, -1]
            if arm.gripper_encoding == "signed_closed":
                if np.any((grip < -1) | (grip > 1)):
                    raise ValueError(
                        f"signed_closed gripper commands must be in [-1, 1]: {actual_id}"
                    )
                grip = (1.0 - grip) * maximum / 2.0
            elif arm.gripper_encoding != "width_m":
                if np.any((grip < 0) | (grip > 1)):
                    raise ValueError(f"fraction gripper commands must be in [0, 1]: {actual_id}")
                grip = (1.0 - grip if arm.gripper_encoding == "closed_fraction" else grip) * maximum
            if contract.clip_gripper_width:
                grip = np.clip(grip, 0.0, maximum)
            elif np.any((grip < 0) | (grip > maximum)):
                raise ValueError(f"gripper width exceeds native limits for {actual_id}")
            chunk[:, -1] = grip
        result[actual_id] = chunk
    return result


def finite(value, shape):
    """Validate and convert an array to finite float32 values with exact shape."""
    array = np.asarray(value, dtype=np.float32)
    if array.shape != shape or not np.isfinite(array).all():
        raise ValueError(f"expected finite values with shape {shape}, got {array.shape}")
    return array


@dataclass(frozen=True)
class WaveContract:
    """FR3 + 22-DoF Sharpa/Wave01 checkpoint contract with explicit joint permutation."""

    joint_names: tuple[str, ...]
    control_hz: int = 20
    prediction_horizon: int = WAVE01_HORIZON
    execute_steps: int = WAVE01_EXECUTE

    def __post_init__(self):
        names = tuple(self.joint_names)
        if len(names) != len(WAVE01_NATIVE_NAMES) or set(names) != set(WAVE01_NATIVE_NAMES):
            raise ValueError("checkpoint must name all 7 FR3 and 22 Wave01 joints exactly once")
        object.__setattr__(self, "joint_names", names)

    def metadata(self, spec, checkpoint: str) -> dict:
        return dict(
            protocol=spec.protocol,
            joint_names=list(self.joint_names),
            prediction_horizon=self.prediction_horizon,
            control_hz=self.control_hz,
            chunk_size=self.execute_steps,
            checkpoint=checkpoint,
        )

    def encode_observation(self, obs, *, stream: str, first: bool):
        robots = obs.get("robots")
        if (
            not isinstance(robots, dict)
            or len(robots) != 1
            or obs.get("control_hz") != self.control_hz
        ):
            raise ValueError("expected one FR3/Wave01 arm at 20 Hz")
        name, arm = next(iter(robots.items()))
        state = arm["state"]
        arm_names = tuple(arm["joint_names"])
        hand_names = tuple(state["hand_joint_names"])
        if (
            state.get("profile") not in WAVE01_PROFILES
            or set(arm_names) != set(FR3_JOINTS)
            or set(hand_names) != set(SHARPA_HAND_JOINTS)
            or len(arm_names + hand_names) != len(WAVE01_NATIVE_NAMES)
        ):
            raise ValueError("robot does not match checkpoint's FR3/Wave01 profile and joints")
        native = arm_names + hand_names
        q = np.concatenate((finite(arm["positions"], (7,)), finite(state["hand_joint_pos"], (22,))))
        bounds = finite(arm["hand_joint_limits_rad"], (22, 2))
        if (bounds[:, 0] > bounds[:, 1]).any():
            raise ValueError("invalid native hand limits")
        image_views = _image_views(obs)
        main_rgb = image_views.get("external")
        wrist = (
            image_views.get("wrist")
            if "wrist" in image_views
            else next((v for k, v in image_views.items() if k != "external"), None)
        )
        instruction = obs.get("instruction")
        if (
            main_rgb is None
            or wrist is None
            or not isinstance(instruction, str)
            or not instruction.strip()
        ):
            raise ValueError("wrist RGB and task instruction are required")
        payload = dict(
            state=q[[native.index(j) for j in self.joint_names]],
            main_rgb=_rgb_image(main_rgb, "external"),
            wrist_rgb=_rgb_image(wrist, "wrist"),
            instruction=instruction,
            stream=stream,
            episode_id=obs["episode_id"],
            seed=arm["episode_seed"],
            first=first,
        )
        return payload, (name, native, bounds)

    def decode_actions(
        self, response, native_names: tuple[str, ...], bounds: np.ndarray
    ) -> np.ndarray:
        actions = finite(response["actions"], (self.prediction_horizon, len(WAVE01_NATIVE_NAMES)))[
            : self.execute_steps, [self.joint_names.index(j) for j in native_names]
        ]
        actions[:, 7:] = np.clip(actions[:, 7:], bounds[:, 0], bounds[:, 1])
        return actions


def service_metadata(spec, names, checkpoint):
    return WaveContract(tuple(names)).metadata(spec, checkpoint)
