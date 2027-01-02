"""Unified YAML-driven robot model loading, profile construction, and articulation builder."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from functools import partial
from pathlib import Path

import numpy as np
from omegaconf import OmegaConf

from ruabench.core.config import CONFIG_DIR, as_bool, read_document, resolve_path

ROBOTS_DIR = CONFIG_DIR / "robots"
MODELS_DIR = ROBOTS_DIR / "models"
ROBOT_CONFIGS = {
    "panda_gripper": ROBOTS_DIR / "panda_single.yaml",
    "fr3_sharpa": ROBOTS_DIR / "fr3_sharpa_single.yaml",
    "dual_arx5_gripper": ROBOTS_DIR / "arx5_dual.yaml",
    "dual_arx5_sharpa": ROBOTS_DIR / "arx5_sharpa_dual.yaml",
}
MANAGERS = {"harvest_shears": ("ruabench.env.robot.harvest_shears", "HarvestShearRobot")}
_ARM_META_KEYS = frozenset({"model", "position_m", "orientation_wxyz", "prim_path", "robot_id"})
_DEEP_MERGE_KEYS = frozenset({"actuators", "initial_joint_positions"})


@dataclass(frozen=True)
class RobotProfile:
    name: str
    asset_id: str
    ee_link: str
    arm_joint_names: tuple[str, ...]
    hand_joint_names: tuple[str, ...]
    contact_links: tuple[str, ...]
    contact_link_groups: dict[str, str]
    body_paths: dict[str, str]
    open_hand_positions: tuple[float, ...]
    initial_joint_positions: dict[str, float]
    planner_model: str | None
    gripper_max_width_m: float | None
    hand_joint_units: str
    articulation_factory: Callable = field(repr=False, compare=False)
    collision_exclusions: tuple[tuple[str, str], ...] = ()
    tactile_pads: dict[str, str] = field(default_factory=dict)
    has_joint_torque_sensors: bool = False

    @property
    def supports_gripper_width(self) -> bool:
        return self.gripper_max_width_m is not None

    def build_articulation_cfg(self, usd_path: str):
        """Import the SDK only when constructing a live simulator articulation."""
        return self.articulation_factory(usd_path)


def _to_plain(data) -> dict:
    if data is None:
        return {}
    if OmegaConf.is_config(data):
        return OmegaConf.to_container(data, resolve=True)
    return dict(data)


def _validate_solver_iterations(spec: dict) -> None:
    pos = spec.get("solver_position_iteration_count")
    if pos is not None and (
        isinstance(pos, (bool, np.bool_))
        or not isinstance(pos, (int, np.integer))
        or not 1 <= pos <= 255
    ):
        raise ValueError("solver_position_iteration_count must be an integer from 1 to 255")
    vel = spec.get("solver_velocity_iteration_count")
    if vel is not None and (
        isinstance(vel, (bool, np.bool_))
        or not isinstance(vel, (int, np.integer))
        or not 0 <= vel <= 255
    ):
        raise ValueError("solver_velocity_iteration_count must be an integer from 0 to 255")


def _resolve_model_path(model_ref: str | Path, base_dir: Path | None) -> Path:
    ref = Path(model_ref)
    if ref.is_absolute():
        return ref
    if ref.suffix in {".yaml", ".yml"} or "/" in str(model_ref):
        root = base_dir if base_dir is not None else ROBOTS_DIR
        candidate = (root / ref).resolve()
        if candidate.is_file():
            return candidate
        return (ROBOTS_DIR / ref).resolve()
    return (MODELS_DIR / f"{model_ref}.yaml").resolve()


def _resolve_spec_paths(spec: dict, base_dir: Path) -> None:
    if spec.get("usd_path"):
        spec["usd_path"] = resolve_path(spec["usd_path"], base_dir, "robot.usd_path")
    planner = spec.get("planner_model")
    if planner and ("/" in str(planner) or Path(str(planner)).is_absolute()):
        spec["planner_model"] = resolve_path(planner, base_dir, "robot.planner_model")
    if spec.get("wrist_camera"):
        cam = Path(spec["wrist_camera"])
        spec["wrist_camera"] = str((base_dir / cam).resolve() if not cam.is_absolute() else cam)


def _merge_arm_overrides(base: dict, overrides: Mapping) -> dict:
    merged = dict(base)
    for key, value in overrides.items():
        if (
            key in _DEEP_MERGE_KEYS
            and isinstance(value, Mapping)
            and isinstance(merged.get(key), Mapping)
        ):
            combined = dict(merged[key])
            for sub_key, sub_val in value.items():
                if isinstance(sub_val, Mapping) and isinstance(combined.get(sub_key), Mapping):
                    combined[sub_key] = {**combined[sub_key], **sub_val}
                else:
                    combined[sub_key] = sub_val
            merged[key] = combined
        else:
            merged[key] = value
    return merged


def load_model_spec(
    model_ref: str | Path,
    *,
    base_dir: Path | None = None,
    overrides: Mapping | None = None,
    sources: list | None = None,
) -> dict:
    """Load a hardware model YAML, resolve its asset paths, and apply per-arm overrides."""
    path = _resolve_model_path(model_ref, base_dir)
    spec = read_document(path, sources)
    _resolve_spec_paths(spec, path.parent)
    if overrides:
        plain_overrides = _to_plain(overrides)
        spec = _merge_arm_overrides(spec, plain_overrides)
        if any(k in plain_overrides for k in ("usd_path", "planner_model", "wrist_camera")):
            _resolve_spec_paths(spec, base_dir or Path.cwd())
    if "manager" in spec and spec["manager"] not in MANAGERS:
        raise ValueError(f"Unknown robot manager: {spec['manager']}")
    _validate_solver_iterations(spec)
    return spec


def build_articulation_cfg(usd_path: str, *, spec: Mapping):
    """Generic IsaacLab ArticulationCfg builder driven entirely by a robot model YAML spec."""
    import isaaclab.sim as sim_utils
    from isaaclab.actuators import ImplicitActuatorCfg
    from isaaclab.assets import ArticulationCfg

    rigid_kwargs = {"disable_gravity": bool(spec.get("disable_gravity", True))}
    if spec.get("max_depenetration_velocity") is not None:
        rigid_kwargs["max_depenetration_velocity"] = float(spec["max_depenetration_velocity"])

    articulation_kwargs = {
        "enabled_self_collisions": bool(spec.get("enabled_self_collisions", True)),
        "solver_position_iteration_count": spec.get("solver_position_iteration_count"),
        "solver_velocity_iteration_count": spec.get("solver_velocity_iteration_count"),
    }
    if spec.get("fix_root_link") is not None:
        articulation_kwargs["fix_root_link"] = bool(spec["fix_root_link"])

    actuators = {}
    for group_name, cfg in (spec.get("actuators") or {}).items():
        kwargs = {"joint_names_expr": list(cfg["joint_names_expr"])}
        for key in (
            "stiffness",
            "damping",
            "effort_limit_sim",
            "velocity_limit_sim",
            "armature",
            "friction",
        ):
            if key in cfg:
                kwargs[key] = cfg[key]
        actuators[group_name] = ImplicitActuatorCfg(**kwargs)

    return ArticulationCfg(
        prim_path=spec.get("prim_path") or "/World/Robot",
        spawn=sim_utils.UsdFileCfg(
            usd_path=str(Path(usd_path).resolve()),
            activate_contact_sensors=bool(spec.get("activate_contact_sensors", True)),
            rigid_props=sim_utils.RigidBodyPropertiesCfg(**rigid_kwargs),
            articulation_props=sim_utils.ArticulationRootPropertiesCfg(**articulation_kwargs),
        ),
        init_state=ArticulationCfg.InitialStateCfg(
            joint_pos=dict(spec.get("initial_joint_positions") or {})
        ),
        actuators=actuators,
        soft_joint_pos_limit_factor=float(spec.get("soft_joint_pos_limit_factor", 1.0)),
    )


def profile_from_spec(spec: Mapping) -> RobotProfile:
    """Build a RobotProfile directly from a resolved arm spec dictionary."""
    data = _to_plain(spec)
    name = data["name"]
    arm_joints = tuple(data["arm_joint_names"])
    hand_joints = tuple(data.get("hand_joint_names") or ())
    links = tuple(data.get("contact_links") or ())
    ee_link = data["ee_link"]
    max_width = data.get("gripper_max_width_m")
    open_pos = data.get("open_hand_positions")
    if open_pos is None:
        fill = max_width / 2.0 if max_width is not None else 0.0
        open_pos = (fill,) * len(hand_joints)
    groups = dict(data.get("contact_link_groups") or {link: link for link in links})
    pads = dict(data.get("tactile_pads", {}))
    if pads and (
        max_width is not None
        or len(set(pads.values())) != len(pads)
        or any(link not in links or groups.get(link) != digit for digit, link in pads.items())
    ):
        raise ValueError("tactile_pads must identify distinct hand links in their finger groups")
    body_paths = dict(data.get("body_paths") or {link: link for link in (*links, ee_link)})
    exclusions = tuple(tuple(pair) for pair in (data.get("collision_exclusions") or ()))
    return RobotProfile(
        name=name,
        asset_id="isaac/" + name,
        ee_link=ee_link,
        arm_joint_names=arm_joints,
        hand_joint_names=hand_joints,
        contact_links=links,
        contact_link_groups=groups,
        body_paths=body_paths,
        open_hand_positions=tuple(float(v) for v in open_pos),
        initial_joint_positions=dict(data.get("initial_joint_positions") or {}),
        planner_model=data.get("planner_model"),
        gripper_max_width_m=max_width,
        hand_joint_units=data.get("hand_joint_units", "m" if max_width is not None else "rad"),
        articulation_factory=partial(build_articulation_cfg, spec=data),
        collision_exclusions=exclusions,
        tactile_pads=pads,
        has_joint_torque_sensors=as_bool(
            data.get("has_joint_torque_sensors", False), "has_joint_torque_sensors"
        ),
    )


def load_robot_profile(spec_or_name) -> RobotProfile:
    """Resolve a RobotProfile from either an arm spec dict or a hardware model name/path."""
    if isinstance(spec_or_name, Mapping) or OmegaConf.is_config(spec_or_name):
        data = _to_plain(spec_or_name)
        if "arm_joint_names" in data:
            return profile_from_spec(data)
        if "arms" in data and data["arms"]:
            first = next(iter(data["arms"].values()))
            return load_robot_profile(first)
        if "model" in data:
            return profile_from_spec(
                load_model_spec(
                    data["model"],
                    overrides={k: v for k, v in data.items() if k not in _ARM_META_KEYS},
                )
            )
    return profile_from_spec(load_model_spec(str(spec_or_name)))


def resolve_robot_config(robot_cfg, *, base_dir: Path | None = None, sources: list | None = None):
    """Expand every arm in robot.arms from its hardware model YAML into a self-contained config."""
    raw = _to_plain(robot_cfg)
    arms_raw = raw.get("arms")
    if not isinstance(arms_raw, Mapping) or not arms_raw:
        raise ValueError("robot configuration requires a non-empty 'arms' mapping")
    multi_arm = len(arms_raw) > 1
    shared_overrides = {}
    for key in ("solver_position_iteration_count", "solver_velocity_iteration_count", "usd_path"):
        if raw.get(key) is not None:
            shared_overrides[key] = raw[key]
    resolved_arms = {}
    for arm_id, arm_entry in arms_raw.items():
        if not isinstance(arm_entry, Mapping):
            raise ValueError(f"robot.arms.{arm_id} must be a mapping")
        arm_data = dict(arm_entry)
        if "model" in arm_data and "arm_joint_names" not in arm_data:
            overrides = {
                **shared_overrides,
                **{k: v for k, v in arm_data.items() if k not in _ARM_META_KEYS},
            }
            spec = load_model_spec(
                arm_data["model"], base_dir=base_dir, overrides=overrides, sources=sources
            )
            spec["model"] = str(arm_data["model"])
        else:
            spec = _merge_arm_overrides(shared_overrides, arm_data)
            if "manager" in spec and spec["manager"] not in MANAGERS:
                raise ValueError(f"Unknown robot manager: {spec['manager']}")
            _validate_solver_iterations(spec)
        if "position_m" not in arm_data:
            raise ValueError(f"robot.arms.{arm_id} requires position_m")
        spec["robot_id"] = arm_id
        spec["position_m"] = list(arm_data["position_m"])
        spec["orientation_wxyz"] = list(arm_data.get("orientation_wxyz", [1.0, 0.0, 0.0, 0.0]))
        if multi_arm:
            spec["prim_path"] = arm_data.get("prim_path") or f"/World/Robots/{arm_id}"
        elif arm_data.get("prim_path"):
            spec["prim_path"] = arm_data["prim_path"]
        resolved_arms[arm_id] = spec
    raw["arms"] = resolved_arms
    raw.pop("usd_path", None)
    return OmegaConf.create(raw)


def resolve_arm_spec(arm_id: str, arm_cfg, *, robot_cfg=None) -> dict:
    """Resolve one arm entry (expanding its model YAML if needed) into a plain dict."""
    spec = _to_plain(arm_cfg)
    if "model" in spec and "arm_joint_names" not in spec:
        overrides = {k: v for k, v in spec.items() if k not in _ARM_META_KEYS}
        merged = load_model_spec(spec["model"], overrides=overrides)
        for key in _ARM_META_KEYS:
            if key in spec:
                merged[key] = spec[key]
        spec = merged
    spec.setdefault("robot_id", arm_id)
    if robot_cfg is not None:
        parent = _to_plain(robot_cfg)
        for key in ("gripper_mode", "gripper_step_m", "joint_control_hz"):
            if key in parent and key not in spec:
                spec[key] = parent[key]
    return spec
