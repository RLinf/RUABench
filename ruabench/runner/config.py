"""Run frequencies, wall-clock validity rules, and episode configuration resolution."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field, replace
from enum import StrEnum
from functools import cached_property
from math import isfinite
from pathlib import Path
from random import Random

import numpy as np
import yaml
from omegaconf import DictConfig, ListConfig, OmegaConf

from ruabench.core import config as core_config
from ruabench.core.config import get_task_declarations, get_task_registry
from ruabench.env.robot.profile import ROBOT_CONFIGS

_registry = get_task_registry()
TASK_IDS = _registry.TASK_IDS
create_task = _registry.create_task
resolve_task_id = _registry.resolve_task_id
runtime_task_config = _registry.runtime_task_config
task_config_path = _registry.task_config_path
declarations = get_task_declarations()
sample_lighting = declarations.sample_lighting

CONFIG_GROUPS = core_config.CONFIG_GROUPS
CONFIG_DEFAULTS = core_config.CONFIG_DEFAULTS
CONFIG_DIR = core_config.CONFIG_DIR
GROUP_DEFAULT_FILES = core_config.GROUP_DEFAULT_FILES
group_default_path = core_config.group_default_path
PATH_FIELDS = core_config.PATH_FIELDS


class RunMode(StrEnum):
    OFFLINE = "offline"
    REALTIME = "realtime"


def offline_vla(mode, factory):
    """Only the native GR00T worker opts into synchronous offline chunks."""
    return mode == RunMode.OFFLINE and factory in {
        "policy.vla.gr00t.client:build_single_arm_policy",
        "policy.vla.gr00t.client:build_bimanual_policy",
    }


def validate_vla_mode(mode, factory=None, *, camera_enabled):
    # All factories use the shared interactive lifecycle in owner run().
    if mode not in (RunMode.REALTIME, RunMode.OFFLINE):
        raise ValueError("VLA requires offline or realtime mode")
    if not camera_enabled:
        raise ValueError("VLA requires an enabled camera")


@dataclass(frozen=True)
class RunConfig:
    physics_hz: int = 200
    control_hz: int = 20
    camera_hz: int = 20
    max_lag_s: float = 0.25
    max_sim_time_s: float = 30.0
    mode: RunMode = RunMode.OFFLINE
    time_scale: float = 1.0
    difficulty: str | None = None
    max_env_steps: int | None = None
    initial_settle_s: float = 1.0
    realtime_overrun_grace_s: float = 0.25

    def __post_init__(self) -> None:
        if (
            isinstance(self.physics_hz, (bool, np.bool_))
            or not isinstance(self.physics_hz, (int, np.integer))
            or self.physics_hz <= 0
        ):
            raise ValueError("physics_hz must be a positive integer")
        from ruabench.core.clock import difficulty_metadata, validate_time_scale
        from ruabench.env.simulation import settling_steps

        scale = validate_time_scale(self.time_scale, mode=str(self.mode))
        object.__setattr__(self, "time_scale", scale)
        if self.difficulty is not None:
            meta = difficulty_metadata(
                mode=str(self.mode), time_scale=scale, preset=self.difficulty
            )
            object.__setattr__(self, "difficulty", meta["preset"])
        settling_steps(self.initial_settle_s, self.physics_dt)
        steps = self.max_env_steps
        if steps is None:
            steps = round(self.max_sim_time_s * self.physics_hz)
        if (
            isinstance(steps, (bool, np.bool_))
            or not isinstance(steps, (int, np.integer))
            or steps < 1
        ):
            raise ValueError("max_env_steps must be a positive integer")
        object.__setattr__(self, "max_env_steps", steps)
        object.__setattr__(self, "max_sim_time_s", steps / self.physics_hz)
        if min(self.physics_hz, self.control_hz, self.camera_hz) <= 0:
            raise ValueError("frequencies must be positive")
        if self.physics_hz % self.control_hz or self.physics_hz % self.camera_hz:
            raise ValueError("control and camera frequencies must divide physics_hz")
        if not isfinite(self.realtime_overrun_grace_s) or self.realtime_overrun_grace_s < 0:
            raise ValueError("realtime_overrun_grace_s must be nonnegative and finite")
        if self.max_lag_s <= 0 or self.max_sim_time_s <= 0:
            raise ValueError("time limits must be positive")

    @property
    def physics_dt(self) -> float:
        return 1.0 / self.physics_hz

    @property
    def control_steps(self) -> int:
        return self.physics_hz // self.control_hz

    @property
    def camera_steps(self) -> int:
        return self.physics_hz // self.camera_hz


def resolve_step_budget(layers, physics_hz):
    """Last explicit budget wins; seconds remain accepted for older configs."""
    steps = None
    if (
        isinstance(physics_hz, (bool, np.bool_))
        or not isinstance(physics_hz, (int, np.integer))
        or physics_hz <= 0
    ):
        raise ValueError("physics_hz must be a positive integer")
    for layer in layers:
        count, seconds = layer.get("max_env_steps"), layer.get("max_sim_time_s")
        if count is not None:
            if (
                isinstance(count, (bool, np.bool_))
                or not isinstance(count, (int, np.integer))
                or count <= 0
            ):
                raise ValueError("max_env_steps must be a positive integer")
            if seconds is not None and (
                isinstance(seconds, (bool, np.bool_))
                or not isinstance(seconds, (int, float, np.integer, np.floating))
                or not isfinite(seconds)
                or abs(seconds * physics_hz - count) > 1e-6
            ):
                raise ValueError("conflicting max_env_steps and max_sim_time_s")
            steps = count
        elif seconds is not None:
            if (
                isinstance(seconds, (bool, np.bool_))
                or not isinstance(seconds, (int, float, np.integer, np.floating))
                or not isfinite(seconds)
                or seconds <= 0
            ):
                raise ValueError("max_sim_time_s must be positive and finite")
            steps = round(seconds * physics_hz)
    if steps is None or steps < 1:
        raise ValueError("episode budget must cover at least one environment step")
    return steps


@dataclass(frozen=True)
class EpisodeConfig:
    run: DictConfig
    environment: DictConfig
    task: DictConfig
    policy: DictConfig
    source: Path | None = None
    task_id: str = "C-TR-01"
    config_sources: tuple[dict, ...] = ()

    task_groups: dict = field(kw_only=True)
    environments: tuple[EpisodeConfig, ...] = field(default=(), kw_only=True)

    resolution_args: dict | None = field(default=None, kw_only=True, repr=False, compare=False)
    save_layout: bool = field(default=False, kw_only=True)
    layout: dict | None = field(default=None, kw_only=True, repr=False, compare=False)
    layout_protocol: dict | None = field(default=None, kw_only=True, repr=False, compare=False)

    @cached_property
    def runtime_task(self):
        """Share the prepared immutable settings across task instances for this episode config."""
        return runtime_task_config(self.task)

    def resample(self, seed):
        """Resolve a new episode through the same asset and appearance selection path."""
        if self.resolution_args is None:
            return self
        sampled = _resolve_episode(
            self.resolution_args,
            parallel=True,
            episode_seed=seed,
            background_seed=self.environment.rendering.background.seed,
            background_texture=self.environment.rendering.background.texture,
            collider_pack_version=self.run.get("collider_pack_version"),
        )
        changes = {"seed": seed, "seeds": [seed], "num_envs": 1}
        if self.run.mode == "realtime":
            changes["collider_pack_version"] = sampled.run.collider_pack_version
        run = OmegaConf.merge(self.run, changes)
        OmegaConf.set_struct(run, True)
        OmegaConf.set_readonly(run, True)
        return replace(sampled, run=run)

    def as_dict(self) -> dict:
        data = {
            "run": OmegaConf.to_container(self.run, resolve=True),
            "environment": OmegaConf.to_container(self.environment, resolve=True),
            "task": {"id": self.task_id, **self.task_groups},
            "policy": OmegaConf.to_container(self.policy, resolve=True),
            "config_sources": self.config_sources,
        }
        data["environment"].pop("output_dir")
        if self.layout is not None:
            data["layout_id"] = self.layout["layout_id"]
            data["physics_profile"] = "frozen"
        if self.environments:
            data["environments"] = [config.as_dict() for config in self.environments]
        return json.loads(json.dumps(data, default=str, allow_nan=False))

    def write(self, path: Path) -> None:
        path.write_text(
            yaml.safe_dump(self.as_dict(), sort_keys=False, allow_unicode=True), encoding="utf-8"
        )


def prepare_paths(data, group, owner, sources=None):
    return declarations.prepare_paths(
        data, group, owner, sources, prepare_layer=prepare_task_layer, path_fields=PATH_FIELDS
    )


def prepare_task_layer(values, owner, sources=None):
    return core_config.prepare_task_layer(values, owner, sources, prepare_paths=prepare_paths)


def load_task_definition(path: Path, sources: list | None = None, variant=None) -> dict:
    return core_config.load_task_definition(
        path,
        sources,
        variant,
        prepare_layer=prepare_task_layer,
        normalize=declarations.normalize_modes,
    )


def _cli_overrides(args, *, physics_hz):
    from ruabench.core.clock import resolve_difficulty_settings
    from ruabench.runner import arguments

    return arguments.cli_overrides(
        args, physics_hz=physics_hz, resolve_difficulty=resolve_difficulty_settings
    )


def _check_inputs(objects):
    from ruabench.core.clock import difficulty_metadata, validate_time_scale
    from ruabench.env.camera import CameraUtils
    from ruabench.runner.evaluation.metrics.usage import resolve_method_kind

    core_config.check_inputs(
        objects,
        resolve_method_kind=resolve_method_kind,
        validate_render_phase=CameraUtils.validate_render_phase,
        validate_time_scale=validate_time_scale,
        difficulty_metadata=difficulty_metadata,
    )


def _apply_difficulty_layers(run, layers):
    from ruabench.core.clock import resolve_difficulty_layers

    resolved_mode, resolved_scale, resolved_preset = resolve_difficulty_layers(layers)
    run.mode = resolved_mode
    run.time_scale = resolved_scale
    run.difficulty = resolved_preset


def _configure_tactile_feedback(sim, arms, *, explicit):
    """An explicit choice gates both paths. Each has its own hardware default."""
    if not explicit:
        sim.tactile_feedback = any(arm.get("tactile_feedback") for arm in arms.values())
    sim.fingertip_feedback = any(arm.get("tactile_pads") for arm in arms.values()) and (
        not explicit or sim.tactile_feedback
    )


def _align_eval_hz(simulation, control_hz):
    eval_hz = simulation.get("eval_hz")
    physics_hz = simulation.physics_hz
    if (
        not isinstance(eval_hz, (bool, np.bool_))
        and isinstance(eval_hz, (int, np.integer))
        and not isinstance(physics_hz, (bool, np.bool_))
        and isinstance(physics_hz, (int, np.integer))
        and not isinstance(control_hz, (bool, np.bool_))
        and isinstance(control_hz, (int, np.integer))
        and control_hz > 0
        and physics_hz % control_hz == 0
        and (eval_hz % control_hz != 0 or physics_hz % eval_hz != 0)
    ):
        simulation.eval_hz = next(
            (
                hz
                for hz in range(control_hz, physics_hz + 1, control_hz)
                if physics_hz % hz == 0 and hz >= eval_hz
            ),
            control_hz,
        )


def _finalize_resolved_episode(
    run,
    env,
    policy,
    task_config,
    *,
    validate_recording: bool = True,
    require_contact_sensor: bool = False,
):
    from ruabench.env.world import IsaacWorld
    from ruabench.runner.evaluation.metrics.usage import resolve_method_kind

    _validate_policy(policy, run, env)
    resolve_method_kind(run.get("evaluation_method_kind"), factory=policy.factory)
    IsaacWorld.validate_config(env, run, task_config)
    if validate_recording:
        core_config.validate_recording(env.camera)
    if require_contact_sensor and not env.simulation.contact_sensor:
        raise ValueError("planned skills require contact sensors")
    for final_config in (run, env, policy, task_config):
        OmegaConf.set_struct(final_config, True)
        OmegaConf.set_readonly(final_config, True)


def resolve_episode(
    args: dict | str, *, parallel: bool = False, interactive: bool = False, **overrides
) -> EpisodeConfig:
    args = {**({"task": args} if isinstance(args, str) else args), **overrides}
    if "layout" in args:
        return _resolve_layout(args, parallel=parallel)
    config = _resolve_episode(args, parallel=parallel)
    if args.get("save_layout"):
        if parallel or config.run.num_envs != 1:
            raise ValueError("--save-layout requires a single environment")
        return replace(config, save_layout=True)
    if config.run.num_envs == 1:
        return config
    first_run = OmegaConf.create(OmegaConf.to_container(config.run, resolve=True))
    first_run.num_envs, first_run.seeds = 1, [config.run.seed]
    OmegaConf.set_struct(first_run, True)
    OmegaConf.set_readonly(first_run, True)
    environments = [replace(config, run=first_run)]
    version = config.run.get("collider_pack_version")
    for seed in config.run.seeds[1:]:
        episode = _resolve_episode(
            args,
            parallel=True,
            episode_seed=seed,
            background_texture=config.environment.rendering.background.texture,
            background_seed=config.run.seed,
            collider_pack_version=version,
        )
        environments.append(episode)
        version = version or episode.run.get("collider_pack_version")
    # The first seed can have no selected colliders even when a later seed uses a pack.
    if version and not config.run.get("collider_pack_version"):
        config = replace(
            config, run=OmegaConf.merge(config.run, {"collider_pack_version": version})
        )
    return replace(config, environments=tuple(environments))


def _validate_policy(policy, run, env):
    if policy.kind not in {"none", "vla"}:
        raise ValueError("policy.kind must be none or vla")
    if policy.kind == "vla":
        factory = policy.factory
        if (
            not isinstance(factory, str)
            or len(factory.split(":")) != 2
            or not all(
                part and all(word.isidentifier() for word in part.split("."))
                for part in factory.split(":")
            )
        ):
            raise ValueError("VLA factory must be module:function")
        validate_vla_mode(run.mode, camera_enabled=env.camera.enabled)
    elif policy.factory is not None:
        raise ValueError("policy.factory is only used by kind: vla")


def _require_protocol_bool(value, name: str) -> bool:
    if not isinstance(value, (bool, np.bool_)):
        raise ValueError(f"layout protocol.{name} must be boolean")
    return bool(value)


def _require_protocol_positive_hz(value, name: str) -> int | float:
    if isinstance(value, (bool, np.bool_)) or not isinstance(
        value, (int, float, np.integer, np.floating)
    ):
        raise ValueError(f"layout protocol.{name} must be a positive finite number")
    number = float(value)
    if not np.isfinite(number) or number <= 0.0:
        raise ValueError(f"layout protocol.{name} must be a positive finite number")
    return int(value) if isinstance(value, (int, np.integer)) else number


def _validate_protocol_budget(layout_proto: dict, physics_hz: int) -> int | None:
    raw_steps = layout_proto.get("max_env_steps")
    raw_time = layout_proto.get("max_sim_time_s")
    if raw_steps is None and raw_time is None:
        return None
    steps = None
    if raw_steps is not None:
        if (
            isinstance(raw_steps, (bool, np.bool_))
            or not isinstance(raw_steps, (int, np.integer))
            or int(raw_steps) <= 0
        ):
            raise ValueError("layout protocol.max_env_steps must be a positive integer")
        steps = int(raw_steps)
    sim_time_s = None
    if raw_time is not None:
        if (
            isinstance(raw_time, (bool, np.bool_))
            or not isinstance(raw_time, (int, float, np.integer, np.floating))
            or not np.isfinite(float(raw_time))
            or float(raw_time) <= 0.0
        ):
            raise ValueError("layout protocol.max_sim_time_s must be finite and positive")
        sim_time_s = float(raw_time)
    if steps is not None and sim_time_s is not None:
        if abs(sim_time_s * physics_hz - steps) > 1e-6:
            raise ValueError(
                "layout protocol.max_sim_time_s must match layout protocol.max_env_steps / physics_hz"
            )
    if steps is None:
        steps = round(sim_time_s * physics_hz)
        if steps <= 0:
            raise ValueError("layout protocol.max_sim_time_s must produce at least one step")
    return steps


def _resolve_layout(args, *, parallel):
    from ruabench.env.camera import CameraUtils
    from ruabench.runner.recording.eval_layout import (
        LayoutMismatch,
        layout_target,
        read,
        robot_embodiment,
        write_differences,
    )

    evaluation_options = ("evaluation_method", "evaluation_method_kind", "evaluation_checkpoint")
    allowed = {
        *evaluation_options,
        "layout",
        "task",
        "check_config",
        "resolve_only",
        "output",
        "mode",
        "time_scale",
        "difficulty",
        "control_hz",
        "policy_factory",
        "planner_python",
        "planner_cache",
        "gpu_id",
        "tactile_feedback",
        "robot_config",
        "rendering_config",
        "render_phase_s",
        "width",
        "height",
        "depth",
        "eval_hz",
        "parallel_physics_threads",
        "steps",
    }
    if parallel or set(args) - allowed:
        flags = ", ".join("--" + name.replace("_", "-") for name in sorted(set(args) - allowed))
        raise ValueError(
            f"--layout requires a single frozen environment; incompatible options: {flags}"
        )
    path = Path(os.path.abspath(args["layout"]))
    try:
        layout, layout_source = read(path, include_source=True)
    except LayoutMismatch as error:
        if not args.get("check_config") and not args.get("resolve_only"):
            default = Path.cwd() / "outputs" / (error.layout_id or f"{path.stem}-rejected")
            output = Path(args.get("output", default)).resolve()
            if not output.exists() or (output.is_dir() and not any(output.iterdir())):
                write_differences(output, error.differences)
        raise
    task_id = layout["task_id"]
    layout_proto = layout.get("protocol") or {}
    proto_physics_hz = layout_proto.get("physics_hz")
    if proto_physics_hz is not None:
        if (
            isinstance(proto_physics_hz, (bool, np.bool_))
            or not isinstance(proto_physics_hz, (int, np.integer))
            or int(proto_physics_hz) <= 0
        ):
            raise ValueError("layout protocol.physics_hz must be a positive integer")
        proto_physics_hz = int(proto_physics_hz)
    early_frozen_steps = _validate_protocol_budget(layout_proto, proto_physics_hz or 200)
    if "steps" in args and early_frozen_steps is not None and args["steps"] > early_frozen_steps:
        raise ValueError("--steps exceeds the frozen layout budget")

    layout_emb = layout["embodiment"]
    fr3_config = ROBOT_CONFIGS["fr3_sharpa"]
    requested = (
        "fr3_sharpa"
        if "robot_config" in args and Path(args["robot_config"]).resolve() == fr3_config.resolve()
        else None
    )
    selected_task = resolve_task_id(args.get("task", task_id))
    requested = requested or _registry.task_embodiment(selected_task)
    target = layout_target(path, layout, layout_source, requested)
    entry = _registry.task_for_embodiment(task_id, target)
    if selected_task not in (task_id, entry):
        raise ValueError(f"--layout belongs to {task_id}")
    if target != layout_emb and "robot_config" not in args:
        args = {**args, "robot_config": fr3_config}
    is_cross_embodiment_overlay = "robot_config" in args and layout_emb == "panda_gripper"
    native_args = {
        key: value
        for key, value in args.items()
        if key not in {"layout", "robot_config", "tactile_feedback"}
    }
    # Load the target's task, camera and planner together before applying the
    # frozen timing protocol. The original file and manifest remain untouched.
    if "robot_config" in args:
        native_args["robot_config"] = args["robot_config"]
    native_args["task"] = entry
    native_args["scene"] = layout["scene"]
    native_args["seed"] = layout["source_seed"]
    native_args.setdefault("output", str((Path.cwd() / "outputs" / layout["layout_id"]).resolve()))
    episode = _resolve_episode(native_args, parallel=False)

    resolved_emb = robot_embodiment(episode.environment.robot)
    if (
        "robot_config" not in args
        and resolved_emb != layout_emb
        and layout_emb in ROBOT_CONFIGS
        and len(episode.environment.robot.arms) == (2 if layout_emb.startswith("dual_") else 1)
    ):
        episode = _resolve_episode(
            {**native_args, "robot_config": ROBOT_CONFIGS[layout_emb]},
            parallel=False,
        )
        resolved_emb = robot_embodiment(episode.environment.robot)

    env = episode.environment
    run = episode.run
    task_config = episode.task
    policy = episode.policy
    for cfg in (run, env, policy, task_config):
        OmegaConf.set_readonly(cfg, False)
        OmegaConf.set_struct(cfg, False)
    if proto_physics_hz is not None:
        env.simulation.physics_hz = proto_physics_hz
    effective_physics_hz = int(env.simulation.physics_hz)
    if layout_proto.get("initial_settle_s") is not None:
        settle_s = layout_proto["initial_settle_s"]
        if (
            isinstance(settle_s, (bool, np.bool_))
            or not isinstance(settle_s, (int, float, np.integer, np.floating))
            or not np.isfinite(float(settle_s))
            or float(settle_s) < 0.0
        ):
            raise ValueError("layout protocol.initial_settle_s must be finite and nonnegative")
        env.simulation.initial_settle_s = float(settle_s)
    frozen_steps = _validate_protocol_budget(layout_proto, effective_physics_hz)
    if "steps" in args:
        if frozen_steps is not None and args["steps"] > frozen_steps:
            raise ValueError("--steps exceeds the frozen layout budget")
        run.max_env_steps = int(args["steps"])
    elif frozen_steps is not None:
        run.max_env_steps = frozen_steps
    run.max_sim_time_s = float(run.max_env_steps / effective_physics_hz)
    task_config.timeout_s = float(run.max_sim_time_s)
    if "control_hz" not in args and layout_proto.get("control_hz") is not None:
        run.control_hz = _require_protocol_positive_hz(layout_proto["control_hz"], "control_hz")
    if "eval_hz" not in args:
        _align_eval_hz(env.simulation, run.control_hz)
    if "tactile_feedback" not in args and layout_proto.get("tactile_feedback") is not None:
        env.simulation.tactile_feedback = _require_protocol_bool(
            layout_proto["tactile_feedback"], "tactile_feedback"
        )
        # A frozen layout with just the original flag governs both readings.
        env.simulation.fingertip_feedback = _require_protocol_bool(
            layout_proto.get("fingertip_feedback", env.simulation.tactile_feedback),
            "fingertip_feedback",
        )

    protocol = None
    if is_cross_embodiment_overlay or "tactile_feedback" in args:
        from ruabench.runner.recording.layout_protocol import configure_layout_protocol

        proto_args = (
            args
            if is_cross_embodiment_overlay
            else {key: value for key, value in args.items() if key != "robot_config"}
        )
        if not is_cross_embodiment_overlay and resolved_emb != layout_emb:
            raise ValueError(
                f"layout embodiment {layout_emb} differs from task robot {resolved_emb}"
            )
        protocol = configure_layout_protocol(
            env, proto_args, layout, layout_source, task_config=task_config
        )
        if (
            protocol.get("overlay") == "fr3_sharpa"
            and "gpu_id" in args
            and env.robot.get("motion") is not None
            and env.robot.motion.get("device") is not None
        ):
            env.robot.motion.device = f"cuda:{env.rendering.gpu_id}"
    elif resolved_emb != layout_emb:
        raise ValueError(f"layout embodiment {layout_emb} differs from task robot {resolved_emb}")

    if layout_proto.get("camera_enabled") is not None:
        env.camera.enabled = _require_protocol_bool(
            layout_proto["camera_enabled"], "camera_enabled"
        )
    if layout_proto.get("camera_hz") is not None:
        env.camera.frequency_hz = _require_protocol_positive_hz(
            layout_proto["camera_hz"], "camera_hz"
        )
    if layout_proto.get("wrist_camera_enabled") is not None and env.camera.get("wrist") is not None:
        env.camera.wrist.enabled = _require_protocol_bool(
            layout_proto["wrist_camera_enabled"], "wrist_camera_enabled"
        )
    phase_s = env.rendering.get("submission_phase_s")
    if phase_s is not None and env.camera.get("frequency_hz") is not None:
        CameraUtils.validate_render_phase(phase_s, env.camera.frequency_hz)

    if (
        (policy.kind != "vla" or args.get("planner_python"))
        and env.robot.get("motion") is not None
        and env.robot.motion.get("device") is None
        and any(
            arm.get("planner_model") is not None for arm in (env.robot.get("arms") or {}).values()
        )
    ):
        env.robot.motion.device = f"cuda:{env.rendering.gpu_id}"

    if policy.kind == "vla" and not args.get("planner_python"):
        if env.robot.get("motion") is not None:
            env.robot.motion.device = None
        for arm in (env.robot.get("arms") or {}).values():
            if arm.get("motion") is not None:
                arm.motion.device = None

    create_task(entry, task_config).validate_config()
    _finalize_resolved_episode(
        run,
        env,
        policy,
        task_config,
        validate_recording="width" in env.camera and "height" in env.camera,
    )

    return replace(
        episode,
        layout=layout,
        layout_protocol=protocol,
    )


def _robot_wrist_camera_layer(robot_cfg, sources):
    """Build the camera overlay declared by the robot's arms."""
    from ruabench.core.config import read_document

    arms = robot_cfg.get("arms") or {}
    if not arms:
        return None
    per_arm_paths = {
        arm_id: arm.get("wrist_camera") for arm_id, arm in arms.items() if arm.get("wrist_camera")
    }
    if not per_arm_paths:
        return None
    unique_paths = set(per_arm_paths.values())
    if len(unique_paths) == 1:
        doc = read_document(next(iter(unique_paths)), sources)
        wrist = dict(doc.get("wrist") or {})
        if len(arms) > 1:
            wrist["arm_ids"] = list(arms)
        return OmegaConf.create({"wrist": wrist})
    per_arm = {
        arm_id: dict(read_document(path, sources).get("wrist") or {})
        for arm_id, path in per_arm_paths.items()
    }
    return OmegaConf.create({"wrist": {"arm_ids": list(arms), "per_arm": per_arm}})


def _arm_models(layer):
    return {
        key: arm.get("model") or arm.get("name") for key, arm in (layer.get("arms") or {}).items()
    }


def _remove_realtime_selections(value):
    """Keep offline recipes and sampled layouts identical to the original declarations."""
    if isinstance(value, dict):
        value.pop("realtime_collider", None)
        value.pop("realtime_asset_path", None)
        for child in value.values():
            _remove_realtime_selections(child)
    elif isinstance(value, (list, tuple)):
        for child in value:
            _remove_realtime_selections(child)


def _resolve_episode(
    args: dict,
    *,
    parallel=False,
    episode_seed=None,
    background_seed=None,
    background_texture=None,
    collider_pack_version=None,
) -> EpisodeConfig:
    from ruabench.core.config import keys, read_document
    from ruabench.env import robot
    from ruabench.env.camera import CameraUtils
    from ruabench.env.scene.assets import expand_entity
    from ruabench.env.scene.scene_manager import resolve_scene_assets
    from ruabench.env.world import IsaacWorld

    load_group = core_config.group_loader()

    args = dict(args)
    if {"num_envs", "seeds"}.intersection(args):
        raise ValueError("Configure runtime.num_envs and runtime.seeds in YAML")
    if "task_config" in args:
        raise ValueError("--task-config was removed; use task YAML")
    if "task" in args and str(args["task"]).endswith((".yaml", ".yml")):
        if "config" in args:
            raise ValueError("Use either --task YAML or --config, not both")
        args["config"] = args.pop("task")
    if "task" in args:
        args["task"] = resolve_task_id(args["task"])
    if "config" not in args and "task" not in args:
        raise ValueError("Specify --task or --config")
    # Keep legacy --task <source> --robot-config <target> equivalent to the
    # dedicated entry. Explicit YAML paths remain authoritative.
    original_task = args.get("task")
    if original_task and "config" not in args and args.get("robot_config"):
        robot_path = Path(args["robot_config"]).resolve()
        for embodiment, path in ROBOT_CONFIGS.items():
            if path.resolve() == robot_path:
                args["task"] = _registry.task_for_embodiment(original_task, embodiment)
                break
    source = Path(args["config"]).resolve() if "config" in args else task_config_path(args["task"])
    selected_variant = args.get("variant")
    sources = []
    definition = load_task_definition(source, sources, selected_variant)

    def selection_seed():
        default_runtime = (CONFIG_DIR / "runtime.yaml").resolve()
        selected_runtime = Path(
            definition.get("defaults", {}).get("runtime", default_runtime)
        ).resolve()
        explicit_runtime = (
            load_group(Path(args["runtime_config"]).resolve())
            if args.get("runtime_config") is not None
            else {}
        )
        settings = OmegaConf.merge(
            load_group(default_runtime),
            load_group(selected_runtime),
            definition.get("overrides", {}).get("runtime", {}),
            explicit_runtime,
            ({"seed": args["seed"]} if "seed" in args else {}),
        )
        if episode_seed is not None:
            return episode_seed
        return settings.seeds[0] if settings.seeds else settings.seed

    rng = Random(selection_seed())
    choices = definition.get("randomization", {}).pop("asset_variants", None)
    if choices and args.get("variant") is None:
        variant = rng.choice(choices)
        sources.clear()
        definition = load_task_definition(source, sources, variant)
        definition.get("randomization", {}).pop("asset_variants", None)

    selection = None
    if definition.get("asset_pool") is not None or args.get("asset_combination") is not None:
        definition, selection = declarations.select_combination(
            definition,
            selection_seed(),
            sources,
            args.get("asset_combination"),
            rng=rng,
            prepare_layer=prepare_task_layer,
        )
    placement = None
    if args.get("device_config") is not None or "device_group" in args:
        _, placements = core_config.device_placements(args.get("device_config"), sources=sources)
        group = args.get("device_group", 0)
        if (
            isinstance(group, (bool, np.bool_))
            or not isinstance(group, (int, np.integer))
            or not 0 <= group < len(placements)
        ):
            raise ValueError("device group is outside configured placements")
        placement = placements[group]
    selected = definition.get("defaults", {})
    keys(selected, set(), set(CONFIG_DEFAULTS), context="config selections")
    task_id = definition["task_id"]
    bound = _registry.task_embodiment(task_id)
    if bound and args.get("robot_config"):
        if Path(args["robot_config"]).resolve() != Path(selected["robot"]).resolve():
            raise ValueError(f"{task_id} requires its registered {bound} robot")
        # The entry already selects this robot through its own defaults.
        args.pop("robot_config")
    objects = {}
    tactile_explicit = False
    rendering_pool_overrides = []
    cli = _cli_overrides({k: v for k, v in args.items() if k != "steps"}, physics_hz=None)
    runtime_defaults = (CONFIG_DIR / "runtime.yaml").resolve()
    runtime_chosen = (
        Path(selected["runtime"]).resolve() if "runtime" in selected else runtime_defaults
    )
    explicit_runtime = (
        load_group(Path(args["runtime_config"]).resolve())
        if args.get("runtime_config") is not None
        else {}
    )
    effective_mode = OmegaConf.merge(
        load_group(runtime_defaults),
        load_group(runtime_chosen),
        definition.get("overrides", {}).get("runtime", {}),
        explicit_runtime,
        cli.get("runtime", {}),
    ).mode
    eval_hz_explicit = "eval_hz" in definition.get("overrides", {}).get(
        "simulation", {}
    ) or "eval_hz" in cli.get("simulation", {})
    for name in CONFIG_GROUPS:
        base_paths = core_config.group_paths(
            name, selected, args, config_dir=CONFIG_DIR, mode=effective_mode
        )
        layers = core_config.load_group_layers(
            name, base_paths, sources, load=load_group, prepare_paths=prepare_paths
        )
        explicit_layers = []
        if (
            name in {"runtime", "robot", "camera", "rendering"}
            and args.get(f"{name}_config") is not None
        ):
            explicit_layers = core_config.load_group_layers(
                name,
                (Path(args[f"{name}_config"]).resolve(),),
                sources,
                load=load_group,
                prepare_paths=prepare_paths,
            )
        if name == "simulation" and len(layers) > 1 and "eval_hz" in layers[-1]:
            eval_hz_explicit = True
        values = definition.get("overrides", {}).get(name, {})
        if name == "rendering":
            render_fields = set(layers[0].settings)
            rendering_pool_overrides = [
                layer.get("appearance", {})
                for layer in (*layers[1:], values, *explicit_layers, cli.get(name, {}))
            ]
        for nested in ("physx", "settings"):
            if nested in values and values[nested] is None:
                values = {k: v for k, v in values.items() if k != nested}
        if name == "runtime":
            merged = OmegaConf.merge(*layers, values, *explicit_layers, cli.get(name, {}))
            if (
                isinstance(merged.num_envs, (bool, np.bool_))
                or not isinstance(merged.num_envs, (int, np.integer))
                or merged.num_envs < 1
            ):
                raise ValueError("runtime.num_envs must be a positive integer")
            if parallel or merged.num_envs > 1:
                layers[0].parallel_physics_threads = (
                    8 if objects["simulation"].device == "cpu" else 2
                )
        pre_explicit = OmegaConf.merge(*layers, values)
        if name == "robot":
            if explicit_layers:
                task_motion = values.get("motion") if isinstance(values, dict) else None
                # Link-specific margins belong to the configured arm models.
                # Other planner settings are portable to an explicit replacement.
                if task_motion and "collision_sphere_padding_m" in task_motion:
                    from ruabench.env.planner.curobo import validate_collision_padding

                    validate_collision_padding(task_motion["collision_sphere_padding_m"])

                    if _arm_models(pre_explicit) != _arm_models(explicit_layers[-1]):
                        task_motion = dict(task_motion)
                        task_motion.pop("collision_sphere_padding_m")
                pre_explicit = OmegaConf.merge(
                    *([OmegaConf.create({"motion": task_motion})] if task_motion else ()),
                    *explicit_layers,
                )
                explicit_layers = []
            merged_robot = OmegaConf.merge(
                pre_explicit,
                prepare_paths(cli.get(name, {}), name, Path.cwd() / "cli.yaml"),
            )
            objects[name] = robot.resolve_robot_config(merged_robot, sources=sources)
            _configure_tactile_feedback(
                objects["simulation"], objects[name].arms, explicit=tactile_explicit
            )
            continue
        if name == "camera" and not explicit_layers:
            robot_cam_layer = _robot_wrist_camera_layer(objects["robot"], sources)
            if robot_cam_layer is not None:
                if args.get("robot_config") is not None:
                    pre_explicit = OmegaConf.merge(pre_explicit, robot_cam_layer)
                else:
                    pre_explicit = OmegaConf.merge(*layers, robot_cam_layer, values)
        objects[name] = OmegaConf.merge(
            pre_explicit,
            *explicit_layers,
            prepare_paths(cli.get(name, {}), name, Path.cwd() / "cli.yaml"),
        )
        if name == "runtime":
            runtime_layers = [*layers, values, *explicit_layers, cli.get(name, {})]
            steps = resolve_step_budget(runtime_layers, objects["simulation"].physics_hz)
            objects[name].max_env_steps = steps
            objects[name].max_sim_time_s = steps / objects["simulation"].physics_hz
            _apply_difficulty_layers(objects[name], runtime_layers)
        if name == "simulation":
            tactile_explicit = any(
                "tactile_feedback" in layer for layer in (*layers[1:], values, cli[name])
            )
            if placement is not None:
                gpu = placement["physics_gpu"]
                objects[name].device = "cpu" if gpu is None else f"cuda:{gpu}"
            cli = _cli_overrides(args, physics_hz=objects[name].physics_hz)
        if name == "rendering":
            if placement is not None:
                objects[name].gpu_id = placement["render_gpu"]
                if "render_pool" in placement:
                    objects[name].render_pool = placement["render_pool"]
    objects["policy"] = OmegaConf.merge(
        OmegaConf.create(core_config.DEFAULT_POLICY_CONFIG),
        definition.get("overrides", {}).get("policy", {}),
        cli.get("policy", {}),
    )
    for config in objects.values():
        OmegaConf.resolve(config)
    if not eval_hz_explicit:
        _align_eval_hz(objects["simulation"], objects["runtime"].control_hz)
    objects = OmegaConf.create(objects)
    from ruabench.env.simulation import SimulationSettings

    SimulationSettings.solver_batch_size(objects)
    if objects.robot.get("motion") is not None:
        path = CONFIG_DIR / "curobo.yaml"
        motion_defaults = read_document(path, sources)
        objects.robot.motion = OmegaConf.merge(motion_defaults, objects.robot.motion)
    if objects.robot.get("motion") is None:
        raise ValueError(
            "robot.motion is required; legacy control snapshots must be migrated to cuRobo"
        )
    if "osc_hz" in objects.robot:
        raise ValueError("osc_hz has been removed; use joint_control_hz")
    arm_planners = [arm.get("planner_model") for arm in objects.robot.arms.values()]
    has_planner_model = any(p is not None for p in arm_planners)
    if objects.robot.motion.device is None:
        if args.get("enable_planner"):
            objects.robot.motion.device = motion_defaults["device"]
        else:
            has_planner_model = False
    if "gpu_id" in args and has_planner_model:
        objects.robot.motion.device = f"cuda:{objects.rendering.gpu_id}"
    if placement is not None:
        model_gpu = placement["model_gpu"]
        objects.robot.motion.device = (
            f"cuda:{model_gpu}" if model_gpu is not None and has_planner_model else None
        )
    if objects.robot.motion.device is not None and not any(
        arm.get("planner_model") is not None for arm in objects.robot.arms.values()
    ):
        raise ValueError(
            "planning requires a robot planner_model; configure one or use direct joint control"
        )
    from ruabench.env.planner.curobo import validate_motion_config

    validate_motion_config(
        OmegaConf.to_container(objects.robot.motion, resolve=True),
        require_device=bool(args.get("enable_planner")),
    )
    if episode_seed is not None:
        objects.runtime.seed = episode_seed
        objects.runtime.seeds = [episode_seed]
        objects.runtime.num_envs = 1
    count, seed = objects.runtime.num_envs, objects.runtime.seed
    if isinstance(seed, (bool, np.bool_)) or not isinstance(seed, (int, np.integer)) or seed < 0:
        raise ValueError("runtime.seed must be a nonnegative integer")
    if objects.runtime.seeds is None:
        objects.runtime.seeds = list(range(seed, seed + count))
    elif "seed" in args and episode_seed is None:
        raise ValueError("--seed cannot override an explicit runtime.seeds list; edit the YAML")
    seeds = objects.runtime.seeds
    if (
        not isinstance(seeds, (list, ListConfig))
        or len(seeds) != count
        or any(
            isinstance(value, (bool, np.bool_))
            or not isinstance(value, (int, np.integer))
            or value < 0
            for value in seeds
        )
    ):
        raise ValueError("runtime.seeds must contain one nonnegative integer per environment")
    objects.runtime.seed = seeds[0]
    objects.rendering.appearance.seed = seeds[0]
    objects.rendering.background.seed = seeds[0] if background_seed is None else background_seed
    if args.get("hdr") is not None:
        objects.rendering.background.random = False
        objects.rendering.background.texture = objects.rendering.hdr
    _check_inputs(objects)
    unknown = set(objects.rendering.settings) - render_fields
    if unknown:
        raise ValueError(f"Unknown render options: {sorted(unknown)}")
    light_scales = sample_lighting(
        definition.get("lighting"),
        objects.runtime.seed,
        len(objects.rendering.fill_lights),
        rng=rng,
    )
    if light_scales is not None:
        objects.rendering.light_scales = light_scales
    from ruabench.env.scene.scene_manager import sample_appearance, sample_background

    objects.scene = resolve_scene_assets(objects.scene, sources=sources)
    if objects.runtime.mode == "offline":
        _remove_realtime_selections(definition)
        for item in objects.scene.get("imports", ()):
            item.pop("realtime_collider", None)
            item.pop("realtime_asset_path", None)
    room = objects.scene.get("room") or {}
    scene_pools = objects.rendering.appearance.pop("scene_pools", {})
    pools = OmegaConf.merge(
        objects.rendering.appearance.get("pools") or {},
        scene_pools.get(objects.scene.kind, room.get("appearance_pools", {})),
    )
    for appearance in rendering_pool_overrides:
        if "pools" in appearance:
            value = appearance["pools"]
            pools = None if value is None else OmegaConf.merge(pools or {}, value)
    objects.rendering.appearance.pools = pools
    objects.rendering.appearance.selection = sample_appearance(
        objects.rendering.appearance, seeds[0], rng=rng
    )
    if background_texture is None:
        background_texture = sample_background(
            objects.rendering, rng=Random(objects.rendering.background.seed)
        )["texture"]
    objects.rendering.background.texture = background_texture
    if objects.scene.get("room"):
        appearance = objects.rendering.appearance
        targets = room.get("appearance_targets")
        if targets is None:
            from ruabench.env.scene.scene_manager import load_material_candidates

            _, catalog = load_material_candidates(appearance)
            targets = {role: catalog["targets"][role] for role in ("wall", "floor")}
        appearance.targets = {
            **appearance.get("targets", {}),
            **{
                role: ["/RoomBackground/Asset/" + path.lstrip("/") for path in paths]
                for role, paths in targets.items()
            },
        }
        appearance.wall_projection = room.get("appearance_wall_projection")
    camera = objects.camera
    if camera.target_m is not None:
        camera.orientation_wxyz = CameraUtils.resolve_orientation(
            camera.position_m, camera.target_m, camera.up_vector, camera.orientation_wxyz
        )
    if objects.runtime.output is None:
        objects.runtime.output = str(
            (Path.cwd() / "outputs" / (original_task or task_id).lower()).resolve()
        )
    run_config, policy_config = objects.runtime, objects.policy
    if run_config.parallel_physics_threads < 2:
        raise ValueError("runtime.parallel_physics_threads must be at least 2")
    env_config = IsaacWorld.compose_config(objects, run_config.output)
    task = {
        "parameters": definition.get("parameters", {}),
        "randomization": definition.get("randomization", {}),
        "entities": [
            *robot.RobotManager.entity_configs(env_config.robot),
            *OmegaConf.to_container(env_config.scene.entities, resolve=True),
            *(
                expand_entity(e, source, read_document, sources)
                for e in definition.get("entities", [])
            ),
        ],
    }
    if selection is not None:
        task["asset_selection"] = selection
    env_config.scene.entities = []
    if "task" in args and args["task"] != task_id:
        raise ValueError("--task cannot change the task defined by --config")
    if task_id not in TASK_IDS:
        raise ValueError(f"unknown task: {task_id}")
    if "timeout_s" in task["parameters"]:
        raise ValueError("task timeout is defined by runtime.max_sim_time_s")
    params = {**task["parameters"], **task["randomization"], "entities": task["entities"]}
    if definition.get("asset_overrides"):
        task["asset_overrides"] = definition["asset_overrides"]
        params["asset_overrides"] = definition["asset_overrides"]
    for index, name in enumerate(("pickup_jitter_x", "pickup_jitter_y")):
        if name in args:
            jitter = list(params["pickup_jitter_m"])
            jitter[index] = args[name]
            params["pickup_jitter_m"] = jitter
            task["randomization"]["pickup_jitter_m"] = jitter
    if "_realtime_colliders" in params:
        raise ValueError("_realtime_colliders is derived from run.mode")
    if run_config.mode == "realtime":
        params["_realtime_colliders"] = True
    params["timeout_s"] = run_config.max_sim_time_s
    params["_random_state"] = {"seed": run_config.seed, "state": rng.getstate()}
    task_config = OmegaConf.create(params)
    task_instance = create_task(task_id, task_config)
    task_instance.validate_config()
    task_instance.sample_episode(run_config.seed)
    entities = task_instance.scene_spec().entities
    from ruabench.env.scene.assets import AssetResolver

    resolver = AssetResolver()
    resolver.validate(entities)
    if run_config.mode == "realtime":
        from ruabench.env.scene.assets.realtime_colliders import validate_realtime_colliders

        run_config.collider_pack_version = validate_realtime_colliders(
            entities,
            resolver,
            env_config.scene.get("imports", ()),
            pack_version=collider_pack_version,
        )
    _finalize_resolved_episode(
        run_config,
        env_config,
        policy_config,
        task_config,
        validate_recording=True,
        require_contact_sensor=True,
    )
    return EpisodeConfig(
        run_config,
        env_config,
        task_config,
        policy_config,
        source,
        task_id,
        tuple(sources),
        task_groups=task,
        resolution_args=dict(args),
    )


core_config.register_episode_resolver(resolve_episode)
