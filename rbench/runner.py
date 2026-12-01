import json
import math
import sys
from dataclasses import replace
from pathlib import Path
from random import Random

from omegaconf import DictConfig, ListConfig, OmegaConf

from rbench.env.session import SimulationSession, configure_warp_cache
from rbench.env.world import IsaacWorld
from rbench.recording.config import EpisodeConfig
from rbench.task.registry import TASK_IDS, create_task, resolve_task_id, task_config_path

CONFIG_GROUPS = (
    "simulation",
    "robot",
    "camera",
    "scene",
    "rendering",
    "runtime",
    "policy",
)
CONFIG_DIR = Path(__file__).parent / "configs"
PATH_FIELDS = {
    "robot": ("panda_usd", "usd_path", "planner_model", "camera_config"),
    "scene": ("workcell_path",),
    "rendering": ("hdr", "cache_snapshot"),
    "runtime": ("output",),
}


def device_placements(path=None, *, expert=True, sources=None):
    """Read role pools once and resolve each group's visible CUDA ordinals."""
    from rbench.utils.config import read_document

    path = Path(path).resolve() if path is not None else CONFIG_DIR / "devices.yaml"
    config = read_document(path, sources)
    if not isinstance(config, dict) or set(config) - {"devices", "groups"}:
        raise ValueError("device config accepts devices and optional groups")
    devices = config.get("devices")
    if not isinstance(devices, dict) or set(devices) - {"env", "render", "model", "render_pool"}:
        raise ValueError("devices must contain env, render and optional model")

    def gpu_list(role, *, required=True):
        values = devices.get(role, [])
        if (
            not isinstance(values, list)
            or (required and not values)
            or any(type(value) is not int or value < 0 for value in values)
            or len(set(values)) != len(values)
        ):
            raise ValueError(f"devices.{role} must be a list of unique nonnegative CUDA ordinals")
        return values

    physics = devices.get("env")
    if physics != "cpu":
        physics = gpu_list("env")
    render = gpu_list("render")
    model = gpu_list("model", required=expert)
    count = config.get("groups", len(render) if physics == "cpu" else len(physics))
    if type(count) is not int or count < 1:
        raise ValueError("groups must be a positive integer")
    placements = [
        {
            "physics_gpu": None if physics == "cpu" else physics[group % len(physics)],
            "render_gpu": render[group % len(render)],
            "model_gpu": model[group % len(model)] if model else None,
        }
        for group in range(count)
    ]
    roles = {"env": physics, "render": render, "model": model}
    if "render_pool" in devices:
        pool = devices["render_pool"]
        if count != 1 or not isinstance(pool, list) or len(pool) < 2:
            raise ValueError("devices.render_pool requires one group and at least two workers")
        gpu_ids = []
        cpu_owners = set()
        for worker in pool:
            if not isinstance(worker, dict) or set(worker) - {"gpu", "cpus"}:
                raise ValueError("render pool workers accept gpu and optional cpus")
            gpu, cpus = worker.get("gpu"), worker.get("cpus", [])
            if type(gpu) is not int or gpu < 0 or gpu in gpu_ids:
                raise ValueError("render pool GPU ordinals must be unique nonnegative integers")
            if (
                not isinstance(cpus, list)
                or any(type(cpu) is not int or cpu < 0 for cpu in cpus)
                or len(cpus) != len(set(cpus))
                or cpu_owners.intersection(cpus)
            ):
                raise ValueError("render pool CPU sets must contain distinct nonnegative integers")
            gpu_ids.append(gpu)
            cpu_owners.update(cpus)
        reserved = {placements[0]["physics_gpu"], placements[0]["model_gpu"]}
        if gpu_ids[0] != render[0] or reserved.intersection(gpu_ids):
            raise ValueError("render pool starts with devices.render[0] and uses dedicated GPUs")
        roles["render_pool"] = pool
        placements[0]["render_pool"] = pool
    return roles, placements


def load_task_definition(path: Path, sources: list | None = None, variant=None) -> dict:
    from rbench.task.shared.configuration import read_task_layers as read_task_layers
    from rbench.utils.config import merge as _merge

    definition = {}
    for owner, values in read_task_layers(path, sources, variant):
        if "distractors" in values and "task_id" not in values:
            values = {**values, "task_id": definition["task_id"]}
        values = prepare_task_layer(values, owner, sources)
        if values.get("distractors", {}).get("enabled") is False:
            # An explicit off switch replaces the prepared pool, not just its flag.
            definition.pop("distractors", None)
        definition = _merge(definition, values, atomic_keys={"asset"})
    from rbench.task.shared.configuration import normalize_modes as normalize_modes

    return normalize_modes(definition)


def prepare_task_layer(values, owner, sources=None):
    """Resolve a task layer using the same paths for files and selected pool entries."""
    from rbench.utils.config import mapping as _mapping
    from rbench.utils.config import resolve_path

    values = prepare_paths(values, "task", owner, sources)
    if "defaults" in values:
        choices = _mapping(values["defaults"], "defaults", set(CONFIG_GROUPS))
        for name, value in choices.items():
            if not isinstance(value, str) or not value:
                raise ValueError(f"defaults.{name} must name a YAML file")
            choices[name] = str(
                (CONFIG_DIR / value).resolve()
                if Path(value).name == value
                else resolve_path(value, owner.parent, f"defaults.{name}")
            )
        values["defaults"] = choices
    if "overrides" in values:
        groups = _mapping(values["overrides"], "overrides", set(CONFIG_GROUPS))
        values["overrides"] = {
            name: prepare_paths(_mapping(value, name, set(value)), name, owner, sources)
            for name, value in groups.items()
        }
    return values


def prepare_paths(data, group, owner, sources=None):
    from copy import deepcopy

    from rbench.env.scene.assets import resolve_references
    from rbench.utils.config import keys, resolve_path

    if group == "scene" and data.get("schema") == "rbench.scene_template.v1":
        keys(data, {"schema", "instance"}, context="scene template")
        data = data["instance"]
    result = deepcopy(data)
    base_dir = Path(owner).parent
    for field in PATH_FIELDS.get(group, ()):
        if field in result:
            result[field] = resolve_path(result[field], base_dir, f"{group}.{field}")
    if group == "rendering" and result.get("appearance", {}).get("candidates"):
        result["appearance"]["candidates"] = resolve_path(
            result["appearance"]["candidates"], base_dir, "rendering.appearance.candidates"
        )
    if group == "rendering":
        for field in ("directory", "texture"):
            if result.get("background", {}).get(field):
                result["background"][field] = resolve_path(
                    result["background"][field], base_dir, f"rendering.background.{field}"
                )
    if group == "robot" and result.get("motion") is not None:
        for field in ("python", "cache_dir"):
            if field in result["motion"]:
                value = result["motion"][field]
                result["motion"][field] = resolve_path(value, base_dir, f"robot.motion.{field}")
                if field == "python" and value is not None:
                    # Resolving a venv executable symlink selects the base interpreter instead.
                    import os

                    result["motion"][field] = os.path.abspath(base_dir / Path(value).expanduser())
    if "entities" in result:
        result["entities"] = resolve_references(result["entities"], base_dir)
    if group == "task" and "asset_pool" in result:
        from rbench.task.shared.configuration import prepare_pool as prepare_pool

        result["asset_pool"] = prepare_pool(result["asset_pool"], Path(owner))
    if group == "task" and "distractors" in result:
        spec = result["distractors"]
        profile = spec.get("profile") if spec.get("enabled") is True else None
        if profile == "background_clutter":
            from rbench.task.shared.background_clutter import prepare_background_clutter

            result["distractors"] = prepare_background_clutter(
                spec, Path(owner), sources, task_id=result.get("task_id")
            )
        else:
            if profile == "steak_tabletop":
                from rbench.task.tasks.pancake_flip import _prepare_tabletop_distractors as prepare
            else:
                from rbench.task.shared.clutter import prepare_clutter as prepare

            result["distractors"] = prepare(spec, Path(owner), sources)
    if group == "task" and "asset_adaptations" in result:
        from rbench.task.shared.configuration import prepare_adaptations as prepare_adaptations

        result["asset_adaptations"] = prepare_adaptations(result["asset_adaptations"], Path(owner))
    if group == "task" and "asset_overrides" in result:
        selections = result["asset_overrides"]
        if not isinstance(selections, list):
            raise ValueError("asset_overrides must be a list of entity_id/asset selections")
        for selection in selections:
            keys(selection, {"entity_id", "asset"}, context="asset override")
        from rbench.env.scene.assets import expand_entity
        from rbench.utils.config import read_document

        result["asset_overrides"] = [
            expand_entity(selection, owner, read_document, sources) for selection in selections
        ]
    if group == "scene":
        if result.get("sources"):
            result["sources"] = resolve_path(result["sources"], base_dir, "scene.sources")
        for declaration in result.get("imports", []):
            declaration["asset_path"] = resolve_path(
                declaration["asset_path"], base_dir, "import.asset_path"
            )
    return result


def main(argv=None, *, session=None, prepare_only=False) -> int:
    from rbench.cli import parse_episode_args

    arguments = sys.argv[1:] if argv is None else list(argv)
    config, check_only = parse_episode_args(arguments)
    run, policy = config.run, config.policy
    if (session is not None or prepare_only) and (run.num_envs != 1 or policy.kind == "vla"):
        raise ValueError("collection session reuse requires a single environment without a VLA")
    environment = config.environment
    if run.record_hdf5:
        if not config.save_replay and (
            run.num_envs != 1 or policy.kind != "expert" or run.mode != "offline"
        ):
            raise ValueError("HDF5 collection requires one offline expert environment per process")
        if not environment.camera.enabled or not environment.camera.wrist.enabled:
            raise ValueError("HDF5 collection requires both camera views enabled")
        if not check_only:
            import importlib.util

            if importlib.util.find_spec("h5py") is None:
                raise RuntimeError(
                    "HDF5 collection requires the dataset extra: uv pip install '.[dataset]'"
                )

    save_only = "--resolve-only" in arguments
    if check_only and not save_only:
        print(json.dumps(config.as_dict(), indent=2))
        return 0
    output = Path(run.output)
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        raise SystemExit(f"output directory must be empty: {output}")
    resolved = output / "resolved_config.json"
    if save_only:
        output.mkdir(parents=True, exist_ok=False)
        config.write(output / "resolved.yaml")
        result = json.dumps(config.as_dict(), indent=2)
        resolved.write_text(result + "\n", encoding="utf-8")
        print(result)
        return 0
    owns_session = session is None
    session = SimulationSession() if owns_session else session
    session.exit_code = 1
    try:
        configure_warp_cache()
        result = (
            session.run_environment(config, source_factory=policy.factory)
            if policy.kind == "vla"
            else session.run_environment(
                config, prepare_only=prepare_only, record_readiness=not owns_session or prepare_only
            )
        )
        if not resolved.exists():
            resolved.write_text(json.dumps(config.as_dict(), indent=2) + "\n", encoding="utf-8")
        print(json.dumps(result, indent=2))
        session.exit_code = (
            0
            if prepare_only
            or (result["valid"] and (owns_session or result["outcome"] == "success"))
            else 2
            if result["valid"]
            else 1
        )
        return session.exit_code
    except Exception:
        import traceback

        output.mkdir(parents=True, exist_ok=True)
        if not (output / "resolved.yaml").exists():
            config.write(output / "resolved.yaml")
        if not resolved.exists():
            resolved.write_text(json.dumps(config.as_dict(), indent=2) + "\n", encoding="utf-8")
        failure = traceback.format_exc()
        (output / "failure.txt").write_text(failure, encoding="utf-8")
        print(failure, flush=True)
        raise
    finally:
        if owns_session:
            session.close()


def _check_inputs(objects):
    from rbench.utils.config import keys

    fields = {
        "simulation": {
            "device": str,
            "physics_hz": int,
            "solver_batch_size": int,
            "contact_sensor": bool,
            "profile_timing": bool,
            "initial_settle_s": float,
            "physx": dict,
        },
        "robot": {
            "panda_usd": str,
            "joint_control_hz": int,
            "position_m": list,
            "gripper_mode": str,
            "gripper_step_m": float,
            "arm_stiffness": float,
            "arm_damping": float,
        },
        "camera": {
            "enabled": bool,
            "depth": bool,
            "wrist": dict,
            "view": str,
            "width": int,
            "height": int,
            "frequency_hz": int,
            "position_m": list,
            "target_m": list,
            "orientation_wxyz": list,
            "up_vector": list,
            "vertical_fov_degrees": float,
        },
        "scene": {
            "kind": str,
            "imports": list,
            "workcell_path": str,
            "workcell": dict,
            "conveyor_width_m": float,
            "bindings": dict,
            "entities": list,
        },
        "rendering": {
            "gpu_id": int,
            "hdr": str,
            "cache_snapshot": str,
            "submission_phase_s": float,
            "fill_lights": list,
            "settings": dict,
            "appearance": dict,
            "background": dict,
        },
        "runtime": {
            "evaluation_method": str,
            "evaluation_method_kind": str,
            "evaluation_checkpoint": str,
            "record_hdf5": bool,
            "finish_expert_after_success": bool,
            "output": str,
            "seed": int,
            "num_envs": int,
            "seeds": list,
            "parallel_physics_threads": int,
            "parallel_planners": int,
            "control_hz": int,
            "max_lag_s": float,
            "realtime_overrun_grace_s": float,
            "max_image_age_s": float,
            "max_sim_time_s": float,
            "max_env_steps": int,
            "mode": str,
            "time_scale": float,
            "difficulty": str,
        },
        "policy": {"kind": str, "delay_s": float, "factory": str},
    }
    nullable = {
        "runtime.evaluation_method",
        "runtime.evaluation_method_kind",
        "runtime.evaluation_checkpoint",
        "policy.factory",
        "simulation.physx",
        "simulation.solver_batch_size",
        "robot.panda_usd",
        "camera.position_m",
        "camera.target_m",
        "camera.orientation_wxyz",
        "camera.vertical_fov_degrees",
        "scene.workcell_path",
        "scene.workcell",
        "scene.conveyor_width_m",
        "rendering.hdr",
        "rendering.cache_snapshot",
        "rendering.submission_phase_s",
        "rendering.settings",
        "runtime.output",
        "runtime.max_image_age_s",
        "runtime.seeds",
        "runtime.difficulty",
    }
    for group, requirements in fields.items():
        config = objects[group]
        if group == "runtime":
            keys(config, set(requirements), context="runtime")
        missing = requirements.keys() - config.keys()
        if missing:
            raise ValueError(f"missing {group} fields: {sorted(missing)}")
        for name, expected in requirements.items():
            value, location = config[name], f"{group}.{name}"
            if value is None and location in nullable:
                continue
            allowed = {float: (int, float), list: (list, ListConfig), dict: (dict, DictConfig)}.get(
                expected, (expected,)
            )
            if type(value) not in allowed:
                raise ValueError(
                    f"{location} must be {expected.__name__}, got {type(value).__name__}"
                )
            if type(value) in (int, float) and not math.isfinite(value):
                raise ValueError(f"{location} must be finite")
    from rbench.env.camera import CameraUtils
    from rbench.evaluation.usage import resolve_method_kind
    from rbench.runtime.clock import difficulty_metadata, validate_time_scale

    resolve_method_kind(objects.runtime.evaluation_method_kind, factory=objects.policy.factory)
    CameraUtils.validate_render_phase(
        objects.rendering.submission_phase_s, objects.camera.frequency_hz
    )
    time_scale = validate_time_scale(objects.runtime.time_scale, mode=objects.runtime.mode)
    if objects.runtime.difficulty is not None:
        difficulty_metadata(
            mode=objects.runtime.mode,
            time_scale=time_scale,
            preset=objects.runtime.difficulty,
        )
    if (
        objects.rendering.submission_phase_s is not None
        and objects.runtime.mode == "realtime"
        and abs(time_scale - 1.0) > 1e-12
    ):
        raise ValueError("rendering.submission_phase_s requires runtime.time_scale == 1.0")
    if objects.runtime.realtime_overrun_grace_s < 0:
        raise ValueError("runtime.realtime_overrun_grace_s must be nonnegative")
    image_age_budget = objects.runtime.max_image_age_s
    if image_age_budget is not None and image_age_budget <= 0:
        raise ValueError("runtime.max_image_age_s must be positive")
    if objects.runtime.finish_expert_after_success and (
        objects.runtime.num_envs != 1 or objects.policy.kind != "expert"
    ):
        raise ValueError("finish_expert_after_success requires a single-environment expert run")
    if objects.scene.kind not in {"warehouse", "laboratory", "home"}:
        raise ValueError("scene.kind must be warehouse, laboratory or home")
    if objects.robot.arm_stiffness <= 0:
        raise ValueError("robot.arm_stiffness must be positive")
    if objects.robot.arm_damping < 0:
        raise ValueError("robot.arm_damping must be nonnegative")
    for group, name, length in (
        ("robot", "position_m", 3),
        ("camera", "position_m", 3),
        ("camera", "target_m", 3),
        ("camera", "up_vector", 3),
        ("camera", "orientation_wxyz", 4),
    ):
        value = objects[group][name]
        if value is not None and (
            len(value) != length
            or any(type(v) not in (int, float) or not math.isfinite(v) for v in value)
        ):
            raise ValueError(f"{group}.{name} requires {length} finite numbers")
    for index, light in enumerate(objects.rendering.fill_lights):
        keys(
            light,
            {"intensity", "exposure", "width_m", "height_m", "position_m", "orientation_wxyz"},
            context=f"rendering.fill_lights[{index}]",
        )


def resolve_episode(
    args: dict | str, *, parallel: bool = False, interactive: bool = False, **overrides
) -> EpisodeConfig:
    args = {**({"task": args} if isinstance(args, str) else args), **overrides}
    save_replay = args.get("save_replay", False)
    if save_replay and args.get("save_layout"):
        raise ValueError("--save-replay cannot be combined with --save-layout")
    if save_replay and args.get("hdf5") is False:
        raise ValueError("--save-replay requires a single environment and HDF5")
    if "layout" in args:
        config = _resolve_layout(args, parallel=parallel)
    else:
        config = _resolve_episode(args, parallel=parallel)
    if save_replay:
        controller = config.policy.kind
        if interactive and controller == "none":
            controller = "agent"
        if config.run.num_envs != 1 or config.run.mode != "offline":
            raise ValueError("--save-replay requires one offline environment")
        if controller not in {"expert", "vla", "agent"}:
            raise ValueError("--save-replay requires an expert, VLA, or interactive agent")
        from rbench.env.robots import get_robot_profile

        profile = get_robot_profile(config.environment.robot.get("profile", "panda"))
        if not profile.supports_gripper_width:
            raise ValueError("--save-replay requires a parallel gripper")
        if not config.environment.camera.enabled or not config.environment.camera.wrist.enabled:
            raise ValueError("--save-replay requires both camera views enabled")
        run = OmegaConf.merge(config.run, {"record_hdf5": True})
        OmegaConf.set_struct(run, True)
        OmegaConf.set_readonly(run, True)
        config = replace(config, run=run, save_replay=True, replay_controller=controller)
    if "layout" in args:
        return config
    if args.get("save_layout"):
        if parallel or config.run.num_envs != 1 or config.policy.kind != "expert":
            raise ValueError("--save-layout requires one environment with the expert")
        return replace(config, save_layout=True)
    if config.run.num_envs == 1:
        return config
    first_run = OmegaConf.create(OmegaConf.to_container(config.run, resolve=True))
    first_run.num_envs, first_run.seeds = 1, [config.run.seed]
    OmegaConf.set_struct(first_run, True)
    OmegaConf.set_readonly(first_run, True)
    environments = (replace(config, run=first_run),) + tuple(
        _resolve_episode(
            args,
            parallel=True,
            episode_seed=seed,
            background_texture=config.environment.rendering.background.texture,
            background_seed=config.run.seed,
        )
        for seed in config.run.seeds[1:]
    )
    return replace(config, environments=environments)


def _validate_policy(policy, run, env):
    if policy.kind not in {"expert", "none", "vla"} or policy.delay_s < 0:
        raise ValueError("policy requires expert/none/vla and nonnegative delay_s")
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
        from rbench.runtime.config import validate_vla_mode

        validate_vla_mode(run.mode, factory, camera_enabled=env.camera.enabled)
    elif policy.factory is not None:
        raise ValueError("policy.factory is only used by kind: vla")
    if policy.delay_s:
        raise ValueError("policy.delay_s must be zero; the legacy process-policy entry was removed")


def _resolve_layout(args, *, parallel):
    from rbench.cli import cli_overrides
    from rbench.evaluation.usage import resolve_method_kind
    from rbench.recording.eval_layout import LayoutMismatch, read, write_differences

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
        "expert",
        "policy_factory",
        "planner_python",
        "planner_cache",
        "gpu_id",
        "save_replay",
        "hdf5",
    }
    if parallel or set(args) - allowed:
        flags = ", ".join("--" + name.replace("_", "-") for name in sorted(set(args) - allowed))
        raise ValueError(
            f"--layout requires a single frozen environment; incompatible options: {flags}"
        )
    path = Path(args["layout"]).resolve()
    try:
        loaded = read(path, include_source=args.get("save_replay", False))
        layout, layout_source = loaded if args.get("save_replay") else (loaded, None)
    except LayoutMismatch as error:
        if not args.get("check_config") and not args.get("resolve_only"):
            default = Path.cwd() / "outputs" / (error.layout_id or f"{path.stem}-rejected")
            output = Path(args.get("output", default)).resolve()
            if not output.exists() or (output.is_dir() and not any(output.iterdir())):
                write_differences(output, error.differences)
        raise
    task_id = layout["task_id"]
    if "task" in args and resolve_task_id(args["task"]) != task_id:
        raise ValueError(f"--layout belongs to {task_id}")
    saved = layout["resolved"]
    env = OmegaConf.create(saved["environment"])
    run = OmegaConf.create(saved["run"])
    if run.num_envs != 1 or run.seed != layout["source_seed"] or list(run.seeds) != [run.seed]:
        raise ValueError("layout has an inconsistent environment count or source seed")
    output = Path(args.get("output", Path.cwd() / "outputs" / layout["layout_id"])).resolve()
    run.output = env.output_dir = str(output)
    run.record_hdf5 = args.get("hdf5", False)
    for option in evaluation_options:
        run[option] = args.get(option)
    overrides = cli_overrides(args, physics_hz=env.simulation.physics_hz)
    if {"difficulty", "mode", "time_scale"} & set(args):
        from rbench.runtime.clock import resolve_difficulty_layers

        base_runtime = {
            "mode": run.get("mode", "offline"),
            "time_scale": run.get("time_scale", 1.0),
            "difficulty": run.get("difficulty"),
        }
        cli_runtime = {
            key: overrides["runtime"][key]
            for key in ("difficulty", "mode", "time_scale")
            if key in overrides["runtime"]
        }
        resolved_mode, resolved_scale, resolved_preset = resolve_difficulty_layers(
            [base_runtime, cli_runtime]
        )
        run.mode = resolved_mode
        run.time_scale = resolved_scale
        run.difficulty = resolved_preset
    if "control_hz" in args:
        run.control_hz = args["control_hz"]
    robot_overrides = prepare_paths(overrides["robot"], "robot", Path.cwd() / "cli")
    env.robot = OmegaConf.merge(env.robot, robot_overrides)
    env.rendering = OmegaConf.merge(env.rendering, overrides["rendering"])
    policy = OmegaConf.create(
        {"kind": "expert", "factory": None, "delay_s": 0, **overrides["policy"]}
    )
    run.finish_expert_after_success = bool(
        run.finish_expert_after_success and policy.kind == "expert"
    )
    _validate_policy(policy, run, env)
    resolve_method_kind(run.evaluation_method_kind, factory=policy.factory)
    task_config = OmegaConf.create(layout["runtime_task"])
    create_task(task_id, task_config).validate_config()
    IsaacWorld.validate_config(env, run, task_config)
    for config in (env, run, policy, task_config):
        OmegaConf.set_struct(config, True)
        OmegaConf.set_readonly(config, True)
    groups = {key: value for key, value in saved["task"].items() if key != "id"}
    return EpisodeConfig(
        run,
        env,
        task_config,
        policy,
        task_config_path(task_id),
        task_id,
        saved["expert"],
        tuple(saved["config_sources"]),
        task_groups=groups,
        layout=layout,
        layout_source=layout_source,
    )


def _apply_robot_profile(objects, args, sources):
    """Select embodiment capabilities without changing task configuration."""
    from rbench.env.robots import get_robot_profile
    from rbench.utils.config import read_document

    profile = get_robot_profile(objects.robot.get("profile", "panda"))
    if not (objects.robot.get("usd_path") or objects.robot.get("panda_usd")):
        raise ValueError("robot configuration requires usd_path")
    if objects.policy.kind == "expert" and not profile.supports_task_expert:
        if args.get("expert") is True:
            raise ValueError(f"{profile.name} has no task expert; use external joint control")
        objects.policy.kind = "none"
    camera_path = objects.robot.get("camera_config")
    if camera_path and not args.get("camera_config"):
        objects.camera = OmegaConf.merge(objects.camera, read_document(camera_path, sources))
    return profile


def _resolve_episode(
    args: dict, *, parallel=False, episode_seed=None, background_seed=None, background_texture=None
) -> EpisodeConfig:
    from rbench.cli import cli_overrides
    from rbench.env import robot
    from rbench.env.camera import CameraUtils
    from rbench.env.scene.assets import expand_entity
    from rbench.env.scene.scene_manager import resolve_scene_assets
    from rbench.experts.sequence import validate_recipe
    from rbench.recording.config import validate_recording
    from rbench.utils.config import keys, read_document

    config_cache = {}

    def load_group(path):
        path = Path(path).resolve()
        if path not in config_cache:
            config_cache[path] = OmegaConf.load(path)
        return config_cache[path]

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
    source = Path(args["config"]).resolve() if "config" in args else task_config_path(args["task"])
    from rbench.task.shared.configuration import task_source

    source, selected_variant = task_source(source, args.get("variant"))
    sources = []
    definition = load_task_definition(source, sources, selected_variant)

    def selection_seed():
        runtime_path = args.get("runtime_config") or definition.get("defaults", {}).get(
            "runtime", CONFIG_DIR / "runtime.yaml"
        )
        settings = OmegaConf.merge(
            load_group(CONFIG_DIR / "runtime.yaml"),
            load_group(runtime_path),
            definition.get("overrides", {}).get("runtime", {}),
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
    from rbench.task.shared.configuration import select_combination as select_combination

    selection = None
    if definition.get("asset_pool") is not None or args.get("asset_combination") is not None:
        definition, selection = select_combination(
            definition, selection_seed(), sources, args.get("asset_combination"), rng=rng
        )
    placement = None
    if args.get("device_config") is not None or "device_group" in args:
        _, placements = device_placements(args.get("device_config"), expert=False, sources=sources)
        group = args.get("device_group", 0)
        if type(group) is not int or not 0 <= group < len(placements):
            raise ValueError("device group is outside configured placements")
        placement = placements[group]
    selected = definition.get("defaults", {})
    keys(selected, set(), set(CONFIG_GROUPS), context="config selections")
    task_id, expert_data = definition["task_id"], definition["expert"]
    objects = {}
    rendering_pool_overrides = []
    cli = cli_overrides({k: v for k, v in args.items() if k != "steps"}, physics_hz=None)
    for name in CONFIG_GROUPS:
        defaults = (CONFIG_DIR / f"{name}.yaml").resolve()
        chosen = Path(selected[name]).resolve() if name in selected else defaults
        if name in {"runtime", "robot", "camera"} and args.get(f"{name}_config") is not None:
            chosen = Path(args[f"{name}_config"]).resolve()
        layers = []
        for path in dict.fromkeys((defaults, chosen)):
            config = load_group(path)
            if not isinstance(config, DictConfig):
                raise ValueError(f"configuration must be a mapping: {path}")
            layers.append(prepare_paths(config, name, path))
            sources.append({"path": str(path)})
        values = definition.get("overrides", {}).get(name, {})
        if name == "rendering":
            render_fields = set(layers[0].settings)
            rendering_pool_overrides = [
                layer.get("appearance", {}) for layer in (*layers[1:], values, cli.get(name, {}))
            ]
        for nested in ("physx", "settings"):
            if nested in values and values[nested] is None:
                values = {k: v for k, v in values.items() if k != nested}
        if name == "runtime":
            merged = OmegaConf.merge(*layers, values, cli.get(name, {}))
            if type(merged.num_envs) is not int or merged.num_envs < 1:
                raise ValueError("runtime.num_envs must be a positive integer")
            if parallel or merged.num_envs > 1:
                layers[0].parallel_physics_threads = (
                    8 if objects["simulation"].device == "cpu" else 2
                )
        objects[name] = OmegaConf.merge(
            *layers, values, prepare_paths(cli.get(name, {}), name, Path.cwd() / "cli.yaml")
        )
        if name == "runtime":
            from rbench.runtime.clock import resolve_difficulty_layers
            from rbench.runtime.config import resolve_step_budget

            runtime_layers = [*layers, values, cli.get(name, {})]
            steps = resolve_step_budget(runtime_layers, objects["simulation"].physics_hz)
            objects[name].max_env_steps = steps
            objects[name].max_sim_time_s = steps / objects["simulation"].physics_hz
            resolved_mode, resolved_scale, resolved_preset = resolve_difficulty_layers(
                runtime_layers
            )
            objects[name].mode = resolved_mode
            objects[name].time_scale = resolved_scale
            objects[name].difficulty = resolved_preset
        if name == "simulation":
            if placement is not None:
                gpu = placement["physics_gpu"]
                objects[name].device = "cpu" if gpu is None else f"cuda:{gpu}"
            cli = cli_overrides(args, physics_hz=objects[name].physics_hz)
        if name == "rendering":
            if placement is not None:
                objects[name].gpu_id = placement["render_gpu"]
                if "render_pool" in placement:
                    objects[name].render_pool = placement["render_pool"]
    for config in objects.values():
        OmegaConf.resolve(config)
    objects = OmegaConf.create(objects)
    from rbench.env.simulation import SimulationSettings

    SimulationSettings.solver_batch_size(objects)
    profile = _apply_robot_profile(objects, args, sources)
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
    if objects.robot.motion.device is None:
        if args.get("enable_planner"):
            objects.robot.motion.device = motion_defaults["device"]
        elif profile.planner_model is None:
            # Preserve the direct-control profile when only a render GPU is selected.
            objects.robot.planner_model = None
    planner_model = objects.robot.get("planner_model", profile.planner_model)
    if "gpu_id" in args and planner_model is not None:
        objects.robot.motion.device = f"cuda:{objects.rendering.gpu_id}"
    if placement is not None:
        model_gpu = placement["model_gpu"]
        if objects.policy.kind == "expert" and model_gpu is None:
            raise ValueError("devices.model requires a GPU when the expert is enabled")
        objects.robot.motion.device = (
            f"cuda:{model_gpu}" if model_gpu is not None and planner_model is not None else None
        )
    if objects.robot.motion.device is not None and planner_model is None:
        raise ValueError(
            "planning requires a robot planner_model; configure one or use direct joint control"
        )
    from rbench.motion.curobo import validate_motion_config

    validate_motion_config(
        OmegaConf.to_container(objects.robot.motion, resolve=True),
        require_device=objects.policy.kind == "expert",
    )
    if episode_seed is not None:
        objects.runtime.seed = episode_seed
        objects.runtime.seeds = [episode_seed]
        objects.runtime.num_envs = 1
    count, seed = objects.runtime.num_envs, objects.runtime.seed
    if type(seed) is not int or seed < 0:
        raise ValueError("runtime.seed must be a nonnegative integer")
    if objects.runtime.seeds is None:
        objects.runtime.seeds = list(range(seed, seed + count))
    elif "seed" in args and episode_seed is None:
        raise ValueError("--seed cannot override an explicit runtime.seeds list; edit the YAML")
    seeds = objects.runtime.seeds
    if (
        not isinstance(seeds, (list, ListConfig))
        or len(seeds) != count
        or any(type(value) is not int or value < 0 for value in seeds)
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
    from rbench.task.shared.configuration import sample_lighting as sample_lighting

    light_scales = sample_lighting(
        definition.get("lighting"),
        objects.runtime.seed,
        len(objects.rendering.fill_lights),
        rng=rng,
    )
    if light_scales is not None:
        objects.rendering.light_scales = light_scales
    from rbench.env.scene.scene_manager import sample_appearance, sample_background

    objects.scene = resolve_scene_assets(objects.scene, sources=sources)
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
            from rbench.env.scene.scene_manager import load_material_candidates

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
        objects.runtime.output = str((Path.cwd() / "outputs" / task_id.lower()).resolve())
    run_config, policy_config = objects.runtime, objects.policy
    if run_config.parallel_physics_threads < 2:
        raise ValueError("runtime.parallel_physics_threads must be at least 2")
    if run_config.parallel_planners < 1:
        raise ValueError("runtime.parallel_planners must be a positive integer")
    env_config = IsaacWorld.compose_config(objects, run_config.output)
    task = {
        "parameters": definition.get("parameters", {}),
        "randomization": definition.get("randomization", {}),
        "entities": [
            robot.RobotManager.entity_config(env_config.robot),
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
    params["timeout_s"] = run_config.max_sim_time_s
    params["_random_state"] = {"seed": run_config.seed, "state": rng.getstate()}
    task_config = OmegaConf.create(params)
    task_instance = create_task(task_id, task_config)
    task_instance.validate_config()
    task_instance.sample_episode(run_config.seed)
    entities = task_instance.scene_spec().entities
    from rbench.env.scene.assets import AssetResolver

    AssetResolver().validate(entities)
    expert = validate_recipe(expert_data, {e.entity_id: e for e in entities})
    _validate_policy(policy_config, run_config, env_config)
    IsaacWorld.validate_config(env_config, run_config, task_config)
    validate_recording(env_config.camera)
    if not env_config.simulation.contact_sensor:
        raise ValueError("planned skills require contact sensors")
    for final_config in (run_config, env_config, policy_config, task_config):
        OmegaConf.set_struct(final_config, True)
        OmegaConf.set_readonly(final_config, True)
    return EpisodeConfig(
        run_config,
        env_config,
        task_config,
        policy_config,
        source,
        task_id,
        expert,
        tuple(sources),
        task_groups=task,
        resolution_args=dict(args),
    )


if __name__ == "__main__":
    raise SystemExit(main())
