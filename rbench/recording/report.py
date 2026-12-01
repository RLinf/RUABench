import json
from copy import deepcopy
from dataclasses import asdict
from pathlib import Path

from omegaconf import OmegaConf

from rbench.task.language import episode_instruction, task_language


def write_episode_result(path, task, result, *, summary=None):
    """Save the episode and mirror its language fields into a single-environment summary."""
    language = task_language(task)
    fields = {
        "instruction": episode_instruction(task),
        "instructions": list(language.instructions),
        "task_description": language.description,
    }
    selected = getattr(task, "_episode_language", None)
    if selected is not None:
        fields.update(
            instruction_index=selected.index, instruction_sampler="rbench-language-seed-v2"
        )
    report = {**result, **fields}
    path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    if summary is not None:
        summary.update(fields)
    return report


def robot_report_fields(config, robot_state):
    """Keep robot identity explicit without inventing gripper measurements for hands."""
    asset = getattr(config, "usd_path", None) or getattr(config, "panda_usd", None)
    if not asset:
        raise ValueError("robot report requires the configured robot USD asset")
    return {
        "robot_asset": str(Path(asset).resolve()),
        "robot_profile": getattr(config, "profile", "panda"),
        "final_hand": robot_state["hand_position"],
        "final_finger_mid": robot_state.get("finger_mid_position"),
        "final_hand_quaternion": robot_state["hand_quaternion"],
        "final_robot_state": deepcopy(robot_state),
    }


def save_episode_report(
    config,
    result,
    world,
    task,
    *,
    expert,
    warp_cache=None,
    motion_statistics=None,
    frame_count=0,
    wrist_frame_count=0,
):
    from rbench.env.simulation import SimulationSettings
    from rbench.runtime.clock import difficulty_metadata

    language = task_language(task)
    description = (
        "" if language.description == episode_instruction(task) else f"\n\n{language.description}"
    )
    run, env, policy = config.run, config.environment, config.policy
    difficulty = difficulty_metadata(
        mode=run.mode, time_scale=run.get("time_scale", 1.0), preset=run.get("difficulty")
    )
    output = Path(run.output)
    simulation_cfg = world.sim.cfg
    final_state = {**world.get_state(), **task.state_fields()}
    effective_render = SimulationSettings.read_effective_render_settings()
    visual_assets = {}
    for name, obj in world.scene.objects.items():
        if obj.spec.parameters.get("visual_usd_path"):
            path = Path(obj.spec.parameters["visual_usd_path"])
            metadata = path.parent / "VISUAL.json"
            visual_assets[name] = {
                "path": str(path),
                "provenance": json.loads(metadata.read_text(encoding="utf-8"))
                if metadata.is_file()
                else None,
            }
    report = {
        **asdict(result),
        "rtf": result.rtf,
        "resolved_config": config.as_dict(),
        "config_source": str(config.source) if config.source else None,
        **robot_report_fields(env.robot, final_state["robot"]),
        "rendering_mode": env.rendering.settings.rendering_mode,
        "contact_sensor_enabled": env.simulation.contact_sensor,
        "simulation_device": str(world.sim.device),
        "render_gpu_requested": env.rendering.gpu_id,
        "render_gpu_effective": __import__("carb")
        .settings.get_settings()
        .get("/renderer/activeGpu"),
        "robot_tensor_device": str(world.robot.articulation.data.root_pos_w.device)
        if world.robot.articulation
        else None,
        "task_config": OmegaConf.to_container(task.config, resolve=True),
        "mode": run.mode,
        "difficulty": difficulty,
        "target_rtf": difficulty["time_scale"],
        "max_env_steps": run.max_env_steps,
        "physics_hz": env.simulation.physics_hz,
        "seed": run.seed,
        "sampled_randomization": deepcopy(getattr(task, "sampled", {})),
        "policy_delay_s": policy.delay_s,
        "lighting": world.lighting,
        "scene_appearance": world.scene.loader.data.get("appearance"),
        "render_profile_requested": {
            "device": simulation_cfg.device,
            "use_fabric": simulation_cfg.use_fabric,
            "dt": simulation_cfg.dt,
            "render_interval": simulation_cfg.render_interval,
            "physx": OmegaConf.to_container(env.simulation.physx, resolve=True),
            "render": OmegaConf.to_container(env.rendering.settings, resolve=True),
            "frequency_settings": {
                key: value
                for key, value in simulation_cfg.render.carb_settings.items()
                if key.startswith("/app/runLoops/")
            },
        },
        "render_settings_effective": effective_render,
        "timing_profile": world.timing_summary() if env.simulation.profile_timing else None,
        "joint_control_hz": env.robot.joint_control_hz,
        "torch_threads_actual": getattr(world, "torch_threads_actual", None),
        "entity_specs": {name: asdict(entity) for name, entity in world.entity_specs.items()},
        "visual_assets": visual_assets,
        "usd_assets": {
            name: obj.usd_asset
            for name, obj in world.scene.objects.items()
            if hasattr(obj, "usd_asset")
        },
        "task_id": task.task_id,
        "final_process": final_state.get("process"),
        "final_task_state": task.state_fields(),
        "final_entities": final_state["entities"],
        "final_contact_pair_history": final_state.get("contact_pair_history"),
        "control": (
            "cuRobo planned joint trajectories with privileged skills"
            if expert
            else "joint-position hold, no policy in smoke test"
        ),
        "expert_phase": expert.phase if expert else None,
        "expert_mode": ("privileged_offline" if run.mode == "offline" else "privileged_realtime")
        if expert
        else None,
        "freeze_during_planning": expert is not None and run.mode == "offline",
        "motion_backend": config.as_dict()["environment"]["robot"].get("motion"),
        "motion_statistics": motion_statistics or {},
        "warp_cache": warp_cache,
        "ranking_eligible": False,
        "video": "review.mp4" if env.camera.enabled and frame_count else None,
        "camera_view": env.camera.view if env.camera.enabled else None,
        "camera_pose": world.camera.camera_pose(env.camera.view) if env.camera.enabled else None,
        "camera_warmup_renders": world.camera.warmup_render_count if env.camera.enabled else None,
        "recording_camera_warmup": getattr(world.camera, "recording_warmup_report", None)
        if env.camera.enabled
        else None,
        "video_size": [env.camera.width, env.camera.height] if env.camera.enabled else None,
        "wrist_video": "wrist.mp4" if wrist_frame_count else None,
        "wrist_frame_count": wrist_frame_count,
        "wrist_mount": OmegaConf.to_container(env.camera.wrist, resolve=True),
    }
    (output / "task_description.md").write_text(
        f"# {task.task_id}\n\n{episode_instruction(task)}{description}\n\n- 场景：共用桌面、地面与 HDR；机器人配置为 {report['robot_profile']}，操作物按任务实体清单构建。\n- 任务配置：resolved.yaml\n- 实体与资产：result.json 的 entity_specs / usd_assets\n- 状态和动作：events.jsonl\n- 带状态文字的录像：review.mp4（启用相机时）。\n- 执行模式：{run.mode}；{'脚本专家读取特权真值，非视觉模型成绩' if expert else '无任务专家；控制方式见 result.json'}。\n- 结果：{report['outcome']}；基础设施有效：{report['valid']}。\n",
        encoding="utf-8",
    )
    return write_episode_result(output / "result.json", task, report)
