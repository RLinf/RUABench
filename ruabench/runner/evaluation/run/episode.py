"""Build the native worker or controller command for one episode."""

import os
import sys
from pathlib import Path

from ruabench.runner.evaluation.policy_spec import PolicySpec, resolve_entry

from .layouts import detect_layout_embodiment, resolve_single_layout_embodiment


def _has_flag(extra, *flags):
    for token in extra:
        name = token.split("=", 1)[0]
        if name in flags:
            return True
    return False


def _robot_config_embodiment(extra):
    from ruabench.runner.recording.layout_protocol import FR3_CONFIG

    args = list(extra)
    for index, token in enumerate(args):
        if token == "--robot-config" and index + 1 < len(args):
            candidate = args[index + 1]
        elif token.startswith("--robot-config="):
            candidate = token.split("=", 1)[1]
        else:
            continue
        if Path(candidate).resolve() == FR3_CONFIG.resolve():
            return "fr3_sharpa"
    return None


def _inject_protocol_arguments(
    spec: PolicySpec,
    *,
    embodiment: str | None,
    layout: Path | None,
    extra,
) -> list[str]:
    args = list(extra)
    if not embodiment:
        return args
    if layout is None and embodiment == "fr3_sharpa" and not _has_flag(args, "--robot-config"):
        from ruabench.runner.recording.layout_protocol import FR3_CONFIG

        args.extend(("--robot-config", str(FR3_CONFIG)))
    proto = spec.controller_layout_protocols.get(embodiment) or {}
    tactile = proto.get("tactile_feedback")
    if isinstance(tactile, bool) and not _has_flag(
        args, "--tactile-feedback", "--no-tactile-feedback"
    ):
        args.append("--tactile-feedback" if tactile else "--no-tactile-feedback")
    return args


def build_worker_command(
    spec: PolicySpec,
    *,
    env_python=sys.executable,
    layout=None,
    task=None,
    trial=None,
    output=None,
    embodiment=None,
    tier=None,
    gpu=None,
    method=None,
    checkpoint=None,
    planner_python=None,
    planner_cache=None,
    check_config=False,
    mode=None,
    seed=0,
    scene=None,
    extra=(),
):
    if spec.kind not in {"vla", "wam"}:
        raise ValueError("only VLA and WAM policies have native worker commands")
    if bool(layout) == bool(task):
        raise ValueError("select exactly one of --task and --layout")
    if layout is not None:
        override = _robot_config_embodiment(extra)
        if override and embodiment and override != embodiment:
            raise ValueError("--robot-config conflicts with --embodiment")
        if trial is None:
            embodiment = resolve_single_layout_embodiment(layout, embodiment or override, spec=spec)
        elif embodiment is None:
            embodiment = override or detect_layout_embodiment(layout)
        if embodiment == "fr3_sharpa" and detect_layout_embodiment(layout) == "panda_gripper":
            from ruabench.runner.recording.layout_protocol import FR3_CONFIG

            if not override:
                if _has_flag(extra, "--robot-config"):
                    raise ValueError("mirrored FR3 layouts require the shipped fr3_sharpa.yaml")
                extra = (*extra, "--robot-config", str(FR3_CONFIG))
    elif embodiment is None:
        embodiment = _robot_config_embodiment(extra)
    factory = resolve_entry(spec, embodiment)
    effective_extra = _inject_protocol_arguments(
        spec,
        embodiment=embodiment,
        layout=layout,
        extra=extra,
    )
    if trial is not None:
        command = [
            str(env_python),
            "-u",
            "-m",
            "ruabench.runner",
            "--layout",
            str(layout),
            "--policy-factory",
            factory,
            "--difficulty",
            tier["difficulty"],
        ]
        if spec.control_hz is not None:
            command.extend(("--control-hz", str(spec.control_hz)))
        if gpu is not None:
            command.extend(("--gpu-id", str(gpu)))
        command.extend(
            (
                "--evaluation-method",
                method,
                "--evaluation-method-kind",
                spec.kind,
                "--evaluation-checkpoint",
                checkpoint,
                "--output",
                str(trial / "environment"),
            )
        )
        if planner_python is not None:
            command.extend(("--planner-python", str(planner_python.absolute())))
        if planner_cache is not None:
            command.extend(("--planner-cache", str(planner_cache.resolve())))
        if check_config:
            command.append("--check-config")
        return [*command, *effective_extra]

    command = [
        str(env_python),
        "-m",
        "ruabench.runner",
        "--policy-factory",
        factory,
        "--evaluation-method-kind",
        spec.kind,
    ]
    if mode is not None:
        command.extend(("--mode", mode))
    if checkpoint is not None:
        command.extend(("--evaluation-checkpoint", checkpoint))
    command.extend(("--output", str(output)))
    command.extend(episode_arguments(layout=layout, task=task, seed=seed, scene=scene))
    command.extend(effective_extra)
    if layout is None:
        command.append("--camera")
    return command


def episode_arguments(*, layout, task, seed, scene):
    if layout is not None:
        episode = ["--layout", os.path.abspath(layout)]
    else:
        episode = ["--task", task, "--seed", str(seed)]
        if scene is not None:
            episode.extend(("--scene", scene))
    return episode


def build_controller_command(
    spec: PolicySpec,
    *,
    episode,
    output,
    mode,
    extra=(),
    controller_bin=None,
    embodiment=None,
):
    if spec.kind != "agent" or spec.controller_command is None:
        raise ValueError("only agent policies have external controller commands")
    if embodiment and spec.controller_robots and embodiment not in spec.controller_robots:
        raise ValueError(f"{spec.name} has no registered environment for {embodiment}")
    return spec.controller_command(
        episode=episode,
        output=output,
        mode=mode,
        extra=extra,
        controller_bin=controller_bin,
        **(
            {"robot_name": spec.controller_robots[embodiment]}
            if embodiment in spec.controller_robots
            else {}
        ),
    )
