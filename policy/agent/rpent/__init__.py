"""Launch the installed RPent controller with its RUABench robot integration."""

import argparse
import os
import shlex

from ruabench.runner.evaluation.policy_spec import PolicySpec


def build_rpent_command(
    *,
    episode,
    output,
    mode,
    extra=(),
    controller_bin=None,
    robot_name="ruabench_panda_gripper",
):
    if robot_name == "ruabench_fr3_sharpa" and "--task" in episode:
        from ruabench.runner.evaluation.run.layouts import detect_task_embodiment
        from ruabench.runner.recording.layout_protocol import FR3_CONFIG

        parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
        parser.add_argument("--env-args")
        options, other = parser.parse_known_args(extra)
        native = shlex.split(options.env_args or "")
        if not any(token.split("=", 1)[0] == "--robot-config" for token in native):
            task = episode[episode.index("--task") + 1]
            if detect_task_embodiment(task) == "panda_gripper":
                native.extend(("--robot-config", str(FR3_CONFIG)))
                extra = [*other, "--env-args=" + shlex.join(native)]
    return [
        controller_bin or "rpent",
        "--robot",
        robot_name,
        *(("--timing-mode", mode) if mode is not None else ()),
        "--output-dir",
        str(output.resolve()),
        *episode,
        *extra,
    ]


def suite_options(*, extra, checkpoint, planner_python, planner_cache):
    """Resolve RPent model identity and pass cuRobo settings into its owned environment."""
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument("--env-args")
    environment, other = parser.parse_known_args(extra)
    parser.add_argument("--model")
    parser.add_argument("--planner")
    options, _ = parser.parse_known_args(other)
    model = options.model or (os.environ.get("CODEX_MODEL") if options.planner == "codex" else None)
    identity = checkpoint or model or "rpent"
    argv = list(other if planner_python is not None or planner_cache is not None else extra)
    if identity != options.model:
        argv.extend(("--evaluation-checkpoint", identity))
    if planner_python is not None or planner_cache is not None:
        native_args = shlex.split(environment.env_args or "")
        for flag, value in (
            ("--planner-python", planner_python),
            ("--planner-cache", planner_cache),
        ):
            if value is not None:
                if any(token.split("=", 1)[0] == flag for token in native_args):
                    raise ValueError(f"{flag} was supplied both directly and in --env-args")
                native_args.extend((flag, str(value.absolute())))
        argv.append("--env-args=" + shlex.join(native_args))
    return identity, argv


SPEC = PolicySpec(
    kind="agent",
    name="rpent",
    controller_command=build_rpent_command,
    probe_path=None,
    control_hz=None,
    auto_run_suite=True,
    controller_suite_options=suite_options,
    controller_robots={
        "panda_gripper": "ruabench_panda_gripper",
        "dual_arx5_gripper": "ruabench_dual_arx5_gripper",
        "fr3_sharpa": "ruabench_fr3_sharpa",
        "dual_arx5_sharpa": "ruabench_dual_arx5_sharpa",
    },
    controller_layout_protocols={
        "fr3_sharpa": {"robot_profile": "fr3_sharpa", "tactile_feedback": True},
        "dual_arx5_sharpa": {"robot_profile": "arx5_sharpa", "tactile_feedback": True},
    },
    controller_layout_sources={"fr3_sharpa": "panda_gripper"},
)
