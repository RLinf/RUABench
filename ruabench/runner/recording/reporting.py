"""Finalize episode results, metrics, layouts, and report files."""

from __future__ import annotations

import copy
import errno
import json
import os
import shutil
import time
from dataclasses import asdict, replace
from pathlib import Path

from ruabench.core.language import episode_instruction, episode_language, task_language
from ruabench.core.native import load_optional
from ruabench.core.state import copy_state_fields
from ruabench.core.task_contract import TaskStatus
from ruabench.runner.evaluation.metrics.episode_metrics import (
    TASK_TERMINALS,
    EpisodeMetrics,
    write_json_atomic,
)
from ruabench.runner.evaluation.metrics.usage import resolve_method_kind
from ruabench.runner.recording.eval_layout import trial_task_id
from ruabench.task.shared.scoring import task_score_weights

_FAST_STATE = load_optional("_fast_state")
_copy_plain = _FAST_STATE.copy_plain if _FAST_STATE is not None else None


def _copy_terminal_state(state):
    """Use the native copier for plain snapshots, keeping Python object semantics otherwise."""
    if _copy_plain is not None:
        copied = _copy_plain(state)
        if copied is not NotImplemented:
            return copied
    return copy_state_fields(state)


def write_episode_result(path, task, result, *, summary=None):
    """Save the episode and mirror its language fields into a single-environment summary."""
    language = task_language(task)
    fields = {
        "instruction": episode_instruction(task),
        "instructions": list(language.instructions),
        "task_description": language.description,
    }
    selected = episode_language(task)
    if selected is not None:
        fields.update(
            instruction_index=selected.index, instruction_sampler="ruabench-language-seed-v2"
        )
    report = {**result, **fields}
    path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    if summary is not None:
        summary.update(fields)
    return report


def robot_report_fields(config, robot_state):
    """Keep robot identity explicit without inventing gripper measurements for hands."""
    arms = config.get("arms") if hasattr(config, "get") else getattr(config, "arms", None)
    primary = next(iter(arms.values())) if arms else config
    asset = (
        primary.get("usd_path") if hasattr(primary, "get") else getattr(primary, "usd_path", None)
    )
    if not asset:
        raise ValueError("robot report requires the configured robot USD asset")
    profile = (
        primary.get("name", "panda")
        if hasattr(primary, "get")
        else getattr(primary, "name", "panda")
    )
    return {
        "robot_asset": str(Path(asset).resolve()),
        "robot_profile": profile,
        "final_hand": robot_state["hand_position"],
        "final_finger_mid": robot_state.get("finger_mid_position"),
        "final_hand_quaternion": robot_state["hand_quaternion"],
        "final_robot_state": copy.deepcopy(robot_state),
    }


def publish_eval_layout(slot, directory):
    config = getattr(slot, "config", None)
    layout = getattr(config, "layout", None)
    initial = getattr(slot, "initial_layout", None)
    if layout is not None:
        return layout["layout_id"]
    if initial is None:
        return None
    from ruabench.runner.recording.eval_layout import FILENAME, publish

    if publish(directory / FILENAME, initial, valid=slot.valid and not slot.active):
        return initial["layout_id"]
    return None


def result_at_task_deadline(result):
    """Use the native verdict when the last budgeted sample is already terminal."""
    if result.status == TaskStatus.RUNNING:
        return replace(result, status=TaskStatus.FAILURE, reason="task_step_budget_exhausted")
    return result


def video_reports(slot):
    return {
        view: {
            "path": str(writer.path.relative_to(slot.output)),
            "frames": writer.count,
            "dropped": writer.dropped,
            "error": writer.error,
        }
        for view, writer in slot.recorders.items()
    }


class EpisodeReporter:
    """Own episode archiving, slot finalization, metrics persistence, and report generation."""

    def __init__(self, env):
        self.env = env

    def archive_before_reset(self, slot):
        env = self.env
        if slot.log is None:
            return
        directory = slot.output / "episodes" / slot.episode_id
        directory.mkdir(parents=True, exist_ok=True)
        if slot.active:
            slot.metrics.stop = time.monotonic()
        env._save_metrics(slot, "reset" if slot.active else slot.outcome)
        env._publish_eval_layout(slot, directory)

    def save_reset_sample(self, slot):
        if slot.log is None:
            return
        layout = slot.output / "layout.json"
        if layout.exists():
            directory = slot.output / "episodes" / slot.episode_id
            directory.mkdir(parents=True, exist_ok=True)
            (directory / "layout.json").write_bytes(layout.read_bytes())

    def capture_eval_layout(self, slot):
        env = self.env
        config = slot.config
        layout = getattr(config, "layout", None)
        save = getattr(config, "save_layout", False)
        if not (save or layout is not None):
            return
        from ruabench.runner.recording.eval_layout import (
            LayoutMismatch,
            capture,
            initial_record,
            replay_differences,
            write_differences,
        )

        record = initial_record(slot)
        if layout is None:
            slot.initial_layout = capture(slot, record)
            return
        protocol = getattr(config, "layout_protocol", None)
        if protocol:
            from ruabench.runner.recording.layout_protocol import settled_layout

            layout, slot.layout_protocol = settled_layout(layout, protocol, record, slot.world)
        differences = replay_differences(
            layout,
            record,
            cross_embodiment=bool(protocol and protocol.get("overlay") is not None),
            strict=False,
        )
        if differences:
            write_differences(env.output, differences)
            raise LayoutMismatch(differences, layout_id=layout["layout_id"])

    def info(self):
        import numpy as np

        env = self.env
        physics_hz = env.config.environment.simulation.physics_hz

        return {
            "success": np.asarray(
                [s.result is not None and s.result.status == "success" for s in env.slots],
                dtype=bool,
            ),
            "score": np.asarray(
                [s.result.score if s.result is not None else 0 for s in env.slots],
                dtype=np.int64,
            ),
            "env_id": np.asarray([s.index for s in env.slots], dtype=np.int64),
            "episode_id": [s.episode_id for s in env.slots],
            "seed": np.asarray([s.seed for s in env.slots], dtype=np.int64),
            "reason": [
                s.result.reason if s.result is not None and s.result.reason else s.outcome
                for s in env.slots
            ],
            "metrics": [dict(s.result.metrics) if s.result is not None else {} for s in env.slots],
            "timestamps": {
                "state_sim_time_s": np.asarray(
                    [
                        s.start_step / physics_hz + s.terminal_state["sim_time_s"]
                        if not s.active and "sim_time_s" in s.terminal_state
                        else env.steps / physics_hz
                        for s in env.slots
                    ]
                ),
                "episode_sim_time_s": np.asarray(
                    [
                        s.terminal_state["sim_time_s"]
                        if not s.active and "sim_time_s" in s.terminal_state
                        else (env.steps - s.start_step) / physics_hz
                        for s in env.slots
                    ]
                ),
                "camera_sim_time_s": np.asarray(
                    [
                        s.terminal_frame_time
                        if not s.active and s.terminal_frame_time is not None
                        else env.frame_time
                        for s in env.slots
                    ]
                )
                if env.renderer is not None
                else None,
            },
        }

    def reward(self, success):
        import numpy as np

        env = self.env
        reward = np.asarray(
            [value and not slot.reward_delivered for slot, value in zip(env.slots, success)],
            dtype=np.float32,
        )
        for slot, value in zip(env.slots, success):
            slot.reward_delivered |= bool(value)
        return reward

    def record_model_usage(self, episode_id, **entry):
        """Attach normalized request/session usage to a specific SDK episode."""
        env = self.env
        for slot in env.slots:
            if slot.episode_id == episode_id:
                slot.metrics.ledger.record_usage(**entry)
                env._report_written = False
                return
        raise ValueError("unknown or reset episode_id")

    def new_episode_metrics(self, config):
        kind = self.env._method_kind(config)
        return EpisodeMetrics(
            method_kind=kind,
            track_subtasks=config.run.get("mode") == "realtime" or kind in {"vla", "wam"},
        )

    def method_kind(self, config):
        env = self.env
        return resolve_method_kind(
            config.run.get("evaluation_method_kind"),
            method=config.run.get("evaluation_method"),
            factory=env._policy_factory(),
            controller=env._controller_name(),
        )

    def episode_metrics(self, slot, outcome, instruction_fn=episode_instruction):
        env = self.env
        config = slot.config or env.config
        controller = slot.metrics.controller or env._controller_name()
        if env._policy_router is not None:
            env._policy_router.apply_metrics(env.slots)
        factory = env._policy_factory()
        method = config.run.get("evaluation_method") or (
            factory if isinstance(factory, str) else controller
        )
        record = slot.metrics.record(
            episode_id=slot.episode_id,
            task=trial_task_id(config),
            scene=config.environment.scene.kind,
            seed=slot.seed,
            method=method,
            instruction=instruction_fn(slot.task),
            budget={
                "max_env_steps": config.run.max_env_steps,
                "max_sim_time_s": config.run.max_sim_time_s,
                "mode": config.run.mode,
            },
            execution={
                "time_scale": env._resolve_run_clock(config.run).time_scale,
                "physics_hz": config.environment.simulation.physics_hz,
                "control_hz": config.run.control_hz,
                "camera_hz": config.environment.camera.frequency_hz,
                "max_lag_s": config.run.max_lag_s,
                "max_image_age_s": env._resolve_run_clock(config.run).image_age_budget_s(
                    config.run.max_lag_s, config.run.get("max_image_age_s")
                ),
                **(
                    {
                        "realtime_overrun_grace_s": env._realtime_guard.grace_s,
                        "background_texture": config.environment.rendering.background.texture,
                    }
                    if env._realtime_guard is not None
                    else {}
                ),
                "num_envs": len(env.seeds),
            },
            result=slot.result,
            outcome=outcome,
            valid=slot.valid,
            weights=task_score_weights(slot.task),
            checkpoint=config.run.get("evaluation_checkpoint"),
            infrastructure_error=slot.infrastructure_error,
            observed=time.monotonic(),
        )
        if getattr(slot, "infrastructure_reason", None):
            record["infrastructure_reason"] = slot.infrastructure_reason
        return record

    def save_metrics(self, slot, outcome, summarize):
        env = self.env
        path = slot.output / "episodes" / slot.episode_id / "episode_metrics.json"
        record = env._episode_metrics(slot, outcome)
        if slot.metrics.track_subtasks:
            record.setdefault("timing", {}).update(
                terminal_sim_s=(slot.terminal_state or {}).get("sim_time_s")
                if slot.metrics.stop is not None
                else None,
                success_sim_s=slot.first_success_s if record["native_verdict"] is True else None,
            )
        if slot.metrics.method_kind in {"vla", "wam"}:
            requests = list(slot.metrics.model_requests.values())
            wall = [
                r["model_request_wall_s"] for r in requests if r["model_request_wall_s"] is not None
            ]
            inference = [
                r["model_inference_s"] for r in requests if r["model_inference_s"] is not None
            ]
            request_file = path.with_name("model_requests.json")
            write_json_atomic(request_file, {"episode_id": slot.episode_id, "requests": requests})
            record.setdefault("timing", {}).update(
                model_requests={
                    "file": request_file.name,
                    "requests": len(requests),
                    "timed_requests": len(wall),
                    "server_timed_requests": len(inference),
                },
                model_request_wall_s=summarize(wall),
                model_inference_s=summarize(inference),
            )
        write_json_atomic(path, record)
        return record

    def finish_slot(self, slot, outcome, valid=True):
        env = self.env
        if not slot.active:
            return
        stopped = time.monotonic()
        if (
            getattr(slot.metrics, "track_subtasks", False)
            and slot.result is not None
            and "sim_time_s" in (slot.state or {})
        ):
            slot.metrics.observe_subtasks(
                slot.result, slot.state["sim_time_s"], stopped, task_score_weights(slot.task)
            )
        guard = env._realtime_guard
        if (
            guard is not None
            and guard.enabled
            and slot.metrics.start is not None
            and slot.valid
            and not (slot.infrastructure_error or slot.infrastructure_reason)
            and (
                (valid and outcome in TASK_TERMINALS)
                or (
                    not valid
                    and slot.metrics.method_failure
                    and outcome in {"agent_error", "agent_invalid_action"}
                )
            )
        ):
            # Certified method failures also carry a score, even with valid=False.
            # Once the last slot closes, the end-of-tick timing check skips the batch.
            sim_time_s = env.steps / env.config.environment.simulation.physics_hz
            guard.check_lag(env.clock.lag_s(sim_time_s, now_wall_s=stopped), stopped)
            if env.renderer is not None:
                env.renderer.check_image_age(check_age=True, measure_age=True)
        slot.metrics.stop = stopped
        planner = getattr(slot.motion, "planner", None)
        bridge = env.command_bridge
        if hasattr(bridge, "select"):
            bridge = bridge.select(slot.index)
        path_worker = getattr(getattr(bridge, "path_planner", None), "worker", None)
        # An unpublished pooled request is cancelled locally. Published solves
        # retain the transport receipt even if cancellation discards the action.
        for worker in (planner, getattr(slot, "ik", None), path_worker):
            receipt = getattr(worker, "completion_receipt", None)
            if receipt is not None:
                slot.metrics.plan_receipts += (receipt,)
                worker.completion_receipt = None
        slot.metrics.unconfirmed_plan = (
            getattr(slot.motion, "status", None) == "planning"
            and not hasattr(planner, "completion_receipt")
        ) or (
            getattr(getattr(bridge, "pending", None), "method", None) == "plan_path"
            and not hasattr(path_worker, "completion_receipt")
        )
        if slot.actions is not None:
            slot.actions.cancel()
        elif slot.motion is not None:
            slot.motion.cancel(reason="environment_finished")
        slot.pending = None
        slot.metrics.drained = time.monotonic()
        slot.active, slot.valid, slot.outcome = False, slot.valid and valid, outcome
        if env._manual and env._initialized:
            slot.terminal_proprio = env._slot_proprio(slot)
            if env.renderer is not None:
                slot.terminal_images = {
                    view: env._view_observation(slot, view) for view in env.renderer.view_names
                }
                slot.terminal_frame_time = env.frame_time
        slot.terminal_state = _copy_terminal_state(slot.state)
        if (
            "contact_pairs" in slot.terminal_state
            and "contact_pair_history" not in slot.terminal_state
        ):
            slot.terminal_state.update(slot.world.contact_history())
        # Startup failure has no episode epoch and consumes no episode wall time.
        if env.epoch is None:
            slot.terminal_wall_s = 0.0
        elif env.clock is not None:
            slot.terminal_wall_s = env.clock.elapsed_wall_s()
        else:
            slot.terminal_wall_s = time.monotonic() - env.epoch
        env.event(
            slot,
            type="environment_finished",
            outcome=outcome,
            valid=valid,
            sim_time_s=slot.terminal_state.get("sim_time_s", 0),
        )

    def invalidate_remaining(self, error, *, reason=None):
        env = self.env
        env.infrastructure_error = error
        env.infrastructure_reason = reason
        for slot in env.slots:
            if slot.active:
                slot.valid = False
                slot.infrastructure_error = error
                if reason is not None:
                    slot.infrastructure_reason = reason

    def invalidate_overrun(self, error):
        env = self.env
        env.invalidate_remaining(str(error), reason=error.reason)
        for slot in env.slots:
            if slot.active:
                env.finish_slot(slot, "infrastructure_invalid", False)

    def record_readiness(self):
        from PIL import Image

        from ruabench.env.camera import CameraUtils

        env = self.env
        slot = env.slots[0]
        images = {view: env.renderer.snapshot(0, view) for view in env.renderer.view_names}
        for name, pixels in images.items():
            if not CameraUtils.rgb_has_variation(pixels):
                raise RuntimeError(f"initial {name} observation has no image variation")
            Image.fromarray(pixels[..., :3]).save(env.output / f"first-{name}.png")
        ready = {
            "monotonic_s": time.monotonic(),
            "seed": slot.seed,
            "scene": env.config.environment.scene.kind,
            "sim_time_s": slot.state["sim_time_s"],
            "physics_hz": env.config.environment.simulation.physics_hz,
            "camera_hz": env.config.environment.camera.frequency_hz,
            "entities": {
                entity.entity_id: {
                    "role": entity.role,
                    "asset_id": entity.asset_id,
                    "parameters": dict(entity.parameters),
                }
                for entity in slot.original.entities
            },
        }
        (env.output / "readiness.json").write_text(json.dumps(ready, default=str, indent=2))

    def write_report(
        self,
        started,
        cleanup_errors,
        *,
        task_language=task_language,
        episode_instruction=episode_instruction,
        summarize,
    ):
        """Save measurements and per-environment results after the episode and resource cleanup."""
        env = self.env
        if (
            env.infrastructure_error is None
            and env.renderer is not None
            and not env.renderer.closed
            and env.renderer.pending
        ):
            # Complete the stopped episode's frames before report or reset preparation can
            # leave already-rendered images waiting in the pipe. Keep every frame for recording.
            env.renderer.drain(on_frame=env.record_frame)
            env.sync_render_frame()
        env._report_started_at_s = started
        meter = env.resource_meter
        start_s = float("inf") if env.epoch is None else env.epoch
        end_s = start_s + env.wall_s
        clock = env._resolve_run_clock()
        sim_time_s = env.steps / env.config.environment.simulation.physics_hz
        difficulty = clock.difficulty()
        identity = {"task_id": trial_task_id(env.config)}
        if identity["task_id"] != env.config.task_id:
            identity["entry_id"] = env.config.task_id
        data = {
            "warmup_physics_steps": env.WARMUP_PHYSICS_STEPS,
            "initial_settle_steps": getattr(env, "initial_settle_steps", 0),
            "initial_settle_s": (
                getattr(env, "initial_settle_steps", 0)
                / env.config.environment.simulation.physics_hz
            ),
            "schema": "ruabench.parallel.v2",
            "parallel_renderer": "process",
            "render_gpu_requested": env.render_gpu,
            "split_device_inventory": env.gpu_inventory,
            "device_roles": env.device_roles,
            "parallel_physics_threads_requested": env.physics_threads,
            "parallel_physics_threads_actual": env.actual_physics_threads,
            "torch_threads_actual": getattr(env.session, "torch_threads_actual", None),
            "renderer_pid": env.renderer.pid if env.renderer else None,
            "render_cache_snapshot": env.renderer.cache_snapshot if env.renderer else None,
            "recording_pid": env.video_writer.pid if env.video_writer else None,
            "queue_priority": env.renderer.queue_priority if env.renderer else None,
            "device": env.config.environment.simulation.device,
            "num_envs": len(env.seeds),
            **identity,
            "seeds": env.seeds,
            "valid": env.infrastructure_error is None and all(s.valid for s in env.slots),
            "tensor_device": env.tensor_device,
            "solver_batch_settings": getattr(env, "solver_settings", None),
            "gpu_dynamics_enabled": env.actual_gpu_dynamics,
            "broadphase": env.actual_broadphase,
            "infrastructure_error": env.infrastructure_error,
            "cleanup_errors": cleanup_errors,
            "physics_steps": env.steps,
            "max_env_steps": getattr(env.config.run, "max_env_steps", None),
            "mode": clock.mode,
            "difficulty": difficulty,
            "sim_time_s": sim_time_s,
            "wall_time_s": env.wall_s,
            "rtf": clock.rtf(sim_time_s, env.wall_s),
            "target_rtf": clock.target_rtf,
            "pace_ratio": clock.pace_ratio(sim_time_s, env.wall_s),
            "startup_and_execution_s": time.monotonic() - started,
            "reset_wall_time_s": getattr(env, "reset_wall_s", 0.0),
            "reset_timings_s": env.reset_timings if env.profiled else None,
            "planning_geometry": (
                {
                    "collider_hits": env.planning_geometry_cache.hits,
                    "collider_misses": env.planning_geometry_cache.misses,
                    "mesh_exports": env.planning_geometry_cache.exports,
                    "scenes": [
                        slot.motion.scene.timings
                        for slot in env.slots
                        if slot.motion is not None and slot.motion.scene is not None
                    ],
                }
                if env.profiled and env.planning_geometry_cache is not None
                else None
            ),
            "setup_wall_time_s": env.setup_wall_s,
            "initialization_wall_time_s": getattr(env, "initialization_wall_s", None),
            "physics_hz": env.config.environment.simulation.physics_hz,
            "eval_hz": getattr(
                env.config.environment.simulation,
                "eval_hz",
                env.config.environment.simulation.physics_hz,
            ),
            "eval_decimation": getattr(env, "eval_decimation", 1),
            "effective_eval_hz": env.config.environment.simulation.physics_hz
            / getattr(env, "effective_eval_decimation", 1),
            "control_hz": env.config.run.control_hz,
            "camera_hz": env.config.environment.camera.frequency_hz,
            "camera_views": list(env.renderer.view_names) if env.renderer else [],
            "camera_size": [
                env.config.environment.camera.width,
                env.config.environment.camera.height,
            ],
            "max_lag_s": env.max_lag_s,
            "realtime_timing": (
                env._realtime_guard.report(start_s, end_s)
                if env._realtime_guard is not None and env.epoch is not None
                else None
            ),
            "infrastructure_reason": env.infrastructure_reason,
            "max_lag_budget_s": env.config.run.max_lag_s,
            "image_age_budget_s": clock.image_age_budget_s(
                env.config.run.max_lag_s,
                env.config.run.get("max_image_age_s"),
            ),
            "image_age_over_500ms_count": (
                sum(age > 0.5 for age in env.renderer.image_ages_s)
                if env.renderer is not None
                else 0
            ),
            "image_age_s": (
                summarize(env.renderer.image_ages_s) if env.renderer is not None else {}
            ),
            "max_pending_image_age_s": (
                env.renderer.max_pending_image_age_s if env.renderer is not None else None
            ),
            "profile_timing": env.profiled,
            "agents_pid": None,
            "agent_runtime": None,
            "motion_target_sampling_hz": env.config.environment.simulation.physics_hz,
            "simulation_pid": os.getpid(),
            "environments": [],
        }
        import importlib.metadata

        data["versions"] = {
            name: importlib.metadata.version(name) for name in ("isaacsim", "isaaclab", "torch")
        }
        if env.profiled:
            data.update(
                startup_gc=env.startup_gc,
                timings={k: summarize(v) for k, v in env.timings.items()},
                absolute_clock_error_s=summarize([abs(v) for v in env.timings["lag_s"]]),
                timed_resources=meter.summary(start_s=start_s, end_s=end_s),
                resources=meter.summary(),
            )
            (env.output / "resource_samples.json").write_text(json.dumps(meter.samples))
            (env.output / "clock_samples.json").write_text(
                json.dumps(
                    {
                        "physics_dt_s": 1 / env.config.environment.simulation.physics_hz,
                        "wall_minus_sim_s": env.timings["lag_s"],
                        "physics_steps": env.steps,
                        # Persist existing measurements after cleanup; no extra timed-loop work.
                        # A failed step may leave one trailing sample in an earlier phase.
                        "phase_durations_s": {
                            name: values for name, values in env.timings.items() if name != "lag_s"
                        },
                        "phase_period_steps": {
                            name: round(
                                env.config.environment.simulation.physics_hz
                                / env.config.environment.camera.frequency_hz
                            )
                            if name in {"capture_s", "record_s"}
                            else 1
                            for name in env.timings
                            if name != "lag_s"
                        },
                    }
                )
            )
        for slot in env.slots:
            directory = slot.output / "episodes" / slot.episode_id
            directory.mkdir(parents=True, exist_ok=True)
            layout_id = env._publish_eval_layout(slot, directory)
            report = {
                **({"layout_id": layout_id} if layout_id else {}),
                **(
                    {"eval_layout": "eval_layout.json"}
                    if layout_id and (directory / "eval_layout.json").is_file()
                    else {}
                ),
                **(
                    {"physics_profile": "frozen", "physics_profile_overrides": []}
                    if layout_id
                    else {}
                ),
                **(
                    {"layout_protocol": slot.layout_protocol}
                    if getattr(slot, "layout_protocol", None)
                    else {}
                ),
                "env_id": slot.index,
                "episode_id": slot.episode_id,
                "seed": slot.seed,
                "valid": slot.valid,
                "infrastructure_error": slot.infrastructure_error,
                "infrastructure_reason": getattr(slot, "infrastructure_reason", None),
                "outcome": "infrastructure_invalid" if slot.infrastructure_error else slot.outcome,
                "terminal_outcome": slot.outcome,
                "task_result": asdict(slot.result) if slot.result is not None else None,
                "rejected_replies": 0,
                **(
                    slot.actions.joint_limit_statistics
                    if slot.actions is not None and slot.actions.allow_joint_abs_outside_limits
                    else {}
                ),
                "reply_to_action_s": summarize(slot.delays),
                "observation_age_s": summarize(slot.ages),
                "inference_s": summarize(slot.inference_times),
                **identity,
                "mode": clock.mode,
                "difficulty": difficulty,
                "asset_selection": slot.config.task_groups.get("asset_selection")
                if slot.config
                else None,
                "scene_appearance": slot.world.scene.loader.data.get("appearance"),
                "sim_time_s": slot.terminal_state.get("sim_time_s", 0),
                "rollout_eval_count": getattr(slot, "rollout_eval_count", 0),
                "wall_time_s": slot.terminal_wall_s,
                "videos": env._video_reports(slot),
            }
            record = env._save_metrics(slot, slot.outcome)
            timing = record.get("timing") or {}
            if "model_requests" in timing:
                report["inference_s"] = timing.get("model_request_wall_s")
                report["model_inference_s"] = timing.get("model_inference_s")
            if env._realtime_guard is not None:
                report["final_score"] = record["task_score"]["total"]
            report = write_episode_result(
                slot.output / "result.json",
                slot.task,
                report,
                summary=data if len(env.slots) == 1 else None,
            )
            layout_file = slot.output / "layout.json"
            if layout_file.exists() and not (directory / "layout.json").exists():
                (directory / "layout.json").write_bytes(layout_file.read_bytes())
            if env._closed and env.command_bridge is not None:
                bridge = env.command_bridge
                if hasattr(bridge, "select"):
                    bridge = bridge.select(slot.index)
                if hasattr(bridge, "publish_final_evaluation"):
                    bridge.publish_final_evaluation(slot, record)
            data["environments"].append(report)
        if len(env.slots) == 1:
            slot = env.slots[0]
            episode = data["environments"][0]
            if "eval_layout" in episode:
                filename = episode["eval_layout"]
                source = slot.output / "episodes" / slot.episode_id / filename
                shutil.copy2(source, slot.output / filename)
                shutil.copy2(source, env.output / filename)
                data["eval_layout"] = filename
                data["physics_profile"] = episode["physics_profile"]
                data["physics_profile_overrides"] = episode["physics_profile_overrides"]
            if "layout_protocol" in episode:
                data["layout_protocol"] = episode["layout_protocol"]
            video = episode["videos"].get("external")
            rendering = getattr(env.config.environment, "rendering", None)
            render_phase_s = (
                rendering.get("submission_phase_s")
                if hasattr(rendering, "get")
                else getattr(rendering, "submission_phase_s", None)
            )
            data.update(
                **({"layout_id": episode["layout_id"]} if "layout_id" in episode else {}),
                outcome=episode["outcome"],
                task_result=episode["task_result"],
                seed=slot.seed,
                render_phase_s=render_phase_s,
                simulation_device=data["device"],
                robot_tensor_device=data["tensor_device"],
                video=str(slot.output.relative_to(env.output) / video["path"]) if video else None,
                render_gpu_effective=(
                    env.device_roles["renderer"]["rtx_gpu_index"]
                    if env.renderer is not None and env.renderer.last is not None
                    else None
                ),
            )
            if env._closed:
                env._link_episode_outputs(slot)
        (env.output / "result.json").write_text(json.dumps(data, indent=2))
        env._report_written = True
        return data

    def link_episode_outputs(self, slot):
        env = self.env
        video = slot.output / "video"
        primary = env.renderer._view_alias("wrist") if env.renderer is not None else "wrist"
        for name, source in (
            ("events.jsonl", slot.output / "events.jsonl"),
            ("review.mp4", video / "review.mp4"),
            ("wrist.mp4", video / f"{primary}.mp4"),
            *((path.name, path) for path in sorted(video.glob("wrist_*.mp4"))),
        ):
            target = env.output / name
            if source.is_file() and not target.exists():
                try:
                    os.link(source, target)
                except OSError as error:
                    if error.errno not in {errno.EXDEV, errno.EOPNOTSUPP, errno.EPERM}:
                        raise
                    target.symlink_to(os.path.relpath(source, target.parent))
