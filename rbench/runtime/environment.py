"""Share Isaac physics stepping while independently routing each environment's Agent requests and
expert planning results."""

from __future__ import annotations

import copy
import gc
import json
import math
import multiprocessing as mp
import os
import shutil
import sys
import threading
import time
import traceback
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from uuid import uuid4

from rbench.evaluation.native import TASK_TERMINALS, EpisodeMetrics, task_score, write_json_atomic
from rbench.evaluation.usage import resolve_method_kind
from rbench.experts.sequence import SkillSequence
from rbench.recording.report import write_episode_result
from rbench.recording.writers import EpisodeRecorder
from rbench.runtime import parallel as _parallel_helpers
from rbench.runtime.clock import SimulationClock
from rbench.runtime.config import offline_vla
from rbench.runtime.realtime_guard import RealtimeGuard, RealtimeOverrun
from rbench.runtime.vla import is_policy_finish
from rbench.task.base import TaskResult, TaskStatus, _copy_state_fields
from rbench.task.language import (
    episode_instruction,
    sample_episode_language,
    task_language,
)
from rbench.task.shared.scoring import task_score_weights

VK_ERROR_NOT_PERMITTED_EXT = -1000174001


def _forfeited_expert_metrics(sample):
    """Settle a zero-credit expert abort without losing observed subtask evidence."""
    observed = task_score(sample)
    if not observed["points"]:
        return {}
    # Only observed component checks describe the last physics sample. Legacy
    # aggregate score aliases and task-specific diagnostics are not awarded points.
    metrics = {"score_completion_adjustment": 0}
    for name, value in observed["points"].items():
        metrics[f"before_expert_failure_{name}"] = value
        metrics[f"score_{name}"] = 0
    for prefix, checks in (("subtask_", "checks"), ("current_subtask_", "current_checks")):
        for name, passed in observed[checks].items():
            metrics[prefix + name] = passed
    return metrics


def _local_prim_path(path, namespace):
    """Use the task namespace for the same paths published in local state."""
    if not path:
        return path
    prefix = namespace + "/Static" if path.startswith(namespace + "/Static/") else namespace
    return "/World" + path[len(prefix) :] if path.startswith(prefix + "/") else path


def _state_json(state):
    """Convert numeric arrays only at the episode archive boundary."""

    def encode(value):
        import numpy as np

        if isinstance(value, (np.ndarray, np.generic)):
            return value.tolist()
        return json.JSONEncoder().default(value)

    return json.dumps(state, indent=2, default=encode)


@dataclass(slots=True)
class EnvironmentSlot:
    """Own one environment's lifecycle, requests, motion and recording state."""

    index: int
    seed: int
    task: Any
    world: Any
    original: Any
    output: Path
    log: EpisodeRecorder
    config: Any = None
    offset: tuple[float, float, float] = (0.0, 0.0, 0.0)
    episode_id: str = field(default_factory=lambda: uuid4().hex)
    request_id: int = 0
    in_flight: bool = False
    action_source_stopped: bool = False
    pending: dict | None = None
    active: bool = True
    valid: bool = True
    infrastructure_error: str | None = None
    infrastructure_reason: str | None = None
    outcome: str = "timeout"
    delays: list[float] = field(default_factory=list)
    ages: list[float] = field(default_factory=list)
    inference_times: list[float] = field(default_factory=list)
    rejected: int = 0
    state: dict = field(default_factory=dict)
    world_state: dict = field(default_factory=dict)
    local_contact_pairs: dict[tuple[str, ...] | None, Any] = field(default_factory=dict)
    terminal_state: dict = field(default_factory=dict)
    terminal_wall_s: float = 0.0
    motion: Any = None
    expert: Any = None
    expert_finished: bool = False
    actions: Any = None
    ik: Any = None
    recorders: dict = field(default_factory=dict)
    result: Any = None
    start_step: int = 0
    metrics: EpisodeMetrics = field(default_factory=EpisodeMetrics)
    first_success_s: float | None = None
    reward_delivered: bool = False
    terminal_proprio: dict | None = None
    terminal_images: dict = field(default_factory=dict)
    terminal_frame_time: float | None = None
    initial_layout: dict | None = None


class RBenchEnvironment:
    WARMUP_PHYSICS_STEPS = 20
    GPU_BROADPHASE = "SAP"
    command_bridge = None
    _policy_router = None
    _offline = False
    _offline_vla = False
    _offline_vla_reply_timeout_s = 30.0
    _manual = False
    _initialized = False
    _single_use_run = False
    _iterator = None
    _realtime_guard = None
    infrastructure_reason = None

    _epoch = None
    clock = None

    @property
    def epoch(self):
        clock = self.__dict__.get("clock")
        return clock.epoch if clock is not None else self.__dict__.get("_epoch")

    @epoch.setter
    def epoch(self, value):
        clock = self.__dict__.get("clock")
        if clock is not None:
            clock.epoch = value
        else:
            self._epoch = value

    def __init__(
        self,
        session=None,
        config=None,
        *,
        source_factory=None,
        command_bridge=None,
        action_mode="joint_abs",
        replay=None,
    ):
        if config is None:
            config, session = session, None
        if action_mode not in {
            "joint_abs",
            "joint_delta",
            "ee_abs",
            "ee_delta",
            "hand_abs",
            "hand_delta",
        }:
            raise ValueError("unknown action mode")
        self.action_mode = action_mode
        self._client = session is None
        if command_bridge is not None and self._client:
            raise ValueError("interactive bridge requires an owner-thread session")
        if replay is not None and (
            self._client
            or source_factory is not None
            or command_bridge is not None
            or config.policy.kind != "none"
            or config.run.mode != "offline"
            or config.run.num_envs != 1
        ):
            raise ValueError("replay requires one offline owner environment without a policy")
        self.command_bridge = command_bridge
        self.replay = replay
        self._rpc_lock = threading.Lock()
        if self._client:
            context = mp.get_context("spawn")
            connection, remote = context.Pipe()
            self._connection = _parallel_helpers.SharedReplies(connection)
            self._process = context.Process(
                target=_environment_worker,
                args=(config, action_mode, source_factory, remote),
                name="RBenchEnvironment",
            )
            self._closed = False
            self._process.start()
            remote.close()
            return
        self.session, self.config = session, config
        self._started_at_s = time.monotonic()
        self._report_written = False
        self._initialized = False
        self._closed = False
        self._iterator = None
        self._offline = config.run.mode == "offline"
        self._offline_vla = offline_vla(config.run.mode, source_factory)
        self.clock = self._resolve_run_clock()
        self._manual = False
        self._action_records = {}
        self.seeds = tuple(config.run.seeds)
        self.episode_configs = getattr(config, "environments", ()) or (config,) * len(self.seeds)
        self.frame_time = 0.0
        self.renderer = None
        self.recorded_frame_id = None
        self.video_stream_indices = {}
        self.physics_threads = config.run.parallel_physics_threads
        self.render_gpu = config.environment.rendering.gpu_id
        self.factory = source_factory
        if command_bridge is not None and (
            source_factory is not None
            or not config.environment.camera.enabled
            or len(getattr(command_bridge, "bridges", (command_bridge,))) != len(self.seeds)
        ):
            raise ValueError(
                "interactive runs require RGB, one bridge per environment and no separate policy factory"
            )
        self.expert_enabled = (
            command_bridge is None and source_factory is None and config.policy.kind == "expert"
        )
        self.planner_pool = None
        self.planning_geometry_cache = None
        # Fix the action period at startup instead of resolving configuration every physics step.
        self.control_steps = round(config.environment.simulation.physics_hz / config.run.control_hz)
        self.planner_replicas = min(len(self.seeds), config.run.parallel_planners)
        self.output = Path(config.run.output)
        self.cancelled = set()
        self.stop = threading.Event()
        self.slots = []
        self.agent = None
        self.video_writer = None
        self.dataset_recorder = None
        self.recorded_frame_id = None
        self.frames = self.initial_frames = None
        self._preview_frames = None
        self.startup_gc = None
        self._owns_gc_freeze = False
        self.reset_wall_s = 0.0
        self.reset_timings = []
        self.setup_wall_s = 0.0
        self.gpu_inventory = self.device_roles = None
        self.actual_physics_threads = None
        self.tensor_device = self.actual_gpu_dynamics = self.actual_broadphase = None
        self.tasks = []
        self.steps, self.wall_s = 0, 0.0
        self.infrastructure_error = None
        if config.run.mode == "realtime":
            self._realtime_guard = RealtimeGuard(
                lag_warning_s=config.run.max_lag_s,
                image_warning_s=self.clock.image_age_budget_s(
                    config.run.max_lag_s, config.run.get("max_image_age_s")
                ),
                grace_s=config.run.get("realtime_overrun_grace_s", 0.25),
            )
        self.profiled = bool(config.environment.simulation.profile_timing)
        self.max_lag_s = 0.0
        self.resource_meter = None
        self.timings = (
            {
                k: []
                for k in (
                    "controller_update_s",
                    "physics_s",
                    "snapshot_s",
                    "capture_s",
                    "record_s",
                    "lag_s",
                )
            }
            if self.profiled
            else {}
        )

    def _rpc(self, operation, **arguments):
        with self._rpc_lock:
            return self._exchange(operation, arguments)

    def _exchange(self, operation, arguments):
        if self._closed:
            raise RuntimeError("environment is closed")
        self._connection.send((operation, arguments))
        while not self._connection.poll(0.1):
            if not self._process.is_alive():
                raise RuntimeError(f"simulation worker exited ({self._process.exitcode})")
        reply = self._connection.recv()
        if reply[0] == "error":
            raise RuntimeError(reply[1])
        return reply[1]

    def reset(self, *, seeds=None, env_ids=None):
        if self._client:
            return self._rpc("reset", seeds=seeds, env_ids=env_ids)
        if getattr(self, "infrastructure_error", None):
            raise RuntimeError("environment is invalid; close it before creating a new instance")
        self._reset_mutated = False
        guard = self._realtime_guard
        was_timed = guard is not None and guard.enabled
        if was_timed:
            guard.enabled = False
        try:
            return self._reset(seeds=seeds, env_ids=env_ids)
        except Exception:
            if self._reset_mutated:
                self.invalidate_remaining("reset_failed: " + traceback.format_exc())
                self.stop.set()
            raise
        finally:
            self._reset_mutated = False
            if was_timed:
                guard.enabled = True

    def _reset_selection(self, *, seeds=None, env_ids=None):
        ids = list(range(len(self.seeds))) if env_ids is None else list(env_ids)
        if len(set(ids)) != len(ids) or any(
            type(i) is not int or not 0 <= i < len(self.seeds) for i in ids
        ):
            raise ValueError("env_ids must be unique valid environment indices")
        values = [self.seeds[i] for i in ids] if seeds is None else list(seeds)
        if len(values) != len(ids) or any(type(seed) is not int or seed < 0 for seed in values):
            raise ValueError("one nonnegative integer seed is required per reset environment")
        if getattr(self.config, "layout", None) is not None and any(
            seed != self.seeds[0] for seed in values
        ):
            raise ValueError("reset cannot replace the seed of a frozen evaluation layout")
        if not self._initialized and ids != list(range(len(self.seeds))):
            raise ValueError("first reset must initialize every environment")
        return ids, values

    def _reset(self, *, seeds=None, env_ids=None):
        import numpy as np

        from rbench.task.base import TaskResult

        ids, values = self._reset_selection(seeds=seeds, env_ids=env_ids)
        reset_started = time.monotonic()
        phases = {}
        initialized_before = self._initialized
        had_active = any(slot.active for slot in self.slots)
        continuing = any(slot.active and slot.index not in ids for slot in self.slots)
        reset_epoch = self.epoch
        changed = []
        render_paths = set()
        mask = np.zeros(len(self.seeds), dtype=bool)
        if not self._initialized:
            from dataclasses import replace

            from omegaconf import OmegaConf

            run = OmegaConf.merge(self.config.run, {"seeds": values, "seed": values[0]})
            self.config = replace(self.config, run=run)
            self.seeds = tuple(values)
            self.episode_configs = tuple(
                episode if episode.run.seed == seed else episode.resample(seed)
                for episode, seed in zip(self.episode_configs, values)
            )
            self.config = replace(self.config, environments=self.episode_configs)
            self.output.mkdir(parents=True, exist_ok=True)
            if any(self.output.iterdir()):
                raise ValueError("output directory must be empty")
            self.config.write(self.output / "resolved.yaml")
            self.resource_meter = _parallel_helpers.ResourceMeter() if self.profiled else None
            self._reset_mutated = True
            self._initialize()
        else:
            if self.renderer is not None:
                # Publish terminal frames before synchronous episode sampling.
                # A broken renderer still invalidates reset; sampling errors do not.
                self._reset_mutated = True
                self.renderer.drain(on_frame=self.record_frame)
                self._reset_mutated = False
            # Sample and validate every replacement before changing physical state.
            phase_started = time.monotonic()
            candidates = []
            previous_appearance = {}
            for i, seed in zip(ids, values):
                slot = self.slots[i]
                config = (
                    (slot.config if seed == slot.seed else slot.config.resample(seed))
                    if slot.config is not None
                    else self.config
                )
                task = self._create_task(seed, config)
                spec = task.scene_spec()
                self._verify_eval_scene(config, spec)
                old = tuple(
                    (e.entity_id, e.role, e.asset_id, e.parameters) for e in slot.original.entities
                )
                new = tuple((e.entity_id, e.role, e.asset_id, e.parameters) for e in spec.entities)
                old_robot = next((e for e in slot.original.entities if e.role == "robot"), None)
                new_robot = next((e for e in spec.entities if e.role == "robot"), None)
                if old != new or old_robot != new_robot:
                    changed.append(i)
                appearance = slot.world.appearance
                previous_appearance[i] = (
                    appearance.selection if appearance is not None else None,
                    appearance._render_roots() if appearance is not None else set(),
                )
                candidates.append((slot, task, spec, seed, config))
            phases["sample_s"] = time.monotonic() - phase_started
            self._reset_mutated = True
            for slot, task, spec, seed, config in candidates:
                self._archive_before_reset(slot)
                if slot.config is not None:
                    from omegaconf import OmegaConf

                    slot.world.config.scene = OmegaConf.create(
                        OmegaConf.to_container(config.environment.scene, resolve=True)
                    )
                    slot.world.config.rendering.appearance = OmegaConf.create(
                        OmegaConf.to_container(
                            config.environment.rendering.appearance, resolve=True
                        )
                    )
                slot.config = config
                if slot.actions is not None:
                    for key in slot.actions.chunks:
                        self._action_records.pop(key, None)
                    slot.actions.cancel()
                    slot.actions.error = None
                    slot.actions.reset_limit_statistics()
                if slot.motion is not None:
                    slot.motion.cancel(reason="reset")
            if changed:
                phase_started = time.monotonic()
                render_paths = self._rebuild_worlds(candidates, changed)
                phases["physics_rebuild_s"] = time.monotonic() - phase_started
            phases["planning_scene_s"] = 0.0
            phase_started = time.monotonic()
            for slot, task, spec, seed, config in candidates:
                slot.task, slot.original, slot.seed = task, spec, seed
                slot.episode_id = uuid4().hex
                slot.request_id = 0
                slot.action_source_stopped = False
                slot.in_flight = False
                slot.pending = None
                slot.active, slot.valid, slot.outcome = True, True, "running"
                slot.infrastructure_error = None
                slot.start_step = self.steps
                slot.metrics = self._new_episode_metrics(config)
                slot.first_success_s = None
                slot.reward_delivered = False
                slot.terminal_state = {}
                slot.terminal_proprio = None
                slot.terminal_images = {}
                slot.terminal_frame_time = None
                slot.local_contact_pairs.clear()
                slot.world.reset()
                slot.world.reset_appearance()
                appearance = slot.world.appearance
                selection, roots = previous_appearance[slot.index]
                if slot.index in changed or (
                    appearance is not None and appearance.selection != selection
                ):
                    render_paths.update(roots)
                    if appearance is not None:
                        render_paths.update(appearance._render_roots())
                slot.world.steps = self.steps
                self._reset_task(slot)
            settle_started = time.monotonic()
            self._settle_worlds([slot for slot, *_ in candidates])
            phases["initial_settle_s"] = time.monotonic() - settle_started
            for slot, *_ in candidates:
                self.snapshot_slot(slot)
                self._project_reset_visuals(slot)
                if slot.index in changed:
                    geometry_started = time.monotonic()
                    self._refresh_motion(slot)
                    phases["planning_scene_s"] += time.monotonic() - geometry_started
                if slot.expert is not None:
                    slot.expert = SkillSequence(slot.config.expert, task=slot.task)
                    slot.expert.reset(slot.state)
                    slot.expert_finished = False
            phases["restore_state_s"] = (
                time.monotonic() - phase_started - phases["planning_scene_s"]
            )
        phase_started = time.monotonic()
        if self.renderer is not None:
            self.sim.forward()
            if render_paths:
                export = self.output / "renderer" / f"reset-{uuid4().hex}.usdc"
                self.sim.stage.GetRootLayer().Export(str(export))
                self.renderer.reload(export, render_paths, self._render_paths())
            frame_processors = self.render_frame_processors()
            self.renderer.wait_initial(
                {
                    "poses": self.render_poses(),
                    "reset_visual_paths": [
                        obj.prim_path
                        for i in ids
                        for obj in self.slots[i].world.scene.objects.values()
                    ],
                },
                warmup=bool(render_paths),
                sim_time_s=self.steps / self.config.environment.simulation.physics_hz,
                visuals=self.render_visuals(),
                frame_processors=frame_processors,
                reset_history=True,
            )
            self._mark_visuals_synced()
            for slot in self.slots:
                slot.world.scene.set_defer_visual_usd(True)
            self.sync_render_frame()
        phases["render_refresh_s"] = time.monotonic() - phase_started
        seeds_now = list(self.seeds)
        for i in ids:
            slot = self.slots[i]
            slot.result = TaskResult(TaskStatus.RUNNING)
            seeds_now[i] = slot.seed
            mask[i] = True
            if initialized_before:
                self._capture_eval_layout(slot)
            self._save_reset_sample(slot)
        self.seeds = tuple(seeds_now)
        self._report_written = False
        observation = self.observe()
        ready = time.monotonic()
        duration = ready - reset_started
        # Unselected episodes pause with the simulation. Replacement clocks start below.
        self._exclude_setup_from_active_clocks(duration)
        if self._realtime_guard is not None and not continuing:
            self._realtime_guard.clear_history()
        for i in ids:
            self.slots[i].metrics.start = ready
            self.slots[i].metrics.controller = self._controller_name()
        if self.profiled:
            phases["total_s"] = duration
            phases["changed_worlds"] = len(changed)
            self.reset_timings.append(phases)
        if initialized_before:
            self.reset_wall_s = getattr(self, "reset_wall_s", 0.0) + duration
        else:
            self.initialization_wall_s = duration
        if reset_epoch is not None:
            # Rebase a stopped batch after episode reports and caller idle time.
            # Partial reset of a live batch excludes only its reset transaction.
            self.clock = self._resolve_run_clock()
            self.clock.rebase_after_reset(
                had_active=had_active,
                reset_wall_s=duration,
                sim_time_s=self.steps / self.config.environment.simulation.physics_hz,
            )
        info = self._info()
        info.update(
            reset_mask=mask,
            reset_wall_time_s=duration,
            reset_scope="shared_simulation" if changed else "selected_state",
            reset_pause_env_ids=np.arange(len(self.slots), dtype=np.int64),
        )
        return observation, info

    def _rebuild_worlds(self, candidates, changed):
        from rbench.env.world import IsaacWorld

        was_frozen = getattr(self, "_owns_gc_freeze", False)
        if was_frozen:
            gc.unfreeze()
            self._owns_gc_freeze = False
        specs = [slot.original for slot in self.slots]
        for slot in self.slots:
            slot.world.scene.set_defer_visual_usd(False)
        for slot, task, spec, seed, config in candidates:
            specs[slot.index] = spec
        # Drop old view owners before the SDK rebinds the current topology.
        self.robot_batch = None
        self.body_batches = []
        self.visual_objects = []
        paths = IsaacWorld.rebuild_batch(
            [slot.world for slot in self.slots],
            specs,
            changed,
            shared_sim=self.sim,
            scene=self.interactive_scene,
        )
        self._configure_solver()
        self.robot_batch = self.interactive_scene.articulations["robot"]
        self.visual_objects = [
            obj for slot in self.slots for obj in slot.world.scene.objects.values()
        ]
        self.body_batches = [
            (body, [slot.world.scene.get(name) for slot in self.slots])
            for name, body in self.interactive_scene.rigid_objects.items()
            if all(name in slot.world.scene.objects for slot in self.slots)
        ]
        if was_frozen:
            gc.collect()
            gc.freeze()
            self._owns_gc_freeze = True
        return paths

    def _refresh_motion(self, slot):
        from rbench.motion.curobo import PlanningScene

        directory = slot.output / "episodes" / slot.episode_id
        directory.mkdir(parents=True, exist_ok=True)
        if slot.motion.scene is not None:
            slot.motion.scene = PlanningScene(
                slot.world,
                directory,
                compact_attachment_cover=slot.motion.config.get("compact_attachment_cover", False),
                geometry_cache=self.planning_geometry_cache,
            )
            slot.motion.planner.robot = slot.world.robot.description()
        if slot.ik is not None:
            slot.ik.robot = slot.world.robot.description()

    def _archive_before_reset(self, slot):
        if slot.log is None:
            return
        directory = slot.output / "episodes" / slot.episode_id
        directory.mkdir(parents=True, exist_ok=True)
        final = slot.terminal_state or slot.state
        if "contact_pairs" in final and "contact_pair_history" not in final:
            final = {**final, **slot.world.contact_history()}
        (directory / "final_state.json").write_text(_state_json(final))
        path = directory / "result.json"
        if slot.active:
            slot.metrics.stop = time.monotonic()
        self._save_metrics(slot, "reset" if slot.active else slot.outcome)
        if not path.exists():
            layout_id = self._publish_eval_layout(slot, directory)
            config = slot.config or self.config
            clock = self._resolve_run_clock(config.run)
            write_episode_result(
                path,
                slot.task,
                {
                    "task_id": config.task_id,
                    "episode_id": slot.episode_id,
                    "seed": slot.seed,
                    "outcome": slot.outcome if not slot.active else "reset",
                    "valid": slot.valid,
                    "reset_before_termination": slot.active,
                    **({"layout_id": layout_id} if layout_id else {}),
                    "mode": clock.mode,
                    "difficulty": clock.difficulty(),
                    "task_result": asdict(slot.result) if slot.result is not None else None,
                    "sim_time_s": final.get("sim_time_s", 0),
                    **(
                        slot.actions.joint_limit_statistics
                        if slot.actions is not None and slot.actions.allow_joint_abs_outside_limits
                        else {}
                    ),
                },
            )

    def _save_reset_sample(self, slot):
        if slot.log is None:
            return
        directory = slot.output / "episodes" / slot.episode_id
        directory.mkdir(parents=True, exist_ok=True)
        (directory / "initial_state.json").write_text(_state_json(slot.state))
        (directory / "sample.json").write_text(
            json.dumps(
                {
                    "episode_id": slot.episode_id,
                    "seed": slot.seed,
                    "scene": asdict(slot.original),
                },
                indent=2,
            )
        )
        layout = slot.output / "layout.json"
        if layout.exists():
            (directory / "layout.json").write_bytes(layout.read_bytes())

    def _verify_eval_scene(self, config, spec):
        if getattr(config, "layout", None) is not None:
            from rbench.recording.eval_layout import verify_scene

            verify_scene(config.layout, spec, self.output)

    def _capture_eval_layout(self, slot):
        config = slot.config
        layout = getattr(config, "layout", None)
        save = getattr(config, "save_layout", False) or getattr(config, "save_replay", False)
        if not (save or layout is not None):
            return
        from rbench.recording.eval_layout import (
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
        differences = replay_differences(layout, record)
        if differences:
            write_differences(self.output, differences)
            raise LayoutMismatch(differences, layout_id=layout["layout_id"])

    @staticmethod
    def _publish_eval_layout(slot, directory):
        config = getattr(slot, "config", None)
        layout = getattr(config, "layout", None)
        initial = getattr(slot, "initial_layout", None)
        if getattr(config, "save_replay", False):
            if not slot.valid or slot.active or slot.outcome == "client_aborted":
                return None
            from rbench.recording.eval_layout import FILENAME, write

            path = directory / FILENAME
            if layout is not None:
                path.write_bytes(config.layout_source)
                return layout["layout_id"]
            if initial is not None:
                write(path, initial)
                return initial["layout_id"]
            return None
        if layout is not None:
            return layout["layout_id"]
        if initial is None:
            return None
        from rbench.recording.eval_layout import FILENAME, publish

        if publish(
            directory / FILENAME,
            initial,
            valid=slot.valid and not slot.active,
            outcome=slot.outcome,
            success=slot.result is not None and slot.result.status == TaskStatus.SUCCESS,
        ):
            return initial["layout_id"]
        return None

    def observe(self, *, _transport=False):
        if self._client:
            return self._rpc("observe")
        if not self._initialized:
            raise RuntimeError("reset must precede observation")
        import numpy as np

        if self._offline and self.renderer is not None:
            self.renderer.drain(on_frame=self.record_frame)
            self.sync_render_frame()
        proprio = [
            slot.terminal_proprio
            if not slot.active and slot.terminal_proprio is not None
            else self._robot_observation(slot)
            for slot in self.slots
        ]
        obs = {
            "proprio": {key: np.stack([row[key] for row in proprio]) for key in proprio[0]},
            "instruction": [episode_instruction(slot.task) for slot in self.slots],
            "task_description": [task_language(slot.task).description for slot in self.slots],
            "images": {},
        }
        if self.renderer is not None:
            for view in self.renderer.view_names:
                if _transport:
                    obs["images"][view] = _parallel_helpers._ImageReply(
                        *self.renderer.borrow_batch(view),
                        tuple(
                            (slot.index, slot.terminal_images[view])
                            for slot in self.slots
                            if not slot.active and view in slot.terminal_images
                        ),
                    )
                    continue
                image = self.renderer.snapshot_batch(view)
                for slot in self.slots:
                    if not slot.active and view in slot.terminal_images:
                        for key, value in slot.terminal_images[view].items():
                            image[key][slot.index] = value
                obs["images"][view] = image
        return obs

    def _robot_observation(self, slot):
        import numpy as np

        from rbench.motion.types import Pose

        robot = slot.world.robot
        state = (slot.world_state or slot.state)["robot"]
        base = Pose(**robot.description()["base_pose"])
        pose = Pose(state["hand_position"], state["hand_quaternion"]).relative_to(base)
        observation = {
            "joint_position": np.asarray(robot.arm_positions(), dtype=np.float32),
            "joint_velocity": np.asarray(
                robot.articulation.data.joint_vel[robot.env_index, list(robot.arm_ids)]
                .cpu()
                .tolist(),
                dtype=np.float32,
            ),
            "tcp_pose": np.asarray((*pose.position_m, *pose.orientation_wxyz), dtype=np.float32),
        }
        if robot.supports_gripper_width:
            observation["gripper_width"] = np.asarray([state["finger_gap"]], dtype=np.float32)
        else:
            # Preserve real hand DOFs; angular joints are not a parallel-gripper width.
            # Joint names, order and units are published in robot.description().
            observation["hand_joint_position"] = np.asarray(
                state["hand_joint_pos"], dtype=np.float32
            )
            observation["hand_joint_velocity"] = np.asarray(
                robot.articulation.data.joint_vel[robot.env_index, list(robot.hand_ids)]
                .cpu()
                .tolist(),
                dtype=np.float32,
            )
        return observation

    def _view_observation(self, slot, view):
        import numpy as np

        image = {"rgb": self.renderer.snapshot(slot.index, view)}
        if self.renderer.depth_buffers is not None:
            depth = self.renderer.snapshot_depth(slot.index, view).astype(np.float32, copy=False)
            if depth.ndim == 2:
                depth = depth[..., None]
            valid = np.isfinite(depth) & (depth > 0)
            depth[~valid] = 0
            image.update(depth=depth, depth_valid=valid)
        return image

    def _info(self):
        import numpy as np

        physics_hz = self.config.environment.simulation.physics_hz

        return {
            "success": np.asarray(
                [s.result is not None and s.result.status == "success" for s in self.slots],
                dtype=bool,
            ),
            "score": np.asarray(
                [s.result.score if s.result is not None else 0 for s in self.slots],
                dtype=np.int64,
            ),
            "env_id": np.asarray([s.index for s in self.slots], dtype=np.int64),
            "episode_id": [s.episode_id for s in self.slots],
            "seed": np.asarray([s.seed for s in self.slots], dtype=np.int64),
            "reason": [
                s.result.reason if s.result is not None and s.result.reason else s.outcome
                for s in self.slots
            ],
            "metrics": [dict(s.result.metrics) if s.result is not None else {} for s in self.slots],
            "timestamps": {
                "state_sim_time_s": np.asarray(
                    [
                        s.start_step / physics_hz + s.terminal_state["sim_time_s"]
                        if not s.active and "sim_time_s" in s.terminal_state
                        else self.steps / physics_hz
                        for s in self.slots
                    ]
                ),
                "episode_sim_time_s": np.asarray(
                    [
                        s.terminal_state["sim_time_s"]
                        if not s.active and "sim_time_s" in s.terminal_state
                        else (self.steps - s.start_step) / physics_hz
                        for s in self.slots
                    ]
                ),
                "camera_sim_time_s": np.asarray(
                    [
                        s.terminal_frame_time
                        if not s.active and s.terminal_frame_time is not None
                        else self.frame_time
                        for s in self.slots
                    ]
                )
                if self.renderer is not None
                else None,
            },
        }

    def _reward(self, success):
        import numpy as np

        reward = np.asarray(
            [value and not slot.reward_delivered for slot, value in zip(self.slots, success)],
            dtype=np.float32,
        )
        for slot, value in zip(self.slots, success):
            slot.reward_delivered |= bool(value)
        return reward

    @property
    def action_spec(self):
        if self._client:
            return self._rpc("action_spec")
        if not self._initialized:
            raise RuntimeError("reset must precede action_spec")
        robot = self.slots[0].world.robot
        hand_mode = self.action_mode.startswith("hand")
        if hand_mode and robot.supports_gripper_width:
            raise ValueError("hand action modes require independently controlled hand joints")
        names = tuple(robot.hand_joint_names if hand_mode else robot.joint_names)
        dimension = (
            len(names)
            if self.action_mode.startswith(("joint", "hand"))
            else 7
            if self.action_mode == "ee_abs"
            else 6
        )
        spec = {
            "kind": self.action_mode,
            "shape": (len(self.slots), dimension),
            "joint_names": names,
            "frame": "base",
            "quaternion_order": "wxyz",
            "control_hz": self.config.run.control_hz,
            "gripper_unit": "m",
            "delta_reference": "chunk_start",
        }
        if not robot.supports_gripper_width:
            del spec["gripper_unit"]
            spec.update(
                supports_gripper_width=False,
                arm_joint_names=tuple(robot.joint_names),
                hand_joint_names=tuple(robot.hand_joint_names),
                hand_joint_units="rad",
                hand_joint_limits=tuple(tuple(pair) for pair in robot.hand_joint_limits),
                hand_shape=(len(self.slots), len(robot.hand_joint_names)),
            )
        return spec

    @property
    def observation_spec(self):
        if self._client:
            return self._rpc("observation_spec")

        def describe(value):
            if isinstance(value, dict):
                return {k: describe(v) for k, v in value.items()}
            if isinstance(value, list):
                return {"shape": (len(value),), "dtype": "string"}
            return {"shape": value.shape, "dtype": str(value.dtype)}

        return describe(self.observe())

    def step(self, action):
        import numpy as np

        payload = dict(action) if isinstance(action, dict) else {"values": action}
        values = np.asarray(payload["values"])
        if values.ndim != 2:
            raise ValueError("step values must have shape [N,D]")
        payload["values"] = values[:, None, :]
        if "gripper_width_m" in payload:
            payload["gripper_width_m"] = np.asarray(payload["gripper_width_m"])[:, None, :]
        if "hand_positions_rad" in payload:
            hand = np.asarray(payload["hand_positions_rad"])
            if hand.ndim != 2 or hand.shape[0] != values.shape[0]:
                raise ValueError("step hand positions must have shape [N,H]")
            payload["hand_positions_rad"] = hand[:, None, :]
        return self.chunk_step(payload)

    def chunk_step(self, actions):
        if not self._client:
            raise RuntimeError(
                "chunk_step is a caller-side method; the simulation owner services its command queue"
            )
        return self._rpc("chunk_step", actions=actions)

    def finish(self):
        """End manual action input and return the final step tuple."""
        if not self._client:
            raise RuntimeError("finish is a caller-side method")
        return self._rpc("finish")

    def _finish_manual_actions(self):
        if not self._initialized or not self._manual:
            raise RuntimeError("reset must precede finish")
        for slot in self.slots:
            if slot.active:
                self.stop_action_source(slot)

    def _submit_chunk(self, payload):
        import numpy as np

        from rbench.motion.actions import RobotAction

        if not self._initialized or not self._manual:
            raise RuntimeError("reset must precede manual actions")
        payload = dict(payload) if isinstance(payload, dict) else {"values": payload}
        if set(payload) - {
            "values",
            "gripper_width_m",
            "delta_reference",
            "hand_joint_names",
            "hand_positions_rad",
        }:
            raise ValueError("unknown action fields")
        values = np.asarray(payload["values"], dtype=float)
        if values.ndim != 3 or values.shape[0] != len(self.slots) or values.shape[1] < 1:
            raise ValueError("chunk values must have shape [N,T,D]")
        widths = payload.get("gripper_width_m")
        if widths is not None:
            widths = np.asarray(widths, dtype=float)
            if widths.shape != (*values.shape[:2], 1):
                raise ValueError("gripper widths must have shape [N,T,1]")
        hand = payload.get("hand_positions_rad")
        hand_names = payload.get("hand_joint_names")
        if hand is None and hand_names is not None:
            raise ValueError("hand joint names require hand positions")
        if hand is not None:
            hand = np.asarray(hand, dtype=float)
            if hand.ndim != 3 or hand.shape[:2] != values.shape[:2]:
                raise ValueError("hand positions must have shape [N,T,H]")
            if hand_names is not None and (
                not isinstance(hand_names, (list, tuple))
                or not all(isinstance(name, str) for name in hand_names)
            ):
                raise ValueError("hand joint names must be an ordered list of names")
        chunks = []
        period = 1 / self.config.run.control_hz
        for slot, row in zip(self.slots, values):
            if not slot.active:
                chunks.append(None)
                continue
            if slot.actions is None or not slot.actions.can_accept_chunk:
                raise RuntimeError("action controller unavailable or queue full")
            robot = slot.world.robot
            hand_mode = self.action_mode.startswith("hand")
            if (hand_mode or hand is not None) and robot.supports_gripper_width:
                raise ValueError("hand actions require independently controlled hand joints")
            items = []
            for j, value in enumerate(row):
                action = RobotAction(
                    robot.robot_id,
                    self.action_mode,
                    tuple(value.tolist()),
                    period,
                    tuple(robot.hand_joint_names)
                    if hand_mode
                    else tuple(robot.joint_names)
                    if self.action_mode.startswith("joint")
                    else (),
                    None if widths is None else float(widths[slot.index, j, 0]),
                    hand_joint_names=(
                        tuple(robot.hand_joint_names if hand_names is None else hand_names)
                        if hand is not None
                        else ()
                    ),
                    hand_positions_rad=(
                        tuple(hand[slot.index, j].tolist()) if hand is not None else ()
                    ),
                )
                items.append(action)
            reference = payload.get("delta_reference")
            if self.action_mode.endswith("delta") and len(items) > 1 and reference != "chunk_start":
                raise ValueError("multi-action deltas require delta_reference=chunk_start")
            if len(items) > slot.actions.max_chunk_actions:
                raise ValueError("chunk exceeds action buffer limit")
            chunk = {"actions": items, "delta_reference": reference}
            key = uuid4().hex
            resolved = slot.actions.validate_chunk(chunk, slot.world_state, chunk_id=key)
            chunks.append((key, reference, resolved))
        keys = []
        for slot, chunk in zip(self.slots, chunks):
            key = chunk[0] if chunk is not None else None
            if chunk is not None:
                _, reference, resolved = chunk
                slot.actions._enqueue_chunk(
                    resolved, slot.world_state, chunk_id=key, delta_reference=reference
                )
            keys.append(key)
        return keys, values.shape[1]

    def close(self):
        if self._client:
            if self._closed:
                return
            try:
                if self._process.is_alive():
                    self._rpc("close")
            finally:
                self._closed = True
                self._connection.close()
                self._process.join(timeout=30)
                if self._process.is_alive():
                    self._process.terminate()
                    self._process.join(timeout=10)
        else:
            if self._closed:
                return None
            self.stop.set()
            if self.epoch is not None and not self.wall_s:
                self.wall_s = (
                    self.clock.elapsed_wall_s()
                    if self.clock is not None
                    else time.monotonic() - self.epoch
                )
            errors = self._cleanup()
            if self.epoch is not None and (
                not getattr(self, "_report_written", False)
                or errors
                or getattr(self, "video_writer", None) is not None
            ):
                # A retained run reports before encoder drain; persist final counters after close.
                self._write_report(
                    getattr(
                        self, "_report_started_at_s", getattr(self, "_started_at_s", self.epoch)
                    ),
                    errors,
                )
            self._flush_previews()
            if errors:
                raise RuntimeError("; ".join(errors))
            return None

    def cancel(self, episode_id=None):
        if episode_id is None:
            self.stop.set()
        else:
            self.cancelled.add(episode_id)

    def event(self, slot, **event):
        if getattr(self, "_manual", False) and event["type"] == "action_applied":
            self._action_records.setdefault(event["chunk_id"], []).append(dict(event))
        event.update(episode_id=slot.episode_id, env_id=slot.index, monotonic_s=time.monotonic())
        if not slot.log.emit(event):
            detail = slot.log.error or "event queue full or closed"
            slot.valid = False
            slot.infrastructure_error = f"environment {slot.index} logging failed: {detail}"
            raise RuntimeError(slot.infrastructure_error)

    def validate_devices(self):
        """Use the same visible CUDA/RTX mapping as ordinary session startup."""
        from rbench.env.session import CudaDevices

        requested = {"renderer": self.render_gpu}
        pool = self.config.environment.rendering.get("render_pool", ())
        requested.update((f"renderer_{i}", worker.gpu) for i, worker in enumerate(pool[1:], 1))
        device = self.config.environment.simulation.device
        if device != "cpu":
            requested["physics"] = int(device.split(":")[1])
        motion_device = self.config.environment.robot.motion.device
        if self.expert_enabled or (
            (getattr(self, "factory", None) is not None or self.command_bridge is not None)
            and motion_device
        ):
            requested["planner"] = int(motion_device.split(":")[1])
        if self.device_roles is not None and all(
            role in self.device_roles and self.device_roles[role]["cuda_ordinal"] == ordinal
            for role, ordinal in requested.items()
        ):
            return
        self.gpu_inventory, self.device_roles = CudaDevices.resolve_roles(requested)

    def build(self):
        from isaaclab.sim import SimulationContext
        from omegaconf import OmegaConf

        from rbench.env.camera import CameraManager
        from rbench.env.simulation import SimulationSettings
        from rbench.env.world import IsaacWorld
        from rbench.motion.executor import MotionExecutor

        settings = self.config.environment
        runtime_settings = OmegaConf.create(OmegaConf.to_container(settings, resolve=True))
        self.gpu_physics = settings.simulation.device.startswith("cuda")
        if self.gpu_physics:
            # Surface velocity needs host contact modification; keep DirectGPU off.
            runtime_settings.simulation.device = "cpu"
        self.sim = SimulationContext(
            SimulationSettings.build(
                runtime_settings,
                enable_queries=any(task.scene_spec().rays for task in self.tasks),
                configure_renderer=False,
            )
        )
        if self.gpu_physics:
            physics = self.sim.get_physics_context()
            physics.enable_gpu_dynamics(True)
            # Small batches benefit from CPU collision candidate generation while
            # dynamics retain the requested GPU solver.
            physics.set_broadphase_type(self.GPU_BROADPHASE)
        self.tensor_device = str(self.sim.device)
        for i, (seed, task, config) in enumerate(zip(self.seeds, self.tasks, self.episode_configs)):
            out = self.output / f"env_{i}"
            out.mkdir()
            env = OmegaConf.create(OmegaConf.to_container(config.environment, resolve=True))
            env.simulation.device = runtime_settings.simulation.device
            env.rendering.gpu_id = runtime_settings.rendering.gpu_id
            env.rendering.appearance.seed = seed
            config.write(out / "resolved.yaml")
            env.output_dir = str(out)
            world = self.session.own(IsaacWorld(env))
            original = task.scene_spec()
            self._verify_eval_scene(config, original)
            offset = (0.0, 0.0, 0.0)
            slot = EnvironmentSlot(
                index=i,
                seed=seed,
                task=task,
                world=world,
                original=original,
                offset=offset,
                output=out,
                log=EpisodeRecorder(out / "events.jsonl"),
                metrics=self._new_episode_metrics(config),
                config=config,
            )
            self.slots.append(slot)
        self.interactive_scene = IsaacWorld.build_batch(
            [slot.world for slot in self.slots],
            [slot.original for slot in self.slots],
            shared_sim=self.sim,
        )
        self.robot_batch = self.interactive_scene.articulations["robot"]
        self.visual_objects = [
            obj for slot in self.slots for obj in slot.world.scene.objects.values()
        ]
        self.body_batches = [
            (body, [slot.world.scene.get(name) for slot in self.slots])
            for name, body in self.interactive_scene.rigid_objects.items()
            if all(name in slot.world.scene.objects for slot in self.slots)
        ]
        poses = []
        for slot in self.slots:
            slot.offset = slot.world.offset
            pose = dict(slot.world.scene.loader.data["camera"])
            pose.update(
                position=[a + b for a, b in zip(settings.camera.position_m, slot.offset)],
                orientation=list(settings.camera.orientation_wxyz),
                fovy=settings.camera.vertical_fov_degrees,
            )
            poses.append(pose)
        self.camera = self.session.own(CameraManager(settings.camera))
        self.camera.spawn_batch(poses)
        self.sim.reset()
        from pxr import PhysxSchema

        scene = self.sim.stage.GetPrimAtPath(self.sim.cfg.physics_prim_path)
        self.actual_gpu_dynamics = bool(
            PhysxSchema.PhysxSceneAPI(scene).GetEnableGPUDynamicsAttr().Get()
        )
        import carb.settings

        self.actual_physics_threads = carb.settings.get_settings().get(
            "/persistent/physics/numThreads"
        )
        if self.actual_physics_threads != self.physics_threads:
            raise RuntimeError("requested parallel physics thread count did not activate")
        self.actual_broadphase = str(PhysxSchema.PhysxSceneAPI(scene).GetBroadphaseTypeAttr().Get())
        if self.actual_gpu_dynamics != self.gpu_physics:
            raise RuntimeError("requested physics solver did not activate")
        if self.gpu_physics and self.actual_broadphase != self.GPU_BROADPHASE:
            raise RuntimeError("requested CPU broadphase did not activate with GPU dynamics")
        for shared, objects in self.body_batches:
            if len(shared.root_physx_view.prim_paths) != len(objects) or any(
                not path.startswith(obj.prim_path + "/") and path != obj.prim_path
                for path, obj in zip(shared.root_physx_view.prim_paths, objects)
            ):
                raise RuntimeError("batched body ordering does not match environment routing")
            sensor = objects[0].contact
            if sensor is not None and objects[0].contact_batch_size > 1:
                if list(sensor.body_physx_view.prim_paths) != list(
                    shared.root_physx_view.prim_paths
                ):
                    raise RuntimeError("batched contact ordering does not match rigid bodies")
                if sensor.contact_physx_view.filter_count != len(sensor.cfg.filter_prim_paths_expr):
                    raise RuntimeError("batched contact filter shape does not match named contacts")
        expected_paths = [s.world.robot.prim_path for s in self.slots]
        if list(self.robot_batch.root_physx_view.prim_paths) != expected_paths:
            raise RuntimeError("batched robot ordering does not match environment routing")
        dt = self.sim.get_physics_dt()
        warmup_rng_states = {slot.index: slot.task.rng.getstate() for slot in self.slots}
        for slot in self.slots:
            world = slot.world
            world.robot.initialize(dt)
            world.scene.initialize(dt)
            world.reset()
            self._reset_task(slot)
            slot.motion = MotionExecutor(
                world.robot,
                None,
                None,
                OmegaConf.to_container(settings.robot.motion, resolve=True),
                emit=lambda e, s=slot: self.event(s, **e) if e["type"] != "joint_target" else None,
            )
            self.snapshot_slot(slot)
        # Warm physics kernels before the timed episode, then restore the sampled state.
        for _ in range(self.WARMUP_PHYSICS_STEPS):
            for slot in self.slots:
                slot.world.robot.control(write=False)
            self.interactive_scene.write_data_to_sim()
            self.sim.step(render=False)
            self._update_state(dt)
        for slot in self.slots:
            slot.world.reset()
            slot.task.rng.setstate(warmup_rng_states[slot.index])
            self._reset_task(slot)
        self._settle_worlds(self.slots)
        for slot in self.slots:
            self.snapshot_slot(slot)
            self._project_reset_visuals(slot)
            (slot.output / "initial_state.json").write_text(_state_json(slot.state))
        if settings.camera.enabled:
            self._build_renderer(settings, poses)
            if getattr(self, "collection_readiness", False) and len(self.slots) == 1:
                self._record_readiness()
        for slot in self.slots:
            self._capture_eval_layout(slot)
        if self.expert_enabled:
            self.build_experts()
        elif self.factory is not None or self._manual or self.command_bridge is not None:
            self.build_action_controllers()
        self._configure_solver()

    def _configure_solver(self):
        from rbench.env.simulation import SimulationSettings

        self.solver_settings = SimulationSettings.apply_solver_settings(
            self.sim, self.config.environment
        )

    def build_action_controllers(self):
        from omegaconf import OmegaConf

        settings = self.config.environment
        from rbench.motion.actions import ActionController
        from rbench.motion.curobo import ProcessIK

        for slot in self.slots:
            motion_config = OmegaConf.to_container(settings.robot.motion, resolve=True)
            if (
                slot.ik is None
                and motion_config["device"] is not None
                and (not self._manual or self.action_mode.startswith("ee"))
            ):
                slot.ik = self.session.own(
                    ProcessIK(
                        motion_config,
                        slot.world.robot.description(),
                        slot.output,
                    )
                )
                slot.ik.start(current=slot.world.robot.arm_positions())
            slot.actions = ActionController(
                slot.world.robot,
                slot.motion,
                control_hz=self.config.run.control_hz,
                ik=slot.ik,
                fixed_action_period=self.command_bridge is None,
                # Streamed absolute targets stay continuous despite tracking lag.
                command_start=self.config.policy.kind == "vla",
                allow_joint_abs_outside_limits=(
                    (self.factory is not None or self.command_bridge is not None)
                    and self.config.policy.kind == "vla"
                ),
                emit=lambda event, s=slot: self.event(s, **event),
            )
            if self.resource_meter is not None and slot.ik is not None:
                self.resource_meter.pids.add(slot.ik.process.pid)
        if self.factory is not None and not self._manual:
            metered_envs = tuple(slot.index for slot in self.slots if slot.metrics.ledger.enabled)
            self.agent = _parallel_helpers.AgentProcess(
                len(self.slots), self.factory, metered_envs=metered_envs
            )
            if self.resource_meter is not None:
                self.resource_meter.pids.add(self.agent.pid)

    def _build_renderer(self, settings, poses):
        from rbench.env.camera import RenderProcess

        submission_phase_s = (
            settings.rendering.get("submission_phase_s")
            if self.config.run.mode == "realtime"
            else None
        )
        output = self.output / "renderer"
        output.mkdir()
        self.sim.forward()
        paths = self._render_paths()
        if settings.camera.get("wrist", {}).get("enabled", False):
            for slot, pose in zip(self.slots, poses):
                matches = [
                    path
                    for path in paths
                    if path.startswith(slot.world.robot.prim_path + "/")
                    and path.rsplit("/", 1)[-1] == settings.camera.wrist.parent_frame
                ]
                if len(matches) != 1:
                    raise ValueError(
                        f"Wrist parent link not found: {settings.camera.wrist.parent_frame}"
                    )
                pose["wrist_parent_path"] = matches[0]
            body_poses = self.render_poses()
            self.camera.sync_source_wrist_poses(
                [body_poses[paths.index(pose["wrist_parent_path"])] for pose in poses]
            )
        self.sim.stage.GetRootLayer().Export(str(output / "stage.usda"))
        max_age_s = self._resolve_run_clock().image_age_budget_s(
            self.config.run.max_lag_s,
            self.config.run.get("max_image_age_s"),
        )
        pool = self.config.environment.rendering.get("render_pool", ())
        if pool:
            from rbench.env.render_pool import RenderPool

            bindings = [self.device_roles["renderer"]]
            bindings.extend(self.device_roles[f"renderer_{i}"] for i in range(1, len(pool)))
            self.renderer = self.session.own(
                RenderPool(
                    self.config.environment,
                    output,
                    paths,
                    poses,
                    max_age_s=max_age_s,
                    realtime_guard=self._realtime_guard,
                    workers=[
                        (binding, worker.get("cpus", ())) for binding, worker in zip(bindings, pool)
                    ],
                    submission_phase_s=submission_phase_s,
                )
            )
            if self.resource_meter is not None:
                self.resource_meter.pids.update(self.renderer.worker_pids)
            frame_processors = self.render_frame_processors()
            self.frames = self.renderer.wait_initial(
                self.render_poses(),
                warmup=True,
                visuals=self.render_visuals(),
                frame_processors=frame_processors,
            )
            self._start_render_recording()
            return
        self.renderer = self.session.own(
            RenderProcess(
                self.config.environment,
                output,
                paths,
                poses,
                max_age_s=max_age_s,
                realtime_guard=self._realtime_guard,
                device_binding=self.device_roles["renderer"],
                submission_phase_s=submission_phase_s,
                # A single CUDA planner can still delay dual-view rendering.
                high_priority=(
                    sys.platform == "linux"
                    and self.expert_enabled
                    and self.device_roles["renderer"]["pci_bus_id"].lower()
                    == self.device_roles["planner"]["pci_bus_id"].lower()
                    and (
                        not self.gpu_physics
                        or self.device_roles["renderer"]["pci_bus_id"].lower()
                        != self.device_roles["physics"]["pci_bus_id"].lower()
                    )
                ),
            )
        )
        if self.resource_meter is not None:
            self.resource_meter.pids.add(self.renderer.pid)
        try:
            frame_processors = self.render_frame_processors()
            self.frames = self.renderer.wait_initial(
                self.render_poses(),
                warmup=True,
                visuals=self.render_visuals(),
                frame_processors=frame_processors,
            )
        except (RuntimeError, TimeoutError) as startup_error:
            # Retry only an explicit Vulkan permission denial; retain all other failures.
            priority_file = output / "render-priority.json"
            try:
                priority_receipt = json.loads(priority_file.read_text())
            except (OSError, ValueError):
                raise startup_error
            if (
                self.renderer.queue_priority["requested"] != "high"
                or priority_receipt.get("result") != VK_ERROR_NOT_PERMITTED_EXT
            ):
                raise
            self.renderer.close(abort=True)
            for name in ("worker.log", "result.json", "render-priority.json", "startup-phase.json"):
                source = output / name
                if source.exists():
                    source.rename(output / ("denied-high-" + name))
            self.renderer = self.session.own(
                RenderProcess(
                    self.config.environment,
                    output,
                    paths,
                    poses,
                    max_age_s=max_age_s,
                    device_binding=self.device_roles["renderer"],
                    submission_phase_s=submission_phase_s,
                    high_priority=False,
                )
            )
            if self.resource_meter is not None:
                self.resource_meter.pids.add(self.renderer.pid)
            frame_processors = self.render_frame_processors()
            self.frames = self.renderer.wait_initial(
                self.render_poses(),
                warmup=True,
                visuals=self.render_visuals(),
                frame_processors=frame_processors,
            )
            self.renderer.queue_priority.update(
                requested="high", effective="normal", receipt=priority_receipt
            )
        self._start_render_recording()

    def _start_render_recording(self):
        self._mark_visuals_synced()
        for slot in self.slots:
            slot.world.scene.set_defer_visual_usd(self.renderer is not None)
        self.sync_render_frame()
        self.start_recording()
        if getattr(self.config.run, "record_hdf5", False):
            from rbench.recording.hdf5 import HDF5Recorder

            self.dataset_recorder = self.session.own(HDF5Recorder(self.output, self.config))
            self._capture_dataset_frame()

    def _capture_dataset_frame(self):
        slot = self.slots[0]
        self.dataset_recorder.capture(
            slot.world,
            slot.state,
            self.frame_time,
            self.renderer.snapshot(slot.index),
            self.renderer.snapshot(slot.index, "wrist"),
        )

    def start_recording(self):
        """Reuse the ordinary video writer; finish encoder startup before episode time starts."""
        from rbench.recording.writers import BatchFrameRecorder

        camera = self.config.environment.camera
        self.video_stream_indices = {}
        streams = []
        for view in self.renderer.view_names:
            for slot in self.slots:
                self.video_stream_indices[slot.index, view] = len(streams)
                streams.append({"directory": str(slot.output / "video"), "camera_name": view})
        self.video_writer = self.session.own(
            BatchFrameRecorder(
                self.output / "recording",
                streams,
                fps=camera.frequency_hz,
                size=(camera.width, camera.height),
            )
        )
        if self.resource_meter is not None:
            self.resource_meter.pids.add(self.video_writer.process.pid)
        for slot in self.slots:
            for view in self.renderer.view_names:
                slot.recorders[view] = self.video_writer.statistics[
                    self.video_stream_indices[slot.index, view]
                ]
        if not self.video_writer.submit(
            self.renderer.rgba_frames,
            0.0,
            metadata={index: {} for index in range(len(streams))},
        ):
            raise RuntimeError("initial video frame was rejected")
        self.video_writer.wait_initial(self.stop.wait)
        self.renderer.bind_frame_recorder(self.video_writer)
        self.recorded_frame_id = self.renderer.last["frame_id"]

    def _reset_task(self, slot):
        from rbench.env.scene.objects import SceneObject

        # Restore dynamic roots before task-specific initialization, including same-seed resets.
        for obj in slot.world.scene.objects.values():
            if type(obj) is SceneObject and obj.body is not None:
                obj.set_pose(
                    obj.spec.position,
                    obj.spec.parameters.get("initial_orientation_wxyz", (1, 0, 0, 0)),
                )
        context = SimpleNamespace(
            episode_id=slot.episode_id,
            entity_specs={
                entity.entity_id: (
                    replace(
                        entity,
                        prim_path=_local_prim_path(
                            slot.world.scene.entity_specs[entity.entity_id].prim_path,
                            slot.world.namespace,
                        ),
                    )
                    if entity.entity_id in slot.world.scene.entity_specs
                    else entity
                )
                for entity in slot.original.entities
            },
            set_initial_pose=lambda name, pos, orientation=(1, 0, 0, 0): (
                slot.world.scene.set_initial_pose(
                    name,
                    tuple(a + b for a, b in zip(pos, slot.offset)),
                    orientation,
                )
            ),
            main_camera_path=(
                slot.world.namespace + "/Camera" if slot.world.config.camera.enabled else None
            ),
            main_camera_resolution=(
                slot.world.config.camera.width,
                slot.world.config.camera.height,
            ),
            wrist_camera_path=(
                slot.world.namespace + "/WristCamera"
                if slot.world.config.camera.wrist.enabled
                else None
            ),
            entity_prim_paths={
                name: entity.prim_path for name, entity in slot.world.scene.entity_specs.items()
            },
            get=slot.world.scene.get,
            select=slot.world.scene.select,
            reset_connections=lambda: slot.world.scene.reset_connections(),
            set_state_reader=lambda reader: slot.world.scene.set_state_reader(reader),
        )
        slot.task.reset(context, slot.task.rng)
        sample_episode_language(slot.task, slot.seed)
        from rbench.task.shared.background_clutter import reset_background_clutter

        reset_background_clutter(slot.task, context)
        batch = getattr(self.interactive_scene, "_rbench_rigid_state", None)
        if batch is not None:
            batch.data = type(batch.data)(batch.view, batch.bodies[0].device)
            batch.refresh(0.0)

    @staticmethod
    def _project_reset_visuals(slot):
        commands = getattr(slot.task, "visual_commands_at_reset", None)
        if commands is not None:
            slot.world.apply_devices(commands(slot.state))

    def _update_controls(self, dt):
        """Apply task devices and robot targets before the shared data write."""
        for slot in self.slots:
            if slot.active:
                slot.world.apply_devices(slot.task.update(slot.state, dt))
            slot.world.robot.control(write=False)
            if slot.world.scene.contact_pairs is not None:
                slot.world.scene.contact_pairs.begin_step((self.steps + 1) * dt)

    def _step_physics(self, dt):
        """Advance the shared simulation once for every environment, including N=1."""
        self.interactive_scene.write_data_to_sim()
        self.sim.step(render=False)
        self.steps += 1
        self._update_state(dt)
        for slot in self.slots:
            slot.world.steps = self.steps

    def _settle_worlds(self, slots):
        """Apply the upstream reset settling interval without advancing task time."""
        from rbench.runtime.settling import paused_conveyors, settling_steps

        dt = self.sim.get_physics_dt()
        counts = {
            slot.index: settling_steps(slot.world.config.simulation.initial_settle_s, dt)
            for slot in slots
        }
        for slot in slots:
            slot.world.initial_settle_steps = counts[slot.index]
        longest = max(counts.values(), default=0)
        self.initial_settle_steps = longest
        if not longest:
            return
        saved = {
            slot.index: slot.world.capture_physics()
            for slot in self.slots
            if counts.get(slot.index, 0) == 0
        }
        from contextlib import ExitStack

        def restore_physics():
            if saved:
                for slot in self.slots:
                    if slot.index in saved:
                        slot.world.restore_physics(saved[slot.index])
                self.sim.forward()
                self._update_state(dt, advance_process=False)

        def reset_contact_history():
            for slot in slots:
                if slot.world.scene.contact_pairs is not None:
                    slot.world.scene.contact_pairs.reset_history()

        # Preserve the real contact history and in-flight tool provenance of
        # environments that track indirect robot contact during settling.
        tracking = [
            contacts
            for slot in self.slots
            if (contacts := slot.world.scene.contact_pairs) is not None and contacts.movable_paths
        ]
        quiesce_step = min(40, longest - 85) if longest >= 95 else -1
        with ExitStack() as stack:
            for contacts in tracking:
                stack.enter_context(contacts.paused())
            if tracking:
                stack.callback(reset_contact_history)
                stack.callback(restore_physics)
            with paused_conveyors([slot.world.scene for slot in self.slots]):
                for step in range(1, longest + 1):
                    for slot in self.slots:
                        slot.world.robot.control(write=False)
                    self.interactive_scene.write_data_to_sim()
                    self.sim.step(render=False)
                    self._update_state(dt, advance_process=False)
                    if step == quiesce_step:
                        import torch

                        zero_vel = torch.zeros((1, 6), device=self.sim.device)
                        for slot in slots:
                            for obj in slot.world.scene.objects.values():
                                if obj.body is not None and obj.spec.parameters.get(
                                    "allow_sleep", False
                                ):
                                    fast = getattr(obj.body, "_rbench_fast_cache", None)
                                    if fast is not None:
                                        ri = fast[1][obj.body_index]
                                        vl = fast[0][1][ri]
                                        va = fast[0][2][ri]
                                        lin2 = vl[0] * vl[0] + vl[1] * vl[1] + vl[2] * vl[2]
                                        ang2 = va[0] * va[0] + va[1] * va[1] + va[2] * va[2]
                                        if lin2 < 0.0225 and ang2 < 1.0:
                                            obj.body.write_root_velocity_to_sim(
                                                zero_vel, env_ids=obj.body_env_ids
                                            )
                                    else:
                                        cache = getattr(obj.body, "_rbench_state_cache", None)
                                        if cache is not None:
                                            v = cache[1][obj.body_index]
                                            lin2 = v[0] * v[0] + v[1] * v[1] + v[2] * v[2]
                                            ang2 = v[3] * v[3] + v[4] * v[4] + v[5] * v[5]
                                            if lin2 < 0.0225 and ang2 < 1.0:
                                                obj.body.write_root_velocity_to_sim(
                                                    zero_vel, env_ids=obj.body_env_ids
                                                )
                    for slot in slots:
                        if counts[slot.index] == step and step < longest:
                            saved[slot.index] = slot.world.capture_physics()
        if not tracking:
            restore_physics()
            reset_contact_history()

    def _update_state(self, dt, *, advance_process=True):
        """Update the official scene once per step, then invalidate project read-only row caches."""
        scene = self.interactive_scene
        scene.update(dt)
        batch = getattr(scene, "_rbench_rigid_state", None)
        if batch is not None:
            unbatched = getattr(scene, "_rbench_unbatched_assets", None)
            if unbatched is None:
                batched_ids = {id(b) for b in batch.bodies} | {id(s) for s in batch.sensors}
                unbatched = scene._rbench_unbatched_assets = tuple(
                    asset
                    for collection in (scene.articulations, scene.rigid_objects, scene.sensors)
                    for asset in collection.values()
                    if id(asset) not in batched_ids
                )
            for asset in unbatched:
                asset._rbench_state_cache = None
                asset._rbench_fast_cache = None
                asset._rbench_contact_norms = None
                asset._rbench_contact_np = None
                asset._rbench_link_transforms = None
            batch.refresh(dt)
        else:
            for collection in (scene.articulations, scene.rigid_objects, scene.sensors):
                for asset in collection.values():
                    asset._rbench_state_cache = None
                    asset._rbench_fast_cache = None
                    asset._rbench_contact_norms = None
                    asset._rbench_contact_np = None
                    asset._rbench_link_transforms = None
            if len(scene.rigid_objects) >= 1:
                from rbench.env.scene.objects import RigidStateBatch

                batch = scene._rbench_rigid_state = RigidStateBatch(
                    scene.rigid_objects.values(), scene.sensors.values()
                )
                members = {id(sensor) for sensor in batch.sensors}
                for name, sensor in tuple(scene.sensors.items()):
                    if id(sensor) in members:
                        del scene.sensors[name]
                if batch.sensors:
                    scene.sensors["rigid_state"] = batch
                scene._rbench_unbatched_assets = None
                batch.refresh(dt)
        if advance_process:
            proc_objs = getattr(scene, "_rbench_process_objects", None)
            if proc_objs is None:
                from rbench.env.scene.objects import SceneObject

                proc_objs = scene._rbench_process_objects = tuple(
                    obj
                    for slot in self.slots
                    for obj in slot.world.scene.objects.values()
                    if type(obj).update_process is not SceneObject.update_process
                )
            for obj in proc_objs:
                obj.update_process(dt)

    def snapshot_slot(self, slot, *, include_contact_history=True, evaluate=False):
        if hasattr(slot.world, "get_state_pair"):
            if getattr(slot.world, "_supports_local_only_state", False):
                world_state, local_state = slot.world.get_state_pair(
                    slot.offset,
                    include_contact_history=include_contact_history,
                    local_only=not self.expert_enabled,
                )
            else:
                world_state, local_state = slot.world.get_state_pair(
                    slot.offset, include_contact_history=include_contact_history
                )
            if slot.start_step:
                delta_t = slot.start_step / slot.world.physics_hz
                world_state["sim_time_s"] -= delta_t
                local_state["sim_time_s"] -= delta_t
            if self.expert_enabled:
                slot.world_state = world_state
            else:
                slot.world_state = {
                    "sim_time_s": world_state["sim_time_s"],
                    "robot": world_state["robot"],
                }
            namespace = slot.world.namespace
            self._translate_local_contacts_and_rays(
                local_state, slot.offset, namespace, slot.local_contact_pairs
            )
            slot.state = local_state
        else:
            if include_contact_history:
                state = slot.world.get_state()
            else:
                state = slot.world.get_state(include_contact_history=False)
            if slot.start_step:
                state["sim_time_s"] -= slot.start_step / slot.world.physics_hz
            if self.expert_enabled:
                slot.world_state = {
                    **state,
                    "robot": dict(state["robot"]),
                    "entities": {k: dict(v) for k, v in state["entities"].items()},
                }
                if "rays" in state:
                    slot.world_state["rays"] = {
                        name: dict(ray) for name, ray in state["rays"].items()
                    }
            else:
                slot.world_state = {
                    "sim_time_s": state["sim_time_s"],
                    "robot": dict(state["robot"]),
                }
            slot.state = self._local_state(
                state,
                slot.offset,
                owned=True,
                namespace=slot.world.namespace,
                contact_pair_cache=slot.local_contact_pairs if "contact_pairs" in state else None,
            )
        evaluate_first = evaluate and getattr(slot.task, "evaluate_before_state_fields", False)
        result = slot.task.evaluate(slot.state) if evaluate_first else None
        extra = slot.task.state_fields()
        if extra:
            if extra.keys() & slot.state.keys():
                raise ValueError("task state fields cannot overwrite world fields")
            slot.state.update(extra)
            if self.expert_enabled:
                cached_w_extra = getattr(slot.task, "_cached_world_extra", None)
                if cached_w_extra is not None and cached_w_extra[0] is extra:
                    slot.world_state.update(cached_w_extra[1])
                else:
                    slot.world_state.update(_copy_state_fields(extra))
        if evaluate and not evaluate_first:
            result = slot.task.evaluate(slot.state)
        return result

    def build_experts(self):
        from omegaconf import OmegaConf

        from rbench.motion.curobo import PlannerPool, PlanningGeometryCache, PlanningScene
        from rbench.motion.executor import MotionExecutor

        config = OmegaConf.to_container(self.config.environment.robot.motion, resolve=True)
        renderer_role = (self.device_roles or {}).get("renderer") or {}
        planner_role = (self.device_roles or {}).get("planner") or {}
        render_id = (
            (renderer_role.get("pci_bus_id") or renderer_role.get("cuda_uuid") or "")
            .removeprefix("GPU-")
            .lower()
            if self.config.environment.camera.enabled
            else ""
        )
        planner_id = (
            (planner_role.get("pci_bus_id") or planner_role.get("cuda_uuid") or "")
            .removeprefix("GPU-")
            .lower()
        )
        self._shared_render_planner_gpu = bool(
            not self._offline and render_id and render_id == planner_id
        )
        effective_replicas = 1 if self._shared_render_planner_gpu else self.planner_replicas
        # Shared or retained workers may see a new scene under the realtime clock.
        self.planner_pool = PlannerPool(
            {
                **config,
                "_compact_mesh_cache": self._single_use_run and len(self.slots) == 1,
                "_shared_render_gpu": self._shared_render_planner_gpu,
            },
            replicas=effective_replicas,
            profile=self.profiled,
        )
        cache_dir = config.get("cache_dir")
        self.planning_geometry_cache = PlanningGeometryCache(
            self.output / "planning_geometry",
            persistent_directory=Path(cache_dir) / "planning_geometry" if cache_dir else None,
        )
        for slot in self.slots:
            scene = PlanningScene(
                slot.world,
                slot.output,
                compact_attachment_cover=config.get("compact_attachment_cover", False),
                geometry_cache=self.planning_geometry_cache,
            )
            handle = self.planner_pool.handle(
                slot.index, slot.world.robot.description(), slot.output
            )
            slot.motion = MotionExecutor(
                slot.world.robot,
                handle,
                scene,
                config,
                emit=lambda event, s=slot: self.expert_event(s, event),
            )
            slot.motion._skip_joint_target_event = True
            handle.start(scene(slot.world_state), slot.world.robot.arm_positions())
            actual = handle.metadata["cuda_device_uuid"].removeprefix("GPU-").lower()
            expected = self.device_roles["planner"]["cuda_uuid"].removeprefix("GPU-").lower()
            if actual != expected:
                raise RuntimeError("planner initialized a different physical CUDA device")
            if self.resource_meter is not None:
                self.resource_meter.pids.add(handle.process.pid)
            slot.expert = SkillSequence(slot.config.expert, task=slot.task)
            slot.expert.reset(slot.state)
            slot.expert_finished = False

    def expert_event(self, slot, event):
        if event["type"] == "joint_target":
            return
        if event["type"] == "motion_planned":
            reply = slot.motion.planner.last_reply
            if "planner_returned_s" in reply:
                slot.delays.append(time.monotonic() - reply["planner_returned_s"])
                slot.inference_times.append(
                    reply["planner_returned_s"] - reply["planner_started_s"]
                )
        self.event(slot, **event)

    @staticmethod
    def _advance_expert_motion(slot):
        slot.motion.scene.observe_support_contacts(slot.world_state)
        slot.motion.update(slot.world_state)

    def request_expert(self, slot, now):
        from rbench.motion.types import EEGoal, Pose

        if not slot.active or slot.action_source_stopped:
            return
        self._advance_expert_motion(slot)
        if slot.expert_finished:
            return
        if (
            not getattr(self, "_offline", True)
            and slot.motion.status in ("planning", "executing")
            and not slot.motion.contact_arrived
            and (self.steps & 3) != 0
        ):
            return
        decision = slot.expert.step(slot.state, slot.motion.feedback(slot.world_state))
        if decision.gripper_closing_effort_n is not None:
            slot.motion.set_gripper_closing_effort(decision.gripper_closing_effort_n)
        if decision.action == "cancel":
            slot.motion.cancel(reason=decision.reason)
            self.event(slot, type="motion_cancelled", reason=decision.reason, sim_time_s=now)
        elif decision.action == "submit":
            if decision.gripper_width_m is not None:
                slot.motion.set_gripper(decision.gripper_width_m)
            if decision.goal is not None:
                goal = decision.goal
                if isinstance(goal, EEGoal):
                    goal = replace(
                        goal,
                        pose=Pose(
                            tuple(a + b for a, b in zip(goal.pose.position_m, slot.offset)),
                            goal.pose.orientation_wxyz,
                        ),
                    )
                slot.motion.submit(
                    goal,
                    slot.world_state,
                    contacts=decision.contacts,
                    held=decision.held,
                    **(
                        {"arrival_time_s": decision.arrival_time_s}
                        if decision.arrival_time_s is not None
                        else {}
                    ),
                )
        elif decision.action == "tool":
            entity_id, speed, duration = decision.tool_command
            slot.world.command_tool(entity_id, speed, duration)
            if (recorder := getattr(self, "dataset_recorder", None)) is not None:
                recorder.tool(self.steps, entity_id, speed, duration)
            self.event(
                slot,
                type="tool_command",
                entity_id=entity_id,
                speed_m_s=speed,
                duration_s=duration,
                sim_time_s=now,
            )
        elif decision.action == "finish":
            slot.expert_finished = True
            if decision.reason:
                slot.expert.failure = decision.reason
            elif getattr(slot.task, "run_to_task_terminal", False):
                self.stop_action_source(slot)
        self._check_expert_failure(slot, now)

    def _check_expert_failure(self, slot, now):
        if not getattr(slot, "active", True) or getattr(slot, "action_source_stopped", False):
            return
        if slot.motion.status == "failed" and not slot.expert.failure:
            recover = getattr(slot.expert, "recover_motion_failure", None)
            retry = recover(slot.state, slot.motion.feedback(slot.world_state)) if recover else None
            if retry is not None and retry.action == "cancel":
                cancelled = slot.motion.sequence
                slot.motion.cancel(reason=retry.reason)
                self.event(
                    slot,
                    type="motion_cancelled",
                    command_id=cancelled,
                    reason=retry.reason,
                    sim_time_s=now,
                )
        if slot.expert.failure or slot.motion.status == "failed":
            reason = slot.expert.failure or slot.motion.error
            self.event(slot, type="expert_failed", reason=reason, sim_time_s=now)
            if getattr(slot.task, "run_to_task_terminal", False):
                slot.expert.failure = reason
                slot.expert_finished = True
                self.stop_action_source(slot)
                return

            outcome = "expert_failed"
            previous = (
                getattr(slot, "result", None)
                if getattr(slot.task, "retain_partial_score_on_expert_failure", False)
                else None
            )
            # Ordinary success is final. Tasks that explicitly continue their
            # expert after success retain their existing final-verification rule.
            provisional = getattr(self, "finish_expert_after_success", False)
            if previous is not None and previous.status == TaskStatus.SUCCESS and not provisional:
                outcome = str(previous.status)
            elif getattr(slot.task, "expert_failure_is_task_failure", True):
                metrics = (
                    dict(previous.metrics)
                    if previous is not None
                    else _forfeited_expert_metrics(getattr(slot, "result", None))
                )
                score = previous.score if previous is not None else 0
                if score == 100:
                    # A provisional success must lose completion credit on
                    # expert failure. Retain only explicitly reported partials;
                    # an unstructured 100 has no recoverable partial breakdown.
                    partials = {
                        key: value
                        for key, value in metrics.items()
                        if key.startswith("score_") and key != "score_completion"
                    }
                    if (
                        all(type(value) is int and value >= 0 for value in partials.values())
                        and sum(partials.values()) < 100
                    ):
                        score = sum(partials.values())
                    else:
                        score = 0
                        metrics.update(dict.fromkeys(partials, 0))
                    metrics["score_completion"] = 0
                slot.result = TaskResult(
                    TaskStatus.FAILURE,
                    reason,
                    metrics=metrics,
                    score=score,
                )
            else:
                slot.result = slot.task.evaluate(slot.state)
                if slot.result.status != TaskStatus.RUNNING:
                    outcome = str(slot.result.status)
            self.finish_slot(slot, outcome)

    def render_poses(self):
        poses = []
        for articulation in self.interactive_scene.articulations.values():
            cached_xyzw = getattr(articulation, "_rbench_link_transforms", None)
            if cached_xyzw is not None:
                poses.extend(cached_xyzw[:, :, (0, 1, 2, 6, 3, 4, 5)].cpu().reshape(-1, 7).tolist())
            else:
                poses.extend(articulation.data.body_link_pose_w.cpu().reshape(-1, 7).tolist())
        batch = getattr(self.interactive_scene, "_rbench_rigid_state", None)
        if batch is not None:
            rows = (
                batch.render_poses_list()
                if hasattr(batch, "render_poses_list")
                else batch.data.root_link_pose_w.cpu().tolist()
            )
            for indices in batch.indices:
                poses.extend(rows[index] for index in indices)
        else:
            for body in self.interactive_scene.rigid_objects.values():
                poses.extend(body.data.root_link_pose_w.cpu().tolist())
        return (
            [poses[index] for index in self.render_indices]
            if self.render_indices is not None
            else poses
        )

    def _render_paths(self):
        from pxr import Usd, UsdPhysics

        paths = []
        for articulation in self.interactive_scene.articulations.values():
            for root in articulation.root_physx_view.prim_paths:
                bodies = {
                    prim.GetName(): str(prim.GetPath())
                    for prim in Usd.PrimRange(self.sim.stage.GetPrimAtPath(root))
                    if prim.HasAPI(UsdPhysics.RigidBodyAPI)
                }
                paths.extend(bodies[name] for name in articulation.body_names)
        for body in self.interactive_scene.rigid_objects.values():
            paths.extend(body.root_physx_view.prim_paths)
        seen, indices = set(), []
        for index, path in enumerate(paths):
            if path not in seen:
                seen.add(path)
                indices.append(index)
        self.render_indices = indices if len(indices) != len(paths) else None
        return [paths[index] for index in indices]

    def render_frame_processors(self):
        """Freeze task display state with each submitted render snapshot."""
        snapshots = []
        for slot in self.slots:
            processors = getattr(slot.task, "frame_processors", ())
            if processors:
                capture_visuals = getattr(slot.task, "visual_commands_at_capture", None)
                if capture_visuals is not None:
                    slot.world.apply_devices(capture_visuals(slot.state))
                snapshots.extend(processor.snapshot() for processor in processors)
        return snapshots

    @staticmethod
    def _emit_visual_entries(visuals, prim_path, part, payload):
        material_keys = ("material_mode", "texture_path", "material_filters")
        if "material_mode" in payload and any(k not in (*material_keys, "color") for k in payload):
            mat_payload = {k: payload[k] for k in (*material_keys, "color") if k in payload}
            rest_payload = {k: v for k, v in payload.items() if k not in material_keys}
            visuals.append((prim_path, part, mat_payload))
            if rest_payload:
                visuals.append((prim_path, part, rest_payload))
        elif payload:
            visuals.append((prim_path, part, payload))

    def _mark_visuals_synced(self):
        if (
            self.renderer is None
            or not getattr(self.renderer, "supports_incremental_visuals", lambda: False)()
        ):
            return
        obj_revs = {}
        part_revs_out = {}
        for obj in self.visual_objects:
            rev = getattr(obj, "_visual_revision", 0)
            obj_revs[obj.prim_path] = (id(obj._visual_stage), rev)
            part_revs = getattr(obj, "_part_visual_revisions", {})
            for part in obj.visual_state:
                part_revs_out[(obj.prim_path, part)] = part_revs.get(part, rev)
        self.renderer.record_visual_revisions(obj_revs, part_revs_out)

    def _collect_render_visuals(self, *, incremental=False):
        if (
            not incremental
            or not getattr(self.renderer, "supports_incremental_visuals", lambda: False)()
        ):
            return self.render_visuals(), None
        visuals = []
        pending_obj_revs = {}
        pending_part_revs = {}
        submitted_obj = self.renderer._submitted_obj_revs
        submitted_part = self.renderer._submitted_visual_revs
        for obj in self.visual_objects:
            stage_token = (id(obj._visual_stage), getattr(obj, "_visual_revision", 0))
            if submitted_obj.get(obj.prim_path) == stage_token:
                continue
            pending_obj_revs[obj.prim_path] = stage_token
            part_revs = getattr(obj, "_part_visual_revisions", {})
            field_revs_by_part = getattr(obj, "_part_field_revisions", {})
            visual_inputs = getattr(obj, "visual_inputs", {})
            for part, values in obj.visual_state.items():
                key = (obj.prim_path, part)
                cur_rev = part_revs.get(part, stage_token[1])
                prev_rev = submitted_part.get(key)
                if prev_rev == cur_rev:
                    continue
                pending_part_revs[key] = cur_rev
                if prev_rev is None:
                    payload = {k: v for k, v in values.items() if k != "mesh_color_count"}
                    colors = visual_inputs.get((part, "mesh_colors"))
                    if colors is not None:
                        payload["mesh_colors"] = colors
                else:
                    frevs = field_revs_by_part.get(part)
                    if not frevs:
                        payload = {k: v for k, v in values.items() if k != "mesh_color_count"}
                    else:
                        payload = {
                            k: values[k]
                            for k, r in frevs.items()
                            if r > prev_rev and k != "mesh_colors" and k in values
                        }
                        if frevs.get("mesh_colors", 0) > prev_rev:
                            colors = visual_inputs.get((part, "mesh_colors"))
                            if colors is not None:
                                payload["mesh_colors"] = colors
                self._emit_visual_entries(visuals, obj.prim_path, part, payload)
        return visuals, (pending_obj_revs, pending_part_revs)

    def render_visuals(self):
        visuals = []
        for obj in self.visual_objects:
            for part, values in obj.visual_state.items():
                payload = {key: value for key, value in values.items() if key != "mesh_color_count"}
                colors = getattr(obj, "visual_inputs", {}).get((part, "mesh_colors"))
                if colors is not None:
                    payload["mesh_colors"] = colors
                self._emit_visual_entries(visuals, obj.prim_path, part, payload)
        return visuals

    def sync_render_frame(self):
        frame = self.renderer.last
        if frame is not None:
            self.frames = self.renderer.frame
            self.frame_time = frame["sim_time_s"]
            self.camera.capture_started_s = frame["snapshot_s"]
            self.camera.capture_finished_s = frame["finished_s"]
            self.record_frame(frame)

    def record_frame(self, frame):
        if not any(slot.recorders for slot in self.slots):
            return
        if self.epoch is None or self.recorded_frame_id == frame["frame_id"]:
            return
        metadata = {}
        for slot in self.slots:
            terminal_time = (
                slot.start_step / self.config.environment.simulation.physics_hz
                + slot.terminal_state.get("sim_time_s", 0)
            )
            if not slot.active and frame["sim_time_s"] > terminal_time:
                continue
            for view in slot.recorders:
                index = self.video_stream_indices[slot.index, view]
                metadata[index] = {
                    "frame_id": frame["frame_id"],
                    "env_id": slot.index,
                    "episode_id": slot.episode_id,
                    "pose": frame["cameras"][view]["poses"][slot.index],
                }
        if metadata and not self.video_writer.submit(
            self.renderer.rgba_frames, frame["sim_time_s"], metadata=metadata
        ):
            raise RuntimeError(self.video_writer.error or "video recording queue full")
        self.recorded_frame_id = frame["frame_id"]

    def stop_action_source(self, slot):
        """Hold the current pose and grip while physics and judging continue."""
        if getattr(slot, "action_source_stopped", False):
            return
        slot.action_source_stopped = True
        recorder = getattr(self, "dataset_recorder", None)
        if recorder is not None and recorder.save_replay:
            recorder.action_source_stopped_step = self.steps
        slot.in_flight = False
        slot.pending = None
        if slot.actions is not None:
            slot.actions.cancel(preserve_grip=True)
        elif slot.motion is not None:
            slot.motion.cancel(reason="action_source_stopped")

    def request(self, slot, now):
        if self.expert_enabled:
            return
        if self.agent is None:
            return
        if (
            getattr(slot, "action_source_stopped", False)
            or slot.in_flight
            or slot.pending
            or not slot.active
            or not self.visual_observation_ready()
            or (
                not slot.actions.ready_for_observation
                if slot.actions and (slot.actions.started or slot.actions.chunks)
                else slot.motion.status not in {"idle", "succeeded", "cancelled"}
            )
        ):
            return
        completed = slot.actions.completed_sim_time_s if slot.actions else None
        if completed is not None:
            episode_start = slot.start_step / self.config.environment.simulation.physics_hz
            if self.frame_time < episode_start + completed and self._offline_vla:
                # Publish the image already submitted at the end of this chunk
                # before sampling the state for the next one.
                self.renderer.drain(on_frame=self.record_frame)
                self.sync_render_frame()
            if self.frame_time < episode_start + completed:
                return
        request = self.policy_observation(slot, now)
        if self.agent.publish(request):
            slot.metrics.outstanding = slot.request_id
            slot.in_flight = True
            self.event(
                slot,
                type="inference_requested",
                request_id=slot.request_id,
                sim_time_s=now,
                captured_sim_time_s=self.frame_time,
                capture_started_s=self.camera.capture_started_s,
                capture_finished_s=self.camera.capture_finished_s,
            )

    def policy_observation(self, slot, now):
        """Capture public RGB-D and robot feedback for policy and interactive clients."""
        request = {
            "instruction": episode_instruction(slot.task),
            "task_description": task_language(slot.task).description,
            "robot_state": copy.deepcopy(slot.state["robot"]),
            "control_hz": self.config.run.control_hz,
            "env_step": self.steps - slot.start_step,
            "env_id": slot.index,
            "episode_id": slot.episode_id,
            "request_id": slot.request_id,
            "robot_id": slot.world.robot.robot_id,
            "positions": list(slot.world.robot.arm_positions()),
            "joint_names": list(slot.world.robot.joint_names),
            "sim_time_s": now,
            "captured_sim_time_s": self.frame_time,
            "observed_s": time.monotonic(),
            "frame_capture_started_s": self.camera.capture_started_s,
            "frame": self.renderer.snapshot(slot.index),
        }
        if self.renderer.wrist_frame is not None:
            request["wrist_frame"] = self.renderer.snapshot(slot.index, "wrist")
            request["cameras"] = {
                name: {
                    "frame_id": self.renderer.last["frame_id"],
                    "sim_time_s": self.frame_time,
                    "pose": metadata["poses"][slot.index],
                }
                for name, metadata in self.renderer.last["cameras"].items()
            }
        if self.renderer.depth_buffers is not None:
            request["depth_frame"] = self.renderer.snapshot_depth(slot.index)
            if self.renderer.wrist_frame is not None:
                request["wrist_depth_frame"] = self.renderer.snapshot_depth(slot.index, "wrist")
            request["depth_units"] = "m"
        return request

    def apply_action(self, slot, payload):
        """Route one accepted reply to its environment's existing action or trajectory executor."""
        from rbench.motion.types import GripperGoal, JointTrajectory

        payload = dict(payload)
        if "actions" in payload:
            slot.actions.accept_chunk(
                payload,
                slot.world_state,
                chunk_id=f"{slot.episode_id}:{slot.request_id}",
            )
            return None, None
        if slot.actions and slot.actions.chunks:
            raise ValueError("cannot mix a trajectory with active action chunks")
        gripper = payload.pop("gripper_width_m", None)
        if gripper is not None:
            GripperGoal(slot.world.robot.robot_id, gripper)
            if gripper > slot.world.robot.gripper_max_width_m:
                raise ValueError("gripper exceeds native limit")
        trajectory = JointTrajectory(**payload)
        slot.motion.activate_trajectory(trajectory, slot.state)
        if gripper is not None:
            slot.world.robot.set_gripper(gripper)
        return trajectory, gripper

    def record_model_usage(self, episode_id, **entry):
        """Attach normalized request/session usage to a specific SDK episode."""
        if self._client:
            return self._rpc("record_model_usage", episode_id=episode_id, **entry)
        for slot in self.slots:
            if slot.episode_id == episode_id:
                slot.metrics.ledger.record_usage(**entry)
                self._report_written = False
                return
        raise ValueError("unknown or reset episode_id")

    def _new_episode_metrics(self, config):
        return EpisodeMetrics(method_kind=self._method_kind(config))

    def _method_kind(self, config):
        return resolve_method_kind(
            config.run.get("evaluation_method_kind"),
            method=config.run.get("evaluation_method"),
            factory=self._policy_factory(),
            controller=self._controller_name(),
        )

    def _policy_factory(self):
        return self._policy_router.factory if self._policy_router is not None else self.factory

    def _controller_name(self):
        if self._policy_router is not None:
            return "policy"
        if self.command_bridge is not None:
            return "interactive"
        if self.expert_enabled:
            return "expert"
        if self._manual:
            return "sdk"
        return "policy" if self.factory is not None else "none"

    def _episode_metrics(self, slot, outcome):
        config = slot.config or self.config
        controller = slot.metrics.controller or self._controller_name()
        if self._policy_router is not None:
            self._policy_router.apply_metrics(self.slots)
        factory = self._policy_factory()
        method = config.run.get("evaluation_method") or (
            factory if isinstance(factory, str) else controller
        )
        record = slot.metrics.record(
            episode_id=slot.episode_id,
            task=config.task_id,
            scene=config.environment.scene.kind,
            seed=slot.seed,
            method=method,
            controller=controller,
            instruction=episode_instruction(slot.task),
            budget={
                "max_env_steps": config.run.max_env_steps,
                "max_sim_time_s": config.run.max_sim_time_s,
                "mode": config.run.mode,
            },
            execution={
                "physics_hz": config.environment.simulation.physics_hz,
                "control_hz": config.run.control_hz,
                "camera_hz": config.environment.camera.frequency_hz,
                "max_lag_s": config.run.max_lag_s,
                "max_image_age_s": self._resolve_run_clock(config.run).image_age_budget_s(
                    config.run.max_lag_s, config.run.get("max_image_age_s")
                ),
                **(
                    {
                        "realtime_overrun_grace_s": self._realtime_guard.grace_s,
                        "background_texture": config.environment.rendering.background.texture,
                    }
                    if self._realtime_guard is not None
                    else {}
                ),
                "num_envs": len(self.seeds),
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

    def _save_metrics(self, slot, outcome):
        path = slot.output / "episodes" / slot.episode_id / "episode_metrics.json"
        record = self._episode_metrics(slot, outcome)
        write_json_atomic(path, record)
        return record

    def finish_slot(self, slot, outcome, valid=True):
        if not slot.active:
            return
        stopped = time.monotonic()
        guard = self._realtime_guard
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
            sim_time_s = self.steps / self.config.environment.simulation.physics_hz
            guard.check_lag(self.clock.lag_s(sim_time_s, now_wall_s=stopped), stopped)
            if self.renderer is not None:
                self.renderer.check_image_age(check_age=True, measure_age=True)
        slot.metrics.stop = stopped
        planner = getattr(slot.motion, "planner", None)
        bridge = self.command_bridge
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
        if self._manual and self._initialized:
            slot.terminal_proprio = self._robot_observation(slot)
            if self.renderer is not None:
                slot.terminal_images = {
                    view: self._view_observation(slot, view) for view in self.renderer.view_names
                }
                slot.terminal_frame_time = self.frame_time
        slot.terminal_state = copy.deepcopy(slot.state)
        if (
            "contact_pairs" in slot.terminal_state
            and "contact_pair_history" not in slot.terminal_state
        ):
            slot.terminal_state.update(slot.world.contact_history())
        # Startup failure has no episode epoch and consumes no episode wall time.
        slot.terminal_wall_s = (
            self.clock.elapsed_wall_s()
            if self.clock is not None and self.epoch is not None
            else time.monotonic() - self.epoch
            if self.epoch is not None
            else 0.0
        )
        self.event(
            slot,
            type="environment_finished",
            outcome=outcome,
            valid=valid,
            sim_time_s=slot.terminal_state.get("sim_time_s", 0),
        )

    def invalidate_remaining(self, error, *, reason=None):
        self.infrastructure_error = error
        self.infrastructure_reason = reason
        for slot in self.slots:
            if slot.active:
                slot.valid = False
                slot.infrastructure_error = error
                if reason is not None:
                    slot.infrastructure_reason = reason

    def _invalidate_overrun(self, error):
        self.invalidate_remaining(str(error), reason=error.reason)
        for slot in self.slots:
            if slot.active:
                self.finish_slot(slot, "infrastructure_invalid", False)

    def visual_observation_ready(self):
        guard = self._realtime_guard
        return (
            guard is None
            or self.renderer is None
            or guard.image_ready(self.renderer.last, time.monotonic())
        )

    def receive(self):
        video_writer = getattr(self, "video_writer", None)
        on_control_tick = (
            self.renderer is not None or video_writer is not None
        ) and self.steps % self.control_steps == 0
        if video_writer is not None and (self._offline or on_control_tick):
            video_writer.poll()
        if self.renderer is not None:
            if self._offline:
                self.renderer.poll(check_age=False, on_frame=self.record_frame)
                self.sync_render_frame()
            elif self.renderer.pending or on_control_tick:
                if on_control_tick or (
                    self.renderer.pending
                    and (time.monotonic() - next(iter(self.renderer.pending.values()))) >= 0.016
                ):
                    prev_received = self.renderer.received
                    self.renderer.poll(on_frame=self.record_frame)
                    if self.renderer.received != prev_received:
                        self.sync_render_frame()
        if self.command_bridge is not None:
            if self._policy_router is not None:
                self._policy_router.apply_metrics(self.slots)
            self.command_bridge.service(self)
            return
        if self.expert_enabled and self.planner_pool is not None:
            can_dispatch = True
            max_active = None
            if getattr(self, "_shared_render_planner_gpu", False) and self.renderer is not None:
                max_active = 1
                now_s = time.monotonic()
                pending = self.renderer.pending
                last_done_s = getattr(self.planner_pool, "_last_completed_s", 0.0)
                cooldown_ok = (now_s - last_done_s) >= 0.155
                # Serialize shared-GPU planner execution to 1 active solve at a time and require an
                # empty render queue before dispatching so in-flight frames always drain to 0 backlog.
                can_dispatch = cooldown_ok and len(pending) == 0
            for index, error in self.planner_pool.service(
                release=True, can_dispatch=can_dispatch, max_active=max_active
            ):
                slot = self.slots[index]
                if slot.active:
                    self.event(slot, type="planner_error", error=error)
                    self.finish_slot(slot, "agent_error", False)
            return
        if self.agent is None:
            return
        for reply in self.agent.poll():
            if reply["type"] == "worker_error":
                raise RuntimeError(reply["error"])
            i = reply.get("env_id")
            if type(i) is not int or not 0 <= i < len(self.slots):
                continue
            slot = self.slots[i]
            if reply["episode_id"] == slot.episode_id:
                slot.metrics.policy_returned(reply)
            if (
                not slot.active
                or reply["episode_id"] != slot.episode_id
                or reply["request_id"] != slot.request_id
                or not slot.in_flight
            ):
                slot.rejected += 1
                continue
            slot.in_flight = False
            slot.inference_times.append(reply["returned_s"] - reply["inference_started_s"])
            if reply["type"] == "error":
                if reply.get("error_kind") == "initialization":
                    slot.infrastructure_error = f"policy initialization: {reply['error']}"
                    self.finish_slot(slot, "infrastructure_invalid", False)
                else:
                    slot.metrics.method_failure = True
                    self.finish_slot(slot, "agent_error", False)
                self.event(slot, **reply)
            elif is_policy_finish(reply.get("trajectory")):
                self.stop_action_source(slot)
                self.event(slot, type="policy_finished", request_id=slot.request_id)
            else:
                slot.pending = reply
                self.event(
                    slot,
                    type="inference_returned",
                    request_id=slot.request_id,
                    sim_time_s=slot.state["sim_time_s"],
                    returned_s=reply["returned_s"],
                    inference_started_s=reply["inference_started_s"],
                )

    def _handle_action_error(self, slot):
        if self.command_bridge is None or not self.command_bridge.recover_action_error(self, slot):
            slot.metrics.method_failure = True
            self.finish_slot(slot, "agent_invalid_action", False)

    def _wait_offline_inputs(self):
        planning_started = {}
        reply_deadline = (
            time.monotonic() + self._offline_vla_reply_timeout_s
            if getattr(self, "_offline_vla", False)
            else None
        )

        def end_pause(slot, key):
            started, event = planning_started.pop(key)
            self.event(
                slot,
                type="planning_pause_ended",
                **event,
                wall_time_s=time.monotonic() - started,
                motion_status=slot.motion.status,
                stopped=self.stop.is_set(),
            )

        try:
            while not self.stop.is_set():
                waiting = False
                self.receive()
                if self.planner_pool is not None:
                    for index, error in self.planner_pool.service(release=True):
                        self.finish_slot(self.slots[index], "agent_error", False)
                        raise RuntimeError(error)
                for slot in self.slots:
                    if not slot.active:
                        continue
                    motion = slot.motion
                    if motion.status == "planning":
                        key = (slot.index, motion.sequence)
                        if key not in planning_started:
                            wall_budget = float(
                                os.environ.get(
                                    "RBENCH_OFFLINE_PLANNING_TIMEOUT_S",
                                    motion.config["goal_timeout_s"],
                                )
                            )
                            if not math.isfinite(wall_budget) or wall_budget <= 0:
                                raise ValueError(
                                    "offline planning wall timeout must be positive and finite"
                                )
                            event = {
                                "command_id": motion.sequence,
                                "sim_time_s": slot.world_state["sim_time_s"],
                                "planning_wall_timeout_s": wall_budget,
                                "motion_sim_timeout_s": motion.config["goal_timeout_s"],
                            }
                            planning_started[key] = (time.monotonic(), event)
                            self.event(slot, type="planning_pause_started", **event)
                        started, event = planning_started[key]
                        if time.monotonic() - started >= event["planning_wall_timeout_s"]:
                            raise TimeoutError("offline planning wall-clock timeout")
                        motion.update(slot.world_state)
                        if motion.status != "planning":
                            end_pause(slot, key)
                        waiting |= motion.status == "planning"
                    actions = slot.actions
                    if actions is not None and actions.chunks:
                        actions.update(
                            slot.world_state, control_boundary=self.steps % self.control_steps == 0
                        )
                        if actions.error:
                            self._handle_action_error(slot)
                            if not slot.active:
                                continue
                        waiting |= actions.active is None and actions.pending is not None
                    executing = motion.status in {"executing", "gripping"}
                    if reply_deadline is not None and slot.in_flight and not slot.pending:
                        if time.monotonic() >= reply_deadline:
                            raise TimeoutError("offline VLA inference wall-clock timeout")
                        waiting = True
                    else:
                        waiting |= slot.in_flight and not executing and not slot.pending
                if self.command_bridge is not None:
                    waiting |= self.command_bridge.waiting_for_input(self)
                if not waiting:
                    return
                self.stop.wait(0.001)
        finally:
            for key in list(planning_started):
                end_pause(self.slots[key[0]], key)

    def _wait_for_control(self, deadline):
        """Keep receiving images while waiting, without advancing physics or releasing plans."""
        while not self.stop.is_set():
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return
            if self.renderer is None:
                self.stop.wait(remaining)
                return
            wait = getattr(self.renderer, "wait_for_frame", None)
            if wait is None:
                wait = self.renderer.connection.poll
            if wait(remaining):
                self.renderer.poll(on_frame=self.record_frame)
                self.sync_render_frame()

    @staticmethod
    def _result_at_task_deadline(result):
        """Use the native verdict when the last budgeted sample is already terminal."""
        if result.status == TaskStatus.RUNNING:
            return replace(result, status=TaskStatus.FAILURE, reason="task_step_budget_exhausted")
        return result

    def _resolve_run_clock(self, run_cfg=None):
        if self.clock is not None:
            return self.clock
        if run_cfg is None:
            run_cfg = self.config.run
        default_mode = "offline" if self._offline else "realtime"
        mode = (
            run_cfg.get("mode", default_mode)
            if hasattr(run_cfg, "get")
            else getattr(run_cfg, "mode", default_mode)
        )
        time_scale = (
            run_cfg.get("time_scale", 1.0)
            if hasattr(run_cfg, "get")
            else getattr(run_cfg, "time_scale", 1.0)
        )
        preset = (
            run_cfg.get("difficulty")
            if hasattr(run_cfg, "get")
            else getattr(run_cfg, "difficulty", None)
        )
        clock = SimulationClock(mode=mode, time_scale=time_scale, preset=preset)
        if self._epoch is not None:
            clock.epoch = self._epoch
        return clock

    def _finish_unavailable_agents(self):
        worker = self._policy_router.start() if self._policy_router is not None else self.agent
        for index, error in getattr(worker, "ready", {}).get("initialization_errors", {}).items():
            slot = self.slots[index]
            if slot.active:
                slot.infrastructure_error = f"policy initialization: {error}"
                slot.metrics.start = None
                self.finish_slot(slot, "infrastructure_invalid", False)

    def _iterations(self, *, resume=False):
        if self.clock is None:
            self.clock = self._resolve_run_clock()
        # Collect SDK startup cycles, refresh initial images, then start episode timing.
        setup_started = time.monotonic()
        profiled = self.profiled
        started = time.perf_counter() if profiled else 0.0
        collected = gc.collect() if not resume else 0
        if self._manual and not self._owns_gc_freeze and not gc.get_freeze_count():
            gc.freeze()
            self._owns_gc_freeze = True
        if profiled:
            self.startup_gc = {"collected": collected, "elapsed_s": time.perf_counter() - started}
        if self.renderer is not None and not resume:
            for slot in self.slots:
                if not getattr(slot.task, "frame_processors", ()):
                    commands = getattr(slot.task, "visual_commands_at_capture", None)
                    if commands is not None:
                        slot.world.apply_devices(commands(slot.state))
            frame_processors = self.render_frame_processors()
            self.renderer.wait_initial(
                self.render_poses(),
                visuals=self.render_visuals(),
                frame_processors=frame_processors,
            )
            self._mark_visuals_synced()
            self.sync_render_frame()
        self.initial_frames = (
            self.frames.copy() if self.profiled and self.frames is not None else None
        )
        if self.config.run.mode == "realtime" and gc.isenabled():
            # SDK startup/reset/close collect explicitly; keep cyclic scans outside timed stepping.
            gc.disable()
            self._owns_gc_pause = True
        self._finish_unavailable_agents()
        for slot in self.slots:
            if slot.active:
                slot.metrics.controller = self._controller_name()
        if not resume:
            if self.command_bridge is not None:
                self.command_bridge.prepare(self)
            self._sync_epoch_barrier("pre", timeout_s=210.0)
            self.clock.start()
            if self._manual:
                # The SDK caller may already have worked from its reset observation.
                self._exclude_setup_from_active_clocks(self.epoch - setup_started)
            for slot in self.slots:
                if slot.active and (not self._manual or slot.metrics.start is None):
                    slot.metrics.start = self.epoch
        else:
            self._finish_setup(setup_started)
        self.frame_time = getattr(self, "frame_time", 0.0)
        dt = 1 / self.config.environment.simulation.physics_hz
        guard = self._realtime_guard
        if guard is not None:
            guard.enabled = True
        max_steps = getattr(self.config.run, "max_env_steps", None)
        if max_steps is None:
            max_steps = round(self.config.run.max_sim_time_s / dt)
        offline = self.config.run.mode == "offline"
        replay = getattr(self, "replay", None)
        control = round(1 / (dt * self.config.run.control_hz))
        self.control_steps = control
        camera_steps = round(1 / (dt * self.config.environment.camera.frequency_hz))
        if not resume:
            self.steps = 0
        if profiled:
            for name in (
                "receive_s",
                "decision_s",
                "pace_wait_s",
                "iteration_s",
                "capture_step_s",
                "record_step_s",
                "other_s",
                "initial_requests_s",
            ):
                self.timings.setdefault(name, [])
        request_started = time.perf_counter() if profiled else 0.0
        for slot in self.slots:
            self.request(slot, 0.0)
        if profiled:
            self.timings["initial_requests_s"].append(time.perf_counter() - request_started)
        if replay is not None and replay.steps == 0:
            self.finish_slot(self.slots[0], "replay_source_end")
        while not self.stop.is_set() and any(s.active for s in self.slots):
            iteration_started = time.perf_counter() if profiled else 0.0
            receive_duration = decision_duration = wait_duration = 0.0
            capture_duration = record_duration = 0.0
            now = self.steps * dt
            started = time.perf_counter() if profiled else 0.0
            self.receive()
            if offline:
                if self._offline_vla and self.steps % control == 0:
                    # Inference and its first action belong to the same simulation instant.
                    for slot in self.slots:
                        self.request(slot, now)
                self._wait_offline_inputs()
            if profiled:
                receive_duration += time.perf_counter() - started
            started = time.perf_counter() if profiled else 0.0
            if not offline:
                self._wait_for_control(self.clock.deadline_for(now))
            if profiled:
                wait_duration = time.perf_counter() - started
            if self.steps % control == 0:
                started = time.perf_counter() if profiled else 0.0
                self.receive()
                if profiled:
                    receive_duration += time.perf_counter() - started
                decision_started = time.perf_counter() if profiled else 0.0
                for slot in self.slots:
                    if slot.episode_id in self.cancelled:
                        self.finish_slot(slot, "client_aborted")
                    if slot.active and slot.pending:
                        reply, slot.pending = slot.pending, None
                        try:
                            trajectory, gripper = self.apply_action(slot, reply["trajectory"])
                        except (ValueError, TypeError, KeyError) as exc:
                            slot.metrics.method_failure = True
                            self.finish_slot(slot, "agent_invalid_action", False)
                            self.event(slot, type="agent_invalid_action", error=str(exc))
                            continue
                        slot.ages.append(time.monotonic() - reply["frame_capture_started_s"])
                        slot.delays.append(time.monotonic() - reply["returned_s"])
                        self.event(
                            slot,
                            type="action_chunk_received"
                            if trajectory is None
                            else "action_applied",
                            request_id=slot.request_id,
                            sim_time_s=now,
                            returned_s=reply["returned_s"],
                            observed_s=reply["observed_s"],
                            inference_started_s=reply["inference_started_s"],
                            observation_age_s=slot.ages[-1],
                            trajectory=asdict(trajectory) if trajectory is not None else None,
                            gripper_width_m=gripper,
                        )
                        slot.request_id += 1
                    if slot.active and not self._offline_vla:
                        self.request(slot, now)
                if profiled:
                    decision_duration = time.perf_counter() - decision_started
            if self.stop.is_set():
                return
            started = time.perf_counter() if profiled else 0.0
            for slot in self.slots:
                if slot.active:
                    if replay is not None:
                        if replay.action_source_stopped_step == self.steps:
                            self.stop_action_source(slot)
                        replay.apply(self.steps, slot.world)
                        continue
                    if self.expert_enabled:
                        self.request_expert(slot, now)
                        if not slot.active:
                            continue
                    if slot.actions and (slot.actions.chunks or slot.actions.started):
                        # The post-physics update already prepared this sample's targets.
                        # Only control boundaries may activate another action before a step.
                        if self.steps % control == 0:
                            slot.actions.update(slot.world_state, control_boundary=True)
                        else:
                            slot.actions._prepare(slot.world_state)
                        if slot.actions.error:
                            self._handle_action_error(slot)
                    elif not self.expert_enabled:
                        slot.motion.update(slot.state)
            if self.expert_enabled and offline:
                self._wait_offline_inputs()
                for slot in self.slots:
                    if slot.active and (slot.expert.failure or slot.motion.status == "failed"):
                        self._check_expert_failure(slot, now)
            self._update_controls(dt)
            if self.stop.is_set() or not any(slot.active for slot in self.slots):
                return
            if profiled:
                self.timings["controller_update_s"].append(time.perf_counter() - started)
            started = time.perf_counter() if profiled else 0.0
            if self.dataset_recorder is not None:
                self.dataset_recorder.command(self.slots[0].world.robot, self.steps * dt)
            self._step_physics(dt)
            if profiled:
                self.timings["physics_s"].append(time.perf_counter() - started)
            started = time.perf_counter() if profiled else 0.0
            for slot in self.slots:
                if not slot.active:
                    continue
                at_limit = self.steps - slot.start_step >= max_steps
                run_to_terminal = getattr(slot.task, "run_to_task_terminal", False)
                task_deadline = at_limit and (run_to_terminal or slot.action_source_stopped)
                # Task predicates use the current pairs. Accumulated history is
                # copied when the episode is finished or archived.
                result = slot.result = self.snapshot_slot(
                    slot, include_contact_history=False, evaluate=True
                )
                if result.status == "success" and slot.first_success_s is None:
                    slot.first_success_s = self.steps * dt
                    slot.metrics.first_success = time.monotonic()
                if slot.actions is not None and (slot.actions.chunks or slot.actions.active):
                    slot.actions.update(slot.world_state, control_boundary=False)
                    if slot.actions.error and self.command_bridge is not None and not task_deadline:
                        if result.status != "running":
                            self.finish_slot(slot, str(result.status))
                        else:
                            self._handle_action_error(slot)
                if task_deadline:
                    result = slot.result = self._result_at_task_deadline(result)
                terminal = result.status != "running"
                if (
                    result.status == "success"
                    and not run_to_terminal
                    and (
                        (
                            self.expert_enabled
                            and getattr(self, "finish_expert_after_success", False)
                            and not slot.expert_finished
                        )
                        or (
                            replay is not None
                            and replay.finish_expert_after_success
                            and self.steps < replay.steps
                        )
                    )
                ):
                    terminal = False
                if not terminal and at_limit:
                    self.finish_slot(slot, "timeout")
                if terminal:
                    self.finish_slot(slot, str(result.status))
                    self.event(
                        slot,
                        type="task_finished",
                        sim_time_s=self.steps * dt,
                        result=asdict(result),
                    )
                if replay is not None and slot.active and self.steps == replay.steps:
                    self.finish_slot(slot, "replay_source_end")
            if profiled:
                self.timings["snapshot_s"].append(time.perf_counter() - started)
            final_frame = len(self.slots) == 1 and not self.slots[0].active
            if self.renderer is not None and (self.steps % camera_steps == 0 or final_frame):
                started = time.perf_counter() if profiled else 0.0
                if offline:
                    # Offline capture applies backpressure without consuming simulation time.
                    self.renderer.drain(on_frame=self.record_frame)
                    self.sync_render_frame()
                for slot in self.slots:
                    terminal_time = slot.start_step * dt + slot.terminal_state.get("sim_time_s", -1)
                    if (
                        slot.active or abs(terminal_time - self.steps * dt) < dt / 2
                    ) and not getattr(slot.task, "frame_processors", ()):
                        commands = getattr(slot.task, "visual_commands_at_capture", None)
                        if commands is not None:
                            slot.world.apply_devices(commands(slot.state))
                frame_processors = self.render_frame_processors()
                visuals_payload, pending_visual_revs = self._collect_render_visuals(
                    incremental=True
                )
                capacity_deadline = None
                if not offline:
                    # A full render queue and the step loop share the same pacing clock.
                    next_step = (
                        self.steps if guard is not None and guard.grace_s else self.steps + 1
                    )
                    capacity_deadline = self.clock.deadline_for(next_step * dt)
                self.renderer.submit(
                    self.render_poses(),
                    self.steps * dt,
                    visuals=visuals_payload,
                    frame_processors=frame_processors,
                    capacity_deadline_s=capacity_deadline,
                    on_frame=self.record_frame,
                )
                if pending_visual_revs is not None:
                    self.renderer.record_visual_revisions(*pending_visual_revs)
                if self.dataset_recorder is not None:
                    self.renderer.drain(on_frame=self.record_frame)
                self.sync_render_frame()
                if self.dataset_recorder is not None:
                    self._capture_dataset_frame()
                if profiled:
                    capture_duration = time.perf_counter() - started
                    self.timings["capture_s"].append(capture_duration)
                started = time.perf_counter() if profiled else 0.0
                for slot in self.slots:
                    if not slot.active and not (final_frame and self.dataset_recorder is not None):
                        continue
                    truth = (
                        {"truth": {"robot": slot.state["robot"]}}
                        if self.dataset_recorder is not None
                        else {}
                    )
                    self.event(
                        slot,
                        type="state",
                        sim_time_s=self.steps * dt,
                        entity_positions={
                            name: data["position"] for name, data in slot.state["entities"].items()
                        },
                        joint_pos=slot.state["robot"]["joint_pos"],
                        lag_s=self.clock.lag_s(self.steps * dt),
                        **truth,
                    )
                if profiled:
                    record_duration = time.perf_counter() - started
                    self.timings["record_s"].append(record_duration)
            if profiled:
                elapsed = time.perf_counter() - iteration_started
                accounted = (
                    receive_duration
                    + decision_duration
                    + wait_duration
                    + self.timings["controller_update_s"][-1]
                    + self.timings["physics_s"][-1]
                    + self.timings["snapshot_s"][-1]
                    + capture_duration
                    + record_duration
                )
                for name, value in (
                    ("receive_s", receive_duration),
                    ("decision_s", decision_duration),
                    ("pace_wait_s", wait_duration),
                    ("iteration_s", elapsed),
                    ("capture_step_s", capture_duration),
                    ("record_step_s", record_duration),
                    ("other_s", elapsed - accounted),
                ):
                    self.timings[name].append(value)
            tick_done = time.monotonic()
            lag = self.clock.lag_s(self.steps * dt, now_wall_s=tick_done)
            if not offline:
                self.max_lag_s = max(self.max_lag_s, lag)
            if profiled:
                self.timings["lag_s"].append(lag)
            if guard is not None and any(slot.active for slot in self.slots):
                guard.check_lag(lag, tick_done)
            yield
        self.wall_s = self.clock.elapsed_wall_s()

    @staticmethod
    def _sync_epoch_barrier(phase: str, *, timeout_s: float = 180.0):
        bdir = os.environ.get("RBENCH_EPOCH_BARRIER_DIR")
        cnt_s = os.environ.get("RBENCH_EPOCH_BARRIER_COUNT")
        if not bdir or not cnt_s:
            return
        cnt = int(cnt_s)
        if cnt <= 1:
            return
        root = Path(bdir)
        root.mkdir(parents=True, exist_ok=True)
        (root / f"{phase}_{os.getpid()}").write_text("1")
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            if len(list(root.glob(f"{phase}_*"))) >= cnt:
                break
            time.sleep(0.015)

    def loop(self):
        if self._iterator is None:
            self._iterator = self._iterations(resume=self.epoch is not None)
        for _ in self._iterator:
            pass
        self._iterator = None

    def _create_task(self, seed, config=None):
        from rbench.task.registry import create_task

        config = self.config if config is None else config
        task = create_task(config.task_id, config.runtime_task)
        if getattr(task, "_initial_episode_seed", None) != seed:
            task.sample_episode(seed)
        return task

    def _initialize(self):
        self.validate_devices()
        for seed, config in zip(self.seeds, self.episode_configs):
            task = self._create_task(seed, config)
            self.tasks.append(task)
        from omegaconf import OmegaConf

        launch_config = OmegaConf.create(
            OmegaConf.to_container(self.config.environment, resolve=True)
        )
        gpu_physics = launch_config.simulation.device.startswith("cuda:")
        owner = self.device_roles["physics" if gpu_physics else "renderer"]
        launch_config.rendering.gpu_id = owner["rtx_gpu_index"]
        launch_config.camera.enabled = False
        self.session.launch(
            launch_config,
            create_world=False,
            physics_threads=self.physics_threads,
            app_device=f"cuda:{owner['cuda_ordinal']}",
            work_dir=self.output / "runtime" / "physics",
        )
        if gpu_physics:
            import torch

            actual = (
                str(torch.cuda.get_device_properties(owner["cuda_ordinal"]).uuid)
                .removeprefix("GPU-")
                .lower()
            )
            expected = owner["cuda_uuid"].removeprefix("GPU-").lower()
            if actual != expected:
                raise RuntimeError("physics CUDA device identity mismatch after SDK startup")
        self.build()
        if (
            self.config.run.mode == "realtime"
            and not gpu_physics
            and self.interactive_scene.rigid_objects
        ):
            import torch
            from isaaclab.utils.wrench_composer import WrenchComposer

            # Warp otherwise compiles the CPU wrench kernels on the first force command.
            warmup_started = time.monotonic()
            body = next(iter(self.interactive_scene.rigid_objects.values()))
            composer = WrenchComposer(body)
            zeros = torch.zeros((composer.num_envs, composer.num_bodies, 3), device="cpu")
            # A separate composer exercises the same launch without applying forces to the body.
            composer.set_forces_and_torques(forces=zeros, torques=zeros, is_global=True)
            self._finish_setup(warmup_started)
        self._initialized = True

    def _record_readiness(self):
        from PIL import Image

        from rbench.env.camera import CameraUtils

        slot = self.slots[0]
        images = {"external": self.renderer.snapshot(0)}
        if self.config.environment.camera.wrist.enabled:
            images["wrist"] = self.renderer.snapshot(0, "wrist")
        for name, pixels in images.items():
            if not CameraUtils.rgb_has_variation(pixels):
                raise RuntimeError(f"initial {name} observation has no image variation")
            Image.fromarray(pixels[..., :3]).save(self.output / f"first-{name}.png")
        ready = {
            "monotonic_s": time.monotonic(),
            "seed": slot.seed,
            "scene": self.config.environment.scene.kind,
            "sim_time_s": slot.state["sim_time_s"],
            "physics_hz": self.config.environment.simulation.physics_hz,
            "camera_hz": self.config.environment.camera.frequency_hz,
            "entities": {
                entity.entity_id: {
                    "role": entity.role,
                    "asset_id": entity.asset_id,
                    "parameters": dict(entity.parameters),
                }
                for entity in slot.original.entities
            },
        }
        (self.output / "readiness.json").write_text(json.dumps(ready, default=str, indent=2))

    def _exclude_setup_from_active_clocks(self, duration):
        if self._realtime_guard is not None and self.epoch is not None:
            self._realtime_guard.exclude_setup(duration)
        for slot in self.slots:
            clock = slot.metrics
            if slot.active and clock.start is not None:
                clock.start += duration
                # Preserve the elapsed time of a success observed before this pause.
                if clock.first_success is not None:
                    clock.first_success += duration

    def _finish_setup(self, started):
        duration = time.monotonic() - started
        self.setup_wall_s += duration
        self._exclude_setup_from_active_clocks(duration)
        if self.clock is not None:
            self.clock.shift_epoch(duration)
        elif self.epoch is not None:
            self.epoch += duration

    def run(self, controller=None, *, finish_expert_after_success=False, _retain=False):
        if self._client:
            return self._rpc(
                "run",
                controller=controller,
                finish_expert_after_success=finish_expert_after_success,
            )
        if controller is None and self.factory is not None:
            from rbench.runtime.policy_client import run_policy

            return run_policy(self, retain=_retain)
        if controller not in (None, "expert"):
            raise ValueError("run accepts the configured source or expert")
        self._single_use_run = not _retain
        self.finish_expert_after_success = finish_expert_after_success
        manual_handoff = self._manual
        use_expert = controller == "expert" or (
            controller is None
            and self.factory is None
            and self.command_bridge is None
            and self.config.policy.kind == "expert"
        )
        if controller == "expert" and (self.agent is not None or self.command_bridge is not None):
            raise RuntimeError("configured source is already active")
        self.expert_enabled = use_expert
        if not self._initialized:
            self.output.mkdir(parents=True, exist_ok=True)
            if any(self.output.iterdir()):
                raise ValueError("output directory must be empty")
            self.config.write(self.output / "resolved.yaml")
            self.resource_meter = _parallel_helpers.ResourceMeter() if self.profiled else None
        elif use_expert:
            setup_started = time.monotonic()
            self.expert_enabled = True
            self.validate_devices()
            self._manual = False
            for slot in self.slots:
                if slot.actions is not None:
                    slot.actions.cancel()
                    slot.actions = None
                if slot.ik is not None:
                    self.session.close_one(slot.ik)
                    slot.ik = None
            for slot in self.slots:
                self.snapshot_slot(slot)
            if self.planner_pool is None:
                self.build_experts()
            self._finish_setup(setup_started)
        started = time.monotonic()
        self.wall_s = 0.0
        scene_frozen = False
        try:
            if not self._initialized:
                self._initialize()
            elif self.factory is not None and self.agent is None:
                if self.renderer is None:
                    raise ValueError("configured observations require an enabled RGB camera")
                setup_started = time.monotonic()
                for slot in self.slots:
                    slot.actions.cancel()
                self._manual = False
                self.build_action_controllers()
                self._finish_setup(setup_started)
            self._manual = False
            if self._owns_gc_freeze or not gc.get_freeze_count():
                setup_started = time.monotonic()
                gc.collect()
                if not self._owns_gc_freeze or manual_handoff:
                    # Retain the SDK graph across same-scene resets. Later
                    # episode allocations remain collectable until close.
                    gc.freeze()
                    if _retain:
                        self._owns_gc_freeze = True
                    scene_frozen = not self._owns_gc_freeze
                self._finish_setup(setup_started)
            if manual_handoff and self.renderer is not None:
                setup_started = time.monotonic()
                self.renderer.drain(on_frame=self.record_frame)
                frame_processors = self.render_frame_processors()
                self.renderer.wait_initial(
                    self.render_poses(),
                    sim_time_s=self.steps / self.config.environment.simulation.physics_hz,
                    visuals=self.render_visuals(),
                    frame_processors=frame_processors,
                )
                self._mark_visuals_synced()
                self.sync_render_frame()
                self._finish_setup(setup_started)
            self.loop()
        except RealtimeOverrun as exc:
            self._invalidate_overrun(exc)
            (self.output / "failure.txt").write_text(traceback.format_exc())
        except Exception as exc:
            self.invalidate_remaining(f"{type(exc).__name__}: {exc}")
            (self.output / "failure.txt").write_text(traceback.format_exc())
        finally:
            if self._realtime_guard is not None:
                self._realtime_guard.enabled = False
            if self.epoch is not None and not self.wall_s:
                self.wall_s = (
                    self.clock.elapsed_wall_s()
                    if self.clock is not None
                    else time.monotonic() - self.epoch
                )
            if scene_frozen:
                gc.unfreeze()
            if _retain and self._policy_router is not None:
                self._finish_command_bridge()
            cleanup_errors = [] if _retain else self._cleanup()
        return self._write_report(started, cleanup_errors)

    def _finish_command_bridge(self):
        try:
            self.command_bridge.finish(self)
        finally:
            if self._policy_router is not None:
                self._policy_router.close()
                self._policy_router.apply_metrics(self.slots)

    def _cleanup(self):
        if self._closed:
            return []
        self._closed = True
        cleanup_errors = []

        def slot_error(slot, detail):
            slot.valid = False
            slot.infrastructure_error = slot.infrastructure_error or detail
            cleanup_errors.append(f"environment {slot.index}: {detail}")

        for slot in self.slots:
            try:
                if slot.active:
                    outcome = (
                        "infrastructure_invalid"
                        if self.infrastructure_error
                        else "client_aborted"
                        if self.stop.is_set()
                        else "timeout"
                    )
                    self.finish_slot(slot, outcome, self.infrastructure_error is None)
            except Exception as exc:
                slot_error(slot, f"environment cleanup: {exc}")
            try:
                slot.log.close()
            except Exception as exc:
                slot_error(slot, f"event log cleanup: {exc}")
        if self.renderer is not None and self.infrastructure_error is None:
            try:
                self.renderer.drain(on_frame=self.record_frame)
            except Exception as exc:
                cleanup_errors.append(f"renderer drain before cleanup: {exc}")
        if self.command_bridge is not None:
            try:
                self._finish_command_bridge()
            except Exception as exc:
                cleanup_errors.append(f"controller cleanup: {exc}")
        interrupted = None
        try:
            self._sync_epoch_barrier("post", timeout_s=35.0)
            _parallel_helpers.DeviceGroupRunner.wait_before_cleanup()
        except Exception as exc:
            cleanup_errors.append(f"device-group cleanup coordination: {exc}")
        except BaseException as exc:
            interrupted = exc
        if getattr(self, "_owns_gc_pause", False):
            gc.enable()
            self._owns_gc_pause = False
        if getattr(self, "_owns_gc_freeze", False):
            gc.unfreeze()
            self._owns_gc_freeze = False
        for slot in self.slots:
            try:
                if slot.ik is not None:
                    self.session.close_one(slot.ik)
            except Exception as exc:
                slot_error(slot, f"IK cleanup: {exc}")
        # Deliver final frames before destroying planner CUDA contexts to avoid blocking rendering on shutdown synchronization.
        try:
            if self.renderer is not None:
                self.renderer.close(
                    abort=self.infrastructure_error is not None, on_frame=self.record_frame
                )
                if self.renderer.cleanup_error:
                    cleanup_errors.append(self.renderer.cleanup_error)
                if any(slot.recorders for slot in self.slots):
                    self.sync_render_frame()
        except Exception as exc:
            cleanup_errors.append(f"renderer cleanup: {exc}")
        try:
            if self.video_writer is not None:
                self.session.close_one(self.video_writer)
        except Exception as exc:
            cleanup_errors.append(f"video cleanup: {exc}")
        try:
            if self.planner_pool is not None:
                self.planner_pool.close()
        except Exception as exc:
            cleanup_errors.append(f"planner pool cleanup: {exc}")
        try:
            if self.agent is not None:
                for reply in self.agent.close() or ():
                    slot = self.slots[reply["env_id"]]
                    if reply["episode_id"] == slot.episode_id:
                        slot.metrics.policy_returned(reply)
                        self._report_written = False
        except Exception as exc:
            cleanup_errors.append(f"agent cleanup: {exc}")
        finally:
            if self.resource_meter is not None:
                self.resource_meter.close()
        if any(slot.metrics.plan_receipts for slot in self.slots):
            self._report_written = False
        if cleanup_errors and self.infrastructure_error is None:
            # Each slot has already finished or recorded its own finalization error.
            self.infrastructure_error = "; ".join(cleanup_errors)
        if interrupted is not None:
            raise interrupted
        return cleanup_errors

    def _stage_previews(self):
        if self.initial_frames is not None:
            # Initial frames are already owned; final frames borrow a renderer buffer.
            self._preview_frames = (self.initial_frames, self.frames.copy())

    def _flush_previews(self):
        if self._preview_frames is None:
            return
        from PIL import Image

        initial, final = self._preview_frames
        for slot in self.slots:
            Image.fromarray(initial[slot.index]).save(slot.output / "initial.png")
            Image.fromarray(final[slot.index]).save(slot.output / "final.png")
        self._preview_frames = None

    def _write_report(self, started, cleanup_errors):
        """Save measurements and per-environment results after the episode and resource cleanup."""
        if (
            self.infrastructure_error is None
            and self.renderer is not None
            and not self.renderer.closed
            and self.renderer.pending
        ):
            # Complete the stopped episode's frames before report or reset preparation can
            # leave already-rendered images waiting in the pipe. Keep every frame for recording.
            self.renderer.drain(on_frame=self.record_frame)
            self.sync_render_frame()
        self._report_started_at_s = started
        meter = self.resource_meter
        start_s = float("inf") if self.epoch is None else self.epoch
        end_s = start_s + self.wall_s
        clock = self._resolve_run_clock()
        sim_time_s = self.steps / self.config.environment.simulation.physics_hz
        difficulty = clock.difficulty()
        data = {
            "warmup_physics_steps": self.WARMUP_PHYSICS_STEPS,
            "initial_settle_steps": getattr(self, "initial_settle_steps", 0),
            "initial_settle_s": (
                getattr(self, "initial_settle_steps", 0)
                / self.config.environment.simulation.physics_hz
            ),
            "schema": "rbench.parallel.v2",
            "parallel_renderer": "process",
            "render_gpu_requested": self.render_gpu,
            "split_device_inventory": self.gpu_inventory,
            "device_roles": self.device_roles,
            "parallel_physics_threads_requested": self.physics_threads,
            "parallel_physics_threads_actual": self.actual_physics_threads,
            "torch_threads_actual": getattr(self.session, "torch_threads_actual", None),
            "renderer_pid": self.renderer.pid if self.renderer else None,
            "render_cache_snapshot": self.renderer.cache_snapshot if self.renderer else None,
            "recording_pid": self.video_writer.pid if self.video_writer else None,
            "queue_priority": self.renderer.queue_priority if self.renderer else None,
            "device": self.config.environment.simulation.device,
            "num_envs": len(self.seeds),
            "task_id": self.config.task_id,
            "seeds": self.seeds,
            "valid": self.infrastructure_error is None and all(s.valid for s in self.slots),
            "tensor_device": self.tensor_device,
            "solver_batch_settings": getattr(self, "solver_settings", None),
            "gpu_dynamics_enabled": self.actual_gpu_dynamics,
            "broadphase": self.actual_broadphase,
            "infrastructure_error": self.infrastructure_error,
            "cleanup_errors": cleanup_errors,
            "physics_steps": self.steps,
            "max_env_steps": getattr(self.config.run, "max_env_steps", None),
            "mode": clock.mode,
            "difficulty": difficulty,
            "sim_time_s": sim_time_s,
            "wall_time_s": self.wall_s,
            "rtf": clock.rtf(sim_time_s, self.wall_s),
            "target_rtf": clock.target_rtf,
            "pace_ratio": clock.pace_ratio(sim_time_s, self.wall_s),
            "startup_and_execution_s": time.monotonic() - started,
            "reset_wall_time_s": getattr(self, "reset_wall_s", 0.0),
            "reset_timings_s": self.reset_timings if self.profiled else None,
            "planning_geometry": (
                {
                    "collider_hits": self.planning_geometry_cache.hits,
                    "collider_misses": self.planning_geometry_cache.misses,
                    "mesh_exports": self.planning_geometry_cache.exports,
                    "scenes": [
                        slot.motion.scene.timings
                        for slot in self.slots
                        if slot.motion is not None and slot.motion.scene is not None
                    ],
                }
                if self.profiled and self.planning_geometry_cache is not None
                else None
            ),
            "setup_wall_time_s": self.setup_wall_s,
            "initialization_wall_time_s": getattr(self, "initialization_wall_s", None),
            "physics_hz": self.config.environment.simulation.physics_hz,
            "control_hz": self.config.run.control_hz,
            "camera_hz": self.config.environment.camera.frequency_hz,
            "camera_views": list(self.renderer.view_names) if self.renderer else [],
            "camera_size": [
                self.config.environment.camera.width,
                self.config.environment.camera.height,
            ],
            "max_lag_s": self.max_lag_s,
            "realtime_timing": (
                self._realtime_guard.report(start_s, end_s)
                if self._realtime_guard is not None and self.epoch is not None
                else None
            ),
            "infrastructure_reason": self.infrastructure_reason,
            "max_lag_budget_s": self.config.run.max_lag_s,
            "image_age_budget_s": clock.image_age_budget_s(
                self.config.run.max_lag_s,
                self.config.run.get("max_image_age_s"),
            ),
            "image_age_over_500ms_count": (
                sum(age > 0.5 for age in self.renderer.image_ages_s)
                if self.renderer is not None
                else 0
            ),
            "image_age_s": (
                _parallel_helpers.ResourceMeter.summarize_values(self.renderer.image_ages_s)
                if self.renderer is not None
                else {}
            ),
            "max_pending_image_age_s": (
                self.renderer.max_pending_image_age_s if self.renderer is not None else None
            ),
            "profile_timing": self.profiled,
            "agents_pid": self.agent.pid if self.agent else None,
            "agent_runtime": self.agent.ready if self.agent else None,
            "parallel_expert": self.expert_enabled,
            "expert_decision_hz": self.config.environment.simulation.physics_hz
            if self.expert_enabled
            else None,
            "motion_target_sampling_hz": self.config.environment.simulation.physics_hz,
            "planner_pool": self.planner_pool.metadata if self.planner_pool else None,
            "simulation_pid": os.getpid(),
            "environments": [],
        }
        import importlib.metadata

        data["versions"] = {
            name: importlib.metadata.version(name) for name in ("isaacsim", "isaaclab", "torch")
        }
        if self.profiled:
            data.update(
                startup_gc=self.startup_gc,
                timings={
                    k: _parallel_helpers.ResourceMeter.summarize_values(v)
                    for k, v in self.timings.items()
                },
                absolute_clock_error_s=_parallel_helpers.ResourceMeter.summarize_values(
                    [abs(v) for v in self.timings["lag_s"]]
                ),
                timed_resources=meter.summary(start_s=start_s, end_s=end_s),
                resources=meter.summary(),
            )
            (self.output / "resource_samples.json").write_text(json.dumps(meter.samples))
            if self.planner_pool is not None:
                (self.output / "planning-admission.json").write_text(
                    json.dumps(self.planner_pool.records, indent=2)
                )
            (self.output / "clock_samples.json").write_text(
                json.dumps(
                    {
                        "physics_dt_s": 1 / self.config.environment.simulation.physics_hz,
                        "wall_minus_sim_s": self.timings["lag_s"],
                        "physics_steps": self.steps,
                        # Persist existing measurements after cleanup; no extra timed-loop work.
                        # A failed step may leave one trailing sample in an earlier phase.
                        "phase_durations_s": {
                            name: values for name, values in self.timings.items() if name != "lag_s"
                        },
                        "phase_period_steps": {
                            name: round(
                                self.config.environment.simulation.physics_hz
                                / self.config.environment.camera.frequency_hz
                            )
                            if name in {"capture_s", "record_s"}
                            else 1
                            for name in self.timings
                            if name != "lag_s"
                        },
                    }
                )
            )
        self._stage_previews()
        if self._closed:
            self._flush_previews()
        for slot in self.slots:
            language = task_language(slot.task)
            directory = slot.output / "episodes" / slot.episode_id
            directory.mkdir(parents=True, exist_ok=True)
            layout_id = self._publish_eval_layout(slot, directory)
            report = {
                **({"layout_id": layout_id} if layout_id else {}),
                **(
                    {"eval_layout": "eval_layout.json"}
                    if layout_id and (directory / "eval_layout.json").is_file()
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
                "rejected_replies": slot.rejected,
                **(
                    slot.actions.joint_limit_statistics
                    if slot.actions is not None and slot.actions.allow_joint_abs_outside_limits
                    else {}
                ),
                "reply_to_action_s": _parallel_helpers.ResourceMeter.summarize_values(slot.delays),
                "observation_age_s": _parallel_helpers.ResourceMeter.summarize_values(slot.ages),
                "inference_s": _parallel_helpers.ResourceMeter.summarize_values(
                    slot.inference_times
                ),
                "task_id": self.config.task_id,
                "mode": clock.mode,
                "difficulty": difficulty,
                "asset_selection": slot.config.task_groups.get("asset_selection")
                if slot.config
                else None,
                "scene_appearance": slot.world.scene.loader.data.get("appearance"),
                "initial_state": "initial_state.json",
                "final_state": "final_state.json",
                "sim_time_s": slot.terminal_state.get("sim_time_s", 0),
                "wall_time_s": slot.terminal_wall_s,
                "videos": {
                    view: {
                        "path": "video/" + ("review.mp4" if view == "external" else view + ".mp4"),
                        "frames": writer.count,
                        "dropped": writer.dropped,
                        "error": writer.error,
                    }
                    for view, writer in slot.recorders.items()
                },
            }
            if slot.expert is not None:
                report["expert"] = {
                    "phase": slot.expert.phase,
                    "failure": slot.expert.failure,
                    "motion": slot.motion.statistics(),
                }
            description = (
                ""
                if language.description == episode_instruction(slot.task)
                else f"\n\n{language.description}"
            )
            (slot.output / "task_description.md").write_text(
                f"# {slot.task.task_id}\n\n{episode_instruction(slot.task)}{description}\n",
                encoding="utf-8",
            )
            (slot.output / "final_state.json").write_text(_state_json(slot.terminal_state))
            record = self._save_metrics(slot, slot.outcome)
            if self._realtime_guard is not None:
                report["final_score"] = record["task_score"]["total"]
            report = write_episode_result(
                slot.output / "result.json",
                slot.task,
                report,
                summary=data if len(self.slots) == 1 else None,
            )
            for name in ("initial_state.json", "layout.json"):
                source = slot.output / name
                if source.exists() and not (directory / name).exists():
                    (directory / name).write_bytes(source.read_bytes())
            (directory / "final_state.json").write_text(_state_json(slot.terminal_state))
            archived = copy.deepcopy(report)
            for video in archived["videos"].values():
                video["path"] = "../../" + video["path"]
            (directory / "result.json").write_text(json.dumps(archived, indent=2))
            if self._closed and self.command_bridge is not None:
                bridge = self.command_bridge
                if hasattr(bridge, "select"):
                    bridge = bridge.select(slot.index)
                if hasattr(bridge, "publish_final_evaluation"):
                    bridge.publish_final_evaluation(slot, record)
            data["environments"].append(report)
        if len(self.slots) == 1:
            slot = self.slots[0]
            episode = data["environments"][0]
            if "eval_layout" in episode:
                filename = episode["eval_layout"]
                source = slot.output / "episodes" / slot.episode_id / filename
                shutil.copy2(source, slot.output / filename)
                shutil.copy2(source, self.output / filename)
                data["eval_layout"] = filename
            video = episode["videos"].get("external")
            data.update(
                **({"layout_id": episode["layout_id"]} if "layout_id" in episode else {}),
                outcome=episode["outcome"],
                task_result=episode["task_result"],
                seed=slot.seed,
                resolved_config=self.config.as_dict(),
                simulation_device=data["device"],
                robot_tensor_device=data["tensor_device"],
                video=str(slot.output.relative_to(self.output) / video["path"]) if video else None,
                render_gpu_effective=(
                    self.device_roles["renderer"]["rtx_gpu_index"]
                    if self.renderer is not None and self.renderer.last is not None
                    else None
                ),
            )
        if (replay := getattr(self, "replay", None)) is not None:
            data["replay"] = replay.comparison(data, self.steps)
        if self._closed and self.dataset_recorder is not None:
            recorder = self.dataset_recorder
            complete = not recorder.save_replay or (
                data["valid"] and data["outcome"] != "client_aborted" and "eval_layout" in data
            )
            data["hdf5"] = recorder.path.name if complete else recorder.partial.name
            for name, source in (
                ("events.jsonl", slot.output / "events.jsonl"),
                ("review.mp4", slot.output / "video" / "review.mp4"),
                ("wrist.mp4", slot.output / "video" / "wrist.mp4"),
            ):
                if source.is_file():
                    os.link(source, self.output / name)
            if complete:
                recorder.finalize(data)
            else:
                recorder.close()
            self.dataset_recorder = None
        (self.output / "result.json").write_text(json.dumps(data, indent=2))
        self._report_written = True
        return data

    @staticmethod
    def _local_state(state, offset, *, owned=False, namespace=None, contact_pair_cache=None):
        from rbench.env.scene.objects import _translate_entity_state

        # Fresh world snapshots can be translated in place; external callers retain isolation.
        if not owned:
            state = copy.deepcopy(state)
        x, y, z = offset
        has_offset = bool(x or y or z)
        robot = state["robot"]
        if has_offset:
            for key in (
                "hand_position",
                "finger_mid_position",
                "left_finger_position",
                "right_finger_position",
            ):
                if key in robot:
                    position = robot[key]
                    robot[key] = [position[0] - x, position[1] - y, position[2] - z]
        else:
            for key in (
                "hand_position",
                "finger_mid_position",
                "left_finger_position",
                "right_finger_position",
            ):
                if key in robot and type(robot[key]) is not list:
                    robot[key] = list(robot[key])
        state["entities"] = {
            name: _translate_entity_state(entity, offset)
            for name, entity in state["entities"].items()
        }
        return RBenchEnvironment._translate_local_contacts_and_rays(
            state, offset, namespace, contact_pair_cache
        )

    @staticmethod
    def _translate_local_contacts_and_rays(state, offset, namespace, contact_pair_cache):
        x, y, z = offset
        has_offset = bool(x or y or z)
        rays = state.get("rays")

        def local_path(path):
            return _local_prim_path(path, namespace) if namespace else path

        if (
            namespace
            and "robot_indirect_contact_history" in state
            and "contact_pair_history" in state
        ):
            env_prefix = namespace + "/"
            env_root = namespace.rsplit("/", 1)[0] + "/"
            history = []
            for record in state["contact_pair_history"]:
                pair = record.get("pair", ())
                if len(pair) != 2 or not all(isinstance(path, str) for path in pair):
                    continue
                inside = [path.startswith(env_prefix) for path in pair]
                foreign = any(
                    not own and path.startswith(env_root) for own, path in zip(inside, pair)
                )
                if any(inside) and not foreign:
                    history.append({**record, "pair": [local_path(path) for path in pair]})
            state["contact_pair_history"] = history

        if "contact_points" in state:
            if namespace:
                cache = contact_pair_cache
                if cache is not None:
                    translated_points = []
                    for target, support, point, normal in state["contact_points"]:
                        lt = cache.get(target)
                        if lt is None:
                            lt = cache[target] = _local_prim_path(target, namespace)
                        ls = cache.get(support)
                        if ls is None:
                            ls = cache[support] = _local_prim_path(support, namespace)
                        translated_points.append(
                            (lt, ls, (point[0] - x, point[1] - y, point[2] - z), normal)
                        )
                    state["contact_points"] = translated_points
                else:
                    state["contact_points"] = [
                        (
                            _local_prim_path(target, namespace),
                            _local_prim_path(support, namespace),
                            (point[0] - x, point[1] - y, point[2] - z),
                            normal,
                        )
                        for target, support, point, normal in state["contact_points"]
                    ]
            elif has_offset:
                state["contact_points"] = [
                    (target, support, (point[0] - x, point[1] - y, point[2] - z), normal)
                    for target, support, point, normal in state["contact_points"]
                ]
        if namespace and ("contact_pairs" in state or rays):
            if "contact_pairs" in state:
                env_root = namespace.rsplit("/", 1)[0] + "/"
                env_prefix = namespace + "/"
                # Cache path translation only. Each snapshot still uses this step's contacts.
                cache = {} if contact_pair_cache is None else contact_pair_cache
                raw_pairs = state["contact_pairs"]
                # SDK snapshots contain immutable path tuples. Compare the current
                # snapshot exactly; contact loss and recontact still update every step.
                reusable = isinstance(raw_pairs, list)
                previous = cache.get(None)
                if (
                    reusable
                    and previous is not None
                    and previous[0] == namespace
                    and raw_pairs == previous[1]
                ):
                    state["contact_pairs"] = list(previous[2])
                else:
                    pairs = []
                    snapshot = []
                    for contact in raw_pairs:
                        pair = tuple(contact)
                        snapshot.append(pair)
                        try:
                            local = cache[pair]
                        except KeyError:
                            inside = tuple(path.startswith(env_prefix) for path in pair)
                            belongs = any(inside)
                            foreign = any(
                                not own and path.startswith(env_root)
                                for own, path in zip(inside, pair)
                            )
                            local = (
                                tuple(local_path(path) for path in pair)
                                if belongs and not foreign
                                else None
                            )
                            cache[pair] = local
                        if local is not None:
                            pairs.append(local)
                    if reusable:
                        cache[None] = (namespace, snapshot, tuple(pairs))
                    else:
                        cache.pop(None, None)
                    state["contact_pairs"] = pairs
            if rays:
                for ray in rays.values():
                    ray["collision_path"] = local_path(ray["collision_path"])
        if rays and has_offset:
            for ray in rays.values():
                for key in ("position", "origin"):
                    position = ray[key]
                    ray[key] = [position[0] - x, position[1] - y, position[2] - z]
        return state


ParallelRun = RBenchEnvironment


def _environment_worker(config, action_mode, source_factory, connection):
    """Keep Isaac application creation and stepping on its process's main thread."""
    import numpy as np

    from rbench.env.session import SimulationSession

    connection = _parallel_helpers.SharedReplies(connection, reuse_buffers=True)
    session = SimulationSession()
    env = RBenchEnvironment(session, config, source_factory=source_factory, action_mode=action_mode)
    pending = None
    iterator = None
    manual = False
    offline = config.run.mode == "offline"
    control_period_s = 1 / config.run.control_hz
    physics_hz = config.environment.simulation.physics_hz

    def observation_ready():
        # Ended slots have frozen observations. Remaining slots share one renderer.
        return (
            offline or not any(slot.active for slot in env.slots) or env.visual_observation_ready()
        )

    try:
        while True:
            ready = connection.poll()
            if not ready and (
                not manual
                or not env._initialized
                or (offline and pending is None)
                or env.infrastructure_error is not None
            ):
                ready = connection.poll(0.1)
            # The public SDK serializes RPCs; a deferred visual response owns this
            # connection until it completes, including across a queued reset.
            if ready and pending is None:
                operation, arguments = connection.recv()
                try:
                    if operation != "close" and env.infrastructure_error:
                        raise RuntimeError(env.infrastructure_error)
                    if operation == "close":
                        env.close()
                        connection.send(("ok", None))
                        break
                    if operation == "run":
                        env._iterator = iterator
                        report = env.run(**arguments, _retain=True)
                        iterator = None
                        connection.send(("ok", report))
                        continue
                    if operation == "reset":
                        if pending is not None:
                            raise RuntimeError("reset cannot interrupt a synchronous chunk request")
                        env._reset_selection(**arguments)
                        manual = True
                        env._manual = True
                        env.expert_enabled = False
                        if env.agent is not None:
                            env.agent.close()
                            env.agent = None
                        result = env.reset(**arguments)
                        if any(slot.actions is None for slot in env.slots):
                            setup_started = time.monotonic()
                            env.build_action_controllers()
                            env._finish_setup(setup_started)
                        if iterator is None:
                            iterator = env._iterations(resume=env.epoch is not None)
                        connection.send(("ok", result))
                    elif operation in {"action_spec", "observation_spec"}:
                        connection.send(("ok", getattr(env, operation)))
                    elif operation == "record_model_usage":
                        connection.send(("ok", env.record_model_usage(**arguments)))
                    elif operation == "observe":
                        if not manual or not env._initialized or observation_ready():
                            connection.send(("ok", env.observe(_transport=True)))
                        else:
                            pending = "observe"
                    elif operation in {"chunk_step", "finish"}:
                        if pending is not None:
                            raise RuntimeError("a step request is already active")
                        if operation == "finish":
                            env._finish_manual_actions()
                            # No action keys: complete this RPC when all slots reach a terminal.
                            pending = (None, 0, env.steps)
                        else:
                            keys, size = env._submit_chunk(arguments["actions"])
                            pending = (keys, size, env.steps)
                    else:
                        raise ValueError("unknown environment operation")
                except Exception:
                    connection.send(("error", traceback.format_exc()))
            if not manual or not env._initialized:
                continue
            if (
                not env.infrastructure_error
                and iterator is not None
                and any(s.active for s in env.slots)
            ):
                if not offline or pending is not None:
                    try:
                        next(iterator)
                    except StopIteration:
                        iterator = None
                    except RealtimeOverrun as exc:
                        env._invalidate_overrun(exc)
                        iterator = None
                    except Exception:
                        env.invalidate_remaining(traceback.format_exc())
                        iterator = None
            elif not ready and pending is None:
                connection.poll(0.01)
            if env.infrastructure_error:
                if pending is not None:
                    connection.send(("error", env.infrastructure_error))
                    pending = None
                iterator = None
                continue
            if pending == "observe":
                if observation_ready():
                    connection.send(("ok", env.observe(_transport=True)))
                    pending = None
            elif pending is not None:
                keys, size, start = pending
                if keys is None:
                    finished = not any(slot.active for slot in env.slots)
                else:
                    finished = all(
                        key is None or not slot.active or key not in slot.actions.chunks
                        for slot, key in zip(env.slots, keys)
                    )
                if any(not slot.valid for slot in env.slots):
                    failures = {slot.index: slot.outcome for slot in env.slots if not slot.valid}
                    connection.send(("error", f"action execution failed: {failures}"))
                    pending = None
                elif finished and observation_ready():
                    observation = env.observe(_transport=True)
                    info = env._info()
                    terminated = np.asarray(
                        [not s.active and s.outcome in {"success", "failure"} for s in env.slots]
                    )
                    truncated = np.asarray(
                        [
                            not s.active and s.outcome not in {"success", "failure"}
                            for s in env.slots
                        ]
                    )
                    reward = env._reward(info["success"])
                    if keys is None:
                        connection.send(("ok", (observation, reward, terminated, truncated, info)))
                        pending = None
                        continue
                    mask = np.zeros((len(env.slots), size), dtype=bool)
                    duration = np.zeros((len(env.slots), size), dtype=np.float64)
                    step_rewards = np.zeros((len(env.slots), size), dtype=np.float32)
                    step_term = np.zeros_like(mask)
                    step_trunc = np.zeros_like(mask)
                    for slot, key in zip(env.slots, keys):
                        records = env._action_records.pop(key, []) if key else []
                        elapsed = (env.steps - slot.start_step) / physics_hz
                        for record in records:
                            j = record["index"]
                            mask[slot.index, j] = True
                            duration[slot.index, j] = max(
                                0,
                                min(
                                    control_period_s,
                                    elapsed - record["execution_start_sim_s"],
                                ),
                            )
                        valid = np.flatnonzero(mask[slot.index])
                        if len(valid):
                            j = valid[-1]
                            step_rewards[slot.index, j] = reward[slot.index]
                            step_term[slot.index, j] = terminated[slot.index]
                            step_trunc[slot.index, j] = truncated[slot.index]
                    info["chunk"] = {
                        "valid_mask": mask,
                        "executed_actions": mask.sum(axis=1),
                        "duration_s": duration,
                        "rewards": step_rewards,
                        "terminated": step_term,
                        "truncated": step_trunc,
                        "elapsed_sim_time_s": np.full(
                            len(env.slots),
                            (env.steps - start) / physics_hz,
                        ),
                    }
                    connection.send(("ok", (observation, reward, terminated, truncated, info)))
                    pending = None
            if (
                iterator is None
                and not env.infrastructure_error
                and any(s.active for s in env.slots)
            ):
                # A partial reset after every previous slot terminated starts another run segment.
                iterator = env._iterations(resume=True)
    except (EOFError, BrokenPipeError):
        pass
    except Exception:
        try:
            connection.send(("error", traceback.format_exc()))
        except (EOFError, BrokenPipeError):
            pass
    finally:
        try:
            env.close()
        finally:
            try:
                connection.close()
            finally:
                session.close()


@dataclass(frozen=True)
class EpisodeResult:
    outcome: "str"
    valid: "bool"
    task_result: "TaskResult"
    physics_steps: "int"
    sim_time_s: "float"
    wall_time_s: "float"
    max_lag_s: "float"

    @property
    def rtf(self) -> "float":
        return self.sim_time_s / self.wall_time_s if self.wall_time_s else 0.0
