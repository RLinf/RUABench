"""Share Isaac physics stepping while independently routing each environment's requests."""

from __future__ import annotations

import copy
import gc
import os
import threading
import time
import traceback
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass, field, replace
from pathlib import Path
from uuid import uuid4

import numpy as np

from ruabench.core.language import episode_instruction, sample_episode_language, task_language
from ruabench.core.state import local_prim_path, state_json
from ruabench.env.planner.arm_actions import pending_chunk_ids
from ruabench.env.scene.assets import collider_policy_for_mode
from ruabench.env.task_env import TaskEnv, TaskSlot
from ruabench.runner import parallel as _parallel_helpers
from ruabench.runner.config import offline_vla
from ruabench.runner.evaluation.metrics.episode_metrics import EpisodeMetrics
from ruabench.runner.peer_activity import announce_host_end, host_activity
from ruabench.runner.recording.episode_recording import EpisodeRecordingController
from ruabench.runner.recording.reporting import EpisodeReporter
from ruabench.runner.recording.writers import EpisodeRecorder
from ruabench.runner.rollout import RealtimeGuard, RolloutRunner, sync_epoch_barrier
from ruabench.task.base import TaskResult, TaskStatus

# Retain module-level helpers used by existing environment callers.
_state_json = state_json
_local_prim_path = local_prim_path

_VALID_ACTION_MODES = frozenset(
    {
        "joint_abs",
        "joint_delta",
        "ee_abs",
        "ee_delta",
        "hand_abs",
        "hand_delta",
    }
)


@contextmanager
def _gpu_cleanup_slot(*, wait_s=15.0, epoch=None):
    """Optionally stagger GPU destruction across workers sharing a local directory."""
    root = epoch or os.environ.get("RUABENCH_GPU_CLEANUP_LOCK_DIR")
    if not root:
        yield
        return

    import sys

    started = time.monotonic()
    fd = None
    try:
        try:
            import fcntl

            if not os.path.isabs(root):
                raise ValueError("expected an absolute host-local directory")
            fd = os.open(root, os.O_RDONLY | os.O_DIRECTORY)
            while True:
                try:
                    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    status = "serialized"
                    break
                except BlockingIOError:
                    if time.monotonic() - started >= wait_s:
                        raise TimeoutError("busy cleanup slot") from None
                    time.sleep(0.02)
        except (ImportError, OSError, ValueError) as exc:
            # Teardown must still run if this diagnostic cannot claim the lock.
            status = f"fallback:{type(exc).__name__}"
        entered = time.monotonic()
        try:
            yield
        finally:
            ended = time.monotonic()
    finally:
        if fd is not None:
            os.close(fd)
    print(
        f"RUABENCH_GPU_CLEANUP {status} pid={os.getpid()} start={entered:.6f} "
        f"end={ended:.6f} waited_s={entered - started:.6f}",
        file=sys.stderr,
        flush=True,
    )


def _expand_step_action(action):
    """Expand a single-step [N, D] payload into a 1-step chunk [N, 1, D] payload."""
    payload = dict(action) if isinstance(action, dict) else {"values": action}
    if "arms" in payload:
        converted = {}
        for name, body in payload["arms"].items():
            body = dict(body)
            values = np.asarray(body["values"])
            if values.ndim != 2:
                raise ValueError("arm step values must have shape [N,D]")
            body["values"] = values[:, None, :]
            if "gripper_width_m" in body:
                body["gripper_width_m"] = np.asarray(body["gripper_width_m"])[:, None, :]
            for field_name in ("hand_positions_rad", "hand_positions"):
                if field_name in body:
                    hand = np.asarray(body[field_name])
                    if hand.ndim != 2 or hand.shape[0] != values.shape[0]:
                        raise ValueError("arm step hand positions must have shape [N,H]")
                    body[field_name] = hand[:, None, :]
            converted[name] = body
        return {**payload, "arms": converted}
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
    return payload


@dataclass(slots=True)
class EnvironmentSlot(TaskSlot):
    """Own one environment's lifecycle, requests, motion and recording state."""

    log: EpisodeRecorder
    request_id: int = field(default=0, kw_only=True)
    in_flight: bool = field(default=False, kw_only=True)
    action_source_stopped: bool = field(default=False, kw_only=True)
    pending: dict | None = field(default=None, kw_only=True)
    delays: list[float] = field(default_factory=list, kw_only=True)
    ages: list[float] = field(default_factory=list, kw_only=True)
    inference_times: list[float] = field(default_factory=list, kw_only=True)
    rejected: int = field(default=0, kw_only=True)
    terminal_state: dict = field(default_factory=dict, kw_only=True)
    terminal_wall_s: float = field(default=0.0, kw_only=True)
    recorders: dict = field(default_factory=dict, kw_only=True)
    metrics: EpisodeMetrics = field(default_factory=EpisodeMetrics, kw_only=True)
    first_success_s: float | None = field(default=None, kw_only=True)
    rollout_eval_count: int = field(default=0, kw_only=True)
    reward_delivered: bool = field(default=False, kw_only=True)
    terminal_proprio: dict | None = field(default=None, kw_only=True)
    terminal_images: dict = field(default_factory=dict, kw_only=True)
    terminal_frame_time: float | None = field(default=None, kw_only=True)
    initial_layout: dict | None = field(default=None, kw_only=True)
    layout_protocol: dict | None = field(default=None, kw_only=True)


_environment_slot_init = EnvironmentSlot.__init__


def _compat_environment_slot_init(
    self, index, seed, task, world, original, output, log, config=None, **kwargs
):
    if config is not None:
        if "config" in kwargs:
            raise TypeError("EnvironmentSlot() got multiple values for argument 'config'")
        kwargs["config"] = config
    _environment_slot_init(self, index, seed, task, world, original, output, log, **kwargs)


EnvironmentSlot.__init__ = _compat_environment_slot_init


class RemoteEnvironmentClient:
    """Caller-side RPC client communicating with a spawned simulation worker process."""

    _client = True

    def __init__(
        self,
        config,
        *,
        source_factory=None,
        command_bridge=None,
        action_mode="joint_abs",
    ):
        if action_mode not in _VALID_ACTION_MODES:
            raise ValueError("unknown action mode")
        if command_bridge is not None:
            raise ValueError("interactive bridge requires an owner-thread session")
        self.action_mode = action_mode
        self.command_bridge = None
        self._remote_client = _parallel_helpers.RemoteEnvClient.spawn(
            worker=_parallel_helpers.environment_worker,
            args=(config, action_mode, source_factory),
            name="RUABenchEnvironment",
            parent_pid=os.getpid(),
        )
        self._connection = self._remote_client.connection
        self._process = self._remote_client.process
        self._rpc_lock = self._remote_client.rpc_lock

    @property
    def _closed(self) -> bool:
        return self._remote_client.closed

    def __enter__(self):
        return self

    def __exit__(self, *_exc):
        self.close()

    def _rpc(self, operation, **arguments):
        return self._remote_client.call(operation, **arguments)

    def _exchange(self, operation, arguments):
        return self._remote_client.exchange(operation, arguments)

    @property
    def action_spec(self):
        return self._rpc("action_spec")

    @property
    def observation_spec(self):
        return self._rpc("observation_spec")

    def reset(self, *, seeds=None, env_ids=None):
        return self._rpc("reset", seeds=seeds, env_ids=env_ids)

    def observe(self, *, _transport=False):
        return self._rpc("observe")

    def record_model_usage(self, episode_id, **entry):
        return self._rpc("record_model_usage", episode_id=episode_id, **entry)

    def step(self, action):
        return self.chunk_step(_expand_step_action(action))

    def chunk_step(self, actions):
        return self._rpc("chunk_step", actions=actions)

    def finish(self):
        """End manual action input and return the final step tuple."""
        return self._rpc("finish")

    def run(self, *, _retain=False):
        return self._rpc("run")

    def close(self):
        self._remote_client.close()


class RUABenchEnvironment(TaskEnv):
    """Owner-side simulation environment; delegates to RemoteEnvironmentClient when session is None."""

    command_bridge = None
    _policy_router = None
    _offline = False
    _offline_vla = False
    _offline_vla_reply_timeout_s = 30.0
    _manual = False
    _initialized = False
    eval_decimation: int = 1
    effective_eval_decimation: int = 1
    _single_use_run = False
    _iterator = None
    _realtime_guard = None
    infrastructure_reason = None
    clock = None

    def __new__(
        cls,
        session=None,
        config=None,
        *,
        source_factory=None,
        command_bridge=None,
        action_mode="joint_abs",
    ):
        if config is None and session is None:
            raise TypeError("RUABenchEnvironment requires a configuration")
        if config is None:
            config, session = session, None
        if session is None:
            return RemoteEnvironmentClient(
                config,
                source_factory=source_factory,
                command_bridge=command_bridge,
                action_mode=action_mode,
            )
        return super().__new__(cls)

    @property
    def epoch(self):
        return self.clock.epoch

    @epoch.setter
    def epoch(self, value):
        self.clock.epoch = value

    def __enter__(self):
        return self

    def __exit__(self, *_exc):
        self.close()

    def __init__(
        self,
        session=None,
        config=None,
        *,
        source_factory=None,
        command_bridge=None,
        action_mode="joint_abs",
    ):
        if config is None:
            config, session = session, None
        if action_mode not in _VALID_ACTION_MODES:
            raise ValueError("unknown action mode")
        self.action_mode = action_mode
        self.command_bridge = command_bridge
        self._rpc_lock = threading.Lock()
        self.session, self.config = session, config
        self._started_at_s = time.monotonic()
        self._report_written = False
        self._initialized = False
        self._closed = False
        self._iterator = None
        self.collider_policy = collider_policy_for_mode(
            config.run.mode,
            pack_version=getattr(config.run, "collider_pack_version", None),
        )
        self._offline = config.run.mode == "offline"
        self._offline_vla = offline_vla(config.run.mode, source_factory)
        self.recorder = EpisodeRecordingController(self)
        self.reporter = EpisodeReporter(
            self, summarize=_parallel_helpers.ResourceMeter.summarize_values
        )
        self.rollout_runner = RolloutRunner(self)
        self.clock = self.rollout_runner.resolve_run_clock()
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
        self.planning_geometry_cache = None
        # Fix the action period at startup instead of resolving configuration every physics step.
        self.control_steps = round(config.environment.simulation.physics_hz / config.run.control_hz)
        self.output = Path(config.run.output)
        self.cancelled = set()
        self.stop = threading.Event()
        self.slots = []
        self.video_writer = None
        self.frames = None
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

    def reset(self, *, seeds=None, env_ids=None):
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
            isinstance(i, (bool, np.bool_))
            or not isinstance(i, (int, np.integer))
            or not 0 <= i < len(self.seeds)
            for i in ids
        ):
            raise ValueError("env_ids must be unique valid environment indices")
        values = [self.seeds[i] for i in ids] if seeds is None else list(seeds)
        if len(values) != len(ids) or any(
            isinstance(seed, (bool, np.bool_))
            or not isinstance(seed, (int, np.integer))
            or seed < 0
            for seed in values
        ):
            raise ValueError("one nonnegative integer seed is required per reset environment")
        if getattr(self.config, "layout", None) is not None and any(
            seed != self.seeds[0] for seed in values
        ):
            raise ValueError("reset cannot replace the seed of a frozen evaluation layout")
        if not self._initialized and ids != list(range(len(self.seeds))):
            raise ValueError("first reset must initialize every environment")
        return ids, values

    @staticmethod
    def _entity_rebuild_signature(entity, normalize_entity=None):
        if entity.role in {"movable", "movable_container"} and entity.parameters:
            params = {k: v for k, v in entity.parameters.items() if k != "initial_orientation_wxyz"}
            if normalize_entity is not None:
                params = normalize_entity(entity, params)
            return (entity.entity_id, entity.role, entity.asset_id, params)
        return (entity.entity_id, entity.role, entity.asset_id, entity.parameters)

    @staticmethod
    def _import_rebuild_signature(config, spec):
        imports = getattr(config.environment, "scene", {}).get("imports", ())
        anchors = {item["position_entity"] for item in imports if "position_entity" in item}
        positions = {
            e.entity_id: tuple(e.position) for e in spec.entities if e.entity_id in anchors
        }
        return imports, positions

    def _reset(self, *, seeds=None, env_ids=None):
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
                self.renderer.drain(on_frame=self.record_frame, use_finish_time=not self._offline)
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
                spec = self._scene_for_episode(config, task.scene_spec())
                if self.collider_policy.uses_realtime_colliders:
                    self.collider_policy.validate_scene(
                        spec.entities, getattr(config.environment, "scene", {}).get("imports", ())
                    )
                normalize_old = slot.task.normalize_rebuild_entity
                normalize_new = task.normalize_rebuild_entity
                old = tuple(
                    self._entity_rebuild_signature(e, normalize_old) for e in slot.original.entities
                )
                new = tuple(self._entity_rebuild_signature(e, normalize_new) for e in spec.entities)
                old_robots = tuple(e for e in slot.original.entities if e.role == "robot")
                new_robots = tuple(e for e in spec.entities if e.role == "robot")
                # An imported fixture can change its layer or anchor independently of objects.
                if (
                    old != new
                    or old_robots != new_robots
                    or (
                        not self._offline
                        and slot.config is not None
                        and slot.config is not config
                        and self._import_rebuild_signature(slot.config, slot.original)
                        != self._import_rebuild_signature(config, spec)
                    )
                ):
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
                self.reporter.archive_before_reset(slot)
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
                    for key in pending_chunk_ids(slot.actions):
                        self._action_records.pop(key, None)
                    slot.actions.reset()
                    if hasattr(slot.actions, "reset_limit_statistics"):
                        slot.actions.reset_limit_statistics()
                    elif hasattr(slot.actions, "controllers"):
                        for controller in slot.actions.controllers.values():
                            controller.reset_limit_statistics()
                if slot.motion is not None:
                    slot.motion.cancel(reason="reset")
        if initialized_before:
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
                slot.metrics = self.reporter.new_episode_metrics(config)
                slot.first_success_s = None
                slot.rollout_eval_count = 0
                slot.reward_delivered = False
                slot.terminal_state = {}
                slot.terminal_proprio = None
                slot.terminal_images = {}
                slot.terminal_frame_time = None
                slot.local_contact_pairs.clear()
                if slot.index not in changed:
                    fast_reset_hook = task.on_fast_reset
                    ox, oy, oz = slot.offset
                    named_arms = len(getattr(slot.world, "robots", ())) > 1
                    for e in spec.entities:
                        if e.role not in {"movable", "movable_container"}:
                            continue
                        obj = slot.world.scene.objects.get(e.entity_id)
                        if obj is None:
                            continue
                        if fast_reset_hook is not None:
                            fast_reset_hook(slot, obj, e)
                        world_pos = (
                            float(e.position[0]) + ox,
                            float(e.position[1]) + oy,
                            float(e.position[2]) + oz,
                        )
                        quat = e.parameters.get("initial_orientation_wxyz", (1.0, 0.0, 0.0, 0.0))
                        obj.spec = replace(
                            obj.spec,
                            position=world_pos,
                            parameters={**obj.spec.parameters, "initial_orientation_wxyz": quat},
                        )
                        cur_es = slot.world.scene.entity_specs.get(e.entity_id)
                        if cur_es is not None:
                            slot.world.scene.entity_specs[e.entity_id] = replace(
                                cur_es,
                                position=world_pos,
                                parameters={
                                    **cur_es.parameters,
                                    "initial_orientation_wxyz": quat,
                                },
                            )
                        if named_arms:
                            slot.world.scene.set_initial_pose(e.entity_id, world_pos, quat)
                slot.world.reset()
                appearance_rebuilt = slot.world.appearance is None
                slot.world.reset_appearance()
                appearance = slot.world.appearance
                selection, roots = previous_appearance[slot.index]
                current_roots = appearance._render_roots() if appearance is not None else set()
                appearance_changed = appearance is not None and appearance.selection != selection
                appearance_overlaps = bool(
                    render_paths
                    and any(
                        r == p or r.startswith(p + "/") or p.startswith(r + "/")
                        for r in (roots | current_roots)
                        for p in render_paths
                    )
                )
                if (
                    appearance_changed
                    or appearance_overlaps
                    or (appearance_rebuilt and len(getattr(slot.world, "robots", ())) > 1)
                ):
                    render_paths.update(roots)
                    render_paths.update(current_roots)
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
            phases["restore_state_s"] = (
                time.monotonic() - phase_started - phases["planning_scene_s"]
            )
        phase_started = time.monotonic()
        if self.renderer is not None:
            reload_lock_fd = None
            if initialized_before and render_paths:
                import fcntl

                uid = os.getuid() if hasattr(os, "getuid") else "default"
                gpu_tag = self._gpu_reload_lock_tag()
                lock_path = Path(f"/tmp/ruabench_gpu_reload_{uid}_{gpu_tag}.lock")
                reload_lock_fd = lock_path.open("w")
                fcntl.flock(reload_lock_fd.fileno(), fcntl.LOCK_EX)
            try:
                self.sim.forward()
                if render_paths:
                    export = self.output / "renderer" / f"reset-{uuid4().hex}.usdc"
                    self.sim.stage.GetRootLayer().Export(str(export))
                    appearance = self.slots[0].world.appearance if len(self.slots) == 1 else None
                    material_reload_root = (
                        f"{appearance.namespace}/Appearance"
                        if (
                            not changed
                            and appearance is not None
                            and 0 in previous_appearance
                            and appearance.selection != previous_appearance[0][0]
                        )
                        else None
                    )
                    if material_reload_root is not None:
                        self.renderer.reload(
                            export,
                            render_paths,
                            self._render_paths(),
                            appearance_root=material_reload_root,
                        )
                    else:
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
                if reload_lock_fd is not None:
                    # Let live sibling workers flush queued frames on the shared GPU
                    # before releasing the reload mutex to the next resetting worker.
                    time.sleep(0.25)
            finally:
                if reload_lock_fd is not None:
                    import fcntl

                    try:
                        fcntl.flock(reload_lock_fd.fileno(), fcntl.LOCK_UN)
                    finally:
                        reload_lock_fd.close()
        phases["render_refresh_s"] = time.monotonic() - phase_started
        seeds_now = list(self.seeds)
        for i in ids:
            slot = self.slots[i]
            slot.result = TaskResult(TaskStatus.RUNNING)
            seeds_now[i] = slot.seed
            mask[i] = True
            if initialized_before:
                self.reporter.capture_eval_layout(slot)
            self.reporter.save_reset_sample(slot)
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
            self.slots[i].metrics.controller = self.rollout_runner.controller_name()
        if self.profiled:
            phases["total_s"] = duration
            phases["changed_worlds"] = len(changed)
            self.reset_timings.append(phases)
        if initialized_before:
            self.reset_wall_s = getattr(self, "reset_wall_s", 0.0) + duration
        else:
            self.initialization_wall_s = duration
        multi_arm = len(getattr(self.slots[0].world, "robots", {})) > 1
        if reset_epoch is not None and not multi_arm:
            # Rebase a stopped batch after episode reports and caller idle time.
            # Partial reset of a live batch excludes only its reset transaction.
            self.clock.rebase_after_reset(
                had_active=had_active,
                reset_wall_s=duration,
                sim_time_s=self.steps / self.config.environment.simulation.physics_hz,
            )
        info = self.reporter.info()
        info.update(
            reset_mask=mask,
            reset_wall_time_s=duration,
            reset_scope="shared_simulation" if changed else "selected_state",
            reset_pause_env_ids=np.arange(len(self.slots), dtype=np.int64),
        )
        if reset_epoch is not None and multi_arm:
            # Multi-arm reset includes observation and reporting before restarting a full batch.
            completed = time.monotonic()
            self.clock.rebase_after_reset(
                had_active=continuing,
                reset_wall_s=completed - reset_started,
                sim_time_s=self.steps / self.config.environment.simulation.physics_hz,
                now_wall_s=completed,
            )
        return observation, info

    def _scene_for_episode(self, config, spec):
        if getattr(config, "layout", None) is not None:
            self._verify_eval_scene(config, spec)
        return spec

    def _verify_eval_scene(self, config, spec):
        if getattr(config, "layout", None) is not None:
            from ruabench.runner.recording.eval_layout import verify_scene

            protocol = getattr(config, "layout_protocol", None) or {}
            verify_scene(
                config.layout,
                spec,
                self.output,
                cross_embodiment=protocol.get("overlay") is not None,
            )

    def observe(self, *, _transport=False):
        if not self._initialized:
            raise RuntimeError("reset must precede observation")

        if self._offline and self.renderer is not None:
            self.renderer.drain(on_frame=self.record_frame, use_finish_time=not self._offline)
            self.sync_render_frame()
        proprio = [
            slot.terminal_proprio
            if not slot.active and slot.terminal_proprio is not None
            else self._slot_proprio(slot)
            for slot in self.slots
        ]

        def stack(rows):
            return {
                key: stack([row[key] for row in rows])
                if isinstance(value, dict)
                else np.stack([row[key] for row in rows])
                for key, value in rows[0].items()
            }

        obs = {
            "proprio": stack(proprio),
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

    def step(self, action):
        return self.chunk_step(_expand_step_action(action))

    def chunk_step(self, actions):
        raise RuntimeError(
            "chunk_step is a caller-side method; the simulation owner services its command queue"
        )

    def finish(self):
        """End manual action input and return the final step tuple."""
        raise RuntimeError("finish is a caller-side method")

    def close(self):
        if self._closed:
            return None
        self.stop.set()
        if self.epoch is not None and not self.wall_s:
            self.wall_s = self.clock.elapsed_wall_s()
        errors = self._cleanup()
        if self.epoch is not None and (
            not getattr(self, "_report_written", False)
            or errors
            or getattr(self, "video_writer", None) is not None
        ):
            # A retained run reports before encoder drain; persist final counters after close.
            self.reporter.write_report(
                getattr(self, "_report_started_at_s", getattr(self, "_started_at_s", self.epoch)),
                errors,
            )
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

    def build(self):
        from omegaconf import OmegaConf

        settings = self.config.environment
        _, runtime_settings = self.create_simulation_context(
            settings,
            enable_queries=any(
                task.requires_scene_queries or task.scene_spec().rays for task in self.tasks
            ),
            configure_renderer=False,
        )
        for i, (seed, task, config) in enumerate(zip(self.seeds, self.tasks, self.episode_configs)):
            out = self.output / f"env_{i}"
            out.mkdir()
            env = OmegaConf.create(OmegaConf.to_container(config.environment, resolve=True))
            env.simulation.device = runtime_settings.simulation.device
            env.rendering.gpu_id = runtime_settings.rendering.gpu_id
            env.rendering.appearance.seed = seed
            config.write(out / "resolved.yaml")
            env.output_dir = str(out)
            world = self.create_world(env)
            world.measure_arm_contacts = task.measure_arm_contacts
            original = self._scene_for_episode(config, task.scene_spec())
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
                metrics=self.reporter.new_episode_metrics(config),
                config=config,
            )
            self.slots.append(slot)
        poses = self._build_world_batch(settings)
        self._initialize_and_warmup_slots(
            settings,
            emit_factory=lambda slot: (
                lambda e, s=slot: self.event(s, **e) if e["type"] != "joint_target" else None
            ),
        )
        if settings.camera.enabled:
            self._build_renderer(
                settings,
                poses,
                max_pending=self.rollout_runner.render_capacity(),
                submission_phase_s=(
                    settings.rendering.get("submission_phase_s")
                    if self.config.run.mode == "realtime"
                    else None
                ),
            )
            if getattr(self, "collection_readiness", False) and len(self.slots) == 1:
                self.reporter.record_readiness()
        for slot in self.slots:
            self.reporter.capture_eval_layout(slot)
        if self.factory is not None or self._manual or self.command_bridge is not None:
            self.build_action_controllers()
        self._configure_solver()

    def _sample_episode_language(self, task, seed):
        return sample_episode_language(task, seed)

    def _reset_background_clutter(self, task, context):
        from ruabench.task.shared.background_clutter import reset_background_clutter

        reset_background_clutter(task, context)

    def policy_observation(self, slot, now):
        """Capture public RGB-D and robot feedback for policy and interactive clients."""
        # Draining the renderer can publish a final image after the last physics tick.
        # The image buffers, camera poses and capture timestamps share this receipt.
        frame = getattr(self.renderer, "last", None) or {}
        captured_sim_s = frame.get("sim_time_s", frame.get("time_s", self.frame_time))
        frames = {"external": self.renderer.snapshot(slot.index)}
        if self.renderer.wrist_frame is not None:
            for view in self.renderer.view_names:
                if view != "external":
                    frames[view] = self.renderer.snapshot(slot.index, view)
        robots = getattr(slot.world, "robots", None) or {
            slot.world.robot.robot_id: slot.world.robot
        }
        arm_states = slot.state.get("robots") or {slot.world.robot.robot_id: slot.state["robot"]}
        specs = getattr(slot.world, "entity_specs", {})
        robot_samples = {}
        wave01_meta = None
        for name, robot in robots.items():
            sample = {
                "robot_id": name,
                "joint_names": list(robot.joint_names),
                "positions": list(robot.arm_positions()),
                "state": copy.deepcopy(arm_states[name]),
            }
            if (entity := specs.get(name)) is not None:
                sample["base_pose"] = {
                    "position_m": entity.position,
                    "orientation_wxyz": entity.parameters.get(
                        "initial_orientation_wxyz", (1, 0, 0, 0)
                    ),
                }
            if len(robots) <= 1 and arm_states[name].get("profile") in {
                "fr3_sharpa",
                "fr3_sharpa_wave01",
            }:
                limits = list(robot.hand_joint_limits)
                sample["episode_seed"] = slot.seed
                sample["hand_joint_limits_rad"] = limits
                wave01_meta = (slot.seed, list(limits))
            robot_samples[name] = sample
        request = {
            "instruction": episode_instruction(slot.task),
            "task_description": task_language(slot.task).description,
            "control_hz": self.config.run.control_hz,
            "env_step": self.steps - slot.start_step,
            "env_id": slot.index,
            "episode_id": slot.episode_id,
            "request_id": slot.request_id,
            "sim_time_s": now,
            "captured_sim_time_s": captured_sim_s,
            "observed_s": time.monotonic(),
            "frame_capture_started_s": frame.get(
                "snapshot_s", getattr(getattr(self, "camera", None), "capture_started_s", None)
            ),
            "robots": robot_samples,
            "frames": frames,
        }
        if wave01_meta is not None:
            request["episode_seed"], request["hand_joint_limits_rad"] = wave01_meta
        if frame.get("cameras"):
            request["cameras"] = {
                name: {
                    "frame_id": frame["frame_id"],
                    "sim_time_s": captured_sim_s,
                    "pose": metadata["poses"][slot.index],
                }
                for name, metadata in frame["cameras"].items()
            }
        if self.renderer.depth_buffers is not None:
            depth_frames = {"external": self.renderer.snapshot_depth(slot.index)}
            if self.renderer.wrist_frame is not None:
                for view in self.renderer.view_names:
                    if view != "external":
                        depth_frames[view] = self.renderer.snapshot_depth(slot.index, view)
            request["depth_frames"] = depth_frames
            request["depth_units"] = "m"
        return request

    def _initialize(self):
        self.validate_devices()
        for seed, config in zip(self.seeds, self.episode_configs):
            task = self._create_task(seed, config)
            if self.collider_policy.uses_realtime_colliders:
                self.collider_policy.validate_scene(
                    task.scene_spec().entities,
                    getattr(config.environment, "scene", {}).get("imports", ()),
                )
            self.tasks.append(task)
        from omegaconf import OmegaConf

        launch_config = OmegaConf.create(
            OmegaConf.to_container(self.config.environment, resolve=True)
        )
        gpu_physics = launch_config.simulation.device.startswith("cuda:")
        owner = self.device_roles["physics" if gpu_physics else "renderer"]
        launch_config.rendering.gpu_id = owner["rtx_gpu_index"]
        launch_config.camera.enabled = (
            bool(getattr(self, "in_process_camera_views", ()))
            and self.config.environment.camera.enabled
        )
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
        self.clock.shift_epoch(duration)

    def run(self, *, _retain=False):
        if self.factory is not None:
            from ruabench.runner.policy_client import run_policy

            return run_policy(self, retain=_retain)
        return self.rollout_runner.run(
            _retain=_retain,
            resource_meter=_parallel_helpers.ResourceMeter,
        )

    def _post_barrier_timeout_s(self):
        # A peer can still be rendering long after an early terminal event.
        # Give it the remaining episode time before allowing GPU teardown.
        grace = 35.0
        if self.clock is None or self.clock.offline or self.clock.epoch is None:
            return grace
        run = self.config.run
        steps = getattr(run, "max_env_steps", None)
        duration = (
            steps / self.config.environment.simulation.physics_hz
            if steps is not None
            else run.max_sim_time_s
        )
        remaining = self.clock.wall_duration_for(duration) - self.clock.elapsed_wall_s()
        return grace + max(0.0, remaining)

    def _cleanup(self):
        if self._closed:
            return []
        self._closed = True
        cleanup_errors = []
        # A manual SDK step can be suspended inside the shared host lock.
        # Release it before announcing completion or requesting exclusive teardown.
        iterator = getattr(self, "_iterator", None)
        if iterator is not None:
            self._iterator = None
            try:
                iterator.close()
            except Exception as exc:
                cleanup_errors.append(f"rollout cleanup: {exc}")
        end = (
            announce_host_end(self.stop)
            if self.command_bridge is not None and self.epoch is not None
            else None
        )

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
                self.renderer.drain(on_frame=self.record_frame, use_finish_time=not self._offline)
            except Exception as exc:
                cleanup_errors.append(f"renderer drain before cleanup: {exc}")
        if self.command_bridge is not None:
            try:
                self.rollout_runner.finish_command_bridge()
            except Exception as exc:
                cleanup_errors.append(f"controller cleanup: {exc}")
        interrupted = None
        try:
            sync_epoch_barrier("post", timeout_s=self._post_barrier_timeout_s())
        except Exception as exc:
            cleanup_errors.append(f"epoch barrier cleanup coordination: {exc}")
        except BaseException as exc:
            interrupted = exc
        if getattr(self, "_owns_gc_pause", False):
            gc.enable()
            self._owns_gc_pause = False
        if getattr(self, "_owns_gc_freeze", False):
            gc.unfreeze()
            self._owns_gc_freeze = False
        # Never hold the cross-process lock across a peer barrier or video shutdown.
        heavy = self.renderer is not None or any(slot.iks for slot in self.slots)
        coordinate = (heavy or end is not None) and interrupted is None
        with (
            (
                host_activity(cleanup=True, wait_s=45.0, end=end) if coordinate else nullcontext()
            ) as epoch,
            _gpu_cleanup_slot(epoch=epoch) if coordinate else nullcontext(),
        ):
            for slot in self.slots:
                for ik in slot.iks.values():
                    try:
                        self.session.close_one(ik)
                    except Exception as exc:
                        slot_error(slot, f"IK cleanup: {exc}")
                slot.iks.clear()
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

    def sync_render_frame(self):
        frame = self.renderer.last
        if frame is not None:
            self.frames = self.renderer.frame
            self.frame_time = frame["sim_time_s"]
            self.camera.capture_started_s = frame["snapshot_s"]
            self.camera.capture_finished_s = frame["finished_s"]
            self.record_frame(frame)

    def visual_observation_ready(self):
        guard = self._realtime_guard
        return (
            guard is None
            or self.renderer is None
            or guard.image_ready(self.renderer.last, time.monotonic())
        )

    def _resolve_run_clock(self):
        return self.clock

    def _start_render_recording(self):
        return self.recorder.start_render_recording()

    def start_recording(self):
        return self.recorder.start_recording()

    def record_frame(self, frame, *, terminal_only=False):
        return self.recorder.record_frame(frame, terminal_only=terminal_only)

    def record_model_usage(self, episode_id, **entry):
        return self.reporter.record_model_usage(episode_id, **entry)

    def finish_slot(self, slot, outcome, valid=True):
        return self.reporter.finish_slot(slot, outcome, valid)

    def invalidate_remaining(self, error, *, reason=None):
        return self.reporter.invalidate_remaining(error, reason=reason)

    def stop_action_source(self, slot):
        return self.rollout_runner.stop_action_source(slot)

    def receive(self):
        return self.rollout_runner.receive()

    def loop(self):
        return self.rollout_runner.loop()
