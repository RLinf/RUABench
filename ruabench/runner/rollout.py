"""Drive physics, control scheduling, realtime guards, and per-episode clocks."""

from __future__ import annotations

import gc
import math
import os
import signal
import threading
import time
import traceback
from contextlib import nullcontext
from dataclasses import asdict, dataclass, field
from pathlib import Path

from ruabench.core import fast_flags as _FAST_FLAGS
from ruabench.core.clock import RealtimeOverrun as RealtimeOverrun
from ruabench.core.clock import SimulationClock
from ruabench.core.resources import pins_simulation_cpu, simulation_cpu_affinity
from ruabench.runner.peer_activity import host_activity, wait_for_host_start
from ruabench.runner.recording.reporting import result_at_task_deadline
from ruabench.runner.scoring_batch import DEFAULT_BATCH_MODE, batch_enabled
from ruabench.task.shared.scoring import task_score_weights


@dataclass
class _TimingSignal:
    warning_s: float
    grace_s: float
    reason: str
    peak_s: float = 0.0
    started_s: float | None = None
    intervals: list[dict] = field(default_factory=list)

    @property
    def hard_s(self):
        return self.warning_s + self.grace_s

    def remaining_grace_s(self, now_s):
        if self.started_s is None:
            return float("inf")
        return max(0.0, self.started_s + self.grace_s - now_s)

    def check(self, value_s, now_s):
        self.peak_s = max(self.peak_s, value_s)
        if value_s <= self.warning_s:
            if self.started_s is not None:
                self._end(now_s, "recovered")
            return
        if self.started_s is None:
            self.started_s = now_s
            self.intervals.append({"started_s": now_s, "peak_s": value_s})
        else:
            interval = self.intervals[-1]
            interval["peak_s"] = max(interval["peak_s"], value_s)
        if value_s > self.hard_s:
            self._end(now_s, "hard_limit")
            raise RealtimeOverrun(self.reason, value_s, self.hard_s)
        if self.remaining_grace_s(now_s) <= 0:
            duration_s = now_s - self.started_s
            self._end(now_s, "sustained_overrun")
            raise RealtimeOverrun(self.reason, duration_s, self.grace_s)

    def _end(self, now_s, outcome):
        self.intervals[-1].update(duration_s=now_s - self.started_s, outcome=outcome)
        self.started_s = None

    def report(self, epoch, now_s):
        incidents = []
        for interval in self.intervals:
            entry = interval.copy()
            started_s = entry.pop("started_s")
            entry["wall_offset_s"] = max(0.0, started_s - epoch)
            if "duration_s" not in entry:
                entry.update(duration_s=max(0.0, now_s - started_s), outcome="episode_ended")
            incidents.append(entry)
        return {
            "warning_s": self.warning_s,
            "hard_s": self.hard_s,
            "peak_s": self.peak_s,
            "incidents": incidents,
        }


class RealtimeGuard:
    def __init__(self, *, lag_warning_s, image_warning_s, grace_s):
        self.clock = _TimingSignal(lag_warning_s, grace_s, "realtime_clock_overrun")
        self.image = _TimingSignal(image_warning_s, grace_s, "realtime_image_timeout")
        self.grace_s = grace_s
        self.enabled = False

    @property
    def soft_lag_s(self):
        return self.clock.warning_s

    @property
    def soft_image_s(self):
        return self.image.warning_s

    @property
    def hard_lag_s(self):
        return self.clock.hard_s

    @property
    def hard_image_s(self):
        return self.image.hard_s

    def check_lag(self, lag_s, now_s):
        if self.enabled:
            self.clock.check(lag_s, now_s)

    def check_image(self, age_s, now_s):
        if self.enabled:
            self.image.check(age_s, now_s)

    def remaining_lag_grace_s(self, now_s):
        return self.clock.remaining_grace_s(now_s)

    def remaining_image_grace_s(self, now_s):
        return self.image.remaining_grace_s(now_s)

    def exclude_setup(self, duration_s):
        # The environment advances its pacing epoch by this same untimed duration.
        for timing_signal in (self.clock, self.image):
            for incident in timing_signal.intervals:
                incident["started_s"] += duration_s
            if timing_signal.started_s is not None:
                timing_signal.started_s += duration_s

    def clear_history(self):
        for timing_signal in (self.clock, self.image):
            timing_signal.started_s = None
            timing_signal.intervals.clear()
            timing_signal.peak_s = 0.0

    def image_ready(self, frame, now_s):
        return not self.enabled or (
            self.image.started_s is None
            and frame is not None
            and now_s - frame["snapshot_s"] <= self.image.warning_s
        )

    def report(self, epoch, now_s):
        return {
            "grace_s": self.grace_s,
            "clock": self.clock.report(epoch, now_s),
            "image": self.image.report(epoch, now_s),
        }


def sync_epoch_barrier(phase: str, *, timeout_s: float = 180.0):
    bdir = os.environ.get("RUABENCH_EPOCH_BARRIER_DIR")
    cnt_s = os.environ.get("RUABENCH_EPOCH_BARRIER_COUNT")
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
        if (
            (root / "abort").exists()
            or len(list(root.glob(f"{phase}_*"))) >= cnt
            or (phase == "pre" and any(root.glob("post_*")))
        ):
            break
        time.sleep(0.015)


class RolloutRunner:
    """Own physics stepping, control pacing, command-bridge servicing, and episode execution."""

    def __init__(self, env):
        self.env = env
        mode = os.getenv("RUABENCH_SCORING_BATCH", DEFAULT_BATCH_MODE)
        # Validate mode eagerly even when config omits task_id or environments.
        batch_enabled(None, mode)
        self._scoring_batch_mode = mode
        self._scoring_batch_disabled = mode.strip().lower() in {"off", "0", ""}

    def _slot_batch_enabled(self, slot) -> bool:
        if self._scoring_batch_disabled:
            return False
        task_id = getattr(getattr(slot, "task", None), "task_id", None)
        if not task_id:
            config = getattr(self.env, "config", None)
            environments = getattr(config, "environments", ())
            index = getattr(slot, "index", None)
            if isinstance(index, int) and 0 <= index < len(environments):
                task_id = getattr(environments[index], "task_id", None)
            if not task_id:
                task_id = getattr(config, "task_id", None)
        return batch_enabled(task_id, self._scoring_batch_mode)

    def resolve_eval_decimation(self):
        env = self.env
        decimation = self.evaluation_decimation()
        env.eval_decimation = decimation
        env.effective_eval_decimation = decimation
        return decimation

    def step_physics(self, dt, *, substeps=1):
        """Advance the shared simulation for `substeps` physics steps, then refresh state once."""
        env = self.env
        batch = getattr(env.interactive_scene, "_ruabench_rigid_state", None)
        substep_slots = env.slots if substeps > 1 else ()
        windows = {}
        if not self._scoring_batch_disabled and 1 < substeps <= 10:
            for slot in env.slots:
                if (
                    slot.active
                    and slot.task.begin_score_window is not None
                    and self._slot_batch_enabled(slot)
                ):
                    window = slot.task.begin_score_window(substeps)
                    if window is not None:
                        windows[id(slot)] = window
        # Sensors and force-limited hand control run at the physics rate. The
        # final step is sampled by _update_state together with the full scene.
        tactile_robots = tuple(
            robot
            for slot in substep_slots
            for robot in getattr(slot.world, "robots", {}).values()
            if getattr(robot, "_tactile_sensor", None) is not None
        )
        v2_flags_active = _FAST_FLAGS.begin_step_physics_flags()
        try:
            for sub in range(substeps):
                if sub > 0:
                    for slot in env.slots:
                        if slot.active:
                            sub_now = (env.steps - getattr(slot, "start_step", 0)) * dt
                            if (
                                slot.actions is not None
                                and (
                                    slot.actions.chunks
                                    or slot.actions.started
                                    or getattr(slot.actions, "has_tactile_hold", False)
                                )
                                and hasattr(slot.actions, "step_substep_targets")
                            ):
                                slot.actions.step_substep_targets(sub_now)
                            elif slot.motion is not None and hasattr(
                                slot.motion, "step_joint_target"
                            ):
                                slot.motion.step_joint_target(sub_now)
                        if hasattr(slot.world, "control_robots"):
                            slot.world.control_robots(write=False)
                        else:
                            slot.world.robot.control(write=False)
                if substeps > 1:
                    for slot in env.slots:
                        if not slot.active:
                            continue
                        hook = slot.task.step_substep_forces
                        if hook is not None:
                            if len(getattr(slot.world, "robots", ())) > 1:
                                slot.world.scene._ruabench_robots = slot.world.robots
                            window = windows.get(id(slot)) if windows else None
                            if window is None or not window.process_only:
                                hook(slot.world.scene, dt)
                        elif sub > 0 and slot.substep_wrenches:
                            for obj, force_n, torque_nm in slot.substep_wrenches:
                                body = obj.body
                                if getattr(body, "_ruabench_refresh_batched_wrench_pose", False):
                                    body.update(dt)
                                obj.apply_wrench(force_n, torque_nm)
                env.interactive_scene.write_data_to_sim()
                if batch is not None and hasattr(batch, "invalidate_substep_cache"):
                    batch.invalidate_substep_cache()
                env.sim.step(render=False)
                env.steps += 1
                if substeps > 1:
                    if sub < substeps - 1:
                        for robot in tactile_robots:
                            robot.record_tactile_substep(dt)
                        if batch is not None and hasattr(batch, "accumulate_substep_contacts"):
                            batch.accumulate_substep_contacts()
                    elif (
                        batch is not None
                        and hasattr(batch, "populate_live_contacts")
                        and any(
                            slot.active
                            and (id(slot) in windows or slot.task.step_substep_events is not None)
                            for slot in env.slots
                        )
                    ):
                        batch.populate_live_contacts()
                    for slot in env.slots:
                        if not slot.active:
                            continue
                        # A hook can read the just-completed step's collider pairs.
                        window = windows.get(id(slot)) if windows else None
                        event_hook = (
                            window.capture if window is not None else slot.task.step_substep_events
                        )
                        if event_hook is not None:
                            event_hook(slot.world.scene, dt, (env.steps - slot.start_step) * dt)
                        if sub < substeps - 1 and slot.world.scene.contact_pairs is not None:
                            advance = getattr(
                                slot.world.scene.contact_pairs, "advance_substep", None
                            )
                            if advance is not None:
                                advance((env.steps + 1) * dt, dt=dt)
            for window in windows.values():
                window.finish(dt)
            env._update_state(dt, process_dt=dt * substeps)
            for slot in env.slots:
                slot.world.steps = env.steps
        finally:
            if v2_flags_active:
                _FAST_FLAGS.end_step_physics_flags()

    def stop_action_source(self, slot):
        """Hold the current pose and grip while physics and judging continue."""
        if getattr(slot, "action_source_stopped", False):
            return
        slot.action_source_stopped = True
        slot.in_flight = False
        slot.pending = None
        if slot.actions is not None:
            slot.actions.cancel(preserve_grip=True)
        elif slot.motion is not None:
            slot.motion.cancel(reason="action_source_stopped")

    def policy_factory(self):
        env = self.env
        return env._policy_router.factory if env._policy_router is not None else env.factory

    def controller_name(self):
        env = self.env
        if env._policy_router is not None:
            return "policy"
        if env.command_bridge is not None:
            return "interactive"
        if env._manual:
            return "sdk"
        return "policy" if env.factory is not None else "none"

    def receive_control(self):
        env = self.env
        if env.command_bridge is not None:
            if env._policy_router is not None:
                env._policy_router.apply_metrics(env.slots)
            env.command_bridge.service(env)

    def _image_budget(self):
        run = self.env.config.run
        return self.env.clock.image_age_budget_s(run.max_lag_s, run.get("max_image_age_s"))

    def render_capacity(self):
        config = self.env.config.environment
        hz = config.camera.frequency_hz
        guard = self.env._realtime_guard
        if config.rendering.get("render_pool") and not (guard and guard.grace_s):
            return max(1, int(hz * self._image_budget()))
        budget = guard.hard_image_s if guard is not None else self._image_budget()
        return max(1, math.ceil(hz * budget) + 1)

    def check_image_age(self):
        """Check the oldest unpublished snapshot, including the last frame of an episode."""
        guard = self.env._realtime_guard
        if guard is None or not guard.enabled:
            return
        renderer = self.env.renderer
        now = time.monotonic()
        try:
            guard.check_image(renderer.pending_age(now), now)
        except RealtimeOverrun:
            renderer.dump_worker_stacks()
            raise

    def poll_renderer(self):
        env = self.env
        if env._offline:
            env.renderer.poll(on_frame=env.record_frame)
            env.renderer.pending_age(time.monotonic())
            return
        env.renderer.poll(before_publish=self.check_image_age, on_frame=env.record_frame)
        self.check_image_age()

    def wait_for_render_capacity(self, tick_deadline_s):
        if tick_deadline_s is None:
            return
        renderer = self.env.renderer
        guard = self.env._realtime_guard
        if guard is not None and (not guard.enabled or not guard.grace_s):
            guard = None
        while renderer.full:
            self.poll_renderer()
            now_s = time.monotonic()
            if guard is not None:
                guard.check_lag(now_s - tick_deadline_s, now_s)
            if not renderer.full:
                break
            oldest_s = renderer.oldest_pending_s
            if guard is None:
                remaining_s = min(tick_deadline_s, oldest_s + self._image_budget()) - now_s
                if remaining_s <= 0:
                    return
            else:
                remaining_s = min(
                    tick_deadline_s + guard.hard_lag_s - now_s,
                    oldest_s + guard.hard_image_s - now_s,
                    guard.remaining_lag_grace_s(now_s),
                    guard.remaining_image_grace_s(now_s),
                )
                lag_warning_s = tick_deadline_s + guard.soft_lag_s
                image_warning_s = oldest_s + guard.soft_image_s
                if lag_warning_s >= now_s:
                    remaining_s = min(remaining_s, math.nextafter(lag_warning_s, math.inf) - now_s)
                if image_warning_s >= now_s:
                    remaining_s = min(
                        remaining_s, math.nextafter(image_warning_s, math.inf) - now_s
                    )
                # Crossing a strict bound can require one additional clock tick.
                remaining_s = max(remaining_s, math.nextafter(now_s, math.inf) - now_s)
            renderer.wait_for_frame(remaining_s)

    def receive(self):
        env = self.env
        video_writer = getattr(env, "video_writer", None)
        on_control_tick = (
            env.renderer is not None or video_writer is not None
        ) and env.steps % env.control_steps == 0
        if video_writer is not None and (env._offline or on_control_tick):
            video_writer.poll()
        if env.renderer is not None:
            oldest = env.renderer.oldest_pending_s
            if (
                env._offline
                or on_control_tick
                or (oldest is not None and time.monotonic() - oldest >= 0.016)
            ):
                previous = env.renderer.received
                self.poll_renderer()
                if env._offline or env.renderer.received != previous:
                    env.sync_render_frame()
        self.receive_control()

    def handle_action_error(self, slot):
        env = self.env
        actions = getattr(slot, "actions", None)
        if getattr(actions, "error_code", None) == "infrastructure":
            slot.infrastructure_error = actions.error
            env.finish_slot(slot, "infrastructure_invalid", False)
        elif env.command_bridge is None or not env.command_bridge.recover_action_error(env, slot):
            slot.metrics.method_failure = True
            env.finish_slot(slot, "agent_invalid_action", False)

    def wait_offline_inputs(self):
        env = self.env
        planning_started = {}
        reply_deadline = (
            time.monotonic() + env._offline_vla_reply_timeout_s
            if getattr(env, "_offline_vla", False)
            else None
        )

        def end_pause(slot, key):
            started, event = planning_started.pop(key)
            env.event(
                slot,
                type="planning_pause_ended",
                **event,
                wall_time_s=time.monotonic() - started,
                motion_status=slot.motion.status,
                stopped=env.stop.is_set(),
            )

        try:
            while not env.stop.is_set():
                waiting = False
                self.receive()
                for slot in env.slots:
                    if not slot.active:
                        continue
                    motion = slot.motion
                    if motion.status == "planning":
                        key = (slot.index, motion.sequence)
                        if key not in planning_started:
                            wall_budget = float(
                                os.environ.get(
                                    "RUABENCH_OFFLINE_PLANNING_TIMEOUT_S",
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
                            env.event(slot, type="planning_pause_started", **event)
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
                            slot.world_state, control_boundary=env.steps % env.control_steps == 0
                        )
                        if actions.error:
                            self.handle_action_error(slot)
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
                if env.command_bridge is not None:
                    waiting |= env.command_bridge.waiting_for_input(env)
                if not waiting:
                    return
                env.stop.wait(0.001)
        finally:
            for key in list(planning_started):
                end_pause(env.slots[key[0]], key)

    def wait_for_control(self, deadline):
        """Keep receiving images while waiting, without advancing physics or releasing plans."""
        env = self.env
        waited = False
        while not env.stop.is_set():
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return waited
            waited = True
            if env.renderer is None:
                env.stop.wait(remaining)
                return waited
            if env.renderer.wait_for_frame(remaining):
                self.poll_renderer()
                env.sync_render_frame()
        return waited

    def evaluation_decimation(self):
        env = self.env
        simulation = env.config.environment.simulation
        return max(
            1,
            simulation.physics_hz
            // (getattr(simulation, "eval_hz", None) or simulation.physics_hz),
        )

    def resolve_run_clock(self, run_cfg=None):
        env = self.env
        if env.clock is not None:
            return env.clock
        if run_cfg is None:
            run_cfg = env.config.run
        default_mode = "offline" if env._offline else "realtime"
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
        return SimulationClock(
            mode=mode,
            time_scale=time_scale,
            preset=preset,
        )

    def finish_unavailable_agents(self):
        env = self.env
        worker = env._policy_router.start() if env._policy_router is not None else None
        for index, error in getattr(worker, "ready", {}).get("initialization_errors", {}).items():
            slot = env.slots[index]
            if slot.active:
                slot.infrastructure_error = f"policy initialization: {error}"
                slot.metrics.start = None
                env.finish_slot(slot, "infrastructure_invalid", False)

    def iterations(self, *, resume=False):
        env = self.env
        # Collect SDK startup cycles, refresh initial images, then start episode timing.
        setup_started = time.monotonic()
        profiled = env.profiled
        started = time.perf_counter() if profiled else 0.0
        collected = gc.collect() if not resume else 0
        if env._manual and not env._owns_gc_freeze and not gc.get_freeze_count():
            gc.freeze()
            env._owns_gc_freeze = True
        if profiled:
            env.startup_gc = {"collected": collected, "elapsed_s": time.perf_counter() - started}
        if env.renderer is not None and not resume:
            for slot in env.slots:
                task = slot.task
                if not task.frame_processors:
                    commands = task.visual_commands_at_capture
                    if commands is not None:
                        slot.world.apply_devices(commands(slot.state))
            frame_processors = env.render_frame_processors()
            env.renderer.wait_initial(
                env.render_poses(),
                visuals=env.render_visuals(),
                on_frame=env.record_frame,
                frame_processors=frame_processors,
            )
            env._mark_visuals_synced()
            env.sync_render_frame()
        if env.config.run.mode == "realtime" and gc.isenabled():
            # SDK startup/reset/close collect explicitly; keep cyclic scans outside timed stepping.
            gc.disable()
            env._owns_gc_pause = True
        self.finish_unavailable_agents()
        for slot in env.slots:
            if slot.active:
                slot.metrics.controller = self.controller_name()
        lock_wait_s = 15.0
        deadline = None
        if not resume:
            bridge = env.command_bridge
            warmup = getattr(bridge, "prepare_planners", None)
            if warmup is not None:
                warmup(env)
            elif bridge is not None:
                bridge.prepare(env)
            world = getattr(env.slots[0], "world", None)
            timeout_s = 600.0 if len(getattr(world, "robots", {})) > 1 else 210.0
            if warmup is not None and env.config.run.mode == "realtime":
                # Do not block another group's teardown while waiting for warmup.
                deadline = wait_for_host_start(timeout_s=timeout_s)
                if deadline is not None:
                    lock_wait_s = min(lock_wait_s, max(0.0, deadline - time.monotonic()))
        # Take the shared lock before this GPU's pre-start barrier. All peers can
        # enter the barrier together once a neighboring teardown has finished.
        with host_activity(cleanup=False, wait_s=lock_wait_s):
            if not resume:
                if deadline is not None:
                    timeout_s = max(0.0, deadline - time.monotonic())
                sync_epoch_barrier("pre", timeout_s=timeout_s)
                if warmup is not None:
                    # Publishing metadata lets the client issue its first time-bounded RPC.
                    # Keep the wait for slower peers inside the startup budget.
                    bridge.prepare(env)

            # Bridge preparation launches a second cuRobo worker. It needs the full
            # slot mask until it has selected its own CPUs.
            pin = pins_simulation_cpu(env)
            with simulation_cpu_affinity() if pin else nullcontext():
                yield from self._timed_iterations(resume, setup_started)

    def _timed_iterations(self, resume, setup_started):
        env = self.env
        profiled = env.profiled
        if not resume:
            env.clock.start()
            if env._manual:
                # The SDK caller may already have worked from its reset observation.
                env._exclude_setup_from_active_clocks(env.epoch - setup_started)
            for slot in env.slots:
                if slot.active and (not env._manual or slot.metrics.start is None):
                    slot.metrics.start = env.epoch
        else:
            env._finish_setup(setup_started)
        env.frame_time = getattr(env, "frame_time", 0.0)
        self.resolve_eval_decimation()
        dt = 1 / env.config.environment.simulation.physics_hz
        tactile_feedback = getattr(env.config.environment.simulation, "tactile_feedback", False)
        guard = env._realtime_guard
        if guard is not None:
            guard.enabled = True
        max_steps = getattr(env.config.run, "max_env_steps", None)
        if max_steps is None:
            max_steps = round(env.config.run.max_sim_time_s / dt)
        offline = env.config.run.mode == "offline"
        control = round(1 / (dt * env.config.run.control_hz))
        env.control_steps = control
        camera_steps = round(1 / (dt * env.config.environment.camera.frequency_hz))
        if not resume:
            env.steps = 0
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
                env.timings.setdefault(name, [])
        fast_tick_20hz = _FAST_FLAGS.fast_tick_20hz()
        while not env.stop.is_set() and any(s.active for s in env.slots):
            iteration_started = time.perf_counter() if profiled else 0.0
            receive_duration = decision_duration = wait_duration = 0.0
            capture_duration = record_duration = 0.0
            now = env.steps * dt
            started = time.perf_counter() if profiled else 0.0
            self.receive()
            if offline:
                self.wait_offline_inputs()
            if profiled:
                receive_duration += time.perf_counter() - started
            started = time.perf_counter() if profiled else 0.0
            waited = True
            if not offline:
                waited = self.wait_for_control(env.clock.deadline_for(now))
            if profiled:
                wait_duration = time.perf_counter() - started
            if env.steps % control == 0:
                started = time.perf_counter() if profiled else 0.0
                if fast_tick_20hz and not offline and waited is False:
                    self.receive_control()
                else:
                    self.receive()
                if profiled:
                    receive_duration += time.perf_counter() - started
                decision_started = time.perf_counter() if profiled else 0.0
                for slot in env.slots:
                    if slot.episode_id in env.cancelled:
                        env.finish_slot(slot, "client_aborted")
                if profiled:
                    decision_duration = time.perf_counter() - decision_started
            if env.stop.is_set():
                return
            started = time.perf_counter() if profiled else 0.0
            for slot in env.slots:
                if slot.active:
                    if slot.actions and (slot.actions.started or slot.actions.chunks):
                        # The post-physics update already prepared this sample's targets.
                        # Only control boundaries may activate another action before a step.
                        if env.steps % control == 0:
                            slot.actions.update(slot.world_state, control_boundary=True)
                        else:
                            slot.actions._prepare(slot.world_state)
                        if slot.actions.error:
                            self.handle_action_error(slot)
                    elif slot.motion is not None:
                        slot.motion.update(slot.state)
            substeps = env.effective_eval_decimation
            if substeps > 1:
                rem_ctrl = control - (env.steps % control)
                rem_cam = camera_steps - (env.steps % camera_steps)
                rem_max = min(
                    (
                        max_steps - (env.steps - slot.start_step)
                        for slot in env.slots
                        if slot.active
                    ),
                    default=substeps,
                )
                substeps = max(1, min(substeps, rem_ctrl, rem_cam, rem_max))
            if substeps > 1:
                env._update_controls(dt * substeps, physics_dt=dt, substeps=substeps)
            else:
                env._update_controls(dt)
            if env.stop.is_set() or not any(slot.active for slot in env.slots):
                return
            if profiled:
                env.timings["controller_update_s"].append(time.perf_counter() - started)
            started = time.perf_counter() if profiled else 0.0
            if substeps > 1:
                self.step_physics(dt, substeps=substeps)
            else:
                self.step_physics(dt)
            if profiled:
                env.timings["physics_s"].append(time.perf_counter() - started)
            started = time.perf_counter() if profiled else 0.0
            for slot in env.slots:
                if not slot.active:
                    continue
                at_limit = env.steps - slot.start_step >= max_steps
                run_to_terminal = slot.task.run_to_task_terminal
                task_deadline = at_limit and (run_to_terminal or slot.action_source_stopped)
                # Task predicates use the current pairs. Accumulated history is
                # copied when the episode is finished or archived.
                result = slot.result = env.snapshot_slot(
                    slot, include_contact_history=False, evaluate=True
                )
                slot.rollout_eval_count = getattr(slot, "rollout_eval_count", 0) + 1
                track_subtasks = getattr(slot.metrics, "track_subtasks", False)
                first_success = result.status == "success" and slot.first_success_s is None
                if track_subtasks or first_success:
                    evaluated_wall = time.monotonic()
                    if track_subtasks:
                        slot.metrics.observe_subtasks(
                            result,
                            slot.state["sim_time_s"],
                            evaluated_wall,
                            task_score_weights(slot.task),
                        )
                    if first_success:
                        slot.first_success_s = (env.steps - slot.start_step) * dt
                        slot.metrics.first_success = evaluated_wall
                if slot.actions is not None and (
                    slot.actions.active is not None
                    or slot.actions.chunks
                    or (tactile_feedback and getattr(slot.actions, "has_tactile_hold", False))
                ):
                    slot.actions.update(slot.world_state, control_boundary=False)
                    if slot.actions.error and env.command_bridge is not None and not task_deadline:
                        if result.status != "running":
                            env.finish_slot(slot, str(result.status))
                        else:
                            self.handle_action_error(slot)
                if task_deadline:
                    result = slot.result = result_at_task_deadline(result)
                terminal = result.status != "running"
                if not terminal and at_limit:
                    env.finish_slot(slot, "timeout")
                if terminal:
                    env.finish_slot(slot, str(result.status))
                    env.event(
                        slot,
                        type="task_finished",
                        sim_time_s=env.steps * dt,
                        result=asdict(result),
                    )
            if profiled:
                env.timings["snapshot_s"].append(time.perf_counter() - started)
            final_frame = len(env.slots) == 1 and not env.slots[0].active
            if env.renderer is not None and (env.steps % camera_steps == 0 or final_frame):
                started = time.perf_counter() if profiled else 0.0
                if offline:
                    # Offline capture applies backpressure without consuming simulation time.
                    env.renderer.drain(on_frame=env.record_frame, use_finish_time=not env._offline)
                    env.sync_render_frame()
                env.project_capture_visuals(dt)
                capacity_deadline = None
                if not offline:
                    # A full render queue and the step loop share the same pacing clock.
                    next_step = env.steps if guard is not None and guard.grace_s else env.steps + 1
                    capacity_deadline = env.clock.deadline_for(next_step * dt)
                self.wait_for_render_capacity(capacity_deadline)
                env.submit_render_frame(env.steps * dt)
                env.sync_render_frame()
                if profiled:
                    capture_duration = time.perf_counter() - started
                    env.timings["capture_s"].append(capture_duration)
                started = time.perf_counter() if profiled else 0.0
                for slot in env.slots:
                    if not slot.active:
                        continue
                    env.event(
                        slot,
                        type="state",
                        sim_time_s=env.steps * dt,
                        entity_positions={
                            name: data["position"] for name, data in slot.state["entities"].items()
                        },
                        joint_pos=slot.state["robot"]["joint_pos"],
                        lag_s=env.clock.lag_s(env.steps * dt),
                    )
                if profiled:
                    record_duration = time.perf_counter() - started
                    env.timings["record_s"].append(record_duration)
            if profiled:
                elapsed = time.perf_counter() - iteration_started
                accounted = (
                    receive_duration
                    + decision_duration
                    + wait_duration
                    + env.timings["controller_update_s"][-1]
                    + env.timings["physics_s"][-1]
                    + env.timings["snapshot_s"][-1]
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
                    env.timings[name].append(value)
            tick_done = time.monotonic()
            lag = env.clock.lag_s(env.steps * dt, now_wall_s=tick_done)
            if not offline:
                env.max_lag_s = max(env.max_lag_s, lag)
            if profiled:
                env.timings["lag_s"].append(lag)
            if guard is not None and any(slot.active for slot in env.slots):
                guard.check_lag(lag, tick_done)
            yield
        env.wall_s = env.clock.elapsed_wall_s()

    def loop(self):
        env = self.env
        if env._iterator is None:
            env._iterator = self.iterations(resume=env.epoch is not None)
        for _ in env._iterator:
            pass
        env._iterator = None

    def run(self, *, _retain, resource_meter):
        env = self.env
        env._single_use_run = not _retain
        manual_handoff = env._manual
        if not env._initialized:
            env.output.mkdir(parents=True, exist_ok=True)
            if any(env.output.iterdir()):
                raise ValueError("output directory must be empty")
            env.config.write(env.output / "resolved.yaml")
            env.resource_meter = resource_meter() if env.profiled else None
        started = time.monotonic()
        env.wall_s = 0.0
        scene_frozen = False
        in_loop = False
        prev_sigterm = None
        if threading.current_thread() is threading.main_thread() and signal.getsignal(
            signal.SIGTERM
        ) in (signal.SIG_DFL, None):

            def _on_sigterm(*_):
                env.cancel()
                if not in_loop:
                    raise KeyboardInterrupt("SIGTERM received during initialization")

            prev_sigterm = signal.signal(signal.SIGTERM, _on_sigterm)
        try:
            if not env._initialized:
                env._initialize()
            env._manual = False
            if env._owns_gc_freeze or not gc.get_freeze_count():
                setup_started = time.monotonic()
                gc.collect()
                if not env._owns_gc_freeze or manual_handoff:
                    # Retain the SDK graph across same-scene resets. Later
                    # episode allocations remain collectable until close.
                    gc.freeze()
                    if _retain:
                        env._owns_gc_freeze = True
                    scene_frozen = not env._owns_gc_freeze
                env._finish_setup(setup_started)
            if manual_handoff and env.renderer is not None:
                setup_started = time.monotonic()
                env.renderer.drain(on_frame=env.record_frame, use_finish_time=not env._offline)
                frame_processors = env.render_frame_processors()
                env.renderer.wait_initial(
                    env.render_poses(),
                    sim_time_s=env.steps / env.config.environment.simulation.physics_hz,
                    visuals=env.render_visuals(),
                    on_frame=env.record_frame,
                    frame_processors=frame_processors,
                )
                env._mark_visuals_synced()
                env.sync_render_frame()
                env._finish_setup(setup_started)
            if getattr(env.config, "save_layout", False):
                for slot in env.slots:
                    if slot.active:
                        env.finish_slot(slot, "layout_captured")
            else:
                in_loop = True
                self.loop()
        except RealtimeOverrun as exc:
            env.reporter.invalidate_overrun(exc)
            (env.output / "failure.txt").write_text(traceback.format_exc())
        except Exception as exc:
            env.invalidate_remaining(f"{type(exc).__name__}: {exc}")
            (env.output / "failure.txt").write_text(traceback.format_exc())
        finally:
            if prev_sigterm is not None:
                signal.signal(signal.SIGTERM, prev_sigterm)
            if env._realtime_guard is not None:
                env._realtime_guard.enabled = False
            if env.epoch is not None and not env.wall_s:
                env.wall_s = env.clock.elapsed_wall_s()
            if scene_frozen:
                gc.unfreeze()
            if _retain and env._policy_router is not None:
                self.finish_command_bridge()
            cleanup_errors = [] if _retain else env._cleanup()
        return env.reporter.write_report(started, cleanup_errors)

    def finish_command_bridge(self):
        env = self.env
        try:
            env.command_bridge.finish(env)
        finally:
            if env._policy_router is not None:
                env._policy_router.close()
                env._policy_router.apply_metrics(env.slots)
