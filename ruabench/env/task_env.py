"""Unified simulation-session, world-lifecycle, and task environment base class."""

from __future__ import annotations

import gc
import os
from dataclasses import dataclass, field, replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from uuid import uuid4

import numpy as np

from ruabench.core.config import get_task_registry
from ruabench.core.language import sample_episode_language
from ruabench.core.resources import simulation_worker_scope
from ruabench.core.state import local_prim_path
from ruabench.env.camera.render import scene_sync
from ruabench.env.observation import projection as observation_projection
from ruabench.env.robot import controllers as robot_controllers
from ruabench.env.robot.state import localize_robot_positions
from ruabench.env.scene.backgrounds import (
    disable_room_background_physics as disable_room_background_physics,
)
from ruabench.env.scene.objects import translate_entity_state
from ruabench.env.scene.physics.contacts import localize_contacts
from ruabench.env.scene.state import localize_rays
from ruabench.env.session import CudaDevices as CudaDevices
from ruabench.env.session import SimulationSession as SimulationSession
from ruabench.env.simulation import SimulationSettings as SimulationSettings
from ruabench.env.simulation import advance_processes, refresh_scene
from ruabench.env.simulation import settle_worlds as settle_worlds
from ruabench.env.simulation import verify_physics_settings as verify_physics_settings
from ruabench.env.world import IsaacWorld as IsaacWorld

__all__ = [
    "CudaDevices",
    "IsaacWorld",
    "SimulationSession",
    "SimulationSettings",
    "TaskEnv",
    "TaskSlot",
    "disable_room_background_physics",
    "settle_worlds",
    "verify_physics_settings",
]


@dataclass(slots=True)
class TaskSlot:
    """Own one environment slot's pure task, world, motion, control, and state."""

    index: int
    seed: int
    task: Any
    world: Any
    original: Any
    output: Path
    config: Any = field(default=None, kw_only=True)
    offset: tuple[float, float, float] = field(default=(0.0, 0.0, 0.0), kw_only=True)
    episode_id: str = field(default_factory=lambda: uuid4().hex, kw_only=True)
    active: bool = field(default=True, kw_only=True)
    valid: bool = field(default=True, kw_only=True)
    infrastructure_error: str | None = field(default=None, kw_only=True)
    infrastructure_reason: str | None = field(default=None, kw_only=True)
    outcome: str = field(default="running", kw_only=True)
    state: dict = field(default_factory=dict, kw_only=True)
    world_state: dict = field(default_factory=dict, kw_only=True)
    local_contact_pairs: dict[str | tuple[str, ...] | None, Any] = field(
        default_factory=dict, kw_only=True
    )
    motion: Any = field(default=None, kw_only=True)
    actions: Any = field(default=None, kw_only=True)
    iks: dict = field(default_factory=dict, kw_only=True)
    sharpa_render_dir: str | None = field(default=None, kw_only=True)
    result: Any = field(default=None, kw_only=True)
    start_step: int = field(default=0, kw_only=True)
    substep_wrenches: tuple = field(default=(), kw_only=True)

    @property
    def ik(self):
        return self.iks.get("default")

    @ik.setter
    def ik(self, value):
        if value is None:
            self.iks.pop("default", None)
        else:
            self.iks["default"] = value


class TaskEnv:
    """Cohesive simulation environment base: session, worlds, tasks, robot control, and stepping."""

    WARMUP_PHYSICS_STEPS = 20
    GPU_BROADPHASE = "SAP"

    session: SimulationSession | None = None
    sim: Any = None
    interactive_scene: Any = None
    gpu_physics: bool = False
    physics_threads: int | None = None
    tensor_device: str | None = None
    solver_settings: Any = None
    initial_settle_steps: int = 0
    actual_gpu_dynamics: bool | None = None
    actual_physics_threads: int | None = None
    actual_broadphase: str | None = None
    command_bridge = None
    factory = None
    _client = False
    _manual = False
    _offline = False
    collider_policy = None
    resource_meter = None
    renderer = None
    device_roles = None
    gpu_inventory = None
    slots: list[Any]
    steps: int = 0

    def __init__(
        self,
        *,
        session: SimulationSession | None = None,
        sim: Any = None,
        interactive_scene: Any = None,
        gpu_physics: bool = False,
        physics_threads: int | None = None,
    ) -> None:
        self.session = session
        self.sim = sim
        self.interactive_scene = interactive_scene
        self.gpu_physics = gpu_physics
        self.physics_threads = physics_threads
        self._owns_session = False

    # --- Simulation session and world lifecycle ---

    @classmethod
    def resolve_device_roles(cls, requested: dict[str, int]):
        """Resolve visible CUDA and RTX device roles using SimulationSession rules."""
        return CudaDevices.resolve_roles(requested)

    @classmethod
    def create_simulation_cfg(cls, settings, *, enable_queries=False, configure_renderer=True):
        """Build an Isaac SimulationCfg from environment settings."""
        return SimulationSettings.build(
            settings,
            enable_queries=enable_queries,
            configure_renderer=configure_renderer,
        )

    def create_simulation_context(
        self,
        settings,
        *,
        enable_queries: bool = False,
        configure_renderer: bool = False,
        gpu_physics: bool | None = None,
    ):
        """Construct the shared SimulationContext and configure GPU dynamics/broadphase."""
        from isaaclab.sim import SimulationContext
        from omegaconf import OmegaConf

        runtime_settings = OmegaConf.create(OmegaConf.to_container(settings, resolve=True))
        use_gpu = (
            settings.simulation.device.startswith("cuda")
            if gpu_physics is None
            else bool(gpu_physics)
        )
        self.gpu_physics = use_gpu
        if use_gpu:
            # Surface velocity needs host contact modification; keep DirectGPU off.
            runtime_settings.simulation.device = "cpu"
        self.sim = SimulationContext(
            self.create_simulation_cfg(
                runtime_settings,
                enable_queries=enable_queries,
                configure_renderer=configure_renderer,
            )
        )
        if use_gpu:
            physics = self.sim.get_physics_context()
            physics.enable_gpu_dynamics(True)
            # Small batches benefit from CPU collision candidate generation while
            # dynamics retain the requested GPU solver.
            physics.set_broadphase_type(self.GPU_BROADPHASE)
        self.tensor_device = str(self.sim.device)
        return self.sim, runtime_settings

    def create_world(self, env_config, *, session: SimulationSession | None = None) -> IsaacWorld:
        """Create an IsaacWorld and register ownership with the active SimulationSession."""
        owner = self.session if session is None else session
        world = IsaacWorld(env_config, collider_policy=self.collider_policy)
        return owner.own(world) if owner is not None else world

    def configure_solver(self, env_config=None):
        """Apply PhysX solver batch settings to the active SimulationContext."""
        config = self.config.environment if env_config is None else env_config
        self.solver_settings = SimulationSettings.apply_solver_settings(self.sim, config)
        return self.solver_settings

    def _configure_solver(self):
        return self.configure_solver()

    def verify_physics_settings(
        self,
        *,
        expected_physics_threads: int | None = None,
        expected_gpu_dynamics: bool | None = None,
        gpu_broadphase: str | None = None,
    ) -> dict[str, Any]:
        """Verify active PhysX solver, thread count, and broadphase against configuration."""
        if expected_physics_threads is None:
            expected_physics_threads = getattr(self.session, "effective_physics_threads", None)
            if isinstance(expected_physics_threads, (bool, np.bool_)) or not isinstance(
                expected_physics_threads, (int, np.integer)
            ):
                expected_physics_threads = self.physics_threads
        actual = verify_physics_settings(
            self.sim,
            expected_gpu_dynamics=(
                self.gpu_physics if expected_gpu_dynamics is None else expected_gpu_dynamics
            ),
            expected_physics_threads=expected_physics_threads,
            gpu_broadphase=self.GPU_BROADPHASE if gpu_broadphase is None else gpu_broadphase,
        )
        self.actual_gpu_dynamics = actual["actual_gpu_dynamics"]
        self.actual_physics_threads = actual["actual_physics_threads"]
        self.actual_broadphase = actual["actual_broadphase"]
        return actual

    def _verify_physics_settings(self):
        return self.verify_physics_settings()

    def disable_room_background_physics(self, namespaces=None) -> None:
        """Ensure visual-only RoomBackground scenery has authored physics attributes disabled."""
        if namespaces is None:
            namespaces = [slot.world.namespace for slot in getattr(self, "slots", ())]
        disable_room_background_physics(self.sim.stage, namespaces)

    def _disable_room_background_physics(self):
        self.disable_room_background_physics()

    def settle_worlds(self, worlds, all_worlds=None, *, update_state) -> int:
        """Apply the upstream reset settling interval without advancing task time."""
        self.initial_settle_steps = settle_worlds(
            self.sim,
            self.interactive_scene,
            worlds,
            all_worlds,
            update_state=update_state,
        )
        return self.initial_settle_steps

    def _settle_worlds(self, slots):
        """Apply the upstream reset settling interval without advancing task time."""
        return TaskEnv.settle_worlds(
            self,
            [slot.world for slot in slots],
            [slot.world for slot in self.slots],
            update_state=self._update_state,
        )

    def rebuild_world_batch(self, worlds, specs, changed):
        """Rebuild changed worlds in place inside the shared SimulationContext and scene."""
        return IsaacWorld.rebuild_batch(
            worlds,
            specs,
            changed,
            shared_sim=self.sim,
            scene=self.interactive_scene,
        )

    def _update_state(self, dt, *, advance_process=True, process_dt=None):
        """Refresh the final physics substep before advancing task processes."""
        refresh_scene(self.interactive_scene, dt)
        if self.config.environment.simulation.get("tactile_feedback", False):
            for slot in self.slots:
                for robot in slot.world.robots.values():
                    robot.record_tactile_step()
        if advance_process:
            advance_processes(
                self.interactive_scene, self.slots, dt if process_dt is None else process_dt
            )

    def step_sim(self, *, render: bool = False) -> None:
        """Write buffered scene commands and advance one physics simulation step."""
        self.interactive_scene.write_data_to_sim()
        self.sim.step(render=render)

    def _before_sim_reset(self):
        """Invoke task-declared pre-reset stage/sensor bindings."""
        for slot in self.slots:
            hook = slot.task.before_sim_reset
            if hook is not None:
                hook(slot)

    # --- Task lifecycle and scene orchestration ---

    def _offline_manual_sdk(self) -> bool:
        return bool(
            self._offline and self._manual and self.factory is None and self.command_bridge is None
        )

    def validate_devices(self):
        """Use the same visible CUDA/RTX mapping as ordinary session startup."""
        requested = {"renderer": self.render_gpu}
        pool = self.config.environment.rendering.get("render_pool", ())
        requested.update((f"renderer_{i}", worker.gpu) for i, worker in enumerate(pool[1:], 1))
        device = self.config.environment.simulation.device
        if device != "cpu":
            requested["physics"] = int(device.split(":")[1])
        motion_device = self.config.environment.robot.motion.device
        if (self.factory is not None or self.command_bridge is not None) and motion_device:
            requested["planner"] = int(motion_device.split(":")[1])
        if self.device_roles is not None and all(
            role in self.device_roles and self.device_roles[role]["cuda_ordinal"] == ordinal
            for role, ordinal in requested.items()
        ):
            return
        self.gpu_inventory, self.device_roles = self.resolve_device_roles(requested)

    def _create_task(self, seed, config=None):
        config = self.config if config is None else config
        task = get_task_registry().create_task(config.task_id, config.runtime_task)
        if task._initial_episode_seed != seed:
            task.sample_episode(seed)
        return task

    def _build_world_batch(self, settings, *, spawn_cameras: bool = True):
        """Build the batched Isaac scene, verify PhysX ordering, and spawn cameras."""
        from ruabench.env.camera import CameraManager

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
        if spawn_cameras:
            self.camera = self.session.own(CameraManager(settings.camera))
            self.camera.spawn_batch(poses)
        self._before_sim_reset()
        self._disable_room_background_physics()
        self.sim.reset()
        self._verify_physics_settings()
        self._verify_batch_ordering()
        return poses

    def _verify_batch_ordering(self):
        """Verify PhysX batched body, contact, and robot prim paths match slot routing."""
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
        for arm_id, arm0 in self.slots[0].world.robots.items():
            shared_art = arm0.articulation
            if shared_art is not None and all(
                arm_id in s.world.robots and s.world.robots[arm_id].articulation is shared_art
                for s in self.slots
            ):
                arm_paths = [s.world.robots[arm_id].prim_path for s in self.slots]
                if list(shared_art.root_physx_view.prim_paths) != arm_paths:
                    raise RuntimeError(
                        f"batched robot ordering for {arm_id} does not match environment routing"
                    )

    def _initialize_and_warmup_slots(self, settings, *, emit_factory=None):
        """Initialize robots/scenes, warm physics kernels, reset tasks, and settle worlds."""
        from omegaconf import OmegaConf

        from ruabench.env.planner.executor import MotionExecutor

        dt = self.sim.get_physics_dt()
        warmup_rng_states = {slot.index: slot.task.rng.getstate() for slot in self.slots}
        eval_hz = (
            getattr(settings.simulation, "eval_hz", settings.simulation.physics_hz)
            or settings.simulation.physics_hz
        )
        settle_max_gap = max(0.02, 1.5 / eval_hz)
        for slot in self.slots:
            world = slot.world
            world.initialize_robots(dt)
            world.scene.initialize(dt)
            world.reset()
            self._reset_task(slot)
            emit = emit_factory(slot) if emit_factory is not None else None
            slot.motion = MotionExecutor(
                world.robot,
                None,
                None,
                OmegaConf.to_container(settings.robot.motion, resolve=True),
                emit=emit,
                settle_max_gap=settle_max_gap,
            )
            self.snapshot_slot(slot)
        # Warm physics kernels before the timed episode, then restore the sampled state.
        for _ in range(self.WARMUP_PHYSICS_STEPS):
            for slot in self.slots:
                slot.world.control_robots(write=False)
            self.step_sim(render=False)
            self._update_state(dt)
        for slot in self.slots:
            slot.world.reset()
            slot.task.rng.setstate(warmup_rng_states[slot.index])
            self._reset_task(slot)
        self._settle_worlds(self.slots)
        if settings.simulation.get("tactile_feedback", False):
            for slot in self.slots:
                for robot in slot.world.robots.values():
                    robot.reset_tactile_peaks()
        for slot in self.slots:
            self.snapshot_slot(slot)
            self._project_reset_visuals(slot)

    def _rebuild_worlds(self, candidates, changed):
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
        paths = self.rebuild_world_batch(
            [slot.world for slot in self.slots],
            specs,
            changed,
        )
        self.interactive_scene._ruabench_process_objects = None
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

    def _gpu_reload_lock_tag(self):
        from ruabench.env.camera.render.material_reload import gpu_reload_lock_tag

        return gpu_reload_lock_tag(
            getattr(self, "config", None),
            getattr(self, "render_gpu", None),
            getattr(self, "device_roles", None),
        )

    def _sample_episode_language(self, task, seed):
        return sample_episode_language(task, seed)

    def _reset_background_clutter(self, task, context):
        """Restore sampled background clutter poses without importing task modules."""
        record = getattr(task, "sampled", {}).get("background_clutter", {})
        for item in record.get("objects", ()):
            context.set_initial_pose(
                item["entity_id"], item["position_m"], item["orientation_wxyz"]
            )

    def _refresh_sim_state_for_reset(self):
        self.sim.forward()
        self._update_state(self.sim.get_physics_dt(), advance_process=False)

    def _reset_task(self, slot):
        from ruabench.env.scene.objects import SceneObject

        task = slot.task
        if task.before_task_reset is not None:
            task.before_task_reset(slot, self._refresh_sim_state_for_reset)

        # Restore dynamic roots before task-specific initialization, including same-seed resets.
        for obj in slot.world.scene.objects.values():
            if obj.__class__ is SceneObject and obj.body is not None:
                obj.set_pose(
                    obj.spec.position,
                    obj.spec.parameters.get("initial_orientation_wxyz", (1, 0, 0, 0)),
                )
        context = SimpleNamespace(
            episode_id=slot.episode_id,
            robot_contact_metadata=(
                {
                    "contact_link_names": robot.finger_links,
                    "contact_link_groups": robot.contact_link_groups,
                }
                if (robot := getattr(slot.world, "robot", None)) is not None
                and getattr(robot, "contact_link_groups", None)
                else None
            ),
            entity_specs={
                entity.entity_id: (
                    replace(
                        entity,
                        prim_path=local_prim_path(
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
            toolbox_runtime_adapter=getattr(slot.world.scene, "toolbox_runtime_adapter", None),
        )
        task.reset(context, task.rng)
        if task.after_task_reset is not None:
            task.after_task_reset(slot, self._refresh_sim_state_for_reset)
        slot.world.scene._substep_robot_contacts = context.robot_contact_metadata
        slot.world.scene.read_substep_finger_mid_position = getattr(
            robot, "read_substep_finger_mid_position", None
        )
        slot.world.scene.read_substep_gripper_width = lambda arm: slot.world.robots[
            arm
        ].read_substep_gripper_width()
        should_cast = task.should_cast_rays
        scene_mgr = slot.world.scene
        if (
            should_cast is not None
            and getattr(scene_mgr, "rays", None)
            and not getattr(scene_mgr, "_ruabench_lazy_rays_wrapped", False)
        ):
            orig_get_ray_results = scene_mgr.get_ray_results

            def _lazy_get_ray_results(entities=None, robot_state=None, *, ray_ids=None, lazy=False):
                if entities is not None and not should_cast(entities):
                    return {}
                return orig_get_ray_results(entities, robot_state, ray_ids=ray_ids, lazy=lazy)

            scene_mgr.get_ray_results = _lazy_get_ray_results
            scene_mgr._ruabench_lazy_rays_wrapped = True
        self._sample_episode_language(task, slot.seed)
        self._reset_background_clutter(task, context)
        batch = getattr(self.interactive_scene, "_ruabench_rigid_state", None)
        if batch is not None:
            batch.data = type(batch.data)(batch.view, batch.bodies[0].device)
            batch.refresh(0.0)

    @staticmethod
    def _project_reset_visuals(slot):
        commands = slot.task.visual_commands_at_reset
        if commands is not None:
            slot.world.apply_devices(commands(slot.state))

    # --- Robot action controllers & IK ---

    def _refresh_motion(self, slot):
        return robot_controllers._refresh_motion(self, slot)

    @property
    def action_spec(self):
        return robot_controllers.action_spec(self)

    def _finish_manual_actions(self):
        return robot_controllers._finish_manual_actions(self)

    def _submit_chunk(self, payload):
        return robot_controllers._submit_chunk(self, payload)

    def _submit_arm_chunks(self, payload):
        return robot_controllers._submit_arm_chunks(self, payload)

    def _update_controls(self, dt, *, physics_dt=None, substeps=1):
        return robot_controllers._update_controls(
            self, dt, physics_dt=physics_dt, substeps=substeps
        )

    def apply_action(self, slot, payload):
        return robot_controllers.apply_action(self, slot, payload)

    def build_action_controllers(self, *, emit=None):
        with simulation_worker_scope(self):
            return robot_controllers.build_action_controllers(self, emit=emit)

    def _start_action_ik(self, slot, arm_id, config):
        from ruabench.env.planner.curobo import (
            ProcessIK,
            SharedIKHandle,
            SharedIKWorker,
            model_identity,
        )

        robot = slot.world.robots[arm_id]
        desc = robot.description()
        if len(slot.world.robots) > 1:
            for existing in slot.iks.values():
                if (
                    isinstance(existing, SharedIKHandle)
                    and not existing.worker.closed
                    and model_identity(existing.robot)[1:] == model_identity(desc)[1:]
                ):
                    ik = self.session.own(existing.worker.handle(desc))
                    slot.iks[arm_id] = ik
                    return ik
            output = slot.output / arm_id
            output.mkdir(parents=True, exist_ok=True)
            if directory := getattr(slot, "sharpa_render_dir", None):
                config = dict(config, _sharpa_render_dir=directory)
            worker = SharedIKWorker(config, desc, output)
            ik = self.session.own(worker.handle(desc))
        else:
            output = slot.output
            output.mkdir(parents=True, exist_ok=True)
            ik = self.session.own(ProcessIK(config, desc, output))
            worker = ik
        try:
            with simulation_worker_scope():
                worker.start(current=robot.arm_positions())
        except (OSError, RuntimeError) as error:
            self.session.close_one(ik)
            raise RuntimeError(f"could not start IK for {arm_id}: {error}") from error
        slot.iks[arm_id] = ik
        if self.resource_meter is not None:
            self.resource_meter.pids.add(ik.process.pid)
        return ik

    # --- Observation projection & rendering ---

    def _slot_proprio(self, slot):
        return observation_projection._slot_proprio(self, slot)

    def _robot_observation(self, slot, arm_id=None):
        return observation_projection._robot_observation(self, slot, arm_id)

    def _view_observation(self, slot, view):
        return observation_projection._view_observation(self, slot, view)

    @property
    def observation_spec(self):
        return observation_projection.observation_spec(self)

    def _build_renderer(self, settings, poses, *, max_pending, submission_phase_s):
        from ruabench.env.camera import CameraMounts

        with simulation_worker_scope(self):
            output = self.output / "renderer"
            output.mkdir()
            self.sim.forward()
            paths = self._render_paths()
            if CameraMounts.wrist_views(settings.camera):
                self.camera.bind_wrist_parents(
                    (slot.world for slot in self.slots), poses, paths, self.render_poses()
                )
            self.sim.stage.GetRootLayer().Export(str(output / "stage.usda"))
            self.renderer = self.session.own(
                self._create_renderer(output, paths, poses, max_pending, submission_phase_s)
            )
            if self.resource_meter is not None:
                self.resource_meter.pids.update(self.renderer.worker_pids)
            processors = self.render_frame_processors()
            self.frames = self.renderer.wait_initial(
                self.render_poses(),
                warmup=True,
                visuals=self.render_visuals(),
                frame_processors=processors,
            )
            self._start_render_recording()

    def _create_renderer(self, output, paths, poses, max_pending, submission_phase_s):
        from ruabench.env.camera import CameraMounts
        from ruabench.env.camera.render import Renderer

        config = self.config.environment
        pool = config.rendering.get("render_pool", ())
        workers = [
            (self.device_roles["renderer" if i == 0 else f"renderer_{i}"], worker.get("cpus", ()))
            for i, worker in enumerate(pool)
        ] or [(self.device_roles["renderer"], ())]
        grouped = (
            len(workers) == 1
            and os.environ.get("RUABENCH_EXPERIMENTAL_GROUP_RGBD_VIEWS", "0") == "1"
            and CameraMounts.can_group_rgbd_views(
                config.camera,
                len(self.slots),
                has_frame_processors=any(
                    not getattr(processor, "supports_grouped_rgbd_views", False)
                    for slot in self.slots
                    for processor in slot.task.frame_processors
                ),
            )
        )
        return Renderer(
            config,
            output,
            paths,
            poses,
            workers=workers,
            max_pending=max_pending,
            group_rgbd_views=grouped,
            submission_phase_s=submission_phase_s,
        )

    def _render_paths(self):
        paths, self.render_indices = scene_sync.collect_paths(
            self.interactive_scene, self.sim.stage
        )
        return paths

    def render_poses(self):
        return scene_sync.collect_poses(self.interactive_scene, self.render_indices)

    def render_visuals(self):
        visuals, _ = scene_sync.collect_visuals(self.visual_objects)
        return visuals

    def _mark_visuals_synced(self):
        if self.renderer is not None and self.renderer.visual_revisions is not None:
            self.renderer.visual_revisions.remember(self.visual_objects)

    def submit_render_frame(self, sim_time_s):
        """Freeze the task visuals and remember only updates accepted by the renderer."""
        processors = self.render_frame_processors()
        visuals, pending = scene_sync.collect_visuals(
            self.visual_objects, self.renderer.visual_revisions
        )
        self.renderer.submit(
            self.render_poses(),
            sim_time_s,
            visuals=visuals,
            frame_processors=processors,
        )
        if pending is not None:
            self.renderer.visual_revisions.update(pending)

    def project_capture_visuals(self, dt):
        """Project task geometry at the exposure time when no frame processor owns it."""
        for slot in self.slots:
            terminal_time = slot.start_step * dt + slot.terminal_state.get("sim_time_s", -1)
            task = slot.task
            if (
                slot.active or abs(terminal_time - self.steps * dt) < dt / 2
            ) and not task.frame_processors:
                commands = task.visual_commands_at_capture
                if commands is not None:
                    slot.world.apply_devices(commands(slot.state))

    def render_frame_processors(self):
        """Freeze task display state with each submitted render snapshot."""
        snapshots = []
        for slot in self.slots:
            task = slot.task
            processors = task.frame_processors
            if processors:
                capture_visuals = task.visual_commands_at_capture
                if capture_visuals is not None:
                    slot.world.apply_devices(capture_visuals(slot.state))
                snapshots.extend(processor.snapshot() for processor in processors)
        return snapshots

    def snapshot_slot(self, slot, *, include_contact_history=True, evaluate=False):
        task = slot.task
        robots = getattr(slot.world, "robots", {})
        if hasattr(slot.world, "get_state_pair") and (
            len(robots) <= 1 or task.use_paired_state_snapshot
        ):
            if getattr(slot.world, "_supports_local_only_state", False):
                world_state, local_state = slot.world.get_state_pair(
                    slot.offset,
                    include_contact_history=include_contact_history,
                    local_only=True,
                )
            else:
                world_state, local_state = slot.world.get_state_pair(
                    slot.offset, include_contact_history=include_contact_history
                )
            if len(robots) == 1:
                name = getattr(slot.world.robot, "robot_id", next(iter(robots)))
                world_state["robots"] = {name: world_state["robot"]}
                local_state["robots"] = {name: local_state["robot"]}
            if slot.start_step:
                delta_t = slot.start_step / slot.world.physics_hz
                world_state["sim_time_s"] -= delta_t
                local_state["sim_time_s"] -= delta_t
            slot.world_state = {
                "sim_time_s": world_state["sim_time_s"],
                "robot": world_state["robot"],
                "robots": world_state.get("robots", {}),
            }
            pairs_ver = getattr(slot.world.scene.contact_pairs, "_sorted_pairs_ver", None)
            slot.state = local_state
        else:
            if include_contact_history:
                state = slot.world.get_state()
            else:
                state = slot.world.get_state(include_contact_history=False)
            if slot.start_step:
                state["sim_time_s"] -= slot.start_step / slot.world.physics_hz
            slot.world_state = {
                "sim_time_s": state["sim_time_s"],
                "robot": dict(state["robot"]),
                "robots": {name: dict(row) for name, row in state.get("robots", {}).items()},
            }
            pairs_ver = None
            slot.state = state
            # The primary arm can alias its entry in the per-arm mapping.
            rows = (state["robot"], *state.get("robots", {}).values())
            for row in {id(r): r for r in rows}.values():
                localize_robot_positions(row, slot.offset)
            state["entities"] = {
                name: translate_entity_state(entity, slot.offset)
                for name, entity in state["entities"].items()
            }
            if any(slot.offset):
                for name, robot in slot.world.robots.items():
                    localize = getattr(robot, "localize_tool_state", None)
                    if localize is not None:
                        localize(slot.state["robots"][name], slot.offset)
                        if name == slot.world.robot.robot_id:
                            localize(slot.state["robot"], slot.offset)
        # Both readers return contacts and ray hits in the shared stage frame.
        localize_contacts(
            slot.state, slot.offset, slot.world.namespace, slot.local_contact_pairs, pairs_ver
        )
        localize_rays(slot.state.get("rays"), slot.offset, slot.world.namespace)
        evaluate_first = evaluate and task.evaluate_before_state_fields
        result = task.evaluate(slot.state) if evaluate_first else None
        extra = task.state_fields()
        if extra:
            if extra.keys() & slot.state.keys():
                raise ValueError("task state fields cannot overwrite world fields")
            slot.state.update(extra)
        augment = task.augment_snapshot
        if augment is not None:
            slot.state = augment(slot.state, slot.world, slot.offset)
        if evaluate and not evaluate_first:
            result = task.evaluate(slot.state)
        return result
