"""Isaac simulation settings, scene updates and reset settling."""

from contextlib import ExitStack
from math import isfinite
from typing import Any

import numpy as np
from omegaconf import OmegaConf


class SimulationSettings:
    """Build PhysX/render configuration and read the SDK's effective settings."""

    # Kit main-loop settings do not replace the fixed timestep specified by physics_hz.
    DEFAULT_FREQUENCY = {"/app/runLoops/main/rateLimitFrequency": 125}

    @staticmethod
    def solver_batch_size(config):
        value = config.simulation.get("solver_batch_size")
        if value is None:
            return None
        if (
            isinstance(value, (bool, np.bool_))
            or not isinstance(value, (int, np.integer))
            or not 1 <= value <= 0xFFFFFFFF
        ):
            raise ValueError("simulation.solver_batch_size must be a positive uint32 or null")
        if config.simulation.get("device") != "cpu":
            raise ValueError("simulation.solver_batch_size currently supports CPU PhysX")
        return value

    @staticmethod
    def apply_solver_settings(sim, config):
        """Configure the existing SDK scene between completed physics steps."""
        value = SimulationSettings.solver_batch_size(config)
        if value is None:
            return None
        from ruabench.env.scene.physics import contact_reader

        configure = getattr(contact_reader, "configure_solver_batch", None)
        if configure is None:
            raise RuntimeError("rebuild the native contact module with scene solver support")
        return configure(str(sim.cfg.physics_prim_path), value)

    @staticmethod
    def build(config, *, enable_queries=False, configure_renderer=True):
        SimulationSettings.solver_batch_size(config)
        from isaaclab.sim import SimulationCfg

        cfg = SimulationCfg()
        cfg.device = config.simulation.device
        cfg.use_fabric = (configure_renderer and config.camera.enabled) or cfg.device != "cpu"
        cfg.dt = 1 / config.simulation.physics_hz
        cfg.render_interval = config.simulation.physics_hz // config.camera.frequency_hz
        for name, value in config.simulation.physx.items():
            setattr(cfg.physx, name, value)
        cfg.render.carb_settings = dict(SimulationSettings.DEFAULT_FREQUENCY)
        if configure_renderer:
            for name, value in config.rendering.settings.items():
                if name != "carb_settings":
                    setattr(cfg.render, name, value)
            carb_settings = config.rendering.settings.carb_settings
            if carb_settings:
                cfg.render.carb_settings.update(OmegaConf.to_container(carb_settings, resolve=True))
        if not config.camera.enabled:
            cfg.render.carb_settings = {
                path: value
                for path, value in cfg.render.carb_settings.items()
                if not path.startswith("/rtx/")
            }
        if enable_queries:
            cfg.enable_scene_query_support = True
        return cfg


def settling_steps(seconds, dt):
    if (
        isinstance(seconds, (bool, np.bool_))
        or not isinstance(seconds, (int, float, np.integer, np.floating))
        or not isfinite(seconds)
        or seconds < 0
    ):
        raise ValueError("initial_settle_s must be finite and nonnegative")
    count = round(seconds / dt)
    if abs(count * dt - seconds) > 1e-9:
        raise ValueError("initial_settle_s must cover an integer number of physics steps")
    return count


def verify_physics_settings(
    sim, *, expected_gpu_dynamics, expected_physics_threads, gpu_broadphase
) -> dict[str, Any]:
    """Read active PhysX settings from the stage and Carb, raising on mismatch."""
    import carb.settings
    from pxr import PhysxSchema

    scene = sim.stage.GetPrimAtPath(sim.cfg.physics_prim_path)
    actual_gpu_dynamics = bool(PhysxSchema.PhysxSceneAPI(scene).GetEnableGPUDynamicsAttr().Get())
    actual_physics_threads = carb.settings.get_settings().get("/persistent/physics/numThreads")
    if actual_physics_threads != expected_physics_threads:
        raise RuntimeError("requested parallel physics thread count did not activate")
    actual_broadphase = str(PhysxSchema.PhysxSceneAPI(scene).GetBroadphaseTypeAttr().Get())
    if actual_gpu_dynamics != expected_gpu_dynamics:
        raise RuntimeError("requested physics solver did not activate")
    if expected_gpu_dynamics and actual_broadphase != gpu_broadphase:
        raise RuntimeError("requested CPU broadphase did not activate with GPU dynamics")
    return {
        "actual_gpu_dynamics": actual_gpu_dynamics,
        "actual_physics_threads": actual_physics_threads,
        "actual_broadphase": actual_broadphase,
    }


def refresh_scene(scene, dt):
    """Update the physical scene, invalidating only caches outside the rigid batch."""
    scene.update(dt)
    batch = getattr(scene, "_ruabench_rigid_state", None)
    unbatched = getattr(scene, "_ruabench_unbatched_assets", None)
    if batch is None or unbatched is None:
        collections = (scene.articulations, scene.rigid_objects, scene.sensors)
        assets = (asset for group in collections for asset in group.values())
        if batch is None:
            unbatched = assets
        else:
            batched_ids = {id(b) for b in batch.bodies} | {id(s) for s in batch.sensors}
            unbatched = scene._ruabench_unbatched_assets = tuple(
                asset for asset in assets if id(asset) not in batched_ids
            )
    for asset in unbatched:
        asset._ruabench_state_cache = None
        asset._ruabench_fast_cache = None
        asset._ruabench_contact_norms = None
        asset._ruabench_peak_contact_norms = None
        asset._ruabench_contact_np = None
        asset._ruabench_link_transforms = None

    if batch is None:
        if not scene.rigid_objects:
            return
        from ruabench.env.scene.objects import RigidStateBatch

        batch = scene._ruabench_rigid_state = RigidStateBatch(
            scene.rigid_objects.values(), scene.sensors.values()
        )
        members = {id(sensor) for sensor in batch.sensors}
        for name, sensor in tuple(scene.sensors.items()):
            if id(sensor) in members:
                del scene.sensors[name]
        if batch.sensors:
            scene.sensors["rigid_state"] = batch
        scene._ruabench_unbatched_assets = None
    batch.refresh(dt)


def advance_processes(scene, slots, dt):
    """Advance dynamic scene objects once for the elapsed simulation interval."""
    objects = getattr(scene, "_ruabench_process_objects", None)
    if objects is None:
        from ruabench.env.scene.objects import SceneObject

        objects = scene._ruabench_process_objects = tuple(
            obj
            for slot in slots
            for obj in slot.world.scene.objects.values()
            if type(obj).update_process is not SceneObject.update_process
        )
    for obj in objects:
        obj.update_process(dt)


def settle_worlds(sim, interactive_scene, worlds, all_worlds=None, *, update_state) -> int:
    """Apply the upstream reset settling interval without advancing task time."""
    from ruabench.env.scene.scene_manager import paused_conveyors

    target_worlds = list(worlds)
    every_world = list(target_worlds) if all_worlds is None else list(all_worlds)
    dt = sim.get_physics_dt()
    counts = {
        id(world): settling_steps(world.config.simulation.initial_settle_s, dt)
        for world in target_worlds
    }
    for world in target_worlds:
        world.initial_settle_steps = counts[id(world)]
    longest = max(counts.values(), default=0)
    if not longest:
        return 0
    saved = {
        id(world): world.capture_physics() for world in every_world if counts.get(id(world), 0) == 0
    }

    def restore_physics():
        if saved:
            for world in every_world:
                if id(world) in saved:
                    world.restore_physics(saved[id(world)])
            sim.forward()
            update_state(dt, advance_process=False)

    def reset_contact_history():
        for world in target_worlds:
            if world.scene.contact_pairs is not None:
                world.scene.contact_pairs.reset_history()

    # Preserve the real contact history and in-flight tool provenance of
    # environments that track indirect robot contact during settling.
    tracking = [
        contacts
        for world in every_world
        if (contacts := world.scene.contact_pairs) is not None and contacts.movable_paths
    ]
    quiesce_step = min(40, longest - 85) if longest >= 95 else -1
    with ExitStack() as stack:
        for contacts in tracking:
            stack.enter_context(contacts.paused())
        if tracking:
            stack.callback(reset_contact_history)
            stack.callback(restore_physics)
        with paused_conveyors([world.scene for world in every_world]):
            for step in range(1, longest + 1):
                for world in every_world:
                    if hasattr(world, "control_robots"):
                        world.control_robots(write=False)
                    else:
                        world.robot.control(write=False)
                interactive_scene.write_data_to_sim()
                sim.step(render=False)
                update_state(dt, advance_process=False)
                if step == quiesce_step:
                    import torch

                    zero_vel = torch.zeros((1, 6), device=sim.device)
                    for world in target_worlds:
                        for obj in world.scene.objects.values():
                            if obj.body is not None and obj.spec.parameters.get(
                                "allow_sleep", False
                            ):
                                fast = getattr(obj.body, "_ruabench_fast_cache", None)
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
                                    cache = getattr(obj.body, "_ruabench_state_cache", None)
                                    if cache is not None:
                                        v = cache[1][obj.body_index]
                                        lin2 = v[0] * v[0] + v[1] * v[1] + v[2] * v[2]
                                        ang2 = v[3] * v[3] + v[4] * v[4] + v[5] * v[5]
                                        if lin2 < 0.0225 and ang2 < 1.0:
                                            obj.body.write_root_velocity_to_sim(
                                                zero_vel, env_ids=obj.body_env_ids
                                            )
                for world in target_worlds:
                    if counts[id(world)] == step and step < longest:
                        saved[id(world)] = world.capture_physics()
    if not tracking:
        restore_physics()
        reset_contact_history()
    return longest
