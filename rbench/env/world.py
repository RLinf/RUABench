"""Isaac world configuration preflight, scene construction, and simulation-state management."""

from __future__ import annotations

import copy
from pathlib import Path
from time import perf_counter

from omegaconf import OmegaConf

from rbench.env.base import BaseWorld
from rbench.env.camera import CameraManager
from rbench.env.robot import RobotManager
from rbench.env.scene.scene_manager import (
    ResetContext,
    SceneAppearance,
    SceneManager,
    scene_prim_path,
)


class IsaacWorld(BaseWorld):
    BATCH_ENV_SPACING_M = 64.0

    def __init__(self, config):
        self.config = config
        self._cache_step_config()
        self.output_dir = Path(config.output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.scene = SceneManager(
            config.scene,
            contact_enabled=config.simulation.contact_sensor,
        )
        self.robot = RobotManager(config.robot)
        self.camera = CameraManager(config.camera)
        self.sim = None
        self.steps = 0
        self.timings = {}
        self.lighting = None
        self.appearance = None

    def _cache_step_config(self):
        self.profiled = bool(self.config.simulation.profile_timing)
        self.physics_hz = self.config.simulation.physics_hz
        self.physics_dt = 1 / self.physics_hz
        self._joint_control_steps = (
            self.config.simulation.physics_hz // self.config.robot.joint_control_hz
        )

    @property
    def entity_specs(self):
        return self.scene.entity_specs

    def reset_context(self):
        return ResetContext(self.scene)

    def build(self, spec, *, shared_sim=None, namespace=None, offset=(0, 0, 0), initialize=True):
        if self.config.simulation.device.startswith("cuda") and any(
            entity.role == "conveyor" for entity in spec.entities
        ):
            raise ValueError(
                "Isaac 5.1 GPU tensor pipeline does not support this surface-velocity conveyor; use CPU physics + RTX GPU rendering (docs/README.md)"
            )
        self._cache_step_config()
        from isaaclab.sim import SimulationContext

        from rbench.env.scene.scene_manager import configure_lighting
        from rbench.env.simulation import SimulationSettings

        settings = self.config
        simulation_cfg = SimulationSettings.build(settings, enable_queries=bool(spec.rays))
        self.owns_sim = shared_sim is None
        self.sim = SimulationContext(simulation_cfg) if shared_sim is None else shared_sim
        self.scene.loader.namespace = namespace
        self.scene.loader.offset = offset
        self.scene.load_scene(spec, self.sim)
        self.lighting = configure_lighting(
            self.sim.stage,
            hdr_path=settings.rendering.hdr,
            intensity_scale=spec.sampled.get("lighting_scale", 1.0),
            namespace=namespace,
            fill_lights=settings.rendering.fill_lights,
            light_scales=settings.rendering.get("light_scales"),
            background=settings.rendering.get("background"),
        )
        robots = [entity for entity in spec.entities if entity.role == "robot"]
        if len(robots) > 1:
            raise ValueError("this world currently supports at most one robot")
        self.robot.build(robots[0] if robots else None, self.sim)
        self.scene.build_entities(self.robot.contact_paths, self.robot.body_contact_paths)
        if initialize:
            self.reset_appearance()
            self.camera.build(self.scene.loader.data["camera"])
            self.sim.reset()
            self.robot.initialize(simulation_cfg.dt)
            self.scene.initialize(simulation_cfg.dt)
            if self.camera.wrist_enabled:
                self.camera.update_wrist(
                    [self.robot.frame_pose(settings.camera.wrist.parent_frame)]
                )
            self.camera.initialize(self.sim)

    @staticmethod
    def build_batch(worlds, specs, *, shared_sim):
        """Clone shared USD scenes while retaining each environment's own task state and randomized
        parameters."""
        import copy
        import gc

        from isaaclab.scene import InteractiveScene, InteractiveSceneCfg

        from rbench.env.scene.scene_manager import configure_lighting

        if not worlds or len(worlds) != len(specs):
            raise ValueError("worlds and specs require matching nonempty batches")
        scene = InteractiveScene(
            InteractiveSceneCfg(
                num_envs=len(worlds),
                env_spacing=IsaacWorld.BATCH_ENV_SPACING_M,
                replicate_physics=False,
                clone_in_fabric=False,
                filter_collisions=True,
            )
        )
        source_namespace = scene.env_prim_paths[0]
        common_ids = {entity.entity_id for entity in SceneManager.batch_template(specs).entities}
        template = IsaacWorld(worlds[0].config)
        try:
            template.build(
                SceneManager.place_spec(specs[0], source_namespace, (0, 0, 0)),
                shared_sim=shared_sim,
                namespace=source_namespace,
                offset=(0, 0, 0),
                initialize=False,
            )
            template_data = copy.deepcopy(template.scene.loader.data)
            # Keep the shared backdrop and fixtures; author seed-specific objects after cloning.
            fixtures = template_data.get("entity_bindings", {})
            for name, obj in template.scene.objects.items():
                if (
                    name not in common_ids
                    and name not in fixtures
                    and not obj.spec.parameters.get("reuse_prim")
                ):
                    shared_sim.stage.RemovePrim(obj.prim_path)
            anchors = SceneManager.world_joint_anchors(shared_sim.stage, source_namespace)
            scene.clone_environments(copy_from_source=True)
        finally:
            template.close()
        # Release temporary template control objects before physics initialization; retain their USD in the scene.
        del template
        gc.collect()

        for world, spec, namespace, origin in zip(
            worlds, specs, scene.env_prim_paths, scene.env_origins.tolist()
        ):
            world.sim, world.owns_sim = shared_sim, False
            world.namespace, world.offset = namespace, tuple(origin)
            placed = SceneManager.place_spec(spec, namespace, origin)
            world.scene.bind_cloned_scene(
                placed,
                shared_sim,
                template_data,
                source_namespace,
                namespace,
                world.offset,
            )
            imports = world.config.scene.imports
            positions = {entity.entity_id: entity.position for entity in spec.entities}
            source_positions = {entity.entity_id: entity.position for entity in specs[0].entities}
            if imports != worlds[0].config.scene.imports or any(
                declaration.get("position_entity")
                and positions.get(declaration.position_entity)
                != source_positions.get(declaration.position_entity)
                for declaration in imports
            ):
                for declaration in worlds[0].config.scene.imports:
                    shared_sim.stage.RemovePrim(namespace + declaration.prim_path[len("/World") :])
                world.scene.loader.load_imports(spec, shared_sim)
            robots = [entity for entity in placed.entities if entity.role == "robot"]
            if len(robots) != 1:
                raise ValueError("the current robot adapter requires one robot per environment")
            world.robot.build(robots[0], shared_sim, spawn=False, offset=world.offset)
            world.scene.build_entities(
                world.robot.contact_paths,
                world.robot.body_contact_paths,
                bind_existing=True,
                offset=world.offset,
            )
            SceneManager.place_world_joint_anchors(shared_sim.stage, namespace, anchors)
            world.lighting = configure_lighting(
                shared_sim.stage,
                hdr_path=world.config.rendering.hdr,
                intensity_scale=spec.sampled.get("lighting_scale", 1.0),
                namespace=namespace,
                fill_lights=world.config.rendering.fill_lights,
                light_scales=world.config.rendering.get("light_scales"),
                background=worlds[0].config.rendering.get("background"),
            )
            world.reset_appearance()
        scene.filter_collisions(global_prim_paths=[])
        IsaacWorld.bind_batch(worlds, scene)
        return scene

    @staticmethod
    def bind_batch(worlds, scene):
        """Recreate SDK views over current prims without respawning unchanged assets."""
        from rbench.env.scene.objects import SceneObject

        old_batch = getattr(scene, "_rbench_rigid_state", None)
        if old_batch is not None:
            for body in old_batch.bodies:
                body._rbench_batched = False
        scene._rbench_rigid_state = None
        scene.articulations.clear()
        scene.rigid_objects.clear()
        scene.sensors.clear()
        scene.articulations["robot"] = RobotManager.share_articulation(
            [world.robot for world in worlds]
        )
        for shared, objects in SceneObject.share_bodies([world.scene for world in worlds]):
            name = objects[0].spec.entity_id
            scene.rigid_objects[name] = shared
            if objects[0].contact is not None:
                scene.sensors[name + "_contact"] = objects[0].contact
        registered = {
            id(asset)
            for group in (scene.articulations, scene.rigid_objects, scene.sensors)
            for asset in group.values()
        }
        # Mechanisms and seed-specific bodies still need exactly one SDK update per step.
        for index, world in enumerate(worlds):
            for name, obj in world.scene.objects.items():
                for collection, fields in (
                    (scene.rigid_objects, ("body", "moving")),
                    (scene.articulations, ("chain",)),
                    (scene.sensors, ("contact",)),
                ):
                    for field in fields:
                        asset = getattr(obj, field, None)
                        if asset is not None and id(asset) not in registered:
                            collection[f"env{index}/{name}/{field}"] = asset
                            registered.add(id(asset))

    def capture_physics(self):
        """Own this world's state before shared SDK views are rebound."""

        def capture(asset, index):
            if getattr(asset, "_rbench_batched", False) and hasattr(asset, "refresh_unbatched"):
                asset.refresh_unbatched(0.0)
            values = {"root": asset.data.root_state_w[index : index + 1].clone()}
            if hasattr(asset.data, "joint_pos"):
                values.update(
                    position=asset.data.joint_pos[index : index + 1].clone(),
                    velocity=asset.data.joint_vel[index : index + 1].clone(),
                )
            return values

        robot = self.robot
        return {
            "robot": capture(robot.articulation, robot.env_index),
            "position_target": robot.position_target.clone(),
            "effort_target": robot.effort_target.clone(),
            "gripper_force": robot.gripper_closing_effort_n,
            "objects": {
                (name, field): capture(asset, obj.body_index if field == "body" else 0)
                for name, obj in self.scene.objects.items()
                for field in ("body", "moving", "chain")
                if (asset := getattr(obj, field, None)) is not None
            },
        }

    def restore_physics(self, values):
        """Restore rows only; task state and queued controls stay owned by their slots."""

        def restore(asset, values, ids):
            asset.write_root_state_to_sim(values["root"], env_ids=ids)
            if "position" in values:
                asset.write_joint_state_to_sim(values["position"], values["velocity"], env_ids=ids)

        robot = self.robot
        restore(robot.articulation, values["robot"], robot.env_ids)
        robot.position_target[:] = values["position_target"]
        robot.effort_target[:] = values["effort_target"]
        robot.gripper_closing_effort_n = values["gripper_force"]
        for (name, field), state in values["objects"].items():
            obj = self.scene.objects[name]
            restore(getattr(obj, field), state, obj.body_env_ids if field == "body" else None)

    @staticmethod
    def rebuild_batch(worlds, specs, env_ids, *, shared_sim, scene):
        """Replace selected assets, then restore every unaffected world's physical state.

        Topology edits invalidate PhysX tensor views shared by the batch. The
        transaction advances no task time and does not call reset on other worlds.
        """
        import copy
        import gc

        selected = set(env_ids)
        saved = {i: world.capture_physics() for i, world in enumerate(worlds) if i not in selected}
        shared_sim.pause()
        paths = set()
        for i in selected:
            world = worlds[i]
            previous = world.scene
            template = copy.deepcopy(previous.loader.data)
            paths.update(obj.prim_path for obj in previous.objects.values())
            removable = [
                obj.prim_path
                for name, obj in previous.objects.items()
                if name not in template.get("entity_bindings", {})
                and not obj.spec.parameters.get("reuse_prim")
            ]
            anchors = SceneManager.world_joint_anchors(shared_sim.stage, world.namespace)
            previous.close()
            for path in removable:
                shared_sim.stage.RemovePrim(path)
            world.scene = SceneManager(
                world.config.scene, contact_enabled=world.config.simulation.contact_sensor
            )
            placed = SceneManager.place_spec(specs[i], world.namespace, world.offset)
            world.scene.bind_cloned_scene(
                placed,
                shared_sim,
                template,
                world.namespace,
                world.namespace,
                world.offset,
            )
            # Imports can select different fixture assets or anchors after reseeding.
            for declaration in previous.config.imports:
                path = scene_prim_path(declaration.prim_path, world.namespace)
                paths.add(path)
                shared_sim.stage.RemovePrim(path)
            world.scene.loader.load_imports(specs[i], shared_sim)
            paths.update(
                scene_prim_path(declaration.prim_path, world.namespace)
                for declaration in world.config.scene.imports
            )
            robot = next(entity for entity in placed.entities if entity.role == "robot")
            world.robot.build(robot, shared_sim, spawn=False, offset=world.offset)
            world.scene.build_entities(
                world.robot.contact_paths,
                world.robot.body_contact_paths,
                bind_existing=True,
                offset=world.offset,
            )
            SceneManager.place_world_joint_anchors(shared_sim.stage, world.namespace, anchors)
            paths.update(obj.prim_path for obj in world.scene.objects.values())
        for i, world in enumerate(worlds):
            if i in selected:
                continue
            # A removed member can unsubscribe a shared sensor's callbacks. Give
            # each unchanged object a local SDK declaration before regrouping it.
            root = world.namespace.rsplit("/", 1)[0] + "/"

            def local(path):
                return (
                    world.namespace + "/" + path[len(root) :].split("/", 1)[1]
                    if path.startswith(root)
                    else path
                )

            for obj in world.scene.objects.values():
                for field in ("body", "moving", "chain", "contact"):
                    asset = getattr(obj, field, None)
                    if asset is None:
                        continue
                    cfg = asset.cfg.copy()
                    cfg.prim_path = local(cfg.prim_path)
                    if hasattr(cfg, "spawn"):
                        cfg.spawn = None
                    if hasattr(cfg, "filter_prim_paths_expr"):
                        cfg.filter_prim_paths_expr = [local(p) for p in cfg.filter_prim_paths_expr]
                    setattr(obj, field, type(asset)(cfg))
                obj.body_index = obj.contact_index = 0
                obj.body_batch_size = obj.contact_batch_size = 1
                obj._env_ids = obj._contact_env_ids = None
        IsaacWorld.bind_batch(worlds, scene)
        gc.collect()
        shared_sim.reset()
        dt = shared_sim.get_physics_dt()
        for i, world in enumerate(worlds):
            world.robot.initialize(dt)
            if i in selected:
                world.scene.initialize(dt)
        for i, state in saved.items():
            worlds[i].restore_physics(state)
        shared_sim.forward()
        for asset in scene.articulations.values():
            asset.update(dt)
        return paths

    def reset_appearance(self):
        from rbench.env.scene.scene_manager import background_report

        settings = self.config.rendering.get("appearance")
        if self.appearance is None:
            self.appearance = SceneAppearance(
                self.sim.stage,
                settings,
                namespace=getattr(self.scene.loader, "namespace", None),
                output_dir=self.output_dir,
            )
        self.lighting.update(background_report(self.sim.stage))
        report = {
            **self.appearance.apply(
                settings.get("selection", {"enabled": False}) if settings else {"enabled": False}
            ),
            "lighting": self.lighting,
        }
        self.scene.loader.data["appearance"] = report

    def reset(self):
        if self.sim is None:
            raise RuntimeError("build must run before reset")
        self._cache_step_config()
        self.steps = 0
        self.initial_settle_steps = 0
        self.robot.reset()
        self.scene.initialize(self.physics_dt)
        if self.scene.contact_pairs is not None:
            self.scene.contact_pairs.reset_history()

    def settle(self, steps):
        """Let contacts settle without task updates, recording or episode clock advance."""
        dt = self.sim.get_physics_dt()
        self.initial_settle_steps = steps
        from rbench.runtime.settling import paused_conveyors

        with paused_conveyors([self.scene]):
            for _ in range(steps):
                self.robot.control()
                self.scene.write_data()
                self.sim.step(render=False)
                self.robot.update(dt)
                self.scene.update(dt, advance_process=False)
        if self.scene.contact_pairs is not None:
            self.scene.contact_pairs.reset_history()

    def command_tool(self, entity_id, speed_m_s, duration_s):
        tool = self.scene.objects[entity_id]
        if not hasattr(tool, "command_pump"):
            raise ValueError("entity does not expose an electric pump")
        tool.command_pump(speed_m_s, duration_s)

    def apply_devices(self, commands):
        self.scene.apply_devices(commands)

    def step_physics(self, dt):
        """Advance a standalone asset probe; benchmark environments own their batch loop."""
        if abs(dt - self.physics_dt) > 1e-9:
            raise ValueError("runner and Isaac physics dt differ")
        profiled = self.profiled
        started = perf_counter() if profiled else 0.0
        controller_updated = self.steps % self._joint_control_steps == 0
        if controller_updated:
            self.robot.control()
        self.scene.write_data()
        if self.scene.contact_pairs is not None:
            self.scene.contact_pairs.begin_step((self.steps + 1) * dt)
        controlled = perf_counter() if profiled else 0.0
        self.sim.step(render=False)
        stepped = perf_counter() if profiled else 0.0
        self.robot.update(dt)
        self.scene.update(dt)
        self.steps += 1
        if profiled:
            finished = perf_counter()
            for name, elapsed in (
                ("sim_step", stepped - controlled),
                ("asset_update", finished - stepped),
                ("physics_step", finished - started),
            ):
                self.timings.setdefault(name, []).append(elapsed)
            if controller_updated:
                self.timings.setdefault("controller_update", []).append(controlled - started)

    def get_state(self, *, include_contact_history=True):
        started = perf_counter() if self.profiled else 0.0
        robot = self.robot.get_state()
        state = {
            "sim_time_s": self.steps * self.physics_dt,
            "robot": robot,
            "entities": self.scene.get_state(robot),
        }
        if self.scene.rays:
            state["rays"] = self.scene.get_ray_results(state["entities"], robot)
        contacts = self.scene.contact_pairs
        if contacts is not None:
            state["contact_pairs"] = contacts.get_pairs()
            if contacts.point_pairs or contacts.loaded_point_paths:
                state["contact_points"] = list(contacts.points)
            if include_contact_history:
                state.update(self.contact_history())
            elif contacts.movable_paths:
                # Preserve brief robot contacts between evaluations on the live path.
                state["robot_contact_history"] = contacts.get_robot_contacts()
                state["robot_indirect_contact_history"] = contacts.get_robot_indirect_contacts()
        if self.profiled:
            self.timings.setdefault("get_state", []).append(perf_counter() - started)
        return state

    _supports_local_only_state = True

    def get_state_pair(self, offset, *, include_contact_history=False, local_only=False):
        started = perf_counter() if self.profiled else 0.0
        robot_world = self.robot.get_state()
        sim_time_s = self.steps * self.physics_dt
        if local_only and not self.scene.rays and hasattr(self.scene, "get_state_local"):
            local_entities = self.scene.get_state_local(robot_world, offset)
            world_state = {
                "sim_time_s": sim_time_s,
                "robot": robot_world,
            }
        else:
            world_entities, local_entities = self.scene.get_state_pair(robot_world, offset)
            world_state = {
                "sim_time_s": sim_time_s,
                "robot": robot_world,
                "entities": world_entities,
            }
        x, y, z = offset
        if "finger_mid_position" in robot_world:
            hp = robot_world["hand_position"]
            fm = robot_world["finger_mid_position"]
            lf = robot_world["left_finger_position"]
            rf = robot_world["right_finger_position"]
            if x or y or z:
                local_robot = {
                    **robot_world,
                    "hand_position": [hp[0] - x, hp[1] - y, hp[2] - z],
                    "finger_mid_position": [fm[0] - x, fm[1] - y, fm[2] - z],
                    "left_finger_position": [lf[0] - x, lf[1] - y, lf[2] - z],
                    "right_finger_position": [rf[0] - x, rf[1] - y, rf[2] - z],
                }
            else:
                local_robot = {
                    **robot_world,
                    "hand_position": list(hp),
                    "finger_mid_position": list(fm),
                    "left_finger_position": list(lf),
                    "right_finger_position": list(rf),
                }
        elif "hand_position" in robot_world:
            hp = robot_world["hand_position"]
            local_robot = {
                **robot_world,
                "hand_position": [hp[0] - x, hp[1] - y, hp[2] - z],
            }
        else:
            local_robot = dict(robot_world)
        local_state = {
            "sim_time_s": sim_time_s,
            "robot": local_robot,
            "entities": local_entities,
        }
        if self.scene.rays:
            rays = self.scene.get_ray_results(world_entities, robot_world)
            world_state["rays"] = {name: dict(ray) for name, ray in rays.items()}
            local_state["rays"] = rays
        contacts = self.scene.contact_pairs
        if contacts is not None:
            pairs = contacts.get_pairs()
            world_state["contact_pairs"] = pairs
            local_state["contact_pairs"] = pairs
            if contacts.point_pairs or contacts.loaded_point_paths:
                points = list(contacts.points)
                world_state["contact_points"] = points
                local_state["contact_points"] = points
            if include_contact_history:
                hist = self.contact_history()
                world_state.update(hist)
                local_state.update(copy.deepcopy(hist))
            elif getattr(contacts, "movable_paths", None):
                # The paired live snapshot needs the same step-resolved evidence
                # as get_state(), including brief contact between score ticks.
                hist = {
                    "robot_contact_history": contacts.get_robot_contacts(),
                    "robot_indirect_contact_history": contacts.get_robot_indirect_contacts(),
                }
                world_state.update(hist)
                local_state.update(copy.deepcopy(hist))
        if self.profiled:
            self.timings.setdefault("get_state", []).append(perf_counter() - started)
        return world_state, local_state

    def contact_history(self):
        contacts = self.scene.contact_pairs
        if contacts is None:
            return {}
        history = {
            "robot_contact_history": contacts.get_robot_contacts(),
            "contact_pair_history": contacts.get_pair_history(),
        }
        if contacts.movable_paths:
            history["robot_indirect_contact_history"] = contacts.get_robot_indirect_contacts()
        return history

    def public_observation(self, state):
        return {"sim_time_s": state["sim_time_s"], "robot": state["robot"]}

    def capture(self):
        if self.camera.wrist_enabled:
            self.camera.update_wrist([self.robot.frame_pose(self.config.camera.wrist.parent_frame)])
        return self.camera.capture(self.sim, self.timings if self.profiled else None)

    def prepare_recording(self):
        if self.camera.wrist_enabled:
            self.camera.update_wrist([self.robot.frame_pose(self.config.camera.wrist.parent_frame)])
        self.camera.warmup_for_recording(self.sim)

    def timing_summary(self) -> dict[str, dict[str, float | int]]:
        summary = {}
        for name, durations in self.timings.items():
            ordered = sorted(durations)
            summary[name] = {
                "count": len(ordered),
                "total_s": sum(ordered),
                "mean_ms": 1000 * sum(ordered) / len(ordered),
                "p50_ms": 1000 * ordered[(len(ordered) - 1) // 2],
                "p95_ms": 1000 * ordered[int((len(ordered) - 1) * 0.95)],
                "max_ms": 1000 * ordered[-1],
            }
        return summary

    def close(self):
        try:
            self.camera.close()
        finally:
            try:
                self.robot.close()
            finally:
                try:
                    self.scene.close()
                finally:
                    if self.sim is not None:
                        if getattr(self, "owns_sim", True):
                            self.sim.clear_instance()
                        self.sim = None


def validate_config(env_config, run_config, task_config):
    from math import isfinite

    hz = env_config.robot.get("joint_control_hz")
    if (
        type(hz) is not int
        or hz <= 0
        or env_config.simulation.physics_hz % hz
        or run_config.control_hz > hz
    ):
        raise ValueError("joint_control_hz must divide physics_hz and cover control_hz")

    positive = (
        run_config.control_hz,
        run_config.max_lag_s,
        run_config.max_sim_time_s,
        env_config.camera.width,
        env_config.camera.height,
        env_config.camera.frequency_hz,
        hz,
    )
    if any(not isfinite(value) or value <= 0 for value in positive):
        raise ValueError(
            "frequencies, camera dimensions and time limits must be positive and finite"
        )
    from rbench.env.robots import get_robot_profile

    if get_robot_profile(env_config.robot.get("profile", "panda")).supports_gripper_width and (
        env_config.robot.gripper_mode not in {"binary", "incremental_position"}
        or not 0 < env_config.robot.gripper_step_m <= 0.04
    ):
        raise ValueError("invalid gripper mode or position step")
    if run_config.seed < 0 or run_config.mode not in {"offline", "realtime"}:
        raise ValueError("invalid run seed or mode")
    from rbench.runtime.clock import difficulty_metadata, validate_time_scale

    scale = validate_time_scale(run_config.get("time_scale", 1.0), mode=run_config.mode)
    if run_config.get("difficulty") is not None:
        difficulty_metadata(mode=run_config.mode, time_scale=scale, preset=run_config.difficulty)
    if env_config.rendering.hdr is None:
        raise ValueError("HDR lighting requires rendering.hdr (or --hdr)")
    physics_hz = env_config.simulation.physics_hz
    if physics_hz % run_config.control_hz or physics_hz % env_config.camera.frequency_hz:
        raise ValueError("control and camera frequencies must divide physics_hz")
    for entity in task_config.entities:
        if entity["role"] == "robot" and list(entity["position"]) != list(
            env_config.robot.position_m
        ):
            raise ValueError("robot entity position must match robot.position_m")
    camera_config = env_config.camera
    if (
        list(getattr(task_config, "background_styles", ("source",))) != ["source"]
        or getattr(task_config, "material_roughness_range", None) is not None
    ):
        raise ValueError("Warehouse appearance uses the shared rendering configuration")
    if not env_config.scene.workcell:
        raise ValueError("Warehouse scene requires a resolved workcell profile")
    if camera_config.enabled and any(
        value is None
        for value in (
            camera_config.position_m,
            camera_config.orientation_wxyz,
            camera_config.vertical_fov_degrees,
        )
    ):
        raise ValueError("Warehouse scenes require explicit camera pose and FOV")


def compose_config(objects, output_dir):
    position = objects["scene"].workcell.robot_position_m
    if position is not None:
        objects["robot"].position_m = position
    return OmegaConf.create(
        {
            **{
                name: objects[name]
                for name in ("simulation", "scene", "robot", "camera", "rendering")
            },
            "output_dir": str(output_dir),
        }
    )


IsaacWorld.validate_config = staticmethod(validate_config)
IsaacWorld.compose_config = staticmethod(compose_config)
