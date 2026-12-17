"""Isaac world configuration preflight, scene construction, and simulation-state management."""

from __future__ import annotations

import copy
from dataclasses import replace
from pathlib import Path
from time import perf_counter

import numpy as np
from omegaconf import OmegaConf

from ruabench.core.clock import difficulty_metadata, validate_time_scale
from ruabench.env.camera import CameraManager, CameraUtils
from ruabench.env.robot import RobotManager
from ruabench.env.scene.objects import SceneObject
from ruabench.env.scene.scene_manager import (
    ResetContext,
    SceneAppearance,
    SceneManager,
    scene_prim_path,
)

_REBUILD_KEEP_UNSAFE_PARAMS = (
    "excluded_entity_collisions",
    "connections",
    "grasp_entity",
    "initial_subtree_poses",
    "electric_pump",
)


def _can_keep_object_on_rebuild(obj, old_spec, new_spec, *, is_bound=False):
    """Return True only when an existing USD prim can be reused verbatim across a seed reset."""
    if old_spec is None or new_spec is None:
        return False
    if getattr(obj, "visual_inputs", None) or getattr(obj, "part_collision_state", None):
        return False
    if obj.__class__ is not SceneObject:
        return False
    if (
        old_spec.role != new_spec.role
        or old_spec.asset_id != new_spec.asset_id
        or obj.prim_path != new_spec.prim_path
    ):
        return False
    allowed_roles = (
        {"static", "container", "movable", "movable_container", "conveyor"}
        if is_bound
        else {"static", "container", "movable", "movable_container"}
    )
    if old_spec.role not in allowed_roles:
        return False
    if bool(old_spec.parameters.get("reuse_prim")) != bool(new_spec.parameters.get("reuse_prim")):
        return False
    for key in _REBUILD_KEEP_UNSAFE_PARAMS:
        if old_spec.parameters.get(key) or new_spec.parameters.get(key):
            return False
    if old_spec.role in {"movable", "movable_container"}:
        ignored = {
            "initial_orientation_wxyz",
            "order_interface",
            "order_size",
            "support_contacts",
            "grasp_offset_m",
            "grasp_local_offset_m",
            "grasp_arm_id",
            "grasp_arm_ids",
        }
        old_p = {k: v for k, v in old_spec.parameters.items() if k not in ignored}
        new_p = {k: v for k, v in new_spec.parameters.items() if k not in ignored}
        return old_p == new_p
    ignored = {"support_contacts", "grasp_offset_m", "grasp_local_offset_m"}
    if old_spec.role == "conveyor":
        ignored.add("speed_m_s")
    old_p = {k: v for k, v in old_spec.parameters.items() if k not in ignored}
    new_p = {k: v for k, v in new_spec.parameters.items() if k not in ignored}
    return tuple(old_spec.position) == tuple(new_spec.position) and old_p == new_p


def _resolved_import_signatures(declarations, entity_specs, namespace):
    """Normalize scene import declarations with resolved entity positions for rebuild diffing."""
    resolved = []
    for raw in declarations:
        item = (
            OmegaConf.to_container(raw, resolve=True)
            if OmegaConf.is_config(raw)
            else copy.deepcopy(raw)
        )
        target = item.get("prim_path")
        if namespace and target:
            item["prim_path"] = scene_prim_path(target, namespace)
        if "deactivate_prims" in item:
            item["deactivate_prims"] = [
                scene_prim_path(path, namespace) if namespace else path
                for path in item["deactivate_prims"]
            ]
        if "position_entity" in item:
            entity_id = item.pop("position_entity")
            entity = entity_specs.get(entity_id)
            if entity is None:
                return None
            item["position"] = list(entity.position)
        resolved.append(item)
    return resolved


class IsaacWorld:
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
        from ruabench.env.robot.manager import create_robot

        self.robots: dict[str, RobotManager] = {
            arm_id: create_robot(arm_id, arm_cfg, robot_cfg=config.robot)
            for arm_id, arm_cfg in config.robot.arms.items()
        }
        self._primary_robot_id = next(iter(self.robots))
        self.camera = CameraManager(config.camera)
        self.sim = None
        self.steps = 0
        self.timings = {}
        self.lighting = None
        self.appearance = None

    @property
    def robot(self) -> RobotManager:
        robots = self.__dict__.get("robots")
        if robots:
            primary_id = self.__dict__.get("_primary_robot_id")
            if primary_id in robots:
                return robots[primary_id]
            cached = self.__dict__.get("_robot")
            if cached is not None and any(arm is cached for arm in robots.values()):
                return cached
            return next(iter(robots.values()))
        if "_robot" in self.__dict__:
            return self.__dict__["_robot"]
        raise AttributeError("IsaacWorld has no configured robots")

    @robot.setter
    def robot(self, value: RobotManager) -> None:
        self.__dict__["_robot"] = value
        robots = self.__dict__.get("robots")
        if robots:
            for name, arm in robots.items():
                if arm is value:
                    self.__dict__["_primary_robot_id"] = name
                    return
            robot_id = getattr(value, "robot_id", None)
            if robot_id in robots:
                self.__dict__["_primary_robot_id"] = robot_id
                return
            if len(robots) == 1:
                only_key = next(iter(robots))
                robots[only_key] = value
                self.__dict__["_primary_robot_id"] = only_key
                return
        elif value is not None:
            robot_id = getattr(value, "robot_id", None)
            if robot_id is not None:
                self.__dict__["_primary_robot_id"] = robot_id

    def _cache_step_config(self):
        self.profiled = bool(self.config.simulation.profile_timing)
        self.physics_hz = self.config.simulation.physics_hz
        self.physics_dt = 1 / self.physics_hz
        self._joint_control_steps = (
            self.config.simulation.physics_hz // self.config.robot.joint_control_hz
        )

    @property
    def finger_contact_paths(self):
        return tuple(path for arm in self.robots.values() for path in arm.contact_paths)

    def get_robot(self, arm_id):
        return self.robots[arm_id]

    def initialize_robots(self, dt):
        for robot in self.robots.values():
            robot.initialize(dt)

    def control_robots(self, *, write=True):
        for robot in self.robots.values():
            robot.control(write=write)

    def update_robots(self, dt):
        for robot in self.robots.values():
            robot.update(dt)

    @property
    def robot_body_contact_paths(self):
        return tuple(path for robot in self.robots.values() for path in robot.body_contact_paths)

    def build_scene_entities(self, **kwargs):
        arm_paths = {name: robot.contact_paths for name, robot in self.robots.items()}
        paths = tuple(path for filters in arm_paths.values() for path in filters)
        self.scene.build_entities(
            paths, self.robot_body_contact_paths, arm_contact_paths=arm_paths, **kwargs
        )
        if (
            len(self.robots) == 1
            and self.robot.supports_gripper_width
            and len(self.robot.profile.arm_joint_names) == 7
        ):
            return
        for obj in self.scene.objects.values():
            filters = getattr(obj, "grasp_contact_paths", ())
            obj.arm_contact_indices = {
                name: tuple(filters.index(path) for path in fingers)
                for name, fingers in arm_paths.items()
                if all(path in filters for path in fingers)
            }
            if any(
                getattr(robot, "model", {}).get("end_effector_type") == "dexterous_hand"
                for robot in self.robots.values()
            ):
                obj.dexterous_contact_arms = {
                    name: {
                        "contact_link_names": self.robots[name].finger_links,
                        "contact_link_groups": self.robots[name].contact_link_groups,
                    }
                    for name in obj.arm_contact_indices
                }
                zero_templates = {}
                for name, hand in obj.dexterous_contact_arms.items():
                    link_names = tuple(hand["contact_link_names"])
                    groups = hand["contact_link_groups"]
                    by_link_n = dict.fromkeys(link_names, 0.0)
                    by_link_force_w = {ln: [0.0, 0.0, 0.0] for ln in link_names}
                    by_group_n = {}
                    for ln in link_names:
                        by_group_n[groups[ln]] = 0.0
                    zero_templates[name] = {
                        "by_link_n": by_link_n,
                        "by_link_force_w": by_link_force_w,
                        "by_group_n": by_group_n,
                        "hand_n": 0.0,
                        "hand_max_n": 0.0,
                        "engagement_n": 0.0,
                        "net_contact_n": 0.0,
                        "left_finger_n": 0.0,
                        "right_finger_n": 0.0,
                        "thumb_n": 0.0,
                        "opposing_finger_n": 0.0,
                        "palm_n": 0.0,
                        "hand_total_n": 0.0,
                        "active_finger_count": 0,
                        "finger_forces_n": by_link_n,
                    }
                obj._zero_dexterous_arm_templates = zero_templates
                obj._dexterous_hand_max_col = max(
                    (max(idx) + 1 for idx in obj.arm_contact_indices.values() if idx),
                    default=0,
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

        from ruabench.env.scene.scene_manager import configure_lighting
        from ruabench.env.simulation import SimulationSettings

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
        for entity in robots:
            self.robots[entity.entity_id].build(entity, self.sim)
        self.build_scene_entities()
        if initialize:
            self.reset_appearance()
            self.camera.build(self.scene.loader.data["camera"])
            self.sim.reset()
            self.initialize_robots(simulation_cfg.dt)
            self.scene.initialize(simulation_cfg.dt)
            self._update_wrist_cameras()
            self.camera.initialize(self.sim)

    @staticmethod
    def build_batch(worlds, specs, *, shared_sim):
        """Clone shared USD scenes while retaining each environment's own task state and randomized
        parameters."""
        import copy
        import gc

        from isaaclab.scene import InteractiveScene, InteractiveSceneCfg

        from ruabench.env.scene.scene_manager import configure_lighting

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
            for entity in robots:
                world.robots[entity.entity_id].build(
                    entity, shared_sim, spawn=False, offset=world.offset
                )
            world.build_scene_entities(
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
        from ruabench.env.scene.objects import SceneObject

        old_batch = getattr(scene, "_ruabench_rigid_state", None)
        if old_batch is not None:
            for body in old_batch.bodies:
                body._ruabench_batched = False
        scene._ruabench_rigid_state = None
        scene.articulations.clear()
        scene.rigid_objects.clear()
        scene.sensors.clear()
        tactile_enabled = bool(worlds[0].config.simulation.get("tactile_feedback", False))
        for index, name in enumerate(worlds[0].robots):
            key = "robot" if index == 0 else "robot_" + name
            scene.articulations[key] = RobotManager.share_articulation(
                [world.robots[name] for world in worlds]
            )
            if tactile_enabled:
                robot0 = worlds[0].robots[name]
                if robot0.articulation is not None and robot0.finger_links:
                    rel_paths = [robot0.profile.body_paths[ln] for ln in robot0.finger_links]
                    prefixes = {rp.rsplit("/", 1)[0] if "/" in rp else "" for rp in rel_paths}
                    if len(prefixes) == 1:
                        from isaaclab.sensors import ContactSensor, ContactSensorCfg
                        from pxr import Usd, UsdPhysics

                        prefix = next(iter(prefixes))
                        tails = [rp.rsplit("/", 1)[-1] for rp in rel_paths]
                        base = f"{robot0.prim_path}/{prefix}" if prefix else robot0.prim_path
                        prim_expr = f"{base}/({'|'.join(tails)})"
                        if len(worlds) > 1:
                            prim_expr = prim_expr.replace("/env_0/", "/env_.*/")
                        # Collect ONLY this robot arm's own rigid bodies (zero task-object info)
                        # so same-hand self-collisions can be subtracted from net contact forces.
                        self_filter_paths = []
                        stage = getattr(worlds[0].sim, "stage", None)
                        if stage is not None and robot0.prim_path:
                            root_prim = stage.GetPrimAtPath(robot0.prim_path)
                            if root_prim.IsValid():
                                for prim in Usd.PrimRange(root_prim):
                                    if prim.HasAPI(UsdPhysics.RigidBodyAPI):
                                        p = str(prim.GetPath())
                                        if len(worlds) > 1:
                                            p = p.replace("/env_0/", "/env_.*/")
                                        self_filter_paths.append(p)
                        sensor_kwargs = {
                            "prim_path": prim_expr,
                            "update_period": 0.0,
                            "history_length": 0,
                            "debug_vis": False,
                        }
                        if self_filter_paths:
                            sensor_kwargs["filter_prim_paths_expr"] = self_filter_paths
                        tactile_sensor = ContactSensor(ContactSensorCfg(**sensor_kwargs))
                        scene.sensors[f"{key}_tactile"] = tactile_sensor
                        for env_idx, w in enumerate(worlds):
                            w.robots[name].attach_tactile_sensor(tactile_sensor, env_index=env_idx)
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
            if getattr(asset, "_ruabench_batched", False) and hasattr(asset, "refresh_unbatched"):
                # Batched reads bypass the individual Isaac Lab data clock. A zero
                # increment leaves a previously read root_state_w cached across steps.
                asset.refresh_unbatched(self.physics_dt)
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
            "extra_robots": {
                name: {
                    "physics": capture(arm.articulation, arm.env_index),
                    "position_target": arm.position_target.clone(),
                    "effort_target": arm.effort_target.clone(),
                    "gripper_force": arm.gripper_closing_effort_n,
                }
                for name, arm in self.robots.items()
                if arm is not self.robot
            },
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

        def restore_arm(arm, physics, position_target, effort_target, gripper_force):
            restore(arm.articulation, physics, arm.env_ids)
            has_restore_position_target = hasattr(arm, "restore_position_target")
            if has_restore_position_target:
                arm.restore_position_target(position_target)
                if (
                    getattr(arm, "supports_gripper_width", False)
                    and not hasattr(arm, "driver")
                    and hasattr(arm, "finger_ids")
                ):
                    arm.gripper_target_m = float(
                        sum(arm.position_target[0, list(arm.finger_ids)].tolist())
                    )
            else:
                arm.position_target[:] = position_target
            arm.effort_target[:] = effort_target
            arm.gripper_closing_effort_n = gripper_force
            arm._effort_dirty = True
            if arm.articulation is not None:
                arm.articulation._ruabench_effort_dirty = True
            if not has_restore_position_target and getattr(arm, "supports_gripper_width", False):
                arm.gripper_target_m = sum(
                    arm.position_target[0, list(arm.finger_ids)].cpu().tolist()
                )

        restore_arm(
            self.robot,
            values["robot"],
            values["position_target"],
            values["effort_target"],
            values["gripper_force"],
        )
        for name, data in values.get("extra_robots", {}).items():
            restore_arm(
                self.robots[name],
                data["physics"],
                data["position_target"],
                data["effort_target"],
                data["gripper_force"],
            )
        for (name, field), state in values["objects"].items():
            obj = self.scene.objects[name]
            restore(getattr(obj, field), state, obj.body_env_ids if field == "body" else None)

    @staticmethod
    def _entity_prim_signature(entity, *, prim_path=None):
        """Structural USD prim signature; ignores dynamic initial pose/task-only metadata."""
        path = entity.prim_path if prim_path is None else prim_path
        if entity.role in {"movable", "movable_container"}:
            params = {
                k: v
                for k, v in (entity.parameters or {}).items()
                if k
                not in {
                    "initial_orientation_wxyz",
                    "order_interface",
                    "order_size",
                    "support_contacts",
                    "grasp_offset_m",
                    "grasp_local_offset_m",
                    "grasp_arm_id",
                    "grasp_arm_ids",
                }
            }
            return (entity.entity_id, entity.role, entity.asset_id, path, params)
        if entity.role == "conveyor":
            params = {
                k: v
                for k, v in (entity.parameters or {}).items()
                if k not in {"speed_m_s", "support_contacts"}
            }
            return (
                entity.entity_id,
                entity.role,
                entity.asset_id,
                path,
                tuple(entity.position),
                params,
            )
        return (
            entity.entity_id,
            entity.role,
            entity.asset_id,
            path,
            tuple(entity.position),
            entity.parameters,
        )

    @staticmethod
    def _import_signatures(imports, entities, namespace):
        from omegaconf import OmegaConf

        positions = {e.entity_id: tuple(e.position) for e in entities}
        sigs = []
        paths = []
        for declaration in imports or ():
            data = (
                OmegaConf.to_container(declaration, resolve=True)
                if OmegaConf.is_config(declaration)
                else dict(declaration)
            )
            prim_path = scene_prim_path(data["prim_path"], namespace)
            paths.append(prim_path)
            if "position_entity" in data:
                data["position"] = positions.get(data["position_entity"])
            sigs.append((prim_path, data))
        return tuple(sigs), tuple(paths)

    @staticmethod
    def _plan_incremental_rebuild(
        previous_specs,
        previous_objects,
        previous_imports,
        new_entities,
        new_imports,
        *,
        namespace,
        entity_bindings=None,
        appearance_roots=(),
    ):
        """Diff old vs new scene specs so unchanged prims and room imports stay mounted."""
        bindings = dict(entity_bindings or {})
        old_specs = {name: spec for name, spec in previous_specs.items() if spec.role != "robot"}
        new_by_id = {e.entity_id: e for e in new_entities if e.role != "robot"}

        removable = []
        changed_paths = set()
        kept_ids = set()

        for name, old_spec in old_specs.items():
            old_obj = previous_objects.get(name)
            old_path = (
                old_obj.prim_path if old_obj is not None else bindings.get(name, old_spec.prim_path)
            )
            new_spec = new_by_id.get(name)
            if new_spec is not None:
                new_path = bindings.get(name, new_spec.prim_path)
                if IsaacWorld._entity_prim_signature(
                    old_spec, prim_path=old_path
                ) == IsaacWorld._entity_prim_signature(new_spec, prim_path=new_path):
                    kept_ids.add(name)
                    continue
            changed_paths.add(old_path)
            if name not in bindings and not (old_spec.parameters or {}).get("reuse_prim"):
                removable.append(old_path)

        for name, new_spec in new_by_id.items():
            if name not in kept_ids:
                changed_paths.add(bindings.get(name, new_spec.prim_path))

        old_imp_sigs, old_imp_paths = IsaacWorld._import_signatures(
            previous_imports, previous_specs.values(), namespace
        )
        new_imp_sigs, new_imp_paths = IsaacWorld._import_signatures(
            new_imports, new_entities, namespace
        )
        all_imp_paths = set(old_imp_paths) | set(new_imp_paths)

        def _overlaps(a, b):
            return a == b or a.startswith(b + "/") or b.startswith(a + "/")

        imports_changed = (old_imp_sigs != new_imp_sigs) or any(
            _overlaps(path, imp_path) for path in changed_paths for imp_path in all_imp_paths
        )
        render_paths = set(changed_paths)
        if imports_changed:
            render_paths.update(all_imp_paths)

        reset_appearance = imports_changed or any(
            _overlaps(path, root) for path in render_paths for root in (appearance_roots or ())
        )
        return removable, render_paths, imports_changed, reset_appearance, kept_ids

    @staticmethod
    def rebuild_batch(worlds, specs, env_ids, *, shared_sim, scene):
        """Replace selected assets, then restore every unaffected world's physical state.

        Topology edits invalidate PhysX tensor views shared by the batch. The
        transaction advances no task time and does not call reset on other worlds.
        """
        import copy
        import gc

        def _overlaps(a, b):
            return a == b or a.startswith(b + "/") or b.startswith(a + "/")

        selected = set(env_ids)
        saved = {i: world.capture_physics() for i, world in enumerate(worlds) if i not in selected}
        shared_sim.pause()
        paths = set()
        for i in selected:
            world = worlds[i]
            previous = world.scene
            template = copy.deepcopy(previous.loader.data)
            entity_bindings = template.get("entity_bindings", {})
            placed = SceneManager.place_spec(specs[i], world.namespace, world.offset)
            new_by_id = {entity.entity_id: entity for entity in placed.entities}
            for name, bound_path in entity_bindings.items():
                if name in new_by_id:
                    new_by_id[name] = replace(new_by_id[name], prim_path=bound_path)
            kept_paths = set()
            removable = []
            env_changed_paths = set()
            for name, obj in previous.objects.items():
                old_spec = previous.entity_specs.get(name)
                new_spec = new_by_id.get(name)
                is_bound = name in entity_bindings or bool(obj.spec.parameters.get("reuse_prim"))
                if _can_keep_object_on_rebuild(obj, old_spec, new_spec, is_bound=is_bound):
                    kept_paths.add(obj.prim_path)
                else:
                    env_changed_paths.add(obj.prim_path)
                    if not is_bound:
                        removable.append(obj.prim_path)
            for name, new_spec in new_by_id.items():
                if new_spec.role != "robot" and new_spec.prim_path not in kept_paths:
                    env_changed_paths.add(new_spec.prim_path)
            prev_imports = _resolved_import_signatures(
                previous.config.imports, previous.entity_specs, world.namespace
            )
            next_imports = _resolved_import_signatures(
                world.config.scene.imports, new_by_id, world.namespace
            )
            all_import_paths = {
                item["prim_path"] for item in (*(prev_imports or ()), *(next_imports or ()))
            }
            imports_unchanged = (
                prev_imports is not None
                and next_imports is not None
                and prev_imports == next_imports
                and not any(
                    _overlaps(path, imp_path)
                    for path in env_changed_paths
                    for imp_path in all_import_paths
                )
                and all(
                    shared_sim.stage.GetPrimAtPath(item["prim_path"]).IsValid()
                    for item in next_imports
                )
            )
            appearance_roots = (
                world.appearance._render_roots() if world.appearance is not None else ()
            )
            reset_appearance = (not imports_unchanged) or any(
                _overlaps(path, root) for path in env_changed_paths for root in appearance_roots
            )
            if reset_appearance and world.appearance is not None:
                # Restore bindings while their prims still exist. Replacement imports
                # or modified target prims need fresh targets on next reset_appearance().
                paths.update(appearance_roots)
                world.appearance.restore_surfaces()
                world.appearance = None
            paths.update(env_changed_paths)
            anchors = SceneManager.world_joint_anchors(shared_sim.stage, world.namespace)
            previous.close()
            for path in removable:
                shared_sim.stage.RemovePrim(path)
            world.scene = SceneManager(
                world.config.scene, contact_enabled=world.config.simulation.contact_sensor
            )
            world.scene.bind_cloned_scene(
                placed,
                shared_sim,
                template,
                world.namespace,
                world.namespace,
                world.offset,
            )
            # Imports can select different fixture assets or anchors after reseeding.
            if not imports_unchanged:
                can_diff_imports = (
                    prev_imports is not None
                    and next_imports is not None
                    and len({item["prim_path"] for item in prev_imports}) == len(prev_imports)
                    and len({item["prim_path"] for item in next_imports}) == len(next_imports)
                    and not any(
                        "deactivate_prims" in item for item in (*prev_imports, *next_imports)
                    )
                )
                if can_diff_imports:
                    prev_by_path = {item["prim_path"]: item for item in prev_imports}
                    next_by_path = {item["prim_path"]: item for item in next_imports}
                    reloaded_paths = set()
                    for path in prev_by_path:
                        if path not in next_by_path:
                            paths.add(path)
                            reloaded_paths.add(path)
                            shared_sim.stage.RemovePrim(path)
                    to_load = []
                    for raw_decl, item in zip(
                        world.config.scene.imports, next_imports, strict=True
                    ):
                        path = item["prim_path"]
                        if (
                            prev_by_path.get(path) == item
                            and shared_sim.stage.GetPrimAtPath(path).IsValid()
                            and not any(_overlaps(p, path) for p in env_changed_paths)
                        ):
                            continue
                        paths.add(path)
                        reloaded_paths.add(path)
                        if path in prev_by_path:
                            shared_sim.stage.RemovePrim(path)
                        to_load.append(raw_decl)
                    if reloaded_paths and "imports" in world.scene.loader.data:
                        world.scene.loader.data["imports"] = [
                            entry
                            for entry in world.scene.loader.data["imports"]
                            if entry.get("prim_path") not in reloaded_paths
                        ]
                    if to_load:
                        world.scene.loader.load_imports(specs[i], shared_sim, declarations=to_load)
                else:
                    world.scene.loader.data.pop("imports", None)
                    for declaration in previous.config.imports:
                        path = scene_prim_path(declaration.prim_path, world.namespace)
                        paths.add(path)
                        shared_sim.stage.RemovePrim(path)
                    world.scene.loader.load_imports(specs[i], shared_sim)
                    paths.update(
                        scene_prim_path(declaration.prim_path, world.namespace)
                        for declaration in world.config.scene.imports
                    )
            for entity in placed.entities:
                if entity.role == "robot":
                    world.robots[entity.entity_id].build(
                        entity, shared_sim, spawn=False, offset=world.offset
                    )
            world.build_scene_entities(
                bind_existing=True,
                offset=world.offset,
            )
            SceneManager.place_world_joint_anchors(shared_sim.stage, world.namespace, anchors)
            for obj in world.scene.objects.values():
                if obj.prim_path not in kept_paths:
                    paths.add(obj.prim_path)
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
            world.initialize_robots(dt)
            if i in selected:
                world.scene.initialize(dt)
        for i, state in saved.items():
            worlds[i].restore_physics(state)
        shared_sim.forward()
        for asset in scene.articulations.values():
            asset.update(dt)
        return paths

    def reset_appearance(self):
        from ruabench.env.scene.scene_manager import background_report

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
        for robot in self.robots.values():
            robot.reset()
        self.scene.initialize(self.physics_dt)
        if self.scene.contact_pairs is not None:
            self.scene.contact_pairs.reset_history()

    def settle(self, steps):
        """Let contacts settle without task updates, recording or episode clock advance."""
        dt = self.sim.get_physics_dt()
        self.initial_settle_steps = steps
        from ruabench.env.scene.scene_manager import paused_conveyors

        with paused_conveyors([self.scene]):
            for _ in range(steps):
                self.control_robots()
                self.scene.write_data()
                self.sim.step(render=False)
                self.update_robots(dt)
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
            self.control_robots()
        self.scene.write_data()
        if self.scene.contact_pairs is not None:
            self.scene.contact_pairs.begin_step((self.steps + 1) * dt)
        controlled = perf_counter() if profiled else 0.0
        self.sim.step(render=False)
        stepped = perf_counter() if profiled else 0.0
        self.update_robots(dt)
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
        robots = getattr(self, "robots", {})
        robot_states = (
            {name: arm.get_state() for name, arm in robots.items()} if len(robots) > 1 else {}
        )
        robot = dict(robot_states[self.robot.robot_id]) if robot_states else self.robot.get_state()
        state = {
            "sim_time_s": self.steps * self.physics_dt,
            "robot": robot,
            **({"robots": robot_states} if robot_states else {}),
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
        robots = getattr(self, "robots", {})
        arm_states = (
            {name: arm.get_state() for name, arm in robots.items()} if len(robots) > 1 else {}
        )
        robot_world = (
            dict(arm_states[self.robot.robot_id]) if arm_states else self.robot.get_state()
        )
        sim_time_s = self.steps * self.physics_dt
        world_needed = not local_only
        x, y, z = offset
        if (
            local_only
            and (not self.scene.rays or not (x or y or z))
            and hasattr(self.scene, "get_state_local")
        ):
            local_entities = self.scene.get_state_local(robot_world, offset)
            ray_entities = local_entities
            world_state = {
                "sim_time_s": sim_time_s,
                "robot": robot_world,
            }
        else:
            world_entities, local_entities = self.scene.get_state_pair(robot_world, offset)
            ray_entities = world_entities
            world_state = {
                "sim_time_s": sim_time_s,
                "robot": robot_world,
                "entities": world_entities,
            }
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
            local_robot = (
                robot_world
                if (local_only and not (x or y or z))
                else {
                    **robot_world,
                    "hand_position": [hp[0] - x, hp[1] - y, hp[2] - z],
                }
            )
        else:
            local_robot = robot_world if local_only else dict(robot_world)
        local_state = {
            "sim_time_s": sim_time_s,
            "robot": local_robot,
            "entities": local_entities,
        }
        if arm_states:
            if local_only and not (x or y or z):
                world_state["robots"] = arm_states
                local_state["robots"] = arm_states
            else:
                local_arms = {}
                for name, arm_state in arm_states.items():
                    row = dict(arm_state)
                    for field in (
                        "hand_position",
                        "finger_mid_position",
                        "left_finger_position",
                        "right_finger_position",
                    ):
                        if field in row:
                            px, py, pz = row[field]
                            row[field] = [px - x, py - y, pz - z]
                    if (x or y or z) and (
                        localize := getattr(robots[name], "localize_tool_state", None)
                    ):
                        localize(row, offset)
                        if name == self.robot.robot_id:
                            localize(local_robot, offset)
                    local_arms[name] = row
                world_state["robots"] = arm_states
                local_state["robots"] = local_arms
        world_needed = not local_only
        if self.scene.rays:
            rays = self.scene.get_ray_results(ray_entities, robot_world, lazy=local_only)
            if world_needed:
                world_state["rays"] = {name: dict(ray) for name, ray in rays.items()}
            local_state["rays"] = rays
        contacts = self.scene.contact_pairs
        if contacts is not None:
            pairs = contacts.get_pairs()
            if world_needed:
                world_state["contact_pairs"] = pairs
            local_state["contact_pairs"] = pairs
            if contacts.point_pairs or contacts.loaded_point_paths:
                points = list(contacts.points)
                if world_needed:
                    world_state["contact_points"] = points
                local_state["contact_points"] = points
            if include_contact_history:
                hist = self.contact_history()
                if world_needed:
                    world_state.update(hist)
                    local_state.update(copy.deepcopy(hist))
                else:
                    local_state.update(hist)
            elif getattr(contacts, "movable_paths", None):
                # The paired live snapshot needs the same step-resolved evidence
                # as get_state(), including brief contact between score ticks.
                rc = contacts.get_robot_contacts()
                ric = contacts.get_robot_indirect_contacts()
                if world_needed:
                    world_state["robot_contact_history"] = rc
                    world_state["robot_indirect_contact_history"] = ric
                    local_state["robot_contact_history"] = copy.deepcopy(rc) if rc else {}
                    local_state["robot_indirect_contact_history"] = (
                        copy.deepcopy(ric) if ric else {}
                    )
                else:
                    local_state["robot_contact_history"] = rc
                    local_state["robot_indirect_contact_history"] = ric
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

    def _update_wrist_cameras(self):
        camera = self.config.camera
        parents = {}
        for view in CameraUtils.wrist_views(camera):
            robot = self.robot if view == "wrist" else self.robots[view.removeprefix("wrist_")]
            parent = CameraUtils.wrist_mount(camera, view)["parent_frame"]
            parents[view] = [robot.frame_pose(parent)]
        if parents:
            self.camera.update_wrist(parents)

    def capture(self):
        self._update_wrist_cameras()
        return self.camera.capture(self.sim, self.timings if self.profiled else None)

    def prepare_recording(self):
        self._update_wrist_cameras()
        self.camera.warmup_for_recording(self.sim)

    def close(self):
        try:
            self.camera.close()
        finally:
            try:
                for robot in self.robots.values():
                    robot.close()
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
        isinstance(hz, (bool, np.bool_))
        or not isinstance(hz, (int, np.integer))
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
    if any(arm.get("gripper_max_width_m") is not None for arm in env_config.robot.arms.values()):
        if (
            env_config.robot.get("gripper_mode", "binary") not in {"binary", "incremental_position"}
            or not 0 < env_config.robot.get("gripper_step_m", 0.004) <= 0.04
        ):
            raise ValueError("invalid gripper mode or position step")
    if run_config.seed < 0 or run_config.mode not in {"offline", "realtime"}:
        raise ValueError("invalid run seed or mode")
    scale = validate_time_scale(run_config.get("time_scale", 1.0), mode=run_config.mode)
    if run_config.get("difficulty") is not None:
        difficulty_metadata(mode=run_config.mode, time_scale=scale, preset=run_config.difficulty)
    if env_config.rendering.hdr is None:
        raise ValueError("HDR lighting requires rendering.hdr (or --hdr)")
    physics_hz = env_config.simulation.physics_hz
    if physics_hz % run_config.control_hz or physics_hz % env_config.camera.frequency_hz:
        raise ValueError("control and camera frequencies must divide physics_hz")
    eval_hz = env_config.simulation.get("eval_hz", physics_hz)
    if (
        isinstance(eval_hz, (bool, np.bool_))
        or not isinstance(eval_hz, (int, np.integer))
        or eval_hz <= 0
        or physics_hz % eval_hz
        or eval_hz % run_config.control_hz
    ):
        raise ValueError("eval_hz must divide physics_hz and be a multiple of control_hz")
    positions = {name: cfg.position_m for name, cfg in env_config.robot.arms.items()}
    for entity in task_config.entities:
        if entity["role"] == "robot" and list(entity["position"]) != list(
            positions[entity["entity_id"]]
        ):
            raise ValueError("robot entity position must match robot.arms position_m")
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
    arms = objects["robot"].arms
    position = objects["scene"].workcell.robot_position_m
    if position is not None and len(arms) == 1:
        only_arm = next(iter(arms.values()))
        only_arm.position_m = position
    wrist = objects["camera"].wrist
    if wrist.enabled and len(arms) > 1:
        if "arm_ids" not in wrist:
            wrist.arm_ids = list(arms)
        if set(wrist.get("arm_ids", ())) - set(arms):
            raise ValueError("camera.wrist.arm_ids must refer to configured arms")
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
