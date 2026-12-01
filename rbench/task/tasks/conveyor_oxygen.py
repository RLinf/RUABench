"""Experimental long-horizon tasks using continuous source-task processes."""

from dataclasses import replace
from math import dist, isfinite

from omegaconf import OmegaConf

from rbench.env.scene.scene_types import DeviceCommand, SceneBuilder, configured_entities
from rbench.experts.base import Decision
from rbench.experts.manipulation import Manipulation
from rbench.experts.sequence import manipulation
from rbench.task.base import BaseTask, TaskResult, TaskStatus
from rbench.task.language import instruction_template
from rbench.task.shared.composition import grasped_with_contact, source_config
from rbench.task.tasks.iron_oxygen import IronOxygenTask
from rbench.task.tasks.lid_prop import LidPropTask

OXYGEN_APPARATUS_XY = {"lamp": (-0.28, -0.26), "stand": (-0.56, -0.32), "lid_pad": (-0.60, 0.30)}


class SharedSceneTask(BaseTask):
    """Small lifecycle adapter; concrete tasks own geometry and scoring decisions.

    Components use their original names locally. Bindings explicitly identify the
    same physical body across components; all other names are namespaced. Scene
    assembly rejects conflicting owners rather than silently replacing geometry.
    """

    def __init__(self, config):
        self.config = config
        self.components = {}
        self.bindings = {}
        self.owners = {}
        self.completed = set()
        self._last_time = None
        self._name_cache = {}
        self._reverse_name_cache = {}
        self._non_robot_items = {}
        self._robot_ids = set()

    def add_component(self, name, task, *, bindings=None):
        if not name or name in self.components:
            raise ValueError("component names must be unique and nonempty")
        self.components[name] = task
        self.bindings[name] = dict(bindings or {})

    def physical_id(self, component, local_id):
        return self.bindings[component].get(local_id, f"{component}__{local_id}")

    def _names(self, component):
        if component in self._name_cache:
            return self._name_cache[component]
        builder = SceneBuilder()
        self.components[component].build_scene(builder)
        names = {e.entity_id: self.physical_id(component, e.entity_id) for e in builder.entities}
        self._robot_ids.update(names[e.entity_id] for e in builder.entities if e.role == "robot")
        self._name_cache[component] = names
        self._reverse_name_cache[component] = {physical: local for local, physical in names.items()}
        self._non_robot_items[component] = tuple(
            (local, physical)
            for local, physical in names.items()
            if physical not in self._robot_ids
        )
        return names

    @staticmethod
    def _parameters(parameters, names):
        # Only entity-reference fields are translated. USD part names and paths
        # belong to their source asset and must not be namespaced.
        result = dict(parameters)
        for key in ("support_contacts", "excluded_entity_collisions", "contact_entities"):
            if key in result:
                result[key] = [names.get(n, n) for n in result[key]]
        for key in ("parent_entity", "support_entity", "grasp_entity", "connected_entity"):
            if key in result:
                result[key] = names.get(result[key], result[key])
        return result

    def build_scene(self, builder):
        assembled = {}
        rays = []
        for name, task in self.components.items():
            local = SceneBuilder()
            task.build_scene(local)
            names = {e.entity_id: self.physical_id(name, e.entity_id) for e in local.entities}
            for entity in local.entities:
                target = names[entity.entity_id]
                if target in assembled:
                    if target not in self.owners:
                        raise ValueError(f"shared entity {target} requires an explicit owner")
                    if self.owners[target] != name:
                        continue
                elif target in self.owners and self.owners[target] != name:
                    continue
                prim = entity.prim_path
                if prim and target not in self.owners:
                    prim = f"/World/Components/{name}/" + prim.removeprefix("/World/")
                # The source prim path may bind an imported workcell. A shared
                # entity retains its owner's binding; independent imports require
                # an explicit per-component prim path in the concrete layout.
                assembled[target] = replace(
                    entity,
                    entity_id=target,
                    parameters=self._parameters(entity.parameters, names),
                    prim_path=prim,
                )
            for ray in local.rays:
                rays.append(
                    replace(
                        ray,
                        ray_id=f"{name}__{ray.ray_id}",
                        origin_entity=names.get(ray.origin_entity, ray.origin_entity),
                        exclude_entities=tuple(names.get(n, n) for n in ray.exclude_entities),
                    )
                )
        for target, owner in self.owners.items():
            if owner not in self.components or target not in assembled:
                raise ValueError(f"missing owner for shared entity {target}")
        prims = [e.prim_path for e in assembled.values() if e.prim_path]
        if len(prims) != len(set(prims)):
            raise ValueError("independent components bind the same USD prim; fix the layout")
        for entity in assembled.values():
            builder.add(entity)
        for ray in rays:
            builder.add_ray(ray)

    def component_state(self, name, state, *, include_state_fields=True):
        if name not in self._name_cache:
            self._names(name)
        if not include_state_fields:
            cache = getattr(self, "_comp_state_cache", None)
            if cache is not None and cache[0] is state and name in cache[1]:
                return cache[1][name]
        reverse = self._reverse_name_cache[name]
        state_entities = state["entities"]
        entities = {}
        for local, physical in self._non_robot_items[name]:
            raw = state_entities[physical]
            scn = raw.get("support_contact_n")
            scfw = raw.get("support_contact_force_w")
            if scn is None and scfw is None:
                entities[local] = raw
            else:
                entity = dict(raw)
                if scn is not None:
                    entity["support_contact_n"] = {
                        reverse.get(key, key): value for key, value in scn.items()
                    }
                if scfw is not None:
                    entity["support_contact_force_w"] = {
                        reverse.get(key, key): value for key, value in scfw.items()
                    }
                entities[local] = entity
        if include_state_fields:
            return {**state, **self.components[name].state_fields(), "entities": entities}
        res = {**state, "entities": entities}
        cache = getattr(self, "_comp_state_cache", None)
        if cache is None or cache[0] is not state:
            self._comp_state_cache = (state, {name: res})
        else:
            cache[1][name] = res
        return res

    def _expert_scope(self, value):
        if isinstance(value, str):
            scope, separator, _ = value.partition("__")
            return scope if separator and scope in self.components else None
        if isinstance(value, dict):
            for key in (
                "target_query",
                "name",
                "before_lift",
                "until",
                "condition",
                "object_id",
                "target_id",
                "support_id",
            ):
                scope = self._expert_scope(value.get(key))
                if scope is not None:
                    return scope
        return None

    def _expert_references(self, value, scope, *, local, key=""):
        names = self._names(scope)
        ids = {physical: name for name, physical in names.items()} if local else names
        if isinstance(value, dict):
            return {
                k: self._expert_references(v, scope, local=local, key=k) for k, v in value.items()
            }
        if isinstance(value, (tuple, list)):
            return [self._expert_references(v, scope, local=local, key=key) for v in value]
        if not isinstance(value, str):
            return value
        if key in {
            "object_id",
            "target_id",
            "support_id",
            "entity_id",
            "drawer_id",
            "contacts",
            "placement_support_id",
            "placement_support_ids",
        }:
            return ids.get(value, value)
        if key in {"name", "target_query"}:
            return value.removeprefix(scope + "__") if local else scope + "__" + value
        if key == "field" and value.startswith("entities."):
            parts = value.split(".")
            parts[1] = ids.get(parts[1], parts[1])
            return ".".join(parts)
        return value

    def expert_step(self, step, state):
        scope = self._expert_scope(step)
        if scope is None:
            return super().expert_step(step, state)
        local = self._expert_references(step, scope, local=True)
        result = self.components[scope].expert_step(local, self.component_state(scope, state))
        return self._expert_references(result, scope, local=False)

    def expert_condition(self, name, state, context, condition):
        scope = self._expert_scope(name)
        if scope is None:
            return super().expert_condition(name, state, context, condition)
        return self.components[scope].expert_condition(
            name.removeprefix(scope + "__"),
            self.component_state(scope, state),
            context,
            self._expert_references(condition, scope, local=True),
        )

    def expert_target(self, name, state, context, step):
        scope = self._expert_scope(name)
        if scope is None:
            return super().expert_target(name, state, context, step)
        return self.components[scope].expert_target(
            name.removeprefix(scope + "__"),
            self.component_state(scope, state),
            context,
            self._expert_references(step, scope, local=True),
        )

    def sample_episode(self, seed):
        self.begin_episode(seed)
        self._name_cache.clear()
        self._reverse_name_cache.clear()
        self._non_robot_items.clear()
        self._robot_ids.clear()
        for task in self.components.values():
            task.sample_episode(seed)
        self.completed.clear()
        self._last_time = None
        self.sampled = {
            "seed": seed,
            "components": {
                name: dict(getattr(t, "sampled", {})) for name, t in self.components.items()
            },
        }

    def reset(self, context, rng):
        self.completed.clear()
        self._last_time = None
        for name, task in self.components.items():
            task.reset(_ResetView(self, name, context), rng)

    def update(self, state, dt):
        now = state["sim_time_s"]
        if not isfinite(dt) or dt <= 0 or not isfinite(now):
            raise ValueError("composition requires finite time and positive dt")
        if self._last_time is not None and now < self._last_time:
            raise ValueError("component time cannot go backwards without reset")
        self._last_time = now
        commands = []
        # Completed components keep updating. Their devices and physical
        # processes never pause merely because a checkpoint was reached.
        for name, task in self.components.items():
            for command in task.update(
                self.component_state(name, state, include_state_fields=False), dt
            ):
                if not hasattr(command, "entity_id"):
                    raise TypeError("component command must identify its physical entity")
                commands.append(
                    replace(command, entity_id=self.physical_id(name, command.entity_id))
                )
        return tuple(commands)

    def evaluate(self, state):
        metrics = {}
        statuses = []
        for name, task in self.components.items():
            result = task.evaluate(self.component_state(name, state, include_state_fields=False))
            statuses.append(result.status)
            metrics.update({f"{name}.{key}": value for key, value in result.metrics.items()})
            # Failures remain live after checkpoint success (e.g. a train
            # collision while the agent finishes loading the carton).
            if result.status == TaskStatus.FAILURE:
                return TaskResult(TaskStatus.FAILURE, f"{name}:{result.reason}", metrics)
            if result.status == TaskStatus.SUCCESS:
                self.completed.add(name)
        if state["sim_time_s"] >= self.config.timeout_s:
            return TaskResult(TaskStatus.FAILURE, "composition_timeout", metrics)
        complete = bool(statuses) and all(status == TaskStatus.SUCCESS for status in statuses)
        return TaskResult(
            TaskStatus.SUCCESS if complete else TaskStatus.RUNNING,
            "all_components_complete" if complete else "",
            metrics,
        )

    def state_fields(self):
        return {
            "composition": {
                "completed": sorted(self.completed),
                "components": {name: task.state_fields() for name, task in self.components.items()},
            }
        }

    def visual_commands_at_capture(self, state):
        commands = []
        for name, task in self.components.items():
            project = getattr(task, "visual_commands_at_capture", None)
            if project is not None:
                commands.extend(
                    replace(command, entity_id=self.physical_id(name, command.entity_id))
                    for command in project(
                        self.component_state(name, state, include_state_fields=False)
                    )
                )
        return tuple(commands)

    def video_labels(self, state):
        return (
            f"{self.task_id} | t={state['sim_time_s']:.2f}s",
            f"Completed: {len(self.completed)}/{len(self.components)} | One continuous scene clock",
        )


class _ResetView:
    def __init__(self, composition, name, context):
        self.composition, self.name, self.context = composition, name, context

    @property
    def entity_specs(self):
        return {
            local: replace(self.context.entity_specs[physical], entity_id=local)
            for local, physical in self.composition._names(self.name).items()
        }

    def set_initial_pose(self, entity_id, position, orientation=(1, 0, 0, 0)):
        physical = self.composition.physical_id(self.name, entity_id)
        if self.composition.owners.get(physical, self.name) == self.name:
            self.context.set_initial_pose(physical, position, orientation)

    def reset_connections(self):
        self.context.reset_connections()

    def get(self, entity_id):
        return self.context.get(self.composition.physical_id(self.name, entity_id))

    def select(self, *, role=None):
        return tuple(
            self.get(n) for n, e in self.entity_specs.items() if role is None or e.role == role
        )


class _SuppliedIron(IronOxygenTask):
    def __init__(self, config):
        config = OmegaConf.create(OmegaConf.to_container(config, resolve=True))
        drawers = set(config.drawer_ids)
        config.entities = [e for e in config.entities if e.entity_id not in drawers]
        config.drawer_ids = []
        config.fixture_slots_m = []
        super().__init__(config)

    def sample_episode(self, seed):
        self.begin_episode(seed)
        self.definitions = tuple(
            e
            for e in configured_entities(self.task_id, self.config.entities)
            if e.entity_id not in self.config.drawer_ids
        )
        self.sampled = {"seed": seed}
        self._reset_process()


class _FixtureToolbox(LidPropTask):
    def __init__(self, config, *, reserved=()):
        self.reserved = tuple(reserved)
        super().__init__(config)

    def _inside_table(self, entity, table, margin=0.005):
        exclusion = table.parameters.get("surface_exclusion_xy_m")
        if exclusion is not None:
            hx, hy = self._pose_bounds(entity)[:2]
            x, y = entity.position[:2]
            xmin, xmax, ymin, ymax = exclusion
            if (
                x + hx + margin > xmin
                and x - hx - margin < xmax
                and y + hy + margin > ymin
                and y - hy - margin < ymax
            ):
                return False
        if entity.entity_id in {"long_prop", "short_prop"}:
            if entity.position[0] + self._pose_bounds(entity)[0] > -0.16 or not all(
                self._separated(entity, other, 0.015) for other in self.reserved
            ):
                return False
        return super()._inside_table(entity, table, margin)

    def tool_delivered(self, state):
        # The holder's destination is the experiment, not the old wrench tray.
        # Actual removal still requires bearing support and is checked by update.
        return self.removal_started


class _BracedPropPlacement(Manipulation):
    def step(self, state, feedback):
        if self.phase in {"transfer", "prelower", "lower"} and feedback.status in {
            "executing",
            "cancelled",
            "succeeded",
        }:
            velocity = state["entities"][self.item_id].get("velocity", ())
            stationary = len(velocity) == 3 and sum(v * v for v in velocity) <= 0.015**2
            # Both supports must hold while the prop settles, even if its
            # physical contacts stop it short of the commanded pose.
            if not stationary:
                self._placement_ready_since = None
            elif self._placement_pose_arrived(state):
                if feedback.status == "executing":
                    return Decision("cancel", reason="braced_prop_contact")
                self.complete_when = None
                self._release_orientation = tuple(state["robot"]["hand_quaternion"])
                self._phase("release", state["sim_time_s"])
                return Decision()
        return super().step(state, feedback)


def _place_oxygen_toolbox_prop(step, sequence):
    if (
        step["object_id"] == "toolbox__long_prop"
        and step["target_id"] == "toolbox__box"
        and "release_when" in step
    ):
        return manipulation(step, sequence, skill_type=_BracedPropPlacement)
    return manipulation(step, sequence)


class ConveyorOxygenTask(SharedSceneTask):
    task_id = "CONVEYOR-OXYGEN-01"
    instruction = instruction_template("CONVEYOR-OXYGEN-01")
    expert_skills = {"place": _place_oxygen_toolbox_prop}
    _instruction_template = (
        "Retrieve the capped oxygen jar from the conveyor using its transport tray. "
        "Keep the jar seated and capped during transfer; set the tray down on "
        "the table before opening the jar. Prop open the toolbox "
        "and take out the iron-wire holder. Heat its coil and obtain sustained "
        "combustion inside that same jar. Oxidize at least {conversion:g}% of the "
        "initial reactive iron inside the jar and sustain the reaction for at least "
        "{seconds:g} seconds after leaving the lamp. Recover all used props and close the toolbox."
    )

    @property
    def _language_enabled(self):
        return self.config.get("supply_kind") == "lamp"

    def _describe_instruction(self):
        if self._language_enabled:
            return self.instructions[0]
        model = self.components["chemistry"].model.config
        template = self._instruction_template
        if self.config.get("supply_kind") == "lamp":
            template = (
                "Retrieve the alcohol lamp from the moving conveyor and set it upright "
                "on the worktable. Prop open the toolbox and take out the iron-wire holder. "
                "Heat its coil with the retrieved lamp, then place the coil inside the "
                "oxygen jar on the table. Oxidize at least {conversion:g}% of the initial "
                "reactive iron inside the jar and sustain the reaction for at least "
                "{seconds:g} seconds after leaving the lamp. Return the holder to its "
                "stand, recover all used props and close the toolbox."
            )
        return template.format(
            conversion=100 * model["required_jar_conversion_fraction"],
            seconds=model["required_sustained_reaction_s"],
        )

    config_fields = frozenset(
        {
            "entities",
            "required_dwell_s",
            "timeout_s",
            "supply_speed_m_s",
            "supply_departure_y_m",
            "carrier_parking_xy_m",
            "supply_kind",
            "lamp_station_xy_m",
        }
    )

    def __init__(self, config):
        super().__init__(config)
        chemistry_config = source_config("R-IRON-OXYGEN-01")
        jar = next(e for e in chemistry_config.entities if e.entity_id == "jar")
        supplied = next(e for e in config.entities if e.entity_id == "chemistry__jar")
        jar.asset_id = supplied.asset_id
        jar.parameters = OmegaConf.to_container(supplied.parameters, resolve=True)
        if config.get("supply_kind") == "lamp":
            shift = tuple(supplied.position[i] - jar.position[i] for i in range(3))
            lid = next(e for e in chemistry_config.entities if e.entity_id == "lid")
            lid.position = [lid.position[i] + shift[i] for i in range(3)]
            jar.role, jar.position = supplied.role, list(supplied.position)
            lamp = next(e for e in chemistry_config.entities if e.entity_id == "lamp")
            incoming = next(e for e in config.entities if e.entity_id == "chemistry__lamp")
            lamp.asset_id, lamp.role = incoming.asset_id, incoming.role
            lamp.position = list(incoming.position)
            lamp.parameters = OmegaConf.to_container(incoming.parameters, resolve=True)
        chemistry = _SuppliedIron(chemistry_config)
        toolbox_config = source_config("LID-PROP-01")
        toolbox_config.entities = [
            e
            for e in toolbox_config.entities
            if not e.entity_id.startswith("clutter_") and e.entity_id != "legacy_table_support"
        ]
        for entity in toolbox_config.entities:
            parameters = entity.get("parameters", {})
            if "excluded_entity_collisions" in parameters:
                parameters.excluded_entity_collisions = [
                    n for n in parameters.excluded_entity_collisions if n != "legacy_table_support"
                ]
        for entity in toolbox_config.entities:
            if entity.entity_id in {"box", "lid", "tool", "insert"}:
                entity.position = [
                    entity.position[0] - 0.175,
                    entity.position[1] + 0.35,
                    entity.position[2],
                ]
            elif entity.entity_id == "delivery":
                entity.position = [-0.58, -0.55, entity.position[2]]
            elif entity.entity_id == "table_support":
                table = next(e for e in config.entities if e.entity_id == "table_support")
                entity.position = list(table.position)
                entity.asset_id = table.asset_id
                entity.prim_path = table.prim_path
                entity.parameters = OmegaConf.to_container(table.parameters, resolve=True)
        toolbox_config.expert_recovery_position_xy_m = None
        toolbox_config.layout_randomization.translation_xy_m.delivery = [0, 0]
        toolbox_config.layout_randomization.box_nominal_yaw_degrees = 0
        # Keep the prop nearer the hinge so the supported lid and rod leave
        # clearance for the robot to reach this deeper, floor-seated holder.
        toolbox_config.expert_prop_offset_box_m[0] += 0.08
        toolbox_config.layout_randomization.prop_sampling_regions_xy_m = [
            [-0.72, -0.18, -0.52, 0.52]
        ]
        reserved = [
            replace(e, position=(*OXYGEN_APPARATUS_XY[e.entity_id], e.position[2]))
            for e in chemistry.definitions
            if e.entity_id in OXYGEN_APPARATUS_XY
        ]
        reserved.extend(
            replace(e, parameters={**e.parameters, "half_size": [0.12, 0.12, 0.2]})
            for e in chemistry.definitions
            if e.role == "robot"
        )
        if config.get("supply_kind") == "lamp":
            reserved.extend(e for e in chemistry.definitions if e.entity_id == "jar")
        else:
            carrier = next(e for e in config.entities if e.entity_id == "carrier")
            self.carrier_interior_half_size = tuple(carrier.parameters.interior_half_size)
            reserved.extend(
                replace(
                    e,
                    entity_id="carrier_parking",
                    position=(*config.carrier_parking_xy_m, 0.8),
                    parameters=OmegaConf.to_container(carrier.parameters, resolve=True),
                )
                for e in chemistry.definitions
                if e.entity_id == "jar"
            )
        toolbox = _FixtureToolbox(toolbox_config, reserved=reserved)
        chemistry.config.timeout_s = config.timeout_s
        toolbox.config.timeout_s = config.timeout_s
        self.add_component(
            "chemistry",
            chemistry,
            bindings={"panda": "panda", "table_support": "table_support", "fixture": "fixture"},
        )
        self.add_component(
            "toolbox",
            toolbox,
            bindings={"panda": "panda", "table_support": "table_support", "tool": "fixture"},
        )
        self.owners = {"panda": "chemistry", "table_support": "toolbox", "fixture": "chemistry"}
        self.sample_episode(0)

    def validate_config(self):
        super().validate_config()
        for component in self.components.values():
            component.validate_config()

    def sample_episode(self, seed):
        super().sample_episode(seed)
        chemistry, toolbox = self.components["chemistry"], self.components["toolbox"]
        self.instruction = self._describe_instruction()
        fixture = next(e for e in chemistry.definitions if e.entity_id == "fixture")
        box = next(e for e in toolbox.definitions if e.entity_id == "box")
        # A diagonal stable resting pose fits the long source holder into the
        # existing toolbox. Contact/grasp acceptance still requires native tests.
        from math import cos, pi, sin

        position = (box.position[0], box.position[1], box.position[2] + 0.02)
        parameters = {
            **fixture.parameters,
            "initial_orientation_wxyz": [
                cos((toolbox.layout_yaw + pi / 6) / 2),
                0,
                0,
                sin((toolbox.layout_yaw + pi / 6) / 2),
            ],
            "support_contacts": ["jar", "stand", "toolbox__box", "toolbox__lid"],
        }
        fixture = replace(fixture, position=position, parameters=parameters)
        chemistry.definitions = tuple(
            fixture if e.entity_id == "fixture" else e for e in chemistry.definitions
        )
        if self.config.get("supply_kind") == "lamp":
            jar = next(e for e in chemistry.definitions if e.entity_id == "jar")
            original_jar = next(e for e in chemistry.config.entities if e.entity_id == "jar")
            delta = tuple(jar.position[i] - original_jar.position[i] for i in range(3))
            chemistry.definitions = tuple(
                replace(e, position=tuple(e.position[i] + delta[i] for i in range(3)))
                if e.entity_id == "lid"
                else e
                for e in chemistry.definitions
            )
        else:
            jar = next(e for e in chemistry.definitions if e.entity_id == "jar")
            carrier = next(e for e in self.config.entities if e.entity_id == "carrier")
            incoming = (
                carrier.position[0],
                carrier.position[1],
                carrier.position[2] + carrier.parameters.support_height_m + 0.002,
            )
            delta = tuple(incoming[i] - jar.position[i] for i in range(3))
            chemistry.definitions = tuple(
                replace(
                    e,
                    role="movable",
                    position=tuple(e.position[i] + delta[i] for i in range(3)),
                    parameters={
                        **e.parameters,
                        "kinematic": False,
                        "robot_contact": True,
                        "support_contacts": [
                            *e.parameters.get("support_contacts", []),
                            "conveyor",
                            "carrier",
                        ],
                    },
                )
                if e.entity_id in {"jar", "lid"}
                else e
                for e in chemistry.definitions
            )
        chemistry.definitions = tuple(
            replace(
                e,
                position=(*OXYGEN_APPARATUS_XY[e.entity_id], e.position[2])
                if e.entity_id in OXYGEN_APPARATUS_XY
                and not (self.config.get("supply_kind") == "lamp" and e.entity_id == "lamp")
                else e.position,
                parameters={
                    **e.parameters,
                    "collider_contacts": False,
                    **(
                        {
                            "solver_position_iteration_count": 4,
                            "solver_velocity_iteration_count": 1,
                        }
                        if e.entity_id in {"lid", "lamp", "fixture"}
                        else {}
                    ),
                }
                if e.entity_id in {"jar", "stand", "lid_pad", "lid", "lamp", "fixture"}
                else e.parameters,
            )
            for e in chemistry.definitions
        )
        # Keep toolbox__lid collider_contacts intact because LidPropTask reads its ContactSensor.
        toolbox.definitions = tuple(
            replace(fixture, entity_id="tool")
            if e.entity_id == "tool"
            else replace(
                e,
                parameters={
                    **e.parameters,
                    "solver_position_iteration_count": 4,
                    "solver_velocity_iteration_count": 1,
                },
            )
            if e.entity_id == "lid"
            else replace(
                e,
                parameters={
                    **e.parameters,
                    "collider_contacts": False,
                    **(
                        {
                            "solver_position_iteration_count": 4,
                            "solver_velocity_iteration_count": 1,
                        }
                        if e.entity_id in {"long_prop", "short_prop"}
                        else {}
                    ),
                },
            )
            if e.entity_id in {"box", "delivery", "long_prop", "short_prop"}
            else e
            for e in toolbox.definitions
            if e.entity_id != "insert"
        )
        toolbox.specs["tool"] = replace(fixture, entity_id="tool")
        toolbox.origins["tool"] = position
        toolbox.sampled["initial_positions_m"]["tool"] = list(position)
        toolbox.sampled["initial_positions_m"].pop("insert", None)
        toolbox.sampled["initial_orientations_wxyz"]["tool"] = parameters[
            "initial_orientation_wxyz"
        ]
        toolbox.sampled["initial_orientations_wxyz"].pop("insert", None)
        toolbox.sampled["selected_assets"]["tool"] = fixture.parameters["usd_path"]
        toolbox.sampled["selected_assets"].pop("insert", None)
        toolbox.sampled["tool_yaw_relative_degrees"] = 30.0
        toolbox.tool_yaw = pi / 6
        self.sampled["components"]["toolbox"] = dict(toolbox.sampled)
        self.received = False
        self.staged_closed = False
        self.staging_since = None
        self.transport_fault = None
        self.lamp_staged = False
        self._last_supply_speed = None
        self._supply_kind = self.config.get("supply_kind")
        self._supply_speed = float(self.config.supply_speed_m_s)
        self._supply_departure_y = float(self.config.supply_departure_y_m)
        self._lamp_station_xy = (
            tuple(float(v) for v in self.config.lamp_station_xy_m)
            if self.config.get("lamp_station_xy_m") is not None
            else None
        )

    def build_scene(self, builder):
        super().build_scene(builder)
        for e in configured_entities(self.task_id, self.config.entities):
            if e.entity_id in {"conveyor", "carrier"}:
                builder.add(e)

    def reset(self, context, rng):
        super().reset(context, rng)
        self.received = False
        self.staged_closed = False
        self.staging_since = None
        self.transport_fault = None
        self.lamp_staged = False
        self._last_supply_speed = None

    def jar_seated_in_carrier(self, state):
        jar, carrier = (state["entities"][n] for n in ("chemistry__jar", "carrier"))
        delta = [jar["position"][i] - carrier["position"][i] for i in range(3)]
        xy = [sum(delta[j] * carrier["rotation"][j][i] for j in range(3)) for i in (0, 1)]
        inside = all(
            abs(xy[i]) + jar["half_size"][i] <= self.carrier_interior_half_size[i] for i in (0, 1)
        )
        return (
            inside
            and jar["rotation"][2][2] > 0.99
            and carrier["rotation"][2][2] > 0.99
            and abs(jar["position"][2] - carrier["floor_z"]) < 0.012
            and jar.get("support_contact_n", {}).get("carrier", 0) > 0.02
        )

    def update(self, state, dt):
        commands = super().update(state, dt)
        speed = getattr(self, "_supply_speed", None)
        if speed is None:
            speed = self.config.supply_speed_m_s
        conveyor_cmd = ()
        if speed != getattr(self, "_last_supply_speed", None):
            self._last_supply_speed = speed
            conveyor_cmd = (DeviceCommand("conveyor", speed),)
        supply_kind = getattr(self, "_supply_kind", None)
        if supply_kind is None:
            supply_kind = self.config.get("supply_kind")
        if supply_kind == "lamp":
            lamp = state["entities"]["chemistry__lamp"]
            self.received |= grasped_with_contact(lamp)
            station_xy = getattr(self, "_lamp_station_xy", None)
            if station_xy is None:
                station_xy = self.config.lamp_station_xy_m
            lv = lamp["velocity"]
            stable = (
                self.received
                and not lamp.get("grasped", False)
                and (lamp.get("contact_force_n") or {}).get("robot_n", 0) < 0.05
                and lamp.get("support_contact_n", {}).get("table_support", 0) > 0.05
                and lamp["rotation"][2][2] > 0.99
                and dist(lamp["position"][:2], station_xy) < 0.03
                and (lv[0] * lv[0] + lv[1] * lv[1] + lv[2] * lv[2]) < 0.0009
            )
            now = state["sim_time_s"]
            self.staging_since = (
                (now if self.staging_since is None else self.staging_since) if stable else None
            )
            self.lamp_staged |= self.staging_since is not None and now - self.staging_since >= 0.5
            return (*commands, *conveyor_cmd) if conveyor_cmd else commands
        carrier = state["entities"]["carrier"]
        seated = self.jar_seated_in_carrier(state)
        closed = not self.components["chemistry"].flags["lid_open"]
        if self.received and not self.staged_closed and not closed:
            self.transport_fault = {
                "sim_time_s": state["sim_time_s"],
                "jar": {
                    key: state["entities"]["chemistry__jar"][key]
                    for key in ("position", "rotation")
                },
                "lid": {
                    key: state["entities"]["chemistry__lid"][key]
                    for key in ("position", "rotation", "support_contact_n")
                },
            }
        if grasped_with_contact(carrier) and seated and closed:
            self.received = True
        cv = carrier["velocity"]
        stable = (
            self.received
            and seated
            and closed
            and not carrier.get("grasped", False)
            and (carrier.get("contact_force_n") or {}).get("robot_n", 0) < 0.05
            and carrier.get("support_contact_n", {}).get("table_support", 0) > 0.05
            and carrier.get("support_contact_n", {}).get("conveyor", 0) < 0.01
            and (cv[0] * cv[0] + cv[1] * cv[1] + cv[2] * cv[2]) < 0.0009
        )
        now = state["sim_time_s"]
        self.staging_since = (
            (now if self.staging_since is None else self.staging_since) if stable else None
        )
        self.staged_closed |= self.staging_since is not None and now - self.staging_since >= 0.5
        return (*commands, *conveyor_cmd) if conveyor_cmd else commands

    def evaluate(self, state):
        departure_y = getattr(self, "_supply_departure_y", None)
        if departure_y is None:
            departure_y = self.config.supply_departure_y_m
        supply_kind = getattr(self, "_supply_kind", None)
        if supply_kind is None:
            supply_kind = self.config.get("supply_kind")
        if supply_kind == "lamp":
            lamp = state["entities"]["chemistry__lamp"]
            if lamp["position"][2] < 0.6:
                return TaskResult(TaskStatus.FAILURE, "lamp_dropped")
            if not self.received and lamp["position"][1] > departure_y:
                return TaskResult(TaskStatus.FAILURE, "lamp_missed_supply_window")
            result = super().evaluate(state)
            fixture = state["entities"]["fixture"]
            fv = fixture["velocity"]
            parked = (
                not fixture.get("grasped", False)
                and (fixture.get("contact_force_n") or {}).get("robot_n", 0) < 0.05
                and fixture.get("support_contact_n", {}).get("chemistry__stand", 0) > 0.02
                and (fv[0] * fv[0] + fv[1] * fv[1] + fv[2] * fv[2]) < 0.0009
            )
            if result.status == TaskStatus.SUCCESS and not (self.lamp_staged and parked):
                return TaskResult(TaskStatus.RUNNING, metrics=result.metrics)
            return result
        jar = state["entities"]["chemistry__jar"]
        if (
            self.received
            and not self.staged_closed
            and self.components["chemistry"].flags["lid_open"]
        ):
            return TaskResult(TaskStatus.FAILURE, "oxygen_jar_opened_during_transport")
        if state["entities"]["carrier"]["position"][2] < 0.6:
            return TaskResult(TaskStatus.FAILURE, "carrier_lost")
        if not self.received and jar["position"][1] > departure_y:
            return TaskResult(TaskStatus.FAILURE, "oxygen_jar_missed_supply_window")
        result = super().evaluate(state)
        if result.status == TaskStatus.SUCCESS and not (self.received and self.staged_closed):
            return TaskResult(TaskStatus.RUNNING, metrics=result.metrics)
        return result

    def state_fields(self):
        return {
            **super().state_fields(),
            "transport": {
                "supply_kind": self.config.get("supply_kind", "jar"),
                "received": self.received,
                "staged_closed": self.staged_closed,
                "lamp_staged": self.lamp_staged,
                "fault_sample": self.transport_fault,
            },
        }

    def expert_condition(self, name, state, context, condition):
        if name == "cap_release_ready":
            lid = state["entities"]["chemistry__lid"]
            pad = state["entities"]["chemistry__lid_pad"]
            nx, ny, nz = (row[2] for row in lid["rotation"])
            sine = min(1.0, (nx * nx + ny * ny) ** 0.5)
            cosine = max(0.0, min(1.0, nz))
            direction = (nx / sine, ny / sine) if sine > 1e-8 else (0.0, 0.0)
            radius = max(lid["half_size"][:2])
            edge_gap = lid["position"][2] - radius * sine - pad["floor_z"]
            settled_xy = [lid["position"][i] - radius * (1 - cosine) * direction[i] for i in (0, 1)]
            force = lid.get("contact_force_n", {})
            return bool(
                nz > 0.25
                and 0.015 <= edge_gap <= 0.035
                and dist(settled_xy, pad["position"][:2]) < 0.02
                and lid.get("grasped", False)
                and min(force.get("left_finger_n", 0), force.get("right_finger_n", 0)) > 0.1
                and sum(v * v for v in lid["velocity"]) < 0.02**2
            )
        if name == "lamp_staged":
            return self.lamp_staged
        if name == "transport_staged":
            return self.staged_closed
        return super().expert_condition(name, state, context, condition)

    def expert_step(self, step, state):
        query = step.get("target_query")
        if query == "rod_recovery_place":
            rod = state["entities"]["toolbox__long_prop"]
            extent = sum(abs(rod["rotation"][2][j]) * rod["half_size"][j] for j in range(3))
            # Keep the measured grip during table contact; the released rod
            # settles under gravity and must satisfy the original recovery rule.
            return {
                **step,
                "settings": {
                    **step.get("settings", {}),
                    "transport_height_m": max(1.15, state["robot"]["finger_mid_position"][2]),
                    "placement_root_height_m": extent,
                    "placement_clearance_m": 0.0,
                    "keep_object_upright": False,
                    "hold_grasp_orientation": True,
                    "require_precise_placement": True,
                    "descent_linear_axis": None,
                    "allow_free_contact_placement": True,
                    "stop_on_support": True,
                    "release_on_support": True,
                    "placement_contact_tolerance_m": 0.012,
                    "placement_contact_overshoot_m": 0.003,
                },
            }

        if query == "oxygen_fixture_high" or (
            query == "oxygen_lamp_high" and "orientation_wxyz" not in step
        ):
            # Separate extraction and translation from wrist reorientation so
            # the holder remains seated between the fingers during transport.
            return {
                **step,
                "orientation_wxyz": list(state["entities"]["fixture"]["orientation_wxyz"]),
                **({"linear_axis": "z"} if query == "oxygen_fixture_high" else {}),
                "orientation_path_tolerance_rad": 0.06,
                "time_scale": 2,
            }
        if step.get("target_query") in {
            "lamp_parking",
            "carrier_parking",
            "oxygen_lamp_high",
            "oxygen_lamp_heat",
            "oxygen_jar_high",
            "oxygen_jar_insert",
            "cap_release_high",
            "cap_release_low",
            "cap_release_place",
        }:
            # These queries belong to the combined scene, even when the object
            # belongs to the chemistry component.
            if query in {"cap_release_high", "cap_release_low"}:
                # Freeze a measured finger target for this move; a round lid
                # may slowly precess without changing the fixed wrist pose.
                prepared = dict(step)
                prepared.pop("target_query")
                prepared["position_m"] = self.expert_target(query, state, {}, step)
                return prepared
            if query == "cap_release_place":
                lid = state["entities"]["chemistry__lid"]
                pad = state["entities"]["chemistry__lid_pad"]
                return {
                    **step,
                    "settings": {
                        **step["settings"],
                        "transport_height_m": state["robot"]["finger_mid_position"][2],
                        "placement_root_height_m": lid["position"][2] - pad["floor_z"],
                    },
                }
            return step
        result = super().expert_step(step, state)
        settings = result.get("settings", {})
        if (
            result.get("skill") == "grasp"
            and result.get("object_id") == "fixture"
            and result.get("support_id") == "toolbox__box"
        ):
            result = {
                **result,
                "settings": {
                    **settings,
                    "gripper_yaw_rad": 0.0,
                    "approach_tolerance_m": 0.004,
                    "grasp_tolerance_m": 0.004,
                    "grasp_position_bias_limit_m": 0.004,
                    "descent_linear_axis": "z",
                    "pre_grasp_waypoints_m": [
                        [*state["entities"]["fixture"]["position"][:2], 1.35]
                    ],
                },
            }
        if (
            result.get("skill") == "grasp"
            and result.get("object_id") == "toolbox__long_prop"
            and settings.get("lift_after_grasp", True)
        ):
            from rbench.motion.types import Pose

            rod, box = (state["entities"][n] for n in ("toolbox__long_prop", "toolbox__box"))
            delta = [rod["position"][i] - box["position"][i] for i in range(3)]
            local = [sum(delta[j] * box["rotation"][j][i] for j in range(3)) for i in (0, 1)]
            clearance_sq = sum(max(0, abs(local[i]) - box["half_size"][i]) ** 2 for i in (0, 1))
            if clearance_sq < 0.09**2:
                # Near the box, approach the rod away from the lid rather than
                # putting the palm over its centre. The physical grip still
                # requires the same bilateral contact and stable lift.
                offset = Pose((0, 0, 0), tuple(settings["grasp_orientation_wxyz"])).apply(
                    (0.1, 0, 0)
                )
                sign = max(
                    (-1, 1),
                    key=lambda side: dist(
                        [rod["position"][i] + side * offset[i] for i in (0, 1)],
                        box["position"][:2],
                    ),
                )
                result = {
                    **result,
                    "settings": {**settings, "grasp_tool_offset_m": [sign * 0.1, 0, 0]},
                }
        if (
            result.get("skill") == "grasp"
            and result.get("object_id") == "toolbox__long_prop"
            and not settings.get("lift_after_grasp", True)
        ):
            from math import cos, radians, sin, sqrt

            from rbench.motion.types import Pose

            rod = state["entities"]["toolbox__long_prop"]
            orientation = (
                Pose((0, 0, 0), tuple(rod["orientation_wxyz"]))
                .compose(Pose((0, 0, 0), (sqrt(0.5), 0, -sqrt(0.5), 0)))
                .compose(Pose((0, 0, 0), (cos(radians(120)), sin(radians(120)), 0, 0)))
                .orientation_wxyz
            )
            offset = Pose((0, 0, 0), orientation).apply((0.1, 0, -0.035))
            # The settled rod can roll under the lid. Grip its upper segment
            # from the front, with the palm clear of the lid plate.
            result = {
                **result,
                "contacts": [],
                "settings": {
                    **settings,
                    "grasp_orientation_wxyz": list(orientation),
                    "grasp_tool_offset_m": [0.1, 0, -0.035],
                    "pre_grasp_waypoints_m": [
                        [rod["position"][0] + offset[0], rod["position"][1] + offset[1], 1.35]
                    ],
                    "approach_clearance_m": 0.05,
                    "approach_tolerance_m": 0.004,
                    "descent_linear_axis": "z",
                },
            }
        return result

    def expert_target(self, name, state, context, step):
        if name == "rod_recovery_place":
            destination = super().expert_target("toolbox__recovery_site", state, context, step)
            return {
                **destination,
                "position": (destination["position"][0] + 0.12, *destination["position"][1:]),
                "placement_orientation_wxyz": state["entities"]["toolbox__long_prop"][
                    "orientation_wxyz"
                ],
            }
        if name == "cap_release_place":
            lid = state["entities"]["chemistry__lid"]
            pad = state["entities"]["chemistry__lid_pad"]
            return {**pad, "position": (*lid["position"][:2], pad["floor_z"])}
        if name in {"cap_release_high", "cap_release_low"}:
            lid = state["entities"]["chemistry__lid"]
            pad = state["entities"]["chemistry__lid_pad"]
            nx, ny, nz = (row[2] for row in lid["rotation"])
            sine = min(1.0, (nx * nx + ny * ny) ** 0.5)
            cosine = max(0.0, min(1.0, nz))
            direction = (nx / sine, ny / sine) if sine > 1e-8 else (0.0, 0.0)
            radius = max(lid["half_size"][:2])
            # Estimate a rim pivot that leaves the circular lid centred after
            # settling. Actual released support remains the completion check.
            centre = [pad["position"][i] + radius * (1 - cosine) * direction[i] for i in (0, 1)]
            clearance = 0.23 if name.endswith("high") else 0.025
            centre.append(pad["floor_z"] + radius * sine + clearance)
            finger = state["robot"]["finger_mid_position"]
            return [centre[i] + finger[i] - lid["position"][i] for i in range(3)]
        if name == "lamp_parking":
            table = state["entities"]["table_support"]
            return {**table, "position": (*self.config.lamp_station_xy_m, table["floor_z"])}
        if name == "carrier_parking":
            table = state["entities"]["table_support"]
            return {**table, "position": (*self.config.carrier_parking_xy_m, table["floor_z"])}
        if name == "oxygen_lamp_preheat":
            lamp = state["entities"]["chemistry__lamp"]["position"]
            return [lamp[0] - 0.122, lamp[1], 1.12]
        if name in {"oxygen_lamp_high", "oxygen_lamp_heat"}:
            lamp = state["entities"]["chemistry__lamp"]["position"]
            return [lamp[0] - 0.122, lamp[1], 1.3 if name.endswith("high") else lamp[2] + 0.119]
        if name in {"oxygen_jar_high", "oxygen_jar_insert"}:
            jar = state["entities"]["chemistry__jar"]["position"]
            return [jar[0] - 0.014, jar[1], 1.3 if name.endswith("high") else jar[2] + 0.275]
        if name == "oxygen_fixture_high":
            fixture = state["entities"]["fixture"]["position"]
            # Clear the remembered support-contact band before free transport.
            # The next move checks the full box and lid, including their walls.
            floor = state["entities"]["toolbox__box"]["floor_z"]
            return [*fixture[:2], floor + 0.035]
        return super().expert_target(name, state, context, step)
