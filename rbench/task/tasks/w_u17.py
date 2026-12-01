from copy import deepcopy
from dataclasses import asdict, dataclass, replace
from math import cos, isfinite, radians, sin, sqrt

from rbench.env.scene.scene_types import DeviceCommand, configured_entities
from rbench.task.base import TaskResult as TaskResult
from rbench.task.base import TaskStatus as TaskStatus
from rbench.task.language import instruction_template
from rbench.task.shared.rules import RuleInstance as RuleInstance
from rbench.task.shared.rules import RuleTask as RuleTask
from rbench.task.shared.scoring import reset_scoring, scored_evaluation

__all__ = ["Task", "choose_finish"]

WEIGHTS = {"r1": 15, "r2": 15, "r3": 60, "finish": 10}


def choose_finish(entity, rng):
    choices = entity.parameters.get("asset_choices")
    if not choices:
        return entity
    selected = rng.choice(choices)
    parameters = dict(selected["parameters"])
    for key in ("robot_contact", "collider_contacts", "contact_target", "support_contacts"):
        if key in entity.parameters:
            parameters[key] = deepcopy(entity.parameters[key])
    return replace(entity, asset_id=selected["asset_id"], parameters=parameters)


class Task(RuleTask):
    task_id = "W-U17"
    subtask_weights = WEIGHTS
    instruction = instruction_template("W-U17")

    config_fields = RuleTask.config_fields | {
        "pickup_yaw_deg",
        "carrier_x_jitter_m",
        "carrier_y_jitter_m",
        "carrier_group_jitter_m",
        "inspection_dwell_s",
        "lid_root_height_m",
        "lid_parking_position_m",
        "lid_overflow_position_m",
        "lid_stack_pitch_m",
        "lid_parking_positions_m",
        "lid_pre_grasp_width_m",
        "lid_pickup_prediction_limit_s",
    }

    def validate_config(self):
        super().validate_config()
        if not 0 < self.config.inspection_dwell_s <= 2:
            raise ValueError("inspection_dwell_s must be in (0, 2]")
        if not 0.005 <= self.config.lid_root_height_m <= 0.1:
            raise ValueError("The lid anchor must match the declared box geometry")
        if not 0 < self.config.get("lid_pre_grasp_width_m", 0.05) <= 0.08:
            raise ValueError("Lid pre-grasp opening must fit the gripper")
        if not 0 <= self.config.get("lid_pickup_prediction_limit_s", 0.15) <= 1:
            raise ValueError("Lid pickup prediction must be in [0, 1] seconds")
        if (
            not isfinite(self.config.lid_stack_pitch_m)
            or not 0.001 <= self.config.lid_stack_pitch_m <= 0.1
        ):
            raise ValueError("Stack spacing requires a finite cover height")
        lid = next(
            e
            for e in configured_entities(self.task_id, self.config.entities)
            if e.entity_id == "lid_prototype"
        )
        if "angle_limits_rad" not in lid.parameters:
            parts = lid.parameters["parts"]
            height = max(p["position"][2] + p["half_size"][2] for p in parts) - min(
                p["position"][2] - p["half_size"][2] for p in parts
            )
            if not height - 1e-8 <= self.config.lid_stack_pitch_m <= height + 0.001:
                raise ValueError("Stack spacing must match the declared cover geometry")
        positions = self.config.get("lid_parking_positions_m")
        if positions is not None and (
            len(positions) != 5
            or any(len(p) != 3 or not all(isfinite(v) for v in p) for p in positions)
        ):
            raise ValueError("Five separate covers require five finite parking positions")
        for name in ("lid_parking_position_m", "lid_overflow_position_m"):
            position = getattr(self.config, name)
            if len(position) != 3 or not all(isfinite(v) for v in position):
                raise ValueError(f"{name} requires finite xyz")

    @reset_scoring
    def sample_episode(self, seed):
        self.begin_episode(seed)
        rng = self.rng
        self.instance = RuleInstance.sample(self.config.rule_kind, seed, rng=self.rng)
        rng = self.rng
        declared = []
        for entity in configured_entities(self.task_id, self.config.entities):
            choices = entity.parameters.get("asset_choices")
            if choices:
                if entity.entity_id.startswith("piece_"):
                    entity = choose_finish(entity, rng)
                else:
                    # Retain the original stream's one-option box draws; per-box
                    # finishes use independent streams after the content shuffle.
                    rng.choice(choices[:1])
            declared.append(entity)
        pieces = {
            round(e.parameters["half_size"][0] * 2000): e
            for e in declared
            if e.entity_id.startswith("piece_")
        }
        carriers = {
            round(e.parameters["nominal_length_m"] * 1000): e
            for e in declared
            if e.entity_id.startswith("channel_")
        }
        prototypes = {e.entity_id: e for e in declared}
        output = [
            e
            for e in declared
            if not e.entity_id.startswith(
                ("piece_", "channel_", "lid_prototype", "empty_prototype", "solid_prototype")
            )
        ]
        layout = self.config.layout
        for i, length in enumerate(self.instance["lengths"]):
            yaw = radians(rng.uniform(-self.config.pickup_yaw_deg, self.config.pickup_yaw_deg))
            piece = pieces[round(length * 1000)]
            output.append(
                replace(
                    piece,
                    parameters={
                        **piece.parameters,
                        "initial_orientation_wxyz": (cos(yaw / 2), 0, 0, sin(yaw / 2)),
                        "support_contacts": [
                            *(f"carrier{j}" for j in range(5)),
                            "belt_support",
                            "table_support",
                        ],
                    },
                    entity_id=f"part{i}",
                    position=(
                        layout["object_x_m"]
                        + rng.uniform(
                            -self.config.pickup_jitter_m[0], self.config.pickup_jitter_m[0]
                        ),
                        (i - 1) * layout["object_y_spacing_m"]
                        + rng.uniform(
                            -self.config.pickup_jitter_m[1], self.config.pickup_jitter_m[1]
                        ),
                        layout["object_z_m"],
                    ),
                    prim_path=f"/World/Rules/part{i}",
                )
            )
        group_y = rng.uniform(
            -self.config.carrier_group_jitter_m, self.config.carrier_group_jitter_m
        )
        contents = [
            ("channel", carriers[round(length * 1000)], j)
            for j, length in enumerate(self.instance["channel_lengths"])
        ]
        contents += [
            ("empty", prototypes["empty_prototype"], None),
            ("solid", prototypes["solid_prototype"], None),
        ]
        self.rng.shuffle(contents)
        self.box_contents, by_slot = {}, {}
        rng = self.rng
        for j, (kind, template, slot) in enumerate(contents):
            template = choose_finish(template, rng)
            carrier = replace(
                template,
                entity_id=f"carrier{j}",
                position=(
                    layout["slot_x_m"]
                    + rng.uniform(-self.config.carrier_x_jitter_m, self.config.carrier_x_jitter_m),
                    layout["slot_first_y_m"]
                    + j * layout["slot_spacing_y_m"]
                    + group_y
                    + rng.uniform(-self.config.carrier_y_jitter_m, self.config.carrier_y_jitter_m),
                    layout["slot_z_m"],
                ),
                prim_path=f"/World/Rules/carrier{j}",
            )
            output.append(carrier)
            self.box_contents[carrier.entity_id] = {"kind": kind, "slot": slot}
            if slot is not None:
                by_slot[slot] = carrier
            lid = choose_finish(prototypes["lid_prototype"], rng)
            output.append(
                replace(
                    lid,
                    entity_id=f"lid{j}",
                    prim_path=f"/World/Rules/lid{j}",
                    position=(
                        *carrier.position[:2],
                        carrier.position[2] + self.config.lid_root_height_m,
                    ),
                    parameters={
                        **lid.parameters,
                        "support_contacts": [
                            carrier.entity_id,
                            "table_support",
                            *(f"lid{k}" for k in range(5) if k != j),
                        ],
                    },
                )
            )
        self.definitions = tuple(output)
        self.carriers = [by_slot[j] for j in range(3)]
        self.bindings = [
            dict(entity_id=e.entity_id, offset=[0, 0, 0], half_size=list(e.parameters["half_size"]))
            for e in self.carriers
        ]
        self.sampled = {
            "rule_instance": deepcopy(self.instance),
            "carrier_group_offset_m": group_y,
            "slot_bindings": deepcopy(self.bindings),
            "box_contents": deepcopy(self.box_contents),
            "assets": {
                e.entity_id: dict(
                    position=list(e.position),
                    orientation_wxyz=list(
                        e.parameters.get("initial_orientation_wxyz", (1, 0, 0, 0))
                    ),
                    usd_path=e.parameters["usd_path"],
                )
                for e in output
                if e.role in {"movable", "movable_container"}
            },
        }
        self.since, self.completed, self.accepted, self.current = {}, {}, {}, {}
        self.outcome, self.last_speed = None, None
        self.revealed, self.inspection_since = {}, {}

    @reset_scoring
    def reset(self, context, rng):
        self.since.clear()
        self.completed.clear()
        self.accepted.clear()
        self.current.clear()
        self.outcome, self.last_speed = None, None
        self.revealed.clear()
        self.inspection_since.clear()
        for entity in self.definitions:
            if entity.role in {"movable", "movable_container"}:
                context.set_initial_pose(
                    entity.entity_id,
                    entity.position,
                    entity.parameters.get("initial_orientation_wxyz", (1, 0, 0, 0)),
                )

    def update(self, state, dt):
        now = state["sim_time_s"]
        for name in self.box_contents:
            if self.lid_clear(state, name):
                since = self.inspection_since.setdefault(name, now)
                if now - since >= self.config.inspection_dwell_s - 1e-8:
                    self.revealed.setdefault(name, now)
            else:
                self.inspection_since.pop(name, None)
        speed = (
            self.config.carrier_speed_m_s if state["sim_time_s"] >= self.config.start_after_s else 0
        )
        if speed == self.last_speed:
            return ()
        self.last_speed = speed
        return (DeviceCommand("conveyor", speed),)

    def lid_clear(self, state, carrier_id):
        box = state["entities"][carrier_id]
        if box["rotation"][2][2] < 0.98:
            return False
        for j in range(5):
            lid = state["entities"][f"lid{j}"]
            definition = next(e for e in self.definitions if e.entity_id == f"lid{j}")
            parts = definition.parameters["parts"]
            lower = [min(p["position"][i] - p["half_size"][i] for p in parts) for i in range(3)]
            upper = [max(p["position"][i] + p["half_size"][i] for p in parts) for i in range(3)]
            half = [(upper[i] - lower[i]) / 2 for i in range(3)]
            offset = [(upper[i] + lower[i]) / 2 for i in range(3)]
            center = [
                lid["position"][a] + sum(lid["rotation"][a][b] * offset[b] for b in range(3))
                for a in range(3)
            ]
            # Require a clear top opening, not merely a lid hovering above it.
            extent = [sum(abs(lid["rotation"][a][b]) * half[b] for b in range(3)) for a in range(3)]
            if center[2] + extent[2] < box["position"][2]:
                continue
            if all(
                abs(center[k] - box["position"][k]) < extent[k] + (0.1, 0.072)[k] for k in (0, 1)
            ):
                return False
        return True

    def expert_targets(self, selector, state, completed, context):
        if selector == "inspect_boxes":
            names = sorted(
                self.box_contents, key=lambda n: state["entities"][n]["position"][1], reverse=True
            )
            return [
                dict(key=name, object_id="lid" + name.removeprefix("carrier"), carrier_id=name)
                for name in names
            ], True
        if selector == "revealed_rules":
            full_state = {
                **state,
                "rule": {**state["rule"], "channel_lengths": self.instance["channel_lengths"]},
            }
            targets, _ = super().expert_targets("rules", full_state, completed, context)
            return [
                target
                for target in targets
                if target["target_id"] in self.revealed
                and not self.seated(state, target["object_id"], target["j"])
            ], True
        return super().expert_targets(selector, state, completed, context)

    def expert_manipulation_settings(self, step):
        if step["skill"] == "grasp" and step["object_id"].startswith("lid"):
            return {
                "pre_grasp_width_m": self.config.get("lid_pre_grasp_width_m", 0.05),
                "pickup_prediction_limit_s": self.config.get("lid_pickup_prediction_limit_s", 0.15),
            }
        return {}

    def expert_target(self, name, state, context, step):
        if name == "lid_parking":
            index = int(step["object_id"].removeprefix("lid"))
            positions = self.config.get("lid_parking_positions_m")
            if positions is not None:
                base = list(positions[index])
                if index == 0:
                    cached = context.setdefault("lid_parking_targets", {})
                    if step["object_id"] in cached:
                        base = list(cached[step["object_id"]])
                    else:
                        # Use footprint clearance: a rod's centre can be outside
                        # the cover while its rotated ends still lie underneath.
                        rods = [
                            value
                            for entity_id, value in state["entities"].items()
                            if entity_id.startswith("part")
                            and value["position"][0] < -0.1
                            and value["position"][2] < 0.86
                        ]
                        lid = state["entities"][step["object_id"]]
                        half = lid["half_size"]
                        candidates = [base, [base[0], -base[1], base[2]]]

                        def clearance(candidate):
                            return min(
                                (
                                    max(
                                        abs(candidate[axis] - rod["position"][axis])
                                        - half[axis]
                                        - rod.get("extents", rod["half_size"])[axis]
                                        for axis in (0, 1)
                                    )
                                    for rod in rods
                                ),
                                default=float("inf"),
                            )

                        base = list(max(candidates, key=clearance))
                        cached[step["object_id"]] = list(base)
                return {"position": base, "floor_z": base[2], "velocity": [0, 0, 0]}
            # Archived thin covers retain their original two-pile parking.

            base = list(
                self.config.lid_parking_position_m
                if index >= 2
                else self.config.lid_overflow_position_m
            )
            # Use the declared cover height to space the two parking piles.
            count = sum(
                1
                for j in range(5)
                if f"lid{j}" != step["object_id"]
                and state["entities"][f"lid{j}"]["position"][2]
                < state["entities"][step["object_id"]]["position"][2] - 0.003
                and sum(
                    (state["entities"][f"lid{j}"]["position"][k] - base[k]) ** 2 for k in (0, 1)
                )
                < 0.035**2
            )
            base[2] += count * self.config.lid_stack_pitch_m
            return {"position": base, "floor_z": base[2], "velocity": [0, 0, 0]}
        return super().expert_target(name, state, context, step)

    def seated(self, state, item_id, j):
        i = int(item_id.removeprefix("part"))
        if not RuleInstance.accepts_item(self.instance, i, j):
            return False
        carrier_id = self.carriers[j].entity_id
        if carrier_id not in self.revealed or not self.lid_clear(state, carrier_id):
            return False
        obj, carrier = state["entities"][item_id], state["entities"][carrier_id]
        rotation = carrier["rotation"]
        delta = [obj["position"][k] - carrier["position"][k] for k in range(3)]
        local = [sum(rotation[k][axis] * delta[k] for k in range(3)) for axis in range(3)]
        relative = [
            [sum(rotation[k][a] * obj["rotation"][k][b] for k in range(3)) for b in range(3)]
            for a in range(3)
        ]
        extents = [
            sum(abs(relative[a][b]) * obj["half_size"][b] for b in range(3)) for a in range(3)
        ]
        params = self.carriers[j].parameters
        force = obj.get("contact_force_n") or {}
        return (
            all(
                abs(local[k]) + extents[k] <= params["channel_half_size"][k] + 0.0005
                for k in (0, 1)
            )
            and abs(local[2] - extents[2] - params["support_height_m"]) < 0.003
            and rotation[2][2] > 0.98
            and abs(relative[0][0]) > 0.98
            and (carrier.get("contact_force_n") or {}).get("robot_n", float("inf")) < 0.001
            and carrier.get("support_contact_n", {}).get("belt_support", 0) > 0.01
            and abs(carrier["velocity"][1] - self.config.carrier_speed_m_s) < 0.002
            and obj.get("support_contact_n", {}).get(carrier_id, 0) > 0.01
            and all(
                force.get(name, default) < 0.001
                for name, default in (
                    ("robot_n", float("inf")),
                    ("left_finger_n", 0),
                    ("right_finger_n", 0),
                )
            )
            and sqrt(sum((obj["velocity"][k] - carrier["velocity"][k]) ** 2 for k in range(3)))
            < 0.05
        )

    def expert_condition(self, name, state, context, condition):
        if name == "lid_parked":
            obj = state["entities"][condition["object_id"]]
            target = self.expert_target("lid_parking", state, context, condition)
            definition = next(e for e in self.definitions if e.entity_id == condition["object_id"])
            bottom = min(
                part["position"][2] - part["half_size"][2]
                for part in definition.parameters["parts"]
            )
            contact = obj.get("contact_force_n") or {}
            support_measured = sum(obj.get("support_contact_n", {}).values()) > 0.01
            # The warehouse tabletop can report support only in the aggregate
            # rigid-body force. At the parking pose, require released support.
            support_at_table = (
                not obj.get("grasped", False)
                and contact.get("robot_n", float("inf")) < 0.05
                and contact.get("net_contact_n", 0.0) > 0.01
            )
            return (
                all(abs(obj["position"][i] - target["position"][i]) < 0.02 for i in (0, 1))
                and abs(obj["position"][2] + bottom - target["floor_z"]) < 0.003
                and obj["rotation"][2][2] > 0.98
                and (support_measured or support_at_table)
                and sum(v * v for v in obj["velocity"]) < 0.05**2
            )
        if name == "carrier_in_work_area":
            return state["entities"][condition["carrier_id"]]["position"][1] >= condition["min_y_m"]
        if name == "box_revealed":
            return condition["carrier_id"] in self.revealed
        if name == "rule_seated":
            return self.seated(state, condition["object_id"], condition["j"])
        return super().expert_condition(name, state, context, condition)

    @scored_evaluation
    def evaluate(self, state):
        if self.outcome is not None:
            return self.outcome
        now = state["sim_time_s"]
        if any(
            state["entities"][e.entity_id]["position"][2] < 0.65
            for e in self.definitions
            if e.role in {"movable", "movable_container"}
        ):
            self.outcome = TaskResult(TaskStatus.FAILURE, "object_lost")
            return self.outcome
        stable = {}
        for i, j in RuleInstance.solve(self.instance):
            key = f"part{i}_slot{j}"
            good = self.seated(state, f"part{i}", j)
            self.current[key] = good
            if good:
                since = self.since.setdefault(key, now)
                if now - since >= self.config.required_dwell_s - 1e-8:
                    stable[j] = i
                    self.completed.setdefault(key, now)
            else:
                self.since.pop(key, None)
            if (
                state["entities"][self.carriers[j].entity_id]["position"][1]
                > self.config.departure_y_m
                and j not in self.accepted
            ):
                if j not in stable:
                    self.outcome = TaskResult(TaskStatus.FAILURE, "missed_window")
                    return self.outcome
                self.accepted[j] = now
        if len(stable) == 3:
            placements = []
            for i, j in RuleInstance.solve(self.instance):
                carrier_id = self.carriers[j].entity_id
                obj, carrier = state["entities"][f"part{i}"], state["entities"][carrier_id]
                placements.append(
                    dict(
                        object_id=f"part{i}",
                        carrier_id=carrier_id,
                        length_m=self.instance["lengths"][i],
                        object_position=list(obj["position"]),
                        carrier_position=list(carrier["position"]),
                        support_n=obj["support_contact_n"][carrier_id],
                        carrier_belt_support_n=carrier["support_contact_n"]["belt_support"],
                        object_robot_contact_n=obj["contact_force_n"]["robot_n"],
                        carrier_robot_contact_n=carrier["contact_force_n"]["robot_n"],
                        carrier_speed_m_s=carrier["velocity"][1],
                    )
                )
            self.outcome = TaskResult(
                TaskStatus.SUCCESS,
                "length_pieces_seated_in_moving_channels",
                metrics={
                    "stable_channels": 3,
                    "placements": placements,
                    "inspected_boxes": len(self.revealed),
                },
            )
        return self.outcome or TaskResult(
            TaskStatus.RUNNING,
            metrics={"stable_channels": len(stable), "inspected_boxes": len(self.revealed)},
        )

    def state_fields(self):
        fields = super().state_fields()
        fields["rule"]["channel_lengths"] = [
            length if self.carriers[j].entity_id in self.revealed else None
            for j, length in enumerate(self.instance["channel_lengths"])
        ]
        fields["inspection"] = {
            "revealed_boxes": {
                name: {**self.box_contents[name], "time_s": when}
                for name, when in self.revealed.items()
            }
        }
        return fields

    def video_labels(self, state):
        now = state["sim_time_s"]
        stable = sum(
            self.current.get(key, False) and now - since >= self.config.required_dwell_s - 1e-8
            for key, since in self.since.items()
        )
        return (
            f"W-U17 t={now:.2f}s | Match each length piece to its moving channel",
            f"Opened {len(self.revealed)}/5 | Contents: "
            + ", ".join(
                f"{name}: {self.box_contents[name]['kind'] if name in self.revealed else '?'}"
                for name in self.box_contents
            ),
            f"Belt 9 mm/s | stable {stable}/3 | released/contact dwell >=0.5s",
            "Carrier y(m): "
            + ", ".join(
                f"{state['entities'][e.entity_id]['position'][1]:.3f}" for e in self.carriers
            ),
        )


PROHIBITED_BYPASSES = frozenset(
    {
        "direct_state_injection",
        "teleport_bypass",
        "physics_disabled_bypass",
        "target_identity_substitution",
        "sensor_forgery",
        "episode_history_erasure",
    }
)


def _force(value):
    return type(value) in (int, float) and isfinite(value) and value >= 0


def collect_native_progress(task, state, *, initial_support_planes_m=None):
    """Trusted evaluator hook, not a policy-supplied facts interface.

    For the page's 'pick up' milestone, measured bilateral engagement and
    separation from every declared support are required. If a trusted original
    support plane is supplied, the world-space lowest point must also clear it.
    Without that metadata this certifies grip/support separation, not lift
    height or a stable transported grasp. No invented clearance threshold.
    """
    if task.task_id != "W-U17":
        raise ValueError("This reader is for W-U17 only")
    now = state.get("sim_time_s")
    if not _force(now):
        raise ValueError("Native snapshot needs finite nonnegative sim_time_s")
    pairs = RuleInstance.solve(task.instance)
    target_carriers = {task.carriers[j].entity_id for _, j in pairs}
    target_rods = {f"part{i}" for i, _ in pairs}
    definitions = {entity.entity_id: entity for entity in task.definitions}
    missing, grip_evidence, grasped = [], {}, []
    entities = state.get("entities", {})
    planes = initial_support_planes_m or {}
    for name in sorted(target_rods):
        row = entities.get(name, {})
        contact = row.get("contact_force_n") or {}
        declared = definitions[name].parameters.get("support_contacts", ())
        support = row.get("support_contact_n")
        observed = (
            bool(declared)
            and isinstance(support, dict)
            and all(name in support and _force(support[name]) for name in declared)
        )
        bilateral = (
            row.get("grasped") is True
            and row.get("grasped_source") == "bilateral_contact"
            and all(
                _force(contact.get(side)) and contact[side] > 0.1
                for side in ("left_finger_n", "right_finger_n")
            )
        )
        separated = observed and all(support[name] <= 0.01 for name in declared)
        height_passed = True
        plane = planes.get(name)
        lowest = None
        if plane is not None:
            if type(plane) not in (int, float) or not isfinite(plane):
                raise ValueError("Trusted support planes must be finite world-z values")
            try:
                position, extents = row["position"], row["extents"]
                assert isfinite(position[2]) and isfinite(extents[2]) and extents[2] >= 0
                lowest = position[2] - extents[2]
                height_passed = lowest > plane
            except (KeyError, TypeError, IndexError, AssertionError):
                missing.append(name + ":world_lowest_point")
                height_passed = False
        if not observed:
            missing.append(name + ":declared_support_force_observations")
        if not all(side in contact for side in ("left_finger_n", "right_finger_n")):
            missing.append(name + ":bilateral_finger_forces")
        if bilateral and separated and height_passed:
            grasped.append(name)
        grip_evidence[name] = {
            "bilateral_native_engagement": bilateral,
            "declared_supports": list(declared),
            "support_forces_observed": observed,
            "separated_from_declared_supports": separated,
            "height_check": "trusted_support_plane"
            if plane is not None
            else "unavailable_support_separation_only",
            "support_plane_world_z_m": plane,
            "observed_lowest_world_z_m": lowest,
        }
    stable, qualification = [], {}
    for i, j in pairs:
        key = f"part{i}_slot{j}"
        try:
            # Original seated checks identity/length, current lid clearance,
            # envelope, support/contact, release and moving-carrier kinematics.
            current = bool(task.seated(state, f"part{i}", j))
        except (KeyError, TypeError, IndexError):
            current = False
            missing.append(key + ":complete_native_seated_snapshot")
        since = task.since.get(key)
        timed = (
            since is not None
            and _force(since)
            and since <= now
            and now - since >= task.config.required_dwell_s - 1e-8
        )
        completed = key in task.completed
        good = current and timed and completed
        if good:
            stable.append(key)
        qualification[key] = {
            "current_native_seated": current,
            "native_since_s": since,
            "native_completed": completed,
            "required_dwell_s": task.config.required_dwell_s,
            "current_and_native_dwell_complete": good,
        }
    return {
        "target_carriers": sorted(target_carriers),
        "target_rods": sorted(target_rods),
        "revealed_target_carriers": sorted(target_carriers.intersection(task.revealed)),
        "grasped_and_support_separated_rods": grasped,
        "current_stable_pairs": stable,
        "native_grasp_evidence": grip_evidence,
        "native_stability_evidence": qualification,
        "missing_native_inputs": sorted(set(missing)),
        "sim_time_s": now,
    }


@dataclass(frozen=True)
class ViolationCertificate:
    """Evidence supplied by a trusted external guard; this is not a detector."""

    code: str
    source: str = ""
    evidence: str = ""
    confirmed: bool = False
    sim_time_s: float | None = None

    def validate(self):
        if self.code not in PROHIBITED_BYPASSES:
            raise ValueError("Ordinary failure reason is not a prohibited-bypass certificate")
        if type(self.confirmed) is not bool:
            raise ValueError("confirmed must be an explicit boolean")
        if self.confirmed and (not self.source.strip() or not self.evidence.strip()):
            raise ValueError("Confirmed violations need trusted source and concrete evidence")
        if self.sim_time_s is not None and (
            type(self.sim_time_s) not in (int, float)
            or not isfinite(self.sim_time_s)
            or self.sim_time_s < 0
        ):
            raise ValueError("Violation time must be finite and nonnegative")


class WU17Scorer:
    """Create a new ledger per reset; only the trusted evaluator calls this."""

    def __init__(self, episode_id):
        if not isinstance(episode_id, str) or not episode_id.strip():
            raise ValueError("Nonempty episode identity required")
        self.episode_id = episode_id
        self.revealed, self.grasped, self.stable = set(), set(), set()
        self.violations = []
        self.pending = []
        self.last_progress = None
        self.sources = {}
        self.native_episode_seed = None
        self.terminal_status = None
        self.terminal_runtime_outcome = None
        self.terminal_native_reason = None

    def observe_native(self, task, state, *, episode_id, source, initial_support_planes_m=None):
        if episode_id != self.episode_id:
            raise ValueError("Episode changed: create a new scorer after reset")
        if self.terminal_status is not None or self.violations:
            raise ValueError("Episode already terminal; do not earn post-terminal progress")
        if not isinstance(source, str) or not source.strip():
            raise ValueError("Trusted native observation source required")
        seed = task.episode_seed
        if self.native_episode_seed is not None and seed != self.native_episode_seed:
            raise ValueError("Native task seed changed: create a new scorer after reset")
        self.native_episode_seed = seed
        progress = collect_native_progress(
            task, state, initial_support_planes_m=initial_support_planes_m
        )
        for key, attribute, input_key in [
            ("r1", "revealed", "revealed_target_carriers"),
            ("r2", "grasped", "grasped_and_support_separated_rods"),
        ]:
            before = set(getattr(self, attribute))
            getattr(self, attribute).update(progress[input_key])
            if before != getattr(self, attribute):
                self.sources[key] = source
        current = set(progress["current_stable_pairs"])
        if current != self.stable:
            self.sources["r3"] = source
        self.stable = current  # Current validity revokes, then native dwell restores.
        self.last_progress = progress
        return progress

    def settle(
        self, native_status, *, reason="", runtime_outcome=None, infra_invalid=False, violations=()
    ):
        status = str(native_status).lower()
        if status not in {"running", "failure", "success"}:
            raise ValueError("Original native running/failure/success required")
        if self.terminal_status is not None and status != self.terminal_status:
            raise ValueError(
                "Native terminal result cannot be replaced; reset starts a new episode"
            )
        if type(infra_invalid) is not bool:
            raise ValueError("infra_invalid must be an explicit boolean")
        if runtime_outcome is not None and runtime_outcome != "timeout":
            raise ValueError(
                "Unsupported runtime_outcome; only an actual trusted slot timeout is mapped"
            )
        if self.terminal_status is not None:
            # Retain the first trusted runtime termination on repeated reads.
            # A retained expert can report native success before its slot ends;
            # record a subsequently observed actual timeout without changing100.
            if self.terminal_runtime_outcome is None and runtime_outcome == "timeout":
                self.terminal_runtime_outcome = "timeout"
            runtime_outcome = self.terminal_runtime_outcome
            reason = self.terminal_native_reason
        for event in violations:
            if not isinstance(event, ViolationCertificate):
                raise ValueError("Only explicit trusted ViolationCertificate is accepted")
            event.validate()
            rows = self.violations if event.confirmed else self.pending
            record = asdict(event)
            if record not in rows:
                rows.append(record)
        if self.terminal_status is None and (
            status in {"failure", "success"} or runtime_outcome == "timeout"
        ):
            self.terminal_status = status
            self.terminal_runtime_outcome = runtime_outcome
            self.terminal_native_reason = reason
        components = {
            "r1": 5 * len(self.revealed),
            "r2": 5 * len(self.grasped),
            "r3": 20 * len(self.stable),
            "finish": 0,
        }
        partial = sum(components.values())
        adjustment = 0
        if self.violations:
            outcome, score, adjustment = "FAIL", 0, -partial
        elif infra_invalid:
            outcome, score = "INFRA_INVALID", None
        elif status == "success":
            outcome, score = "SUCCESS", 100
            components["finish"] = 10
            adjustment = 100 - sum(components.values())
        else:
            outcome, score = (
                ("FAIL" if status == "failure" or runtime_outcome == "timeout" else "RUNNING"),
                partial,
            )
        return {
            "task_id": "W-U17",
            "episode_id": self.episode_id,
            "native_status": status,
            "native_reason": reason,
            "runtime_outcome": runtime_outcome,
            "outcome": outcome,
            "score": score,
            "earned_partial_score": partial,
            "components": components,
            "component_modes": {
                "r1": "historical",
                "r2": "historical",
                "r3": "current_reversible",
                "finish": "native_success_only",
            },
            "settlement_adjustment": adjustment,
            "evidence_sources": dict(self.sources),
            "confirmed_violations": [dict(row) for row in self.violations],
            "pending_unconfirmed_violations": [dict(row) for row in self.pending],
            "native_progress": self.last_progress,
            "live_anti_hacking_detector_installed": False,
            "violation_limit": "External trusted certificates only. Ordinary failure, unfamiliar legal strategy or missing expert milestones are not hacking.",
        }
