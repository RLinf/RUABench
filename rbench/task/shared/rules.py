from collections.abc import Mapping
from copy import deepcopy
from dataclasses import replace
from itertools import permutations
from math import cos, isfinite, radians, sqrt

from rbench.env.scene.assets import IDENTIFIER
from rbench.env.scene.scene_types import JointVelocityCommand, configured_entities
from rbench.task.base import BaseTask as BaseTask
from rbench.task.base import TaskResult as TaskResult
from rbench.task.base import TaskStatus as TaskStatus
from rbench.task.shared.predicates import grasp_contact_n, max_hand_contact_n

__all__ = [
    "LAYOUT_FIELDS",
    "POSITIVE_SPACING",
    "RuleInstance",
    "RuleScene",
    "RuleTask",
    "digit_readable",
    "item_resting",
    "item_seated",
    "slot_state",
    "tile_in_slot",
    "touches_region",
    "tray_occupants",
    "validate_layout",
]

# Copyright 2026 The RPent Authors. Licensed under the Apache License, Version 2.0.


class RuleInstance:
    KINDS = ("number", "length")

    @classmethod
    def sample(cls, kind, seed, *, rng):
        instance = {"kind": kind, "seed": seed, "connected": kind == "number"}
        if kind == "number":
            instance.update(labels=[str(x) for x in rng.sample(range(1, 10), 4)], slot_count=3)
        elif kind == "length":
            lengths, order = [0.16, 0.11, 0.065], [0, 1, 2]
            rng.shuffle(lengths)
            rng.shuffle(order)
            instance.update(
                labels=[""] * 3,
                lengths=lengths,
                channel_lengths=[[0.16, 0.11, 0.065][i] for i in order],
                slot_count=3,
            )
        return instance

    @staticmethod
    def required_slots(instance):
        return tuple(range(instance["slot_count"]))

    @staticmethod
    def accepts_item(instance, item_index, slot_index):
        labels, kind = instance["labels"], instance["kind"]
        label = labels[item_index]
        if kind == "number":
            return label == sorted(labels, key=int, reverse=True)[:3][slot_index]
        if kind == "length":
            return (
                abs(instance["lengths"][item_index] - instance["channel_lengths"][slot_index])
                < 1e-9
            )

    @staticmethod
    def matches(instance, arrangement):
        required = set(RuleInstance.required_slots(instance))
        if set(arrangement) != required or len(set(arrangement.values())) != len(arrangement):
            return False
        if instance["kind"] == "number":
            digits = [int(x) for x in instance["labels"]]
            actual = int("".join(instance["labels"][arrangement[j]] for j in range(3)))
            maximum = max(int("".join(map(str, p))) for p in permutations(digits, 3) if p[0] != 0)
            return actual == maximum
        return all(RuleInstance.accepts_item(instance, i, j) for j, i in arrangement.items())

    @staticmethod
    def solve(instance):
        return [
            (
                next(
                    i
                    for i in range(len(instance["labels"]))
                    if RuleInstance.accepts_item(instance, i, j)
                ),
                j,
            )
            for j in RuleInstance.required_slots(instance)
        ]


LAYOUT_FIELDS = frozenset(
    {
        "object_x_m",
        "alternate_x_offset_m",
        "object_y_spacing_m",
        "object_z_m",
        "slot_x_m",
        "slot_first_y_m",
        "slot_spacing_y_m",
        "slot_z_m",
        "row_first_y_m",
        "row_spacing_y_m",
        "grid_x_m",
        "grid_y_m",
        "grid_spacing_m",
    }
)
POSITIVE_SPACING = {"object_y_spacing_m", "slot_spacing_y_m", "grid_spacing_m"}


def validate_layout(values):
    location = "task.parameters.layout"
    if not isinstance(values, Mapping):
        raise ValueError(f"{location} must be a mapping")
    unknown = values.keys() - LAYOUT_FIELDS
    if unknown:
        raise ValueError(f"Unknown {location} fields: {sorted(unknown, key=str)}")
    if missing := LAYOUT_FIELDS - values.keys():
        raise ValueError(f"Missing {location} fields: {sorted(missing)}")
    result = {}
    for name, value in values.items():
        if type(value) not in (int, float) or not isfinite(value):
            raise ValueError(f"{location}.{name} must be a finite number")
        if name in POSITIVE_SPACING and value <= 0:
            raise ValueError(f"{location}.{name} must be positive")
        if name == "row_spacing_y_m" and value == 0:
            raise ValueError(f"{location}.{name} must be nonzero")
        result[name] = float(value)
    return result


class RuleScene:
    def __init__(self, instance, layout, entities=(), tray_style=None):
        self.instance = instance
        self.tray_style = tray_style
        self.overrides = {e.entity_id: e for e in entities}
        self.layout = validate_layout(layout)
        self.bindings = []

    def entity(self, name, role, position, parameters):
        template = self.overrides.get(name)
        if template is not None:
            candidates = template.parameters.get("asset_choices", ())
            symbol = (
                self.instance["labels"][int(name[4:])]
                if name.startswith("part")
                else self.instance.get("expression", [None] * self.instance["slot_count"])[
                    int(name[7:])
                ]
            )
            selected = next(
                (
                    choice
                    for choice in candidates
                    if choice["parameters"].get("symbol") == symbol
                    and (
                        role != "mechanism"
                        or choice["parameters"].get("tray_style") == self.tray_style
                    )
                ),
                None,
            )
            if candidates and selected is None:
                raise ValueError(f"No declared asset for {name} symbol {symbol!r}")
            params = dict(selected["parameters"] if selected else template.parameters)
            params.pop("asset_choices", None)
            if role == "mechanism":
                params.pop("symbol", None)
                params.pop("tray_style", None)
            return replace(
                template, parameters={**parameters, **params}, prim_path="/World/Rules/" + name
            )
        raise ValueError(f"No declared prebuilt asset for {name}")

    def entities(self):
        instance, layout = self.instance, self.layout
        kind, count = instance["kind"], instance["slot_count"]
        positions = []
        for j in range(count):
            p = [
                layout["slot_x_m"],
                layout["slot_first_y_m"] + j * layout["slot_spacing_y_m"],
                layout["slot_z_m"],
            ]
            if kind == "number":
                p[1] = layout["row_first_y_m"] + j * layout["row_spacing_y_m"]
            positions.append(p)
        groups = [list(range(count))] if instance["connected"] else [[j] for j in range(count)]
        output = []
        self.bindings = [None] * count
        for indices in groups:
            root = positions[indices[0]]
            name = f"carrier{indices[0]}"
            for j in indices:
                self.bindings[j] = dict(
                    entity_id=name,
                    offset=[positions[j][k] - root[k] for k in range(3)],
                    half_size=[0.105, 0.072],
                )
            output.append(
                self.entity(
                    name,
                    "mechanism",
                    root,
                    dict(
                        axis=[0, 1, 0],
                        travel_m=1.8,
                        mass_kg=0.5 * len(indices),
                        half_size=[0.25, 0.5] if instance["connected"] else [0.105, 0.077],
                        support_height_m=0.008,
                        drive_mode="velocity",
                        velocity_limit_m_s=0.05,
                        joint_stiffness=0,
                        joint_damping=250 * len(indices),
                        effort_limit_n=25 * len(indices),
                    ),
                )
            )
        carrier_ids = list(dict.fromkeys(b["entity_id"] for b in self.bindings))
        for i, label in enumerate(instance["labels"]):
            position = [
                layout["object_x_m"] + (layout["alternate_x_offset_m"] if i % 2 else 0),
                (i - (len(instance["labels"]) - 1) / 2) * layout["object_y_spacing_m"],
                layout["object_z_m"],
            ]
            half = (
                [instance["lengths"][i] / 2, 0.014, 0.018]
                if kind == "length"
                else [0.025, 0.025, 0.020]
            )
            output.append(
                self.entity(
                    f"part{i}",
                    "movable",
                    position,
                    dict(
                        half_size=half,
                        mass_kg=0.07,
                        support_contacts=carrier_ids,
                        robot_contact=True,
                        grasp_offset_m=0.035,
                        place_offset_m=0.06,
                    ),
                )
            )
        return tuple(output)


def slot_state(state, binding):
    root = state["entities"][binding["entity_id"]]
    return {
        **root,
        "position": [root["position"][k] + binding["offset"][k] for k in range(3)],
        "half_size": binding["half_size"],
        "floor_z": root["position"][2] + binding["offset"][2] + 0.008,
    }


# Inner edges in slot coordinates (metres), measured from the active wall
# colliders in the four number_carrier USDs. The blue tray reuses white's fit.
# The two mesh trays use the clear rectangle between opposing wall segments.
_FITTED_TRAY = ((-0.100897, 0.100897), (-0.075772, 0.075772), (0.008, 0.048))
_TRAY_INTERIORS = {
    "white": _FITTED_TRAY,
    "blue": _FITTED_TRAY,
    "letter_tray": ((-0.108133, 0.108246), (-0.080931, 0.080931), (0.008, 0.023326)),
    "storage_tray": ((-0.104804, 0.104804), (-0.079941, 0.078715), (0.008, 0.048)),
}


def tile_in_slot(state, item_id, binding, *, overlap=False):
    """Check the rotated tile against the opening of this particular moving tray."""
    obj = state["entities"][item_id]
    carrier = state["entities"][binding["entity_id"]]
    delta = [p - q for p, q in zip(obj["position"], carrier["position"])]
    bounds = _TRAY_INTERIORS.get(state["rule"].get("tray_style"))
    if bounds is None:
        # Custom carriers and older observations still expose the slot's footprint.
        x, y = binding["half_size"]
        bounds = ((-x, x), (-y, y), (0.008, 0.048))
    for i, axis in enumerate(zip(*carrier["rotation"])):
        center = sum(a * d for a, d in zip(axis, delta)) - binding["offset"][i]
        if i == 2 and not overlap:
            return 0.012 < center < 0.042
        # Project the box half-axes: center +/- radius bounds all eight corners.
        radius = sum(
            half * abs(sum(a * b for a, b in zip(axis, tile_axis)))
            for half, tile_axis in zip(obj["half_size"], zip(*obj["rotation"]))
        )
        lo, hi = bounds[i]
        if overlap:
            if center + radius < lo or center - radius > hi:
                return False
        elif center - radius < lo or center + radius > hi:
            return False
    return True


def item_resting(state, item_id, binding):
    obj, slot = state["entities"][item_id], slot_state(state, binding)
    force = obj.get("contact_force_n") or {}
    return (
        obj.get("support_contact_n", {}).get(binding["entity_id"], 0) > 0.01
        and not obj.get("grasped", False)
        and max(
            force.get("robot_n", float("inf")),
            max_hand_contact_n(force),
        )
        < 0.001
        and sqrt(sum((obj["velocity"][k] - slot["velocity"][k]) ** 2 for k in range(3))) < 0.05
        and tile_in_slot(state, item_id, binding)
    )


def digit_readable(state, item_id):
    rotation = state["entities"][item_id]["rotation"]
    threshold = cos(radians(state["rule"]["upright_tolerance_deg"]))
    symbol = state["rule"]["labels"][int(item_id[4:])]
    return rotation[2][2] >= threshold and (symbol not in {"6", "9"} or rotation[0][0] >= threshold)


def item_seated(state, item_id, binding):
    return item_resting(state, item_id, binding) and digit_readable(state, item_id)


def touches_region(state, item_id, binding):
    obj, slot = state["entities"][item_id], slot_state(state, binding)
    return obj.get("support_contact_n", {}).get(binding["entity_id"], 0) > 0.01 and all(
        abs(obj["position"][k] - slot["position"][k])
        < obj["half_size"][k] + binding["half_size"][k] + 0.005
        for k in (0, 1)
    )


def tray_occupants(state, binding, item_contacts):
    slot = slot_state(state, binding)
    region = {
        name
        for name in item_contacts
        if state["entities"][name]["position"][2] >= slot["floor_z"]
        and all(
            abs(state["entities"][name]["position"][k] - slot["position"][k])
            < state["entities"][name]["half_size"][k] + binding["half_size"][k] + 0.005
            for k in (0, 1)
        )
    }
    supported = {name for name in region if touches_region(state, name, binding)}
    frontier = list(supported)
    while frontier:
        added = (item_contacts[frontier.pop()] & region) - supported
        supported.update(added)
        frontier.extend(added)
    return {
        name
        for name in supported
        if not state["entities"][name].get("grasped", False)
        and grasp_contact_n(state["entities"][name].get("contact_force_n")) <= 0.001
    }


class RuleTask(BaseTask):
    def expert_targets(self, selector, state, completed, context):
        if selector != "rules":
            return super().expert_targets(selector, state, completed, context)
        instance = state["rule"]
        pairs = sorted(
            RuleInstance.solve(instance),
            key=lambda pair: slot_state(state, instance["slots"][pair[1]])["position"][1],
            reverse=True,
        )
        targets = []
        for i, j in pairs:
            binding = instance["slots"][j]
            targets.append(
                dict(
                    key=f"{i}:{j}",
                    object_id=f"part{i}",
                    target_id=binding["entity_id"],
                    i=i,
                    j=j,
                    placement_goal=dict(
                        name=f"slot{j}",
                        kind="place",
                        item=f"part{i}",
                        target=binding["entity_id"],
                        offset=list(binding["offset"][:2]),
                    ),
                )
            )
        return targets, True

    def expert_condition(self, name, state, context, condition):
        if name == "rule_seated":
            return item_seated(
                state, condition["object_id"], state["rule"]["slots"][condition["j"]]
            )
        return super().expert_condition(name, state, context, condition)

    config_fields = frozenset(
        (
            "carrier_speed_m_s",
            "tray_styles",
            "minimum_pickup_spacing_m",
            "upright_tolerance_deg",
            "departure_y_m",
            "entities",
            "layout",
            "pickup_jitter_m",
            "required_dwell_s",
            "rule_kind",
            "start_after_s",
            "timeout_s",
        )
    )

    def validate_config(self):
        super().validate_config()
        validate_layout(self.config.layout)
        if self.config.rule_kind == "number":
            if not self.config.tray_styles or any(
                not isinstance(style, str) or not IDENTIFIER.fullmatch(style)
                for style in self.config.tray_styles
            ):
                raise ValueError("tray_styles requires declared tray style identifiers")
            if len(self.config.pickup_jitter_m) != 2 or any(
                not isfinite(x) or x < 0 for x in self.config.pickup_jitter_m
            ):
                raise ValueError("pickup_jitter_m requires two nonnegative finite bounds")
            if (
                not 0 < self.config.upright_tolerance_deg < 45
                or self.config.minimum_pickup_spacing_m < 0.05
            ):
                raise ValueError("Invalid tile orientation or pickup spacing")
        if (
            self.config.rule_kind not in RuleInstance.KINDS
            or any(
                not isfinite(v)
                for v in (
                    self.config.carrier_speed_m_s,
                    self.config.departure_y_m,
                    self.config.start_after_s,
                    self.config.required_dwell_s,
                    self.config.timeout_s,
                )
            )
            or not 0 < self.config.carrier_speed_m_s <= 0.05
            or self.config.start_after_s < 0
        ):
            raise ValueError("invalid rule or carrier timing")

    def __init__(self, config):
        self.config = config
        self.sample_episode(self.configured_seed)

    def sample_episode(self, seed):
        self.begin_episode(seed)
        self.instance = RuleInstance.sample(self.config.rule_kind, seed, rng=self.rng)
        self.tray_style = self.rng.choice(self.config.tray_styles)
        rng = self.rng
        positions, declared = [], []
        for entity in configured_entities(self.task_id, self.config.entities):
            if entity.entity_id.startswith("part"):
                for _ in range(256):
                    position = tuple(
                        entity.position[k]
                        + (
                            rng.uniform(
                                -self.config.pickup_jitter_m[k], self.config.pickup_jitter_m[k]
                            )
                            if k < 2
                            else 0
                        )
                        for k in range(3)
                    )
                    if all(
                        sum((position[k] - other[k]) ** 2 for k in (0, 1))
                        >= self.config.minimum_pickup_spacing_m**2
                        for other in positions
                    ):
                        break
                else:
                    raise ValueError("No collision-free pickup layout within the configured bounds")
                positions.append(position)
                entity = replace(entity, position=position)
            declared.append(entity)
        scene = RuleScene(self.instance, self.config.layout, declared, self.tray_style)
        generated = scene.entities()
        names = {e.entity_id for e in generated}
        self.definitions = (*generated, *(e for e in declared if e.entity_id not in names))
        self.bindings = scene.bindings
        self.sampled = {
            "rule_instance": deepcopy(self.instance),
            "slot_bindings": deepcopy(self.bindings),
            "tray_style": self.tray_style,
            "pickup_positions_m": {
                e.entity_id: list(e.position) for e in generated if e.entity_id.startswith("part")
            },
            "selected_assets": {e.entity_id: e.parameters.get("usd_path") for e in generated},
        }
        self.since, self.completed, self.accepted, self.current = {}, {}, {}, {}
        self.outcome, self.last_speed = None, None

    def build_scene(self, builder):
        for entity in self.definitions:
            builder.add(entity)

    def reset(self, context, rng):
        self.since.clear()
        self.completed.clear()
        self.accepted.clear()
        self.current.clear()
        self.outcome, self.last_speed = None, None
        for entity in self.definitions:
            if entity.role in {"movable", "mechanism"}:
                context.set_initial_pose(entity.entity_id, entity.position)

    def update(self, state, dt):
        speed = (
            self.config.carrier_speed_m_s if state["sim_time_s"] >= self.config.start_after_s else 0
        )
        if speed == self.last_speed:
            return ()
        self.last_speed = speed
        return tuple(
            JointVelocityCommand(name, speed)
            for name in dict.fromkeys(b["entity_id"] for b in self.bindings)
        )

    def evaluate(self, state):
        if self.outcome is not None:
            return self.outcome
        pairs = RuleInstance.solve(self.instance)
        if any(state["entities"][f"part{i}"]["position"][2] < 0.65 for i, _ in pairs):
            self.outcome = TaskResult(TaskStatus.FAILURE, "object_lost")
            return self.outcome
        result, _ = self.evaluate_placements(state)
        if result.status != TaskStatus.RUNNING:
            self.outcome = result
        return result

    def evaluate_placements(self, state, *, score_failure_frame=False):
        """Measure each tray once. W-U15 also scores intact trays on a failing frame."""
        now, instance = state["sim_time_s"], self.instance
        failure = None
        item_paths = {
            entity.entity_id: entity.prim_path
            for entity in self.definitions
            if entity.entity_id.startswith("part")
        }
        item_contacts = {name: set() for name in item_paths}
        for pair in state.get("contact_pairs", ()):
            a, b = (
                next(
                    (
                        name
                        for name, path in item_paths.items()
                        if collider == path or collider.startswith(path + "/")
                    ),
                    None,
                )
                for collider in pair
            )
            if a is not None and b is not None:
                item_contacts[a].add(b)
                item_contacts[b].add(a)
        arrangement, checks = {}, {}
        for j, binding in enumerate(self.bindings):
            tile_count = len(tray_occupants(state, binding, item_contacts))
            if tile_count > 1:
                if failure is None:
                    failure = TaskResult(
                        TaskStatus.FAILURE,
                        "extra_tile",
                        metrics={"slot": j, "tile_count": tile_count},
                    )
                if not score_failure_frame:
                    return failure, arrangement
                continue
            occupants = []
            for i in range(len(instance["labels"])):
                key = f"part{i}_slot{j}"
                good = self.scoring_seat(state, f"part{i}", j)
                checks[key] = good
                if good:
                    occupants.append(i)
                    since = self.since.setdefault(key, now)
                    if now - since >= self.config.required_dwell_s - 1e-8:
                        self.completed.setdefault(key, now)
                else:
                    self.since.pop(key, None)
            if (
                len(occupants) == 1
                and now - self.since.get(f"part{occupants[0]}_slot{j}", now)
                >= self.config.required_dwell_s - 1e-8
            ):
                arrangement[j] = occupants[0]
            if (
                j in RuleInstance.required_slots(instance)
                and slot_state(state, binding)["position"][1] > self.config.departure_y_m
                and j not in self.accepted
            ):
                if j not in arrangement or not RuleInstance.accepts_item(
                    instance, arrangement[j], j
                ):
                    if failure is None:
                        failure = TaskResult(TaskStatus.FAILURE, "missed_window")
                    if not score_failure_frame:
                        return failure, arrangement
                else:
                    self.accepted[j] = now
        self.current = checks
        ready = RuleInstance.matches(
            instance,
            {j: i for j, i in arrangement.items() if j in RuleInstance.required_slots(instance)},
        )
        if failure is not None:
            return failure, arrangement
        if ready:
            return TaskResult(TaskStatus.SUCCESS, "rule_complete"), arrangement
        return TaskResult(
            TaskStatus.RUNNING, metrics={"stable_slots": len(arrangement)}
        ), arrangement

    def scoring_seat(self, state, item_id, slot_index):
        return item_seated(state, item_id, self.bindings[slot_index])

    def state_fields(self):
        return {
            "rule": {
                **deepcopy(self.instance),
                "slots": deepcopy(self.bindings),
                **(
                    {
                        "tray_style": self.tray_style,
                        "upright_tolerance_deg": self.config.upright_tolerance_deg,
                    }
                    if self.instance["kind"] == "number"
                    else {}
                ),
            },
            "rule_progress": {
                "completed": dict(self.completed),
                "accepted": dict(self.accepted),
                "current": dict(self.current),
            },
        }

    def video_labels(self, state):
        instance = state["rule"]
        rows = [
            f"{self.task_id} t={state['sim_time_s']:.2f}s | {instance['kind']} | released/contact dwell >=0.5s"
        ]
        if instance["kind"] == "length":
            rows.append(
                f"Rod lengths={instance['lengths']}m | channels={instance['channel_lengths']}m"
            )
        elif instance["kind"] == "number":
            rows.append(f"Available: {instance['labels']} | Form the largest three-digit number")
        else:
            rows.append(f"Available: {instance['labels']}")
        remaining = min(
            (self.config.departure_y_m - slot_state(state, instance["slots"][j])["position"][1])
            / self.config.carrier_speed_m_s
            for j in RuleInstance.required_slots(instance)
        )
        remaining = max(0, min(remaining, self.config.timeout_s - state["sim_time_s"]))
        rows.append(f"Window remaining: {remaining:.1f}s | tray: {self.tray_style}")
        rows.append(
            "Slots y(m): "
            + ", ".join(f"{slot_state(state, b)['position'][1]:.3f}" for b in instance["slots"])
        )
        return tuple(rows)
