from dataclasses import replace
from math import ceil, pi
from typing import ClassVar

from ruabench.core.config import as_float
from ruabench.core.language import instruction_template
from ruabench.core.layout import Region2D
from ruabench.env.scene.scene_types import (
    DeviceCommand,
    JointPositionCommand,
    JointVelocityCommand,
    VisualCommand,
    configured_entities,
)
from ruabench.task.base import TaskResult, TaskStatus
from ruabench.task.family.target_selection.reload_order.shared import (
    order_revealed as order_revealed,
)
from ruabench.task.family.target_selection.reload_order.support_geometry import asset_support_bounds
from ruabench.task.shared.assembly import AssemblyTask as AssemblyTask
from ruabench.task.shared.assembly import assembly_seated as assembly_seated
from ruabench.task.shared.assembly import touching as touching
from ruabench.task.shared.scoring import (
    LedgerRule,
    fact_boolean,
    fact_number,
    reset_scoring,
    scored_evaluation,
)
from ruabench.task.shared.scoring.score_window import ScoreWindow

__all__ = ["OrderTask", "Task", "order_revealed"]


def order_countdown(deadline_s, now_s):
    """Visible whole seconds remaining; reaching the deadline displays zero."""
    seconds = max(0, ceil(round(deadline_s - now_s, 9)))
    if seconds > 5999:
        raise ValueError("The order screen supports countdowns up to 99:59")
    return f"{seconds // 60:02d}:{seconds % 60:02d}"


class OrderTask(AssemblyTask):
    @property
    def initial_goals(self):
        return [(0, 0), (1, 1)]

    @reset_scoring
    def reset(self, context, rng):
        self._substep_lost = False
        self._critical_parts = tuple(f"part{i}" for i in self.critical_items())
        super().reset(context, rng)
        self.initial_order_since = None
        self.initial_order_completed_at = None

    def _check_partial_holds(self, scene, dt, sim_time_s):
        initial = self.initial_goals
        goals = set(initial + self.goals + [(1, 2)])
        active = [(i, j) for i, j in goals if f"part_{i}_slot_{j}" in self.since]
        if not active:
            return
        names = dict.fromkeys(
            name for i, j in active for name in (f"part{i}", self.slots[j]["entity_id"])
        )
        state = scene.read_substep_state(tuple(names), dt, sim_time_s, contacts=True)
        state["assembly"] = {
            "slots": self.slots,
            "paths": self.paths,
            "robot_path": self.robot_path,
            "kind": self.config.assembly_kind,
        }
        for i, j in active:
            name = f"part{i}"
            item = state["entities"][name]
            if "link_velocity" not in item:
                item["link_velocity"] = scene.get(name).substep_link_velocity(item)
        self._partial_hold_predicates(active, state)

    def _partial_hold_predicates(self, active, state):
        initial = self.initial_goals
        for i, j in active:
            if not self.placement_good(state, i, j):
                self.since.pop(f"part_{i}_slot_{j}", None)
                if self.initial_order_completed_at is None and (i, j) in initial:
                    self.initial_order_since = None

    def _partial_hold_goals(self):
        return [
            (i, j)
            for i, j in set(self.initial_goals + self.goals + [(1, 2)])
            if f"part_{i}_slot_{j}" in self.since
        ]

    def begin_score_window(self, length):
        if self._substep_lost or self.outcome or not self.slots:
            return None
        return ScoreWindow(self, length, self._read_order_step, self._order_window)

    def _read_order_step(self, scene, dt, now):
        from ruabench.task.shared.substep_guards import check_substep_min_z

        lost = check_substep_min_z(scene, self._critical_parts, self.object_loss_z_m, dt)
        frame = {
            "lost": lost is not None,
            "partial": None,
            "state": None,
            "robot": None,
        }
        if any(f"part{i}" not in self._critical_parts for i, _ in self.initial_goals):
            active = self._partial_hold_goals()
            names = dict.fromkeys(
                name for i, j in active for name in (f"part{i}", self.slots[j]["entity_id"])
            )
            if names:
                state = scene.read_substep_state(tuple(names), dt, now, contacts=True)
                state["assembly"] = {
                    "slots": self.slots,
                    "paths": self.paths,
                    "robot_path": self.robot_path,
                    "kind": self.config.assembly_kind,
                }
                for i, _ in active:
                    name = f"part{i}"
                    item = state["entities"][name]
                    if "link_velocity" not in item:
                        item["link_velocity"] = scene.get(name).substep_link_velocity(item)
                frame["partial"] = (active, state)
            return frame
        names = (
            *self._critical_parts,
            *dict.fromkeys(s["entity_id"] for s in self.slots),
            "order_cover",
        )
        state = scene.read_substep_state(names, dt, now, contacts=True)
        cover = state["entities"]["order_cover"]
        if "displacement_m" not in cover:
            cover["displacement_m"] = scene.get("order_cover").read_substep_displacement(dt)[0]
        for name in self._critical_parts:
            item = state["entities"][name]
            if "link_velocity" not in item:
                item["link_velocity"] = scene.get(name).substep_link_velocity(item)
        frame["state"] = state
        frame["robot"] = getattr(scene, "_substep_robot_contacts", None)
        return frame

    def _order_window(self, frames, dt):
        for frame in frames:
            if frame["lost"]:
                self._substep_lost = True
            if self._substep_lost or self.outcome or not self.slots:
                break
            partial = frame["partial"]
            if partial is not None:
                active, state = partial
                self._partial_hold_predicates(active, state)
                continue
            state = frame["state"]
            if state is None:
                continue
            self._observe_order_step(state, frame["robot"])

    def step_substep_events(self, scene, dt, sim_time_s):
        from ruabench.task.shared.substep_guards import check_substep_min_z

        if not self._substep_lost:
            self._substep_lost = (
                check_substep_min_z(scene, self._critical_parts, self.object_loss_z_m, dt)
                is not None
            )

        if self._substep_lost or self.outcome or not self.slots:
            return
        # A partial observation can cancel an existing hold but cannot establish
        # the full order or award completion.
        if any(f"part{i}" not in self._critical_parts for i, _ in self.initial_goals):
            self._check_partial_holds(scene, dt, sim_time_s)
            return
        names = (
            *self._critical_parts,
            *dict.fromkeys(s["entity_id"] for s in self.slots),
            "order_cover",
        )
        state = scene.read_substep_state(names, dt, sim_time_s, contacts=True)
        cover = state["entities"]["order_cover"]
        if "displacement_m" not in cover:
            cover["displacement_m"] = scene.get("order_cover").read_substep_displacement(dt)[0]
        for name in self._critical_parts:
            item = state["entities"][name]
            if "link_velocity" not in item:
                item["link_velocity"] = scene.get(name).substep_link_velocity(item)
        self._observe_order_step(state, getattr(scene, "_substep_robot_contacts", None))

    def _observe_order_step(self, state, robot):
        state.update(self.state_fields())
        sim_time_s = state["sim_time_s"]
        ready = True
        departed = False
        for i, j in self.active_goals(state):
            key = f"part_{i}_slot_{j}"
            slot = self.slots[j]
            if slot["moving"] and key not in self.accepted:
                departed |= (
                    state["entities"][slot["entity_id"]]["position"][1] > self.config.departure_y_m
                )
            good = self.current[key] = self.placement_good(state, i, j)
            if good:
                self.since.setdefault(key, sim_time_s)
            else:
                self.since.pop(key, None)
            ready &= self._placement_stable(key, sim_time_s)
        if self.initial_order_completed_at is None:
            if not all(self.current.get(f"part_{i}_slot_{j}") for i, j in self.initial_goals):
                self.initial_order_since = None
            elif self.initial_order_since is None:
                self.initial_order_since = sim_time_s
        if departed or (
            ready and (self.initial_order_completed_at is None or order_revealed(state))
        ):
            # Include the same robot contact frame used for the item predicates.
            state["robot"] = robot
            self.evaluate(state)

    @scored_evaluation
    def evaluate(self, state):
        if self.outcome:
            return self.outcome
        if getattr(self, "_substep_lost", False):
            self.outcome = TaskResult(TaskStatus.FAILURE, "object_lost")
            return self.outcome
        now = state["sim_time_s"]
        initial_window = now < self.config.order_update_s and not order_revealed(state)
        placement_checks = {}

        def initial_good(pair):
            i, j = pair
            good = self.placement_good(state, i, j)
            placement_checks[i, j] = good
            return good

        if self.initial_order_completed_at is None:
            if not initial_window:
                self.outcome = TaskResult(TaskStatus.FAILURE, "initial_order_incomplete")
                return self.outcome
            if all(initial_good(pair) for pair in self.initial_goals):
                if self.initial_order_since is None:
                    self.initial_order_since = now
                if now - self.initial_order_since >= self.config.required_dwell_s - 1e-8:
                    self.initial_order_completed_at = now
            else:
                self.initial_order_since = None
        return super().evaluate(state, placement_checks=placement_checks)

    config_fields = frozenset(
        (
            "assembly_kind",
            "carrier_speed_m_s",
            "departure_y_m",
            "entities",
            "order_update_s",
            "pickup_jitter_m",
            "required_dwell_s",
            "start_after_s",
            "timeout_s",
        )
    )
    kind_choices: ClassVar[set[str]] = {"revision"}

    def validate_config(self):
        super().validate_config()
        try:
            as_float(self.config.order_update_s, "order_update_s", non_negative=True)
        except ValueError:
            raise ValueError("order_update_s must be finite and nonnegative") from None

    def update(self, state, dt):
        return (
            *super().update(state, dt),
            JointPositionCommand(
                "order_cover", 0.20 if state["sim_time_s"] >= self.config.order_update_s else 0
            ),
        )

    def active_goals(self, state):
        if not order_revealed(state):
            return list(self.initial_goals)
        goals = list(self.goals)
        if self._old_item_in_plate(state):
            goals.append((1, 2))
        return goals

    def _old_item_in_plate(self, state):
        i, j = self.initial_goals[1]
        slot = state["assembly"]["slots"][j]
        return touching(
            state, self.paths[f"part{i}"], self.paths[slot["entity_id"]] + "/" + slot["floor_part"]
        )

    def critical_items(self):
        return range(len(self.items))

    def completion_ready(self, state):
        return (
            self.initial_order_completed_at is not None
            and order_revealed(state)
            and not self._old_item_in_plate(state)
        )

    def state_fields(self):
        return {
            **super().state_fields(),
            "order": dict(
                cover_id="order_cover",
                reveal_threshold_m=0.12,
                update_s=self.config.order_update_s,
                initial_goals=list(self.initial_goals),
                revised_goals=list(self.goals),
                returns_pair=(1, 2),
                obsolete_pair=self.initial_goals[1],
                initial_completed_at_s=self.initial_order_completed_at,
                initial_stable_since_s=self.initial_order_since,
            ),
        }


def _retain_initial_order(key, facts, earned):
    return key == "r1" and (facts.get("initial_order_complete") is True or earned.get("r2", 0) > 0)


def _score_facts(task, state):
    fields = task.state_fields()
    facts = {}

    initial = list(task.initial_goals)
    facts["initial_order_complete"] = task.initial_order_completed_at is not None
    view = {**state, **fields}
    revealed = order_revealed(view)
    full_state = "robot" in state and "contact_pairs" in state

    def native_stable(pair):
        key = f"part_{pair[0]}_slot_{pair[1]}"
        since = task.since.get(key)
        # Read timing already accumulated by original AssemblyTask.evaluate;
        # never start or maintain a second scoring clock.
        return (
            bool(task.placement_good(view, *pair))
            and key in task.completed
            and since is not None
            and state["sim_time_s"] - since >= task.config.required_dwell_s - 1e-8
        )

    if facts["initial_order_complete"]:
        facts["initial_stable_count"] = len(initial)
    elif full_state:
        facts["initial_stable_count"] = (
            sum(native_stable(pair) for pair in initial) if not revealed else 0
        )
    if not revealed:
        facts["obsolete_item_returned"] = False
        facts["revised_stable_count"] = 0
    elif full_state:
        # Call the original predicate on THIS state; completed/current
        # snapshots alone can be stale when native evaluate fails early.
        facts["obsolete_item_returned"] = bool(task.placement_good(view, 1, 2))
        facts["revised_stable_count"] = sum(native_stable(pair) for pair in task.goals)
    return facts


def _score_fractions(facts, missing):
    counts = []
    for key in ("initial_stable_count", "revised_stable_count"):
        value = fact_number(facts, key, missing)
        if value not in (0, 1, 2):
            raise ValueError(key + " must count0..2 native-qualified items")
        counts.append(value)
    return {
        "r1": counts[0] / 2,
        "r2": float(fact_boolean(facts, "initial_order_complete", missing)),
        "r3": float(fact_boolean(facts, "obsolete_item_returned", missing)),
        "r4": counts[1] / 2,
    }


class Task(OrderTask):
    task_id = "W-U14"
    ledger_rule = LedgerRule(
        weights={"r1": 20, "r2": 15, "r3": 25, "r4": 30, "finish": 10},
        modes={"r1": "initial_phase", "r2": "historical", "r3": "current", "r4": "current"},
        read=_score_facts,
        fractions=_score_fractions,
        completion_key="finish",
        retain=_retain_initial_order,
    )
    config_fields = OrderTask.config_fields | {"search_boxes", "return_to_source_box"}
    instruction = instruction_template("W-U14")

    def validate_config(self):
        super().validate_config()
        order_countdown(self.config.order_update_s, 0)

    @reset_scoring
    def sample_episode(self, seed):
        self.begin_episode(seed)
        self.initial_order_since = None
        self.initial_order_completed_at = None
        self._set_entities(
            configured_entities(self.task_id, self.config.entities),
            [
                dict(
                    entity_id=f"carrier{j}",
                    floor_part="body_floor",
                    yaw_rad=0,
                    moving=j < 2,
                    source=False,
                )
                for j in range(3)
            ],
            [(0, 0), (2, 1)],
            ["tile"] * 3,
            seed,
        )
        layout = self.config.get("search_boxes")
        if not layout:
            self._sample_order_layout()
            return
        specs = {entity.entity_id: entity for entity in self.definitions}
        boxes = list(layout["container_ids"])
        targets = list(layout["target_ids"])
        extras = list(layout["distractor_ids"])
        slots = list(layout["slots_m"])
        low, high = layout["count_range"]
        if (
            len(boxes) != 2
            or targets != ["part0", "part1", "part2"]
            or len(set(boxes + targets + extras)) != len(boxes + targets + extras)
            or any(name not in specs for name in boxes + targets + extras)
            or not len(targets) <= low <= high <= min(len(targets + extras), 2 * len(slots))
            or not 0 <= layout["jitter_m"] <= 0.004
        ):
            raise ValueError("invalid order search-box layout")
        rng = self.rng
        count = rng.randint(low, high)
        chosen = targets + rng.sample(extras, count - len(targets))
        rng.shuffle(chosen)
        destinations = []
        for i, box in enumerate(boxes):
            number = count // 2 + int(i < count % 2)
            destinations.extend((box, offset) for offset in rng.sample(slots, number))
        rng.shuffle(destinations)
        positions = {}
        for name, (box, offset) in zip(chosen, destinations):
            center = specs[box].position
            jitter = layout["jitter_m"]
            dx, dy = Region2D(-jitter, jitter, -jitter, jitter).sample_xy(rng)
            positions[name] = (
                center[0] + offset[0] + dx,
                center[1] + offset[1] + dy,
                specs[name].position[2] + center[2] - specs[boxes[0]].position[2],
            )
        self.definitions = tuple(
            replace(entity, position=positions[entity.entity_id])
            if entity.entity_id in positions
            else entity
            for entity in self.definitions
            if entity.entity_id not in extras or entity.entity_id in positions
        )
        if self.config.get("return_to_source_box", False):
            # Reserve B's original slot; no synthetic receiver object is created.
            self.return_box = min(
                boxes, key=lambda name: abs(positions["part1"][1] - specs[name].position[1])
            )
            center = specs[self.return_box].position
            self.return_offset = tuple(positions["part1"][i] - center[i] for i in (0, 1))
            self.return_yaw = (
                0.0 if abs(self.return_offset[0]) > abs(self.return_offset[1]) else pi / 2
            )
            self.slots = [dict(slot) for slot in self.slots]
            self.slots[2] = dict(
                entity_id=self.return_box,
                floor_part="Collisions/panel_0",
                yaw_rad=0,
                moving=False,
                source=False,
            )
        present = {entity.entity_id for entity in self.definitions}
        self.paths = {name: path for name, path in self.paths.items() if name in present}
        # Public episode metadata contains no target-to-box assignment; only the
        # private simulation entity state holds ground-truth item poses.
        self.sampled["search_item_count"] = count
        self._sample_order_layout()

    def _sample_order_layout(self):
        self.order_trays = self.rng.sample(range(2), 2)
        apple_tray, pepper_tray = self.order_trays
        self.goals = [(0, apple_tray), (2, pepper_tray)]
        screen = next((e for e in self.definitions if e.entity_id == "order_screen"), None)
        self.order_page_count = 0
        if screen is not None:
            self.order_page_count = screen.parameters["order_page_count"]
            if self.order_page_count != 2 * len(self.order_trays):
                raise ValueError("order screen must contain initial/revised pages for both layouts")

    @property
    def initial_goals(self):
        apple_tray, pepper_tray = self.order_trays
        return [(0, apple_tray), (1, pepper_tray)]

    def update(self, state, dt):
        commands = super().update(state, dt)
        belts = [e for e in self.definitions if e.role == "conveyor"]
        if belts:
            # OrderTask still owns the configured cover clock. Replace only its
            # old carrier joint drives with the physical belt surface command.
            drives = [c for c in commands if isinstance(c, JointVelocityCommand)]
            commands = tuple(c for c in commands if not isinstance(c, JointVelocityCommand))
            if drives:
                commands += tuple(DeviceCommand(e.entity_id, drives[0].velocity_m_s) for e in belts)
        return (*commands, *self._order_screen_commands(state["sim_time_s"] + dt))

    def visual_commands_at_reset(self, state):
        return self._order_screen_commands(state["sim_time_s"])

    def visual_commands_at_capture(self, state):
        return self._order_screen_commands(state["sim_time_s"])

    def _order_screen_commands(self, now_s):
        if not self.order_page_count:
            return ()
        clock = order_countdown(self.config.order_update_s, now_s)
        revised = clock == "00:00"
        # Atlas columns: initial, revised, initial swapped, revised swapped.
        page = 2 * self.order_trays[0] + int(revised)
        u0, u1 = page / self.order_page_count, (page + 1) / self.order_page_count
        digits = clock.replace(":", "")
        return (
            VisualCommand(
                "order_screen",
                "order_page",
                mesh_uvs=(
                    (u0, 0),
                    (u1, 0),
                    (u1, 1),
                    (u0, 1),
                ),
            ),
            *(
                VisualCommand(
                    "order_screen",
                    f"countdown_digit{i}",
                    mesh_uvs=(
                        (int(n) / 10, 0),
                        ((int(n) + 1) / 10, 0),
                        ((int(n) + 1) / 10, 1),
                        (int(n) / 10, 1),
                    ),
                )
                for i, n in enumerate(digits)
            ),
        )

    def _return_slot_target(self, state):
        box = state["entities"][self.return_box]
        position = list(box["position"])
        position[:2] = [position[i] + self.return_offset[i] for i in (0, 1)]
        spec = next(e for e in self.definitions if e.entity_id == self.return_box)
        return {
            **box,
            "position": position,
            "floor_z": box["position"][2] + spec.parameters["support_height_m"],
            "placement_offset_m": [0, 0],
        }

    def active_goals(self, state):
        if self.config.get("return_to_source_box", False) and order_revealed(state):
            return [*self.goals, (1, 2)]
        return super().active_goals(state)

    def placement_good(self, state, i, j):
        if j == 2 and self.config.get("return_to_source_box", False):
            item = state["entities"][f"part{i}"]
            target = self._return_slot_target(state)
            position = item["position"]
            spec = next(e for e in self.definitions if e.entity_id == self.return_box)
            half = item.get("extents", item.get("half_size"))
            item_spec = next(e for e in self.definitions if e.entity_id == f"part{i}")
            bounds = asset_support_bounds(item_spec.parameters, item["rotation"], axis=2)
            bottom = -half[2] if bounds is None else float(bounds[0])
            box = state["entities"][self.return_box]
            return bool(
                i == 1
                and all(abs(position[k] - target["position"][k]) < 0.025 for k in (0, 1))
                and all(
                    abs(position[k] - box["position"][k]) + half[k]
                    < spec.parameters["half_size"][k] - 0.006
                    for k in (0, 1)
                )
                and abs(position[2] + bottom - target["floor_z"]) < 0.008
                and (
                    not item_spec.parameters.get("placement_requires_upright", True)
                    or item["rotation"][2][2] > 0.96
                )
                and sum(v * v for v in item.get("link_velocity", item["velocity"])) < 0.04**2
                and not item.get("grasped", False)
                and (item.get("contact_force_n") or {}).get("robot_n", 0) < 0.01
                and (item.get("support_contact_n") or {}).get(self.return_box, 0) > 0.05
            )

        # Product samples have different heights. Keep center-origin assets and
        # check their actual bottom against the named tray floor, not a tile's
        # historical fixed center-height interval.
        def height_bounds():
            item = state["entities"][f"part{i}"]
            slot_id = state["assembly"]["slots"][j]["entity_id"]
            slot = state["entities"][slot_id]
            specs = {e.entity_id: e for e in self.definitions}
            half_z = item.get(
                "extents", item.get("half_size", specs[f"part{i}"].parameters["half_size"])
            )[2]
            floor = slot.get(
                "floor_z", slot["position"][2] + specs[slot_id].parameters["support_height_m"]
            )
            bounds = asset_support_bounds(
                specs[f"part{i}"].parameters,
                item.get("rotation", ((1, 0, 0), (0, 1, 0), (0, 0, 1))),
                axis=2,
            )
            lowest = -half_z if bounds is None else float(bounds[0])
            center_height = floor - slot["position"][2] - lowest
            return center_height - 0.008, center_height + 0.008

        return assembly_seated(state, i, j, z_bounds=height_bounds, xy_limits_m=(0.065, 0.038))
